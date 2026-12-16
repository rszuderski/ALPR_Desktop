"""Read persisted decision evidence without depending on today's renderer/runtime."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from html import escape

from .dynamic_mz_data import checked,inside,FROZEN_SCHEMA,REVISION_SCHEMA
from .dynamic_mz_policy import verify_decision,ConsistencyError,selection,median_value,cutoff,METRICS
from .dynamic_mz_text import REASONS,COMPOSITION,HISTORY_COLUMNS
from ..synthetic_plates.batch import read

DYNAMIC_VIEW_VERSION='staged_comparisons_v8_1'


def load(run):
    value=run if isinstance(run,dict) else run.to_dict()
    if (Path(value['output_dir'])/'mz_series.json').is_file():
        from .mz_series_report import load as load_series
        return load_series(value)
    root=Path(value['output_dir'])/'dynamic_mz'
    if not (root/'frozen.json').is_file():return None
    frozen=checked(read(root/'frozen.json'),FROZEN_SCHEMA)
    fork=checked(read(root/'fork.json'),'alpr.mz_series_fork.v1') if (root/'fork.json').is_file() else {}
    if frozen['run_id']!=value['id']:raise ConsistencyError('Historia należy do innego treningu.')
    active=read(root/'active.json')
    revision=checked(read(inside(root,'revisions/'+active['revision_id']+'/dynamic_train_manifest.json')),REVISION_SCHEMA)
    if revision['sha256']!=active['sha256'] or revision['frozen_sha256']!=frozen['sha256']:
        raise ConsistencyError('Historia wskazuje inną rewizję danych.')
    composition=Counter(r.get('origin','unknown') for r in revision['train'])
    if any(composition[k]!=v for k,v in revision['composition'].items()):raise ConsistencyError('Skład historii różni się od manifestu TRAIN.')
    decisions=[]
    for path in sorted((root/'decisions').glob('*.json')):
        row=verify_decision(read(path));measurement=checked(read(inside(root,row['measurement'])),'alpr.dynamic_mz_measurement.v1')
        if measurement['sha256']!=row['measurement_sha256'] or measurement['epoch']!=row['epoch']:
            raise ConsistencyError('Historia decyzji nie odpowiada pomiarowi VAL.')
        after={};after_metrics={}
        if row.get('after_measurement'):
            following=checked(read(inside(root,row['after_measurement'])),'alpr.dynamic_mz_measurement.v1')
            if following['epoch']<=row['epoch']:raise ConsistencyError('Nieprawidłowy kolejny pomiar.')
            after={r['char']:r['ap50'] for r in following['rows']}
            after_metrics={r['char']:{k:r.get(k) for k in METRICS} for r in following['rows']}
        row=dict(row,after_ap50=after,after_metrics=after_metrics)
        decisions.append(row)
    counts={key:composition[key] for key in COMPOSITION}
    if composition['unknown']:counts['unknown']=composition['unknown']
    measurements=[checked(read(path),'alpr.dynamic_mz_measurement.v1') for path in sorted((root/'measurements').glob('*.json'))]
    from .dynamic_mz_usage import at_measurement,read_events,legacy_measurement_state
    steps=read_events(root/'optimizer_usage.jsonl')
    profiles=[]
    if frozen.get('effect_set'):
        from .pz1_effect_sets import check,SCHEDULE_SCHEMA,profile_summary
        receipts=[check(read(p),SCHEDULE_SCHEMA) for p in sorted((root/'effect_schedule/completed').glob('*.json'))]
        if any(r['set_sha256']!=frozen['effect_set']['sha256'] for r in receipts):raise ConsistencyError('Obcy zestaw efektów w historii.')
        profiles=profile_summary(frozen['effect_set'],receipts,{i for event in steps for i in event['new_image_ids']})
    for measurement in measurements:
        if measurement.get('frozen_sha256')!=frozen['sha256'] and fork.get('inherited_measurements',{}).get(f'epoch_{measurement["epoch"]:06d}.json')!=measurement['sha256']:
            raise ConsistencyError('Obca populacja pomiaru historii.')
        if not measurement.get('image_usage'):
            count=max((e['optimizer_step'] for e in steps if e['epoch']<=measurement['epoch']),default=0)
            introduced={d['key'] for d in decisions if d['epoch']<measurement['epoch']}
            view=dict(revision,train=[r for r in revision['train'] if not r.get('decision_key') or r['decision_key'] in introduced])
            old=legacy_measurement_state(root,measurement,value['id'])
            measurement['image_usage']=at_measurement(root,view,measurement['epoch'],old['optimizer_steps'] if old else count,pending=old['pending'] if old else (),complete=old['complete'] if old else False,
                                                       terminal=measurement['epoch']>=value.get('epochs',float('inf')))
            measurement['image_usage']['legacy_reconstruction']='executed_optimizer_receipts_and_full_checkpoint' if old else 'executed_optimizer_receipts; pending_state_unavailable'
    for decision in decisions:
        decision['measurement_detail']=next(m for m in measurements if m['epoch']==decision['epoch'])
        used=[]
        for measurement in measurements:
            row=next((r for r in measurement['image_usage']['revisions'] if r['decision_key']==decision['key']),None)
            if row:
                used.append(dict(epoch=measurement['epoch'],**row))
        decision['usage_at_measurements']=used
        decision['first_measurement_after_use']=next((r['epoch'] for r in used if r['used_unique_images']),None)
    return dict(root=str(root),frozen=frozen,revision=revision,decisions=decisions,composition=counts,measurements=measurements,effect_profiles=profiles,
                train_images=len(revision['train']),val_images=len(revision['val']),added_images=revision['added_images'],
                controlled_metrics_test=any(d.get('controlled_metrics_test') for d in decisions))


def percent(value):return 'Brak pomiaru' if value is None else f'{100*value:.2f}%'


def rows(decision):
    output=[]
    metric,_,_=selection(decision['policy'])
    metric=decision.get('staged',{}).get('metric',metric)
    actual=decision.get('actual_added_occurrences',{})
    for row in sorted(decision['rows'],key=lambda r:r['class_id']):
        char=row['char'];deficit=row.get('deficit')
        added=actual.get(char,0) if decision['state'] in ('completed','skipped','empty') else None
        following=decision.get('after_metrics',{}).get(char,{}).get(metric)
        if following is None and metric=='ap50':following=decision.get('after_ap50',{}).get(char)
        output.append((char,str(row['val_instances']),percent(row.get(metric)),
            ('Wybrano' if row['class_id'] in decision.get('selected_classes',[]) else '—') if decision.get('staged') else ('—' if deficit is None else f'{100*deficit:.2f} p.p.'),str(decision['goals'].get(char,0)),
            'Brak zapisu' if added is None else str(added),percent(following)))
    return output


def reason(decision):
    text=REASONS.get(decision.get('summary',{}).get('reason',decision['reason']),'Brak zapisu przyczyny.')
    factors=decision.get('limiting_factors',[])
    if decision['reason']=='limit_reached':
        names={'block_percent':'procent aktualnego TRAIN','block_images':'liczba obrazów na blok','total_remaining':'łączny przyrost TRAIN','stage_images':'liczba obrazów w etapie'}
        text+=' '+', '.join(names[k] for k in factors)+'.'
    if decision.get('added_images')==1 and len(decision.get('goals',{}))==2 and not decision.get('unmet_goals'):
        text='Dodano 1 obraz. Osiągnięto oba cele.'
    if decision.get('unmet_goals'):text+=' Brakujące wystąpienia: '+', '.join(f'{c}: {n}' for c,n in decision['unmet_goals'].items())+'.'
    return text


def readout_line(measurement):
    r=(measurement or {}).get('readout')
    if not r:return 'Poprawnie odczytane tablice: Brak pomiaru · CER: Brak pomiaru · Bez odczytu: Brak pomiaru'
    n=r['plates']
    if not n:return 'Poprawnie odczytane tablice: Brak danych · CER: Brak danych · Bez odczytu: Brak danych'
    return f'Poprawnie odczytane tablice: {r["exact_matches"]}/{n} ({percent(r["exact_match_rate"])}) · CER: {percent(r["cer"])} · Bez odczytu: {r["no_read"]}/{n}'


def usage_lines(decision):
    from .dynamic_mz_usage import describe
    return [f'Pomiar po {r["epoch"]}. epoce: '+describe(r) for r in decision.get('usage_at_measurements',[])]


def usage_image_lines(row):
    """The gradient observation and the executed update are distinct evidence."""
    gradients=row.get('first_gradients',{});updates=row.get('first_updates',{})
    lines=[]
    for identity in sorted(set(gradients)|set(updates)):
        parts=[f'Obraz {identity[:12]}']
        if identity in gradients:
            event=gradients[identity]
            parts.append(f'pierwszy gradient: epoka {event["epoch"]}, partia {event["batch"]}')
        if identity in updates:
            event=updates[identity]
            parts.append(f'pierwszy krok {event["optimizer_step"]}: epoka {event["epoch"]}, partia {event["batch"]}')
        lines.append(' · '.join(parts))
    return lines


def excluded_lines(result):
    names={'missing_or_incomplete_ground_truth':'Brak lub niepełny tekst wzorcowy'}
    return [f'{names.get(reason,reason)}: {count}' for reason,count in sorted(result.get('excluded_reasons',{}).items())]


def readout_html(measurement):
    result=(measurement or {}).get('readout')
    if not result:return '<p>'+escape(readout_line(measurement))+'</p>'
    rows=['<p>'+escape(readout_line(measurement))+'</p>',
          f'<p>Zamiany: {result["incorrect_characters"]} · pominięcia: {result["missing_characters"]} · wstawki: {result["extra_characters"]}. '
          f'Wykluczone tablice: {result["excluded_images"]}. Niejednoznaczne wyrównania: {result["ambiguous_alignments"]}.</p>',
          '<details><summary>Najczęstsze pomyłki</summary><table><tr><th>Wzorzec</th><th>Odczyt</th><th>Liczba</th><th>Udział we wzorcu</th></tr>']
    for r in result['confusions']:
        rows.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in (r['expected'],r['predicted'],r['count'],percent(r['share']) if r['share'] is not None else 'Brak danych'))+'</tr>')
    rows.append('</table></details><details><summary>Jedyny błąd w numerze</summary><table><tr><th>Znak wzorcowy</th><th>Tablice</th></tr>')
    for char,count in sorted(result['single_error_by_gt'].items(),key=lambda item:(-item[1],item[0])):
        rows.append('<tr><td>'+escape(char)+'</td><td>'+str(count)+'</td></tr>')
    rows.append(f'</table><p>Jedna wstawka: {result["single_insertion_plates"]} · Wiele błędów: {result["multiple_error_plates"]}</p></details>')
    if result.get('excluded_reasons'):
        rows.append('<details><summary>Wykluczone tablice</summary>'+''.join('<p>'+escape(line)+'</p>' for line in excluded_lines(result))+'</details>')
    rows.append('<details><summary>Macierz pomyłek odczytu</summary><div style="overflow:auto;max-height:520px"><table>')
    rows.append('<tr><th style="position:sticky;left:0;top:0;background:#fff">Wzorzec / odczyt</th>'+''.join('<th style="position:sticky;top:0;background:#fff">'+escape(c)+'</th>' for c in result['matrix_classes'])+'</tr>')
    for char,row in zip(result['matrix_classes'],result['confusion_matrix']):
        rows.append('<tr><th style="position:sticky;left:0;background:#fff">'+escape(char)+'</th>'+''.join('<td>'+('—' if n is None else str(n))+'</td>' for n in row)+'</tr>')
    rows.append('</table></div></details>')
    return ''.join(rows)


def class_note(decision,char):
    row=next(r for r in decision['rows'] if r['char']==char)
    if not row['val_instances']:return 'Brak oznaczonych znaków tej klasy w VAL.'
    if row['val_instances']<decision['policy']['min_val_instances']:return 'Za mało przykładów: '+str(row['val_instances'])+' / '+str(decision['policy']['min_val_instances'])+'. Pomiar pozostaje dostępny; znak nie bierze udziału w wyborze.'
    if char in decision.get('unreachable',{}):return decision['unreachable'][char]
    if row.get('allocation_reason'):return 'Limit bloku nie wystarczył do przydzielenia celu tej klasie.'
    if decision.get('unmet_goals',{}).get(char):return f'Nieuzyskane wystąpienia: {decision["unmet_goals"][char]}.'
    if median_value(decision) is not None and not row.get('weak'):return 'Wynik wystarczający względem ustawionego progu.'
    return 'Cel i dodane wartości oznaczają wystąpienia znaku, nie liczbę obrazów.'


def headers(decision):
    metric,_,_=selection(decision['policy']);values=list(HISTORY_COLUMNS)
    metric=decision.get('staged',{}).get('metric',metric)
    if decision.get('staged'):values[3]='Wybór znaku'
    values[2]=METRICS[metric];values[6]=METRICS[metric]+' po kolejnym bloku'
    return values


def policy_description(decision):
    if decision.get('staged'):
        if decision.get('selection_mode')=='random_control':return 'Dobór losowy · terminy i liczba przyjętych obrazów'
        return f'{METRICS[decision["metric"]]} · do {decision["staged"]["top_classes"]} różnych znaków o najniższym AP'
    metric,threshold,unit=selection(decision['policy']);median=median_value(decision)
    boundary=decision.get('selection_cutoff',cutoff(median,threshold,unit) if median is not None else None)
    return f'{METRICS[metric]} · mediana {percent(median)} · próg {threshold:g} '+('p.p.' if unit=='pp' else '% mediany')+f' · granica {percent(boundary)}'


def coverage(decision):
    if decision.get('staged'):
        if decision.get('selection_mode')=='random_control':return 'Harmonogram nie zawiera rankingu ani wybranych znaków.'
        return f'Znaki spełniające warunki: {sum(r.get("eligibility")=="eligible" for r in decision["rows"])}/36 · wybrano: {len(decision["selected_classes"])}.'
    counts=Counter('no_gt' if not r['val_instances'] else 'insufficient_gt' if r['val_instances']<decision['policy']['min_val_instances'] else 'eligible' for r in decision['rows'])
    return f'Klasy w medianie: {counts["eligible"]}/36 · za mało przykładów: {counts["insufficient_gt"]} · brak oznaczeń: {counts["no_gt"]}.'


def class_details(decision,char):
    row=next(r for r in decision['rows'] if r['char']==char);following=decision.get('after_metrics',{}).get(char,{})
    after50=following.get('ap50',decision.get('after_ap50',{}).get(char))
    return (f'{char} · VAL: {row["val_instances"]} · AP50: {percent(row.get("ap50"))} → {percent(after50)} · '
            f'AP50–95: {percent(row.get("ap50_95"))} → {percent(following.get("ap50_95"))}.\n'+class_note(decision,char))


def html(record):
    if not record:return ''
    if record.get('series'):
        from .mz_series_report import html as series_html
        return series_html(record)
    label='VAL syntetyczny · protokół C' if record['frozen']['evaluation_domain']=='synthetic' else 'VAL rzeczywisty'
    parts=['<h2>Dynamiczne uzupełnianie zbioru treningowego</h2><p>'+escape(label)+'</p>']
    if record['controlled_metrics_test']:parts.append('<p>TEST INTEGRACJI — kontrolowane metryki wyboru. Nie jest to potwierdzenie automatycznej decyzji.</p>')
    parts.append('<h3>Skład zbioru treningowego</h3><table>')
    for key,count in record['composition'].items():parts.append('<tr><th>'+escape(COMPOSITION.get(key,'Pochodzenie nieznane'))+'</th><td>'+str(count)+'</td></tr>')
    parts.append(f'<tr><th>Razem TRAIN</th><td>{record["train_images"]}</td></tr><tr><th>W tym dodane podczas treningu</th><td>{record["added_images"]}</td></tr></table>')
    if record.get('effect_profiles'):
        parts.append('<h3>Profile efektów — cały przebieg</h3><div style="overflow:auto"><table><tr>'+''.join('<th>'+c+'</th>' for c in
            ('Profil','Plan','Przydziały','Próby renderowania','Odrzucone próby','Przyjęte obrazy','Udział w dodatkach','Użyte obrazy'))+'</tr>')
        for r in record['effect_profiles']:
            parts.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in (r['name'],f'{r["planned_units"]/100:.2f}%',r['assignments'],
                r['render_attempts'],r['rejected_attempts'],r['accepted'],percent(r['accepted_share']) if r['accepted_share'] is not None else 'Brak danych',r['used_unique_images']))+'</tr>')
        parts.append('</table></div>')
    if record.get('measurements'):
        parts.append('<h3>Odczyt całych tablic</h3>')
        for measurement in record['measurements']:
            parts.append(f'<details><summary>Po {measurement["epoch"]}. epoce</summary>'+readout_html(measurement)+'</details>')
    for decision in record['decisions']:
        parts.append(f'<details><summary>Po {decision["epoch"]}. epoce · dodano {decision["added_images"]} obrazów</summary><p>{escape(policy_description(decision))}</p><p>{escape(coverage(decision))}</p><p>{escape(reason(decision))}</p><table>')
        parts.append('<tr>'+''.join('<th style="width:auto">'+escape(c)+'</th>' for c in headers(decision))+'</tr>')
        for row in rows(decision):parts.append('<tr>'+''.join('<td>'+escape(c)+'</td>' for c in row)+'</tr>')
        parts.append('</table><details><summary>Obie metryki i pokrycie klas</summary>')
        parts.extend('<p>'+escape(class_details(decision,r['char']))+'</p>' for r in sorted(decision['rows'],key=lambda r:r['class_id']))
        parts.append('</details></details>')
        parts.append('<details><summary>Użycie obrazów</summary>')
        for line,row in zip(usage_lines(decision),decision.get('usage_at_measurements',[])):
            parts.append('<p>'+escape(line)+'</p>')
            parts.extend('<p>'+escape(value)+'</p>' for value in usage_image_lines(row))
        parts.append('</details>')
    return ''.join(parts)
