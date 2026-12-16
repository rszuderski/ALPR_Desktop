"""Comparisons within one signed series; text pairs remain in private evidence."""
from __future__ import annotations

from pathlib import Path
from html import escape
import base64,io,math,statistics

from . import dynamic_mz_data as data
from ..synthetic_plates import batch as native

SCOPES={'batch_effect':'Wpływ tej partii','whole_strategy':'Wpływ całej strategii','technical_replay':'Odtworzenie kontroli'}
STATUS={'measured':'Pomiar','missing_control':'Brak wyniku bez dodatkowych tablic',
        'missing_variant':'Brak wyniku wariantu','incompatible_measurements':'Nieporównywalne pomiary',
        'dose_mismatch':'Różna liczba przyjętych obrazów'}


def label(node):
    identity=node['id'] if isinstance(node,dict) else node
    if identity=='E0':return 'Bez dodatkowych tablic'
    if identity=='E0_replay':return 'Odtworzenie kontroli'
    stage=identity.rsplit('_',1)[-1]
    return ('Dobór celowany' if identity.startswith('E2') else 'Dobór losowy · cała strategia' if 'strategy' in identity else 'Dobór losowy')+' · etap '+stage


def values(measurement):
    r=measurement.get('readout') or {};metrics=measurement.get('aggregate_metrics') or {}
    return dict(epoch=measurement['epoch'],epoch_fraction=measurement.get('epoch_fraction'),optimizer_updates=measurement.get('optimizer_updates'),
        presentations=measurement.get('presentations'),weights_sha256=measurement['weights_sha256'],used_ema=measurement['used_ema'],
        precision=metrics.get('metrics/precision(B)'),recall=metrics.get('metrics/recall(B)'),f1=measurement.get('native_mean_f1'),
        map50=metrics.get('metrics/mAP50(B)'),map50_95=metrics.get('metrics/mAP50-95(B)'),
        plates=r.get('plates'),exact=r.get('exact_matches'),exact_rate=r.get('exact_match_rate'),cer=r.get('cer'),no_read=r.get('no_read'),
        population_sha256=r.get('population_sha256'),decoder_sha256=r.get('policy_sha256'),
        private_readout=measurement.get('private_readout'),image_usage=measurement.get('image_usage'),learning_rates=measurement.get('learning_rates'))


def paired(root,node_a,a,node_b,b):
    if root is None or not a.get('private_readout') or not b.get('private_readout'):return None
    records=[]
    for node,m in ((node_a,a),(node_b,b)):
        ref=m['private_readout'];path=data.inside(data.inside(root,node['dynamic_root']),ref['path'])
        record=data.checked(native.read(path),'alpr.mz_private_readout_pairs.v1')
        if record['sha256']!=ref['sha256']:raise ValueError('Zmieniono prywatne pary odczytu.')
        records.append({r['id']:r for r in record['pairs']})
    left,right=records
    if left.keys()!=right.keys():raise ValueError('Inne ID w pomiarze parami.')
    improved=worsened=unchanged=0
    for key in left:
        x,y=left[key],right[key]
        if x['ground_truth']!=y['ground_truth']:raise ValueError('Inna transkrypcja w pomiarze parami.')
        xa=x['prediction']==x['ground_truth'];yb=y['prediction']==y['ground_truth']
        improved+=xa and not yb;worsened+=yb and not xa;unchanged+=xa==yb
    return dict(plates=len(left),improved=improved,worsened=worsened,unchanged_exact_status=unchanged)


def comparisons(series,root=None):
    rows=[];nodes=series['nodes'];plan=series['plan']
    def compare(a_id,b_id,scope,epoch,axis='epoch',contrast='against_no_new_batch',common_step=None):
        node_a=nodes.get(a_id,{});node_b=nodes.get(b_id,{})
        a=(node_a.get('measurements') or {}).get(str(epoch));b=(node_b.get('measurements') or {}).get(str(epoch))
        if axis=='optimizer_updates' and b:
            a=(node_a.get('step_measurements') or {}).get(str(b['optimizer_updates']))
        if common_step is not None:
            a=(node_a.get('step_measurements') or {}).get(str(common_step))
            b=(node_b.get('step_measurements') or {}).get(str(common_step))
        row=dict(node=a_id,control=b_id,scope=scope,epoch=epoch,axis=axis,contrast=contrast,
                 status='missing_control' if not b else 'missing_variant' if not a else 'measured',variant=a,baseline=b)
        if a and b:
            if not a['population_sha256'] or a['population_sha256']!=b['population_sha256'] or a['decoder_sha256']!=b['decoder_sha256']:
                row['status']='incompatible_measurements'
            elif contrast=='targeted_vs_random' and node_a.get('accepted_images')!=node_b.get('accepted_images'):
                row['status']='dose_mismatch'
            else:
                row.update(exact_change_pp=100*(a['exact_rate']-b['exact_rate']) if a['exact_rate'] is not None and b['exact_rate'] is not None else None,
                    cer_change=a['cer']-b['cer'] if a['cer'] is not None and b['cer'] is not None else None,
                    updates_matched=a['optimizer_updates']==b['optimizer_updates'],
                    paired=paired(root,node_a,a,node_b,b))
                row['cost_note']='same effective optimizer updates' if axis=='optimizer_updates' else 'same epoch; compare effective updates and presentations separately'
                anchor=next((p['anchor'] for p in plan if p['id']==a_id),0)
                start=(node_a.get('measurements') or {}).get(str(anchor))
                if start and a['exact_rate'] is not None and start['exact_rate'] is not None:
                    row['change_from_anchor_pp']=100*(a['exact_rate']-start['exact_rate'])
        rows.append(row)
    for node in plan:
        if node['kind']=='control':continue
        for epoch in node.get('measurements',[]):
            for axis in ('epoch','optimizer_updates'):compare(node['id'],node['control'],node['scope'],epoch,axis)
        if node['kind']=='targeted':
            for epoch in node['measurements']:
                compare(node['id'],f'E1_batch_{node["stage"]}','batch_effect',epoch,contrast='targeted_vs_random')
            random_node=f'E1_batch_{node["stage"]}'
            common=set(nodes.get(node['id'],{}).get('step_measurements',{}))&set(nodes.get(random_node,{}).get('step_measurements',{}))
            for step in sorted(common,key=int):
                epoch=nodes[node['id']]['step_measurements'][step]['epoch']
                compare(node['id'],random_node,'batch_effect',epoch,'optimizer_updates','targeted_vs_random',step)
            random='E1_batch_1' if node['stage']==1 else f'E1_strategy_{node["stage"]}'
            for epoch in node['measurements']:
                compare(node['id'],'E0','whole_strategy',epoch)
                compare(node['id'],random,'whole_strategy',epoch,contrast='targeted_vs_random')
    return rows


def load(run):
    value=run if isinstance(run,dict) else run.to_dict();root=Path(value['output_dir'])
    series=data.checked(native.read(root/'mz_series.json'),'alpr.mz_series.v1')
    if series['series_id']!='MZS-'+value['id']:raise ValueError('Seria należy do innego przebiegu.')
    series['comparisons']=comparisons(series,root)
    return dict(series=series,root=str(root))


def number(value,percent=False):return 'Brak pomiaru' if value is None else f'{value*100 if percent else value:.2f}'+('%' if percent else '')


def control_windows(series, windows=((15,17),(18,20))):
    """Disjoint, complete windows of the unaugmented control; no plateau verdict."""
    if len(windows)!=2 or windows[0][0]>windows[0][1] or windows[1][0]>windows[1][1] or windows[0][1]>=windows[1][0]:
        raise ValueError('Okna kontroli muszą być rozłączne i uporządkowane.')
    measurements=series.get('nodes',{}).get('E0',{}).get('measurements',{})
    result=[]
    for metric in ('map50_95','exact_rate','cer'):
        row=dict(metric=metric,windows=[],change=None,status='missing_measurement')
        identities=[]
        for start,end in windows:
            epochs=list(range(start,end+1));points=[measurements.get(str(epoch),{}) for epoch in epochs]
            missing=[epoch for epoch,m in zip(epochs,points) if not isinstance(m.get(metric),(int,float)) or not math.isfinite(m[metric])]
            row['windows'].append(dict(epochs=epochs,missing_epochs=missing,
                mean=None if missing else statistics.mean(m[metric] for m in points)))
            identities.extend((m.get('population_sha256'),m.get('decoder_sha256')) for m in points if m)
        if all(w['mean'] is not None for w in row['windows']):
            if not identities or any(not all(identity) for identity in identities) or len(set(identities))!=1:
                row['status']='incompatible_measurements'
            else:
                row.update(status='measured',change=row['windows'][1]['mean']-row['windows'][0]['mean'])
        result.append(row)
    return result


def curve_image(series):
    # Standard plotting tools; no GUI backend and no modifications to training RNG.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(11,8),layout='constrained');FigureCanvasAgg(fig)
    axes=fig.subplots(3,2)
    for index,(identity,node) in enumerate(series['nodes'].items()):
        if identity=='E0_replay':continue
        vals=sorted(node.get('measurements',{}).values(),key=lambda m:m['epoch'])
        for col,key in enumerate(('epoch','optimizer_updates')):
            for row,metric in enumerate(('exact_rate','cer','map50_95')):
                points=[m for m in vals if m.get(metric) is not None and m.get(key) is not None]
                axes[row,col].plot([m[key] for m in points],[m[metric] for m in points],marker='o',label=label(identity))
                axes[row,col].set_xlabel('Epoka' if col==0 else 'Wykonane aktualizacje wag');axes[row,col].set_ylabel(('Pełny numer · udział','CER','mAP50–95')[row])
                axes[row,col].grid(alpha=.25)
    axes[0,0].legend(fontsize=8);stream=io.BytesIO();fig.savefig(stream,format='png',dpi=110)
    return base64.b64encode(stream.getvalue()).decode('ascii')


def html(record):
    series=record['series'];parts=['<h2>Porównaj dalszą naukę</h2>']
    parts.append('<p>'+('Próba techniczna · VAL syntetyczny. Bez wniosku o skuteczności na fotografiach.' if series['purpose']=='technical' else 'Nowa seria · VAL rzeczywisty.')+'</p>')
    parts.append('<img alt="Odczyt tablic i CER według epok oraz aktualizacji wag" style="max-width:100%" src="data:image/png;base64,'+curve_image(series)+'">')
    parts.append('<h3>Kontrola bez dodatków · rozłączne okna</h3><p>Średnie z epok 15–17 i 18–20. Zmiana między oknami nie jest automatycznym potwierdzeniem stabilizacji.</p>')
    parts.append('<table><tr><th>Miara</th><th>Epoki 15–17</th><th>Epoki 18–20</th><th>Zmiana</th><th>Stan</th></tr>')
    for row in control_windows(series):
        title={'map50_95':'mAP50–95','exact_rate':'Pełny odczyt','cer':'CER'}[row['metric']]
        state={'measured':'Pomiar','missing_measurement':'Brak kompletu pomiarów','incompatible_measurements':'Nieporównywalne pomiary'}[row['status']]
        vals=(title,number(row['windows'][0]['mean']),number(row['windows'][1]['mean']),number(row['change']),state)
        parts.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in vals)+'</tr>')
    parts.append('</table>')
    for scope,title in SCOPES.items():
        comparisons=[r for r in series['comparisons'] if r['scope']==scope]
        if not comparisons:continue
        parts.append('<h3>'+title+'</h3><div style="overflow:auto"><table><tr>'+''.join('<th>'+v+'</th>' for v in ('Wariant','Porównanie z','Pomiar','Różnica pełnego odczytu [p.p.]','CER · różnica','Poprawione / pogorszone','Stan'))+'</tr>')
        for row in comparisons:
            pair=row.get('paired') or {};a=row.get('baseline') or {}
            point='Epoka '+str(row['epoch']) if row['axis']=='epoch' else 'Aktualizacje '+str(a.get('optimizer_updates','—'))
            vals=(label(row['node']),label(row['control']),point,number(row.get('exact_change_pp')),number(row.get('cer_change')),
                  f'{pair.get("improved","—")} / {pair.get("worsened","—")}',STATUS[row['status']])
            parts.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in vals)+'</tr>')
        parts.append('</table></div>')
    from .dynamic_mz_history import load as load_decisions,html as decision_html
    for node in series['plan']:
        result=series['nodes'].get(node['id'],{})
        parts.append('<details><summary>'+escape(label(node))+'</summary>')
        parts.append('<p>Czas: '+number(result.get('elapsed_seconds'))+' s · Przyjęte obrazy: '+str(result.get('accepted_images',0))+'</p>')
        if result.get('dynamic_root'):
            root=data.inside(record['root'],result['dynamic_root'])
            detail=load_decisions(dict(id=result['run_id'],output_dir=str(root.parent)))
            parts.append(decision_html(detail))
            audits=[native.read(p) for p in sorted((root/'runtime_audits').glob('*.json'))]
            parts.append('<details><summary>Zmiany obrazu w YOLO</summary><pre>'+escape(__import__('json').dumps(audits,ensure_ascii=False,indent=2))+'</pre></details>')
        parts.append('</details>')
    return ''.join(parts)
