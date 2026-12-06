"""Twelve evidence-backed drafts and a read-only export of the same graph facts."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import csv
import json
import shutil
import uuid
import copy
from .run_evidence import file_sha
from .evidence_audit import _write_csv


def export_reader_training_figure(run, label, destination):
    """Print-sized native projection of saved CSV, never a new training result."""
    from .training_report import TrainingReportGenerator
    import math
    best=run['best'];proof=best['proof'];path=Path(destination)
    if path.exists():raise FileExistsError(path)
    if best['status']!='VERIFIED':raise ValueError('UNVERIFIED_CHECKPOINT_EPOCH')
    for item in proof.values():
        if file_sha(item['source_path'])!=item['file_sha256']:raise ValueError('TRAINING_SOURCE_CHANGED')
    csv_path=Path(proof['results_csv']['source_path'])
    if path.resolve().is_relative_to(csv_path.parent.resolve()):raise ValueError('EXPORT_INSIDE_TRAINING_SOURCE')
    rows=TrainingReportGenerator._read_results_csv(csv_path);number=TrainingReportGenerator._to_float
    epochs=[number(row.get('epoch')) for row in rows]
    if not rows or any(e is None or not math.isfinite(e) for e in epochs) or best['best_epoch'] not in epochs:
        raise ValueError('TRAINING_EPOCH_NOT_IN_CSV')
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    specs=[('Strata lokalizacji — uczenie i walidacja','Strata (mniejsza = lepsza)',[
        ('Uczenie','train/box_loss','#1261a0'),('Walidacja','val/box_loss','#c45911')]),
        ('Jakość na zbiorze walidacyjnym','mAP50–95 (większa = lepsza)',[
        ('Ramki','metrics/mAP50-95(B)','#1261a0'),('Narożniki','metrics/mAP50-95(P)','#27823b')])]
    fig,axes=plt.subplots(2,1,figsize=(10.5,8),dpi=160,layout='constrained');curves=[]
    try:
        fig.suptitle(label+' — rzeczywisty przebieg treningu',fontsize=21,fontweight='bold')
        for ax,(title,y_label,lines) in zip(axes,specs):
            present=0
            for caption,key,color in lines:
                values=[number(row.get(key)) for row in rows]
                points=[(e,v) for e,v in zip(epochs,values) if v is not None and math.isfinite(v)]
                if not points:continue
                ax.plot([p[0] for p in points],[p[1] for p in points],label=caption,color=color,lw=1.8)
                curves.append(dict(column=key,points=len(points),first_epoch=points[0][0],last_epoch=points[-1][0]));present+=1
            if not present:raise ValueError('NO_RECORDED_TRAINING_CURVE')
            ax.axvline(best['best_epoch'],color='#9b287b',ls='--',lw=1.6,label='Wybrane wagi: epoka '+str(best['best_epoch']))
            ax.set_title(title,fontsize=16);ax.set_xlabel('Epoka',fontsize=14);ax.set_ylabel(y_label,fontsize=14)
            ax.grid(alpha=.22);ax.legend(fontsize=13,loc='best');ax.tick_params(labelsize=13)
        path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,facecolor='white',dpi=160)
    finally:plt.close(fig)
    return dict(kind='NATIVE_TRAINING_CSV_FIGURE',model=label,best_epoch=best['best_epoch'],proof=proof,curves=curves,
                figure_sha256=file_sha(path),inference_performed=False)


def _reader_image_board(images, labels, title, notes, destination, *, horizontal=False):
    """Layout only: images have already been verified/rendered by native readers."""
    from PIL import Image,ImageDraw,ImageFont
    import textwrap
    path=Path(destination)
    if path.exists():raise FileExistsError(path)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',26)
    heading=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',31)
    wrapped=['\n'.join(textwrap.wrap(str(line),width=95)) for line in notes if line]
    head=65+sum(35*len(line.splitlines()) for line in wrapped)
    sizes=[]
    for im in images:
        maximum=(660,550) if horizontal else (1340,920) if len(sizes)==0 else (1100,240)
        scale=min(maximum[0]/im.width,maximum[1]/im.height)
        sizes.append((max(1,round(im.width*scale)),max(1,round(im.height*scale))))
    height=head+(max(h for _,h in sizes)+70 if horizontal else sum(h+70 for _,h in sizes))+25
    board=Image.new('RGB',(1400,height),'white');draw=ImageDraw.Draw(board)
    try:
        draw.text((30,15),title,font=heading,fill='#162a3b');y=65
        for line in wrapped:
            draw.multiline_text((30,y),line,font=font,fill='#253647',spacing=4);y+=35*len(line.splitlines())
        y=head
        for i,(im,size,label) in enumerate(zip(images,sizes,labels)):
            x=30+i*700 if horizontal else (1400-size[0])//2
            draw.text((30+i*700 if horizontal else 30,y),label,font=font,fill='#162a3b')
            scaled=im.resize(size,Image.Resampling.LANCZOS)
            board.paste(scaled,(x+(660-size[0])//2 if horizontal else x,y+45));scaled.close()
            if not horizontal:y+=size[1]+70
        path.parent.mkdir(parents=True,exist_ok=True);board.save(path)
    finally:board.close()


def export_reader_augmentation_figure(row, dataset, destination):
    """One saved, identity-verified original/synthetic pair with training labels."""
    from .augmentation_evidence import load_pair_images
    if row['status']!='VERIFIED_PAIR':raise ValueError('UNVERIFIED_AUGMENTATION_PAIR')
    if any(Path(destination).resolve().is_relative_to(Path(v['path']).parent.resolve()) for v in row['files'].values() if v.get('path')):
        raise ValueError('EXPORT_INSIDE_AUGMENTATION_SOURCE')
    pictures,statuses=load_pair_images(row,dataset,overlays=True)
    try:
        _reader_image_board(pictures,['Oryginał' if dataset['role']=='plate' else 'Wycinek źródłowy','Zapisany syntetyk'],
            dataset['label']+' — materiał treningowy',
            ['Obrysy przedstawiają zapisane etykiety treningowe.','DAY/NIGHT oznacza profil przekształcenia; syntetyk nie jest nową niezależną sceną.'],destination,horizontal=True)
    finally:
        for image in pictures:image.close()
    return dict(kind='NATIVE_AUGMENTATION_PAIR',variant=dataset['label'],files=row['files'],label_statuses=statuses,
                figure_sha256=file_sha(destination),generated_synthetic_images=False,inference_performed=False)


def _reader_character_view(crop, record):
    """Show persisted detections/order on a verified MT crop; no OCR or sorting."""
    from PIL import Image,ImageDraw,ImageFont
    detections=record['characters'];ordered=record['reading']['ordered_predictions']
    order={c['index']:c['reading_index'] for c in ordered}
    scale=min(1100/crop.width,220/crop.height)
    size=(max(1,round(crop.width*scale)),max(1,round(crop.height*scale)))
    view=Image.new('RGB',(size[0],size[1]+74),'white')
    scaled=crop.resize(size,Image.Resampling.LANCZOS);view.paste(scaled,(0,74));scaled.close()
    draw=ImageDraw.Draw(view);font=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',23);labels=[]
    for c in detections:
        x1,y1,x2,y2=c['bbox'];box=(x1*scale,y1*scale+74,x2*scale,y2*scale+74)
        used=c['index'] in order;color='#f0a000' if used else '#888888'
        draw.rectangle(box,outline=color,width=2)
        label=(str(order[c['index']])+':' if used else '')+c['character']
        x=max(0,min(box[0],size[0]-draw.textlength(label,font=font)-3));y=max(0,box[1]-29)
        bounds=draw.textbbox((x,y),label,font=font,stroke_width=2)
        while y>=26 and any(bounds[0]<b[2] and bounds[2]>b[0] and bounds[1]<b[3] and bounds[3]>b[1] for b in labels):
            y-=26;bounds=draw.textbbox((x,y),label,font=font,stroke_width=2)
        labels.append(bounds)
        draw.text((x,y),label,font=font,fill='#111111',stroke_width=2,stroke_fill='white')
    return view


def export_reader_case_figure(report, row, verified_mz, destination, *, include_characters=False):
    """The existing Q8 geometry/crop renderer, formatted for the reader export."""
    from ..ranking.e2e_case_images import render_case
    from ..ranking.e2e_case_evidence import CATEGORY_LABELS,observed_category
    if Path(destination).resolve().is_relative_to(Path(report['protocol']['source_root']).resolve()):
        raise ValueError('EXPORT_INSIDE_EVALUATION_SOURCE')
    scene,crop,note,proof=render_case(report,row,verified_mz,simple=True)
    category=observed_category(row);score=row.get('scoring') or {};gt=score.get('ground_truth')
    gt_label=str(gt) if gt is not None else 'poza oceną tekstu' if category=='UNREADABLE_GT' else 'brak przypisanego wzorca'
    prediction=row.get('prediction');text='brak odczytu' if prediction=='' else str(prediction) if prediction is not None else 'brak zapisu'
    images=[scene]+([crop] if crop is not None else [])
    geometry=proof.get('geometry',{});legend=geometry.get('legend') or 'Turkus: GT. Pomarańczowy: MT, jeżeli istnieje przypisana detekcja.'
    if not isinstance(legend,str):legend='Turkus: GT. Pomarańczowy: MT, jeżeli istnieje przypisana detekcja.'
    labels=['Oryginalna fotografia']+([note.replace('Prawy obraz: ','')] if crop is not None else [])
    characters=None;character_note=None
    if include_characters:
        index=row.get('prediction_index')
        record=next((d for s in report['pairs'][row['pair']] if s['scene_sha256']==row['scene_sha256']
                     for d in s['detections'] if d['mt']['index']==index),None) if index is not None else None
        if record is not None and proof.get('crop',{}).get('kind')=='MT_RECTIFICATION_PIXEL_VERIFIED':
            characters=dict(detections=copy.deepcopy(record['characters']),ordered_predictions=copy.deepcopy(record['reading']['ordered_predictions']),
                            record_sha256=record.get('record_sha256'),status='RECORDED_MT_CROP',inference_performed=False)
            character_note='MZ: '+str(len(characters['detections']))+' zapisanych detekcji znaków; kolejność: '+(' '.join(c['character'] for c in characters['ordered_predictions']) or 'brak znaków')
            if characters['detections']:
                images.append(_reader_character_view(crop,record));labels.append('Wykryte znaki MZ — numer etykiety oznacza zapisaną kolejność odczytu')
        else:
            characters=dict(status='N/A',reason='Brak powiązanego, zweryfikowanego wycinka MT; nie podstawiono znaków z GT.')
            character_note='Znaki MZ tego wycinka: N/A — brak powiązanego wycinka modelu.'
    try:
        _reader_image_board(images,labels,row['pair'].replace('__',' + ')+' — '+str(row.get('domain') or ''),
            [CATEGORY_LABELS.get(category,category),'GT: '+gt_label+'     Odczyt modelu: '+text,legend,character_note],destination)
    finally:
        for image in images:image.close()
    return dict(kind='NATIVE_EVAL396_CASE',category=category,ground_truth=gt,prediction=prediction,
                crop_caption=note,proof=proof,characters=characters,figure_sha256=file_sha(destination),inference_performed=False)

TITLES = [
 'Na jakich danych uczono poszczególne MT?',
 'Na czym dostrajano MZ-DAY i MZ-NIGHT; czym różniły się dane?',
 'Czy rozłączność objęła wcześniejsze treningi i EVAL396?',
 'Jakie to dokładnie modele i z jakich wag powstały?',
 'Jak trenowano modele i jak wybierano best.pt?',
 'Czy n/s różniły się wyłącznie rozmiarem sieci?',
 'Skąd EVAL396, MT500 i FINAL176; jak trudne są fotografie?',
 'Dlaczego Exact Match jest niski?',
 'Gdzie zobaczyć rzeczywiste poprawne i błędne przypadki?',
 'Jak uzupełnić niekompletny test F6?',
 'Jaki wynik widział użytkownik telefonu i po jakim czasie?',
 'Jak udostępnić EVAL396 z GT do niezależnego przeglądania?']
STATUS_LABELS={'SUPPORTED':'POTWIERDZONE','PARTIAL':'CZĘŚCIOWE','NEW_TEST_REQUIRED':'NOWY_POMIAR'}


def _safe(v): return 'N/A' if v is None else str(v)


def build_questions(graph,sources):
    audit=sources.get('audit') or {'runs':[],'datasets':{},'comparisons':[]}
    index=graph.get('index',{});labels=index.get('labels',{});nodes=graph['nodes'];refs=graph['evidence'];answers=[]
    def add(number,ids,claims,checks,gaps,chapter,measurement=False):
        ids=list(dict.fromkeys(i for i in ids if i in nodes))
        evidence=list(dict.fromkeys(r for i in ids for r in nodes[i]['evidence']))
        unavailable=[refs[r] for r in evidence if refs[r]['status']!='AVAILABLE']
        checks=dict(checks,available_evidence=bool(evidence) and not unavailable)
        if unavailable:gaps=list(gaps)+[e['reason'] if not e['source_path'] else e['status']+': '+Path(e['source_path']).name for e in unavailable]
        status='SUPPORTED' if all(checks.values()) else 'NEW_TEST_REQUIRED' if measurement else 'PARTIAL'
        rows=[]
        for n,claim in enumerate(claims):
            ids_for_claim=list(dict.fromkeys(i for i in claim.pop('nodes',ids) if i in nodes))
            eids=list(dict.fromkeys(r for i in ids_for_claim for r in nodes[i]['evidence']))
            rows.append(dict(id=f'q{number}-claim{n+1}',text=claim['text'],node_ids=ids_for_claim,evidence=eids,unit=claim.get('unit'),numerator=claim.get('numerator'),denominator=claim.get('denominator')))
        if not rows:rows=[dict(id=f'q{number}-claim1',text='Brak wystarczającego zachowanego materiału do odpowiedzi liczbowej.',node_ids=ids,evidence=evidence,unit=None,numerator=None,denominator=None)]
        answers.append(dict(number=number,title=TITLES[number-1],status=status,status_label=STATUS_LABELS[status],node_ids=ids,claims=rows,checks=checks,gaps=list(dict.fromkeys(gaps)),chapter=chapter,
            draft=' '.join(r['text'] for r in rows),thesis_draft=' '.join(r['text'] for r in rows),text_status='AUTO_DRAFT_REQUIRES_AUTHOR_REVIEW'))
    machine=sources.get('training_machine')
    datasets=audit['datasets'];runs=audit['runs'];dids=index.get('datasets',{});rids=index.get('runs',{});mids=index.get('models',{})
    for number,target in [(1,'plate'),(2,'char')]:
        selected=[r for r in runs if r['training_target']==target];keys=list(dict.fromkeys(r['dataset_audit_key'] for r in selected));claims=[]
        for key in keys:
            data=datasets[key];table={(r['split'],r['kind']):r for r in data['summary']}
            def row(split,kind):return table.get((split,kind),{})
            unit='zdjęć scen' if target=='plate' else 'cropów tablic';annotations='tablic' if target=='plate' else 'znaków'
            model_names=', '.join(labels.get(r['run_id'],r['run_id']) for r in selected if r['dataset_audit_key']==key)
            claims.append(dict(text=f"{model_names}: train {_safe(row('train','original').get('files'))} oryginalnych {unit} i {_safe(row('train','synthetic').get('files'))} syntetyków; val/test {_safe(row('val','original').get('files'))}/{_safe(row('test','original').get('files'))}. Train zawiera {_safe(row('train','original').get('annotation_rows'))} oryginalnych i {_safe(row('train','synthetic').get('annotation_rows'))} syntetycznych etykiet {annotations}; val/test mają {_safe(row('val','original').get('annotation_rows'))}/{_safe(row('test','original').get('annotation_rows'))} etykiet. Unikalne źródłowe SHA w train: {_safe(row('train','original').get('unique_source_scenes'))}; nierozpoznane źródła: {_safe(row('train','original').get('unresolved_sources'))}.",nodes=[dids.get(key)],unit='image/crop files and annotation rows'))
        ids=[dids.get(k) for k in keys]+[i for i,n in nodes.items() if n['group']==('MT' if target=='plate' else 'MZ') and i.startswith(('augmentation:','gt_inspection:','gt_record:'))]
        for nid in ids:
            if nid and nid.startswith('augmentation:'):
                claims.append(dict(text=nodes[nid]['summary'],nodes=[nid],unit='synthetic artifact / profile'))
        complete=bool(keys) and all(datasets[k]['status']=='VERIFIED' for k in keys)
        domains=bool(keys) and all(str(r.get('real_scene_domain') or '').upper() in {'DAY','NIGHT'} for k in keys for r in datasets[k]['records'] if r['kind']=='original')
        upstream=bool(keys) and all(datasets[k].get('upstream') not in (None,'UNKNOWN') for k in keys)
        gaps=['Po audytach obu maszyn nadal nie ustalono pierwotnej akwizycji przed SAMPLE_10K ani pełnej semantycznej weryfikacji wszystkich etykiet.'] if machine else ['Pierwotna akwizycja i pełny dziennik ręcznych korekt nie zostały ustalone na tej maszynie; druga maszyna nie była audytowana.']
        if machine:ids += ['machine:'+('mt' if number==1 else 'mz')]+(['machine:recovery'] if number==2 else [])
        if number==2:gaps+=['DAY/NIGHT oznacza profil syntetycznej transformacji, nie potwierdzoną domenę wszystkich oryginałów.','Zapisano profil/seed; brak pełnej jednostkowej historii wartości losowanych.']
        add(number,ids,claims,dict(dataset_snapshots=complete,primary_acquisition=upstream,real_scene_domains=domains if number==2 else True),gaps,4)
    cohort=sources.get('cohorts');ids=['audit:independence']+(['machine:overlap']+[i for i in nodes if i.startswith('machine:mz_duplicate:')] if machine else []);claims=[]
    if cohort:
        cross={r['sha256'] for d in cohort['datasets'].values() for r in d['cross_split']}
        claims.append(dict(text=f"W zachowanych zbiorach MT występuje {len(cross)} różnych grup SHA obecnych w wielu splitach. Ten sam konflikt może występować w kopiach wariantów.",nodes=ids,unit='unique cross-split source SHA',numerator=len(cross)))
        populations={p['name'] for p in cohort['populations'] if p.get('proof')}
        for row in cohort['overlaps']:
            if row['left'] in populations and row['right'] in populations:
                claims.append(dict(text=f"Przecięcie {row['left']} ↔ {row['right']}: {row['exact_source_overlap']} identycznych źródłowych SHA.",nodes=ids,unit='exact source SHA',numerator=row['exact_source_overlap']))
    add(3,ids,claims,dict(native_overlap_table=bool(cohort),upstream_fully_known=bool(datasets) and all(d.get('upstream') not in (None,'UNKNOWN') for d in datasets.values())),
        ['Exact SHA i porównanie zachowanych manifestów nie dowodzą pełnej niezależności rodzin ujęć ani danych zewnętrznego pretrainingu.','EVAL396 służy porównaniu/ocenie modeli; nie należy ogłaszać niezależnego końcowego holdoutu.'],4)
    claims=[]
    for r in runs:
        arch=sources.get('architectures',{}).get(r['run_id'],{})
        claims.append(dict(text=f"{labels.get(r['run_id'],r['run_id'])}: {arch.get('declared_initial_architecture') or 'architektura nieustalona'}, zadanie {r['requested'].get('task','nieustalone')}, run {r['run_id']}; rodzic {labels.get(r.get('parent_run_id'),r.get('parent_run_id') or 'wagi początkowe')}. Zapis architektury: {arch.get('summary_line') or 'brak pełnego podsumowania logu'}.",nodes=[mids.get(r['run_id'])],unit='model'))
    # Eight is the declared scope of this study, never a replacement for the observed run count.
    add(4,list(mids.values()),claims,dict(required_study_models=len(runs)==8,weight_bindings=bool(runs) and all(r['input_checkpoint']['status']==r['output_checkpoint']['status']=='VERIFIED' for r in runs),architecture_records=bool(runs) and all(sources.get('architectures',{}).get(r['run_id'],{}).get('declared_initial_architecture') for r in runs),parent_bindings=all(not r.get('parent_run_id') or any(p['run_id']==r['parent_run_id'] and p['output_checkpoint'].get('sha256')==r['input_checkpoint'].get('sha256') and r['input_checkpoint'].get('sha256') for p in runs) for r in runs)),
        ['Identyfikacja wag i genealogii nie ustala całego zbioru zewnętrznego pretrainingu.'],5)
    claims=[]
    for r in runs:
        effective=r['effective'];best=r['best']
        line=f"{labels.get(r['run_id'],r['run_id'])}: {_safe(r['epochs_executed'])} epok, best {_safe(best.get('best_epoch'))}, optimizer {_safe(effective.get('optimizer'))}, LR {_safe(effective.get('lr0'))}, batch {_safe(r['requested'].get('batch'))}, imgsz {_safe(r['requested'].get('imgsz'))}."
        if r['best_epoch_conflict']:line+=f" Historyczny snapshot best={r['historical_best_epoch']} różni się od odtworzonej epoki checkpointu."
        claims.append(dict(text=line,nodes=[rids.get(r['run_id'])],unit='epoch',numerator=best.get('best_epoch'),denominator=r['epochs_executed']))
    add(5,list(rids.values())+([i for i in nodes if i.startswith('machine:run:')] if machine else []),claims,dict(run_records=bool(runs),effective_parameters=bool(runs) and all(r['effective']['status']=='VERIFIED' for r in runs),best_epochs=bool(runs) and all(r['best']['status']=='VERIFIED' for r in runs),curves=bool(runs) and all(r['curves'] for r in runs)),
        ['Parametry żądane i faktycznie odczytane z logu są odrębnymi informacjami. Rekonstrukcja best nie zmienia starego snapshotu.'],5)
    claims=[];selected_ids=[];pair_checks=[]
    for role in ('MT','MZ'):
        nr=next((r for r in runs if labels.get(r['run_id'])==role+'-n'),None);sr=next((r for r in runs if labels.get(r['run_id'])==role+'-s'),None)
        if not nr or not sr:pair_checks.append(False);continue
        ids_={nr['run_id'],sr['run_id']};comp=[r for r in audit['comparisons'] if {r['left_run'],r['right_run']}==ids_]
        pair_checks.append(bool(comp));different=[r['parameter'] for r in comp if r['comparison']=='DIFFERENT'];unknown=[r['parameter'] for r in comp if r['comparison']=='UNKNOWN']
        selected_ids.extend(rids[r] for r in ids_)
        claims.append(dict(text=f"{role}-n/s: porównanie zachowanych warunków wykazuje różnice w {', '.join(different) or 'brak potwierdzonych różnic w dostępnych polach'}. Pola nieustalone: {', '.join(unknown) or 'brak w tej tabeli'}. Nie jest to dowód zmiany wyłącznie liczby parametrów.",nodes=[rids[r] for r in ids_],unit='native protocol comparison'))
    add(6,selected_ids,claims,dict(native_comparisons=len(pair_checks)==2 and all(pair_checks)),['Wyniki dotyczą konkretnych uzyskanych modeli i ich procedur; nie stanowią automatycznie pełnej ablacji n/s.'],5)
    package=sources.get('package');claims=[];ids=['cohort:eval396']+[i for i in nodes if i.startswith('cohort:')]
    if package:
        c=package['counts'];ch=package['characteristics']
        claims.append(dict(text=f"EVAL396 obejmuje {c['images']} scen, {c['plates']} tablic GT, {c['ocr_eligible']} pełnych tekstów i {c['unreadable']} nieczytelnych GT. Domeny: {json.dumps(ch['domains'],ensure_ascii=False)}. Mediana wysokości bbox w oryginalnych pikselach: {ch['bbox_height_px']['median']} px.",nodes=['package:eval396','cohort:eval396'],unit='scene / plate / source pixel',denominator=c['images']))
    if cohort:
        for p in cohort['populations']:
            if p.get('proof'):
                linked=[nid for nid in ids if nid in nodes and any(refs[e]['source_path']==str(Path(p['proof']['source_path']).resolve()) for e in nodes[nid]['evidence'])]
                claims.append(dict(text=f"Zachowany manifest {p['name']} zawiera {len(p['records'])} identyfikatorów scen.",nodes=linked,unit='declared scene identity',denominator=len(p['records'])))
    add(7,ids+['package:eval396'],claims,dict(cohort_manifests=bool(cohort),eval_characteristics=bool(package),primary_acquisition=bool(package) and package['characteristics']['acquisition_origin']!='UNKNOWN',difficulty_adjudicated=bool(package) and package['characteristics']['visual_difficulty_labels']!='NOT_ADJUDICATED'),
        ['Pierwotna akwizycja i pełna historia decyzji selekcyjnych nie wynikają z końcowego GT.','Trudność opisują zachowane cechy i przykłady; pełne etykiety przyczynowe/warunków wymagają osobnej kwalifikacji.'],4)
    campaign=sources.get('campaign');paired=sources.get('paired');claims=[];ids=list(index.get('pairs',{}).values())+['paired:gt_crop_e2e']+[nid for mapping in index.get('categories',{}).values() for nid in mapping.values()]
    if campaign:
        from ..ranking.e2e_eval_report import summary_rows
        from ..ranking.e2e_case_evidence import cases
        for row in summary_rows(campaign,'ALL'):
            pid=row['pair'];matrix=[r for r in (paired or {}).get('matrix',[]) if r['pair']==pid]
            gt_correct=sum(r['plates'] for r in matrix if r['gt_crop_correct']) if matrix else None
            body=f"{pid.replace('__',' + ')}: E2E {row['exact_matches']}/{row['plates']}, micro-CER {row['cer']:.2%}; na referencyjnych cropach GT {_safe(gt_correct)}/{row['plates']} poprawnych tekstów."
            if matrix:body+=' Macierz (GT-crop poprawny, E2E poprawny → liczba): '+', '.join(f"{int(r['gt_crop_correct'])}/{int(r['e2e_correct'])} → {r['plates']}" for r in matrix)+'.'
            claims.append(dict(text=body,nodes=[index['pairs'][pid],'paired:gt_crop_e2e'],unit='readable plate',numerator=row['exact_matches'],denominator=row['plates']))
    causal=bool(paired) and bool([r for r in paired['records'] if r.get('failure')]) and all(r.get('geometry_cause') not in (None,'UNKNOWN') for r in paired['records'] if r.get('failure'))
    add(8,ids,claims,dict(native_e2e=bool(campaign),paired_gt_crop=bool(paired),causes_adjudicated=causal),
        ['Kategorie błędów i macierz wskazują obserwowane różnice, nie dowodzą ich przyczyny.','Różnica GT-crop–E2E nie może zostać w całości przypisana rektyfikacji, a różnica bazowy–DAY/NIGHT samej augmentacji.'],6)
    examples=sources.get('examples',[]);ids=[i for i in nodes if i.startswith('case:')]
    claims=[dict(text=f"Zachowano {len(examples)} plansz rzeczywistych scen EVAL396; {sum(bool(r.get('gt_crop_available')) for r in examples)} wskazuje dostępny crop GT. Rozkład plansz: {json.dumps(dict(Counter(r['pair'] for r in examples)),ensure_ascii=False)}. Każda plansza ma indeks sceny, tablicy, pary modeli i SHA oraz przejście do natywnego przypadku.",nodes=ids,unit='real scene example',numerator=len(examples))] if examples else []
    add(9,ids,claims,dict(real_examples=bool(examples),case_navigation=bool(campaign),source_images=all(r.get('figure_sha256') for r in examples)),['Przykłady pochodzą z jawnego natywnego katalogu kategorii; nie zastępują metryk całej kohorty.'],6)
    f6=sources.get('f6');ids=[i for i in nodes if nodes[i]['group']=='F6'];claims=[]
    report=(f6 or {}).get('report',{});rows=report.get('rows',[]);display=(report.get('display_evidence') or {}).get('summary',{})
    physical=report.get('physical_acceptance') or {}
    physical_ok=isinstance(physical,dict) and physical.get('status')=='PASS' and bool(physical.get('operator')) and physical.get('source_archive_sha256')==report.get('source_archive_sha256')
    all_known=bool(rows) and all(r.get('status') in {'MEASURED','SYSTEM_FAILURE'} for r in rows)
    if f6:claims=[dict(text=f"Zachowany raport F6 ma {len(rows)} ekspozycji. FIRST: {json.dumps(f6['first_counts'],ensure_ascii=False)}. To nie jest kompletna globalna ocena ani dowód końcowego wyniku ekranu.",nodes=ids,unit='exposure',denominator=len(rows))]
    add(10,ids,claims,dict(full_source_coverage=all_known,bound_physical_acceptance=physical_ok),['Brak pełnego nowego pomiaru przyjętego po TECHNICAL5. Nie uzupełniono N/A zerami ani sukcesami.'],6,measurement=True)
    add(11,ids,[dict(text='Nie ma przyjętego kompletnego empirycznego zapisu końcowego odczytu, konsensusu i czasu dla pełnej kohorty. Implementacja f6_display_v1 i testy hosta nie zastępują tej obserwacji.',nodes=ids,unit='rendered reading / monotonic time')],
        dict(complete_display=display.get('evidence_complete') is True,bound_physical_acceptance=physical_ok),['Wymagany fizyczny odbiór TECHNICAL5 i nowy kompletny F6. Graf nie uruchamia tych testów.'],6,measurement=True)
    claims=[];dist=sources.get('distribution') or {};receipt=sources.get('distribution_test') or {}
    if package:
        c=package['counts'];claims=[dict(text=f"Pakiet .alprdataset zawiera {c['images']} scen, {c['plates']} tablic GT i {c['characters']} znaków; można otworzyć go w istniejącym Z4. Pakiet referencyjny i pełne predykcje E2E są odrębnymi artefaktami.",nodes=['package:eval396'],unit='portable reference scenes',denominator=c['images'])]
    handoff=(sources.get('closure') or {}).get('q12')
    if handoff:
        claims.append(dict(text=nodes['closure:q12']['summary'],nodes=['closure:q12'],unit='verified original archive / author statement'))
        add(12,['package:eval396','closure:q12'],claims,dict(reference_package=bool(package),distribution_integrity=handoff.get('zip_crc')=='PASS' and handoff.get('inner_manifest')=='PASS',same_reference=handoff.get('reference_package_sha256')==(package or {}).get('sha256'),author_launch_recorded=handoff.get('author_launch',{}).get('status')=='AUTHOR_REPORTED'),
            ['Uruchomienie jest deklaracją autora; nie wiąże dokładnej uruchomionej kopii po SHA. Oryginalną integralną paczkę zweryfikowano osobno.','Przekazanie i odbiór przez promotora nie zostały zarejestrowane. Osobny test Windows 11 nie jest warunkiem Q12.'],6)
    else:
        gaps=['Nie zarejestrowano jeszcze potwierdzenia uruchomienia ani integralnej kopii do przekazania.']
        if dist:claims.append(dict(text=nodes['distribution:windows']['summary'],nodes=['distribution:windows'],unit='distribution receipt'))
        add(12,['package:eval396','distribution:windows'],claims,dict(reference_package=bool(package),distribution_integrity=dist.get('integrity_verified') is True,launch_recorded=False),gaps,6)
    if sources.get('preparation_history'):
        links={1:['history:base_preparation','history:base_pool'],2:['history:base_preparation','history:base_pool','history:pz2'],
               3:['history:base_preparation','history:mt_exclusions'],7:[i for i in nodes if i.startswith('history:') and i not in {'history:base_preparation','history:base_pool','history:pz2'}]}
        for number,ids in links.items():
            q=answers[number-1];q['node_ids']=list(dict.fromkeys(q['node_ids']+[i for i in ids if i in nodes]))
            q['checks']['preparation_records']=all(sources['preparation_history']['checks'].values())
            if not q['checks']['preparation_records']:q['status']='PARTIAL'
    from .research_answer_tables import present_answers
    return present_answers(answers,graph,sources)


def _link(path,label):
    return '['+label.replace('[','(').replace(']',')')+'](<'+str(path).replace('\\','/')+'>)'


def q8_operator_store(graph,sources,repo_root=None):
    """Read only the current operator layer; no schema writes or inferred assessments."""
    campaign=sources.get('campaign')
    action=next((a for a in graph.get('nodes',{}).get('closure:q8',{}).get('actions',[]) if a['kind']=='q8_review'),None)
    if not campaign or not action:return None
    index=Path(action['args']['review_index']).resolve()
    expected=next((e['sha256'] for e in graph['evidence'].values() if e.get('source_path') and Path(e['source_path']).resolve()==index),None)
    if not expected or file_sha(index)!=expected:raise ValueError('Q8_INDEX_SHA_CHANGED')
    from ..ranking.e2e_case_evidence import Q8ReviewStore,q8_review_directory
    root=Path(repo_root or sources.get('paths',{}).get('repo_root') or Path(__file__).resolve().parents[2])
    return Q8ReviewStore(index,q8_review_directory(root,index),campaign,readonly=True)


def export_answers(graph,sources,output_root,*,question_ids=None,progress=None,cancel=None,copy_sources=True,q8_review_root=None):
    root=Path(output_root).resolve();questions=[q for q in graph['questions'] if question_ids is None or q['number'] in question_ids]
    if not questions:raise ValueError('NO_QUESTIONS_SELECTED')
    source_roots=[Path(d['path']).resolve() for d in (sources.get('audit') or {}).get('datasets',{}).values()]
    source_roots += [Path(r['source_run']['output_dir']).resolve() for r in (sources.get('audit') or {}).get('runs',[])]
    if sources.get('campaign'):source_roots += [Path(p).resolve() for p in sources['campaign']['protocol'].get('protected_roots',[])]+[Path(sources['campaign']['run_dir']).resolve()]
    if any(root.is_relative_to(p) for p in source_roots):raise ValueError('EXPORT_INSIDE_HISTORICAL_SOURCE')
    selected_nodes=list(dict.fromkeys(n for q in questions for n in q['node_ids']))
    selected_nodes+=list(dict.fromkeys(e['source'] for e in graph['relations'] if e['target'] in selected_nodes and e['target'].startswith('category:') and e['source'].startswith('case:') and e['source'] not in selected_nodes))
    relevant=list(dict.fromkeys([e for q in questions for c in q['claims'] for e in c['evidence']]+[e for n in selected_nodes for e in graph['nodes'][n]['evidence']]))
    def check():
        if cancel is not None and cancel.is_set():raise InterruptedError('Eksport anulowany')
    def validate():
        for eid in relevant:
            check();e=graph['evidence'][eid]
            if e['status']=='AVAILABLE' and file_sha(e['source_path'])!=e['sha256']:raise ValueError('EVIDENCE_CHANGED_BEFORE_EXPORT: '+str(e['source_path']))
    validate();export_name='answers_12q_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8];stage=root/(export_name+'.partial');stage.mkdir(parents=True,exist_ok=False)
    try:
        for directory in ('nodes','tables','figures','sources','claims'): (stage/directory).mkdir()
        operator_review=None
        if any(q['number']==8 for q in questions):
            store=q8_operator_store(graph,sources,q8_review_root)
            if store is not None:
                from ..ranking.e2e_case_evidence import export_q8_review,q8_summary_text,Q8_REVIEW_INSTRUCTIONS
                operator_review=export_q8_review(store,sources['campaign'],sources.get('verified_mz'),stage,cancel=cancel)
                graph=copy.deepcopy(graph)
                q8=next(q for q in graph['questions'] if q['number']==8)
                q8['operator_review']=operator_review
                q8['gaps']=[g.replace('oceniane dwoma wyborami w Q8','oceniane jednym lub dwoma wyborami w Q8') for g in q8['gaps']]
                for nid,node in graph['nodes'].items():
                    if nid=='closure:q8' or nid.startswith('review:'):node['summary']=Q8_REVIEW_INSTRUCTIONS
                questions=[q for q in graph['questions'] if question_ids is None or q['number'] in question_ids]
        copies={};evidence_rows=[]
        mobile_paths={}
        for nid in selected_nodes:
            details=graph['nodes'][nid].get('details',{})
            if details.get('image_path_source'):
                check()
                from ..ranking.mobile_tv_bbox_evidence import open_image_path_source,export_image_path_examples
                source=open_image_path_source(details['image_path_source'])
                relative='sources/'+nid.replace(':','_')
                export_image_path_examples(source,details['selections'],stage/relative)
                mobile_paths[nid]=relative+'/README.md'
        for eid in relevant:
            check();e=graph['evidence'][eid];path=Path(e['source_path']) if e['source_path'] else None
            if copy_sources and e['status']=='AVAILABLE' and path.suffix.lower() in {'.png','.jpg','.jpeg','.svg','.csv','.json','.yaml','.yml','.md','.txt','.log'} and path.stat().st_size<=40*1024*1024:
                folder='figures' if path.suffix.lower() in {'.png','.jpg','.jpeg','.svg'} else 'tables' if path.suffix.lower()=='.csv' else 'sources'
                key=(str(path),e['sha256'])
                if key not in copies:
                    relative=folder+'/'+eid.split(':')[-1]+'_'+path.name;shutil.copy2(path,stage/relative)
                    if file_sha(stage/relative)!=e['sha256']:raise ValueError('COPY_SHA_MISMATCH')
                    copies[key]=relative
        def evidence_link(eid,base=''):
            e=graph['evidence'][eid]
            if e['status']!='AVAILABLE':return f"{e['status']}: {e['reason']}"
            copy=copies.get((e['source_path'],e['sha256']));target=base+copy if copy else e['source_path']
            return _link(target,Path(e['source_path']).name)
        for nid in selected_nodes:
            check();node=graph['nodes'][nid];filename=nid.replace(':','_')+'.md'
            body=['# '+node['title'],'',node['summary'],'','## Przebieg','']
            body += [f"- {step['actor']} / {step['certainty']}: {step['text']}" for step in node['steps']]
            for tab in node['details'].get('tables',[]):
                body += ['','## '+tab['title'],'','| '+' | '.join(tab['columns']+['Dowód'])+' |','|'+'---|'*(len(tab['columns'])+1)]
                for row in tab['rows']:
                    links='; '.join(_link(n.replace(':','_')+'.md',graph['nodes'][n]['title']) if n in selected_nodes else graph['nodes'][n]['title'] for n in row['node_ids'])
                    body.append('| '+' | '.join([str(c).replace('|','\\|').replace('\n',' ') for c in row['cells']]+[links])+' |')
            body += ['','## Dowody','']+[f"- {evidence_link(e,'../')} · {graph['evidence'][e]['method']} · rekord: `{graph['evidence'][e]['record']}`" for e in node['evidence']]
            body += ['','## Powiązania','']
            for edge in graph['relations']:
                other=edge['target'] if edge['source']==nid else edge['source'] if edge['target']==nid else None
                if other:body.append('- '+(_link(other.replace(':','_')+'.md',graph['nodes'][other]['title']) if other in selected_nodes else graph['nodes'][other]['title'])+' — '+edge['relation']+'; '+edge['basis'])
            (stage/'nodes'/filename).write_text('\n'.join(body)+'\n',encoding='utf-8')
        state_lines=['# Stan odpowiedzi na 12 pytań','','Status dotyczy wystarczalności zachowanych dowodów, nie automatycznego naukowego zatwierdzenia.','','| Nr | Pytanie | Status | Fakty i źródła | Braki |','|---:|---|---|---|---|']
        answer_lines=['# Robocze odpowiedzi dla promotora','','Tekst wymaga przeglądu autora. Fakty, mianowniki i odsyłacze pochodzą z tych samych rekordów co widok programu.']
        material=['# Materiał roboczy do rozdziałów 4–6','','Nie zmieniano tresc_pracy.tex. Akapity są propozycjami opartymi na wskazanych dowodach; miejsca częściowe wymagają weryfikacji autora.']
        for chapter in (4,5,6):
            material += ['',f'## Rozdział {chapter}','']
            for q in questions:
                if q['chapter']==chapter:
                    material += [f"### Pytanie {q['number']}: {q['title']}",q['thesis_draft'],_link('claims/'+q['thesis_claim_id']+'.md','Źródła tego akapitu'),('Do weryfikacji: ' if q['status']!='SUPPORTED' else 'Ograniczenie: ')+' '.join(q['gaps']),_link('01_ODPOWIEDZI_DO_PROMOTORA.md#pytanie-'+str(q['number']),'Odpowiedź i podstawa'),'']
                    if q['number']==8 and operator_review:
                        material += [q8_summary_text(operator_review),_link('04_Q8_OCENY_OPERATORA.md','Oceny operatora, mianowniki i rzeczywiste ilustracje'),'']
                    if q.get('mobile_image_node_ids'):
                        material += ['Tor mobilny jest osobnym badaniem. Poniższe ilustracje dokumentują zapisane wejścia i wyniki; nie ustalają częstości przyczyn ani wyniku widocznego bez dowodu ekranu.']
                        material += [_link(mobile_paths[nid],graph['nodes'][nid]['title']) for nid in q['mobile_image_node_ids'] if nid in mobile_paths]
        for q in questions:
            check();state_lines.append(f"| {q['number']} | {q['title']} | {q['status']} | [Odpowiedź i dowody](01_ODPOWIEDZI_DO_PROMOTORA.md#pytanie-{q['number']}) | {' '.join(q['gaps'])} |")
            answer_lines += ['',f"<a id=\"pytanie-{q['number']}\"></a>",f"## {q['number']}. {q['title']}",'',q['status_label']+'.']
            from .research_answer_tables import question_markdown
            answer_lines += ['',*question_markdown(q,graph,lambda path,label:_link(path,label))]
            if q.get('mobile_image_node_ids'):
                answer_lines += ['','### Osobne dowody z toru mobilnego','',
                    'Oryginał → kamera telefonu → obszar TV → tablica → zapis tekstowy. F5A i F6 pozostają osobne; obrazy telefonu nie są wynikami Desktop/EVAL396. Brakujące obrazy i brak dowodu wyświetlenia są jawne.']
                answer_lines += [_link(mobile_paths[nid],graph['nodes'][nid]['title']) for nid in q['mobile_image_node_ids'] if nid in mobile_paths]
            if q['number']==8 and operator_review:
                answer_lines += ['','### Osobna ocena jakościowa wybranych przykładów','',q8_summary_text(operator_review),
                                _link('04_Q8_OCENY_OPERATORA.md','Zestawienie ocen i rzeczywiste fotografie/wycinki'),
                                _link('sources/q8_operator_review.json','Źródło: spójny snapshot zapisu operatora')]
            for claim in q['claims']:
                links=[_link('nodes/'+nid.replace(':','_')+'.md',graph['nodes'][nid]['title']) for nid in claim['node_ids']]
                claim_body=['# '+claim['id'],'',claim['text'],'','Jednostka: '+str(claim['unit'])+'; licznik: '+str(claim['numerator'])+'; mianownik: '+str(claim['denominator']), '', '## Dowody', '']
                claim_body += ['- '+_link('../nodes/'+nid.replace(':','_')+'.md',graph['nodes'][nid]['title']) for nid in claim['node_ids']]
                claim_body += ['',*['- '+evidence_link(e,'../')+' · '+graph['evidence'][e]['status']+' · '+graph['evidence'][e]['method'] for e in claim['evidence']]]
                if not claim['evidence']:claim_body += ['UNKNOWN — brak zarejestrowanej podstawy liczbowej.']
                (stage/'claims'/(claim['id']+'.md')).write_text('\n'.join(claim_body)+'\n',encoding='utf-8')
                for eid in claim['evidence']:
                    e=graph['evidence'][eid]
                    for nid in claim['node_ids']:
                        if eid not in graph['nodes'][nid]['evidence']:continue
                        evidence_rows.append(dict(question=q['number'],claim_id=claim['id'],claim=claim['text'],node_id=nid,evidence_id=eid,source_path=e['source_path'],sha256=e['sha256'],actual_sha256=e.get('actual_sha256'),evidence_status=e['status'],method=e['method'],record=e['record'],unit=claim['unit'] or e['unit'],numerator=claim['numerator'] if claim['numerator'] is not None else e['numerator'],denominator=claim['denominator'] if claim['denominator'] is not None else e['denominator'],copy=copies.get((e['source_path'],e['sha256'])),reason=e['reason']))
            answer_lines += ['','Ograniczenia: '+' '.join(q['gaps'])]
            for table_index,tab in enumerate(q.get('tables',[]),1):
                _write_csv(stage/'tables'/f"q{q['number']:02d}_{table_index:02d}.csv",[dict(zip(tab['columns'],row['cells']),claim_ids=';'.join(row['claim_ids']),node_ids=';'.join(row['node_ids'])) for row in tab['rows']])
            if progress:progress(f"Odpowiedź {q['number']}")
        for name,lines in [('00_STAN_12_PYTAN.md',state_lines),('01_ODPOWIEDZI_DO_PROMOTORA.md',answer_lines),('02_MATERIAL_DO_PRACY.md',material)]: (stage/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        _write_csv(stage/'evidence_index.csv',evidence_rows)
        # These tables are projections of existing native records, not a second scoring engine.
        audit=sources.get('audit') or {}
        _write_csv(stage/'tables/native_dataset_summary.csv',[dict(dataset_id=d['dataset_id'],dataset_path=d['path'],**r) for d in audit.get('datasets',{}).values() for r in d['summary']])
        _write_csv(stage/'tables/native_comparisons.csv',audit.get('comparisons',[]))
        _write_csv(stage/'tables/native_overlaps.csv',(sources.get('cohorts') or {}).get('overlaps',[]))
        if sources.get('campaign'):
            from ..ranking.e2e_eval_report import summary_rows
            from ..ranking.e2e_case_evidence import cases
            _write_csv(stage/'tables/native_eval_summary.csv',summary_rows(sources['campaign']))
            _write_csv(stage/'tables/native_eval_gt_cases.csv',cases(sources['campaign'],readable_only=True,include_fp=False))
        (stage/'questions.json').write_text(json.dumps(questions,ensure_ascii=False,indent=2),encoding='utf-8')
        (stage/'graph.json').write_text(json.dumps(graph,ensure_ascii=False,indent=2),encoding='utf-8')
        (stage/'README.md').write_text('# Odpowiedzi i dowody z natywnego Z4\n\nNajpierw otwórz 00_STAN_12_PYTAN.md, następnie odpowiedzi i materiał do pracy. Każda teza ma indeks źródła. '+('Kopie zachowują SHA; duże pakiety/checkpointy pozostają odsyłaczami do oryginału. ' if copy_sources else 'Lekki eksport bez kopii danych: źródła wskazują istniejące ścieżki lokalne i SHA w evidence_index.csv; otwarcie ich wymaga dostępu do tego archiwum. ')+'DIRECT_RECORD to zapis źródłowy, HISTORICAL_RECORD to zachowany opis historyczny, AUTHOR_STATEMENT to deklaracja autora, RECONSTRUCTED to późniejsza projekcja, UNKNOWN oznacza brak podstawy. Integralność pliku nie jest potwierdzeniem operatora ani autorstwa zdjęcia. Pytania F6 nie otrzymują empirycznej odpowiedzi na podstawie testów hosta.\n',encoding='utf-8')
        validate();check()
        _write_csv(stage/'manifest_sha256.csv',[dict(path=p.relative_to(stage).as_posix(),sha256=file_sha(p),bytes=p.stat().st_size) for p in sorted(stage.rglob('*')) if p.is_file()])
        verify_export(stage,allow_partial=True);check()
        destination=root/export_name;stage.rename(destination);return destination
    except Exception as exc:
        (stage/'INCOMPLETE.json').write_text(json.dumps(dict(status='CANCELLED' if isinstance(exc,InterruptedError) else 'FAILED',reason=str(exc))),encoding='utf-8');raise


def verify_export(directory, *, allow_partial=False):
    """Reopen exported drafts and verify their inventory and relative evidence links."""
    root=Path(directory).resolve()
    if root.name.endswith('.partial') and not allow_partial:raise ValueError('INCOMPLETE_EXPORT')
    if (root/'INCOMPLETE.json').exists():raise ValueError('INCOMPLETE_EXPORT')
    with (root/'manifest_sha256.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    declared=set()
    for row in rows:
        path=(root/row['path']).resolve()
        if not path.is_relative_to(root) or row['path'] in declared:raise ValueError('INVALID_EXPORT_PATH')
        declared.add(row['path'])
        if file_sha(path)!=row['sha256']:raise ValueError('EXPORT_SHA_MISMATCH: '+row['path'])
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='manifest_sha256.csv'}
    if actual!=declared:raise ValueError('EXPORT_INVENTORY_MISMATCH')
    graph=json.loads((root/'graph.json').read_text(encoding='utf-8'));questions=json.loads((root/'questions.json').read_text(encoding='utf-8'))
    for q in questions:
        if q!=next((r for r in graph['questions'] if r['number']==q['number']),None):raise ValueError('QUESTION_DIFFERS_FROM_UI')
        for tab in q.get('tables',[]):
            for row in tab['rows']:
                for cid in row['claim_ids']:
                    if not (root/'claims'/(cid+'.md')).is_file():raise ValueError('MISSING_TABLE_CLAIM_LINK')
        for n in q['node_ids']:
            if not (root/'nodes'/(n.replace(':','_')+'.md')).is_file():raise ValueError('MISSING_NODE_CARD')
        if q.get('operator_review'):
            review=json.loads((root/'sources/q8_operator_review.json').read_text(encoding='utf-8'))
            if review!=q['operator_review'] or not (root/'04_Q8_OCENY_OPERATORA.md').is_file():raise ValueError('Q8_REVIEW_EXPORT_MISMATCH')
            for picture in review['illustrations']:
                for name in ('scene','crop'):
                    if picture[name] and file_sha(root/picture[name])!=picture[name+'_sha256']:raise ValueError('Q8_REVIEW_FIGURE_CHANGED')
    with (root/'evidence_index.csv').open(encoding='utf-8-sig',newline='') as stream:index=list(csv.DictReader(stream))
    for row in index:
        if row.get('copy'):
            path=(root/row['copy']).resolve()
            if not path.is_relative_to(root) or file_sha(path)!=row['sha256']:raise ValueError('EXPORTED_EVIDENCE_CHANGED')
    for q in questions:
        for claim in q['claims']:
            if claim['evidence'] and not any(r['claim_id']==claim['id'] for r in index):raise ValueError('MISSING_CLAIM_INDEX')
    return dict(status='PASS',questions=len(questions),files=len(rows),evidence_rows=len(index))
