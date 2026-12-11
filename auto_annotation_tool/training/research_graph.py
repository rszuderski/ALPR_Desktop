"""Small research navigator model over saved native ALPR artifacts."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
from .run_evidence import file_sha
from .research_graph_sources import read, sealed_file


def token(kind,value):
    return kind+':'+hashlib.sha256(str(value).encode('utf-8')).hexdigest()[:20]


def pointer(*parts):
    return '/'+ '/'.join(str(p).replace('~','~0').replace('/','~1') for p in parts)


class Builder:
    def __init__(self,sources):
        self.s=sources;self.nodes={};self.edges=[];self.evidence={};self.dataset_ids={};self.run_ids={};self.model_ids={};self.pair_ids={};self.category_ids={}
        self.native_file_hashes={}
        if sources.get('cohorts') and sources['paths'].get('cohorts'):
            index=Path(sources['paths']['cohorts']).parent/'source_manifest.csv'
            if index.is_file():
                sealed_file(index)
                with index.open(encoding='utf-8-sig',newline='') as stream:
                    self.native_file_hashes={str(Path(r['source_path']).resolve()):r['file_sha256'] or None for r in csv.DictReader(stream)}

    def ref(self,path,*,expected=None,record=None,method='DIRECT_RECORD',unit=None,numerator=None,denominator=None,reason=''):
        absolute=str(Path(path).resolve()) if path else None
        if not absolute:method='UNKNOWN'
        proof=self.s['proof'].get(absolute,{}) if absolute else {}
        actual=proof.get('actual_sha256') if proof else file_sha(absolute) if absolute else None
        expected=expected if expected is not None else self.native_file_hashes.get(absolute,proof.get('file_sha256',actual))
        status='UNKNOWN' if not absolute else 'MISSING' if actual is None else 'CHANGED' if expected and actual!=expected else 'AVAILABLE'
        key=token('evidence',(absolute,expected,record,unit,numerator,denominator,method))
        self.evidence[key]=dict(id=key,source_path=absolute,sha256=expected,actual_sha256=actual,status=status,method=method,record=record,
            unit=unit,numerator=numerator,denominator=denominator,reason=reason if status=='AVAILABLE' else reason or status)
        return key

    def node(self,id,kind,title,group,summary,*,refs=(),steps=(),actions=(),details=None):
        if id in self.nodes:raise ValueError('Duplicate graph identity: '+id)
        available=[self.evidence[r]['status']=='AVAILABLE' for r in refs]
        self.nodes[id]=dict(id=id,kind=kind,title=title,group=group,summary=summary,evidence=list(refs),steps=list(steps),actions=list(actions),details=details or {},
            availability='AVAILABLE' if available and all(available) else 'PARTIAL' if any(available) else 'UNKNOWN')
        return id

    def edge(self,source,target,relation,proof,basis,certainty='RECORDED'):
        if proof not in self.evidence:raise ValueError('Relation without source evidence')
        value=dict(source=source,target=target,relation=relation,evidence=proof,basis=basis,certainty=certainty)
        if value not in self.edges:self.edges.append(value)

    def action(self,label,kind,refs=(),**args):
        ok=bool(refs) and all(self.evidence[r]['status']=='AVAILABLE' for r in refs)
        dependency={'case':'campaign','cases':'campaign','q8_review':'campaign','augmentation':'augmentation','package':'package','training_gt':'audit','f6':'f6'}.get(kind)
        dependency_ok=not dependency or bool(self.s.get(dependency))
        return dict(label=label,kind=kind,args=args,evidence=list(refs),available=ok and dependency_ok,reason='' if ok and dependency_ok else 'Brak lub zmiana wskazanego źródła albo jego natywnego odczytu.')


def build_graph(sources):
    b=Builder(sources);audit=sources.get('audit');aug=sources.get('augmentation');campaign=sources.get('campaign')
    if not audit:
        r=b.ref(sources['paths'].get('audit'),reason='Nie odnaleziono poprawnego natywnego audytu treningów.')
        b.node('missing:audit','artifact','Brak zapisanego audytu','Źródła','Wskaż istniejące dowody treningów; nie odtworzono wyników.',refs=[r])
        audit={'runs':[],'datasets':{}}
    aug_by_key={d['key']:d for d in (aug or {}).get('datasets',[])}
    labels={}
    for label,value in (aug or {}).get('comparison',{}).get('bindings',{}).items():labels[value['run_id']]=label
    for run in audit['runs']:
        role='MT' if run['training_target']=='plate' else 'MZ'
        arch=sources.get('architectures',{}).get(run['run_id'],{}).get('declared_initial_architecture') or ''
        if run['run_id'] not in labels:
            import re
            found=re.search(r'yolo\d+([nsmlx])',arch,re.I)
            labels[run['run_id']]=role+'-'+found.group(1) if found else role+' '+run['run_id']
    b.labels=labels
    b.dataset_ids={key:token('dataset',(data['dataset_id'],data['current_fingerprint'].get('split_sha256'))) for key,data in audit['datasets'].items()}
    for key,data in audit['datasets'].items():
        role='MT' if any(r['training_target']=='plate' and r['dataset_audit_key']==key for r in audit['runs']) else 'MZ'
        ds=data['dataset_id'];nid=token('dataset',(ds,data['current_fingerprint'].get('split_sha256')));b.dataset_ids[key]=nid
        native=b.ref(sources['paths']['audit'],record=pointer('datasets',key,'summary'),method='RECONSTRUCTED',unit='scene/crop files and annotation rows')
        cfg=Path(data['path'])/'data.yaml';yaml=b.ref(cfg,record='native YOLO input/split contract')
        sums={(r['split'],r['kind']):r for r in data['summary']}
        def count(split,kind):return sums.get((split,kind),{}).get('files')
        title=(aug_by_key[key]['label'] if key in aug_by_key else role+' — zbiór bazowy')
        summary=f"Train: {count('train','original')} oryginałów + {count('train','synthetic')} syntetyków. Val/test: {count('val','original')} / {count('test','original')} plików. Jednostka: {'zdjęcie sceny' if role=='MT' else 'crop tablicy'}."
        actions=[b.action('Otwórz fotografie i zapisane GT','training_gt',[native,yaml],dataset_key=key),b.action('Pokaż podział i liczebności','source',[native],ref=native)]
        if key in aug_by_key:actions.append(b.action('Oryginał ↔ syntetyk','augmentation',[native],dataset_key=key))
        b.node(nid,'artifact',title,role,summary,refs=[native,yaml],actions=actions,details=dict(dataset_id=ds,summary=data['summary'],snapshot_matches=data['snapshot_matches'],cross_split=data['cross_split'],path=data['path']))
        # These are surviving training inputs, not a claimed reconstruction of primary acquisition.
        sid=token('inputs',nid);sample=next((r for r in data['records'] if r['kind']=='original'),None)
        image_ref=b.ref(sample['image'],expected=sample['image_sha256'],unit='image/crop') if sample else b.ref(None,reason='Brak wskazanego oryginału.')
        label_ref=b.ref(sample['label'],expected=sample['label_sha256'],unit='annotation file') if sample else b.ref(None)
        b.node(sid,'artifact',role+' — zachowane wejścia i etykiety',role,'Oryginalne pliki w zbiorze treningowym i odpowiadające im etykiety. Pierwotna akwizycja i pełny dziennik korekt nie wynikają z samych etykiet.',refs=[image_ref,label_ref],
            actions=[b.action('Otwórz obraz i GT','training_gt',[image_ref,label_ref],dataset_key=key)],details=dict(dataset_id=ds,sample=sample))
        b.edge(sid,nid,'included_in_report',native,'Native dataset inventory binds the image and label files to this dataset.')
        metadata=Path(data['path'])/'metadata_manifest.json';meta=read(metadata) if metadata.is_file() else {}
        markers=Counter(x for item in meta.get('items',[]) for x in (item.get('provenance') or {}).get('evidence',[]))
        mr=b.ref(metadata if metadata.is_file() else None,record='/items/*/provenance',unit='recorded provenance marker',reason='Nie znaleziono metadanych pochodzenia w tej lokalnej kopii zbioru.' if not meta else '')
        inspect_id=token('gt_inspection',nid);gtr=token('gt_record',nid)
        b.node(inspect_id,'process',role+' — odczyt pochodzenia GT',role,'Zestawienie zachowanych oznaczeń i znaczników pochodzenia. Nie odtworzono fikcyjnej historii ręcznych poprawek.',refs=[native,mr],steps=[
            dict(actor='Model',certainty='METADATA_ONLY' if markers.get('gt_assist_confirmed') else 'UNKNOWN',text=('Metadane oznaczają '+str(markers['gt_assist_confirmed'])+' rekordów jako gt_assist_confirmed. To oznaczenie ścieżki z asystą GT; nie jest pełnym zapisem wywołań modelu ani ręcznych korekt.' if markers.get('gt_assist_confirmed') else 'Nie ustalono pełnego udziału modelu w przygotowaniu tych etykiet.'),evidence=[mr]),
            dict(actor='Program',certainty='RECONSTRUCTED',text='Automatyczny audyt sprawdził pliki, SHA, format etykiet, liczności i splity. Ta kontrola nie zastępuje oględzin operatora.',evidence=[native]),
            dict(actor='Operator',certainty='METADATA_ONLY' if markers else 'UNKNOWN',text=('Zachowano znaczniki: '+json.dumps(dict(markers),ensure_ascii=False)+'. Są zapisami klasyfikacji pochodzenia, nie kompletnym dziennikiem czynności.' if markers else 'Brak zachowanych metadanych pozwalających potwierdzić poszczególne czynności operatora.'),evidence=[mr]),
            dict(actor='Operator',certainty='UNKNOWN',text='Pełna kolejność ręcznych korekt i zatwierdzenie każdego obiektu: brak kompletnego dziennika.',evidence=[mr])],
            details=dict(metadata_markers=dict(markers),metadata_items=len(meta.get('items',[])) if meta else None,manual_history_complete=False,interpretation='Markers are not a complete operator action history.'))
        b.node(gtr,'artifact',role+' — stan dowodu adnotacji',role,'Dostępne etykiety są wejściem treningu. Znacznik ręcznej weryfikacji nie dowodzi wszystkich historycznych kroków.',refs=[native,mr],actions=[b.action('Zobacz zachowane GT','training_gt',[native],dataset_key=key),b.action('Metadane pochodzenia','source',[mr],ref=mr)])
        b.edge(sid,inspect_id,'input_of',native,'Read-only inspection of preserved training inputs.')
        b.edge(gtr,inspect_id,'produced_by',native,'This is an evidence projection, not a historical annotation claim.','RECONSTRUCTED')
        if key in aug_by_key:
            item=aug_by_key[key];ar=b.ref(item['manifest_proof']['source_path'],expected=item['manifest_proof']['file_sha256'],record='/generated_files',unit='synthetic artifact',denominator=item['manifest_synthetic_records'])
            aid=token('augmentation',nid);input_path=(item.get('scope') or {}).get('source_dataset_dir');base_key=next((p for p,d in audit['datasets'].items() if input_path and Path(d['path']).resolve()==Path(input_path).resolve()),None)
            # A declared intermediate split is kept as such; no inferred n/s parent dataset edge.
            upstream=b.dataset_ids.get(base_key)
            if not upstream:
                upstream=token('augmentation_input',input_path or aid)
                ir=b.ref(Path(input_path)/'data.yaml' if input_path else None,reason='Ścieżka źródłowego podziału pochodzi z augmentation_scope.')
                if upstream not in b.nodes:b.node(upstream,'artifact',role+' — podział wejściowy augmentacji',role,'Wskazany w zachowanym augmentation_scope. Powiązanie z dalszymi przodkami wymaga własnego zapisu.',refs=[ir],actions=[b.action('Pokaż źródłowy podział','source',[ir],ref=ir)],details=dict(source_dataset_dir=input_path))
            components=[c.get('label',c.get('id')) for c in item['profile'].get('pipeline',{}).get('components',[]) if c.get('active')]
            b.node(aid,'process','Augmentacja '+item['label'],role,f"Zapisano {item['manifest_synthetic_records']} syntetycznych plików. Aktywne komponenty: {', '.join(components)}. Profil globalny i seed nie są pełnym zapisem wartości losowanych dla obrazu.",refs=[ar],
                steps=[dict(actor='Nieustalony',certainty='DIRECT_RECORD',text='Zachowano profil i parametry wejściowe; autor każdej zmiany profilu nie jest udokumentowany.',evidence=[ar]),dict(actor='Program',certainty='DIRECT_RECORD',text='Manifest generated_files wskazuje dokładny oryginał/crop, syntetyk, label i seed.',evidence=[ar]),dict(actor='Program',certainty='RECONSTRUCTED',text='Zweryfikowano pary i train-only przez natywny audyt oraz SHA.',evidence=[native])],
                actions=[b.action('Oryginał ↔ syntetyk','augmentation',[ar],dataset_key=key)],details=dict(profile=item['profile'],scope=item['scope']))
            b.edge(upstream,aid,'input_of',ar,'augmentation_scope.source_dataset_dir and generated_files.source_image')
            b.edge(nid,aid,'produced_by',ar,'Manifest binds generated files to the augmented dataset.')
    for index,run in enumerate(audit['runs']):
        rid=run['run_id'];group='MT' if run['training_target']=='plate' else 'MZ';model='model:'+rid;b.model_ids[rid]=model
        output=run['output_checkpoint'];r=b.ref(output.get('path'),expected=output.get('sha256'),unit='checkpoint')
        native=b.ref(sources['paths']['audit'],record=pointer('runs',index),method='RECONSTRUCTED',unit='training run')
        arch=sources.get('architectures',{}).get(rid,{})
        architecture_ref=b.ref(arch.get('source_log'),unit='recorded architecture summary') if arch.get('summary_line') else None
        b.node(model,'artifact',labels[rid]+' — wagi',group,f"{labels[rid]}: {run['requested'].get('task','UNKNOWN')}; architektura źródłowa {arch.get('declared_initial_architecture') or 'nieustalona'}. Run {rid}. Rodzic: {run.get('parent_run_id') or 'wagi początkowe'}.",refs=[r,native]+([architecture_ref] if architecture_ref else []),
            actions=[b.action('Karta modelu i runu','run',[r],run_id=rid),b.action('Pokaż źródło wag','source',[r],ref=r)],details=dict(run_id=rid,architecture=arch,input_checkpoint=run['input_checkpoint'],output_checkpoint=output))
    for index,run in enumerate(audit['runs']):
        rid=run['run_id'];group='MT' if run['training_target']=='plate' else 'MZ';nid='run:'+rid;b.run_ids[rid]=nid
        ref=b.ref(sources['paths']['audit'],record=pointer('runs',index),method='RECONSTRUCTED',unit='epoch',denominator=run['epochs_executed'])
        csv=Path(run['source_run']['output_dir'])/'train/results.csv';cr=b.ref(csv,unit='epoch')
        log=(run['effective'].get('proof') or {}).get('source_path');lr=b.ref(log,expected=(run['effective'].get('proof') or {}).get('file_sha256'))
        plot=next((Path(run['source_run']['output_dir'])/p for p in ('train/results.png','plots/results_metrics_from_csv.png','plots/train_val_losses_from_csv.png') if (Path(run['source_run']['output_dir'])/p).is_file()),None)
        pr=b.ref(plot,method='DIRECT_RECORD' if plot and plot.parent.name=='train' else 'RECONSTRUCTED',unit='native training figure',reason='Nie zachowano wykresu.' if plot is None else '')
        b.node(nid,'process','Trening '+labels[rid],group,f"Wykonano {run['epochs_executed']} epok; best: {run['best'].get('best_epoch')}. Rzeczywisty optimizer: {run['effective'].get('optimizer') or 'nieustalony'}, LR: {run['effective'].get('lr0')}. Parametry zadane i rzeczywiste są rozdzielone.",refs=[ref,cr,lr]+([pr] if plot else []),steps=[
            dict(actor='Program',certainty='DIRECT_RECORD',text='Zapisano rzeczywiste metryki kolejnych epok w results.csv.',evidence=[cr]),
            dict(actor='Program',certainty='DIRECT_RECORD' if run['effective']['status']=='VERIFIED' else 'UNKNOWN',text='Log wskazuje faktyczny optimizer/LR, niezależnie od ustawienia auto.',evidence=[lr]),
            dict(actor='Program',certainty='RECONSTRUCTED',text='Epokę best odtworzono z zachowanego checkpointu i CSV; konflikt ze snapshotem: '+str(run['best_epoch_conflict']),evidence=[ref])],
            actions=[b.action('Karta runu','run',[ref],run_id=rid),b.action('Pokaż wykres treningu','image',[pr],ref=pr),b.action('Źródłowy results.csv','source',[cr],ref=cr)],details={k:run[k] for k in ('run_id','parent_run_id','requested','effective','epochs_executed','best','historical_best_epoch','best_epoch_conflict')})
        b.edge(b.dataset_ids[run['dataset_audit_key']],nid,'input_of',ref,'Saved run dataset_path and snapshot fingerprint.')
        parent=run.get('parent_run_id');parent_run=next((r for r in audit['runs'] if r['run_id']==parent),None)
        if parent_run and run['input_checkpoint'].get('sha256')==parent_run['output_checkpoint'].get('sha256'):
            b.edge(b.model_ids[parent],nid,'input_of',ref,'Exact input checkpoint SHA equals recorded parent output SHA.')
            b.edge(b.model_ids[rid],b.model_ids[parent],'derived_from',ref,'Recorded parent_run_id and matching checkpoint SHA.')
        else:
            upstream=token('initial_weights',run['input_checkpoint'].get('sha256') or rid)
            if upstream not in b.nodes:
                ir=b.ref(run['input_checkpoint'].get('path'),expected=run['input_checkpoint'].get('sha256'),unit='initial checkpoint')
                b.node(upstream,'artifact','Wagi początkowe '+labels[rid],group,'Zachowany plik wejściowych wag. Pełne dane zewnętrznego pretrainingu nie są ustalone.',refs=[ir],actions=[b.action('Pokaż źródło','source',[ir],ref=ir)])
            b.edge(upstream,nid,'input_of',ref,'Recorded input checkpoint, without claims about upstream training data.')
        b.edge(b.model_ids[rid],nid,'produced_by',ref,'Native run output checkpoint binding.')
    eval_ref=None;eval_node='cohort:eval396'
    if campaign:
        p=campaign['protocol'];selection=Path(p['selection_dir'])/'selection_manifest.json';er=b.ref(selection,unit='scene',denominator=len(campaign['reference']))
        gt=b.ref(Path(campaign['run_dir'])/'scoring_reference.json',unit='plate reference')
        eval_ref=gt
        b.node(eval_node,'artifact','EVAL396 — osobna kohorta i GT','EVAL396',f"Odrębne wejście oceny: {len(campaign['reference'])} scen. Zbiór oceny nie jest wynikiem augmentacji treningowej.",refs=[er,gt],actions=[b.action('Otwórz fotografie i GT','package',[gt]),b.action('Źródło wyboru kohorty','source',[er],ref=er)],details=dict(protocol=p,selection_source=str(selection)))
        from ..ranking.e2e_eval_report import summary_rows
        from ..ranking.e2e_case_evidence import cases
        for pair in p['pairs']:
            pid=pair['id'];process='evaluation:'+pid;result='result:'+pid;b.pair_ids[pid]=result
            metrics=next(r for r in summary_rows(campaign,'ALL') if r['pair']==pid)
            records=cases(campaign,pair=pid,readable_only=True,include_fp=False)
            if len(records)!=metrics['plates'] or sum(bool(r['scoring']['exact_match']) for r in records)!=metrics['exact_matches']:raise ValueError('AGGREGATE_CASE_DENOMINATOR_MISMATCH')
            proof=b.ref(Path(campaign['run_dir'])/'protocol.json',expected=file_sha(Path(campaign['run_dir'])/'protocol.json'),record=pointer('pairs'),unit='model pair')
            score=b.ref(Path(campaign['run_dir'])/'scoring.json',record=pointer(pid,'domains','ALL'),unit='readable plate',numerator=metrics['exact_matches'],denominator=metrics['plates'])
            b.node(process,'process','Ocena '+pair['mt']+' + '+pair['mz'],'EVAL396','Wspólny protokół: pełna scena → MT → przewidziany quad → warp → MZ → tekst. GT uczestniczy w zapisanym scoringu.',refs=[proof,score],steps=[
                dict(actor='Program',certainty='DIRECT_RECORD',text='Zapisano predykcje scen i detekcji przed oceną z GT.',evidence=[proof]),
                dict(actor='Program',certainty='DIRECT_RECORD',text='Natywny scoring i mianowniki są związane z tym samym protokołem i kohortą.',evidence=[score])],actions=[b.action('Otwórz przypadki','cases',[score],pair=pid,domain='ALL')],details=dict(pair=pair,protocol_sha256=p['protocol_sha256']))
            b.edge(process,eval_node,'evaluated_on',gt,'Frozen evaluation reference is an independent input, not generated training data.')
            for role in ('mt','mz'):
                model=next(m for m in p[role+'_models'] if m['label']==pair[role]);matching=[r for r in audit['runs'] if r['output_checkpoint'].get('sha256')==model['checkpoint_sha256']]
                if len(matching)==1:b.edge(process,b.model_ids[matching[0]['run_id']],'uses_model',proof,'Protocol checkpoint SHA equals the training artifact SHA.')
            b.node(result,'artifact',f"{pair['mt']} + {pair['mz']}: {metrics['exact_matches']}/{metrics['plates']}",'EVAL396',f"Exact: {metrics['exact_matches']}/{metrics['plates']}; micro-CER: {metrics['cer']:.2%}. Kliknięcie prowadzi do dokładnego mianownika GT.",refs=[score],actions=[b.action(f"Otwórz {metrics['plates']} tablic GT i predykcji",'cases',[score],pair=pid,domain='ALL')],details=dict(metrics=metrics,pair=pid,record_count=len(records)))
            b.edge(result,process,'produced_by',score,'Native scoring output for this exact model pair.')
    if campaign:
        from ..ranking.e2e_case_evidence import error_breakdown
        for summary in error_breakdown(campaign,sources.get('paired')):
            for category in summary['categories']:
                pid=category['pair'];code=category['category'];nid=token('category',(pid,code));b.category_ids.setdefault(pid,{})[code]=nid
                rr=b.ref(Path(campaign['run_dir'])/'scoring.json',record=pointer(pid,'fp_rows' if code=='FP' else 'gt_rows'),method='RECONSTRUCTED',unit=category['unit'],numerator=category['count'],denominator=category['denominator'])
                pop=(f"{category['count']} detekcji na {category['scenes']} scenach" if code=='FP' else f"{category['count']}/{category['denominator']} tablic")
                if category['error_denominator'] is not None:pop+=f"; {category['count']}/{category['error_denominator']} zaobserwowanych błędów odczytu"
                b.node(nid,'artifact',pid.replace('__',' + ')+' — '+category['label'],'Kategorie EVAL396',pop+'. To kategoria zapisanego wyniku, nie potwierdzona przyczyna geometryczna lub obrazowa.',refs=[rr],actions=[b.action('Otwórz rekordy tej kategorii','cases',[rr],pair=pid,domain='ALL',category=code)],details=dict(category,character_operations=summary['operations'],reference_characters=summary['reference_characters'],ambiguous_alignments=summary['ambiguous_alignments']))
                b.edge(b.pair_ids[pid],nid,'included_in_report',rr,'Natywne rekordy tej samej pary, jawna kategoria i mianownik.','RECONSTRUCTED')
    if sources.get('paired'):
        rr=b.ref(sources['paired_path'],method='RECONSTRUCTED',record='/matrix',unit='paired readable plate')
        node='paired:gt_crop_e2e';b.node(node,'artifact','GT-crop ↔ E2E — porównanie przypadków','EVAL396','Połączenie po scenie i plate_id. Kategorie błędów lokalizują obserwowany etap; nie rozstrzygają automatycznie przyczyny geometrycznej lub obrazowej.',refs=[rr],actions=[b.action('Otwórz tabelę źródłową','source',[rr],ref=rr)],details=dict(matrix=sources['paired']['matrix'],limits=sources['paired']['limitations']))
        for pid,target in b.pair_ids.items():b.edge(target,node,'included_in_report',rr,'Native paired records carry this exact pair id.')
    if sources.get('examples'):
        for index,item in enumerate(sources['examples']):
            rr=b.ref(item['path'],expected=item['figure_sha256'],method='RECONSTRUCTED',unit='real example figure')
            node=token('case',(item['pair'],item['scene_sha256'],item['plate_id']));b.node(node,'artifact',f"Przykład {index+1}: {item['plate_id']}",'Przykłady',item.get('caption') or item['note'],refs=[rr],actions=[b.action('Otwórz obraz przykładu','image',[rr],ref=rr),b.action('Otwórz źródłowy przypadek','case',[rr],pair=item['pair'],scene_sha=item['scene_sha256'],plate_id=item['plate_id'],prediction_index=item.get('prediction_index'))],details=item)
            if campaign:
                from ..ranking.e2e_case_evidence import observed_category
                native=next((r for r in cases(campaign,pair=item['pair']) if r['scene_sha256']==item['scene_sha256'] and r['plate_id']==item['plate_id'] and (item.get('prediction_index') is None or r.get('prediction_index')==item['prediction_index'])),None)
                if native is not None:
                    b.nodes[node]['details']=dict(item,domain=native['domain'],category=observed_category(native),prediction_index=native.get('prediction_index'))
                    cat=b.category_ids.get(item['pair'],{}).get(observed_category(native))
                    if cat:b.edge(node,cat,'included_in_report',rr,'Przykład należy do tej kategorii natywnego wyniku.','RECONSTRUCTED')
            if item['pair'] in b.pair_ids:b.edge(b.pair_ids[item['pair']],node,'included_in_report',rr,'Existing native example index binds scene, plate and pair.')
    cohort=sources.get('cohorts')
    if cohort:
        r=b.ref(sources['paths']['cohorts'],record='/overlaps',method='RECONSTRUCTED',unit='exact source SHA')
        cross={x['sha256'] for d in cohort['datasets'].values() for x in d['cross_split']}
        b.node('audit:independence','process','Rozłączność — znane przecięcia SHA','Rozłączność',f"Znane cross-split MT: {len(cross)} różnych SHA. Macierz obejmuje zapisane populacje; brak pełnego dowodu near-duplicate i pretraining upstream.",refs=[r],actions=[b.action('Otwórz macierz i źródła','source',[r],ref=r)],details=dict(overlaps=cohort['overlaps'],cross_split={d['dataset_id']:d['cross_split'] for d in cohort['datasets'].values()}))
        for pop in cohort['populations']:
            if not pop.get('proof'):continue
            pr=pop['proof'];rid=b.ref(pr['source_path'],expected=pr['file_sha256'],method='DIRECT_RECORD',unit='declared scene identity',denominator=len(pop['records']))
            pid=token('cohort',pr['file_sha256'])
            b.node(pid,'artifact',pop['name'].split('/')[0]+' — '+str(len(pop['records']))+' scen','Rozłączność','Zachowany manifest odrębnej kohorty. Pochodzenie pierwotne i trudność wymagają własnych dowodów.',refs=[rid],actions=[b.action('Otwórz manifest kohorty','source',[rid],ref=rid)])
            b.edge(pid,'audit:independence','input_of',rid,'Exact source identities from a recorded cohort manifest.')
    package=sources.get('package')
    if package:
        r=b.ref(package['path'],expected=package['sha256'],unit='portable reference package',denominator=package['counts']['images'])
        b.node('package:eval396','artifact','EVAL396 — pakiet do otwarcia','EVAL396',f"{package['counts']['images']} scen i {package['counts']['plates']} tablic GT. Profil referencyjny nie zawiera wszystkich predykcji E2E.",refs=[r],actions=[b.action('Otwórz pakiet w Z4','package',[r])],details=package)
        if eval_node in b.nodes:b.edge(eval_node,'package:eval396','included_in_report',r,'Verified package cohort matches the native EVAL396 reference scene identities.')
    distribution=sources.get('distribution')
    if distribution:
        dr=b.ref(sources['paths'].get('distribution'),unit='delivery receipt')
        zr=b.ref(distribution.get('delivered_archive') or distribution.get('archive'),expected=distribution.get('sha256'),unit='Windows distribution archive')
        tr=b.ref(sources['paths'].get('distribution_test'),unit='host test receipt')
        b.node('distribution:windows','artifact','EVAL396 — odbiór dystrybucji Windows','EVAL396','Integralność dostarczonego ZIP: '+('potwierdzona' if distribution.get('integrity_verified') else 'niepotwierdzona — niezgodne SHA lub brak pliku')+'. Test na drugim komputerze: '+str((sources.get('distribution_test') or {}).get('second_pc_test','UNKNOWN'))+'.',refs=[dr,zr,tr],actions=[b.action('Otwórz potwierdzenie dostawy','source',[dr],ref=dr),b.action('Otwórz zapis testu hosta','source',[tr],ref=tr)],details=dict(receipt=distribution,test=sources.get('distribution_test')))
        if 'package:eval396' in b.nodes and distribution.get('package_sha256')==package['sha256']:
            b.edge('package:eval396','distribution:windows','included_in_report',dr,'Delivery receipt binds the reference package by exact SHA. Archive integrity and second-PC acceptance are separate checks.')
    identity=sources.get('archive_identity')
    if identity:
        ir=b.ref(sources['paths']['archive_identity'],unit='archive byte and member SHA comparison',method='RECONSTRUCTED')
        inventory_ref=b.ref(Path(sources['paths']['archive_identity']).parent/'archive_forensics.json',unit='ZIP member SHA inventory',method='RECONSTRUCTED')
        diff_ref=b.ref(Path(sources['paths']['archive_identity']).parent/'P1_README_diff.txt',unit='README text difference',method='RECONSTRUCTED')
        b.node('archive:identity','artifact','Wyjaśnienie sum ZIP grafu i P1','EVAL396',' '.join(entry['explanation'] for entry in identity['archives']),refs=[ir,inventory_ref,diff_ref],actions=[b.action('Otwórz porównanie archiwów','source',[ir],ref=ir),b.action('Różnica instrukcji P1','source',[diff_ref],ref=diff_ref),b.action('SHA wszystkich plików ZIP','source',[inventory_ref],ref=inventory_ref)],details=identity)
        if 'distribution:windows' in b.nodes:b.edge('distribution:windows','archive:identity','included_in_report',ir,'Porównanie wiąże dokładne archiwa i ich członków po SHA.','RECONSTRUCTED')
    f6=sources.get('f6');rr=b.ref(f6['path'] if f6 else None,unit='exposure',denominator=len(f6['report']['rows']) if f6 else None,reason='Brak nowego kompletnego pomiaru F6.' if not f6 else '')
    fr=token('f6','recorded_report');b.node(fr,'artifact','F6 — odrębny tor, niepełne dowody','F6',('Stary raport FIRST: '+json.dumps(f6['first_counts'],ensure_ascii=False)+'. Wynik globalny i finalny render nie są kompletnym pomiarem.' if f6 else 'Brak zarejestrowanego raportu F6; nie wstawiono wyników zastępczych.'),refs=[rr],actions=[b.action('Otwórz zapisany raport F6','f6',[rr],path=str(Path(f6['path']).parent) if f6 else None)],details=dict(first_counts=f6['first_counts'] if f6 else None,full_empirical_result=False,final_display_verified=False))
    missing=b.ref(None,reason='Brak pełnego empirycznego zapisu końcowego HUD i czasu z przyjętego fizycznego badania.')
    b.node('f6:display','artifact','F6 — końcowy odczyt i czas: brak pomiaru','F6','Implementacja i testy hosta nie są obserwacją końcowego wyniku na telefonie.',refs=[missing],details=dict(required='Physical TECHNICAL5 and complete source-bound full F6'))
    closure=sources.get('closure')
    if closure:
        definitions=[('q5','Dobór best.pt — kod, metryki i logi','Modele','q5_checkpoint_audit.json','Reguła zachowanej wersji biblioteki i zgodność liczbowa; historyczne SHA środowiska pozostają nieustalone.'),
                     ('q3','Rozłączność — exact SHA i kandydaci podobieństwa','Rozłączność','q3_extended_audit.json','Exact SHA jest odrębne od kandydatów dHash. Kandydaci wymagają oględzin; upstream pozostaje nieustalony.'),
                     ('q8','Q8 — różne fotografie do oceny operatora','Przykłady','q8_case_index.json','Dobór celowy z istniejących wyników. Czytelność i prawdopodobna przyczyna są oceniane osobno, przez dwa wybory w Z4.'),
                     ('q12','EVAL396 — oryginalna integralna dystrybucja','EVAL396','q12_handoff.json','Oryginalna paczka zweryfikowana niezależnie. Uruchomienie przeglądarki: deklaracja autora; dokładne SHA uruchomionej kopii niepodane.')]
        base=Path(sources['paths']['closure']).parent
        if closure.get('second_machine'):definitions.append(('second_machine','Braki do osobnego audytu drugiej maszyny','Źródła','second_machine_checklist.json','Lista konkretnych źródeł i identyfikatorów. Brak lokalnej kopii nie oznacza braku danych na innej maszynie.'))
        for key,title,group,filename,summary in definitions:
            rr=b.ref(base/filename,record=None,method='RECONSTRUCTED' if key!='q12' else 'VERIFIED_ARCHIVE_AND_AUTHOR_STATEMENT')
            refs=[rr];actions=[b.action('Otwórz dowód i ograniczenia','source',[rr],ref=rr)]
            if key=='q8':
                actions.insert(0,b.action('Oceń przypadki Q8','q8_review',[rr],review_index=str(base/'q8_case_index.json')))
            if key=='q3':
                ar=b.ref(base/'near_duplicate_candidates.csv',method='PERCEPTUAL_CANDIDATES_ONLY');refs.append(ar);actions.append(b.action('Kandydaci podobieństwa — lista źródeł','source',[ar],ref=ar))
            if key=='q12':
                ar=b.ref(closure[key]['archive_path'],expected=closure[key]['archive_sha256'],unit='original integral Windows archive');refs.append(ar)
            b.node('closure:'+key,'artifact',title,group,summary,refs=refs,actions=actions,details=closure[key])
        for entry in closure['q8']['cases']:
            rr=b.ref(base/'q8_case_index.json',record='/cases/'+str(closure['q8']['cases'].index(entry)),method='PURPOSIVE_REVIEW_SELECTION')
            nid='review:'+entry['case_id'];b.node(nid,'artifact',entry['case_id']+' · '+entry['domain']+' · '+entry['observed_category'],'Przykłady','Dwa wybory w Z4: czytelność i prawdopodobna przyczyna. Zapis automatyczny; ocena jest oddzielona od metryk.',refs=[rr],actions=[b.action('Oceń ten przypadek Q8','q8_review',[rr],review_index=str(base/'q8_case_index.json'),review_case_id=entry['case_id'])],details=entry)
            for comparison in entry.get('comparisons',[]):
                if comparison['pair']!=entry['pair']:
                    b.nodes[nid]['actions'].append(b.action('Porównaj tę samą tablicę: '+comparison['pair'].replace('__',' + '),'case',[rr],pair=comparison['pair'],scene_sha=entry['scene_sha256'],plate_id=entry['plate_id'],prediction_index=comparison.get('prediction_index')))
            b.edge(nid,'closure:q8','included_in_report',rr,'Unikalna scena wskazana w wersjonowanym indeksie oceny operatora.')
    machine=sources.get('training_machine')
    if machine:
        path=sources['paths']['training_machine'];base=Path(machine['archive']['payload_root']);comparison=machine['comparison'];provenance=machine['provenance']
        main=b.ref(path,record='/archive',method='ARCHIVE_MANIFEST_AND_LOCAL_SHA_COMPARISON')
        original=b.ref(machine['archive']['path'],expected=machine['archive']['sha256'],unit='unaltered source audit archive')
        b.node('machine:archive','artifact','Maszyna treningowa — dołączony audyt','Źródła','Osobna warstwa metadanych. Integralność paczki i zgodność lokalnych plików sprawdzono; oryginalnych danych nie zmieniano.',refs=[main,original],actions=[b.action('Tożsamość archiwum i zakres','source',[main],ref=main)],details=machine['archive'])
        for filename,label in [('08_INVENTORY_DO_POROWNANIA.csv','Inwentarz do porównania'),('07_SOURCE_FILES_SHA256.csv','Źródła i sumy SHA'),('10_FAKTY_DO_INTEGRACJI.csv','Rejestr faktów i ich ograniczeń')]:
            rr=b.ref(base/filename,method='IMPORTED_AUDIT_INVENTORY');b.nodes['machine:archive']['evidence'].append(rr);b.nodes['machine:archive']['actions'].append(b.action(label,'source',[rr],ref=rr))
        for binding in machine['dataset_bindings']:
            role=binding['role'];key=binding['dataset_key'];part=provenance[role.lower()];rr=b.ref(path,record='/provenance/'+role.lower(),method='REMOTE_AUDIT_METADATA_WITH_LOCAL_DATASET_BINDING');nid='machine:'+role.lower()
            if role=='MT':
                summary='Najwcześniejsza wskazana pula: SAMPLE_10K. Manifest ingest, staging i zatwierdzenia prowadzą do zgodnego bajtowo lokalnego zbioru MT. Pierwotny XML eksportu i akwizycja sprzed puli pozostają nieustalone.'
                steps=[dict(actor='Model',certainty='RECORDED_METADATA',text='Zapisano wcześniejsze automatyczne anotacje oraz model '+Path(provenance['annotation_models']['mt_annotation_model']['path']).name+'. To model wspomagający etykiety, nie rodzic wag bazowych MT.',evidence=[rr]),dict(actor='Program',certainty='LOCAL_SHA_VERIFIED',text='Powiązano obrazy i etykiety zbioru po SHA. Dwie wersje JPEG odróżniono od pierwotnych scen; nie naprawiano plików.',evidence=[rr]),dict(actor='Operator',certainty='RECORDED_METADATA',text='Zatwierdzony zbiór zawiera '+str(part['approved_entries'])+' wpisów; znacznik manual: '+str(part['approved_origins'].get('manual'))+'. Znacznik zatwierdzenia nie dowodzi ręcznego tworzenia wszystkich etykiet od zera.',evidence=[rr])]
            else:
                summary='GOLD i frozen są wersjami tych samych cropów. Zachowane metadane rozdzielają ręczne GT, asystę i użycie AZ; nie są nową oceną semantyczną znaków.'
                counts=part['provenance_counts'];steps=[dict(actor='Model',certainty='RECORDED_METADATA',text='PZ2 wskazuje '+Path(provenance['annotation_models']['mz_annotation_model']['path']).name+'. Zapis gt_assist_confirmed: '+str(counts.get('gt_assist_confirmed'))+' cropów. Nie utożsamiano modelu anotacji z inicjalizacją treningu MZ.',evidence=[rr]),dict(actor='Program',certainty='LOCAL_SHA_VERIFIED',text='Cropy, etykiety i fingerprint frozen odpowiadają lokalnej kopii. GOLD/frozen nie są sumowane jako nowe przykłady.',evidence=[rr]),dict(actor='Operator',certainty='RECORDED_METADATA',text='Manual: '+str(counts.get('manual'))+'; lokalne zatwierdzenia ponownie użytych AZ: '+str(part['az_reuse_summary'].get('local_review_approved_items'))+'. Legacy bez pełnej ścieżki anotacji: '+str(counts.get('legacy_untracked'))+'.',evidence=[rr])]
            report_ref=b.ref(base/('01_POCHODZENIE_MT.md' if role=='MT' else '02_POCHODZENIE_MZ.md'),method='REMOTE_AUDIT_REPORT')
            b.node(nid,'process',role+' — pochodzenie i etapy GT',role,summary,refs=[rr,report_ref],steps=steps,actions=[b.action('Otwórz raport pochodzenia','source',[report_ref],ref=report_ref),b.action('Zachowane obrazy i GT','training_gt',[rr],dataset_key=key)],details=part)
            b.edge(b.dataset_ids[key],nid,'produced_by',rr,'SHA obrazów, etykiet oraz split fingerprint wiążą audyt z tą lokalną kopią.')
            b.edge(nid,'machine:archive','included_in_report',rr,'Odczytana warstwa audytu źródłowego; bez zmiany datasetu.')
        rr=b.ref(path,record='/comparison',method='RECOMPUTED_FROM_PORTABLE_INVENTORY')
        b.node('machine:overlap','artifact','MT/MZ — sceny, splity i tożsamość JPEG','Rozłączność',str(comparison['shared_original_sources'])+' wspólnych oryginalnych scen; '+str(len(comparison['mt_cross_split']))+' konfliktów splitów MT. Wcześniejsze '+str(comparison['shared_effective_mt_source_hashes'])+' porównywało efektywne bajty MT z tożsamością scen MZ.',refs=[rr],actions=[b.action('Macierz splitów i listy SHA','source',[rr],ref=rr)],details=comparison)
        if 'audit:independence' in b.nodes:b.edge('machine:overlap','audit:independence','included_in_report',rr,'Nowe mapowanie źródło → efektywny JPEG uzupełnia wcześniejszy audyt, bez podmiany jego danych.')
        rr=b.ref(path,record='/provenance/recovery_matched_local_files',method='LOCAL_SOURCE_BYTES_MATCH_REMOTE_SHA')
        b.node('machine:recovery','artifact','MZ — odzyskane źródła AZ','MZ','Odzyskane ścieżki powiązano z zachowanymi source_image_id przez SHA. Import AZ jest użyciem istniejących cropów; nie dodaje automatycznie nowych scen.',refs=[rr],actions=[b.action('Ścieżki i potwierdzenia SHA','source',[rr],ref=rr)],details=dict(remote=provenance['remote_recovery'],local=provenance['recovery_matched_local_files']))
        b.edge('machine:recovery','machine:mz','input_of',rr,'Identyfikatory źródłowych scen wiążą te rekordy z anotacjami MZ.')
        for i,duplicate in enumerate(comparison['mz_repeated_crops']):
            rr=b.ref(path,record='/comparison/mz_repeated_crops/'+str(i),method='LOCAL_IMAGE_AND_LABEL_BYTES_VERIFIED');binding=next(x for x in machine['dataset_bindings'] if x['role']=='MZ')
            refs=[rr]+[b.ref(r['image'],expected=r['image_sha256']) for r in duplicate['records']]+[b.ref(r['label'],expected=r['label_sha256']) for r in duplicate['records']]
            nid='machine:mz_duplicate:'+str(i)
            b.node(nid,'artifact','MZ — powtórzony crop w '+', '.join(duplicate['split']),'MZ','Identyczne bajty cropu, oddzielne rekordy i różne współrzędne etykiety. Nie jest to konflikt między splitami; GT pozostawiono bez zmian.',refs=refs,actions=[b.action('Otwórz oba cropy i etykiety','training_gt',refs,dataset_key=binding['dataset_key'],record_images=[r['image'] for r in duplicate['records']]),b.action('Różnice etykiet i SHA','source',[rr],ref=rr)],details=duplicate)
            b.edge(nid,'machine:overlap','included_in_report',rr,'Powtórzenie wykazano odrębnie od grup źródłowych i konfliktów cross-split.')
        for i,run in enumerate(machine['run_bindings']):
            rr=b.ref(path,record='/run_bindings/'+str(i),method='LOCAL_CHECKPOINT_CSV_AND_REMOTE_AUDIT_MATCH');nid='machine:run:'+run['run_id'];actions=[b.action('Otwórz porównanie zapisów','source',[rr],ref=rr)]
            if run['label']=='MZ-n':
                extra=b.ref(path,record='/mzn_discrepancy',method='LOCAL_HISTORY_CSV_LOG_COMPARISON');actions.insert(0,b.action('Dlaczego 30 i 80 oznaczają różne zapisy','source',[extra],ref=extra));refs=[rr,extra]
            else:refs=[rr]
            b.node(nid,'artifact',run['label']+' — potwierdzenie z maszyny treningowej','Modele','Best: '+str(run['best_epoch'])+'; wykonano '+str(run['epochs_executed'])+' epok; historyczny best: '+str(run['history_best_epoch_remote'])+'. Tożsamość checkpointu i CSV potwierdzono lokalnie.',refs=refs,actions=actions,details=run)
            b.edge(nid,b.run_ids[run['run_id']],'included_in_report',rr,'Ten sam run i identyczne SHA checkpointu oraz CSV; nie nadpisano snapshotu.')
    add_preparation_history(b)
    for edge in b.edges:
        if edge['source'] not in b.nodes or edge['target'] not in b.nodes:raise ValueError('Dangling native graph relation')
    return dict(schema='alpr.research_graph.v1',title='DAY/NIGHT na EVAL396 — przebieg badań i dowody',nodes=b.nodes,relations=b.edges,evidence=b.evidence,issues=sources['issues'],
                index=dict(datasets=b.dataset_ids,runs=b.run_ids,models=b.model_ids,pairs=b.pair_ids,labels=labels,categories=b.category_ids),inference_performed=False)


def add_preparation_history(b):
    """Two process cards over existing datasets, native views and saved metadata."""
    h=b.s.get('preparation_history')
    if not h:return
    def ref(key):
        s=h['sources'].get(key,{})
        return b.ref(s.get('path'),expected=s.get('sha256'),method=s.get('method','UNKNOWN'),reason='' if s else 'Brak zachowanego zapisu: '+key)
    rr={k:ref(k) for k in ('author','session','manifest','draft','source_freeze','import','gt_freeze','gt_sources','selection','included','excluded','mt_assist','mz_assist','extract','pz3','pz2_history','mt_preparation','migration','sorter_docs')}
    def source(label,key):return b.action(label,'source',[rr[key]],ref=rr[key])
    def tab(title,columns,rows):
        return dict(title=title,columns=columns,rows=[dict(cells=['N/A' if c is None else str(c) for c in cells],node_ids=[n for n in ids if n in b.nodes]) for cells,ids in rows])
    def link(a,z,r,basis,certainty='RECORDED'):
        if a in b.nodes and z in b.nodes:b.edge(a,z,'input_of',r,basis,certainty)
    author=h['author'];base='history:base_preparation';ev='history:eval_preparation'
    limits=['Brak pełnego dziennika ręcznych korekt i zatwierdzeń każdego obiektu.',
            'Deklaracja pochodzenia puli nie przypisuje źródła publikacji ani autora do każdego pliku. SHA identyfikuje plik, nie jego autorstwo.']
    b.node('history:base_pool','artifact','Pierwotna pula fotografii — deklaracja autora','Historia przygotowania',author['base_origin']+' Tytuł i pełne dane cytowania pracy Wasilewskiego oraz mapa źródło → plik: nieustalone.',refs=[rr['author']],actions=[source('Otwórz deklarację autora','author')],details=dict(method='AUTHOR_STATEMENT',per_file_origin_mapping=None,wasilewski_citation=None))
    actions=[source('Przygotowanie MT i dwie wersje JPEG','mt_preparation'),source('Zapis migracji projektów','migration')]
    for role in ('mt','mz'):
        node=b.nodes.get('machine:'+role)
        if node:actions.extend(a for a in node['actions'] if a['kind']=='training_gt')
    for i,a in enumerate(actions):
        if a['kind']=='training_gt':actions[i]=dict(a,label=('Fotografie i GT MT' if i==2 else 'Wycinki i GT MZ'))
    b.node(base,'process','Przygotowanie zbiorów bazowych MT/MZ','Historia przygotowania',
        'Jedna pula źródłowa, dwa tory oznaczeń: Z2 → zdjęcia i tablice MT oraz PZ1 → PZ2/AZ → GOLD/PZ3 → wycinki i znaki MZ. GOLD i frozen są wersjami tych samych cropów. '+author['base_training_and_migration'],
        refs=[rr[k] for k in ('author','mt_preparation','migration','pz3','pz2_history')],steps=[
            dict(actor='Model',certainty='RECORDED_METADATA',text='Zachowane metadane opisują propozycje i asystę modeli. Szczegóły modeli anotacji prowadzą do istniejących kart MT/MZ; nie są to automatycznie wagi startowe treningu.',evidence=[rr['pz3']]),
            dict(actor='Program',certainty='DIRECT_RECORD',text='Import/odczyt, wycinanie PZ1, eksport PZ3, podziały i kontrola plików są odrębnymi etapami. Kontrola SHA nie potwierdza semantycznej poprawności GT.',evidence=[rr['pz3'],rr['mt_preparation']]),
            dict(actor='Operator',certainty='HISTORICAL_RECORD',text='Zachowano decyzje PZ2/AZ oraz statusy pochodzenia GT; brak pełnego dziennika kliknięć i ręcznej weryfikacji każdego bbox.',evidence=[rr['pz2_history']])],actions=actions,details=dict(gaps=limits+['Pełna bibliografia pracy Wasilewskiego: nieustalona.']))
    link('history:base_pool',base,rr['author'],'Pochodzenie puli według autora; brak przypisania konkretnego pliku.','AUTHOR_STATEMENT')
    base_rows=[(['Pula fotografii','Własne, internet, promotor; część z pracy Wasilewskiego','AUTHOR_STATEMENT'],['history:base_pool'])]
    for role in ('mt','mz'):
        nid='machine:'+role
        if nid in b.nodes:
            r=b.nodes[nid]['evidence'][0];link(base,nid,r,'Historia prowadzi do istniejącego toru zapisanych anotacji '+role.upper()+'.')
            total=next((r for r in b.nodes[nid]['details'].get('counts',[]) if r.get('split')=='ALL'),{})
            result=(str(total.get('images','N/A'))+' fotografii; '+str(total.get('annotation_rows','N/A'))+' etykiet tablic' if role=='mt' else str(total.get('images','N/A'))+' cropów; '+str(total.get('annotation_rows','N/A'))+' znaków; '+str(total.get('unique_source_sha','N/A'))+' scen')
            base_rows.append(([('Z2 → MT' if role=='mt' else 'PZ1 → PZ2/AZ → GOLD/PZ3 → MZ'),result,'Zachowane metadane i audyt'],[nid]))
    pz=h.get('pz2')
    if pz:
        b.node('history:pz2','artifact','PZ2/AZ — decyzje i eksport GOLD','Historia przygotowania',
            f"{pz['records']} rekordów → {pz['approved']} zaakceptowanych, {pz['excluded']} wykluczonych, {pz['pending']} oczekujących. Eksport zawiera {pz['characters']} znaków. Statusy perfect/needs_fix nie zastępują decyzji approved/excluded.",
            refs=[rr['pz2_history'],rr['pz3']],actions=[source('Historyczne rozliczenie decyzji','pz2_history'),source('Otwórz podsumowanie eksportu','pz3')],details=pz)
        link('history:pz2','machine:mz',rr['pz3'],'Zapisany eksport tej samej populacji cropów; bez sumowania GOLD i frozen.')
        base_rows.append((['Rozliczenie PZ2/AZ',f"{pz['approved']} / {pz['records']} zaakceptowanych; {pz['excluded']} wykluczonych; {pz['pending']} oczekujących",'HISTORICAL_RECORD; eksport DIRECT_RECORD'],['history:pz2']))
    for key,nid in b.dataset_ids.items():
        data=b.s['audit']['datasets'][key];linked=[r for r in b.s['audit']['runs'] if r['dataset_audit_key']==key]
        if any(not r.get('parent_run_id') for r in linked):
            link(base,nid,b.nodes[nid]['evidence'][0],'Istniejący bazowy zbiór i jego zapisany split; nie nowy dataset.')
            base_rows.append(([', '.join(b.labels[r['run_id']] for r in linked),b.nodes[nid]['summary'],'Zbiór / zdjęcia / etykiety'],[nid]))
        for r in linked:
            if not r.get('parent_run_id'):link(base,b.run_ids[r['run_id']],b.nodes[b.run_ids[r['run_id']]]['evidence'][0],'Zachowany run bazowy; dalszy rodowód prowadzi do modeli DAY/NIGHT.')
    link(base,'machine:overlap',b.nodes['machine:overlap']['evidence'][0] if 'machine:overlap' in b.nodes else rr['author'],'Znane wspólne sceny i konflikty; brak certyfikatu pełnej niezależności.')
    b.nodes[base]['details']['tables']=[tab('Dwa tory przygotowania',['Etap','Zapisany wynik / zakres','Rodzaj dowodu'],base_rows)]
    b.node('history:eval_pool','artifact','Rzeczywiste zdjęcia DAY/NIGHT — deklarowane źródło','Historia przygotowania',author['eval_origin']+' Nie zachowano mapy plik → post. Są to rzeczywiste fotografie do oceny, a nie syntetyczne obrazy treningowe.',refs=[rr['author']],actions=[source('Otwórz deklarację autora','author')],details=dict(method='AUTHOR_STATEMENT',per_file_facebook_posts=None))
    scan=h.get('scan') or {};manual=h.get('manual');sel=h.get('selection')
    scan_ref=rr['session'] if scan.get('method')=='DIRECT_RECORD' else b.ref(h['sources']['author']['path'],expected=h['sources']['author']['sha256'],record='/historical_prescan_fallback',method='HISTORICAL_RECORD')
    model_scope=', '.join(str(m.get('model_id')) for m in scan.get('models',[])) or 'nieustalony'
    b.node('history:sorter_scan','artifact','Sortownia — zapis automatycznego skanu','Historia przygotowania',
        f"{scan.get('total','N/A')} pozycji; {scan.get('eligible','N/A')} dopuszczonych do przeglądu. To nie liczba indywidualnie obejrzanych fotografii. Inventory: {model_scope}. "+('Brak zapisu kontraktu eksperymentu w tej sesji; późniejszy pełny kontrakt nie działa wstecz.' if not scan.get('experiment_contract') else 'Kontrakt wskazuje zapis sesji.'),
        refs=[scan_ref,rr['sorter_docs']],actions=[b.action('Otwórz zapis skanu','source',[scan_ref],ref=scan_ref),source('Dokumentacja i późniejszy kontrakt','sorter_docs')],details=scan)
    b.node('history:manual_selection','artifact','Sortownia — ręczny DAY/NIGHT i kopia','Historia przygotowania',
        (f"Ręcznie wybrano {manual['total']} scen: "+', '.join(f"{k} {v}" for k,v in manual['domains'].items())+f". Skopiowano {manual['copied']} plików. Dobór nie był losowy." if manual else 'Nie potwierdzono zgodności zapisów sesji, szkicu, kopii i referencji.'),
        refs=[rr['manifest'],rr['draft'],rr['source_freeze'],rr['import']],actions=[source('Otwórz zapisany manifest','manifest'),source('Otwórz szkic decyzji','draft'),source('Otwórz zapis zamrożenia źródeł','source_freeze')],details=manual or dict(status='NOT_VERIFIED'))
    b.node('history:gt_reference','artifact','Referencja przed wykluczeniami — GT Z2/Z3','Historia przygotowania',
        (f"GT dla {sel['gt_counts']['scenes']} scen i {sel['gt_counts']['plates']} tablic zamrożono {sel['gt_created']}. Późniejsza selekcja korzysta z tej referencji; nie jest nowym GT." if sel else 'Nie potwierdzono powiązania zamrożonego GT z selekcją.'),
        refs=[rr[k] for k in ('gt_freeze','gt_sources','mt_assist','mz_assist','extract')],actions=[source('Otwórz manifest GT','gt_freeze'),source('Zapis asysty MT i edycji','mt_assist'),source('Zapis asysty MZ','mz_assist')],details=dict(gt_counts=(sel or {}).get('gt_counts'),complete_click_journal=False))
    b.node('history:mt_exclusions','artifact','Późniejsza selekcja — kolizje MT','Historia przygotowania',
        (f"Wykluczono {len(sel['excluded'])} scen: "+', '.join(f"{k} {v}" for k,v in sel['excluded_domains'].items())+'. Powód i modele wskazuje lista; historyczny zbiór i GT pozostają bez zmian.' if sel else 'Brak potwierdzonego podziału referencji na włączone i wykluczone sceny.'),
        refs=[rr['selection'],rr['included'],rr['excluded']],actions=[source('Otwórz wykluczenia i powody','excluded'),source('Otwórz selekcję EVAL396','selection')],details=sel or dict(status='NOT_VERIFIED'))
    # The chain records historical stages, not a newly executed procedure.
    for a,z,r in [('history:eval_pool','history:sorter_scan',rr['author']),('history:sorter_scan','history:manual_selection',rr['manifest']),('history:manual_selection','history:gt_reference',rr['gt_sources']),('history:gt_reference','history:mt_exclusions',rr['selection']),('history:mt_exclusions','cohort:eval396',rr['selection'])]:
        link(a,z,r,'Zachowana kolejność przygotowania; szczegóły i granice w karcie dowodu.','AUTHOR_STATEMENT' if a=='history:eval_pool' else 'RECORDED' if h['checks'].get('manual_to_frozen') and sel else 'NOT_VERIFIED')
    ev_actions=[source('Otwórz zapisany manifest Sortowni','manifest'),source('Otwórz selekcję i jej GT','selection')]
    if 'package:eval396' in b.nodes:ev_actions.extend(a for a in b.nodes['package:eval396']['actions'] if a['kind']=='package')
    result_refs=[]
    for result in h.get('saved_results',[]):
        r=ref(result['key']);result_refs.append(r);ev_actions.append(b.action(result['label'],'source',[r],ref=r))
    b.node(ev,'process','Przygotowanie EVAL396 z Menadżerem obrazów','Historia przygotowania',
        'Źródło puli według autora: grupy Facebook. Sortownia automatycznie filtrowała pliki; operator ręcznie wybierał DAY/NIGHT. Następnie przygotowano i zamrożono GT, a późniejsza kontrola rodowodu wykluczyła kolizje MT. EVAL396 służył ocenie i wyborowi konfiguracji, nie uczeniu ani niezależnemu końcowemu testowi.',
        refs=[rr[k] for k in ('author','session','manifest','gt_freeze','selection')]+result_refs,steps=[
            dict(actor='Model',certainty='DIRECT_RECORD',text='Zachowane runy asysty MT i MZ opisują propozycje adnotacji. Ich surowe liczności nie są licznością końcowego GT.',evidence=[rr['mt_assist'],rr['mz_assist']]),
            dict(actor='Program',certainty=scan.get('method','UNKNOWN'),text='Automatyczny skan używał inventory wskazanego w sesji. Kopiowanie i kontrola SHA są oddzielne od ręcznego DAY/NIGHT i zatwierdzania GT.',evidence=[scan_ref,rr['manifest']]),
            dict(actor='Operator',certainty='DIRECT_RECORD' if manual else 'NOT_VERIFIED',text='Szkic i manifest zachowują decyzje DAY/NIGHT; run MT zapisuje edycje, a frozen GT decyzje referencyjne. Brak pełnego historycznego dziennika korekt każdego obiektu.',evidence=[rr['draft'],rr['mt_assist'],rr['gt_freeze']])],actions=ev_actions,details=dict(gaps=limits+['Kontrola dokładnych SHA nie wyklucza podobnych ujęć ani nieznanego upstream.'],checks=h['checks']))
    for nid in ('history:eval_pool','history:sorter_scan','history:manual_selection','history:gt_reference','history:mt_exclusions','cohort:eval396','package:eval396','paired:gt_crop_e2e'):
        if nid in b.nodes:link(ev,nid,b.nodes[nid]['evidence'][0],'Otwórz istniejący etap lub wynik bez uruchamiania analizy.', 'AUTHOR_STATEMENT' if nid=='history:eval_pool' else 'RECORDED')
    for nid in list(b.nodes):
        if nid.startswith(('evaluation:','result:')):link(ev,nid,b.nodes[nid]['evidence'][0],'Zapisane oceny na tej kohorcie; dostęp do rekordów i natywnego Canvas.')
    rows=[(['Źródło','Grupy Facebook','Deklaracja autora; brak mapy plik → post'],['history:eval_pool'])]
    for key,label in [('total','Pozycje skanu'),('excluded_model_overlap','Wyłączone przez inventory modelu'),('duplicate_candidate','Kandydaci duplikatów'),('unreadable','Nieczytelne pliki'),('eligible','Dopuszczone do przeglądu')]:
        rows.append(([label,f"{scan.get(key,'N/A')} / {scan.get('total','N/A')} plików",scan.get('method','UNKNOWN')],['history:sorter_scan']))
    if manual:rows.append((['Ręczny wybór',f"{manual['total']} scen: "+', '.join(f"{v} {k}" for k,v in manual['domains'].items()),f"Wybrane z {scan.get('eligible','N/A')} dopuszczonych; nie losowo"],['history:manual_selection']))
    if sel:
        rows.extend([(['GT przed wykluczeniami',f"{sel['gt_counts']['scenes']} scen; {sel['gt_counts']['plates']} tablic",'Zamrożone przed selekcją'],['history:gt_reference']),
            (['Wykluczenia MT',str(len(sel['excluded']))+' scen: '+', '.join(f"{v} {k}" for k,v in sel['excluded_domains'].items()),'Exact source SHA; zachowana lista'],['history:mt_exclusions']),
            (['Końcowy EVAL396',f"{sel['counts']['scenes']['ALL']} scen: {sel['counts']['scenes']['DAY']} DAY / {sel['counts']['scenes']['NIGHT']} NIGHT",'Selekcja z zachowanego GT'],['cohort:eval396'])])
    b.nodes[ev]['details']['tables']=[tab('Od puli zdjęć do EVAL396',['Etap','Liczność / jednostka','Podstawa i granica'],rows)]


def attach_mobile_image_evidence(graph,catalog_path):
    """Append source-bound cards to a new saved graph; never rewrite its old nodes."""
    catalog_path=Path(catalog_path).resolve();catalog=read(catalog_path)
    if catalog.get('schema')!='alpr.mobile.image_path_catalog.v1':raise ValueError('MOBILE_IMAGE_CATALOG_SCHEMA')
    b=Builder(dict(proof={},paths={}));catalog_ref=b.ref(catalog_path,unit='saved session image paths')
    attached=[]
    for item in catalog['sessions']:
        args=item['args'];refs=[catalog_ref,b.ref(args['archive'],expected=args['archive_sha256'],unit='Android session archive')]
        if args.get('evaluation'):refs.append(b.ref(args['evaluation'],expected=args['evaluation_sha256'],unit='saved frame-to-photo identity'))
        nid=token('mobile-images',args['archive_sha256'])
        if nid in graph['nodes']:raise ValueError('MOBILE_IMAGE_NODE_ALREADY_EXISTS')
        label=item['experiment'];summary=(f"{label}: {item['frames']} zapisów klatek. {item['original_bindings']} ma zapisane powiązanie z oryginałem. "
            'Kamera, obszar TV, wycinek i OCR są odrębnymi dowodami. Brak potwierdzonego końcowego wyniku użytkownika pozostaje N/A. '
            'To dostęp do historycznej sesji, nie nowy pomiar ani wyjaśnienie przyczyn wszystkich błędów.')
        action=b.action('Obrazy z telefonu — '+label,'mobile_images',refs,**args)
        b.node(nid,'artifact',label+' — zapisana ścieżka obrazu','Tor mobilny — zapisane sesje',summary,refs=refs,actions=[action],
               details=dict(experiment=label,selections=item['selections'],image_path_source=args,
                            unavailable_policy='Brak dowodu = N/A; bez rekonstrukcji i bez utożsamienia konsensusu z widocznym tekstem.'))
        attached.append((nid,label))
    graph['nodes'].update(b.nodes);graph['evidence'].update(b.evidence)
    for q in graph['questions']:
        if q['number'] not in (8,10,11):continue
        ids=[nid for nid,label in attached if q['number']==8 or label=='F6']
        q['node_ids']=list(dict.fromkeys(q['node_ids']+ids));q['mobile_image_node_ids']=ids
    return graph
