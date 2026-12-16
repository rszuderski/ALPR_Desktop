"""Versioned dynamic-MZ resources through the existing authenticated Worker job.

The daemon-facing functions use only stdlib. Native PZ1 validation remains in
the preparing Desktop and the owned execution child, never the idle service.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path,PurePosixPath
import shutil

from .common import digest,sha256,relative_name,valid_sha,inside,read_json,atomic_json

SCHEMA='alpr.worker.dynamic_mz.v1'
PROOF_SCHEMA='alpr.worker.dynamic_mz_source.v1'
FEATURE='dynamic_mz_v1'
ASSETS=Path(__file__).resolve().parents[1]/'auto_annotation_tool/synthetic_plates/assets'


def asset_files():return sorted(p for p in ASSETS.rglob('*') if p.is_file() and p.suffix.lower() in ('.json','.png'))


def enabled(run):return bool(((run.get('training_protocol_requested') or {}).get('dynamic_mz') or {}).get('policy',{}).get('enabled'))


def capability():
    return dict(schema=SCHEMA,assets={p.relative_to(ASSETS).as_posix():sha256(p) for p in asset_files()},
                requests=['alpr.dynamic_mz_request.v1','alpr.dynamic_mz_request.v2','alpr.dynamic_mz_request.v3'],
                experiments=['alpr.mz_staged_plan.v1'],
                effect_sets=['alpr.pz1_effect_set.v1'],readout=['alpr.mz_readout_policy.v1'],
                policies={'alpr.dynamic_mz_policy.v2':dict(metrics=['ap50','ap50_95'],threshold_units=['pp','percent'])})


def seal(value):return dict(value,sha256=digest(value))


def check_seal(value,schema):
    if value.get('schema')!=schema or value.get('sha256')!=digest({k:v for k,v in value.items() if k!='sha256'}):
        raise ValueError('Niespójny manifest dynamicznego treningu Workera.')
    return value


def source_proof(source,workspace,recipe,*,readout=False,research_series=False):
    from auto_annotation_tool.training.dynamic_mz_data import inspect_source
    info=inspect_source(source,workspace=workspace,recipe=recipe)
    if research_series:
        from auto_annotation_tool.training.mz_series_data import audit_dataset
        audit=audit_dataset(source,workspace=workspace)
        if not audit['qualified_val'] or audit['qualified_val']!=audit['roles'].get('val',0):
            raise ValueError('VAL nie spełnia nowych warunków rzeczywistej oceny.')
        info['series_data_audit']=audit
    if readout:
        from auto_annotation_tool.training.dynamic_mz_readout import reference_items
        info['readout_items']=reference_items(source,info['rows'])
    info.pop('source')
    test=[r for r in info['rows'] if r['split']=='test']
    info['rows']=[r for r in info['rows'] if r['split'] in ('train','val')]
    info.update(test_image_count=len(test),test_artifact_sha256=sorted({r[k] for r in test for k in ('image_sha256','label_sha256')}),
                test_image_sha256=sorted({r['image_sha256'] for r in test}))
    return seal(dict(schema=PROOF_SCHEMA,**info))


def validate_proof(proof,dataset):
    check_seal(proof,PROOF_SCHEMA)
    if proof['evaluation_domain'] not in ('real','synthetic') or (proof['protocol']=='synthetic_experiment')!=(proof['evaluation_domain']=='synthetic'):
        raise ValueError('Domena walidacji nie odpowiada protokołowi PZ1.')
    files={r['path']:r['sha256'] for r in dataset['files']};sources={r['path']:r for r in dataset['sources']}
    images=set()
    for row in proof['rows']:
        role=row['split'];image=relative_name(row['image_path']);label=relative_name(row['label_path'])
        if role not in ('train','val') or not image.startswith('images/'+role+'/') or not label.startswith('labels/'+role+'/'):
            raise ValueError('TEST lub niespójny podział w dowodzie PZ1.')
        if image in images or files.get(image)!=row['image_sha256'] or files.get(label)!=row['label_sha256']:
            raise ValueError('Dowód PZ1 nie pasuje do przesyłanych obrazów i etykiet.')
        images.add(image)
        src=sources.get(image,{})
        if row.get('procedural_root')!=src.get('procedural_root'):
            raise ValueError('Niezgodne pochodzenie proceduralne PZ1.')
    if images!=set(sources):raise ValueError('Niepełny dowód źródeł dynamicznego MZ.')
    if set(proof['test_image_sha256']) & {r['sha256'] for r in dataset['sources']}:raise ValueError('Pliki TEST nie mogą być przesyłane do Workera.')
    for value in proof['reserved_number_hashes']+proof['test_artifact_sha256']:valid_sha(value)
    if proof['evaluation_domain']=='synthetic':
        for key in ('allocation_sha256','evaluation_sha256'):valid_sha(proof['protection'][key])
    if 'readout_items' in proof:
        expected={(r['image_path'],r['image_sha256'],r['label_sha256']) for r in proof['rows'] if r['split']=='val'}
        actual={(r['image_path'],r['image_sha256'],r['label_sha256']) for r in proof['readout_items']}
        if actual!=expected or len(actual)!=len(proof['readout_items']):raise ValueError('Populacja odczytu Workera nie odpowiada VAL.')
    if proof.get('series_data_audit'):
        audit=check_seal(proof['series_data_audit'],'alpr.mz_series_data_audit.v1')
        qualified={(r['image_sha256'],r['label_sha256']) for r in audit['records'] if r['split']=='val' and r['qualified']}
        actual={(r['image_sha256'],r['label_sha256']) for r in proof['rows'] if r['split']=='val'}
        if not qualified or qualified!=actual:raise ValueError('Audyt rzeczywistej walidacji nie odpowiada przesyłanemu VAL.')
    return proof


def inspect_transferred_source(root,proof,*,recipe):
    from auto_annotation_tool.training.dynamic_mz_data import label_histogram,recipe_from_source
    check_seal(proof,PROOF_SCHEMA);info=deepcopy(proof);info.pop('schema');info.pop('sha256')
    if recipe_from_source(root,recipe)!=info['recipe']:raise ValueError('Receptura Workera różni się od zamrożonej receptury PZ1.')
    hist={role:Counter() for role in ('train','val')};composition=Counter()
    for row in info['rows']:
        if row['split'] not in hist:raise ValueError('TEST poza wykonaniem dynamicznego MZ.')
        for key,h in (('image_path','image_sha256'),('label_path','label_sha256')):
            if sha256(inside(root,row[key]))!=row[h]:raise ValueError('Zmieniono przesłane źródło PZ1.')
        hist[row['split']].update(label_histogram(inside(root,row['label_path'])))
        if row['split']=='train':composition[row['origin']]+=1
    for role,key in (('train','histogram'),('val','val_histogram')):
        if any(hist[role][c]!=v for c,v in info[key].items()):raise ValueError('Niezgodne rzeczywiste liczności etykiet PZ1.')
    if any(composition[k]!=v for k,v in info['composition'].items()):raise ValueError('Niezgodny skład TRAIN0.')
    return dict(info,source=str(Path(root).resolve()))


def transport_inventory(inventory,proof):
    """Keep the qualified TRAIN/VAL projection; never ship C's TEST number plan."""
    result={k:deepcopy(inventory[k]) for k in ('status','unresolved_source_count','enumeration_error_count') if k in inventory}
    result.update(schema='alpr.worker.source_inventory.v1',capture='qualified_train_val_transfer',
                  original_inventory_sha256=digest(inventory),source_proof_sha256=proof['sha256'],
                  evaluation_domain=proof['evaluation_domain'],sample_count=len(proof['rows']))
    result['artifact_hashes']=[r for r in inventory['artifact_hashes'] if r['split'] in ('train','val')]
    for key in ('source_scene_hashes','procedural_root_hashes'):
        result[key]=[dict(r,splits=[s for s in r['splits'] if s in ('train','val')]) for r in inventory.get(key,[]) if set(r['splits'])&{'train','val'}]
    return result


def prepared_snapshot(root,proof):
    from auto_annotation_tool.training.model_provenance import build_dataset_training_provenance,_utc_now_iso
    inspect_transferred_source(root,proof,recipe=proof['recipe'])
    snapshot=build_dataset_training_provenance(root,target='char')
    snapshot.update(schema='alpr.training_dataset_snapshot.v1',captured_at=_utc_now_iso(),snapshot_source='frozen_at_training_start',
        evaluation_domain=proof['evaluation_domain'],experiment_protocol=proof['protocol'],worker_source_proof_sha256=proof['sha256'])
    # This is explicitly the execution subset, not a fabricated complete C
    # experiment inventory. The original source identity remains in input_snapshot.
    snapshot['worker_source_inventory']=read_json(Path(root)/'source_inventory.json')
    return snapshot


def derived(name):
    parts=PurePosixPath(name).parts
    if len(parts)>=4:parts=parts[-4:]
    return (len(parts)==4 and parts[0]=='dynamic_mz' and parts[1]=='revisions' and parts[3] in ('data.yaml','train.txt','val.txt')) or name.endswith(('.cache','.tmp','.lock','.pt.pending'))


def resume_member(name,series=False):
    return name.startswith('dynamic_mz/') or name in ('train/results.csv','train/args.yaml') or (series and (name=='mz_series.json' or name.startswith('series_runs/')))


def freeze(run,native,dataset,proof,paths):
    spec=deepcopy(run['training_protocol_requested']['dynamic_mz'])
    spec['recipe']=deepcopy(proof['recipe'])
    # Freeze the resolved PZ1 recipe, also when the UI inherited it from source.
    run['training_protocol_requested']['dynamic_mz']=spec
    for key in ('training_dataset_snapshot','training_dataset_input_snapshot'):
        snapshot=run.get(key)
        if snapshot and snapshot.get('training_source_hash_inventory'):
            inventory=snapshot.pop('training_source_hash_inventory')
            snapshot['worker_source_inventory']=transport_inventory(inventory,proof)
    assets=[]
    for path in asset_files():
        row=dict(path=path.relative_to(ASSETS).as_posix(),sha256=sha256(path),size=path.stat().st_size)
        assets.append(row);paths[row['sha256']]=str(path)
    files=[];previous={};root=Path(run['output_dir'])
    if native.get('resume_from'):
        from auto_annotation_tool.training.dynamic_mz_data import verify_frozen
        series=(root/'mz_series.json').is_file()
        roots=list((root/'series_runs').glob('*/dynamic_mz')) if series else [root/'dynamic_mz']
        for directory in roots:verify_frozen(directory)
        for path in sorted(root.rglob('*')):
            name=path.relative_to(root).as_posix()
            if not path.is_file() or path.is_symlink() or name.startswith('_ipc/') or derived(name):continue
            previous[name]=sha256(path)
            if not resume_member(name,series):continue
            row=dict(path=name,sha256=previous[name],size=path.stat().st_size)
            files.append(row);paths[row['sha256']]=str(path)
    value=dict(schema=SCHEMA,source_proof=proof,assets=assets,resume_files=files,previous_outputs=previous)
    validate(value,dataset,run,dict(sha256=sha256(native['resume_from'])) if native.get('resume_from') else None)
    return value


def validate(value,dataset,run,resume):
    if value.get('schema')!=SCHEMA or not enabled(run):raise ValueError('Brak zgodnej konfiguracji dynamicznego MZ.')
    validate_proof(value['source_proof'],dataset)
    spec=run['training_protocol_requested']['dynamic_mz']
    from auto_annotation_tool.training.dynamic_mz_policy import normalize,validate_names
    normalize(spec.get('policy'));validate_names(value['source_proof']['names'])
    if spec.get('schema') not in ('alpr.dynamic_mz_request.v1','alpr.dynamic_mz_request.v2','alpr.dynamic_mz_request.v3') or spec.get('recipe')!=value['source_proof']['recipe']:
        raise ValueError('Niezgodna receptura wykonawcza dynamicznego MZ.')
    if spec['schema'] in ('alpr.dynamic_mz_request.v2','alpr.dynamic_mz_request.v3'):
        effects=check_seal(spec.get('effect_set',{}),'alpr.pz1_effect_set.v1')
        if sum(r['weight'] for r in effects['items'])!=10000:raise ValueError('Nieprawidłowe udziały profili Workera.')
        resources={r['path']:r['sha256'] for r in value['assets']}
        for item in effects['items']:
            profile=check_seal(item['profile'],'alpr.pz1_effect_snapshot.v1')
            if profile['resources']!=resources:raise ValueError('Brak zgodnych zasobów wybranego profilu efektów.')
        if spec.get('readout',{}).get('schema')!='alpr.mz_readout_policy.v1' or 'readout_items' not in value['source_proof']:
            raise ValueError('Brak zamrożonej populacji lub konfiguracji odczytu MZ.')
    asset_names=set()
    for row in value['assets']:
        name=relative_name(row['path']);valid_sha(row['sha256'])
        if Path(name).suffix.lower() not in ('.json','.png') or name in asset_names or type(row['size']) is not int or row['size']<=0:raise ValueError('Nieprawidłowy zasób generatora.')
        asset_names.add(name)
    if not asset_names:raise ValueError('Brak zasobów istniejącego generatora.')
    seen=set()
    series=spec['schema']=='alpr.dynamic_mz_request.v3'
    if series:
        from auto_annotation_tool.training.mz_staged_policy import normalize as plan,horizon
        configured=plan(spec['experiment']['plan'])
        if int(run['epochs'])!=horizon(configured):raise ValueError('Inny horyzont porównania etapowego Workera.')
    for row in value['resume_files']:
        name=relative_name(row['path']);valid_sha(row['sha256'])
        if name.casefold() in seen or derived(name) or not resume_member(name,series):
            raise ValueError('Niedozwolony lub powtórzony plik wznowienia.')
        if 'test' in PurePosixPath(name).parts:raise ValueError('TEST poza stanem wykonawczym.')
        if type(row['size']) is not int or row['size']<0:raise ValueError('Nieprawidłowy rozmiar stanu wznowienia.')
        seen.add(name.casefold())
    if bool(resume)!=bool(seen):raise ValueError('Wznowienie dynamiczne wymaga pełnego pakietu stanu.')
    if resume:
        required={'mz_series.json','series_runs/training_history.json'} if series else {'dynamic_mz/frozen.json','dynamic_mz/resume.json','dynamic_mz/active.json'}
        if not required<=seen or not any(r['sha256']==resume['sha256'] and r['path'].endswith('.pt') for r in value['resume_files']):
            raise ValueError('Niepełny pakiet dynamicznego wznowienia.')
    for name,h in value.get('previous_outputs',{}).items():relative_name(name);valid_sha(h)


def validate_capability(job,capabilities):
    value=job.get('dynamic_mz')
    if not value:return
    expected=dict(schema=SCHEMA,assets={r['path']:r['sha256'] for r in value['assets']})
    actual=capabilities.get('features',{}).get(FEATURE,{})
    if any(actual.get(k)!=v for k,v in expected.items()):
        raise ValueError('Worker nie obsługuje tej wersji dynamicznego MZ lub zasobów generatora. Nie uruchomiono treningu statycznego.')
    from auto_annotation_tool.training.dynamic_mz_policy import normalize,selection,SCHEMA as POLICY_SCHEMA
    policy=normalize(job['run']['training_protocol_requested']['dynamic_mz']['policy'])
    spec=job['run']['training_protocol_requested']['dynamic_mz']
    if spec['schema'] in ('alpr.dynamic_mz_request.v2','alpr.dynamic_mz_request.v3') and (spec['schema'] not in actual.get('requests',[]) or
            spec['effect_set']['schema'] not in actual.get('effect_sets',[]) or spec['readout']['schema'] not in actual.get('readout',[])):
        raise ValueError('Worker nie obsługuje wybranych profili efektów i oceny odczytu V6. Zaktualizuj stanowisko.')
    if spec['schema']=='alpr.dynamic_mz_request.v3' and spec['experiment']['plan']['schema'] not in actual.get('experiments',[]):
        raise ValueError('Worker nie obsługuje porównania etapowego V8. Zaktualizuj stanowisko.')
    if policy['schema']==POLICY_SCHEMA:
        support=actual.get('policies',{}).get(POLICY_SCHEMA,{})
        metric,_,unit=selection(policy)
        if metric not in support.get('metrics',[]) or unit not in support.get('threshold_units',[]):
            raise ValueError('Worker nie obsługuje wybranej metryki lub jednostki progu dynamicznego MZ. Zaktualizuj stanowisko.')


def restore_bundle(job,store,output):
    value=job.get('dynamic_mz')
    if not value:return None
    output=Path(output)
    for row in value['resume_files']:
        source=store.path(row['sha256']);target=inside(output,row['path'])
        if source is None:raise ValueError('Brak zasobu pełnego wznowienia.')
        if target.exists() and sha256(target)!=row['sha256']:raise ValueError('Kolizja pliku wznowienia.')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(source,target)
        if sha256(target)!=row['sha256']:raise ValueError('Błąd zapisu stanu wznowienia.')
    if not job.get('resume'):return None
    dynamic=output/'dynamic_mz';identity=job['run']['id']
    if (output/'mz_series.json').is_file():
        series=check_seal(read_json(output/'mz_series.json'),'alpr.mz_series.v1')
        if series['series_id']!='MZS-'+identity:raise ValueError('Inna tożsamość serii Workera.')
        node=series['nodes'][series['active_node']];identity=node['run_id'];dynamic=inside(output,node['dynamic_root'])
    pointer=read_json(dynamic/'resume.json')
    if pointer['run_id']!=identity or pointer['sha']!=job['resume']['sha256']:raise ValueError('Checkpoint nie należy do wznawianego przebiegu.')
    return inside(dynamic,pointer['path'])


def relocate_series(output,dataset,model):
    """Rebase operational aliases only; all signed evidence stays byte-identical."""
    output=Path(output)
    from auto_annotation_tool.training.dynamic_mz_data import materialize_views
    if not (output/'mz_series.json').is_file():
        materialize_views(output/'dynamic_mz');return
    series=check_seal(read_json(output/'mz_series.json'),'alpr.mz_series.v1')
    history_path=output/'series_runs/training_history.json';history=read_json(history_path)
    for node in series['nodes'].values():
        if not node.get('run_id'):continue
        run=history['runs'][node['run_id']];old=Path(run['output_dir']);new=inside(output,node['dynamic_root']).parent
        for key in ('last_weights','best_weights','report_html','plots_dir'):
            if run.get(key):
                previous=Path(run[key])
                if previous.is_relative_to(old):run[key]=str(new/previous.relative_to(old))
        run.update(output_dir=str(new),dataset_path=str(dataset),base_model=str(model))
        materialize_views(new/'dynamic_mz')
    atomic_json(history_path,history)
