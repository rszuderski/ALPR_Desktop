"""One PZ1 execution plan; existing real augmentation and procedural engines.

Goals are additional accepted character occurrences, not image counts. A
bounded real-source plan runs first; residual goals are computed from its
actual labels. Unsuccessful native augmentation is not silently admitted.
"""
from __future__ import annotations
from dataclasses import asdict, replace
from pathlib import Path
from collections import Counter
import json
import hashlib
import shutil
import uuid

from . import pz1_procedural_plan as p

SCHEMA='alpr.pz1_unified_plan.v1'
RECEIPT_SCHEMA='alpr.pz1_unified_execution.v1'
PROTOCOL_SCHEMA='alpr.pz1_unified_plan.v2'


def normalize_goals(goals):
    from ..synthetic_plates.grammar import ALPHABET
    if not isinstance(goals,dict) or not set(goals)<=set(ALPHABET):
        raise ValueError('Cele muszą odpowiadać 36 klasom MZ.')
    for key,value in goals.items():p._integer(value,'Dodatkowe wystąpienia '+key,0,20_000_000)
    return {key:value for key,value in sorted(goals.items()) if value}


def create_plan(procedural,bound,profile,goals=None,*,protocol=None,evaluation=None,material_recipe=None,crop_presets=None):
    from .dataset_augmentation import augmentation_profile_from_mapping
    from . import pz1_protocol as protocols
    profile=augmentation_profile_from_mapping(asdict(profile) if not isinstance(profile,dict) else profile,target='char')
    budget=p._integer(profile.extra_count,'Limit augmentacji wycinków',0,100000)
    composition=profile.train_composition
    if protocol is not None:
        if protocol not in protocols.PROTOCOLS:raise ValueError('Nieznany protokół eksperymentu.')
        composition='mixed' if protocol==protocols.REAL_MIXED else 'synthetic_only'
        profile=replace(profile,train_composition=composition)
    if composition not in ('mixed','synthetic_only'):raise ValueError('Nieznany skład TRAIN.')
    goals=normalize_goals(goals or {})
    procedural=p.validate_plan(procedural,bound) if procedural is not None else None
    old_targets=procedural['config']['targets'] if procedural else {}
    if old_targets:
        if goals and goals!=old_targets:raise ValueError('Dwa różne cele klas. Zatwierdź jedną konfigurację celów.')
        goals=normalize_goals(old_targets)
    if not budget and not procedural:raise ValueError('Ustaw przynajmniej jedną metodę uzupełnienia TRAIN.')
    payload=dict(schema=SCHEMA,binding=p.clone(bound),composition=composition,
        goals=goals,goal_unit='additional_accepted_character_occurrences',
        execution_order=['real_crop_augmentation','procedural_plates'],
        real_profile=asdict(profile),real_image_budget=budget,procedural=procedural,
        procedural_request_budget=procedural['planned_requests'] if procedural else 0,
        goal_policy='bounded_no_automatic_budget_increase')
    payload=p.clone(payload)
    if crop_presets is not None:
        from .pz1_effect_presets import normalize,assigned
        if protocol not in (protocols.REAL_MIXED,protocols.SYNTHETIC_TRAIN):
            raise ValueError("Wybierz efekty wycinków TRAIN.")
        named=normalize(crop_presets,crops=True)
        if assigned(named,'train')>budget:
            raise ValueError("Presetom przypisano więcej obrazów niż zaplanowano.")
        payload['crop_presets']=named
    if protocol is not None:
        payload.update(schema=PROTOCOL_SCHEMA,protocol=protocol,evaluation=None)
        if protocol==protocols.SYNTHETIC:
            if bound.get('source') is not None or bound.get('protocol')!=protocol or bound['context'].get('project'):
                raise ValueError('Eksperyment C wymaga własnego planu w trybie swobodnym.')
            if budget or procedural is None:raise ValueError('Eksperyment C wymaga proceduralnego TRAIN bez realnych augmentacji.')
            payload['evaluation']=protocols.normalize_evaluation(evaluation,bound)
            if material_recipe is not None:
                from .pz1_material_recipe import checked_recipe
                payload['material_recipe']=checked_recipe(material_recipe,payload)
        elif evaluation is not None:raise ValueError('Rzeczywista ocena pochodzi z chronionego splitu bazowego.')
    return dict(payload,sha256=p.fingerprint(payload))


def validate_plan(plan):
    if plan.get('schema') not in (SCHEMA,PROTOCOL_SCHEMA):raise ValueError('Nieznany wspólny plan TRAIN.')
    extra={}
    if plan['schema']==PROTOCOL_SCHEMA:
        extra=dict(protocol=plan['protocol'],evaluation=plan['evaluation'],material_recipe=plan.get('material_recipe'),
                   crop_presets=plan.get('crop_presets'))
    actual=create_plan(plan['procedural'],plan['binding'],plan['real_profile'],plan['goals'],**extra)
    if actual!=plan:raise ValueError('Zmieniono zamrożony plan TRAIN.')
    return actual


def histogram(root,*,allow_empty=False):
    from ..synthetic_plates.batch import train_histogram
    from ..synthetic_plates.grammar import ALPHABET
    raw={} if allow_empty and not any((Path(root)/'labels/train').rglob('*.txt')) else train_histogram(root)
    return {c:int(raw.get(c,0)) for c in ALPHABET}


def difference(after,before):
    if set(after)!=set(before):raise ValueError('Niezgodna mapa klas.')
    result={c:after[c]-before[c] for c in before}
    if any(v<0 for v in result.values()):raise ValueError('Zniknęły znaki z zamrożonego TRAIN.')
    return result


def remaining(goals,added):
    return {c:n-int(added.get(c,0)) for c,n in goals.items() if n>int(added.get(c,0))}


def _portable_config(root):
    import yaml
    from ..synthetic_plates.grammar import ALPHABET
    cfg=yaml.safe_load((root/'data.yaml').read_text('utf-8-sig'))
    if any(cfg.get(s)!=f'images/{s}' for s in ('train','val','test')):
        raise ValueError('Wspólny plan wymaga natywnego splitu z lokalnymi ścieżkami.')
    cfg.pop('path',None);cfg.update(names=list(ALPHABET),nc=36)
    return cfg


def _copy_native(source,destination):
    if destination.exists():raise ValueError('Katalog roboczy już istnieje.')
    if any(path.is_symlink() for path in source.rglob('*')):raise ValueError('Dataset zawiera dowiązania symboliczne.')
    shutil.copytree(source,destination,ignore=shutil.ignore_patterns('*.cache'))
    import yaml
    from ..synthetic_plates.batch import atomic
    atomic(destination/'data.yaml',yaml.safe_dump(_portable_config(source),allow_unicode=True,sort_keys=False).encode())


def _relative(root,value):
    path=(root/str(value)).resolve()
    return path.relative_to(root.resolve()).as_posix()


def _label_counts(path):
    from ..synthetic_plates.grammar import ALPHABET
    result=Counter()
    for line in path.read_text('utf-8-sig').splitlines():
        if not line.strip():continue
        fields=line.split()
        if len(fields)!=5 or not fields[0].isdigit() or not 0<=int(fields[0])<36:
            raise ValueError('Nieprawidłowa etykieta MZ: '+str(path))
        result[ALPHABET[int(fields[0])]]+=1
    return result


def _same_files(root,rows):
    from ..synthetic_plates.batch import sha
    for row in rows:
        for path_key,sha_key in (('image','image_sha256'),('label','label_sha256')):
            if sha(root/row[path_key])!=row[sha_key]:raise ValueError('Zmieniono zamrożony plik '+row[path_key])


def _holdouts(root,rows):
    from ..synthetic_plates.batch import sha
    for split in ('val','test'):
        expected={row[key]:row[digest] for row in rows if row['split']==split
                  for key,digest in (('image','image_sha256'),('label','label_sha256'))}
        actual={path.relative_to(root).as_posix():sha(path) for kind in ('images','labels')
                for path in (root/kind/split).rglob('*') if path.is_file() and path.suffix!='.cache'}
        if actual!=expected:raise ValueError('Zmieniono '+split.upper()+' lub jego kompletność.')


def _real_stage(source,parts,plan,rows,before,workspace,emit):
    from .dataset_augmentation import augmentation_profile_from_mapping,augment_yolo_dataset_train_split
    from .character_class_distribution import plan_character_train_augmentation
    from .train_composition import finalize_train_composition
    from .source_inventory import build_source_inventory
    from ..registry.source_purpose import require_inventory_allowed
    from ..synthetic_plates.batch import read,atomic,json_bytes,sha,verify_dataset
    budget=plan['real_image_budget'];goals=plan['goals'];zero={c:0 for c in before}
    report=dict(budget=budget,requested=0,accepted=0,accepted_characters=zero.copy(),state='disabled')
    if not budget:return source,report
    allowed=None
    if plan.get('schema')==PROTOCOL_SCHEMA:
        from .pz1_protocol import real_train_origins
        allowed=[image for image,origin in real_train_origins(source).items() if origin=='original']
        if not allowed:
            report['state']='no_feasible_real_sources';return source,report
    balance=None
    if goals:
        emit('PZ1: dobieram rzeczywiste źródła do wspólnego celu…',0)
        balance=plan_character_train_augmentation(source,target_count=0,extra_count_by_symbol=goals,
                    max_planned_images=budget,respect_existing_augmented_variants=False,allowed_source_images=allowed)
        report['balance_plan']=balance.to_dict()
        requested=balance.planned_images
    else:requested=budget
    if not 0<=requested<=budget:raise ValueError('Plan realnych wycinków przekracza budżet.')
    report['requested']=requested
    if not requested:
        report['state']='no_feasible_real_sources';return source,report
    stage=parts/('R_'+uuid.uuid4().hex[:8]);_copy_native(source,stage)
    profile=augmentation_profile_from_mapping(plan['real_profile'],target='char')
    # The intermediate population always retains the originals. The final
    # composition chooses whether to retain them, never the input dataset.
    profile=replace(profile,enabled=True,extra_count=requested,
        sample_size=max(1,sum(row['split']=='train' for row in rows)),train_composition='mixed').normalized()
    def progress(done,total,message):emit(f'Augmentacja wycinków: {done}/{total} · {message}',100*done/max(1,total))
    extra=dict(allowed_source_images=allowed) if allowed is not None else {}
    if plan.get('crop_presets'):
        from .pz1_effect_presets import crop_schedule
        extra['assigned_profiles']=crop_schedule(plan['crop_presets'],profile,budget)
    ok,msg,stats=augment_yolo_dataset_train_split(stage,profile,progress_callback=progress,balance_plan=balance,**extra)
    if not ok or not stats.get('completion_ok') or int(stats.get('generated',0))!=requested:
        # Do not reinterpret a failed native operation as safe partial output.
        raise ValueError('Augmentacja wycinków nieukończona: '+str(msg)+' | Rozliczenie: '+str(stage))
    manifest=read(stage/'augmentation_manifest.json')
    inherited=read(source/'augmentation_manifest.json').get('generated_files',[]) if (source/'augmentation_manifest.json').is_file() else []
    inherited_paths={_relative(source,row['image']) for row in inherited}
    manifest['generated_files']=[r for r in manifest.get('generated_files',[]) if _relative(stage,r['image']) not in inherited_paths]
    atomic(stage/'augmentation_manifest.json',json_bytes(manifest))
    composition=finalize_train_composition(stage,source,profile,rows)
    manifest=read(stage/'augmentation_manifest.json');metadata=read(stage/'metadata_manifest.json')
    real_rows={row['image_sha256']:row for row in rows if row['split']=='train'}
    accepted=Counter();seen=set();represented=set()
    for record in manifest.get('generated_files',[]):
        parent=real_rows.get(record.get('source_image_sha256'))
        if not parent or parent['label_sha256']!=record.get('source_label_sha256'):
            raise ValueError('Niepotwierdzony rodzic augmentowanego wycinka.')
        for key,digest in (('image','output_image_sha256'),('label','output_label_sha256')):
            rel=_relative(stage,record[key]);record[key]=rel
            if not rel.startswith(('images/train/' if key=='image' else 'labels/train/')) or sha(stage/rel)!=record[digest]:
                raise ValueError('Niezgodny zapis augmentacji '+rel)
        if record['image'] in seen:raise ValueError('Powtórzony zapis augmentowanego wycinka.')
        seen.add(record['image']);represented.add(parent['source_identity'])
        values=_label_counts(stage/record['label'])
        if values!=_label_counts(source/parent['label']):raise ValueError('Augmentacja zmieniła klasy znaków.')
        accepted.update(values)
        # Use the preserved original parent; never turn a procedural sample
        # into a real photograph or read VAL/TEST as an augmentation source.
        record['source_image']=str(source/parent['image']);record['source_label']=str(source/parent['label'])
    if plan.get('crop_presets'):
        actual_presets=[row.get('effect_preset') for row in manifest['generated_files']]
        if actual_presets!=[metadata for _,metadata in extra['assigned_profiles']]:
            raise ValueError("Niezgodny bilans presetów wycinków TRAIN.")
        report['preset_counts']=dict(Counter(r['name'] for r in actual_presets if r))
        report['current_profile_count']=actual_presets.count(None)
    if len(seen)!=requested:raise ValueError('Manifest augmentacji nie odpowiada liczbie wyników.')
    for row in metadata.get('items',[]):
        for key in ('image_path','label_path'):
            if key in row:row[key]=_relative(stage,row[key])
    atomic(stage/'metadata_manifest.json',json_bytes(metadata))
    manifest['generated_files']=[*inherited,*manifest['generated_files']]
    atomic(stage/'augmentation_manifest.json',json_bytes(manifest))
    _same_files(stage,rows);_holdouts(stage,rows)
    after=histogram(stage);added=difference(after,before)
    if added!={c:int(accepted[c]) for c in before}:raise ValueError('Bilans klas augmentacji wycinków nie zgadza się z etykietami.')
    counts=verify_dataset(stage)
    if counts.get('train',0)!=sum(row['split']=='train' for row in rows)+requested:
        raise ValueError('Nieprawidłowa liczba obrazów po augmentacji wycinków.')
    inventory=build_source_inventory(stage,role='char');require_inventory_allowed(inventory,workspace=workspace)
    report.update(state='complete',accepted=requested,accepted_characters=added,
        stats=stats,represented_source_count=len(represented),represented_source_ids=sorted(represented),manifest_sha256=sha(stage/'augmentation_manifest.json'),
        composition_sha256=sha(stage/'train_composition.json'))
    return stage,report


def execute(source,plan,parts,destination,*,workspace=None,progress=None,guard=None):
    from ..synthetic_plates.batch import generate_batch,compose_train,sha,read,verify_dataset,atomic,json_bytes
    from .train_composition import split_inventory
    from .source_inventory import build_source_inventory
    from ..registry.source_purpose import require_inventory_allowed
    import yaml
    plan=validate_plan(plan)
    from .pz1_protocol import SYNTHETIC
    if plan.get('protocol')==SYNTHETIC:
        return _execute_synthetic(plan,parts,destination,workspace=workspace,progress=progress,guard=guard)
    source=Path(source).resolve();parts=Path(parts).resolve();destination=Path(destination).resolve()
    def check():
        if guard:guard()
    def emit(message,value=0):
        if progress:progress(message,value)
    check()
    if destination.exists() or destination==source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('Wymagany nowy odrębny katalog wariantu.')
    if parts==source or parts.is_relative_to(source) or source.is_relative_to(parts):
        # When the native splitter created the base in _pz1_parts, it is a
        # sibling of the new stages, not their parent. That case is valid.
        if parts==source or parts.is_relative_to(source):raise ValueError('Katalog roboczy nie może być wewnątrz źródła.')
    p.require_bound_split(source,plan)
    base_snapshot=p._require_original_native_base(source,workspace,
        allow_empty_train=plan.get('protocol')=='synthetic_train_real_evaluation' and not plan['real_image_budget'],
        allow_known_derivatives=plan.get('schema')==PROTOCOL_SCHEMA)
    base_rows=split_inventory(source);before=histogram(source,allow_empty=plan.get('protocol')=='synthetic_train_real_evaluation');_portable_config(source)
    parts.mkdir(parents=True,exist_ok=True);destination.parent.mkdir(parents=True,exist_ok=True)
    stage,real=_real_stage(source,parts,plan,base_rows,before,workspace,emit)
    if p._source_snapshot(source)!=base_snapshot:raise ValueError('Bazowy split zmienił się podczas pracy.')
    check();stage_snapshot=p._source_snapshot(stage);stage_hist=histogram(stage,allow_empty=plan.get('protocol')=='synthetic_train_real_evaluation')
    deficit=remaining(plan['goals'],real['accepted_characters'])
    proc=plan['procedural'];batch=None
    proc_result=dict(state='disabled' if proc is None else 'goals_already_reached',
                     request_budget=plan['procedural_request_budget'],planned=0,accepted=0,rejected=0,
                     accepted_characters={c:0 for c in before},targets={},accounting=None)
    if proc is not None and (not plan['goals'] or deficit):
        config=p.clone(proc['config'])
        if plan['goals']:config.update(mode='targeted',targets=deficit)
        if config['mode']=='balanced':
            config['train_histogram']=stage_hist if plan['composition']=='mixed' else real['accepted_characters']
        config['pz1_base_fingerprint_sha256']=p.fingerprint(base_snapshot)
        config['pz1_unified_plan_sha256']=plan['sha256']
        config['pz1_real_accepted_histogram_sha256']=p.fingerprint(real['accepted_characters'])
        emit('PZ1: nowe tablice po rozliczeniu augmentacji rzeczywistej…',0)
        def on_progress(row):emit(f'Nowe tablice: {row["completed"]}/{row["total"]} prób · {row["status"]}',100*row['completed']/max(1,row['total']))
        result=generate_batch(parts,'PZ1_PL',config,progress=on_progress,publish_partial=False)
        if result.get('state')!='complete':raise ValueError('Nieukończona partia proceduralna.')
        batch=Path(result['path']);stats=result['summary'];account=stats['qualification_accounting']
        if account['planned_requests']!=proc['planned_requests'] or account['unprocessed_requests'] or not account['accepted_outputs']:
            raise ValueError('Niepełne rozliczenie partii proceduralnej.')
        proc_result.update(state='complete',planned=account['planned_requests'],accepted=account['accepted_outputs'],
            rejected=account['rejected_requests'],accepted_characters=account['accepted_characters'],targets=config['targets'],
            accounting=account,batch_manifest_sha256=sha(batch/'procedural_manifest.json'),unmet_targets=stats.get('unmet_targets',{}))
    if not real['accepted'] and not proc_result['accepted']:
        raise ValueError('Nie powstało uzupełnienie TRAIN; pozostałe cele: '+str(deficit))
    if p._source_snapshot(source)!=base_snapshot or p._source_snapshot(stage)!=stage_snapshot:
        raise ValueError('Źródło lub etap realny zmienił się przed kompozycją.')
    check()
    receipt=dict(schema=RECEIPT_SCHEMA,plan=plan,base_split=base_snapshot,base_split_path=str(source),
        source_split=stage_snapshot,source_split_path=str(stage),train_before=before,train_after_real=stage_hist,
        real=real,procedural=proc_result,remaining_after_real=deficit,
        qualification_accounting=proc_result['accounting'],batch_manifest_sha256=proc_result.get('batch_manifest_sha256'),
        destination=str(destination))
    emit('PZ1: sprawdzam wspólny skład TRAIN i chronione VAL/TEST…',0)
    if batch is not None:
        result=compose_train(stage,batch,destination,workspace=workspace,pz1_receipt=receipt,guard=check)
        if result.get('state')!='complete':raise ValueError('Nieukończona kompozycja TRAIN.')
    else:
        # Real stage is private under _pz1_parts. Publish it only after the
        # same finalization and inventory gates as the procedural composer.
        cfg=_portable_config(stage)
        finalize_pending(stage,stage,None,receipt,split_inventory(stage))
        counts=verify_dataset(stage,configuration=cfg)
        inventory=build_source_inventory(stage,role='char');require_inventory_allowed(inventory,workspace=workspace)
        atomic(stage/'training_source_hashes.json',json_bytes(inventory))
        from alpr_worker.common import file_lock
        with file_lock(destination.parent/'.procedural_writer.lock'):
            check()
            if destination.exists():raise ValueError('Katalog wyniku już istnieje.')
            stage.rename(destination)
    check();final=read(destination/'pz1_train_composition.json');counts=final['counts']
    result_counts={k:counts[k] for k in ('train','val','test')};result_counts['total']=sum(result_counts.values())
    generated=counts['generated'];unmet=final['unmet_goals']
    return dict(dataset_path=str(destination),counts=result_counts,
        message=f"PZ1: augmentowane wycinki {real['accepted']}, nowe tablice {proc_result['accepted']}; VAL i TEST bez zmian."
                +(f' Pozostałe cele: {unmet}.' if unmet else ''),
        augmented=True,generated=generated,requested_extra=real['requested']+proc_result['planned'],
        base_total=sum(base_snapshot['counts'].values()),augmented_total=result_counts['total'],
        unified_pz1=final,train_composition=read(destination/'train_composition.json'),
        procedural_pz1=dict(accepted=proc_result['accepted'],planned=proc_result['planned'],rejected=proc_result['rejected'],
                            unmet_targets=proc_result.get('unmet_targets',{})))


def _execute_synthetic(plan,parts,destination,*,workspace=None,progress=None,guard=None):
    """Materialize reserved role jobs using the existing streaming batch engine."""
    from . import pz1_protocol as protocol
    from ..synthetic_plates import batch as b
    from ..synthetic_plates.grammar import ALPHABET
    from .source_inventory import build_source_inventory
    from ..registry.source_purpose import require_inventory_allowed
    from alpr_worker.common import file_lock
    import yaml

    parts=Path(parts).resolve();destination=Path(destination).resolve()
    parts.mkdir(parents=True,exist_ok=True);destination.parent.mkdir(parents=True,exist_ok=True)
    def check():
        if guard:guard()
    def emit(message,value=0):
        check()
        if progress:progress(message,value)
    check()
    if destination.exists():raise ValueError('Katalog wyniku już istnieje.')
    previous=None;source=None
    if plan['evaluation'].get('reuse_from'):
        source=Path(plan['evaluation']['reuse_from']).resolve()
        previous=protocol.read_experiment(source)
        if previous['sha256']!=plan['evaluation']['frozen_sha256']:
            raise ValueError('Zmieniono zamrożony wariant oceny.')
        if source==destination or destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError('Rewizja wymaga odrębnego katalogu.')
    allocation=protocol.make_allocation(plan,previous['allocation'] if previous else None,train_histogram=histogram(source) if source else None)
    reservation=protocol.reserve_evaluation(allocation,workspace)
    if not previous and reservation.get('frozen_files_sha256') and reservation.get('initial_plan_sha256')!=plan['sha256']:
        raise ValueError('Ocena tego eksperymentu jest już zamrożona. Wybierz zapisany wariant jako źródło oceny dla rewizji TRAIN.')
    work=parts/('C_'+plan['sha256'][:20]);work.mkdir(exist_ok=True)
    plan_path=work/'execution_plan.json'
    if plan_path.exists() and b.read(plan_path)!=plan:raise ValueError('Zmieniono plan wznawianej operacji.')
    b.atomic(plan_path,b.json_bytes(plan))
    environment_path=work/'execution_environment.json'
    environment=b.environment()
    if environment_path.exists():
        if b.read(environment_path)!=environment:raise ValueError('Zmieniło się środowisko renderowania. Nie wznowiono starego planu innym rendererem.')
    else:b.atomic(environment_path,b.json_bytes(environment))
    allocation_path=work/protocol.ALLOCATION_FILE
    if allocation_path.exists() and b.read(allocation_path)!=allocation:
        raise ValueError('Wznowienie wymaga tej samej rezerwacji i receptury.')
    b.atomic(allocation_path,b.json_bytes(allocation))
    jobs=allocation['jobs'][len(previous['allocation']['jobs']):] if previous else allocation['jobs']
    results = []
    backend = selected = None
    try:
        for job in jobs:
            role=job['role'];config=p.clone(job['config'])
            config['population']=dict(allocation=allocation,job_id=job['job_id'])
            emit('Przygotowuję niezależną populację '+role.upper()+'…')
            from ..synthetic_plates.backend import create_backend
            if backend is None or selected != config['backend']:
                if backend is not None:
                    backend.close()
                    backend = None
                selected = config['backend']
                backend = create_backend(selected)
            backend_path=work/('backend_'+job['job_id']+'.json')
            execution=dict(job_id=job['job_id'],allocation_sha256=allocation['sha256'],backend=backend.description)
            if backend_path.exists() and b.read(backend_path)!=execution:
                raise ValueError('Wznowienie wymaga zapisanego backendu populacji '+role.upper()+'.')
            if not backend_path.exists():b.atomic(backend_path,b.json_bytes(execution))
            config.update(environment=environment,execution_backend=backend.description)
            result=b.generate_batch(work,role.upper(),config,publish_partial=False,backend=backend,
                progress=lambda row,r=role:emit(f"{r.upper()}: {row['completed']}/{row['total']} prób",100*row['completed']/max(1,row['total'])))
            accounting=result['summary']['qualification_accounting']
            if result['state']!='complete' or accounting['unprocessed_requests']:
                raise ValueError('Operacja populacji '+role.upper()+' jest nieukończona.')
            required=(plan['evaluation']['minimum_accepted'][role] if role!='train' else 1)
            if accounting['accepted_outputs']<required:
                b.atomic(work/'execution_status.json',b.json_bytes(dict(state='evaluation_budget_not_reached',role=role,
                    required_accepted=required,accounting=accounting,plan_sha256=plan['sha256'])))
                raise ValueError(f"{role.upper()} — wykonano {accounting['processed_requests']} z {accounting['planned_requests']} prób, "
                    f"przyjęto {accounting['accepted_outputs']}, odrzucono {accounting['rejected_requests']}. Wymagane {required}. "
                    'Plan rozliczono; mniejsza ocena nie została zatwierdzona. Szczegóły: '+str(work))
            results.append((job,Path(result['path']),accounting))
    finally:
        if backend is not None:
            backend.close()
    check()
    # A resumable renderer owns its journals. Publication stages are disposable
    # new directories; an interrupted stage is preserved for diagnosis.
    pending=destination.parent/('.'+destination.name+'.'+uuid.uuid4().hex[:8]+'.pending')
    if source:
        _copy_native(source,pending)
        metadata=b.read(pending/'metadata_manifest.json');items=metadata['items']
        reports=p.clone(previous['jobs'])
        aug_path=pending/'augmentation_manifest.json'
        augmentations=b.read(aug_path).get('generated_files',[]) if aug_path.exists() else []
    else:
        pending.mkdir();items=[];reports=[];augmentations=[]
    for role in protocol.ROLES:
        for kind in ('images','labels'):(pending/kind/role).mkdir(parents=True,exist_ok=True)
    for job,batch,accounting in results:
        rows=b.read(batch/'metadata_manifest.json')['items']
        for row in rows:
            for key in ('image_path','label_path'):
                rel=row[key];target=pending/rel
                if target.exists():raise ValueError('Kolizja pliku między populacjami.')
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(batch/rel,target)
            items.append(row)
        if (batch/'augmentation_manifest.json').exists():
            augmentations.extend(b.read(batch/'augmentation_manifest.json')['generated_files'])
        archive=pending/'_pz1_source_reports'/job['job_id']
        archive.mkdir(parents=True)
        evidence={}
        for name in ('procedural_manifest.json','qualification_summary.json','generation_journal.jsonl','generation_config.json'):
            shutil.copy2(batch/name,archive/name);evidence[name]=b.sha(archive/name)
        reports.append(dict(job_id=job['job_id'],role=job['role'],accounting=accounting,evidence=evidence))
    counts={role:sum(row['split']==role and not row.get('reference_only') for row in items) for role in protocol.ROLES}
    evaluation_files=protocol.evaluation_files(pending,items)
    if previous and evaluation_files!=previous['evaluation_files']:
        raise ValueError('Rewizja TRAIN zmieniła zamrożoną ocenę.')
    evaluation_hash=p.fingerprint(evaluation_files)
    metadata=dict(schema='alpr.dataset_metadata.v1',dataset_type='char_yolo_detect',protocol=protocol.SYNTHETIC,
        evaluation_domain='synthetic',context=plan['binding']['context'],items=items,
        plate_count=sum(counts.values()),augmentation_mode='synthetic_experiment',
        character_count=sum(sum(bool(line.strip()) for line in (pending/row['label_path']).read_text('utf-8-sig').splitlines())
                            for row in items if not row.get('reference_only')))
    b.atomic(pending/'metadata_manifest.json',b.json_bytes(metadata))
    b.atomic(pending/protocol.ALLOCATION_FILE,b.json_bytes(allocation))
    if augmentations:
        b.atomic(pending/'augmentation_manifest.json',b.json_bytes(dict(schema='alpr.augmentation.v1',
            source_kind='procedural',protocol=protocol.SYNTHETIC,generated_files=augmentations,
            stats=dict(completion_ok=True,generated=len(augmentations)))))
    # Preserve the initial evaluation scope even after TRAIN receives a new profile.
    from .pz1_material_recipe import from_plan
    initial_plan=previous['plan'] if previous else plan
    exceptions=(previous or {}).get('evaluation_exceptions')
    if exceptions is None:exceptions=sorted(from_plan(initial_plan)['exceptions'])
    receipt=protocol.sealed(dict(schema=protocol.EXPERIMENT_SCHEMA,protocol=protocol.SYNTHETIC,
        evaluation_exceptions=exceptions,
        evaluation_domain='synthetic',state='complete',plan=plan,allocation=allocation,counts=counts,jobs=reports,
        population_stats={role:dict(images=counts[role],
            accepted_base_groups=len({r['procedural_root']['recipe']['population_assignment']['group_id'] for r in items if r['split']==role and not r.get('reference_only')}),
            accepted_character_occurrences=sum(len(r['text']) for r in items if r['split']==role and not r.get('reference_only')),
            effect_variants=sum(r.get('origin')=='AUG_SYNTH' for r in items if r['split']==role and not r.get('reference_only')))
            for role in protocol.ROLES},
        evaluation_files=evaluation_files,evaluation_sha256=evaluation_hash,
        allocation_file_sha256=b.sha(pending/protocol.ALLOCATION_FILE),
        metadata_sha256=b.sha(pending/'metadata_manifest.json'),
        augmentation_sha256=b.sha(pending/'augmentation_manifest.json') if (pending/'augmentation_manifest.json').is_file() else None,
        previous_experiment_sha256=previous['sha256'] if previous else None,
        evaluation_frozen=True,val_test_unchanged=bool(previous),
        minimum_accepted=previous['minimum_accepted'] if previous else plan['evaluation']['minimum_accepted']))
    b.atomic(pending/protocol.EXPERIMENT_FILE,b.json_bytes(receipt))
    cfg=dict(train='images/train',val='images/val',test='images/test',nc=36,names=list(ALPHABET))
    b.atomic(pending/'data.yaml',yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False).encode())
    protocol.read_experiment(pending)
    b.verify_dataset(pending)
    inventory=build_source_inventory(pending,role='char')
    require_inventory_allowed(inventory,workspace=workspace)
    b.atomic(pending/'training_source_hashes.json',b.json_bytes(inventory))
    before=histogram(source) if source else {c:0 for c in ALPHABET}
    after=histogram(pending);added=difference(after,before);unmet=remaining(plan['goals'],added)
    final_counts=dict(counts,originals_available=0,originals_in_train=0,real_augmentation_in_train=0,
        procedural_in_train=counts['train'],generated=counts['train'],unique_sources=0,represented_sources=0)
    final=dict(schema=RECEIPT_SCHEMA,protocol=protocol.SYNTHETIC,evaluation_domain='synthetic',plan=plan,
        experiment_id=allocation['experiment_id'],experiment_sha256=receipt['sha256'],
        counts=final_counts,train_before=before,train_after=after,accepted_additional_characters=added,
        unmet_goals=unmet,complete_execution=True,evaluation_frozen=True,val_test_unchanged=bool(previous),
        goal_status='NOT_REQUESTED' if not plan['goals'] else 'TARGET_NOT_REACHED' if unmet else 'TARGET_REACHED',
        evaluation_sha256=evaluation_hash,experiment_manifest=protocol.EXPERIMENT_FILE)
    final['execution_sha256']=p.fingerprint(final)
    b.atomic(pending/'pz1_train_composition.json',b.json_bytes(final))
    b.atomic(pending/'train_composition.json',b.json_bytes(dict(schema='alpr.train_composition.v1',
        policy='synthetic_only',protocol=protocol.SYNTHETIC,evaluation_domain='synthetic',counts=final_counts,
        warnings=['Ocena syntetyczna; wynik nie dowodzi skuteczności na rzeczywistych zdjęciach.'],
        unified_plan='pz1_train_composition.json')))
    with file_lock(destination.parent/'.procedural_writer.lock'):
        check()
        if source and protocol.read_experiment(source)!=previous:raise ValueError('Zmieniono źródło rewizji.')
        if destination.exists():raise ValueError('Katalog wyniku już istnieje.')
        protocol.reserve_evaluation(allocation,workspace,evaluation_sha256=evaluation_hash,freeze_plan_sha256=plan['sha256'])
        pending.rename(destination)
    return dict(dataset_path=str(destination),counts=dict(counts,total=sum(counts.values())),unified_pz1=final,
        message=f"Eksperyment syntetyczny: TRAIN {counts['train']}, VAL {counts['val']}, TEST {counts['test']}. Ocena syntetyczna zamrożona.",
        augmented=True,generated=sum(a['accepted_outputs'] for j,_,a in results if j['role']=='train'),
        requested_extra=sum(a['planned_requests'] for j,_,a in results if j['role']=='train'),base_total=sum(previous['counts'].values()) if previous else 0,
        augmented_total=sum(counts.values()),train_composition=b.read(destination/'train_composition.json'))


def finalize_pending(pending,source,batch,receipt,frozen):
    """The composer calls this BEFORE final inventory verification/publication."""
    from ..synthetic_plates.batch import read,atomic,json_bytes,sha
    from .train_composition import split_inventory
    from ..synthetic_plates.grammar import ALPHABET
    pending=Path(pending).resolve();source=Path(source).resolve();base=Path(receipt['base_split_path']).resolve()
    plan=validate_plan(receipt['plan']);real=receipt['real'];proc=receipt['procedural']
    if p._source_snapshot(source,frozen)!=receipt['source_split'] or p._source_snapshot(base)!=receipt['base_split']:
        raise ValueError('Zmieniono zamrożony materiał przed publikacją.')
    rows=split_inventory(base);_same_files(pending,rows);_holdouts(pending,rows)
    if real['accepted'] and sha(source/'augmentation_manifest.json')!=real['manifest_sha256']:
        raise ValueError('Zmieniono manifest realnej augmentacji.')
    if batch is not None:
        batch=Path(batch)
        if sha(batch/'procedural_manifest.json')!=proc['batch_manifest_sha256']:
            raise ValueError('Zmieniono manifest partii proceduralnej.')
        comp=read(pending/'procedural_composition.json')
        if comp['addition']['qualification_accounting']!=proc['accounting']:
            raise ValueError('Niezgodny bilans kwalifikacji proceduralnej.')
    else:comp=None
    archive=pending/'_pz1_source_reports'
    if archive.exists() and any(archive.iterdir()):archive=archive/('revision_'+plan['sha256'][:16])
    archive.mkdir(parents=True,exist_ok=True)
    # Preserve exact individual method evidence. Do not retain stale final
    # summaries at top level where PZ2 would mistake them for the new variant.
    if real['accepted']:
        dst=archive/'real_augmentation_manifest.json'
        if dst.exists():raise ValueError('Kolizja archiwum augmentacji.')
        shutil.copy2(source/'augmentation_manifest.json',dst)
    if batch is not None:
        for name in ('procedural_manifest.json','qualification_summary.json','generation_journal.jsonl','generation_config.json'):
            dst=archive/('procedural_'+name)
            if dst.exists():raise ValueError('Kolizja archiwum partii.')
            shutil.copy2(batch/name,dst)
    for name in ('train_composition.json','mz_training_variant_manifest.json','analysis','augmentation_scope.json',
                 'augmentation_profile.json','augmentation_report.txt'):
        item=pending/name
        if item.exists():
            dst=archive/name
            if dst.exists():raise ValueError('Kolizja archiwum raportów.')
            item.rename(dst)
    metadata=read(pending/'metadata_manifest.json')
    from .pz1_protocol import real_train_origins
    origins=real_train_origins(base)
    original_rows=[r for r in rows if r['split']=='train' and origins[r['image']]=='original']
    original_count=len(original_rows)
    inherited_hist=Counter()
    for row in rows:
        if row['split']=='train' and origins[row['image']]!='original':inherited_hist.update(_label_counts(base/row['label']))
    inherited_real=sum(v=='real_augmentation' for v in origins.values())
    inherited_procedural=sum(v=='procedural' for v in origins.values())
    original_hist=Counter()
    for row in original_rows:original_hist.update(_label_counts(base/row['label']))
    keep=plan['composition']=='mixed';before=receipt['train_before'];added={c:int(real['accepted_characters'].get(c,0))+int(proc['accepted_characters'].get(c,0)) for c in ALPHABET}
    if not keep:
        # Only the copied original TRAIN pairs leave the final training input.
        # They remain inside the new variant as reference evidence; never move
        # anything in the chosen source or in VAL/TEST.
        by_image={_relative(pending,row['image_path']):row for row in metadata.get('items',[]) if row.get('image_path')}
        for row in original_rows:
            meta=by_image.get(row['image'])
            if meta is None:raise ValueError('Brak metadanych oryginału TRAIN.')
            for key,meta_key,hash_key in (('image','image_path','image_sha256'),('label','label_path','label_sha256')):
                src=pending/row[key];rel='augmentation_sources/'+row[key];dst=pending/rel
                if dst.exists() or sha(src)!=row[hash_key]:raise ValueError('Niezgodna kopia oryginału TRAIN.')
                dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst);meta[meta_key]=rel
            meta.update(reference_only=True,included_in_train=False,source_split='train')
    expected={c:(before[c] if keep else inherited_hist[c])+added[c] for c in ALPHABET}
    after=histogram(pending)
    if after!=expected:raise ValueError('Końcowe etykiety nie odpowiadają składowi TRAIN.')
    _holdouts(pending,rows)
    source_counts=receipt['base_split']['counts'];generated=real['accepted']+proc['accepted']+inherited_real+inherited_procedural
    real_source_ids={r['source_identity'] for r in rows if r['split']=='train' and r['source_identity_known'] and origins[r['image']]!='procedural'}
    inherited_source_ids={r['source_identity'] for r in rows if r['split']=='train' and r['source_identity_known'] and origins[r['image']]=='real_augmentation'}
    counts=dict(originals_available=original_count,originals_in_train=original_count if keep else 0,
        real_augmentation_in_train=real['accepted']+inherited_real,procedural_in_train=proc['accepted']+inherited_procedural,generated=generated,
        inherited_real_augmentation=inherited_real,inherited_procedural=inherited_procedural,
        train=(original_count if keep else 0)+generated,val=source_counts['val'],test=source_counts['test'],
        unique_sources=len(real_source_ids),
        represented_sources=len(real_source_ids) if keep else len(inherited_source_ids|set(real.get('represented_source_ids',[]))),
        procedural_base_groups=len({r['procedural_root']['sha256'] for r in metadata['items'] if r.get('procedural_root') and not r.get('reference_only')}),
        procedural_unique_numbers=len({r['text'] for r in metadata['items'] if r.get('procedural_root') and not r.get('reference_only')}))
    from .source_inventory import IMAGE_SUFFIXES
    for split in ('train','val','test'):
        images=[x for x in (pending/'images'/split).rglob('*') if x.is_file() and x.suffix.lower() in IMAGE_SUFFIXES]
        labels=[x for x in (pending/'labels'/split).rglob('*.txt') if x.is_file()]
        if len(images)!=counts[split] or len(labels)!=counts[split]:
            raise ValueError('Liczba par obrazu i etykiety nie zgadza się z bilansem '+split)
    unmet=remaining(plan['goals'],added)
    record=dict(receipt,train_after=after,accepted_additional_characters=added,unmet_goals=unmet,
        goal_status='NOT_REQUESTED' if not plan['goals'] else 'TARGET_NOT_REACHED' if unmet else 'TARGET_REACHED',
        counts=counts,val_test_unchanged=True,complete_execution=True,
        qualification_scope='procedural_only; real crops retain native geometry and annotation checks')
    record.update(protocol=plan.get('protocol','real_mixed' if keep else 'synthetic_train_real_evaluation'),
        evaluation_domain='real',evaluation_origin='original_verified',
        train_source_kind='real_parents_augmented' if real['accepted'] else 'procedural_only' if not keep else 'real_mixed',
        evaluation_files=[row for row in rows if row['split']!='train'],
        final_shares={split:counts[split]/sum(counts[s] for s in ('train','val','test')) for split in ('train','val','test')})
    record['real_parent_histogram']={c:original_hist[c] for c in ALPHABET}
    record['active_train_before']={c:before[c] if keep else inherited_hist[c] for c in ALPHABET}
    record['execution_sha256']=p.fingerprint(record)
    atomic(pending/'pz1_train_composition.json',json_bytes(record))
    if comp is not None:
        comp['pz1_execution']=record
        atomic(pending/'procedural_composition.json',json_bytes(comp))
    warnings=[]
    if unmet:warnings.append('Nieosiągnięte dodatkowe wystąpienia znaków: '+str(unmet))
    if proc['rejected']:warnings.append(f"Odrzucone próby proceduralne: {proc['rejected']}.")
    if real['state']=='no_feasible_real_sources':warnings.append('Brak rzeczywistych źródeł do zamówionych celów w przydzielonym budżecie.')
    if proc['state']=='goals_already_reached':warnings.append('Nie uruchomiono nowych tablic: wspólny cel osiągnięto przez wycinki.')
    composition=dict(schema='alpr.train_composition.v1',policy=plan['composition'],source_dataset_dir=str(base),counts=counts,
        source_split=rows,source_split_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),variant_fingerprint_sha256=record['execution_sha256'],warnings=warnings,
        original_train_classes={str(i):original_hist[c] for i,c in enumerate(ALPHABET) if original_hist[c]},
        final_train_classes={str(i):after[c] for i,c in enumerate(ALPHABET) if after[c]},
        real_scene_classification='unchanged; synthetic effects are not real night labels',unified_plan='pz1_train_composition.json')
    atomic(pending/'train_composition.json',json_bytes(composition))
    if (pending/'augmentation_manifest.json').exists():
        aug=read(pending/'augmentation_manifest.json');files=aug.get('generated_files',[])
        # Clean procedural bases are not fabricated as augmentation records.
        aug.update(dataset_dir=receipt['destination'],source_dataset_dir=str(base),train_composition=plan['composition'],
            composition_counts=counts,variant_fingerprint_sha256=record['execution_sha256'],
            profile_scope='real_crop_augmentation_only' if real['accepted'] else 'procedural_only',
            unified_plan='pz1_train_composition.json')
        aug.setdefault('stats',{}).update(completion_ok=True,generated=len(files),train_before=original_count,
            train_after=counts['train'],synthetic_train=generated,originals_in_train=counts['originals_in_train'])
        atomic(pending/'augmentation_manifest.json',json_bytes(aug))
    scope=dict(target='char',source_dataset_dir=str(base),augmented_dataset_dir=receipt['destination'],split_scope='train_only',
        synthetic_scope='training_dataset_only',synthetic_images_project_base=False,synthetic_images_next_iteration_base=False,
        validation_test_original=True,requested_extra=real['requested']+proc['planned'],generated=generated,
        base_total=sum(source_counts.values()),augmented_total=counts['train']+counts['val']+counts['test'],
        train_composition=plan['composition'],train_counts=counts,variant_fingerprint_sha256=record['execution_sha256'])
    atomic(pending/'augmentation_scope.json',json_bytes(scope))
    metadata.update(augmentation_mode='unified_pz1',requested_images=scope['requested_extra'],generated_images=generated,
        protocol=record['protocol'],evaluation_domain='real',
        plate_count=scope['augmented_total'],character_count=sum(sum(bool(line.strip()) for line in path.read_text('utf-8-sig').splitlines())
            for split in ('train','val','test') for path in (pending/'labels'/split).rglob('*.txt')),
        pz1_unified_execution_sha256=record['execution_sha256'])
    atomic(pending/'metadata_manifest.json',json_bytes(metadata))
    manifest=pending/'dataset_source_manifest.json'
    if manifest.exists():
        data=read(manifest);data.update(dataset_dir=receipt['destination'],base_dataset_dir=str(base),
            synthetic_scope='training_dataset_only',synthetic_images_project_base=False,synthetic_images_next_iteration_base=False,
            validation_test_original=True,synthetic_requested_extra=scope['requested_extra'],synthetic_generated=generated)
        atomic(manifest,json_bytes(data))
