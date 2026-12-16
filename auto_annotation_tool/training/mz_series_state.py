"""Immutable anchors and explicit forks of the existing full MZ checkpoint."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json,os,shutil

from . import dynamic_mz_data as data,dynamic_mz_state as state
from .dynamic_mz_policy import ConsistencyError
from ..synthetic_plates import batch as native

ANCHOR='alpr.mz_series_anchor.v1'
FORK='alpr.mz_series_fork.v1'


def anchor(context,runtime):
    pointer=data.checked(native.read(context.root/'resume.json'),state.POINTER_SCHEMA)
    series=context.frozen['series']
    result=data.sealed(dict(schema=ANCHOR,series_id=series['series_id'],node_id=series['node_id'],run_id=context.run_id,
        epoch=runtime.epoch+1,optimizer_updates=runtime.dynamic_optimizer_updates,
        checkpoint=pointer['path'],checkpoint_sha256=pointer['sha'],revision_id=context.revision['revision_id'],
        revision_sha256=context.revision['sha256'],frozen_sha256=context.frozen['sha256'],
        measurement=f'measurements/epoch_{runtime.epoch+1:06d}.json',
        measurement_sha256=context.latest_measurement['sha256']))
    target=context.root/'anchors'/f'epoch_{runtime.epoch+1:06d}.json'
    if target.exists() and native.read(target)!=result:raise ConsistencyError('Niezmienny punkt porównania już istnieje z innym stanem.')
    data.save(target,result);return result


def load_anchor(root,epoch,series_id):
    root=Path(root);record=data.checked(native.read(root/'anchors'/f'epoch_{epoch:06d}.json'),ANCHOR)
    if record['series_id']!=series_id or record['epoch']!=epoch:raise ConsistencyError('Punkt zapisu nie należy do wybranej nowej serii.')
    path=data.inside(root,record['checkpoint'])
    if native.sha(path)!=record['checkpoint_sha256']:raise ConsistencyError('Zmieniono niezmienny checkpoint porównania.')
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('schema')!=state.SCHEMA or payload['run_id']!=record['run_id'] or payload['epoch']+1!=epoch:
        raise ConsistencyError('Inny przebieg lub epoka stanu porównania.')
    if payload['pending_decision'] is not None:raise ConsistencyError('Punkt wspólny musi poprzedzać nową decyzję o dodatkach.')
    measurement=data.checked(native.read(data.inside(root,record['measurement'])),'alpr.dynamic_mz_measurement.v1')
    if measurement['sha256']!=record['measurement_sha256']:raise ConsistencyError('Zmieniono ranking punktu zapisu.')
    return record,payload,measurement


def _copy(source,destination,digest=None):
    if digest and native.sha(source)!=digest:raise ConsistencyError('Zmienił się obraz lub etykieta wspólnego stanu.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if native.sha(source)!=native.sha(destination):raise ConsistencyError('Kolizja pliku odtwarzanego stanu.')
    else:shutil.copy2(source,destination)


def fork_into(context,source_root,epoch):
    source_root=Path(source_root);series=context.frozen['series']
    record,payload,measurement=load_anchor(source_root,epoch,series['series_id'])
    if record['checkpoint_sha256']!=series['parent_checkpoint_sha256']:raise ConsistencyError('Wybrano inny wspólny checkpoint.')
    parent=data.verify_frozen(source_root)
    for key in ('initial','names','recipe','effect_set','readout','initial_images','source_manifests'):
        if context.frozen.get(key)!=parent.get(key):raise ConsistencyError('Inne wspólne warunki porównania: '+key)
    old=data.checked(native.read(source_root/'revisions'/record['revision_id']/'dynamic_train_manifest.json'),data.REVISION_SCHEMA)
    if old['sha256']!=record['revision_sha256']:raise ConsistencyError('Zmieniono rewizję TRAIN punktu zapisu.')
    for row in old['train']+old['val']:
        for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            _copy(data.inside(source_root,row[key]),data.inside(context.root,row[key]),row[digest])
    previous=None
    for i in range(old['revision_index']+1):
        identity=f'r{i:06d}';original=data.checked(native.read(source_root/'revisions'/identity/'dynamic_train_manifest.json'),data.REVISION_SCHEMA)
        copied=deepcopy(original);copied.pop('sha256');copied.update(frozen_sha256=context.frozen['sha256'],previous_sha256=previous)
        path=data._write_revision(context.root,copied);previous=native.read(path/'dynamic_train_manifest.json')['sha256']
    data.activate(context.root,context.root/'revisions'/old['revision_id'])
    context.path,context.revision=data.active_revision(context.root)
    # Prefix measurements are immutable references to the ancestor's evaluated weights.
    inherited_measurements={}
    for name in ('measurements','private'):
        for path in (source_root/name).glob('*.json'):
            value=native.read(path)
            number=value.get('epoch')
            if number is None and path.stem.rsplit('_',1)[-1].isdigit():number=int(path.stem.rsplit('_',1)[-1])
            if number is not None and number<=epoch:
                _copy(path,context.root/name/path.name)
                if name=='measurements':inherited_measurements[path.name]=value['sha256']
    expected=payload.get('effect_schedule_state')
    if expected:
        for path in (source_root/'effect_schedule/completed').glob('*.json'):
            if int(path.stem)<expected['cursor']:_copy(path,context.root/'effect_schedule/completed'/path.name)
        data.save(context.root/'effect_schedule/state.json',expected)
        from .pz1_effect_sets import Schedule
        context.effect_schedule=Schedule(context.root/'effect_schedule',context.frozen['effect_set'])
    for name,field,bound in (('optimizer_usage.jsonl','optimizer_step',payload['optimizer_updates']),
                            ('gradient_usage.jsonl','global_batch',payload['batches_seen']),
                            ('series_batches.jsonl','global_batch',payload['batches_seen'])):
        path=source_root/name
        if path.exists():
            rows=[json.loads(line) for line in path.read_text('utf8').splitlines() if line.strip()]
            kept=[r for r in rows if r.get(field,0)<=bound]
            native.atomic(context.root/name,b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode('utf8') for r in kept))
    reserved=set(parent['reserved_number_hashes'])
    for path in (source_root/'decisions').glob('*.json'):
        decision=native.read(path)
        if decision.get('revision_id') and int(decision['revision_id'][1:])<=old['revision_index']:
            reserved.update(decision.get('reserved_number_hashes',[]))
    inherited=data.read_optional(source_root/'fork.json')
    reserved.update(inherited.get('reserved_number_hashes',[]))
    descriptor=data.sealed(dict(schema=FORK,parent=record,parent_root=str(source_root),
        child_run_id=context.run_id,child_frozen_sha256=context.frozen['sha256'],reserved_number_hashes=sorted(reserved),
        inherited_measurements=inherited_measurements))
    data.save(context.root/'fork.json',descriptor)
    payload.update(run_id=context.run_id,frozen_sha256=context.frozen['sha256'],active_revision=context.revision['revision_id'],
                   parent_anchor_sha256=record['sha256'],parent_checkpoint_sha256=record['checkpoint_sha256'])
    context.latest_measurement=measurement
    return payload,descriptor


def runtime_audit(runtime,context,stage):
    """Record requested/effective values and actual transforms before an update."""
    from .online_augmentation import capture_runtime,ARG_FIELDS
    from .experiment_protocol import protocol_differences
    expected=context.run.training_protocol_requested or {};actual=vars(runtime.args)
    differences=protocol_differences(expected,actual)
    evidence=dict(schema='alpr.mz_series_runtime_audit.v1',stage=stage,epoch=int(getattr(runtime,'epoch',-1))+1,
                  optimizer_updates=runtime.dynamic_optimizer_updates,requested={k:expected.get(k) for k in ARG_FIELDS},
                  actual={k:actual.get(k) for k in ARG_FIELDS},differences=differences,overwrite_location='constructed_trainer_or_loader')
    try:evidence['runtime']=capture_runtime(context.run,runtime,stage=stage)
    except (ValueError,RuntimeError) as error:evidence['pipeline_error']=str(error)
    folder=context.root/'runtime_audits';index=len(list(folder.glob('*.json')))
    data.save(folder/f'{index:04d}_{stage}.json',data.sealed(evidence))
    if differences or evidence.get('pipeline_error'):
        raise ConsistencyError('Niezgodne ustawienia YOLO przed aktualizacją: '+str(differences or evidence['pipeline_error']))


def initial_state(runtime,context):
    from ultralytics.utils.torch_utils import unwrap_model
    record=data.sealed(dict(schema='alpr.mz_series_initial_state.v1',model_sha256=state.model_sha(unwrap_model(runtime.model)),
        ema_sha256=state.model_sha(runtime.ema.ema),optimizer_state_entries=len(runtime.optimizer.state),
        optimizer_type=type(runtime.optimizer).__name__,step=runtime.dynamic_optimizer_updates,classes=runtime.data['names'],
        scheduler=state.cpu(runtime.scheduler.state_dict()),epoch=runtime.start_epoch,
        source_checkpoint_sha256=context.frozen['initial_checkpoint_sha256'],series=context.frozen['series']))
    data.save(context.root/'initialization.json',record)
    return record
