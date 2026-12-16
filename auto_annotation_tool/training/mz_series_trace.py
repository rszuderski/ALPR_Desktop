"""Observational batch evidence and matched-step validation in the same trainer."""
from __future__ import annotations

import hashlib,json,os
from pathlib import Path
from copy import deepcopy

from . import dynamic_mz_data as data,dynamic_mz_state as state
from .dynamic_mz_usage import at_measurement,complete_provenance


def batch(runtime,batch):
    context=runtime.dynamic_context
    experiment=context.spec.get('experiment') or {}
    if not (experiment.get('capture_inputs') or (context.run.training_protocol_requested or {}).get('mz_probe_inputs')):return
    import torch
    ids=[runtime._dynamic_image_ids[os.path.normcase(str(Path(p).resolve()))] for p in batch['im_file']]
    tensor=batch['img'].detach().cpu()
    digest=hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
    record=dict(epoch=runtime.epoch+1,global_batch=runtime.dynamic_batches_seen+1,optimizer_updates=runtime.dynamic_optimizer_updates,
                ids=ids,input_sha256=digest,learning_rates=[g['lr'] for g in runtime.optimizer.param_groups],
                labels_sha256=hashlib.sha256(batch['cls'].detach().cpu().contiguous().numpy().tobytes()+batch['bboxes'].detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                revision=context.revision['revision_id'])
    path=context.root/'series_batches.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as stream:stream.write(json.dumps(record)+'\n')
    key=context.revision['revision_id'];seen=getattr(runtime,'_mz_probe_saved',{})
    if seen.get(key,0)<2:
        folder=context.root/'probe_inputs'/key;folder.mkdir(parents=True,exist_ok=True)
        index=seen.get(key,0)
        torch.save(dict(images=tensor,classes=batch['cls'].detach().cpu(),boxes=batch['bboxes'].detach().cpu(),
                        batch_idx=batch['batch_idx'].detach().cpu(),evidence=record),folder/f'batch_{index}.pt')
        # A tensor capture happens after transforms, without another loader draw.
        import cv2
        for i in range(min(2,len(ids))):
            rgb=(tensor[i].permute(1,2,0).numpy()*255).round().clip(0,255).astype('uint8')
            cv2.imencode('.png',rgb[:,:,::-1])[1].tofile(str(folder/f'batch_{index}_image_{i}.png'))
        seen[key]=index+1;runtime._mz_probe_saved=seen


def step(runtime):
    context=runtime.dynamic_context;node=context.series_node
    if not node:return
    count=runtime.dynamic_optimizer_updates
    if count not in node.get('step_targets',()):return
    target=context.root/'measurements/by_step'/f'step_{count:09d}.json'
    if target.exists():return
    previous=runtime.dynamic_measurement
    best_fitness=runtime.best_fitness
    fitness=runtime.fitness
    metrics=deepcopy(runtime.metrics)
    stopper=deepcopy(vars(runtime.stopper))
    runtime._mz_measurement_step=count
    try:
        with state.preserve_rng():
            runtime.validate()
        record=deepcopy(runtime.dynamic_measurement)
        record.update(measurement_kind='optimizer_step',optimizer_updates=count,batches_seen=runtime.dynamic_batches_seen,
                      presentations=runtime.dynamic_presentations,
                      learning_rates=[g['lr'] for g in runtime.optimizer.param_groups],
                      epoch_fraction=runtime.epoch+(runtime.dynamic_epoch_batch+1)/len(runtime.train_loader),
                      image_usage=at_measurement(context.root,context.revision,runtime.epoch+1,count,
                          pending=runtime.dynamic_gradient_images,complete=complete_provenance(runtime)))
        data.save(target,data.sealed(record))
    finally:
        runtime.dynamic_measurement=previous;runtime._mz_measurement_step=None
        runtime.best_fitness=best_fitness;runtime.fitness=fitness;runtime.metrics=metrics
        vars(runtime.stopper).clear();vars(runtime.stopper).update(stopper)
        runtime._model_train()


def recover(root,snapshot):
    from ..synthetic_plates import batch as native
    root=Path(root)
    for path in (root/'measurements/by_step').glob('*.json'):
        record=native.read(path)
        if record['optimizer_updates']<=snapshot['optimizer_updates']:continue
        archive=root/'usage_recovery'/f'after_epoch_{snapshot["epoch"]+1:06d}'/path.relative_to(root)
        archive.parent.mkdir(parents=True,exist_ok=True)
        if archive.exists() and native.sha(archive)!=native.sha(path):
            archive=archive.with_name(archive.stem+'_'+native.sha(path)[:12]+archive.suffix)
        path.replace(archive)
    path=Path(root)/'series_batches.jsonl'
    if not path.exists():return
    raw=path.read_bytes();rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    kept=[r for r in rows if r['global_batch']<=snapshot['batches_seen']]
    if len(kept)==len(rows):return
    archive=Path(root)/'usage_recovery'/f'after_epoch_{snapshot["epoch"]+1:06d}'/'series_batches.jsonl'
    if not archive.exists():native.atomic(archive,raw)
    native.atomic(path,b''.join((json.dumps(r)+'\n').encode('utf8') for r in kept))
