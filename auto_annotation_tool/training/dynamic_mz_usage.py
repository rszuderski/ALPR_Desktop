"""Image-level gradient/update receipts and immutable measurement-time counts."""
from __future__ import annotations

import json
import os
from pathlib import Path
from functools import lru_cache

from alpr_worker.common import atomic_bytes
from .dynamic_mz_data import sealed
from .dynamic_mz_policy import ConsistencyError


def read_events(path):
    path=Path(path)
    if not path.exists():return []
    records=[]
    for line in path.read_text('utf-8').splitlines():
        if not line.strip():continue
        row=json.loads(line)
        if 'sha256' in row and sealed(row)!=row:raise ConsistencyError('Zmieniono dziennik użycia obrazów.')
        records.append(row)
    return records


def append(root,name,event):
    path=Path(root)/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(sealed(event),ensure_ascii=False,allow_nan=False)+'\n')
        stream.flush();os.fsync(stream.fileno())


def complete_provenance(runtime):
    return not any(float(getattr(runtime.args,key,0) or 0) for key in ('mosaic','mixup','cutmix','copy_paste'))


def at_measurement(root,revision,epoch,optimizer_steps,*,pending=(),complete=True,terminal=False):
    steps=[r for r in read_events(Path(root)/'optimizer_usage.jsonl')
           if r['epoch']<=epoch and r['optimizer_step']<=optimizer_steps]
    gradients=[r for r in read_events(Path(root)/'gradient_usage.jsonl') if r['epoch']<=epoch]
    first={};first_gradient={}
    for event in steps:
        for identity in event['new_image_ids']:first.setdefault(identity,event)
    for event in gradients:
        if event.get('kind')=='gradient':
            for identity in event['new_image_ids']:first_gradient.setdefault(identity,event)
    groups={}
    for image in revision['train']:
        if image.get('decision_key'):groups.setdefault(image['decision_key'],[]).append(image['image_sha256'])
    result=[]
    for decision,ids in groups.items():
        used=sorted(set(ids)&set(first));waiting=sorted(set(ids)&set(pending))
        result.append(dict(decision_key=decision,added_images=len(set(ids)),used_unique_images=len(used),used_ids=used,
            pending_ids=waiting,pending_images=len(waiting),provenance_complete=bool(complete),terminal=bool(terminal),
            first_updates={i:{k:first[i][k] for k in ('epoch','batch','global_batch','optimizer_step')} for i in used},
            first_gradients={i:{k:first_gradient[i][k] for k in ('epoch','batch','global_batch')} for i in ids if i in first_gradient}))
    return dict(schema='alpr.dynamic_mz_measurement_usage.v1',epoch=epoch,optimizer_steps=optimizer_steps,
                provenance_complete=bool(complete),scope='known_images_in_executed_updates' if complete else 'known_anchors_only; mixed_image_provenance_incomplete',
                revisions=result)


def recover(root,state):
    """Archive post-checkpoint receipts before replaying an interrupted epoch."""
    root=Path(root)
    for name in ('optimizer_usage.jsonl','gradient_usage.jsonl'):
        path=root/name
        records=read_events(path)
        kept=[r for r in records if r['global_batch']<=state['batches_seen'] and
              (name!='optimizer_usage.jsonl' or r['optimizer_step']<=state['optimizer_updates'])]
        if len(kept)==len(records):continue
        archive=root/'usage_recovery'/f'after_epoch_{state["epoch"]+1:06d}'/name
        if not archive.exists():atomic_bytes(archive,path.read_bytes())
        atomic_bytes(path,b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode('utf-8') for r in kept))


def describe(record):
    if not record:return 'Brak zapisu użycia obrazów w aktualizacji wag.'
    used=record['used_unique_images'];total=record['added_images']
    text=f'Użyto w aktualizacji wag {used} z {total} obrazów.'
    if not record.get('provenance_complete',True):text+=' Dane o pochodzeniu po łączeniu obrazów są niepełne.'
    if record.get('pending_images'):
        text+=' '+('Zatrzymano przed aktualizacją z oczekującymi obrazami.' if record.get('terminal') else
                   'Pierwszy obraz czeka na aktualizację.' if total==1 else f'Oczekujące obrazy: {record["pending_images"]}.')
    return text


@lru_cache(maxsize=3)
def _old_checkpoint(path,stamp):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    return {k:state.get(k) for k in ('schema','run_id','frozen_sha256','epoch','optimizer_updates','pending_gradient_images','ema_sha256','weights_sha256','train_args')}


def legacy_measurement_state(root,measurement,run_id):
    """Read an existing full checkpoint; never rewrite V4's original history."""
    path=Path(root)/'checkpoints'/f'epoch_{measurement["epoch"]:06d}.pt'
    if not path.is_file():return None
    stat=path.stat();saved=_old_checkpoint(str(path),(stat.st_size,stat.st_mtime_ns))
    expected=saved['ema_sha256'] if measurement.get('used_ema') else saved['weights_sha256']
    if (saved['schema']!='alpr.dynamic_mz_checkpoint.v1' or saved['run_id']!=run_id or
            saved['frozen_sha256']!=measurement['frozen_sha256'] or saved['epoch']+1!=measurement['epoch'] or
            expected!=measurement['weights_sha256']):
        raise ConsistencyError('Historyczny checkpoint nie odpowiada pomiarowi VAL.')
    args=saved.get('train_args')
    complete=bool(args is not None and not any(args.get(k) for k in ('mosaic','mixup','cutmix','copy_paste')))
    return dict(optimizer_steps=saved['optimizer_updates'],pending=saved['pending_gradient_images'],complete=complete)
