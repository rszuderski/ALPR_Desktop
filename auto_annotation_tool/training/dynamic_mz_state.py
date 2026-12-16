"""Full precision epoch-boundary state, separate from deployable native weights."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import hashlib
import os
import random

import numpy as np

from .dynamic_mz_policy import ConsistencyError
from .dynamic_mz_data import save,sealed,checked
from ..synthetic_plates.batch import sha,read

SCHEMA='alpr.dynamic_mz_checkpoint.v1'
POINTER_SCHEMA='alpr.dynamic_mz_resume_pointer.v1'


def rng_state():
    import torch
    state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())
    if torch.cuda.is_initialized():
        device=torch.cuda.current_device()
        state.update(cuda_device=device,cuda=torch.cuda.get_rng_state(device))
    return state


def restore_rng(state):
    import torch
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state:torch.cuda.set_rng_state(state['cuda'].cpu(),state['cuda_device'])


@contextmanager
def preserve_rng():
    state=rng_state()
    try:yield
    finally:restore_rng(state)


def cpu(value):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return deepcopy(value)


def model_sha(model):
    import torch
    result=hashlib.sha256()
    for name,value in model.state_dict().items():
        result.update(name.encode());result.update(str(value.dtype).encode());result.update(str(tuple(value.shape)).encode())
        result.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def checkpoint(runtime,context,*,pending_decision=None):
    import torch
    import ultralytics
    from ultralytics.utils.torch_utils import unwrap_model
    model=unwrap_model(runtime.model)
    with preserve_rng():portable_model=deepcopy(model).cpu()
    criterion=getattr(model,'criterion',None)
    criterion_state=None
    if hasattr(criterion,'update'):
        if type(criterion).__name__!='E2ELoss':raise ConsistencyError('Nieobsługiwany stan aktualizowanego kryterium uczenia.')
        criterion_state={key:getattr(criterion,key) for key in ('updates','total','o2m','o2o','o2m_copy','final_o2m')}
    payload=dict(schema=SCHEMA,run_id=context.run_id,frozen_sha256=context.frozen['sha256'],
        model=portable_model,version=ultralytics.__version__,runtime_device=str(runtime.device),amp=bool(runtime.amp),
        epoch=int(runtime.epoch),next_epoch=int(runtime.epoch)+1,
        model_state=cpu(model.state_dict()),ema_state=cpu(runtime.ema.ema.state_dict()),ema_updates=runtime.ema.updates,
        optimizer=cpu(runtime.optimizer.state_dict()),optimizer_type=type(runtime.optimizer).__name__,
        scheduler=cpu(runtime.scheduler.state_dict()),scaler=cpu(runtime.scaler.state_dict()),
        stopper=deepcopy(vars(runtime.stopper)),best_fitness=runtime.best_fitness,fitness=runtime.fitness,
        accumulate=runtime.accumulate,gradients={n:cpu(p.grad) for n,p in model.named_parameters() if p.grad is not None},
        rng=rng_state(),batches_seen=runtime.dynamic_batches_seen,optimizer_updates=runtime.dynamic_optimizer_updates,
        presentations=getattr(runtime,'dynamic_presentations',0),
        last_optimizer_batch=runtime.dynamic_last_optimizer_batch,pending_gradient_images=sorted(runtime.dynamic_gradient_images),
        warmup_iterations=runtime.dynamic_warmup_iterations,train_args=deepcopy(vars(runtime.args)),
        pending_decision=pending_decision,active_revision=context.revision['revision_id'],
        effect_schedule_state=deepcopy(context.effect_schedule.state) if getattr(context,'effect_schedule',None) else None,
        decision_sha256=(read(context._decision_path(pending_decision))['decision_sha256'] if pending_decision else None),
        epoch_finished=True,weights_sha256=model_sha(model),ema_sha256=model_sha(runtime.ema.ema),
        criterion_state=criterion_state,training_budget_snapshot=cpu(context.run.training_budget_snapshot),
        state_scope='full_precision_learned_model_optimizer_ema_scheduler_amp_rng_and_pending_gradients')
    path=context.root/'checkpoints'/f'epoch_{runtime.epoch+1:06d}.pt';path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pt.pending')
    with temporary.open('wb') as stream:torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)
    pointer=sealed(dict(schema=POINTER_SCHEMA,path=path.relative_to(context.root).as_posix(),sha=sha(path),
        run_id=context.run_id,epoch=runtime.epoch+1,next_epoch=runtime.epoch+2,
        frozen_sha256=context.frozen['sha256'],optimizer_type=payload['optimizer_type'],
        pending_decision=pending_decision,active_revision=payload['active_revision'],
        decision_sha256=payload['decision_sha256'],
        batches_seen=payload['batches_seen'],optimizer_updates=payload['optimizer_updates']))
    save(context.root/'resume.json',pointer)
    return path,pointer


def load(root,path=None):
    import torch
    root=Path(root);pointer=checked(read(root/'resume.json'),POINTER_SCHEMA)
    candidate=(root/pointer['path']).resolve()
    if not candidate.is_relative_to(root.resolve()) or (path is not None and Path(path).resolve()!=candidate):
        raise ConsistencyError('Wznowienie wymaga ostatniego pełnego checkpointu tego przebiegu.')
    if sha(candidate)!=pointer['sha']:raise ConsistencyError('Uszkodzony pełny checkpoint wznowienia.')
    value=torch.load(candidate,map_location='cpu',weights_only=False)
    if value.get('schema')!=SCHEMA or value['run_id']!=pointer['run_id'] or value['frozen_sha256']!=pointer['frozen_sha256']:
        raise ConsistencyError('Checkpoint nie odpowiada przebiegowi lub jego danym.')
    for key in ('decision_sha256','pending_decision','active_revision','batches_seen','optimizer_updates'):
        if value.get(key)!=pointer.get(key):raise ConsistencyError('Wskaźnik wznowienia różni się od pełnego checkpointu: '+key)
    if value['epoch']+1!=pointer['epoch'] or value['next_epoch']+1!=pointer['next_epoch']:
        raise ConsistencyError('Niezgodna epoka pełnego wznowienia.')
    return value,pointer


def latest_path(run):
    if (Path(run.output_dir)/'mz_series.json').is_file():
        from .mz_series import resume_path
        return resume_path(run)
    root=Path(run.output_dir)/'dynamic_mz'
    if not (root/'resume.json').is_file():return None
    pointer=checked(read(root/'resume.json'),POINTER_SCHEMA)
    path=(root/pointer['path']).resolve()
    if not path.is_relative_to(root.resolve()) or pointer['run_id']!=run.id or not path.is_file():
        raise ConsistencyError('Nieprawidłowy wskaźnik pełnego checkpointu.')
    return path


def inspect_resume(run,checkpoint_path):
    if (Path(run.output_dir)/'mz_series.json').is_file():
        from .mz_series import inspect_resume as inspect_series
        return inspect_series(run,checkpoint_path)
    from .dynamic_mz_data import verify_frozen
    root=Path(run.output_dir)/'dynamic_mz';frozen=verify_frozen(root)
    pointer=checked(read(root/'resume.json'),POINTER_SCHEMA)
    path=latest_path(run)
    if path!=Path(checkpoint_path).resolve() or sha(path)!=pointer['sha'] or pointer['frozen_sha256']!=frozen['sha256']:
        raise ConsistencyError('Nie można potwierdzić pełnego stanu wznowienia.')
    if pointer['epoch']>=run.epochs:raise ConsistencyError('Wszystkie zaplanowane epoki są ukończone; nie uruchomiono dodatkowej epoki.')
    return dict(source='dynamic_full_precision_checkpoint',version=frozen['runtime']['libraries']['ultralytics'],
                completed_epoch=pointer['epoch'],warning='',checkpoint_sha256=pointer['sha'])


def restore(runtime,state,context):
    from ultralytics.utils.torch_utils import unwrap_model
    if state['run_id']!=context.run_id or state['frozen_sha256']!=context.frozen['sha256']:
        raise ConsistencyError('Inne dane lub polityka wznowienia.')
    if state['optimizer_type']!=type(runtime.optimizer).__name__:raise ConsistencyError('Inny rodzaj optymalizatora przy wznowieniu.')
    if state['runtime_device']!=str(runtime.device) or state['amp']!=bool(runtime.amp):
        raise ConsistencyError('Zmieniono urządzenie lub rzeczywisty tryb AMP. Nie wznowiono innymi ustawieniami.')
    from .dynamic_mz_usage import recover
    recover(context.root,state)
    from .mz_series_trace import recover as recover_trace
    recover_trace(context.root,state)
    expected=state.get('effect_schedule_state')
    if expected:
        current=context.effect_schedule.state
        if current['set_sha256']!=expected['set_sha256'] or current['cursor']<expected['cursor'] or (
                not state.get('pending_decision') and current!=expected):
            raise ConsistencyError('Harmonogram efektów nie odpowiada pełnemu checkpointowi.')
    model=unwrap_model(runtime.model)
    model.load_state_dict(state['model_state'],strict=True);runtime.ema.ema.load_state_dict(state['ema_state'],strict=True)
    runtime.ema.updates=state['ema_updates'];runtime.optimizer.load_state_dict(state['optimizer'])
    runtime.scheduler.load_state_dict(state['scheduler']);runtime.scaler.load_state_dict(state['scaler'])
    vars(runtime.stopper).update(state['stopper']);runtime.best_fitness=state['best_fitness'];runtime.fitness=state['fitness']
    runtime.accumulate=state['accumulate'];runtime.start_epoch=state['next_epoch']
    for name,param in model.named_parameters():
        gradient=state['gradients'].get(name)
        param.grad=None if gradient is None else gradient.to(device=param.device,dtype=param.dtype).clone()
    runtime.dynamic_batches_seen=state['batches_seen'];runtime.dynamic_optimizer_updates=state['optimizer_updates']
    runtime.dynamic_presentations=state.get('presentations',0)
    runtime.dynamic_last_optimizer_batch=state['last_optimizer_batch'];runtime.dynamic_warmup_iterations=state['warmup_iterations']
    runtime.dynamic_gradient_images=set(state['pending_gradient_images'])
    if state.get('criterion_state') is not None:
        model.criterion=model.init_criterion()
        if type(model.criterion).__name__!='E2ELoss':raise ConsistencyError('Inne kryterium przy wznowieniu.')
        vars(model.criterion).update(state['criterion_state'])
    context.run.training_budget_snapshot.clear();context.run.training_budget_snapshot.update(state.get('training_budget_snapshot',{}))
    restore_rng(state['rng'])
    if model_sha(model)!=state['weights_sha256'] or model_sha(runtime.ema.ema)!=state['ema_sha256']:
        raise ConsistencyError('Odtworzony model lub EMA różni się od checkpointu.')
