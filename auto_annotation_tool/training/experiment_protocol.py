"""Explicit controlled training arguments and runtime comparison for MZ trials."""
from __future__ import annotations

CONTROLLED_TRAIN_FIELDS = (
    "seed", "optimizer", "lr0", "epochs", "patience", "imgsz", "batch", "amp", "device",
    "cache", "workers", "mosaic", "close_mosaic", "deterministic", "plots",
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
    "flipud", "fliplr", "bgr", "mixup", "cutmix", "copy_paste", "erasing",
    "momentum", "weight_decay", "lrf", "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
    "nbs", "cos_lr", "rect", "fraction", "freeze", "single_cls", "multi_scale",
    "end2end",
)
REQUIRED_TRAIN_FIELDS = {
    "seed", "optimizer", "lr0", "epochs", "patience", "imgsz", "batch", "amp", "device",
    "cache", "workers", "mosaic", "close_mosaic", "deterministic", "plots",
    "augmentation_policy",
}


def source_only_recipe(*, epochs, batch, imgsz, lr0, device, seed=42, step_budget=False):
    recipe=dict(seed=int(seed),optimizer='AdamW',lr0=float(lr0),epochs=int(epochs),patience=0,
        imgsz=int(imgsz),batch=int(batch),amp=False,device=device,cache=False,workers=0,mosaic=0.,
        close_mosaic=0,deterministic=True,plots=False,augmentation_policy='source_only',
        momentum=.937,weight_decay=.0005,lrf=1. if step_budget else .01,warmup_epochs=0.,
        warmup_momentum=.8,warmup_bias_lr=.1,nbs=int(batch),cos_lr=False,rect=False,fraction=1.,
        freeze=None,single_cls=False,multi_scale=False)
    recipe.update({k:0. for k in ('hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear',
        'perspective','flipud','fliplr','bgr','mixup','cutmix','copy_paste','erasing')})
    from .online_augmentation import make_recipe
    recipe.update(make_recipe(target='char'))
    validate_requested_protocol(recipe)
    return recipe


def validate_requested_protocol(protocol: dict) -> None:
    if not isinstance(protocol, dict) or REQUIRED_TRAIN_FIELDS-set(protocol):
        raise ValueError("Strict experiment requires all controlled training parameters")
    if protocol["optimizer"] == "auto" or protocol["device"] == "auto" or int(protocol["batch"]) <= 0:
        raise ValueError("Strict experiment forbids automatic optimizer/device/batch selection")
    if protocol["augmentation_policy"] == "explicit_online":
        from .online_augmentation import validate_recipe
        validate_recipe(protocol, target=(protocol.get('online_augmentation') or {}).get('target','char'))
        return
    if protocol["augmentation_policy"] != "source_only":
        raise ValueError("Nieznana polityka augmentacji protokołu.")
    zeros = ["mosaic","hsv_h","hsv_s","hsv_v","degrees","translate","scale","shear","perspective",
        "flipud","fliplr","bgr","mixup","cutmix","copy_paste","erasing"]
    if any(protocol.get(name)!=0 for name in zeros) or protocol["close_mosaic"]!=0:
        raise ValueError("Strict source_only requires every online augmentation value to be explicitly zero")


def protocol_differences(expected: dict, actual: dict) -> dict:
    changes = {}
    for name,value in expected.items():
        if name not in (*CONTROLLED_TRAIN_FIELDS,'augmentations'):
            continue
        observed = actual.get(name)
        if name == "device":
            same = str(value).removeprefix("cuda:") == str(observed).removeprefix("cuda:")
        else:
            same = value == observed
        if not same:
            changes[name] = {"requested":value,"actual":observed}
    return changes


def training_protocol_snapshot(requested: dict, actual: dict, *, strict: bool, source: str) -> dict:
    differences = protocol_differences(requested,actual) if requested else {}
    return {"schema":"alpr.training_protocol_snapshot.v1","requested":dict(requested),
        "actual":{name:actual[name] for name in (*CONTROLLED_TRAIN_FIELDS, 'augmentations') if name in actual},
        "capture_source":source,"strict_experiment":bool(strict),"differences":differences,
        "comparable":not differences,"memory_fallback_required":False}


def install_training_budget(runtime, budget, snapshot, *, resume=False):
    """Observe native optimizer updates, including AMP skips; use native stop.

    No replacement loader/optimizer or second training engine is introduced.
    """
    if getattr(runtime,'_alpr_budget_installed',False):return
    runtime._alpr_budget_installed=True
    budget=dict(budget or {})
    if snapshot:
        from copy import deepcopy
        previous=deepcopy(snapshot);older=previous.pop('previous_segments',[])
        snapshot['previous_segments']=[*older,previous]
    snapshot.update(schema='alpr.training_budget.v1',requested=budget,optimizer_steps=0,
        image_presentations=0,batches=0,epochs_completed_full=0,partial_final_epoch=False,
        sample_count_scope='preprocessed_training_image_presentations_current_invocation',finalized=False)
    def stepped(_optimizer,_args,_kwargs):
        snapshot['optimizer_steps']+=1
        if budget.get('mode')=='optimizer_steps' and snapshot['optimizer_steps']>=int(budget['limit']):
            runtime.stop=True
    runtime.optimizer.register_step_post_hook(stepped)
    preprocess=runtime.preprocess_batch
    def observed(batch):
        prepared=preprocess(batch)
        snapshot['image_presentations']+=int(prepared['img'].shape[0])
        return prepared
    runtime.preprocess_batch=observed
    state={'batch':0,'reported_epochs':set()}
    def epoch_begin(_):state['batch']=0
    def batch_end(_):
        state['batch']+=1;snapshot['batches']+=1
    def epoch_end(_):
        # Ultralytics emits this callback again after final best-model validation.
        epoch=int(runtime.epoch)
        if epoch in state['reported_epochs']:return
        state['reported_epochs'].add(epoch)
        full=state['batch']==len(runtime.train_loader)
        snapshot['epochs_completed_full']+=int(full)
        snapshot['partial_final_epoch']=not full
        snapshot['last_epoch_index']=epoch
    runtime.add_callback('on_train_epoch_start',epoch_begin)
    runtime.add_callback('on_train_batch_end',batch_end)
    runtime.add_callback('on_fit_epoch_end',epoch_end)


def finish_training_budget(snapshot):
    snapshot['finalized']=True
    budget=snapshot.get('requested',{})
    if budget.get('mode')=='optimizer_steps':
        snapshot['budget_reached']=snapshot.get('optimizer_steps')==int(budget['limit'])
        if not snapshot['budget_reached']:raise RuntimeError('Trening zakończył się przed osiągnięciem uzgodnionego budżetu kroków.')
    elif budget.get('mode')=='epochs':
        snapshot['budget_reached']=snapshot.get('epochs_completed_full')==int(budget['limit'])
        if not snapshot['budget_reached']:raise RuntimeError('Nie ukończono uzgodnionej liczby pełnych epok.')
