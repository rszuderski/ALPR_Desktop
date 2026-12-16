"""MZ adapter for the installed Ultralytics 8.4.19 DetectionTrainer.

The native loop below is retained under its AGPL-3.0 license, with explicit
TRAIN-boundary hooks and cumulative batch indices. Other training uses the
unmodified installed trainer. No site-packages or global methods are replaced.
Source: https://github.com/ultralytics/ultralytics/blob/v8.4.19/ultralytics/engine/trainer.py
"""
from __future__ import annotations

from copy import copy
from pathlib import Path
import hashlib
import inspect
import math
import os
import textwrap
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import ultralytics
from ultralytics.engine.trainer import BaseTrainer,LOGGER,RANK,TQDM,autocast,unwrap_model,unset_deterministic,colorstr
from ultralytics.models.yolo.detect import DetectionTrainer,DetectionValidator

from . import dynamic_mz_state as state
from . import dynamic_mz_data as data
from .dynamic_mz import seed_for
from .dynamic_mz_policy import ConsistencyError,measurements

PINNED_LOOP_SHA='8d4ec6d4accba66d72f9b227875b3b16c0316869572ea6390244855f560dd6d3'


def check_runtime():
    actual=hashlib.sha256(textwrap.dedent(inspect.getsource(BaseTrainer._do_train)).strip().encode()).hexdigest()
    if ultralytics.__version__!='8.4.19' or actual!=PINNED_LOOP_SHA:
        raise ConsistencyError('Dynamiczny trening wymaga sprawdzonej pętli Ultralytics 8.4.19. Nie uruchomiono treningu statycznego.')


class DynamicValidator(DetectionValidator):
    def __init__(self,*args,dynamic_owner,**kwargs):
        self.dynamic_owner=dynamic_owner
        super().__init__(*args,**kwargs)

    def init_metrics(self,model):
        super().init_metrics(model)
        from .dynamic_mz_policy import validate_names
        validate_names(self.names)
        self._dynamic_weights_sha=state.model_sha(model)
        from .dynamic_mz_readout import load_population,path_index
        self._readout_population=load_population(self.dynamic_owner.dynamic_context)
        if self._readout_population:
            self._readout_paths=path_index(self.dynamic_owner.dynamic_context,self._readout_population)
            self._readout_records={}

    def postprocess(self,preds):
        if getattr(self,'_readout_population',None):
            from ultralytics.utils import nms
            cfg=self._readout_population['policy']
            raw=preds[0] if isinstance(preds,(tuple,list)) else preds
            # Fork before validator NMS/multi-label filtering. Reuse this
            # forward pass, but apply the frozen MZ inference point exactly.
            self._readout_predictions=nms.non_max_suppression(raw.clone(),cfg['confidence'],cfg['iou'],nc=0,
                multi_label=False,agnostic=cfg['agnostic_nms'],max_det=cfg['max_det'],end2end=self.end2end)
        return super().postprocess(preds)

    def update_metrics(self,preds,batch):
        super().update_metrics(preds,batch)
        if not getattr(self,'_readout_population',None):return
        from ultralytics.utils import ops
        if len(self._readout_predictions)!=len(batch['im_file']):raise ConsistencyError('Brak predykcji jednej z tablic VAL.')
        for i,pred in enumerate(self._readout_predictions):
            key=os.path.normcase(str(Path(batch['im_file'][i]).resolve()))
            identity=self._readout_paths.get(key)
            if identity is None or identity in self._readout_records:raise ConsistencyError('Obcy lub powtórzony obraz w pomiarze odczytu.')
            boxes=ops.scale_boxes(batch['img'].shape[2:],pred[:,:4].clone(),batch['ori_shape'][i],ratio_pad=batch['ratio_pad'][i])
            records=[dict(bbox=box,character=data.ALPHABET[int(cls)],confidence=float(conf)) for box,conf,cls in
                     zip(boxes.cpu().tolist(),pred[:,4].cpu().tolist(),pred[:,5].cpu().tolist(),strict=True)]
            self._readout_records[identity]=dict(status='processed',predictions=records)

    def get_stats(self):
        # Capture the current pass before the native validator clears its arrays.
        raw={k:np.concatenate(v,0) for k,v in self.metrics.stats.items()}
        result=super().get_stats()
        owner=self.dynamic_owner
        gt=np.bincount(raw['target_cls'].astype(int),minlength=36)
        pred=raw['pred_cls'].astype(int)
        prediction_counts=np.bincount(pred,minlength=36)
        tp_counts=np.bincount(pred[raw['tp'][:,0].astype(bool)],minlength=36)
        metric=self.metrics.box
        expected_iou=np.arange(.50,.951,.05)
        if len(self.iouv)!=10 or not np.allclose(self.iouv.cpu().numpy(),expected_iou,rtol=0,atol=1e-7):
            raise ConsistencyError('Nieznane progi IoU walidatora dynamicznego MZ.')
        rows=measurements(owner.data['names'],[owner.dynamic_context.frozen['val_histogram'][c] for c in data.ALPHABET],
            self.metrics.ap_class_index,metric.ap50,observed_gt=gt.tolist(),predictions=prediction_counts.tolist(),
            true_positives=tp_counts.tolist(),ap=metric.ap,precision=metric.p,recall=metric.r,f1=metric.f1,
            ap_matrix=np.asarray(metric.all_ap).tolist())
        if self.seen!=len(owner.test_loader.dataset):raise ConsistencyError('Walidacja nie objęła całego stałego VAL.')
        owner.dynamic_measurement=dict(schema='alpr.dynamic_mz_measurement.v1',source='current_epoch_validator',
            aggregate_metrics=dict(result),native_mean_f1=float(np.mean(metric.f1)) if len(metric.f1) else 0.,
            epoch=owner.epoch+1,rows=rows,weights_sha256=self._dynamic_weights_sha,used_ema=owner.ema is not None,
            ema_updates=owner.ema.updates if owner.ema is not None else None,val_images=self.seen,
            frozen_sha256=owner.dynamic_context.frozen['sha256'],iou_thresholds=expected_iou.tolist(),
            precision_recall_operating_point='native_validator_maximum_smoothed_mean_F1; not_fixed_confidence',
            validator_confidence=self.args.conf,validator_nms_iou=self.args.iou,
            validator_version=ultralytics.__version__)
        if getattr(self,'_readout_population',None):
            from .dynamic_mz_readout import summarize
            summary,pairs=summarize(self._readout_population,self._readout_records,weights_sha256=self._dynamic_weights_sha,
                                    configuration=self._readout_population['policy'],epoch=owner.epoch+1)
            step=getattr(owner,'_mz_measurement_step',None)
            name=f'private/readout_step_{step:09d}.json' if step is not None else f'private/readout_epoch_{owner.epoch+1:06d}.json'
            private=data.sealed(dict(schema='alpr.mz_private_readout_pairs.v1',measurement_sha256=summary['sha256'],pairs=pairs))
            data.save(owner.dynamic_context.root/name,private)
            owner.dynamic_measurement.update(readout=summary,private_readout=dict(path=name,sha256=private['sha256']))
        return result


class DynamicDetectionTrainer(DetectionTrainer):
    def __init__(self,*args,dynamic_context,**kwargs):
        check_runtime()
        self.dynamic_context=dynamic_context
        self.dynamic_batches_seen=0;self.dynamic_optimizer_updates=0;self.dynamic_last_optimizer_batch=-1
        self.dynamic_presentations=0
        self.dynamic_warmup_iterations=None;self.dynamic_gradient_images=set();self.dynamic_measurement=None
        self.dynamic_epoch_batch=0;self._dynamic_proved_revisions=set();self._dynamic_loaded_revision=None
        self._dynamic_training_complete=False
        overrides=dict(kwargs.get('overrides') or {})
        overrides.update(data=str(dynamic_context.yaml_path),resume=False)
        if dynamic_context.resume_state:overrides['optimizer']=dynamic_context.resume_state['optimizer_type']
        kwargs['overrides']=overrides
        super().__init__(*args,**kwargs)
        if self.world_size>1 or RANK!=-1:raise ConsistencyError('Dynamiczny MZ wymaga jednego procesu i jednego urządzenia.')
        if self.args.time:raise ConsistencyError('Dynamiczny MZ wymaga z góry ustalonej liczby epok.')
        if self.args.fraction!=1 or self.args.single_cls or self.args.classes is not None:
            raise ConsistencyError('Dynamiczny MZ wymaga całego TRAIN i pełnej mapy 36 klas, bez filtrowania klas.')
        if self.args.compile:raise ConsistencyError('Ta wersja dynamicznego MZ wymaga natywnej pętli bez torch.compile.')

    def get_validator(self):
        self.loss_names='box_loss','cls_loss','dfl_loss'
        return DynamicValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),
                                _callbacks=self.callbacks,dynamic_owner=self)

    def _setup_train(self):
        super()._setup_train()
        self.optimizer.register_step_post_hook(self._dynamic_step_observed)
        context=self.dynamic_context
        context.execution_device=str(self.device)
        if context.frozen['generator_backend']['kind']=='gpu':
            from ..desktop_device import check_adapter
            check_adapter(context.frozen['generator_backend'],requested=f'cuda:{self.device.index or 0} ({torch.cuda.get_device_name(self.device)})')
        if context.resume_state:
            state.restore(self,context.resume_state,context)
            context.resume_state={'restored':True,'pending_decision':context.resume_state.get('pending_decision')}
            context.resume_pending()
        from .mz_series_state import runtime_audit,initial_state
        runtime_audit(self,context,'restored' if context.resume_state else 'created')
        if context.series_node:
            initial_state(self,context)
            if context._fresh_fork and context.series_node['kind']!='control':
                self.epoch=context.series_node['anchor']-1
                context.on_boundary(self,context.latest_measurement,intervention=True)
        self._dynamic_loaded_revision=None

    def run_callbacks(self,event):
        super().run_callbacks(event)
        if event=='on_fit_epoch_end' and not self._dynamic_training_complete:
            self.dynamic_context.on_boundary(self,self.dynamic_measurement)

    def _dynamic_prepare_epoch(self,epoch):
        context=self.dynamic_context
        data.verify_frozen(context.root)
        loader=self.train_loader
        iterator=getattr(loader,'iterator',None)
        shutdown=getattr(iterator,'_shutdown_workers',None)
        if shutdown:shutdown()
        if self._dynamic_loaded_revision!=context.revision['revision_id']:
            self.data['train']=str(context.path/'train.txt')
            # Cache/dataset construction performs diagnostic Python draws. It
            # must not advance the resumed model/augmentation RNG stream.
            with state.preserve_rng():
                self.train_loader=self.get_dataloader(self.data['train'],batch_size=self.batch_size,rank=-1,mode='train')
            loader=self.train_loader
            iterator=getattr(loader,'iterator',None);shutdown=getattr(iterator,'_shutdown_workers',None)
            if shutdown:shutdown()
            self._dynamic_loaded_revision=context.revision['revision_id']
            self.args.data=str(context.yaml_path)
        if self.args.close_mosaic and epoch>=self.epochs-self.args.close_mosaic:
            self._close_dataloader_mosaic()
            if epoch==self.epochs-self.args.close_mosaic:
                self.plot_idx.extend([self.dynamic_batches_seen+i for i in range(3)])
        # A fresh iterator also discards prefetched batches from a previous view.
        # Separate generators keep sampler/worker seeding independent of model RNG.
        loader.generator=torch.Generator().manual_seed(seed_for(context.seed,epoch,101))
        if hasattr(loader.sampler,'generator'):
            loader.sampler.generator=torch.Generator().manual_seed(seed_for(context.seed,epoch,102))
        self._seed_local_transforms(loader.dataset.transforms,seed_for(context.seed,epoch,103))
        loader.reset()
        self._dynamic_image_ids={os.path.normcase(str(data.inside(context.root,r['image_path']))):r['image_sha256'] for r in context.revision['train']}
        self._dynamic_new_ids={r['image_sha256'] for r in context.revision['train'] if r.get('decision_key')}
        if getattr(self,'_mz_audited_revision',None)!=context.revision['revision_id']:
            from .mz_series_state import runtime_audit
            runtime_audit(self,context,'loader_rebuilt');self._mz_audited_revision=context.revision['revision_id']
        context._emit(f'Epoka {epoch+1}: TRAIN {len(loader.dataset)} obrazów, wersja {context.revision["revision_id"]}.')

    @staticmethod
    def _seed_local_transforms(transform,seed,seen=None):
        seen=set() if seen is None else seen
        if id(transform) in seen:return
        seen.add(id(transform))
        if type(transform).__module__.startswith('albumentations') and hasattr(transform,'set_random_seed'):
            transform.set_random_seed(seed);return
        for child in getattr(transform,'transforms',()) or ():
            DynamicDetectionTrainer._seed_local_transforms(child,seed,seen)
        child=getattr(transform,'transform',None)
        if child is not None:DynamicDetectionTrainer._seed_local_transforms(child,seed,seen)

    def preprocess_batch(self,batch):
        prepared=super().preprocess_batch(batch)
        self.dynamic_presentations+=len(prepared.get('im_file',()))
        self._dynamic_batch_ids=set()
        for path in prepared.get('im_file',[]):
            key=os.path.normcase(str(Path(path).resolve()))
            if key not in self._dynamic_image_ids:raise ConsistencyError('Batch zawiera obraz spoza aktywnego manifestu TRAIN.')
            self.dynamic_gradient_images.add(self._dynamic_image_ids[key])
            self._dynamic_batch_ids.add(self._dynamic_image_ids[key])
        from .mz_series_trace import batch as trace_batch
        trace_batch(self,prepared)
        return prepared

    def optimizer_step(self):
        new=self.dynamic_gradient_images & self._dynamic_new_ids
        self._dynamic_proof_needed=bool(new) and self.dynamic_context.revision['revision_id'] not in self._dynamic_proved_revisions
        self._dynamic_weights_before=state.model_sha(unwrap_model(self.model)) if self._dynamic_proof_needed else None
        before=self.dynamic_optimizer_updates
        super().optimizer_step()
        if self.dynamic_optimizer_updates==before and new:
            from .dynamic_mz_usage import append
            append(self.dynamic_context.root,'gradient_usage.jsonl',dict(kind='discarded_amp_step',epoch=self.epoch+1,
                batch=self.dynamic_epoch_batch+1,global_batch=self.dynamic_batches_seen,new_image_ids=sorted(new)))
        # GradScaler may skip a native optimizer update but native zero_grad still
        # discards those gradients. Never attribute them to a later successful step.
        self.dynamic_gradient_images.clear()
        from .mz_series_trace import step as measure_step
        measure_step(self)

    def _dynamic_step_observed(self,optimizer,args,kwargs):
        self.dynamic_optimizer_updates+=1
        new=sorted(self.dynamic_gradient_images & self._dynamic_new_ids)
        if not new:return
        after=state.model_sha(unwrap_model(self.model)) if self._dynamic_proof_needed else None
        changed=(after!=self._dynamic_weights_before) if after is not None else None
        revision=self.dynamic_context.revision
        self.dynamic_context.append_usage(dict(schema='alpr.dynamic_mz_optimizer_usage.v1',run_id=self.dynamic_context.run_id,
            epoch=self.epoch+1,batch=self.dynamic_epoch_batch+1,global_batch=self.dynamic_batches_seen,
            optimizer_step=self.dynamic_optimizer_updates,revision_id=revision['revision_id'],new_image_ids=new,
            weights_before_sha256=self._dynamic_weights_before,weights_after_sha256=after,weights_changed=changed,
            scope='new_anchor_images_in_gradients_of_actual_optimizer_step'))
        if changed:self._dynamic_proved_revisions.add(revision['revision_id'])

    def _handle_nan_recovery(self,epoch):
        if not torch.isfinite(self.loss).all() or not math.isfinite(float(self.fitness)):
            raise FloatingPointError('Nieprawidłowy wynik uczenia. Zachowano ostatni pełny checkpoint; nie cofnięto modelu do natywnego EMA.')
        return False

    def final_eval(self):
        # Native current-epoch validation already measured the unchanged VAL.
        # Keep native best/last checkpoints, but do not validate historical best
        # weights a second time or emit a second decision for the same epoch.
        self._dynamic_training_complete=True


    def _do_train(self):
        """Perform the full training loop including setup, epoch iteration, validation, and final evaluation."""
        if self.world_size > 1:
            self._setup_ddp()
        self._setup_train()

        nb = len(self.train_loader)  # number of batches
        nw = max(round(self.args.warmup_epochs * nb), 100) if self.args.warmup_epochs > 0 else -1  # warmup iterations
        last_opt_step = self.dynamic_last_optimizer_batch
        self.dynamic_warmup_iterations = nw if self.dynamic_warmup_iterations is None else self.dynamic_warmup_iterations
        nw = self.dynamic_warmup_iterations
        self.epoch_time = None
        self.epoch_time_start = time.time()
        self.train_time_start = time.time()
        self.run_callbacks("on_train_start")
        LOGGER.info(
            f"Image sizes {self.args.imgsz} train, {self.args.imgsz} val\n"
            f"Using {self.train_loader.num_workers * (self.world_size or 1)} dataloader workers\n"
            f"Logging results to {colorstr('bold', self.save_dir)}\n"
            f"Starting training for " + (f"{self.args.time} hours..." if self.args.time else f"{self.epochs} epochs...")
        )
        if self.args.close_mosaic:
            base_idx = (self.epochs - self.args.close_mosaic) * nb
            self.plot_idx.extend([base_idx, base_idx + 1, base_idx + 2])
        epoch = self.start_epoch
        if self.dynamic_context.resume_state is None:
            self.optimizer.zero_grad()  # restored pending gradients must survive resume
        self._oom_retries = 0  # OOM auto-reduce counter for first epoch
        while True:
            self.epoch = epoch
            self._dynamic_prepare_epoch(epoch)
            nb = len(self.train_loader)
            self.run_callbacks("on_train_epoch_start")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # suppress 'Detected lr_scheduler.step() before optimizer.step()'
                self.scheduler.step()

            self._model_train()
            if RANK != -1:
                self.train_loader.sampler.set_epoch(epoch)
            pbar = enumerate(self.train_loader)
            # Update dataloader attributes (optional)
            if epoch == (self.epochs - self.args.close_mosaic):
                self._close_dataloader_mosaic()
                self.train_loader.reset()

            if RANK in {-1, 0}:
                LOGGER.info(self.progress_string())
                pbar = TQDM(enumerate(self.train_loader), total=nb)
            self.tloss = None
            for i, batch in pbar:
                self.dynamic_epoch_batch = i
                self.run_callbacks("on_train_batch_start")
                # Warmup
                ni = self.dynamic_batches_seen
                if ni <= nw:
                    xi = [0, nw]  # x interp
                    self.accumulate = max(1, int(np.interp(ni, xi, [1, self.args.nbs / self.batch_size]).round()))
                    for x in self.optimizer.param_groups:
                        # Bias lr falls from 0.1 to lr0, all other lrs rise from 0.0 to lr0
                        x["lr"] = np.interp(
                            ni,
                            xi,
                            [
                                self.args.warmup_bias_lr if x.get("param_group") == "bias" else 0.0,
                                x["initial_lr"] * self.lf(epoch),
                            ],
                        )
                        if "momentum" in x:
                            x["momentum"] = np.interp(ni, xi, [self.args.warmup_momentum, self.args.momentum])

                # Forward
                try:
                    with autocast(self.amp):
                        batch = self.preprocess_batch(batch)
                        if self.args.compile:
                            # Decouple inference and loss calculations for improved compile performance
                            preds = self.model(batch["img"])
                            loss, self.loss_items = unwrap_model(self.model).loss(batch, preds)
                        else:
                            loss, self.loss_items = self.model(batch)
                        self.loss = loss.sum()
                        if RANK != -1:
                            self.loss *= self.world_size
                        self.tloss = (
                            self.loss_items if self.tloss is None else (self.tloss * i + self.loss_items) / (i + 1)
                        )

                    # Backward
                    self.scaler.scale(self.loss).backward()
                    new=self._dynamic_batch_ids & self._dynamic_new_ids
                    if new:
                        from .dynamic_mz_usage import append,complete_provenance
                        append(self.dynamic_context.root,'gradient_usage.jsonl',dict(kind='gradient',epoch=self.epoch+1,
                            batch=i+1,global_batch=self.dynamic_batches_seen+1,new_image_ids=sorted(new),
                            provenance_complete=complete_provenance(self)))
                except torch.cuda.OutOfMemoryError:
                    # No optimizer/loader rebuild or changed batch size in a frozen run.
                    raise
                self.dynamic_batches_seen += 1
                if ni - last_opt_step >= self.accumulate:
                    self.optimizer_step()
                    last_opt_step = ni
                    self.dynamic_last_optimizer_batch = ni

                    # Timed stopping
                    if self.args.time:
                        self.stop = (time.time() - self.train_time_start) > (self.args.time * 3600)
                        if RANK != -1:  # if DDP training
                            broadcast_list = [self.stop if RANK == 0 else None]
                            dist.broadcast_object_list(broadcast_list, 0)  # broadcast 'stop' to all ranks
                            self.stop = broadcast_list[0]
                        if self.stop:  # training time exceeded
                            break

                # Log
                if RANK in {-1, 0}:
                    loss_length = self.tloss.shape[0] if len(self.tloss.shape) else 1
                    pbar.set_description(
                        ("%11s" * 2 + "%11.4g" * (2 + loss_length))
                        % (
                            f"{epoch + 1}/{self.epochs}",
                            f"{self._get_memory():.3g}G",  # (GB) GPU memory util
                            *(self.tloss if loss_length > 1 else torch.unsqueeze(self.tloss, 0)),  # losses
                            batch["cls"].shape[0],  # batch size, i.e. 8
                            batch["img"].shape[-1],  # imgsz, i.e 640
                        )
                    )
                    self.run_callbacks("on_batch_end")
                    if self.args.plots and ni in self.plot_idx:
                        self.plot_training_samples(batch, ni)

                self.run_callbacks("on_train_batch_end")
                if self.stop:
                    break  # allow external stop (e.g. platform cancellation) between batches
            else:
                # for/else: this block runs only when the for loop completes without break (no OOM retry)
                self._oom_retries = 0  # reset OOM counter after successful first epoch

            if self._oom_retries and not self.stop:
                continue  # OOM recovery broke the for loop, restart with reduced batch size

            if hasattr(unwrap_model(self.model).criterion, "update"):
                unwrap_model(self.model).criterion.update()

            self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}  # for loggers

            self.run_callbacks("on_train_epoch_end")
            if RANK in {-1, 0}:
                self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])

            # Validation
            final_epoch = epoch + 1 >= self.epochs
            if self.args.val or final_epoch or self.stopper.possible_stop or self.stop:
                self._clear_memory(threshold=0.5)  # prevent VRAM spike
                self.metrics, self.fitness = self.validate()

            # NaN recovery
            if self._handle_nan_recovery(epoch):
                continue

            self.nan_recovery_attempts = 0
            if RANK in {-1, 0}:
                self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
                self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
                if self.args.time:
                    self.stop |= (time.time() - self.train_time_start) > (self.args.time * 3600)

                # Save model
                if self.args.save or final_epoch:
                    self.save_model()
                    self.run_callbacks("on_model_save")

            # Scheduler
            t = time.time()
            self.epoch_time = t - self.epoch_time_start
            self.epoch_time_start = t
            if self.args.time:
                mean_epoch_time = (t - self.train_time_start) / (epoch - self.start_epoch + 1)
                self.epochs = self.args.epochs = math.ceil(self.args.time * 3600 / mean_epoch_time)
                self._setup_scheduler()
                self.scheduler.last_epoch = self.epoch  # do not move
                self.stop |= epoch >= self.epochs  # stop if exceeded epochs
            self.run_callbacks("on_fit_epoch_end")
            self._clear_memory(0.5)  # clear if memory utilization > 50%

            # Early Stopping
            if RANK != -1:  # if DDP training
                broadcast_list = [self.stop if RANK == 0 else None]
                dist.broadcast_object_list(broadcast_list, 0)  # broadcast 'stop' to all ranks
                self.stop = broadcast_list[0]
            if self.stop:
                break  # must break all DDP ranks
            epoch += 1

        seconds = time.time() - self.train_time_start
        LOGGER.info(f"\n{epoch - self.start_epoch + 1} epochs completed in {seconds / 3600:.3f} hours.")
        # Do final val with best.pt
        self.final_eval()
        if RANK in {-1, 0}:
            if self.args.plots:
                self.plot_metrics()
            self.run_callbacks("on_train_end")
        self._clear_memory()
        unset_deterministic()
        self.run_callbacks("teardown")
