"""Sequential staged experiments through the existing trainer and job protocol."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json,time,traceback

from . import dynamic_mz_data as data,dynamic_mz_state as checkpoint
from .mz_staged_policy import graph,horizon,count_schedule
from .mz_series_state import load_anchor
from .mz_series_report import values as _values,comparisons,label
from .training_history import TrainingHistory
from ..synthetic_plates import batch as native

SCHEMA='alpr.mz_series.v1'


def series_path(run):return Path(run.output_dir)/'mz_series.json'


def read_series(run):return data.checked(native.read(series_path(run)),SCHEMA)


def active_run(run):
    series=read_series(run);node=series['nodes'].get(series.get('active_node'),{})
    history=TrainingHistory(history_dir=Path(run.output_dir)/'series_runs',reconcile_on_load=False)
    return history.get_run(node.get('run_id'))


def resume_path(run):
    child=active_run(run)
    return checkpoint.latest_path(child) if child is not None else None


def inspect_resume(run,path):
    child=active_run(run)
    if child is None:raise ValueError('Brak przerwanego wariantu nowej serii.')
    return checkpoint.inspect_resume(child,path)


def dataset_identity(directory):
    """Content identity shared by Desktop and relocated Worker execution."""
    import yaml
    root=Path(directory).resolve();cfg=yaml.safe_load((root/'data.yaml').read_text('utf-8-sig'))
    items=[]
    for role in ('train','val'):
        folder=(root/str(cfg.get('path') or '.')/cfg[role]).resolve()
        for image in sorted(folder.rglob('*')):
            if not image.is_file() or image.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp','.webp'):continue
            rel=image.relative_to(folder);label=root/'labels'/role/rel.with_suffix('.txt')
            items.append(dict(split=role,name=rel.as_posix(),image_sha256=native.sha(image),label_sha256=native.sha(label)))
    return dict(items=items,names=cfg['names'])


def run_series(owner,model_file,dataset_path,epochs,batch_size,img_size,device,lr0,resume_from):
    root_run=owner.current_run;root_history=owner.history
    original_end=owner.on_training_end;original_epoch=owner.on_epoch_end;original_progress=owner.on_progress
    original_clear=owner._clear_worker_control_flags
    specification=root_run.training_protocol_requested['dynamic_mz'];experiment=specification['experiment']
    plan=experiment['plan'];path=series_path(root_run);folder=Path(root_run.output_dir)
    configuration=dict(experiment=experiment,training=root_run.training_protocol_requested,initial_checkpoint_sha256=native.sha(model_file),
                       dataset_identity=dataset_identity(dataset_path),
                       plateau=dict(metric='map50_95',first_window=list(range(max(1,plan['first_epoch']-5),max(1,plan['first_epoch']-2))),
                                    second_window=list(range(max(1,plan['first_epoch']-2),plan['first_epoch']+1)),automatic_rule=None))
    from ..synthetic_plates.grammar import canonical_hash
    signature=canonical_hash(configuration)
    series=data.checked(native.read(path),SCHEMA) if path.exists() else dict(schema=SCHEMA,series_id='MZS-'+root_run.id,
        configuration=configuration,configuration_sha256=signature,plan=graph(plan,replay_control=experiment['replay_control']),
        nodes={},active_node=None,status='prepared',purpose=experiment['purpose'],started_at=datetime.now().isoformat())
    history=TrainingHistory(history_dir=folder/'series_runs',reconcile_on_load=False)
    def save():
        nonlocal series
        series['comparisons']=comparisons(series,folder);series=data.sealed(series);data.save(path,series)
        snapshot=dict(root_run.training_protocol_snapshot or {});snapshot['mz_series']=dict(path='mz_series.json',series_id=series['series_id'],status=series['status'],active_node=series['active_node'],completed=sum(r.get('status')=='completed' for r in series['nodes'].values()),total=len(series['plan']))
        root_run.training_protocol_snapshot=snapshot
        root_history.update_run(root_run.id,training_protocol_snapshot=snapshot)
    success=False;message='';started=time.perf_counter()
    try:
        if signature!=series['configuration_sha256']:raise ValueError('Zmieniono wspólne warunki nowej serii.')
        if int(epochs)!=horizon(plan):raise ValueError(f'Plan wymaga wspólnego horyzontu {horizon(plan)} epok.')
        if experiment['purpose']=='research' and not path.exists():
            from .mz_series_data import audit_dataset
            from ..config import CONFIG
            audit=(getattr(owner,'_dynamic_source_proof',None) or {}).get('series_data_audit') or audit_dataset(dataset_path,workspace=CONFIG.WORKSPACE_DIR)
            data.save(folder/'validation_readiness.json',audit)
            data.checked(audit,'alpr.mz_series_data_audit.v1')
            if not audit['qualified_val'] or audit['qualified_val']!=audit['roles'].get('val',0):
                raise ValueError('VAL nie spełnia nowych warunków rzeczywistej oceny. Otwórz kontrolę danych serii.')
        owner.on_training_end=lambda *_:None
        owner.on_epoch_end=lambda epoch,*_:root_history.update_run(root_run.id,current_epoch=epoch)
        owner._clear_worker_control_flags=lambda:None
        owner._mz_series_child=True;series['status']='running';save()
        total_work=sum(n['end_epoch']-n['anchor'] for n in series['plan']);finished_work=0
        for node in series['plan']:
            existing=series['nodes'].get(node['id'],{})
            if existing.get('status') in ('completed','not_run_no_intervention'):
                finished_work+=node['end_epoch']-node['anchor'];continue
            current=deepcopy(node);series['active_node']=node['id'];fork=None
            request=deepcopy(specification)
            if node['kind']=='random_control':
                target=series['nodes'][node['dose_from']];count=target['accepted_images']
                if not count:
                    series['nodes'][node['id']]=dict(status='not_run_no_intervention',reused_parent=node['parent'],accepted_images=0,reason='No accepted targeted dose; no copied efficacy result');save();continue
                request['selection']=dict(mode='random_control',schedule=count_schedule(node['anchor'],count))
            else:request['selection']=dict(mode='targeted')
            descriptor=dict(series_id=series['series_id'],node_id=node['id'],configuration_sha256=signature,
                            plan=plan,scope=node['scope'],purpose=experiment['purpose'])
            if node['parent']:
                parent=series['nodes'][node['parent']]
                while parent.get('reused_parent'):parent=series['nodes'][parent['reused_parent']]
                parent_root=data.inside(folder,parent['dynamic_root'])
                record,_,_=load_anchor(parent_root,node['anchor'],series['series_id'])
                descriptor['parent_checkpoint_sha256']=record['checkpoint_sha256']
                fork=dict(root=str(parent_root),epoch=node['anchor'])
                control=series['nodes'].get(node.get('control',node['parent']),parent)
                current['step_targets']=sorted({r['optimizer_updates'] for e,r in control['measurements'].items()
                    if int(e) in node.get('measurements',[]) and r['optimizer_updates']>record['optimizer_updates']})
            if existing.get('run_id'):
                child=history.get_run(existing['run_id'])
                if child is None:raise ValueError('Brak zapisu wariantu należącego do tej serii.')
                resume=checkpoint.latest_path(child)
                if resume is None:raise ValueError('Nie ma pełnego stanu przerwanego wariantu.')
            else:
                protocol=deepcopy(root_run.training_protocol_requested);protocol['dynamic_mz']=request
                child=history.create_run(node['id'],dataset_path=str(dataset_path),base_model=str(model_file),epochs=epochs,batch_size=batch_size,
                    img_size=img_size,device=device,lr0=lr0,training_target='char',strict_experiment=root_run.strict_experiment,
                    experiment_id=series['series_id'],training_protocol_requested=protocol,
                    training_dataset_snapshot=deepcopy(root_run.training_dataset_snapshot),
                    training_dataset_input_snapshot=deepcopy(root_run.training_dataset_input_snapshot))
                resume=None
            child.dataset_path=str(dataset_path);child.base_model=str(model_file)
            child.output_dir=str(folder/'series_runs'/child.id);history._save()
            series['nodes'][node['id']]=dict(existing,run_id=child.id,status='running',
                dynamic_root=(Path(child.output_dir)/'dynamic_mz').relative_to(folder).as_posix(),parent=node['parent'],anchor=node['anchor'])
            root_history.update_run(root_run.id,current_epoch=node['anchor'])
            owner.history=history;owner.current_run=child;owner.is_training=True
            owner._mz_series_node=current;owner._mz_series_descriptor=descriptor;owner._mz_series_fork=fork
            owner.on_progress=(lambda percent,text,n=node['id']:original_progress(percent,f'{n} · {text}')) if original_progress else None
            save();tick=time.perf_counter()
            owner._training_loop(model_file,dataset_path,epochs,batch_size,img_size,device,lr0,str(resume) if resume else None)
            child=history.get_run(child.id) or child
            dynamic=Path(child.output_dir)/'dynamic_mz';measurements={}
            for measured in sorted((dynamic/'measurements').glob('epoch_*.json')):
                value=native.read(measured);measurements[str(value['epoch'])]=_values(value)
            step_measurements={str(v['optimizer_updates']):_values(v) for p in (dynamic/'measurements/by_step').glob('*.json') for v in [native.read(p)]}
            decisions=[native.read(p) for p in (dynamic/'decisions').glob('*.json')]
            result=series['nodes'][node['id']]
            result.update(status=child.status,current_epoch=child.current_epoch,measurements=measurements,
                accepted_images=sum(r.get('added_images',0) for r in decisions),decisions=[r['key'] for r in decisions],
                elapsed_seconds=existing.get('elapsed_seconds',0)+time.perf_counter()-tick,error=child.error_message,step_measurements=step_measurements)
            root_history.update_run(root_run.id,last_weights=child.last_weights,current_epoch=child.current_epoch)
            if child.status!='completed' or child.current_epoch<node['end_epoch']:
                series['status']='paused' if child.status=='paused' else 'failed';message=child.error_message or 'Przebieg zakończył się przed wspólnym pomiarem.'
                root_history.update_run(root_run.id,status=series['status'],error_message=message);save();return
            result['status']='completed';finished_work+=node['end_epoch']-node['anchor'];save()
        series['status']='completed';success=True;message='Zakończono porównanie dalszej nauki.'
        root_history.update_run(root_run.id,status='completed',finished_at=datetime.now().isoformat(),current_epoch=epochs,error_message='')
    except Exception as error:
        series['status']='failed';message=str(error);series['error']=message
        data.save(folder/'series_failure.json',dict(error=message,traceback=traceback.format_exc()))
        root_history.update_run(root_run.id,status='failed',error_message=message)
    finally:
        series['elapsed_seconds']=series.get('elapsed_seconds',0)+time.perf_counter()-started;save()
        owner.history=root_history;owner.current_run=root_history.get_run(root_run.id) or root_run
        owner.on_training_end=original_end;owner.on_epoch_end=original_epoch;owner.on_progress=original_progress
        owner._clear_worker_control_flags=original_clear
        owner._mz_series_child=False;owner._mz_series_node=None;owner._mz_series_descriptor=None;owner._mz_series_fork=None
        owner.is_training=False
        if original_end:original_end(success,message)
