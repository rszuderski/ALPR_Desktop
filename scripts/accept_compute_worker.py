"""Real loopback MT/MZ acceptance through the native trainer; never FINAL500.

Run only with sufficient free RAM. All training material/history are isolated.
The named --model is read-only. Uses an already paired worker from --stations.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_dataset(root, target):
    import hashlib
    import json
    from PIL import Image, ImageDraw
    import yaml
    rows = []
    for split, count in (("train",4),("val",2)):
        (root/"images"/split).mkdir(parents=True,exist_ok=True)
        (root/"labels"/split).mkdir(parents=True,exist_ok=True)
        for i in range(count):
            sample = i + (10 if split == "val" else 0)
            image=Image.new("RGB",(320,192),(45+sample*9,65,75))
            draw=ImageDraw.Draw(image)
            x=52+sample*3;y=70+sample*2;w=208;h=52
            draw.rectangle((x,y,x+w,y+h),fill=(230,230,220),outline=(10,10,10),width=2)
            draw.text((x+15,y+12),"ALPR TECH",fill=(15,15,20),font_size=28)
            path=root/"images"/split/f"technical_{split}_{i}.png";image.save(path)
            norm=lambda a,b:a/b
            if target=="plate":
                values=[0,(x+w/2)/320,(y+h/2)/192,w/320,h/192]
                for px,py in ((x,y),(x+w,y),(x+w,y+h),(x,y+h)):
                    values.extend((px/320,py/192,2))
                label=" ".join(str(v) for v in values)+"\n"
            else:
                label=f"0 {(x+22)/320} {(y+27)/192} {18/320} {28/192}\n1 {(x+43)/320} {(y+27)/192} {18/320} {28/192}\n"
            (root/"labels"/split/(path.stem+".txt")).write_text(label,encoding="utf-8")
            hsh=hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(dict(image_path=path.relative_to(root).as_posix(),image_sha256=hsh,source_image_sha256=hsh,
                split=split,source_kind="technical_acceptance_generated",classification_scope="technical_not_research"))
    cfg=dict(train="images/train",val="images/val",names=["plate"] if target=="plate" else ["A","L"],nc=1 if target=="plate" else 2)
    if target=="plate":cfg.update(kpt_shape=[4,3],flip_idx=[0,1,2,3])
    (root/"data.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    (root/"metadata_manifest.json").write_text(json.dumps(dict(items=rows),indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stations",type=Path,required=True)
    parser.add_argument("--node",required=True)
    parser.add_argument("--target",choices=("plate","char"),required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--device",default="0")
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--epochs",type=int,choices=(1,2),default=1)
    parser.add_argument("--detach-after-submit",action="store_true",help="Exit the client after persisting the accepted remote job")
    parser.add_argument("--project",help="Native project name in the isolated acceptance Workspace")
    parser.add_argument("--switch-context",action="store_true",help="Switch to another isolated project after submission")
    args=parser.parse_args()
    args.root=args.root.resolve()
    os.environ["ALPR_WORKSPACE_DIR"]=str(args.root/"Workspace")
    os.environ["ALPR_DATA_DIR"]=str(args.root/"settings")
    os.environ["PYTHONIOENCODING"]="utf-8"
    import psutil
    # Apply the two-process admission check only on the executing machine.
    # A LAN client does not load the model/optimizer; the remote worker and
    # native runtime retain their own memory checks without alteration.
    from alpr_worker.client import Stations
    from urllib.parse import urlsplit
    import ipaddress,socket
    local_execution = args.local
    if not args.local:
        node = Stations(args.stations).all()[args.node]
        hostname = urlsplit(node['url']).hostname
        addresses = {row[4][0] for row in socket.getaddrinfo(hostname,None,type=socket.SOCK_STREAM)}
        own_addresses = {a.address for rows in psutil.net_if_addrs().values() for a in rows}
        local_execution = bool(addresses & own_addresses) or all(ipaddress.ip_address(a.split('%')[0]).is_loopback for a in addresses)
    free=psutil.virtual_memory().available
    if local_execution and free < 3*1024**3:
        print(f"NOT_RUN: wolny RAM {free/1024**3:.2f} GiB, potrzeba 3 GiB na maszynie wykonującej oba procesy.")
        return 3
    from alpr_worker.common import atomic_json
    from alpr_worker.integration import RemoteExecution
    from auto_annotation_tool.training.training_history import TrainingHistory
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    from auto_annotation_tool.training.experiment_protocol import source_only_recipe
    from auto_annotation_tool.training.online_augmentation import make_recipe
    import threading,time
    dataset=args.root/"datasets"/args.target
    if not (dataset/"data.yaml").exists():make_dataset(dataset,args.target)
    context={"purpose":"technical_acceptance_not_research"}
    history_dir=args.root/"history"/args.target
    if args.project:
        from auto_annotation_tool.campaign_manager import CAMPAIGN
        from auto_annotation_tool.registry.az_registry import project_id_from_folder_name
        if args.project not in CAMPAIGN.state['projects']:
            assert CAMPAIGN.create_project(args.project)
        CAMPAIGN.set_active_project(args.project)
        project_root=Path(CAMPAIGN.get_project_root_dir(args.project)).resolve()
        context.update(project_name=args.project,project_root=str(project_root),
            project_id=project_id_from_folder_name(project_root.name),iteration=CAMPAIGN.get_current_iteration_num(),
            wizard_step=4,models_dir=str(project_root/'6_models'))
        history_dir=project_root/'5_training_runs'
    history=TrainingHistory(history_dir,reconcile_on_load=False)
    trainer=YOLOPoseTrainer(history)
    protocol=source_only_recipe(epochs=args.epochs,batch=2,imgsz=256,lr0=.001,device=args.device,seed=42)
    protocol.update(make_recipe(target=args.target))
    done=threading.Event(); observed=[]
    trainer.on_epoch_end=lambda epoch,metrics:observed.append(dict(epoch=epoch,metrics=metrics))
    trainer.on_progress=lambda percent,text:print(text,flush=True)
    trainer.on_training_end=lambda success,message:(print('END',success,message,flush=True),done.set())
    backend=None if args.local else RemoteExecution(args.node,stations_root=args.stations,context=context,
        preflight=lambda report,node:print('PREFLIGHT',json.dumps({k:v for k,v in report.items() if k!='resources'}),flush=True))
    request=dict(name=f"WORKER_TECH_{args.target}",dataset_path=str(dataset),base_model=str(args.model.resolve()),
        epochs=args.epochs,batch_size=2,img_size=256,device=args.device,lr0=.001,training_target=args.target,
        strict_experiment=True,training_protocol=protocol,training_budget=dict(mode="epochs",limit=args.epochs),
        execution_context=context)
    if backend:request['execution_backend']=backend
    import json
    run_id=trainer.start_training(**request)
    if not run_id:raise RuntimeError('Native start rejected the technical test')
    started=dict(run_id=run_id,history=str(history.history_dir),remote=bool(backend),
                 job_id=backend.contract['job_id'] if backend else None)
    atomic_json(args.root/f"{args.target}_started.json",started)
    if args.switch_context and args.project:
        other='WORKER_OTHER_CONTEXT'
        if other not in CAMPAIGN.state['projects']:
            assert CAMPAIGN.create_project(other)
        CAMPAIGN.set_active_project(other)
    if args.detach_after_submit:
        if backend is None:
            raise ValueError('This acceptance option applies only to a remote job')
        backend.detach()
        atomic_json(args.root/f"{args.target}_client_detached.json",dict(started,client_exit_at=time.time()))
        print('CLIENT_DETACHED',backend.contract['job_id'],flush=True)
        return 0
    if not done.wait(900):
        if backend:backend.detach()
        raise RuntimeError('Test monitor timed out; inspect actual worker before any retry')
    run=trainer.current_run
    evidence=dict(run=run.to_dict(),observed_epochs=observed,transfer=backend.record.get('transfer') if backend else None)
    if args.project:
        state=CAMPAIGN.get_iteration_state(project_name=args.project,iteration_num=context['iteration'])
        entry=state.get('compute_training_runs',{}).get(run_id,{})
        evidence['native_project_receipt']=dict(project_id=context['project_id'],iteration=context['iteration'],
            run_registered=entry.get('run_id')==run_id,active_project=CAMPAIGN.get_active_project_name(),
            gate_approved=bool(CAMPAIGN.state['projects'][args.project].get('step4_finish_ready')))
        assert entry.get('run_id')==run_id
        assert entry.get('trained_iteration')==context['iteration']
        assert not evidence['native_project_receipt']['gate_approved']
    atomic_json(args.root/'results'/f"{run_id}_{args.target}_{'local' if args.local else 'remote'}.json",evidence)
    atomic_json(args.root/f"{args.target}_{'local' if args.local else 'remote'}_result.json",evidence)
    assert run.status=='completed',run.error_message
    assert run.training_budget_snapshot['optimizer_steps']>0
    assert run.training_budget_snapshot['finalized']
    assert Path(run.best_weights).is_file() and Path(run.last_weights).is_file()
    print('REAL_NATIVE_TRAINING_PASS',args.target,run_id,run.training_budget_snapshot,flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
