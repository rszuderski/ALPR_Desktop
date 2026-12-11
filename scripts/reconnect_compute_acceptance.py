"""Resume observation/receipt of the same real job; never submit a new training."""
import argparse
import os
from pathlib import Path
import sys
import threading
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--stations',type=Path,required=True)
parser.add_argument('--job',required=True)
args=parser.parse_args();root=args.root.resolve()
os.environ['ALPR_WORKSPACE_DIR']=str(root/'Workspace')
os.environ['ALPR_DATA_DIR']=str(root/'settings')
from alpr_worker.common import read_json,atomic_json
from alpr_worker.integration import RemoteExecution,receive
from auto_annotation_tool.training.training_history import TrainingHistory
from auto_annotation_tool.training.trainer import YOLOPoseTrainer
from auto_annotation_tool.campaign_manager import CAMPAIGN

path=args.stations/'jobs'/(args.job+'.json');record=read_json(path)
history=TrainingHistory(Path(record['history_dir']),reconcile_on_load=False)
trainer=YOLOPoseTrainer(history);done=threading.Event();observed=[]
trainer.on_epoch_end=lambda epoch,metrics:observed.append(dict(epoch=epoch,metrics=metrics))
trainer.on_progress=lambda pct,text:print(text,flush=True)
trainer.on_training_end=lambda ok,message:(print('END',ok,message,flush=True),done.set())
backend=RemoteExecution(record['node_id'],stations_root=args.stations)
backend.reconnect(trainer,path)
if not done.wait(900):
    backend.detach();raise RuntimeError('Still awaiting authoritative worker completion/receipt')
run=trainer.current_run;context=run.execution.get('context',{})
state=CAMPAIGN.get_iteration_state(project_name=context['project_name'],iteration_num=context['iteration']) if context.get('project_name') else {}
entry=state.get('compute_training_runs',{}).get(run.id,{})
result=dict(run=run.to_dict(),observed_epochs=observed,job_id=args.job,
    project_binding_correct=entry.get('run_id')==run.id and entry.get('trained_iteration')==context.get('iteration'),
    active_project=CAMPAIGN.get_active_project_name(),
    gate_approved=bool(CAMPAIGN.state['projects'].get(context.get('project_name'),{}).get('step4_finish_ready')))
atomic_json(root/'results'/f'{run.id}_{run.training_target}_reconnected.json',result)
assert run.status=='completed',run.error_message
assert run.training_budget_snapshot['optimizer_steps']>0 and run.training_budget_snapshot['finalized']
assert result['project_binding_correct'] and not result['gate_approved']
assert Path(run.best_weights).is_file() and Path(run.last_weights).is_file()
before_ids=set(trainer.history.runs)
before_weights=run.execution['registered_model']['sha256']
# Receive the same manifest again: no duplicate run/model or new execution.
again,copy=receive(backend.client,backend.contract,backend.local_run,record['history_dir'],args.stations/'receipts')
assert set(again.runs)==before_ids
assert copy['execution']['registered_model']['sha256']==before_weights
result['receipt_idempotent']=True
atomic_json(root/'results'/f'{run.id}_{run.training_target}_reconnected.json',result)
print('REAL_RECONNECT_RECEIPT_PASS',run.id,run.training_budget_snapshot,flush=True)
