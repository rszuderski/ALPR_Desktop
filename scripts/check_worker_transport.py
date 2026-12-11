"""Real TLS transport acceptance; no training or research-material transfer."""
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
from urllib.request import urlopen

REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO))
ROOT=Path(tempfile.gettempdir())/'ALPR_WORKER_ACCEPT_20261209'
os.environ['ALPR_WORKSPACE_DIR']=str(ROOT/'test_workspace')
os.environ['ALPR_DATA_DIR']=str(ROOT/'test_settings')
from alpr_worker.common import atomic_json,sha256,read_json
from alpr_worker.client import Stations,Client
from alpr_worker.storage import Store
from alpr_worker.contract import build
from alpr_worker.prepare import prepare_dataset
from scripts.accept_compute_worker import make_dataset
from auto_annotation_tool.training.training_history import TrainingRun
from auto_annotation_tool.training.experiment_protocol import source_only_recipe
from auto_annotation_tool.training.online_augmentation import make_recipe

report={}
stations=Stations(ROOT/'client')
nodes=stations.all();node=next(iter(nodes.values()));client=stations.client(node['id'])
report['capabilities']=client.request('GET','/v1/capabilities')
try:
    urlopen(node['url']+'/v1/health',timeout=5)
    raise AssertionError('Untrusted certificate accepted')
except OSError:
    report['untrusted_tls_rejected']=True
try:
    Client(node,'wrong-token').request('GET','/v1/capabilities')
    raise AssertionError('Invalid token accepted')
except ValueError:
    report['invalid_token_rejected']=True
bad=dict(node,fingerprint='0'*64)
try:
    Client(bad);raise AssertionError('Invalid pin accepted')
except ValueError:
    report['wrong_pin_rejected']=True

store=Store(ROOT)
model=REPO/'Workspace/5_training_runs/plates/20261009_082038/train/weights/best.pt'
asset=store.register(model,external=True)
trusted=read_json(ROOT/'trusted-models.json',{});trusted[asset['sha256']]=dict(asset,name=model.name)
atomic_json(ROOT/'trusted-models.json',trusted)
dataset=ROOT/'technical/plate';make_dataset(dataset,'plate')
manifest,paths=prepare_dataset(dataset,ROOT/'prepared',target='plate',workspace=ROOT/'test_workspace')
asset['name']=model.name;paths[asset['sha256']]=str(model)
params=dict(epochs=1,batch_size=2,img_size=256,device='cpu',lr0=.001)
protocol=source_only_recipe(epochs=1,batch=2,imgsz=256,lr0=.001,device='cpu')
protocol.update(make_recipe(target='plate'))
run=TrainingRun(id='transport_'+secrets.token_hex(4),name='Próba transportu — anulowana przed uczeniem',created_at='2026-12-09',training_target='plate',strict_experiment=True,training_protocol_requested=protocol,**params)
job=build(run.to_dict(),params,manifest,asset,context={'purpose':'transport_only_cancel_before_training'})
report['preflight']= {k:v for k,v in client.preflight(job).items() if k!='resources'}
report['first_transfer']=client.upload(job,paths)
report['reused_transfer']=client.upload(job,paths)
# This test does not start a child. It relies on the measured low-memory queue
# admission and refuses to submit if resources would permit execution.
import psutil
if psutil.virtual_memory().available < 2.5*1024**3:
    first=client.request('POST','/v1/jobs',job)
    again=client.request('POST','/v1/jobs',job)
    assert first['job_id']==again['job_id']
    cancelled=client.request('POST',f"/v1/jobs/{job['job_id']}/cancel",{})
    assert cancelled['status']=='cancelled' and 'started' not in cancelled
    fresh_client=stations.client(node['id'])
    restored=fresh_client.request('GET',f"/v1/jobs/{job['job_id']}")
    assert restored['status']=='cancelled'
    report['same_id_cancel_reconnect']=restored
else:
    report['queue_trial']='Skipped here: use actual training acceptance cancellation when RAM permits'
local_manifest,local_paths=prepare_dataset(dataset,ROOT/'local_prepared',target='plate',workspace=ROOT/'test_workspace',transfer=False)
local_job=build(run.to_dict(),params,local_manifest,asset,context=job['context'],transport=False)
report['local_remote_parity']={k:local_job[k]==job[k] for k in ('run','parameters','model','requirements','checkpoint_policy')}
report['local_remote_parity']['image_and_label_resources']=local_manifest['files']==manifest['files']
assert all(report['local_remote_parity'].values())
for path in dataset.rglob('*'):
    if path.is_file():assert not path.is_symlink() and path.stat().st_nlink==1
report['research_sources_used']=False
atomic_json(REPO/'output/ALPR_WORKER_20261209/tls_transport.json',report)
print(json.dumps({k:v for k,v in report.items() if k not in ('capabilities',)},ensure_ascii=False,indent=2))
