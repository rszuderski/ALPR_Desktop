from copy import deepcopy
from pathlib import Path
import json

import pytest
from test_pz1_procedural_stage3b2a import real_fixture,config
from alpr_worker import dynamic_mz as remote
from alpr_worker.prepare import prepare_dataset
from alpr_worker.contract import build,validate,resources
from alpr_worker.common import sha256,digest,atomic_json
from alpr_worker.storage import Store
from auto_annotation_tool.training import dynamic_mz_data as data


def package(tmp_path):
    source=real_fixture(tmp_path/'source');recipe=config();workspace=tmp_path/'workspace'
    proof=remote.source_proof(source,workspace,recipe)
    dataset,paths=prepare_dataset(source,tmp_path/'metadata',target='char',workspace=workspace,dynamic_source_proof=proof)
    run=dict(id='dynamic_worker',name='technical',training_target='char',epochs=3,batch_size=2,img_size=64,device='cpu',lr0=.001,
             output_dir=str(tmp_path/'run'),training_protocol_requested=dict(dynamic_mz=dict(schema='alpr.dynamic_mz_request.v1',policy=dict(enabled=True),recipe=recipe)))
    model=tmp_path/'model.pt';model.write_bytes(b'contract fixture, not a model')
    native={k:run[k] for k in ('epochs','batch_size','img_size','device','lr0')};native.update(model_file=str(model),dataset_path=str(source))
    dynamic=remote.freeze(run,native,dataset,proof,paths)
    weights=dict(sha256=sha256(model),size=model.stat().st_size,name=model.name);paths[weights['sha256']]=str(model)
    job=build(run,native,dataset,weights,dynamic_mz=dynamic)
    return source,job,paths,run,native


def resign(job):job['contract_sha256']=digest({k:v for k,v in job.items() if k!='contract_sha256'})


def test_v6_profile_snapshots_readout_and_worker_capability(tmp_path):
    from auto_annotation_tool.training.dynamic_mz import request,REQUEST_SCHEMA_V2
    from auto_annotation_tool.training.pz1_effect_sets import make,clean_profile
    source,old_job,paths,run,native=package(tmp_path)
    effects=make([dict(profile=clean_profile(),weight=10000)])
    spec=request(dict(schema=REQUEST_SCHEMA_V2,policy=dict(enabled=True),recipe=config(),effect_set=effects))
    run['training_protocol_requested']['dynamic_mz']=spec
    proof=remote.source_proof(source,tmp_path/'workspace',config(),readout=True)
    dataset,more=prepare_dataset(source,tmp_path/'metadata_v6',target='char',workspace=tmp_path/'workspace',dynamic_source_proof=proof)
    paths.update(more)
    dynamic=remote.freeze(run,native,dataset,proof,paths)
    job=build(run,native,dataset,old_job['model'],dynamic_mz=dynamic)
    validate(job);capability=remote.capability()
    remote.validate_capability(job,dict(features={remote.FEATURE:capability}))
    for missing in ('effect_sets','readout','requests'):
        legacy=deepcopy(capability);legacy.pop(missing)
        with pytest.raises(ValueError,match='V6'):remote.validate_capability(job,dict(features={remote.FEATURE:legacy}))
    store=Store(tmp_path/'worker_v6')
    for h,size in resources(job).items():store.register(Path(paths[h]),external=True)
    staged=store.materialize(job['dataset'])
    record=data.prepare(staged,tmp_path/'child_v6/dynamic_mz',spec['policy'],recipe=spec['recipe'],
        run_id=run['id'],checkpoint_sha256=job['model']['sha256'],source_proof=proof,
        effect_set=effects,selection=spec['selection'],readout=spec['readout'])
    assert record['effect_set']==effects and record['readout']['images']==1
    assert 'readout_items' not in record and not (staged/'images/test').exists()


def test_worker_uses_native_proof_recipe_assets_and_no_test(tmp_path):
    source,job,paths,run,native=package(tmp_path)
    validate(job);remote.validate_capability(job,dict(features={remote.FEATURE:remote.capability()}))
    store=Store(tmp_path/'worker')
    for h,size in resources(job).items():
        path=Path(paths[h]);assert path.stat().st_size==size;store.register(path,external=True)
    staged=store.materialize(job['dataset'])
    record=data.prepare(staged,tmp_path/'child/dynamic_mz',dict(enabled=True),recipe=job['dynamic_mz']['source_proof']['recipe'],
        run_id=run['id'],checkpoint_sha256=job['model']['sha256'],source_proof=job['dynamic_mz']['source_proof'])
    assert record['test_image_count']==1 and not (staged/'images/test').exists()
    assert record['initial_images']==1 and record['val_histogram']['A']==1
    assert all('/test/' not in r['path'] for r in job['dataset']['files'])
    assert record['generator_backend']['kind']=='cpu'
    snapshot=remote.prepared_snapshot(staged,job['dynamic_mz']['source_proof'])
    assert snapshot['train_images']==1 and snapshot['test_images']==0
    assert snapshot['worker_source_inventory']['schema']=='alpr.worker.source_inventory.v1'


def test_old_worker_and_silent_static_downgrade_are_rejected(tmp_path):
    _,job,_,_,_=package(tmp_path)
    with pytest.raises(ValueError,match='Worker'):remote.validate_capability(job,{})
    changed=deepcopy(job);changed.pop('dynamic_mz');resign(changed)
    with pytest.raises(ValueError,match='pełnego kontraktu'):validate(changed)
    changed=deepcopy(job);changed['dynamic_mz']['assets'][0]['sha256']='f'*64
    with pytest.raises(ValueError,match='zasobów'):remote.validate_capability(changed,dict(features={remote.FEATURE:remote.capability()}))


def test_proof_cannot_change_split_or_label_after_pz1_freeze(tmp_path):
    _,job,_,_,_=package(tmp_path)
    proof=deepcopy(job['dynamic_mz']['source_proof']);proof.pop('sha256');proof['rows'][0]['label_sha256']='f'*64
    proof=remote.seal(proof)
    with pytest.raises(ValueError,match='etykiet'):remote.validate_proof(proof,job['dataset'])
    proof=deepcopy(job['dynamic_mz']['source_proof']);proof.pop('sha256');proof['rows'][0]['split']='test'
    with pytest.raises(ValueError,match='TEST'):remote.validate_proof(remote.seal(proof),job['dataset'])


def test_transport_rebuilds_local_loader_paths_and_rejects_tampering(tmp_path):
    source,job,_,run,_=package(tmp_path)
    root=tmp_path/'run/dynamic_mz'
    data.prepare(source,root,dict(enabled=True),recipe=config(),workspace=tmp_path/'workspace',run_id=run['id'],checkpoint_sha256=job['model']['sha256'])
    import shutil
    target=tmp_path/'another_machine/dynamic_mz';shutil.copytree(root,target)
    for name in ('data.yaml','train.txt','val.txt'):(target/'revisions/r000000'/name).unlink()
    data.materialize_views(target)
    assert str(target).replace('\\','/') in (target/'revisions/r000000/train.txt').read_text('utf-8')
    (target/'revisions/r000000/train.txt').write_text('outside.png\n','utf-8')
    with pytest.raises(ValueError,match='loadera'):data.verify_revision(target/'revisions/r000000')


def test_bundle_requires_full_state_and_has_no_untrusted_paths(tmp_path):
    _,job,_,run,_=package(tmp_path)
    value=job['dynamic_mz']
    with pytest.raises(ValueError,match='pełnego pakietu'):remote.validate(value,job['dataset'],run,dict(sha256='a'*64))
    for name in ('../escape','dynamic_mz/initial/images/test/a.png','dynamic_mz/revisions/r000000/data.yaml'):
        changed=deepcopy(value);changed['resume_files']=[dict(path=name,sha256='a'*64,size=1)]
        with pytest.raises(ValueError):remote.validate(changed,job['dataset'],run,dict(sha256='a'*64))
