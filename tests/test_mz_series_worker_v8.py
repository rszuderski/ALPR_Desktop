from copy import deepcopy
from pathlib import Path
import json

import pytest
from test_dynamic_mz_worker import package
from test_pz1_procedural_stage3b2a import config
from alpr_worker import dynamic_mz as remote
from alpr_worker.prepare import prepare_dataset
from alpr_worker.contract import build,validate,resources
from alpr_worker.common import sha256,atomic_json
from alpr_worker.storage import Store
from auto_annotation_tool.training import dynamic_mz_data as data


def test_v8_contract_counts_only_schedule_and_nested_resume_resource_allowlist(tmp_path):
    from auto_annotation_tool.training.dynamic_mz import request,REQUEST_SCHEMA_V3
    from auto_annotation_tool.training.pz1_effect_sets import make,clean_profile
    source,old,paths,run,native=package(tmp_path)
    effects=make([dict(profile=clean_profile(),weight=10000)])
    spec=request(dict(schema=REQUEST_SCHEMA_V3,policy=dict(enabled=True),recipe=config(),effect_set=effects,
        experiment=dict(plan=dict(first_epoch=1,checkpoint_every=1,comparison_epochs=2,stage_count=1),purpose='technical')))
    run['training_protocol_requested']['dynamic_mz']=spec
    proof=remote.source_proof(source,tmp_path/'workspace',config(),readout=True)
    dataset,more=prepare_dataset(source,tmp_path/'metadata_v8',target='char',workspace=tmp_path/'workspace',dynamic_source_proof=proof)
    paths.update(more);dynamic=remote.freeze(run,native,dataset,proof,paths)
    job=build(run,native,dataset,old['model'],dynamic_mz=dynamic);validate(job)
    cap=remote.capability();remote.validate_capability(job,dict(features={remote.FEATURE:cap}))
    cap['experiments']=[]
    with pytest.raises(ValueError,match='V8'):remote.validate_capability(job,dict(features={remote.FEATURE:cap}))
    # Contract-only checkpoint: transfer and ownership checks, not a training claim.
    output=Path(run['output_dir']);child=output/'series_runs/child/dynamic_mz'
    frozen=data.prepare(source,child,spec['policy'],recipe=config(),workspace=tmp_path/'workspace',run_id='child',checkpoint_sha256=old['model']['sha256'],
        effect_set=effects,selection=spec['selection'],readout=spec['readout'],series=dict(series_id='MZS-'+run['id'],node_id='E0'))
    cp=child/'checkpoints/epoch_000001.pt';cp.parent.mkdir();cp.write_bytes(b'contract checkpoint fixture')
    pointer=data.sealed(dict(schema='alpr.dynamic_mz_resume_pointer.v1',path='checkpoints/epoch_000001.pt',sha=sha256(cp),run_id='child',epoch=1))
    data.save(child/'resume.json',pointer)
    data.save(output/'mz_series.json',data.sealed(dict(schema='alpr.mz_series.v1',series_id='MZS-'+run['id'],active_node='E0',nodes={'E0':dict(run_id='child',dynamic_root='series_runs/child/dynamic_mz')})))
    atomic_json(output/'series_runs/training_history.json',dict(runs={'child':dict(id='child',output_dir=str(child.parent),last_weights=str(cp))}))
    native['resume_from']=str(cp)
    dynamic=remote.freeze(run,native,dataset,proof,paths)
    resume=dict(sha256=sha256(cp),size=cp.stat().st_size,name=cp.name)
    job=build(run,native,dataset,old['model'],dynamic_mz=dynamic,resume=resume);validate(job)
    names={r['path'] for r in dynamic['resume_files']}
    assert 'mz_series.json' in names and 'series_runs/training_history.json' in names
    assert not any('/revisions/' in n and n.endswith(('data.yaml','train.txt','val.txt')) for n in names)
    store=Store(tmp_path/'worker')
    for digest,size in resources(job).items():store.register(Path(paths[digest]),external=True)
    dest=tmp_path/'relocated';restored=remote.restore_bundle(job,store,dest)
    assert restored==dest/'series_runs/child/dynamic_mz/checkpoints/epoch_000001.pt'
    before=(dest/'mz_series.json').read_bytes();frozen_before=(dest/'series_runs/child/dynamic_mz/frozen.json').read_bytes()
    remote.relocate_series(dest,source,native['model_file'])
    assert (dest/'mz_series.json').read_bytes()==before and (dest/'series_runs/child/dynamic_mz/frozen.json').read_bytes()==frozen_before
    record=json.loads((dest/'series_runs/training_history.json').read_text('utf8'))['runs']['child']
    assert Path(record['output_dir'])==restored.parent.parent.parent
    assert Path(record['last_weights'])==restored
    assert str(dest).replace('\\','/') in (dest/'series_runs/child/dynamic_mz/revisions/r000000/train.txt').read_text('utf8').replace('\\','/')
    wrong=deepcopy(job);wrong['resume']['sha256']='f'*64
    with pytest.raises(ValueError,match='Checkpoint'):remote.restore_bundle(wrong,store,tmp_path/'foreign')
