from pathlib import Path
import json

import pytest
from test_pz1_procedural_stage3b2a import real_fixture,config,digests
from auto_annotation_tool.training import dynamic_mz_data as data
from auto_annotation_tool.synthetic_plates import batch,grammar


def frozen(tmp_path):
    source=real_fixture(tmp_path/'source')
    root=tmp_path/'run'/'dynamic_mz'
    result=data.prepare(source,root,dict(enabled=True),recipe=config(),workspace=tmp_path/'workspace',
                        run_id='test_dynamic',checkpoint_sha256='1'*64)
    return source,root,result


def test_frozen_inputs_and_revisions_exclude_test_and_do_not_mutate_source(tmp_path):
    source,root,record=frozen(tmp_path);before=digests(source)
    assert {r['split'] for r in record['initial']}=={'train','val'}
    assert not list(root.rglob('*test*.png')) and record['test_image_count']==1
    path,revision=data.active_revision(root)
    assert revision['revision_index']==0 and len(revision['train'])==1
    assert batch.verify_dataset(path)==dict(train=1,val=1,test=0)
    assert data.prepare(source,root,dict(enabled=True),recipe=config(),workspace=tmp_path/'workspace',
                        run_id='test_dynamic',checkpoint_sha256='1'*64)==record
    assert digests(source)==before


def test_val_change_is_a_consistency_error(tmp_path):
    source,root,record=frozen(tmp_path)
    row=next(r for r in record['initial'] if r['split']=='val')
    (root/row['label_path']).write_text('0 .5 .5 .1 .1\n')
    with pytest.raises(data.ConsistencyError,match='VAL'):data.active_revision(root)


def test_existing_generator_stops_at_accepted_goal_and_native_composition_is_additive(tmp_path):
    source,root,record=frozen(tmp_path);source_before=digests(source)
    cfg=config();cfg['entries'][0]['count']=4
    accepted=[]
    result=batch.generate_batch(root/'batches','Decision1',cfg,progress=lambda row:accepted.append(row) if row['status']=='accepted' else None,
                                stop_when=lambda:len(accepted)>=1)
    generated=Path(result['path']);batch.verify_dataset(generated)
    items=[r for r in batch.read(generated/'metadata_manifest.json')['items'] if not r.get('reference_only')]
    assert len(items)==1 and len(accepted)==1
    previous,original=data.active_revision(root)
    context=dict(decision_key='d1',budget_images=1,reserved_before=record['reserved_number_hashes'])
    result=batch.compose_train(previous,generated,root/'revisions/r000001',reference_context=context)
    new=data.verify_revision(result['path'])
    assert new['train'][:1]==original['train'] and new['val']==original['val']
    assert new['added_images']==1 and len(new['train'])==2
    assert not (Path(result['path'])/'images').exists()  # native list references, no whole-dataset copy
    assert data.active_revision(root)[1]['revision_index']==0  # activation is a separate verified commit
    data.activate(root,result['path']);assert data.active_revision(root)[1]['revision_index']==1
    assert digests(source)==source_before


def test_hashed_reservations_preserve_existing_number_grammar():
    first,_=grammar.plan_numbers({'ordinary':4},55,unique_text=True)
    blocked={grammar.canonical_hash(n.text) for n in first}
    second,_=grammar.plan_numbers({'ordinary':4},55,unique_text=True,reserved_hashes=blocked)
    assert not blocked.intersection(grammar.canonical_hash(n.text) for n in second)
    for number in second:assert grammar.validate(number.text,number.category)==number
