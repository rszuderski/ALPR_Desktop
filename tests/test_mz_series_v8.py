from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json,random

import pytest
from test_pz1_procedural_stage3b2a import real_fixture
from auto_annotation_tool.training import mz_series_data as audit,dynamic_mz_data as data
from auto_annotation_tool.synthetic_plates import batch as native


def reference(root):
    root=real_fixture(root);manifest=native.read(root/'metadata_manifest.json')
    manifest['gold_source_contract_sha256']='a'*64
    for i,r in enumerate(manifest['items']):
        r.update(source_file_sha256=str(i)*64,source_group_id='group'+str(i),characters=[dict(character='A')],
                 layout=dict(plate_text_reading_order='A'),ground_truth_text='A',ground_truth_completeness='full',provenance=dict(ground_truth_source='manual_z3'))
    data.save(root/'metadata_manifest.json',manifest);return root,manifest


def check(root):return audit.audit_dataset(root,workspace=root/'private_registry',blocked={},relations={})


def test_real_validation_qualification_and_test_artifacts_stay_closed(tmp_path,monkeypatch):
    root,m=reference(tmp_path/'data');original=audit.sha;opened=[]
    def hash_file(path):
        assert 'test' not in Path(path).parts
        opened.append(str(path));return original(path)
    monkeypatch.setattr(audit,'sha',hash_file)
    result=check(root)
    assert result['qualified_val']==1 and result['readiness']=='REVIEW_REQUIRED'
    assert result['classes'][10]['occurrences']==1 and result['classes'][10]['groups']==1
    assert result['test_artifacts_opened']==0
    assert 'below_approximate_1000_plate_scale' not in result['issues']
    frozen=audit.freeze_population(result,tmp_path/'frozen.json')
    assert len(frozen['items'])==2 and frozen['implementation']['installed_code']
    (root/m['items'][1]['label_path']).write_text('11 0.1 0.3 0.05 0.2\n')
    with pytest.raises(ValueError,match='zmieniły'):audit.freeze_population(result,tmp_path/'invalid.json')


@pytest.mark.parametrize('case,reason',[
    ('derivative','non_original_derivative'),('group','cross_split_group'),
    ('partial','missing_or_partial_transcription'),('label','changed_label_sha256')])
def test_rejects_bad_val_membership_without_fixing_source(tmp_path,case,reason):
    root,m=reference(tmp_path/'data');row=m['items'][1]
    if case=='derivative':row['material_origin']='augmentation'
    if case=='group':row['source_group_id']=m['items'][0]['source_group_id']
    if case=='partial':row['layout']['plate_text_reading_order']='A?'
    if case=='label':(root/row['label_path']).write_text('11 0.1 0.3 0.05 0.2\n')
    data.save(root/'metadata_manifest.json',m);before=native.sha(root/'metadata_manifest.json')
    result=check(root)
    assert result['qualified_val']==0 and result['excluded'][reason]==1+(case=='group')
    assert native.sha(root/'metadata_manifest.json')==before


def test_registry_closure_catches_related_sources_across_split(tmp_path):
    root,m=reference(tmp_path/'data');a,b=(m['items'][i]['source_file_sha256'] for i in (0,1))
    result=audit.audit_dataset(root,workspace=tmp_path,blocked={},relations={a:{b},b:{a}})
    assert result['excluded']['cross_split_group']==2 and result['qualified_val']==0


def test_candidate_class_counts_do_not_invent_independent_groups(tmp_path):
    root,m=reference(tmp_path/'data')
    for r in m['items']:r.pop('source_group_id',None)
    data.save(root/'metadata_manifest.json',m);result=check(root)
    assert result['original_candidates']==2 and result['qualified_val']==0
    row=result['candidate_classes'][10]
    assert row['occurrences']==2 and row['groups']==0 and row['largest_group_share'] is None


def test_neutral_albumentations_none_is_not_empty_and_audit_stops_bad_runtime(tmp_path):
    from ultralytics.data.augment import Albumentations
    from auto_annotation_tool.training.online_augmentation import make_recipe,NEUTRAL,ARG_FIELDS
    from auto_annotation_tool.training.mz_series_state import runtime_audit
    empty=Albumentations(transforms=[]);default=Albumentations(transforms=None)
    assert not empty.transform.transforms
    assert any(t.p>0 for t in default.transform.transforms)
    requested=make_recipe(NEUTRAL,target='char');args={k:requested[k] for k in ARG_FIELDS}
    args.update(fliplr=.5,imgsz=256)
    runtime=SimpleNamespace(args=SimpleNamespace(**args),epoch=-1,dynamic_optimizer_updates=0)
    context=SimpleNamespace(root=tmp_path,run=SimpleNamespace(training_protocol_requested=requested))
    with pytest.raises(ValueError,match='fliplr'):runtime_audit(runtime,context,'created')
    evidence=native.read(next((tmp_path/'runtime_audits').glob('*.json')))
    assert evidence['actual']['fliplr']==.5 and evidence['requested']['fliplr']==0
    assert evidence['optimizer_updates']==0 and evidence['differences']


def test_matched_step_validation_does_not_change_rng_fitness_or_stopper(tmp_path):
    from auto_annotation_tool.training import mz_series_trace as trace
    revision=dict(train=[])
    runtime=SimpleNamespace(dynamic_context=SimpleNamespace(root=tmp_path,series_node=dict(step_targets=[2]),revision=revision),
        dynamic_optimizer_updates=2,dynamic_measurement={'prior':True},best_fitness=.1,fitness=.1,metrics={'prior':1},
        stopper=SimpleNamespace(best_epoch=1),dynamic_batches_seen=4,dynamic_presentations=8,optimizer=SimpleNamespace(param_groups=[dict(lr=.001)]),
        epoch=1,dynamic_epoch_batch=0,train_loader=[1,2],dynamic_gradient_images=set(),args=SimpleNamespace(mosaic=0),_model_train=lambda:None)
    def validation():
        random.random();runtime.best_fitness=.9;runtime.fitness=.9;runtime.metrics={};runtime.stopper.best_epoch=20
        runtime.dynamic_measurement={'epoch':2}
    runtime.validate=validation;before=random.getstate();trace.step(runtime)
    assert random.getstate()==before and runtime.best_fitness==.1 and runtime.fitness==.1
    assert runtime.metrics=={'prior':1} and runtime.stopper.best_epoch==1 and runtime.dynamic_measurement=={'prior':True}
    assert native.read(tmp_path/'measurements/by_step/step_000000002.json')['presentations']==8
    trace.recover(tmp_path,dict(epoch=0,optimizer_updates=1,batches_seen=2))
    assert not (tmp_path/'measurements/by_step/step_000000002.json').exists()
    assert (tmp_path/'usage_recovery/after_epoch_000001/measurements/by_step/step_000000002.json').is_file()


def test_series_comparisons_reject_other_val_and_random_dose_mismatch():
    from auto_annotation_tool.training.mz_staged_policy import graph
    from auto_annotation_tool.training.mz_series_report import comparisons
    plan=dict(first_epoch=1,checkpoint_every=1,comparison_epochs=2,stage_count=1)
    m=dict(epoch=2,optimizer_updates=2,population_sha256='a',decoder_sha256='b',exact_rate=.5,cer=.2)
    nodes={key:dict(measurements={'2':deepcopy(m)},accepted_images=count) for key,count in [('E0',0),('E2_stage_1',1),('E1_batch_1',1)]}
    s=dict(plan=graph(plan),nodes=nodes)
    assert any(r['contrast']=='targeted_vs_random' and r['status']=='measured' for r in comparisons(s))
    nodes['E1_batch_1']['accepted_images']=2
    assert any(r['status']=='dose_mismatch' for r in comparisons(s))
    nodes['E0']['measurements']['2']['population_sha256']='foreign'
    assert any(r['status']=='incompatible_measurements' for r in comparisons(s))


def test_c1_fork_keeps_exact_first_revision_and_does_not_copy_future_or_foreign_anchor(tmp_path):
    """Storage contract with real PZ1 output; checkpoint payload is test-only."""
    import torch
    from test_pz1_procedural_stage3b2a import config
    from auto_annotation_tool.training import mz_series_state as series,dynamic_mz_state as checkpoint
    source=real_fixture(tmp_path/'source');parent=tmp_path/'parent';policy=dict(enabled=True)
    descriptor=dict(series_id='new-series',node_id='first')
    frozen=data.prepare(source,parent,policy,recipe=config(),workspace=tmp_path/'workspace',run_id='parent',checkpoint_sha256='1'*64,series=descriptor)
    initial_path,initial=data.active_revision(parent)
    cfg=config();cfg['entries'][0]['count']=1
    batch=native.generate_batch(parent/'batches','new',cfg)
    revision_path=parent/'revisions/r000001'
    native.compose_train(initial_path,batch['path'],revision_path,reference_context=dict(decision_key='first',budget_images=1,reserved_before=frozen['reserved_number_hashes']))
    data.activate(parent,revision_path);_,revision=data.active_revision(parent)
    measurement=data.sealed(dict(schema='alpr.dynamic_mz_measurement.v1',epoch=20,frozen_sha256=frozen['sha256']))
    data.save(parent/'measurements/epoch_000020.json',measurement)
    payload=dict(schema=checkpoint.SCHEMA,run_id='parent',epoch=19,pending_decision=None,optimizer_updates=30,batches_seen=80,effect_schedule_state=None)
    path=parent/'checkpoints/epoch_000020.pt';path.parent.mkdir();torch.save(payload,path)
    record=data.sealed(dict(schema=series.ANCHOR,series_id='new-series',node_id='first',run_id='parent',epoch=20,
        checkpoint='checkpoints/epoch_000020.pt',checkpoint_sha256=native.sha(path),revision_id='r000001',revision_sha256=revision['sha256'],
        frozen_sha256=frozen['sha256'],measurement='measurements/epoch_000020.json',measurement_sha256=measurement['sha256']))
    data.save(parent/'anchors/epoch_000020.json',record)
    data.save(parent/'measurements/epoch_000030.json',dict(epoch=30))
    data.save(parent/'decisions/later.json',dict(revision_id='r000002',reserved_number_hashes=['f'*64]))
    with pytest.raises(ValueError,match='nowej serii'):series.load_anchor(parent,20,'old-series')
    child=tmp_path/'child';child_frozen=data.prepare(source,child,policy,recipe=config(),workspace=tmp_path/'workspace',run_id='child',checkpoint_sha256='1'*64,
        series=dict(descriptor,node_id='second',parent_checkpoint_sha256=native.sha(path)))
    context=SimpleNamespace(root=child,frozen=child_frozen,run_id='child')
    restored,fork=series.fork_into(context,parent,20)
    assert restored['run_id']=='child' and restored['epoch']==19
    assert context.revision['added_images']==1 and context.revision['train']==revision['train'] and context.revision['val']==revision['val']
    assert 'f'*64 not in fork['reserved_number_hashes']
    assert not (child/'measurements/epoch_000030.json').exists()
    assert fork['inherited_measurements']['epoch_000020.json']==measurement['sha256']
    assert native.sha(path)==record['checkpoint_sha256']
