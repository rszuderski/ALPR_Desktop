from copy import deepcopy
from types import SimpleNamespace
import json

import pytest

from auto_annotation_tool.training.dynamic_mz_policy import (
    ALPHABET,SCHEMA,LEGACY_SCHEMA,normalize,selection,decide,decision_sha,verify_decision,measurements,boundaries,ConsistencyError,
)


def rows(values):
    result=[dict(class_id=i,char=c,val_instances=20 if c in values else 0,
        ap50=values[c][0] if c in values else None,ap50_95=values[c][1] if c in values else None,
        measurement='measured' if c in values else 'no_gt') for i,c in enumerate(ALPHABET)]
    return result[11::2]+result[10::-1]+result[12::2]  # non-ID order, still exactly 36 IDs


def choose(values,metric='ap50',threshold=10,unit='pp',budget=2,**extra):
    p=normalize(dict(enabled=True,metric=metric,threshold=threshold,threshold_unit=unit,interval_epochs=1,
        block_images=budget,block_percent=100,total_percent=100))
    args=dict(initial_images=100,current_images=100,added_images=0,reachable=set(ALPHABET),epoch=1,total_epochs=3)
    args.update(extra)
    return decide(p,rows(values),**args)


EXAMPLE={'B':(.70,.60),'Z':(.90,.42),'3':(.82,.58),'4':(.84,.62),'7':(.95,.69)}


def test_metric_switch_uses_actual_ids_and_selected_column_for_goals():
    ap50=choose(EXAMPLE);strict=choose(EXAMPLE,'ap50_95')
    assert ap50['median_score']==.84 and ap50['selection_cutoff']==pytest.approx(.74)
    assert strict['median_score']==.60 and strict['selection_cutoff']==pytest.approx(.50)
    assert ap50['goals']=={'B':2} and strict['goals']=={'Z':2}
    assert choose(EXAMPLE,'ap50_95',threshold=1,budget=10)['goals']=={'Z':9,'3':1}
    assert ap50['policy_sha256']!=strict['policy_sha256']


@pytest.mark.parametrize('metric',['ap50','ap50_95'])
def test_units_boundaries_and_small_numerical_tolerance(metric):
    values={c:(v,v) for c,v in zip('0123456',[.70,.71,.72,.80,.85,.90,.95])}
    assert set(choose(values,metric,budget=100)['goals'])=={'0'}
    assert set(choose(values,metric,unit='percent',budget=100)['goals'])=={'0','1','2'}
    assert choose(values,metric,threshold=7.5)['selection_cutoff']==pytest.approx(.725)
    assert choose({'B':(0.,0.),'Z':(0.,0.),'3':(0.,0.)},metric,unit='percent')['goals']=={}
    assert choose({'B':(0.,0.),'Z':(.05,.05),'3':(.05,.05)},metric)['goals']=={}
    assert choose({'B':(.7000000000000001,)*2,'Z':(.8,.8),'3':(.8,.8)},metric)['goals']=={'B':2}
    assert choose({'B':(.70000001,)*2,'Z':(.8,.8),'3':(.8,.8)},metric)['goals']=={}


def test_legacy_and_invalid_new_policy_are_explicit():
    old=dict(schema=LEGACY_SCHEMA,enabled=True,deficit_pp=0)
    assert selection(old)==('ap50',0.,'pp') and normalize(old)['schema']==LEGACY_SCHEMA
    for changed in ({'metric':'mAP'},{'threshold_unit':'ratio'},{'threshold':0},{'threshold':101},{'threshold':float('nan')},{'schema':'new_unknown'}):
        with pytest.raises(ValueError):normalize(changed)
    assert normalize()['enabled'] is False
    assert boundaries(25,dict(enabled=True,interval_epochs=5))==[5,10,15,20]
    assert boundaries(25,dict(enabled=True,interval_epochs=7))==[7,14,21]
    assert [n for n in boundaries(25,dict(enabled=True,interval_epochs=7)) if n>9]==[14,21]
    assert boundaries(20,dict(enabled=True,interval_epochs=5))==[5,10,15]
    assert boundaries(25,dict(enabled=True,interval_epochs=25))==[]
    assert choose(EXAMPLE,epoch=3)['reason']=='final_epoch'
    assert choose(EXAMPLE,stopping=True)['reason']=='training_stopped'


def test_full_ap_matrix_mean_not_endpoints_and_correct_id_join():
    gt=[0]*36;gt[11]=22;gt[35]=20
    matrix=[[.9]+[.4]*8+[.1],[.7]+[.6]*8+[.1]]
    result=measurements(list(ALPHABET),gt,[35,11],[.9,.7],observed_gt=gt,ap_matrix=matrix)
    assert result[35]['ap50_95']==pytest.approx(.42)
    assert result[11]['ap50_95']==pytest.approx(.56)
    assert result[26]['ap50'] is None and result[26]['ap50_95'] is None
    zero=measurements(list(ALPHABET),gt,[],[],observed_gt=gt,predictions=[0]*36,true_positives=[0]*36)
    assert zero[11]['ap50']==zero[11]['ap50_95']==0.
    with pytest.raises(ConsistencyError):measurements(list(ALPHABET),gt,[35,11],[.9,.7],observed_gt=gt,ap_matrix=[[.9,.1],[.7,.1]])
    missing=rows(EXAMPLE);next(r for r in missing if r['char']=='Z')['ap50_95']=None
    with pytest.raises(ConsistencyError,match='Brak wiarygodnego'):
        decide(dict(enabled=True,metric='ap50_95',interval_epochs=1),missing,
            initial_images=100,current_images=100,added_images=0,reachable=set(ALPHABET),epoch=1,total_epochs=3)


def test_median_precedes_feasibility_and_low_coverage_keeps_measurement():
    result=choose({'B':(.8,.8),'Q':(.95,.95),'Z':(.95,.95)},reachable={'B'})
    assert result['median_score']==.95 and result['goals']=={'B':2}
    data=rows(EXAMPLE);next(r for r in data if r['char']=='Z')['val_instances']=19
    result=decide(dict(enabled=True,metric='ap50_95',interval_epochs=1),data,
        initial_images=100,current_images=100,added_images=0,reachable=set(ALPHABET),epoch=1,total_epochs=3)
    z=next(r for r in result['rows'] if r['char']=='Z')
    assert z['eligibility']=='insufficient_gt' and z['ap50_95']==.42
    assert choose({'B':(.1,.1)})['reason']=='fewer_than_two_classes'


def test_new_selection_fields_are_sealed():
    d=choose(EXAMPLE,'ap50_95');d['decision_sha256']=decision_sha(d);verify_decision(d)
    for key,value in [('metric','ap50'),('median_score',.99),('selection_cutoff',.99)]:
        changed=dict(d);changed[key]=value
        with pytest.raises(ConsistencyError):verify_decision(changed)


@pytest.mark.parametrize('metric,expected',[('ap50','B'),('ap50_95','Z')])
def test_actual_native_pz1_request_uses_selected_metric(tmp_path,monkeypatch,metric,expected):
    from test_pz1_procedural_stage3b2a import real_fixture,config
    from auto_annotation_tool.config import CONFIG
    from auto_annotation_tool.training.dynamic_mz import DynamicRun,REQUEST_SCHEMA
    from auto_annotation_tool.training import dynamic_mz_data as data
    from auto_annotation_tool.synthetic_plates import batch as native
    monkeypatch.setattr(CONFIG,'WORKSPACE_DIR',tmp_path/'workspace')
    source=real_fixture(tmp_path/'source');weight=tmp_path/'identity.pt';weight.write_bytes(b'controlled integration, no model')
    recipe=config();recipe['entries'][0]['prefixes']=[]
    run=SimpleNamespace(id='controlled_'+metric,output_dir=str(tmp_path/'run'),device='cpu',training_target='char',epochs=3,
        current_epoch=1,training_protocol_requested={'seed':42},training_protocol_snapshot={})
    owner=SimpleNamespace(current_run=run,history=SimpleNamespace(update_run=lambda *a,**k:None),should_stop=False,should_pause=False,on_progress=None)
    decision=choose(EXAMPLE,metric,budget=1,initial_images=1,current_images=1)
    context=DynamicRun(owner,source,weight,dict(schema=REQUEST_SCHEMA,policy=decision['policy'],recipe=recipe))
    decision.update(key='controlled_selection',input_revision=context.revision['revision_id'],input_revision_sha256=context.revision['sha256'],
        controlled_metrics_test=True,state='prepared',added_images=0,actual_added_occurrences={},
        summary=dict(reason='targets_selected',epoch=1,train_before=1,train_after=1,added_images=0))
    decision['decision_sha256']=decision_sha(decision);data.save(context._decision_path(decision['key']),decision)
    calls=[];generate=native.generate_batch
    def observe(*args,**kwargs):
        calls.append(deepcopy(args[2]));return generate(*args,**kwargs)
    monkeypatch.setattr(native,'generate_batch',observe)
    context.complete_decision(decision['key'])
    assert len(calls)==1 and calls[0]['targets']=={expected:1}
    assert context.revision['added_images']==1
    record=native.read(context._decision_path(decision['key']))
    assert record['actual_added_occurrences'][expected]>=1
    context.complete_decision(decision['key'])
    assert len(calls)==1
    assert sorted(p.parent.name for p in (context.root/'revisions').glob('*/dynamic_train_manifest.json'))==['r000000','r000001']


def test_worker_rejects_metric_capability_gap_and_preserves_static(tmp_path):
    from test_dynamic_mz_worker import package
    from alpr_worker import dynamic_mz as remote
    _,job,_,_,_=package(tmp_path)
    job['run']['training_protocol_requested']['dynamic_mz']['policy']=normalize(dict(enabled=True,metric='ap50_95',interval_epochs=7,threshold=7.5,threshold_unit='percent'))
    capability=remote.capability();remote.validate_capability(job,dict(features={remote.FEATURE:capability}))
    legacy={k:v for k,v in capability.items() if k!='policies'}
    with pytest.raises(ValueError,match='metryki'):remote.validate_capability(job,dict(features={remote.FEATURE:legacy}))
    remote.validate_capability({}, {})
    job['run']['training_protocol_requested']['dynamic_mz']['policy']=normalize(dict(schema=LEGACY_SCHEMA,enabled=True))
    remote.validate_capability(job,dict(features={remote.FEATURE:legacy}))


def test_history_selected_metric_and_missing_legacy_second_measurement():
    from auto_annotation_tool.training import dynamic_mz_history as history
    d=choose(EXAMPLE,'ap50_95');d.update(state='completed',actual_added_occurrences={'Z':1},after_metrics={'Z':{'ap50':.92,'ap50_95':.49}})
    table={r[0]:r for r in history.rows(d)}
    assert table['Z'][2]=='42.00%' and table['Z'][-1]=='49.00%' and history.headers(d)[2]=='AP50–95'
    assert '90.00%' in history.class_details(d,'Z') and '92.00%' in history.class_details(d,'Z')
    assert 'granica 50.00%' in history.policy_description(d) and '10 p.p.' in history.policy_description(d)
    legacy=choose(EXAMPLE);legacy.update(state='skipped',after_ap50={})
    for r in legacy['rows']:r.pop('ap50_95',None)
    assert 'Brak pomiaru' in history.class_details(legacy,'Z')
