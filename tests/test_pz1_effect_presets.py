"""Named effect quotas must survive the native plan, batch and experiment readers."""
from collections import Counter
import copy
import json
from types import SimpleNamespace
import pytest

from auto_annotation_tool.training import pz1_protocol as protocol
from auto_annotation_tool.training import pz1_unified_plan as unified
from auto_annotation_tool.training import pz1_procedural_plan as proc
from auto_annotation_tool.training import pz1_effect_presets as presets
from auto_annotation_tool.training.plate_scene_profile import current_scene, scene_record
from auto_annotation_tool.training.pz1_material_recipe import effect_counts, materialize
from auto_annotation_tool.synthetic_plates import batch, render
from auto_annotation_tool.gui.synthetic_plate_generator import default_plan_config
from auto_annotation_tool.gui.z4_effect_picker import read_entries
from auto_annotation_tool.gui import z4_image_counts as controls
from test_pz1_procedural_stage3b2a import config


def recipe():
    cfg=config()
    cloudy=scene_record(current_scene(night_strength=.15, randomness_mode='fixed'))
    rain=scene_record(current_scene(air_rain=37, randomness_mode='fixed'))
    cfg.update(effects=cloudy,variants=1,clean_percent=0,effect_presets=[
        dict(name="Wieczór",effects=cloudy,counts=dict(train=2,val=1,test=0)),
        dict(name="Deszcz",effects=rain,counts=dict(train=1,val=0,test=1))])
    return dict(shared=cfg,exceptions={})


@pytest.mark.parametrize('count',[1,2,3,7,17,20])
def test_division_is_exact_across_splits(count):
    capacity=dict(train=10,val=5,test=5)
    result=presets.allocate_free(capacity,[],count)
    assert all(sum(x.values())>0 for x in result)
    assert {r:sum(x[r]for x in result)for r in capacity}==capacity
    assert max(map(lambda x:sum(x.values()),result))-min(map(lambda x:sum(x.values()),result))<=1


def test_manual_allocations_and_no_room_for_another_preset():
    cap=dict(train=10,val=5,test=5)
    assert presets.allocate_free(cap,[dict(train=6,val=3,test=3)],1)==[dict(train=4,val=2,test=2)]
    with pytest.raises(ValueError):
        presets.allocate_free(cap,[dict(train=6,val=3,test=3)],9)
    with pytest.raises(ValueError):
        presets.allocate_free(cap,[],21)


def test_validation_rejects_bad_names_and_mismatched_counts():
    cfg=recipe()
    before=copy.deepcopy(cfg)
    fitted=materialize(cfg,'train',4)
    assert effect_counts(fitted)==(3,4)
    assert len(fitted['effect_presets'])==2
    assert presets.distribution(fitted,'train',4)==presets.distribution(copy.deepcopy(fitted),'train',4)
    assert Counter(presets.distribution(fitted,'train',4))=={0:2,1:1,None:1}
    with pytest.raises(ValueError):
        materialize(cfg,'train',2)
    assert cfg==before
    for name in ('','  ','wieczór '):
        items=copy.deepcopy(cfg['shared']['effect_presets'])
        items[1]['name']=name
        with pytest.raises(ValueError):
            presets.normalize(items)
    for count in (True,-1,1.2,0):
        items=copy.deepcopy(cfg['shared']['effect_presets'])
        items[1]['counts']=dict(train=count)
        with pytest.raises(ValueError):
            presets.normalize(items)


def test_refracting_rain_respects_saved_and_new_plan_policies():
    # Replay an actual hit on the first glyph, without relying on the allocation UUID.
    base=render.render_clean('NEL51F9','ordinary',quality={'supersampling':2})
    rain=current_scene(air_rain=37,randomness_mode='fixed')
    sample=render.with_effects(base,rain,1941908479)
    legacy=render.evaluate_quality(sample)
    assert legacy['status']=='rejected'
    assert 'REFRACTION_UNVERIFIED' in {x['code'] for x in legacy['failures']}
    plan=default_plan_config(SimpleNamespace(campaign_free_mode=True))
    current=render.evaluate_quality(sample,render.qualification_policy_from_record(plan['qualification_policy']))
    assert current['status']=='qualified'
    assert 'REFRACTION_UNVERIFIED' in {x['code'] for x in current['observations']}


def test_native_dataset_persists_assigned_effects_and_plain_slots(tmp_path):
    cfg=recipe()
    # This is a new PZ1 dataset. The shared stage 3B2A helper models archived plans.
    defaults=default_plan_config(SimpleNamespace(campaign_free_mode=True))
    cfg['shared']['qualification_policy']=defaults['qualification_policy']
    bound=protocol.synthetic_binding(cfg['shared']['context'])
    jobs={r:materialize(cfg,r,n) for r,n in [('train',4),('val',2),('test',2)]}
    plan=unified.create_plan(proc.create_plan(jobs['train'],bound),bound,{},protocol=protocol.SYNTHETIC,
        evaluation=dict(val=jobs['val'],test=jobs['test']), material_recipe=cfg)
    assert unified.validate_plan(plan)==plan
    target=tmp_path/'out'
    proc.execute_plan(None,plan,tmp_path/'parts',target,workspace=tmp_path/'workspace')
    report=protocol.read_experiment(target)
    assert [report['population_stats'][r]['effect_variants']for r in protocol.ROLES]==[3,1,1]
    result=json.loads((target/'metadata_manifest.json').read_text('utf8'))
    images=[r for r in result['items'] if not r.get('reference_only')]
    assert len(images)==8
    groups=Counter((r['split'],(r.get('effect_preset') or {}).get('name')) for r in images)
    assert groups=={('train', 'Wieczór'):2, ('train','Deszcz'):1, ('train',None):1,
                    ('val','Wieczór'):1, ('val',None):1,('test','Deszcz'):1,('test',None):1}
    for r in images:
        item=r.get('effect_preset')
        if not item:
            assert r['variant_index']==0
            continue
        assert r['variant_index']==1
        fx=next(x for x in cfg['shared']['effect_presets']if x['name']==item['name'])
        assert item['profile_sha256']==batch.canonical_hash(fx['effects'])
        assert jobs[r['split']]['effect_presets'][item['index']]['name']==item['name']
        assert r['synthetic_reference']['sampled_effects_base']==f"procedural_manifest.config.effect_presets[{item['index']}].effects"
        assert bool(r['synthetic_reference']['scene'].get('air'))==(item['name']=='Deszcz')
    entries=read_entries(target/protocol.EXPERIMENT_FILE,'train')
    assert [x.name for x in entries]==['Wieczór','Deszcz']
    assert [x.profile.air_rain for x in entries]==[0,37]


def test_frozen_eval_does_not_accept_growing_val_or_test():
    state=dict(protocol=protocol.SYNTHETIC,phase='extend',evaluation={'reuse_from':'saved'},material_recipe=recipe())
    host=SimpleNamespace(_pz1_protocol_state=state)
    before=copy.deepcopy(state)
    with pytest.raises(ValueError):
        controls.accept_recipe(host,recipe()['shared'],None,requested_counts={'train':5,'val':4})
    assert state==before
