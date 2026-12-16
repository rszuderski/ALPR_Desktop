"""TRAIN-only roles, hierarchical category allocation and named photo effects."""
from copy import deepcopy
from dataclasses import asdict,replace
import json

import pytest

from auto_annotation_tool.training import pz1_procedural_plan as proc, pz1_protocol as modes
from auto_annotation_tool.training import pz1_unified_plan as pipeline
from auto_annotation_tool.training import pz1_plate_shares as shares
from auto_annotation_tool.training.plate_scene_profile import current_scene,scene_record
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile
from auto_annotation_tool.training.pz1_image_count import group_forecast,fit_image_count
from auto_annotation_tool.synthetic_plates.profiles import combinations
from auto_annotation_tool.gui.z4_crop_presets import sources
from test_pz1_procedural_stage3b2a import config,real_fixture,digests


def test_categories_round_first_and_every_nonempty_local_group_survives():
    plan=shares.from_weights({('car_single','ordinary'):50,('car_single','historic'):15,
                             ('motorcycle','historic'):10,('car_single','individual'):25})
    keys=combinations()
    weights=shares.weights_for(plan,keys)
    assert plan['historic']['share']==2500
    assert plan['historic']['variants']['motorcycle']==4000
    for n in (4,10,40,100,1000):
        counts=group_forecast(weights,n,100,1,shares=plan)
        assert sum(counts)==n and sum(n>0 for n in counts)==4
        if n>=40:
            assert counts[keys.index(('motorcycle','historic'))]==n//10
            assert sum(v for (_,c),v in zip(keys,counts) if c=='historic')==n//4
    with pytest.raises(ValueError):
        group_forecast(weights,3,100,1,shares=plan)
    plan['individual']['variants']['moped']=0
    with pytest.raises(ValueError):group_forecast(weights,40,100,1,shares=plan)


def test_tiny_local_quota_and_stable_roundtrip():
    keys=combinations()
    p=shares.from_weights({k:1 for k in keys})
    p['ordinary']['share']=1
    p['historic']['share']=4999
    p['individual']['share']=5000
    weights=shares.weights_for(p,keys)
    assert min(weights)>0 and sum(weights)==100000
    cfg=config()
    cfg.update(plate_shares=p,entries=[dict(geometry=g,category=c,count=n,prefixes=[])
                                     for (g,c),n in zip(keys,weights)])
    small=fit_image_count(cfg,13)
    assert all(r['count']==1 for r in small['entries'])
    assert fit_image_count(small,100000)==cfg


def crop(value,mode='original'):
    return AugmentationProfile(task_target='char',brightness_limit=value,randomness_mode='fixed',
        sample_size=1,extra_count=3,enabled=True,mz_geometry_on_crop=True,mz_work_area_mode=mode,
        dark_relief_strength=0.,night_light_strength=0.).normalized()


@pytest.mark.parametrize('protocol,originals',[(modes.REAL_MIXED,1),(modes.SYNTHETIC_TRAIN,0)])
def test_both_pools_end_to_end_and_preserve_real_evaluation(tmp_path,protocol,originals):
    src=real_fixture(tmp_path/'original')
    snapshot=digests(src)
    bound=proc.binding(src,config()['context'])
    settings=config()
    # Two procedural plates, one with an assigned preset and one without effects.
    fx=scene_record(current_scene(randomness_mode='fixed',scratches=54.,scratch_age=72.))
    settings.update(effects=fx,variants=1,clean_percent=0,
                    effect_presets=[dict(name='Rdza',effects=fx,counts={'train':1})])
    selected=[dict(name='Jasny',effects=asdict(crop(.18)),counts={'train':1}),
              dict(name='Ciemny',effects=asdict(crop(.035,'auto')),counts={'train':1})]
    plan=pipeline.create_plan(proc.create_plan(settings,bound),bound,crop(.09),
                              protocol=protocol,crop_presets=selected)
    assert pipeline.validate_plan(plan)==plan
    assert [p.name for p in sources(src,True,{})]==['real_0.png']
    out=tmp_path/'out'
    result=proc.execute_plan(src,plan,tmp_path/'parts',out,workspace=tmp_path/'work')
    assert result['counts']['train']==originals+3+2
    assert digests(src)==snapshot
    for part in ('val','test'):
        for data in ('images','labels'):
            assert digests(src/data/part)==digests(out/data/part)
    report=json.loads((out/'pz1_train_composition.json').read_text('utf8'))
    assert report['real']['preset_counts']=={'Jasny':1,'Ciemny':1}
    assert report['real']['current_profile_count']==1
    assert report['counts']['originals_in_train']==originals
    rows=json.loads((out/'_pz1_source_reports/real_augmentation_manifest.json').read_text('utf8'))['generated_files']
    assert len(rows)==3
    assert {(r.get('effect_preset') or {}).get('name'):r['applied_profile']['brightness_limit'] for r in rows}=={
        'Jasny':.18,'Ciemny':.035,None:.09}
    assert all('real_0.png' in r['source_image'] for r in rows)
    assert len(sources(out,True,{}))==originals
    assert modes.verify_real_evaluation(out,workspace=tmp_path/'work')
    wrong=deepcopy(plan)
    wrong['crop_presets'][0]['counts']['train']=3
    with pytest.raises(ValueError):pipeline.validate_plan(wrong)
    for record in (dict(name='A',counts={'val':1},effects=asdict(crop(.1))),
                   dict(name='B',counts={'train':1},effects=fx)):
        with pytest.raises(ValueError):
            pipeline.create_plan(None,bound,crop(.1),protocol=protocol,crop_presets=[record])
