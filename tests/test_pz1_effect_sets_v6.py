from collections import Counter
from copy import deepcopy
from pathlib import Path
import json

import pytest

from auto_annotation_tool.training import pz1_effect_sets as sets
from auto_annotation_tool.training.plate_scene_profile import current_scene,scene_record
from auto_annotation_tool.training.dataset_augmentation import save_augmentation_preset
from auto_annotation_tool.synthetic_plates import batch
from test_pz1_procedural_stage3b2a import config


def profile(name='Własny',**values):
    return sets.snapshot(scene_record(current_scene(randomness_mode='fixed',**values)),name=name,origin='test:'+name)


def mixture(weights=(4000,3000,2000,1000)):
    return sets.make([dict(profile=profile('W'+str(i),night_strength=.1*i),weight=w) for i,w in enumerate(weights)],seed=713)


def requests(root,configuration,groups):
    sequence=[]
    for group in groups:
        schedule=sets.Schedule(root,configuration)
        for _ in range(group):
            key='image-'+str(len(sequence));item=schedule.begin(key)
            sequence.append(item['index'])
            schedule.trial(0,dict(status='accepted'))
            schedule.commit(key,'accepted',image_sha256=str(len(sequence)).zfill(64))
    return sequence


def test_weighted_schedule_does_not_restart_at_decisions(tmp_path):
    cfg=mixture()
    a=requests(tmp_path/'a',cfg,[1]*10)
    assert a==requests(tmp_path/'b',cfg,[10])==requests(tmp_path/'c',cfg,[3,2,5])
    assert Counter(a)=={0:4,1:3,2:2,3:1}
    assert Counter(requests(tmp_path/'d',mixture((9900,100)),[1]*100))=={0:99,1:1}
    assert requests(tmp_path/'one',mixture((10000,)),[10])==[0]*10


def test_decimal_shares_and_exact_equal_division():
    assert sets.units('33,34')==sets.units('33.34')==3334
    assert sets.equal_weights(3)==[3334,3333,3333]
    for bad in ('0','-1','100.01','NaN','33.333','abc'):
        with pytest.raises(ValueError):sets.units(bad)
    with pytest.raises(ValueError):mixture((4000,5999))
    with pytest.raises(ValueError):sets.make([])


def test_pz1_initial_shares_keep_rare_profiles_and_exact_sum():
    own=profile()
    def imported(counts):
        recipe={'effect_presets':[dict(name=str(i),effects=own['effects'],counts={'train':n}) for i,n in enumerate(counts)]}
        return [r['weight'] for r in sets.from_recipe(recipe)['items']]
    assert imported((4,3,2,1))==[4000,3000,2000,1000]
    assert imported((1,1,1))==[3334,3333,3333]
    assert imported((1_000_000,1,1))==[9998,1,1]
    split=imported((1_000_000,1_000_000,*([1]*20)))
    assert sum(split)==10000 and min(split)==1 and split[0]==split[1]


def test_draft_preserves_manual_weights_and_single_profile_hides_the_split():
    draft=sets.Draft();draft.add(profile('A'));assert draft.collect()['items'][0]['weight']==10000
    draft.add(profile('B'));assert [r['share'] for r in draft.rows]==['50.00','50.00']
    draft.edit_share(0,'60,00');draft.edit_share(1,'30')
    draft.add(profile('C'));assert [r['share'] for r in draft.rows]==['60,00','30','10.00']
    draft.remove(1);assert [r['share'] for r in draft.rows]==['60,00','10.00']
    with pytest.raises(ValueError):draft.collect()
    draft.remove(1);assert draft.collect()['items'][0]['weight']==10000
    for i in range(5):draft.add(profile(str(i)))
    draft.equal();assert sum(r['weight'] for r in draft.collect()['items'])==10000


def test_edit_changes_only_one_revision_and_duplicate_edit_is_transactional():
    original=profile('Własny',night_strength=.1)
    second=profile('Własny',night_strength=.2)
    revised=profile('Własny',night_strength=.3)
    assert original['id']==second['id']==revised['id']
    draft=sets.Draft(sets.make([dict(profile=original,weight=6000),dict(profile=second,weight=4000)]))
    assert draft.replace(original,revised)==0
    assert draft.rows[0]['profile']==revised and draft.rows[1]['profile']==second
    assert [r['share'] for r in draft.rows]==['60.00','40.00']
    before=deepcopy(draft.rows)
    with pytest.raises(ValueError,match='więcej niż raz'):draft.replace(revised,second)
    assert draft.rows==before
    assert sets.validate(draft.collect())['items'][0]['profile']==revised


def test_pending_retry_and_interrupted_commit_restore_exactly_once(tmp_path,monkeypatch):
    cfg=mixture();s=sets.Schedule(tmp_path,cfg)
    pending=s.begin('one');seed=s.effect_seed(0)
    s.trial(0,dict(status='rejected',reason='occluded'))
    restored=sets.Schedule(tmp_path,cfg)
    assert restored.begin('one')['index']==pending['index'] and restored.effect_seed(0)==seed
    assert restored.effect_seed(1)!=seed
    restored.trial(1,dict(status='accepted'))
    # Receipt is durable, the pointer update is interrupted.
    monkeypatch.setattr(restored,'_save',lambda:(_ for _ in ()).throw(InterruptedError()))
    with pytest.raises(InterruptedError):restored.commit('one','accepted',image_sha256='a'*64)
    recovered=sets.Schedule(tmp_path,cfg)
    assert recovered.state['cursor']==1 and recovered.state['pending'] is None
    recovered.commit('one','accepted',image_sha256='a'*64)
    assert recovered.state['cursor']==1
    row=next(r for r in recovered.summary() if r['assignments'])
    assert row['render_attempts']==2 and row['rejected_attempts']==1 and row['accepted']==1


def test_exhaustion_consumes_its_profile_and_never_uses_an_easier_one(tmp_path):
    cfg=mixture();s=sets.Schedule(tmp_path,cfg)
    first=s.begin('one')['index']
    for i in range(cfg['attempt_limit']):
        assert s.begin('one')['index']==first
        s.trial(i,dict(status='rejected',reason='occluded'))
    s.commit('one','exhausted')
    assert s.state['cursor']==1
    row=s.summary()[first]
    assert row['accepted']==0 and row['accepted_share'] is None and row['exhausted']==1


def test_file_changes_and_same_names_do_not_replace_frozen_profiles(tmp_path):
    path=tmp_path/'own.json'
    original=current_scene(randomness_mode='manual',motion_kmh=14,strap_count=1)
    save_augmentation_preset(original,'Własny',destination=path,target='char')
    frozen=sets.load_profile(path)
    cfg=sets.make([dict(profile=frozen,weight=10000)])
    save_augmentation_preset(current_scene(night_strength=.8),'Własny',destination=path,target='char')
    path.unlink()
    assert sets.validate(cfg,resources=True)==cfg
    assert cfg['items'][0]['profile']['effects']['motion_kmh']==14
    assert cfg['items'][0]['profile']['effects']['randomness_mode']=='manual'
    another=sets.snapshot(frozen['payload'],name='Własny',origin='another-file')
    assert another['id']!=frozen['id']
    assert len(sets.make([dict(profile=frozen,weight=5000),dict(profile=another,weight=5000)])['items'])==2


def test_no_silent_fields_versions_resources_or_dataset_job_settings():
    raw=scene_record(current_scene(extra_count=777,sample_size=17,train_composition='mixed'))
    p=sets.snapshot(raw)
    assert p['payload']['extra_count']==777 and p['effects']['extra_count']!=777
    assert p['effects']['sample_size']!=17
    with pytest.raises(ValueError,match='pola'):sets.snapshot(dict(raw,unknown_effect=1))
    with pytest.raises(ValueError,match='wersja'):sets.snapshot(dict(schema='augmentation_preset_v999',profile=raw))
    bad=deepcopy(p);bad['resources']['absent.json']='a'*64;bad=sets.seal(bad)
    with pytest.raises(ValueError,match='zasob'):sets.validate(sets.make([dict(profile=bad,weight=10000)]),resources=True)


@pytest.mark.parametrize('clean',[False,True])
def test_native_batch_uses_one_complete_profile_and_records_actual_execution(tmp_path,clean):
    cfg=config();cfg['entries'][0]['count']=2
    selected=sets.clean_profile() if clean else profile('Noc w ruchu',night_strength=.15,motion_kmh=12,motion_ms=1.)
    effects=sets.make([dict(profile=selected,weight=10000)],seed=73)
    cfg.update(effect_set=effects,clean_percent=0,variants=1)
    scheduler=sets.Schedule(tmp_path/'schedule',effects)
    result=batch.generate_batch(tmp_path/'batches','Native',cfg,effect_schedule=scheduler)
    root=Path(result['path']);batch.verify_dataset(root)
    rows=[r for r in batch.read(root/'metadata_manifest.json')['items'] if not r.get('reference_only')]
    assert rows and scheduler.state['cursor']==2
    for row in rows:
        trace=row['effect_execution']
        assert row['effect_preset']['profile_id']==selected['id']
        assert trace['explicit_no_effects']==clean and trace['raster_changed']!=clean
        assert row['origin']==('SYNTH_GENERATED' if clean else 'AUG_SYNTH')
        assert (root/row['label_path']).is_file()
    before=json.dumps(scheduler.state,sort_keys=True)
    batch.generate_batch(tmp_path/'batches','Native',cfg,effect_schedule=scheduler)
    assert json.dumps(scheduler.state,sort_keys=True)==before


@pytest.mark.parametrize('point',['during_render','after_image_journal'])
def test_native_interruption_resumes_one_profile_without_duplicate_output(tmp_path,monkeypatch,point):
    cfg=config();cfg['entries'][0]['count']=1
    effect=mixture((5000,5000));cfg.update(effect_set=effect,clean_percent=0,variants=1)
    scheduler=sets.Schedule(tmp_path/'schedule',effect)
    original=batch.with_effects;append=batch._append;interrupted=False;seeds=[]
    def render(*args,**kwargs):
        nonlocal interrupted
        seeds.append(args[2])
        if point=='during_render' and not interrupted:
            interrupted=True;raise InterruptedError('Controlled interruption')
        return original(*args,**kwargs)
    def journal(*args,**kwargs):
        nonlocal interrupted
        append(*args,**kwargs)
        if point=='after_image_journal' and not interrupted:
            interrupted=True;raise RuntimeError('Controlled interruption after paired files and journal')
    monkeypatch.setattr(batch,'with_effects',render);monkeypatch.setattr(batch,'_append',journal)
    if point=='during_render':
        assert batch.generate_batch(tmp_path/'batch','Resume',cfg,effect_schedule=scheduler)['state']=='paused'
    else:
        with pytest.raises(RuntimeError,match='Controlled'):batch.generate_batch(tmp_path/'batch','Resume',cfg,effect_schedule=scheduler)
    assert scheduler.state['cursor']==0 and scheduler.state['pending']
    pending=deepcopy(scheduler.state['pending'])
    scheduler=sets.Schedule(tmp_path/'schedule',effect)
    result=batch.generate_batch(tmp_path/'batch','Resume',cfg,effect_schedule=scheduler)
    assert scheduler.state['cursor']==1 and scheduler.state['pending'] is None
    assert scheduler.records()[0]['profile_version']==pending['profile_version']
    if point=='during_render':assert len(seeds)==2 and seeds[0]==seeds[1]
    else:assert len(seeds)==1
    root=Path(result['path']);assert len(list((root/'images/train').glob('*.png')))==1
    assert batch.verify_dataset(root)['train']==1
