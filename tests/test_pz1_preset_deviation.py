"""Compact per-preset deviation editor and the sampler used by real MZ images."""
import random
from dataclasses import replace

import pytest

from auto_annotation_tool.gui.z4_preset_deviation import (
    active_parameters, deviation_parameters, base_modified, chance_specs, endpoints, adjust_probability, probability)
from auto_annotation_tool.gui.z4_pz1_copy import EFFECTS
from auto_annotation_tool.training.augmentation_ranges import RangeDraft, native_profile_bounds
from auto_annotation_tool.training.dataset_augmentation import (
    _jitter_augmentation_profile, augmentation_profile_from_mapping)
from auto_annotation_tool.training.plate_scene_profile import current_scene,scene_record
from test_pz1_effect_delivery import editor,pump


def active(profile):
    return {s.key:s for s in active_parameters(profile,(256,64))}


def sample(profile, seed):
    return _jitter_augmentation_profile(profile,random.Random(seed),source_size=(256,64))


def test_plate_seal_default_in_dataset_draft_preserves_replay_and_explicit_off(tmp_path):
    from auto_annotation_tool.gui.z4_effect_picker import read_entries
    from auto_annotation_tool.training.dataset_augmentation import save_augmentation_preset
    from auto_annotation_tool.training.plate_scene_profile import SURFACE_V8
    from auto_annotation_tool.training.pz1_effect_sets import clean_profile

    p=current_scene(randomness_mode='fixed')
    assert p.plate_seal and not clean_profile()['effects'].get('plate_seal')
    off=replace(p,plate_seal=False)
    old=replace(off,scene_version=SURFACE_V8,lamp1_housing='legacy',lamp2_housing='legacy',dent_peeling=False)
    assert 'plate_seal' not in scene_record(old)
    for name,profile,expected in [('v8',old,True),('on',p,True),('off',off,False)]:
        path=save_augmentation_preset(profile,name,destination=tmp_path/(name+'.json'))
        before=path.read_bytes()
        entry,=read_entries(path,'train')
        assert entry.profile.plate_seal is expected
        assert path.read_bytes()==before
        assert augmentation_profile_from_mapping(scene_record(profile)).plate_seal is profile.plate_seal


def test_plate_seal_switch_search_probability_and_row_recycling(editor):
    dialog,draft=editor
    draft['open_picker']=True
    dialog._choose_created_effects()
    table=dialog._effect_picker
    pump(table)
    bar=table.deviation
    row,other=table.rows.values()
    before=other.profile
    initial=row.profile
    for text in ('nakle','NAKLEJKA HOMOLOGACYJNA','nalepka','hologram','legalizacyjna'):
        bar.query.set(text)
        assert list(bar.lines)==['plate_seal']
    line=bar.lines['plate_seal']
    assert line.toggle.instate(['selected']) and not line.inputs['amount'].winfo_manager()
    assert line.spec.group=='material' and not line.modified
    line.toggle.invoke()
    assert line.modified and not row.profile.plate_seal and not sample(row.profile,3).plate_seal
    assert row.profile.randomness_mode==initial.randomness_mode
    bar.tabs['probability'].invoke()
    assert bar.lines['plate_seal'].delta==0
    bar.lines['plate_seal'].set_delta(35)
    restored=augmentation_profile_from_mapping(scene_record(row.profile))
    assert {sample(restored,i).plate_seal for i in range(32)}=={False,True}
    bar.tabs['deviation'].invoke()
    switch=bar.lines['plate_seal'].toggle
    assert switch.instate(['selected'])
    switch.invoke()
    assert not any(sample(row.profile,i).plate_seal for i in range(16))
    switch.invoke()
    assert row.profile==restored
    bar.query.set('liczba wgnieceń')
    assert bar.lines['dent_count'].inputs['amount'].winfo_manager()=='grid'
    assert not switch.winfo_manager()
    bar.query.set('nakle')
    bar.tabs['probability'].invoke()
    assert bar.lines['plate_seal'].delta==35
    assert other.profile==before and not table.checked()


def test_deviations_include_default_zero_and_dependent_values_without_enabling_them():
    p=current_scene(randomness_mode='fixed')
    before=scene_record(p)
    specs={s.key:s for s in deviation_parameters(p,(256,64))}
    assert {'camera_snow','strap_x','lamp1_power','air_rain','motion_direction','air_phase',
            'geometry_translate_x','saturation_limit','dent_count'} <= specs.keys()
    assert not any(base_modified(p,s) for s in specs.values())
    assert not active(p)  # Opening a clean editor still does not create a preset.
    draft=RangeDraft(p)
    assert draft.render_profile()==p and scene_record(p)==before
    draft.set(specs['lamp1_power'],True,20)
    assert not sample(draft.render_profile(),9).lamp1_enabled
    assert not base_modified(draft.render_profile(),specs['lamp1_power'])
    assert base_modified(replace(p,lamp1_power=20),specs['lamp1_power'])


@pytest.mark.parametrize('key,delta',[
    ('scratches',20),('geometry_translate_x',.2),('strap_count',2),('noise_strength',.04)])
def test_deviation_from_zero_roundtrips_and_reaches_real_sampler(key,delta):
    p=current_scene(randomness_mode='fixed')
    assert getattr(p,key)==0
    spec=next(s for s in deviation_parameters(p) if s.key==key)
    draft=RangeDraft(p)
    draft.set(spec,True,delta,bounded=True)
    restored=augmentation_profile_from_mapping(scene_record(draft.render_profile()),target='char')
    values=[getattr(sample(restored,seed),key) for seed in range(80)]
    low,high=endpoints(spec,0,delta)
    assert all(low<=value<=high for value in values)
    assert len(set(values))>1 and any(value>0 for value in values)
    if spec.minimum<0:assert any(value<0 for value in values)
    if spec.integer:assert all(isinstance(value,int) for value in values)
    assert getattr(restored,key)==0 and getattr(p,key)==0
    assert values==[getattr(sample(restored,seed),key) for seed in range(80)]


def test_probability_from_zero_range_preserves_zero_base_and_explicit_off():
    p=current_scene(randomness_mode='fixed')
    spec=next(s for s in deviation_parameters(p) if s.key=='scratches')
    draft=RangeDraft(p)
    assert probability(draft,spec)==0
    draft.set(spec,True,20)
    assert probability(draft,spec)==100
    adjust_probability(draft,spec,30)
    assert draft.profile.scratches==0 and draft.overrides['scratches']['delta']==20
    values=[sample(draft.render_profile(),seed).scratches for seed in range(80)]
    assert 0<sum(v>0 for v in values)<len(values)
    adjust_probability(draft,spec,0)
    assert all(sample(draft.render_profile(),seed).scratches==0 for seed in range(20))
    assert 'scratches' in {s.key for s in deviation_parameters(draft.render_profile())}
    adjust_probability(draft,spec,100)
    assert draft.profile.scratches==0
    assert any(sample(draft.render_profile(),seed).scratches>0 for seed in range(20))


def test_mt_zero_ranges_keep_windshield_switch_and_shape_meaningful():
    from auto_annotation_tool.training.mt_scene_profile import FrameProfile,optics
    p=FrameProfile(randomness_mode='fixed')
    specs={s.key:s for s in deviation_parameters(p)}
    assert {'mt_air_rain','mt_camera_drops','mt_glass_tilt','mt_prism'} <= specs.keys()
    assert not any(base_modified(p,s) for s in specs.values())
    assert not any(s.group=='glass' for s in deviation_parameters(replace(p,mt_glass_enabled=False)))
    assert 'mt_glass_tilt' not in {s.key for s in deviation_parameters(replace(p,mt_glass_shape='flat'))}
    draft=RangeDraft(p)
    draft.set(specs['mt_camera_drops'],True,40)
    values=[sample(draft.render_profile(),seed) for seed in range(20)]
    assert any(v.mt_camera_drops>0 for v in values)
    assert all(optics(replace(v,mt_glass_enabled=False)).camera_drops==0 for v in values)


def test_active_controls_distinguish_zero_position_and_neutral_effects():
    p=current_scene(randomness_mode='fixed')
    assert not active(p)
    rain=replace(p,air_rain=57,dirt_flow_air_angle=0.)
    assert {'motion_ms','air_rain','air_scatter','dirt_flow_air_angle'} <= set(active(rain))
    assert not {'air_direction','air_phase','camera_snow','strap_x','lamp1_power'} & set(active(rain))
    assert 'dirt_flow_air_angle' not in active(replace(rain,dirt_flow_wind_strength=0))
    assert 'motion_direction' in active(replace(p,motion_kmh=30))
    s=active(rain)['air_rain']
    assert endpoints(s,57.,53.)==(4.,100.)
    assert endpoints(s,57.,70.)==(0.,100.)
    assert endpoints(s,57.,40.)==(17.,97.)


def test_limited_wind_stops_at_boundary_without_changing_old_circular_profiles():
    p=current_scene(randomness_mode='fixed',air_rain=7,dirt_flow_air_angle=173.)
    spec=active(p)['dirt_flow_air_angle']
    cfg=RangeDraft(p)
    cfg.set(spec,True,48,bounded=True)
    typed=augmentation_profile_from_mapping(scene_record(cfg.render_profile()),target='char')
    assert native_profile_bounds(typed)[spec.key]==(125.,180.)
    assert all(125<=sample(typed,i).dirt_flow_air_angle<=180 for i in range(32))
    cfg.set(spec,True,48)
    assert native_profile_bounds(cfg.render_profile())[spec.key]==(-180.,180.)


@pytest.mark.parametrize('key,amount',[
    ('lamp1_enabled',True),('lamp2_enabled',True),('strap_count',1),
    ('traffic_headlight_2_strength',.65),('traffic_headlight_3_strength',.65),
    ('lens_flare',25.),('scratches',25.),('dent_mm',2.),('bend_mm',6.),('fold_mm',3.),
    ('camera_snow',25.),('air_dust',25.),('air_rain',25.)])
def test_disabled_presets_can_turn_on_and_off_even_without_prior_range(key,amount):
    p=current_scene(randomness_mode='fixed')
    draft=RangeDraft(p)
    spec=next(s for s in chance_specs(p) if s.key==key)
    assert probability(draft,spec)==0.
    adjust_probability(draft,spec,100)
    q=augmentation_profile_from_mapping(scene_record(draft.render_profile()),target='char')
    assert getattr(sample(q,19),key)==amount
    assert probability(RangeDraft(q),spec)==100
    adjust_probability(draft,spec,0)
    assert not getattr(sample(draft.render_profile(),19),key)
    assert not getattr(p,key)


def test_independent_activation_preserves_existing_base_and_range():
    p=current_scene(randomness_mode='fixed',strap_count=2,wear=90.)
    draft=RangeDraft(p)
    s={s.key:s for s in chance_specs(p)}
    adjust_probability(draft,s['strap_count'],100)
    adjust_probability(draft,s['wear'],30)
    draft.set(s['wear'],True,22.)
    generated=[sample(draft.render_profile(),i)for i in range(30)]
    assert all(x.strap_count==2 for x in generated)
    assert all(x.wear==0 or 68<=x.wear<=100 for x in generated)
    assert 0<sum(bool(x.wear)for x in generated)<len(generated)
    assert draft.render_profile().wear==90
    assert sample(draft.render_profile(),0)==generated[0]


def test_wheel_is_opt_in_row_scoped_and_invalidates_only_one_thumbnail(editor):
    dialog,draft=editor
    assert EFFECTS['E03.open'] not in [w.cget("text") for w in dialog.profile_bar.winfo_children() if 'text' in w.keys()]
    dialog._choose_created_effects()
    table=dialog._effect_picker
    table.window.update()
    pump(table)
    table.check_all.invoke()
    first,second=table.checked()
    previous=second.image
    selected=table._values(first)
    first.tool.invoke()
    table.window.after(320,table.window.quit)
    table.window.mainloop()
    bar=table.deviation
    table.window.focus_force()
    table.window.update()
    bar.tabs['probability'].invoke()
    bar.select_parameter('lens_flare')
    table.window.update()
    first.tool.event_generate('<MouseWheel>',delta=60)
    assert bar.active.delta==0
    first.tool.event_generate('<MouseWheel>',delta=60)
    assert bar.active.delta==1 and bar.active.base==25
    assert table.window.focus_get() is bar.active.canvas
    bar.active.canvas.event_generate('<MouseWheel>',delta=29*120)
    assert bar.active.delta==30 and first.result is None
    assert second.image is previous and second.result and second.profile.lens_flare==0
    bar.tabs['deviation'].invoke()
    table.window.update()
    assert bar.active.spec.key=='lens_flare'
    bar.active.canvas.event_generate('<MouseWheel>',delta=40*120)
    assert bar.active.limits==(0.,65.)
    assert not table.valid and table._values(first)==selected
    bar.hide()
    first.tool.event_generate('<MouseWheel>',delta=-120)
    assert bar.active.delta==40
    table.window.after(260,table.window.quit)
    table.window.mainloop()
    pump(table)
    assert table.valid and second.image is previous
    dialog.apply_button.invoke()
    changes=draft['effect_presets'][0]['effects']['manual_randomness']['overrides']['lens_flare']
    assert changes['probability']==30 and changes['delta']==40


def test_cancel_before_debounce_never_applies(editor):
    dialog,draft=editor
    dialog._choose_created_effects()
    table=dialog._effect_picker
    table.window.update()
    first=next(iter(table.rows.values()))
    first.tool.invoke()
    table.deviation.nudge(2)
    assert table.delayed
    dialog._cancel()
    assert 'effect_presets' not in draft
