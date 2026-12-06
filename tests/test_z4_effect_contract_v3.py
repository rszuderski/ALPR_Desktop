from dataclasses import asdict,replace
from pathlib import Path
import json, random
import numpy as np
import pytest
from auto_annotation_tool.training import dataset_augmentation as a
from auto_annotation_tool.training.augmentation_ranges import (
    RangeDraft,SPEC_BY_KEY,public_specs,TYPED_RANGE_SCHEMA,native_profile_bounds,
)


def recipe(**kw):
    return a.AugmentationProfile(task_target='char',night_strength=.6,night_light_strength=.4,
        rain_strength=.4,water_film_strength=.3,dirt_flow_points=12,**kw).normalized()


@pytest.mark.parametrize('mode',['fixed','soft','realistic','wide','manual'])
def test_open_draft_preserves_actual_sampler_and_recipe(mode):
    p=recipe(randomness_mode=mode)
    draft=RangeDraft(p)
    assert asdict(draft.render_profile())==asdict(p)
    for seed in range(8):
        assert a._jitter_augmentation_profile(p,random.Random(seed))==a._jitter_augmentation_profile(draft.render_profile(),random.Random(seed))


@pytest.mark.parametrize('mode',['soft','realistic','wide'])
def test_reported_native_bounds_contain_real_draws(mode):
    p=recipe(randomness_mode=mode)
    bounds=native_profile_bounds(p)
    for seed in range(80):
        sample=a._jitter_augmentation_profile(p,random.Random(seed))
        for field,(lo,hi) in bounds.items():
            assert lo-1e-8<=float(getattr(sample,field))<=hi+1e-8,(mode,field,lo,hi,getattr(sample,field))


@pytest.mark.parametrize('probability',[0,37,100])
def test_night_probability_is_per_sample_and_keeps_other_parameters(probability):
    p=recipe(randomness_mode='realistic')
    draft=RangeDraft(p);draft.set_probability(SPEC_BY_KEY['night_strength'],probability)
    counts=0
    for seed in range(120):
        sample=a._jitter_augmentation_profile(draft.render_profile(),random.Random(seed))
        before=a._jitter_augmentation_profile(p,random.Random(seed))
        counts+=sample.night_strength>0
        assert sample.night_strength in (0,before.night_strength)
        for field in ('rain_strength','night_light_strength','dirt_flow_points'):
            assert getattr(sample,field)==getattr(before,field)
        assert sample==a._jitter_augmentation_profile(draft.render_profile(),random.Random(seed))
    assert counts==0 if probability==0 else counts==120 if probability==100 else 0<counts<120


def test_types_steps_enum_rgb_and_parent_is_not_implicitly_enabled():
    p=a.AugmentationProfile(task_target='char',randomness_mode='fixed',rain_strength=0,
        traffic_headlight_count=1,traffic_headlight_strength=.4,traffic_headlight_1_r=.5,
        traffic_headlight_1_g=.5,traffic_headlight_1_b=.5)
    draft=RangeDraft(p)
    draft.set(SPEC_BY_KEY['rain_edge_mist_radius'],True,.2)
    draft.set(SPEC_BY_KEY['traffic_headlight_1_r'],True,.2)
    draft.set(SPEC_BY_KEY['relief_bounce_depth'],True,2)
    draft.set_probability(SPEC_BY_KEY['dirt_flow_stop_on_dark_contour'],37)
    draft.set_choices(SPEC_BY_KEY['relief_profile_preset'],['flat','worn'])
    seen=set()
    for seed in range(40):
        sample=a._jitter_augmentation_profile(draft.render_profile(),random.Random(seed))
        assert sample.rain_strength==0
        assert .3<=sample.traffic_headlight_1_r<=.7
        assert sample.traffic_headlight_1_r*100==pytest.approx(round(sample.traffic_headlight_1_r*100))
        assert isinstance(sample.relief_bounce_depth,int)
        assert isinstance(sample.dirt_flow_stop_on_dark_contour,bool)
        seen.add(sample.relief_profile_preset)
    assert seen=={'flat','worn'}


def test_custom_margin_version_preserves_archives_and_new_auto_independence(monkeypatch):
    monkeypatch.setattr(a,'_check_mz_work_area_memory',lambda *args:None)
    p=a.AugmentationProfile(task_target='char',mz_work_area_mode='custom',mz_work_area_margin_px=40,
        mz_work_area_width=256,mz_work_area_height=128)
    geometry=a._mz_work_geometry(p,256,64,42,[])
    assert a._resolve_mz_work_area(p,(256,64),[geometry])['margin_px']==0
    old=asdict(p);old.pop('mz_work_area_policy')
    restored=a.augmentation_profile_from_mapping(old)
    assert restored.mz_work_area_policy=='all_modes_margin_v1'
    with pytest.raises(a.GeometryPreparationError):a._resolve_mz_work_area(restored,(256,64),[geometry])
    assert a._resolve_mz_work_area(replace(p,mz_work_area_mode='auto'),(256,64),[geometry])['margin_px']==40


def test_area_failure_fit_keeps_larger_axis_and_does_not_change_effects():
    p=recipe(randomness_mode='realistic',mz_work_area_mode='custom',geometry_scale=1.30,
             mz_work_area_width=256,mz_work_area_height=128)
    geometry=a._mz_work_geometry(p,256,64,42,[])
    with pytest.raises(a.GeometryPreparationError) as error:a._resolve_mz_work_area(p,(256,64),[geometry])
    detail=a.geometry_failure_details(error.value,p,(256,64),[],42)
    assert detail['fitted_size']==[338,128]
    assert detail['actions']==['fit','auto']
    q=replace(p,mz_work_area_width=detail['fitted_size'][0],mz_work_area_height=detail['fitted_size'][1])
    assert a._resolve_mz_work_area(q,(256,64),[geometry])['output_size']==[338,128]
    assert q.night_strength==p.night_strength and q.geometry_scale==p.geometry_scale


def test_bad_source_and_memory_do_not_offer_fit(monkeypatch):
    p=recipe();obj=a.YoloObject(0,[1.0,.5,.5,.3],[])
    detail=a.geometry_failure_details(ValueError('outside'),p,(256,64),[obj],42)
    assert detail['code']=='SOURCE_ANNOTATION_INVALID' and not detail['actions']
    detail=a.geometry_failure_details(MemoryError('allocation'),p,(256,64),[],42)
    assert detail['code']=='RESOURCE_LIMIT' and not detail['actions']


def test_custom_fit_does_not_depend_on_remembered_auto_margin():
    p=recipe(mz_work_area_mode='custom',mz_work_area_width=256,mz_work_area_height=128,
             geometry_scale=1.3,mz_work_area_margin_px=1000)
    geometry=a._mz_work_geometry(p,256,64,42,[])
    with pytest.raises(a.GeometryPreparationError) as error:a._resolve_mz_work_area(p,(256,64),[geometry])
    detail=a.geometry_failure_details(error.value,p,(256,64),[],42)
    assert detail['actions']==['fit'] and detail['fitted_size']==[338,128]


def test_public_control_limits_bindings_and_base_values_native_tk():
    import tkinter as tk
    from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
    root=tk.Tk();root.withdraw()
    try:
        for target in ('plate','char'):
            dialog=Step4AugmentationModal(root,target=target,profile=a.AugmentationProfile(task_target=target),sample_images=[])
            dialog._preview_refresh_suspended=True
            variables={str(variable):key for key,variable in dialog._profile_var_bindings()}
            specs={f:s for s in public_specs(target) for f in s.fields}
            seen=set()
            for group,_ in dialog._domain_toolboxes():
                for field in dialog._toolbox_fields(group):
                    refs=[field.get(k) for k in ('var','min_var','max_var') if field.get(k) is not None]
                    for var in refs:
                        if var is dialog.rain_edge_debug_var or var is dialog.geometry_annotations_var:continue
                        assert str(var) in variables,('UNBOUND_CONTROL',target,field.get('label'))
                        key=variables[str(var)];assert key in specs,('UNCLASSIFIED',target,key)
                        spec=specs[key];seen.add(key)
                        for k,expected in [('from',spec.minimum),('to',spec.maximum),('step',spec.step)]:
                            if k in field:assert float(field[k])==pytest.approx(expected),(key,k,field[k],expected)
                        value=getattr(dialog._profile_from_vars(),key)
                        assert value==pytest.approx(float(var.get())) if spec.kind=='number' else value==var.get()
                        if field.get('choices'):
                            assert {value for value,label in field['choices']}==set(spec.choices)
            assert seen
            dialog._cancel()
    finally:root.destroy()


def test_advanced_headlight_controls_are_in_shared_registry_native_tk(monkeypatch):
    import tkinter as tk
    from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal as Modal
    root=tk.Tk();root.withdraw()
    try:
        for target in ('plate','char'):
            dialog=Modal(root,target=target,profile=a.AugmentationProfile(task_target=target),sample_images=[])
            dialog._preview_refresh_suspended=True
            variables={str(variable):key for key,variable in dialog._profile_var_bindings()}
            specs={f:s for s in public_specs(target,dialog._scene_plate_size()) for f in s.fields}
            seen=set()
            def check(var,lo,hi,step):
                key=variables[str(var)];assert key in specs,('UNCLASSIFIED',target,key)
                spec=specs[key];seen.add(key)
                assert (lo,hi,step)==pytest.approx((spec.minimum,spec.maximum,spec.step)),key
                assert float(var.get())==pytest.approx(getattr(dialog._profile_from_vars(),key)),key
            def scalar(parent,row,label,var,lo,hi,step,*args,**kwargs):check(var,lo,hi,step)
            def xyz(parent,row,label,variables,ranges,step):
                for var,(lo,hi) in zip(variables,ranges):check(var,lo,hi,step)
            def xy(parent,row,label,variables,ranges,step,fixed_z):
                xyz(parent,row,label,variables[:2],ranges,step)
                assert fixed_z==0 and float(variables[2].get())==0
            with monkeypatch.context() as scoped:
                for method in ('_add_inspector_slider','_add_inspector_color_slider'):scoped.setattr(dialog,method,scalar)
                scoped.setattr(dialog,'_add_inspector_xyz',xyz)
                scoped.setattr(dialog,'_add_inspector_xy_fixed_z',xy)
                for index in (1,2,3):
                    dialog._active_headlight_index=index
                    # The normal selector sets the real inspector state.
                    dialog._select_headlight_for_inspector(index)
            lights={key for key in seen if key.startswith('traffic_headlight')}
            assert len(lights)==33,(target,len(lights))
            dialog._cancel()
    finally:root.destroy()


def test_one_root_resource_scheduler_and_no_cuda_import(monkeypatch):
    import tkinter as tk,time
    from auto_annotation_tool.training import resource_monitor as m
    root=tk.Tk();root.withdraw()
    called=[]
    monkeypatch.setattr(m,'sample_system_gpu_memory',lambda:dict(available=False,reason='test unavailable'))
    monkeypatch.setattr(m,'get_torch_module',lambda:(_ for _ in ()).throw(AssertionError('CUDA import')))
    sampler=m.desktop_resource_sampler(root)
    try:
        for _ in range(3):
            window=tk.Toplevel(root)
            assert m.desktop_resource_sampler(window) is sampler
            sampler.subscribe(window,lambda snapshot:called.append(snapshot.get('sample_id')))
            window.destroy()
        assert len(sampler.listeners)==0
        assert sampler.after_id in root.tk.call('after','info')
        assert sampler.tick_count==1
    finally:root.destroy()
    assert sampler.closed and sampler.after_id is None


def test_resource_units_and_missing_values():
    from auto_annotation_tool.training.resource_monitor import format_desktop_resources
    text=format_desktop_resources(dict(ram_used_mib=7500,ram_total_mib=8000,ram_available_mib=500,ram_percent=94,
        gpu=dict(available=False,reason='Brak sterownika')))
    assert 'dostępne 500 MiB' in text and 'N/D: Brak sterownika' in text


def test_relief_symmetric_handle_limits_agree_with_native_validator():
    curve=list(a.DEFAULT_RELIEF_PROFILE_CURVE)
    for index in (1,2,3,4):
        lo,hi=a.relief_profile_handle_bounds(curve,index)
        for x in (lo,(lo+hi)/2,hi):
            proposed=list(curve);y=proposed[index][1]
            proposed[index]=(x,y);proposed[9-index]=(1-x,y)
            assert np.allclose(a.normalize_relief_profile_curve(proposed),proposed,rtol=0,atol=1e-12)
    assert a.relief_profile_handle_bounds(curve,4)[1]==.497


def test_gpu_is_sampled_less_often_in_same_worker(monkeypatch):
    import queue
    from auto_annotation_tool.training import resource_monitor as m
    calls=[]
    monkeypatch.setattr(m,'sample_system_gpu_memory',lambda:(calls.append(1) or dict(available=False,reason='test')))
    sampler=m.DesktopResourceSampler.__new__(m.DesktopResourceSampler)
    sampler._gpu_cache={};sampler._gpu_sampled_at=0.;sampler.gpu_interval_seconds=15.
    sampler.closed=False;sampler.samples=queue.Queue(maxsize=1)
    for _ in range(10):sampler._sample();sampler.samples.get_nowait()
    assert len(calls)==1
    sampler._gpu_sampled_at-=16
    sampler._sample();assert len(calls)==2


@pytest.mark.parametrize('key',[s.key for s in public_specs('char') if s.activation])
def test_zero_probability_disables_explicit_parent_including_legacy_flags(key):
    p=recipe(blur_strength=.5,blur_enabled=True,dirt_flow_strength=.5,traffic_headlight_strength=.4)
    draft=RangeDraft(p);draft.set_probability(SPEC_BY_KEY[key],0)
    for seed in range(5):
        sample=a._jitter_augmentation_profile(draft.render_profile(),random.Random(seed))
        assert getattr(sample,key)==0
        if key=='blur_strength':assert not sample.blur_enabled
        if key=='dirt_flow_points':assert sample.dirt_flow_strength==0


def test_target_y_bounds_resolve_for_each_source_height():
    p=recipe(traffic_headlight_strength=.5,traffic_headlight_target_world_y=.2)
    draft=RangeDraft(p,source_size=(256,128))
    draft.set(SPEC_BY_KEY['traffic_headlight_target_world_y'],True,.01)
    for height in (64,128):
        for seed in range(20):
            sample=a._jitter_augmentation_profile(draft.render_profile(),random.Random(seed),source_size=(256,height))
            assert -height/512 <= sample.traffic_headlight_target_world_y <= height/512


def test_random_child_does_not_activate_disabled_film_and_gate_blocks_legacy_lens():
    p=a.AugmentationProfile(task_target='char',randomness_mode='fixed',water_film_strength=0,water_film_lens_strength=0)
    draft=RangeDraft(p);draft.set(SPEC_BY_KEY['water_film_lens_strength'],True,.2)
    nonzero_draws=0
    for seed in range(20):
        decisions={};sample=a._jitter_augmentation_profile(draft.render_profile(),random.Random(seed),receipt=decisions)
        nonzero_draws+=decisions['drawn']['water_film_lens_strength']>0
        assert sample.water_film_lens_strength==0 and a.effective_water_film_strength(sample)==0
    assert nonzero_draws>0
    legacy=replace(p,water_film_lens_strength=.7)
    assert a.effective_water_film_strength(legacy)==pytest.approx(.294)
    draft=RangeDraft(legacy);draft.set_probability(SPEC_BY_KEY['water_film_strength'],0)
    sample=a._jitter_augmentation_profile(draft.render_profile(),random.Random(1))
    assert a.effective_water_film_strength(sample)==0


def test_receipt_distinguishes_draw_from_passed_and_effective_values():
    from auto_annotation_tool.training.augmentation_ranges import sampling_receipt
    p=recipe();draft=RangeDraft(p);draft.set_probability(SPEC_BY_KEY['night_strength'],0)
    decisions={};sample=a._jitter_augmentation_profile(draft.render_profile(),random.Random(4),receipt=decisions)
    proof=sampling_receipt(p,sample,decisions=decisions)['fields']['night_strength']
    assert proof['sampled']['night_strength']>0
    assert proof['passed_to_renderer']['night_strength']==proof['effective']['night_strength']==0
