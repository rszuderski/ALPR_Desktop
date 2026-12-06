"""Output-raster contract; authored fixtures are not new research GT."""
import hashlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from auto_annotation_tool.training import dataset_augmentation as a
from test_mz_spatial_geometry import fixture


def profile(**kw):
    return a.AugmentationProfile(task_target='char',randomness_mode='fixed',**kw).normalized()


@pytest.mark.parametrize('height',[64,128])
@pytest.mark.parametrize('mode',['original','auto'])
def test_neutral_source_and_labels_remain_identical(tmp_path,height,mode):
    _,image,objects=fixture(tmp_path/'data',height)
    result=a._render_mz_sample(image,objects,profile(mz_work_area_mode=mode,night_light_strength=0),42)
    assert np.array_equal(image,result['image'])
    assert np.allclose(result['bboxes'],[o.bbox for o in objects])
    assert result['geometry']['output_size']==[256,height]


def test_old_preset_is_original_new_recipe_auto(tmp_path):
    old=tmp_path/'old.json';old.write_text('{"profile":{"task_target":"char","rotation_limit":6}}')
    before=old.read_bytes()
    assert a.load_augmentation_preset(old).mz_work_area_mode=='original'
    assert old.read_bytes()==before
    assert profile().mz_work_area_mode=='auto'
    assert a.augmentation_profile_from_mapping({}).mz_work_area_mode=='auto'


@pytest.mark.parametrize('height',[64,128])
@pytest.mark.parametrize('settings',[
    dict(rotation_limit=6),dict(geometry_scale=1.6),
    dict(geometry_translate_x=-.2,geometry_translate_y=.25),
    dict(geometry_translate_x=.2,geometry_translate_y=-.25),
    dict(rotation_limit=-9,geometry_scale=1.2,perspective_horizontal=.2,perspective_vertical=-.12),
])
def test_auto_envelope_preserves_all_objects_independent_reference(tmp_path,height,settings):
    _,image,objects=fixture(tmp_path/'data',height)
    p=profile(**settings);result=a._render_mz_sample(image,objects,p,123)
    g=result['geometry'];matrix=np.asarray(g['matrix']);ow,oh=g['output_size']
    corners=np.array([[0,0],[256,0],[256,height],[0,height]],np.float64)
    expected=cv2.perspectiveTransform(corners[None],matrix)[0]
    assert np.all(expected>=2-1e-7) and np.all(expected<=[ow-2+1e-7,oh-2+1e-7])
    for obj,row in zip(objects,g['objects']):
        x,y,w,h=np.asarray(obj.bbox)*[256,height,256,height]
        q=np.array([[x-w/2,y-h/2],[x+w/2,y-h/2],[x+w/2,y+h/2],[x-w/2,y+h/2]])
        expected=cv2.perspectiveTransform(q[None],matrix)[0]
        assert np.allclose(row['bbox_xyxy_px'],[*expected.min(0),*expected.max(0)])
    assert len(result['bboxes'])==len(objects)
    if height==64 and settings==dict(rotation_limit=6):
        assert g['work_area']['required_size_without_margin_px']==[262,91]
        assert (ow,oh)==(266,96)  # integer symmetric embedding plus interpolation guard


def test_shared_anchor_preserves_translation_and_scale(tmp_path):
    _,image,objects=fixture(tmp_path/'data',64)
    recipes=[profile(geometry_scale=s,geometry_translate_x=x) for s,x in [(1,-.2),(1,.2),(1.5,0)]]
    gs=[a._mz_work_geometry(p,256,64,7,objects) for p in recipes]
    area=a._resolve_mz_work_area(recipes[0],(256,64),gs,scope='frozen_series')
    results=[a._render_mz_sample(image,objects,p,7,work_area=area) for p in recipes]
    boxes=[np.asarray(r['bboxes'])*[*area['output_size'],*area['output_size']] for r in results]
    assert np.allclose(boxes[1][:,0]-boxes[0][:,0],.4*256)
    assert np.allclose(boxes[2][:,2:],boxes[0][:,2:]*1.5)
    assert len({tuple(r['image'].shape) for r in results})==1


@pytest.mark.parametrize('height',[64,128])
def test_curve_envelope_matches_dense_independent_boundary_and_ink(tmp_path,height):
    _,image,objects=fixture(tmp_path/'data',height)
    p=profile(rotation_limit=9,geometry_scale=1.2,perspective_horizontal=.16,perspective_vertical=-.13,
              plate_reflect_curve_strength=1.7)
    result=a._render_mz_sample(image,objects,p,8);g=result['geometry'];ow,oh=g['output_size']
    # Independent sampling: invert the native remap with cv2-style samples and
    # numpy interpolation, not the analytic extrema implementation under test.
    destx=np.linspace(-256,512,200001);sx,_=a._plate_curve_sample_coordinates(destx,np.zeros_like(destx),256,height,1.7)
    for obj,row in zip(objects,g['objects']):
        x,y,w,h=np.asarray(obj.bbox)*[256,height,256,height]
        xx=np.linspace(x-w/2,x+w/2,12001);dx=np.interp(xx,sx,destx)
        bounds=[]
        for yy in (y-h/2,y+h/2):
            _,y0=a._plate_curve_sample_coordinates(dx,np.zeros_like(dx),256,height,1.7)
            _,y1=a._plate_curve_sample_coordinates(dx,np.ones_like(dx),256,height,1.7)
            curve=np.column_stack((dx,(yy-y0)/(y1-y0)))
            bounds.extend(cv2.perspectiveTransform(curve[None],np.asarray(g['matrix']))[0])
        bounds=np.asarray(bounds)
        assert np.allclose(row['bbox_xyxy_px'],[*bounds.min(0),*bounds.max(0)],atol=2e-5)
        assert 'corners_not_a_complete_curve' in row['boundary_method']
    source_points=np.array([[0,0],[255,63],[128,32]],float)
    assert np.allclose(a._map_mz_geometry_points(a._map_mz_geometry_points(source_points,g),g,inverse=True),source_points,atol=1e-7)
    assert not result['image'][result['debug']['surface_coverage']<=0].any()
    ink=((result['image'][:,:,0]<70)&(result['debug']['surface_coverage']>.999)).astype('uint8')
    count,_,components,_=cv2.connectedComponentsWithStats(ink,8)
    assert count-1==len(objects)
    for x,y,w,h,_ in components[1:]:
        assert any(lo_x<=x+1 and lo_y<=y+1 and hi_x>=x+w-1 and hi_y>=y+h-1
                   for lo_x,lo_y,hi_x,hi_y in [o['bbox_xyxy_px'] for o in g['objects']])


@pytest.mark.parametrize('size',[(256,64),(200,300),(20000,20000)])
def test_custom_too_small_or_excessive_refused_before_effects(tmp_path,monkeypatch,size):
    _,image,objects=fixture(tmp_path/'data',64)
    called=[];monkeypatch.setattr(a,'_apply_image_postprocess',lambda *args,**kw:called.append(1))
    with pytest.raises(ValueError):
        a._render_mz_sample(image,objects,profile(mz_work_area_mode='custom',mz_work_area_width=size[0],mz_work_area_height=size[1],rotation_limit=6),5)
    assert not called


@pytest.mark.parametrize('value',[0,-1,'abc',3.5,float('nan')])
def test_custom_dimensions_are_positive_integers(value):
    with pytest.raises(ValueError):profile(mz_work_area_width=value)


@pytest.mark.parametrize('height',[64,128])
def test_series_replay_pixels_labels_and_original_hashes(tmp_path,height):
    source,_,objects=fixture(tmp_path/'data',height);folder=source.parents[2]
    originals={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
    p=replace(profile(enabled=True,extra_count=3,sample_size=1,rotation_limit=6,geometry_scale=1.15,
        geometry_translate_x=.08,perspective_horizontal=.08,plate_reflect_curve_strength=.8,
        dark_relief_strength=.5,traffic_headlight_strength=.4,rain_strength=.08),randomness_mode='realistic')
    ok,msg,stats=a.augment_yolo_dataset_train_split(folder,p);assert ok,msg
    manifest=json.loads((folder/'augmentation_manifest.json').read_text('utf-8'));entries=manifest['generated_files']
    assert len({tuple(e['geometry']['output_size']) for e in entries})==1
    for e in entries:
        ok,msg,preview=a.preview_augmentation_image(source,p,sample_seed=e['augmentation_seed'],work_area=e['geometry']['work_area'],include_contours=True)
        assert ok,msg
        assert preview['geometry']==e['geometry']
        assert np.array_equal(cv2.cvtColor(cv2.imread(str(folder/e['image'])),cv2.COLOR_BGR2RGB),preview['augmented_rgb'])
        labels=a._parse_yolo_label(folder/e['label'],kpt_count=0,kpt_dim=0)
        assert [o.class_id for o in labels]==[o.class_id for o in objects]
        assert np.allclose([o.bbox for o in labels],[r['bbox'] for r in preview['augmented_annotations']],atol=1e-6)
        assert all(len(line.split())==5 for line in (folder/e['label']).read_text().splitlines())
        assert not preview['augmented_rgb'][preview['surface_coverage']<=0].any()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in originals.items())
    other=tmp_path/'second';fixture(other,height)
    assert a.augment_yolo_dataset_train_split(other,p)[0]
    again=json.loads((other/'augmentation_manifest.json').read_text('utf-8'))
    assert stats['work_area_plan']==again['stats']['work_area_plan']


def test_custom_shared_dimensions_1r_2r(tmp_path):
    for height in (64,128):
        _,image,objects=fixture(tmp_path/str(height),height)
        result=a._render_mz_sample(image,objects,profile(mz_work_area_mode='custom',mz_work_area_width=400,mz_work_area_height=240,rotation_limit=6),1)
        assert result['image'].shape==(240,400,3)


def test_frozen_plan_rejects_source_change_and_render_failure_without_replacement(tmp_path,monkeypatch):
    source,_,_=fixture(tmp_path/'data',64);folder=source.parents[2]
    p=profile(enabled=True,extra_count=2,rotation_limit=5)
    def fail(*args,**kw):raise ValueError('controlled render failure')
    monkeypatch.setattr(a,'_render_mz_sample',fail)
    ok,_,stats=a.augment_yolo_dataset_train_split(folder,p)
    assert not ok and stats['attempts']==2 and stats['generated']==0
    assert stats['rejection_reasons']=={'controlled render failure':2}
    assert len(list((folder/'images/train').iterdir()))==1


def test_source_change_after_planning_blocks_generation(tmp_path):
    source,_,_=fixture(tmp_path/'data',64);folder=source.parents[2]
    def progress(_current,_total,message):
        if message.startswith('Ustalony obszar serii:'):source.write_bytes(b'changed test fixture')
    ok,_,stats=a.augment_yolo_dataset_train_split(folder,profile(enabled=True,extra_count=1,rotation_limit=6),progress)
    assert not ok and stats['generated']==0 and 'zmieniły' in stats['stop_reason']
    assert len(list((folder/'images/train').iterdir()))==1


def test_memory_reserve_blocks_before_raster_allocation(monkeypatch):
    from auto_annotation_tool.training import resource_monitor
    monkeypatch.setattr(resource_monitor,'sample_system_memory',lambda:{'ram_available_mib':40})
    with pytest.raises(ValueError,match='Za mało wolnego RAM'):a._check_mz_work_area_memory(400,200,(256,64))


def test_preview_downsampling_does_not_change_annotation_coordinates(tmp_path):
    source,_,_=fixture(tmp_path/'data',128)
    p=profile(mz_work_area_mode='custom',mz_work_area_width=600,mz_work_area_height=400,rotation_limit=10)
    ok,msg,full=a.preview_augmentation_image(source,p,sample_seed=42);assert ok,msg
    ok,msg,small=a.preview_augmentation_image(source,p,sample_seed=42,max_pixels=16000);assert ok,msg
    assert full['geometry']==small['geometry']
    assert full['augmented_annotations']==small['augmented_annotations']
    assert full['full_output_size']==[600,400]
    assert small['preview_output_size']!=full['preview_output_size']


@pytest.mark.parametrize('height',[64,128])
def test_native_editor_work_area_spatial_views_reset_and_no_resize_render(tmp_path,height):
    import tkinter as tk
    from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
    from test_augmentation_preview_recovery import wait,idle
    source,_,_=fixture(tmp_path/'data',height)
    root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *e:errors.append(str(e[1]))
    p=profile(rotation_limit=7,geometry_scale=1.2,plate_reflect_curve_strength=.8,dark_relief_strength=.5,traffic_headlight_strength=.4)
    d=Step4AugmentationModal(root,target='char',profile=p,sample_images=[source])
    try:
        d.window.geometry('1280x850+20+20')
        wait(root,lambda:idle(d) and hasattr(d,'_last_preview_payload'),d)
        d.rain_edge_debug_var.set(True);d._select_toolbox('relief')
        wait(root,lambda:idle(d),d)
        assert d._scene_contour_wireframe_world_segments()
        point=(.15,.025,0.)
        assert np.allclose(d._scene_surface_control_point(d._scene_surface_control_point(point),inverse=True),point,atol=1e-8)
        before=d._effect_preview_request_id
        for mode in ('xy','xz','yz'):
            d._scene_viewport_mode=mode;d._apply_scene_view_preset(mode);d._refresh_preview(redraw_only=True)
            assert d._scene_surface_outline()
        for size in ('1400x900','1280x850'):
            d.window.geometry(size);root.update_idletasks();d._refresh_preview(redraw_only=True)
        d._on_tab_key(None);assert d._fullscreen_show_original
        assert d._scene_raster_size()==d._scene_plate_size()
        d._on_tab_key(None);assert not d._fullscreen_show_original
        assert d._effect_preview_request_id==before
        d._select_toolbox('geometry')
        d.mz_work_area_mode_var.set('custom');d.mz_work_area_width_var.set('256');d.mz_work_area_height_var.set(str(height))
        wait(root,lambda:idle(d) and bool(d._rejected_preview()),d)
        assert 'Wymagane co najmniej' in d.preview_status_lbl.cget('text')
        assert all(str(v.cget('state'))=='normal' for v in d._mz_work_area_inputs[1:] if v.winfo_exists())
        invalid_request=d._effect_preview_request_id
        d.mz_work_area_width_var.set('300.5')
        wait(root,lambda:idle(d) and d._effect_preview_request_id>invalid_request,d)
        assert not hasattr(d,'_last_preview_payload') and d._rejected_preview()
        assert 'całkowita' in d.preview_status_lbl.cget('text')
        d.mz_work_area_mode_var.set('auto');d._restore_crop_geometry()
        wait(root,lambda:idle(d) and hasattr(d,'_last_preview_payload'),d)
        assert d._last_preview_payload['full_output_size']==[256,height]
        assert d._profile_from_vars().traffic_headlight_strength==.4
    finally:
        d._cancel();root.update();root.destroy()
    assert not errors,errors
