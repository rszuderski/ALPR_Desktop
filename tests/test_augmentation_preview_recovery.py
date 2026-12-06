"""Rejected geometry and Tab comparisons must not strand the existing editor."""
import json
import time
from dataclasses import asdict
from types import SimpleNamespace
import tkinter as tk
import cv2
import numpy as np
import pytest
import yaml
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile
from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal


def wait(root,predicate,dialog):
    deadline=time.monotonic()+25;ready=[]
    def poll():
        if predicate():ready.append(True);root.quit()
        elif time.monotonic()>deadline:root.quit()
        else:root.after(25,poll)
    root.after(25,poll);root.mainloop()
    assert ready,dialog.preview_status_lbl.cget('text')


def idle(d):
    return d._preview_after_id is None and not d._effect_preview_worker_running and not d._effect_preview_pending


def widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets(child)


@pytest.fixture(params=[64,128])
def editor(tmp_path,request):
    h=request.param;data=tmp_path/'data'
    (data/'images/train').mkdir(parents=True);(data/'labels/train').mkdir(parents=True)
    image=np.full((h,256,3),220,np.uint8);labels=[]
    for row in range(h//64):
        for col in range(7):
            x=16+col*33;y=16+row*64
            cv2.rectangle(image,(x,y),(x+18,y+32),(20,20,20),-1)
            labels.append(f'{col} {(x+9)/256} {(y+16)/h} {20/256} {34/h}')
    source=data/'images/train/source.png';cv2.imwrite(str(source),image)
    (data/'labels/train/source.txt').write_text('\n'.join(labels)+'\n','utf-8')
    (data/'data.yaml').write_text(yaml.safe_dump(dict(train='images/train',val='images/val',test='images/test',nc=7,names=list('ABCDEFG'))),'utf-8')
    root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *e:errors.append(str(e[1]))
    d=Step4AugmentationModal(root,target='char',profile=AugmentationProfile(mz_work_area_mode='original',task_target='char',randomness_mode='realistic',night_light_strength=.7),sample_images=[source])
    d.window.geometry('1280x850+20+20');d._select_toolbox('geometry')
    wait(root,lambda:hasattr(d,'_last_preview_payload') and idle(d),d)
    yield root,d,source,errors
    d._cancel();root.update();root.destroy()
    assert not errors,errors


def test_original_comparison_returns_to_effect_when_a_parameter_changes(editor):
    root,d,_,_=editor
    before=d._last_preview_payload['augmented_rgb'].copy()
    d._on_tab_key(SimpleNamespace(widget=d.augmented_canvas));assert d._fullscreen_show_original
    # Merely toggling annotations must not exit the requested original view.
    d.geometry_annotations_var.set(False);assert d._fullscreen_show_original
    d.night_light_var.set(.25)
    wait(root,lambda:idle(d) and d._last_preview_payload['sample_profile']['night_light_strength']==.25,d)
    assert not d._fullscreen_show_original
    assert not np.array_equal(before,d._last_preview_payload['augmented_rgb'])
    d._on_tab_key(SimpleNamespace(widget=d.augmented_canvas));assert d._fullscreen_show_original
    d.brightness_var.set(.2)
    wait(root,lambda:idle(d) and d._last_preview_payload['sample_profile']['brightness_limit']==.2,d)
    assert not d._fullscreen_show_original


def test_rejected_crop_recovers_without_erasing_other_effects(editor):
    root,d,source,_=editor;source_before=source.read_bytes()
    d.night_light_var.set(.45);d.brightness_var.set(.11);d.detail_scale_var.set(.8)
    d.geometry_scale_var.set(1.84);d.geometry_translate_x_var.set(-.12);d.rotation_var.set(10)
    wait(root,lambda:bool(d._rejected_preview()) and idle(d),d)
    assert not hasattr(d,'_last_preview_payload')
    text=' '.join(d.augmented_canvas.itemcget(i,'text') for i in d.augmented_canvas.find_all() if d.augmented_canvas.type(i)=='text')
    assert 'BRAK EFEKTU' in text and 'Przywróć geometrię' in text
    assert 'TAB: EFEKT' not in text
    regions=[r for r in d._canvas_overlay_regions if r['kind']=='restore_geometry']
    assert len(regions)==1
    d._on_tab_key(SimpleNamespace(widget=d.augmented_canvas));assert not d._fullscreen_show_original
    assert d._rejected_preview()
    # The recovery action must win hit testing over the enclosing scene panel.
    d._select_toolbox('illumination')
    region=next(r for r in d._canvas_overlay_regions if r['kind']=='restore_geometry')
    x1,y1,x2,y2=region['rect'];event=SimpleNamespace(x=(x1+x2)/2,y=(y1+y2)/2)
    assert d._canvas_overlay_hit(event)['kind']=='restore_geometry'
    before=asdict(d._profile_from_vars())
    assert d._handle_canvas_overlay_press(event)
    wait(root,lambda:hasattr(d,'_last_preview_payload') and idle(d),d)
    after=asdict(d._profile_from_vars())
    geometry={'geometry_scale','geometry_translate_x','geometry_translate_y','rotation_limit','perspective_horizontal','perspective_vertical','plate_reflect_curve_strength'}
    assert {k:v for k,v in before.items() if k not in geometry}=={k:v for k,v in after.items() if k not in geometry}
    assert not d._rejected_preview()
    assert not any(r['kind']=='restore_geometry' for r in d._canvas_overlay_regions)
    assert source.read_bytes()==source_before
    assert d._last_preview_payload['geometry']['validation']['status']=='ALL_OBJECTS_PRESERVED'


def test_inspector_rebuild_finishes_an_interrupted_scale_gesture(editor):
    root,d,_,_=editor
    scale=next(w for w in widgets(d.toolbox_body) if w.winfo_class()=='TScale' and str(w.cget('variable'))==str(d.geometry_scale_var))
    scale.event_generate('<ButtonPress-1>',x=int(scale.winfo_width()*.2),y=8)
    assert d._inspector_scale_drag_active and d._preview_refresh_suspended
    d._select_toolbox('illumination')
    assert not d._inspector_scale_drag_active and not d._preview_refresh_suspended
    d.night_light_var.set(.3)
    wait(root,lambda:idle(d) and getattr(d,'_last_preview_payload',{}).get('sample_profile',{}).get('night_light_strength')==.3,d)
    assert not d._preview_live_edit_active()


def test_tab_finishes_a_light_gesture_and_latest_settings_are_rendered(editor):
    root,d,_,_=editor
    d._begin_canvas_live_edit();d._headlight_drag={'index':1,'handle':'target'}
    d.night_light_var.set(.33);assert d._preview_refresh_suspended
    d._on_tab_key(SimpleNamespace(widget=d.augmented_canvas))
    assert not d._preview_live_edit_active() and not d._preview_refresh_suspended
    d.night_light_var.set(.44)
    wait(root,lambda:idle(d) and d._last_preview_payload['sample_profile']['night_light_strength']==.44,d)
    assert not d._fullscreen_show_original
