"""Native MT navigation reuses a captured raster and publishes motion safely."""
from dataclasses import asdict
from types import SimpleNamespace
import time
import tkinter as tk
import cv2
import numpy as np

from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
from auto_annotation_tool.training.mt_scene_profile import FrameProfile


def pump(root,seconds):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        root.update();time.sleep(.003)


def test_native_zoom_pan_and_live_light_updates(tmp_path):
    source=tmp_path/'image.png'
    image=np.full((180,320,3),100,'uint8');cv2.rectangle(image,(70,90),(190,120),(220,220,220),-1)
    cv2.imwrite(str(source),image)
    root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    calls=[]
    def render(path,profile,**kw):
        calls.append(profile.traffic_headlight_strength)
        time.sleep(.045)  # Deliberately slower than input, to exercise coalescing.
        out=np.clip(image.astype('f')+profile.traffic_headlight_strength*40,0,255).astype('uint8')
        return True,'test',dict(source=str(path),original_rgb=image,augmented_rgb=out,
            full_raster_size=(320,180),full_output_size=(320,180),
            sample_profile=asdict(profile),original_annotations=[],augmented_annotations=[])
    dialog=Step4AugmentationModal(root,target='plate',profile=FrameProfile(randomness_mode='fixed'),
                                 sample_images=[source],preview_renderer=render)
    try:
        dialog.window.geometry('1100x720+20+20');pump(root,.5)
        assert dialog._presented_payload is not None,errors
        # A photograph is not an orientable 3D plate. Opening Light must keep
        # its raster view; the MT windshield and reflector controls stay live.
        for key in ('illumination','glass','precipitation','camera'):
            dialog._select_toolbox(key);pump(root,.04)
            assert not dialog._scene_viewport_visible
            assert not dialog._scene_view_rotation_available()
            assert not dialog.augmented_canvas.find_withtag('scene_view_icons')
            assert not dialog.augmented_canvas.find_withtag('scene_viewport')
        angles=(dialog.scene_view_yaw_var.get(),dialog.scene_view_pitch_var.get(),dialog.scene_view_roll_var.get())
        dialog._begin_scene_view_drag(SimpleNamespace(widget=dialog.augmented_canvas,x=300,y=260,state=4))
        assert dialog._scene_view_drag is None
        assert angles==(dialog.scene_view_yaw_var.get(),dialog.scene_view_pitch_var.get(),dialog.scene_view_roll_var.get())
        before=asdict(dialog._profile_from_vars());count=len(calls);seed=dialog._effect_seed
        original_zoom=dialog._preview_zoom
        for _ in range(30):
            dialog._on_preview_mousewheel(SimpleNamespace(widget=dialog.augmented_canvas,x=300,y=260,delta=12,num=None))
        assert dialog._view_redraw_after is not None
        pump(root,.15)
        assert len(calls)==count and dialog._effect_seed==seed
        assert asdict(dialog._profile_from_vars())==before
        assert abs(dialog._preview_zoom-original_zoom*1.1**3)<1.e-6
        dialog._preview_pan_drag=(300,260,0.,0.)
        for x in range(301,351):dialog._on_vector_canvas_drag(SimpleNamespace(x=x,y=275))
        pump(root,.12);dialog._preview_pan_drag=None
        assert len(calls)==count
        presented=[];draw=dialog._draw_preview_images
        def watch(payload):
            presented.append(payload['sample_profile']['traffic_headlight_strength']);draw(payload)
        dialog._draw_preview_images=watch
        dialog._begin_canvas_live_edit();dialog._headlight_drag={'index':1,'handle':'target'}
        for value in np.linspace(.1,.9,16):
            dialog.traffic_headlight_var.set(float(value));pump(root,.012)
        assert presented,'MT must display completed frames before mouse release'
        assert not dialog._preview_refresh_suspended
        dialog._headlight_drag=None;dialog._end_canvas_live_edit(delay_ms=15)
        pump(root,.5)
        assert dialog._presented_payload['sample_profile']['traffic_headlight_strength']==.9
        assert len(calls)<count+16
        from auto_annotation_tool.gui.z4_mt_scene_ui import fields
        dialog._select_toolbox('glass')
        dialog._mt_controls['mt_camera_drops'].set(65)
        dialog._mt_controls['mt_glass_enabled'].set(False)
        pump(root,.15)
        controls=fields(dialog,'glass')
        assert all(not f['enabled'] for f in controls if f['type']!='inline_check')
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        widgets=list(descendants(dialog.toolbox_body))
        dependent=[w for w in widgets if w.winfo_class() in ('TCombobox','TScale')]
        assert dependent and all(w.instate(['disabled']) for w in dependent)
        assert dialog._mt_controls['mt_camera_drops'].get()==65
        dialog._mt_controls['mt_glass_enabled'].set(True);pump(root,.15)
        assert all(f['enabled'] for f in fields(dialog,'glass') if f['type']!='inline_check')
        # A queued navigation callback must not outlive its widget.
        dialog._queue_preview_view();dialog._cancel();pump(root,.05)
        assert not errors,errors
    finally:
        if dialog.window.winfo_exists():dialog._cancel()
        root.destroy()
