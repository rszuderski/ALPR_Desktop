"""Saved MZ crops work directly; rejected geometry still shows an honest original."""
import hashlib
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
import tkinter as tk

import cv2
import numpy as np
import pytest
import yaml
from auto_annotation_tool.training import dataset_augmentation as aug
from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal

ROOT=Path(__file__).resolve().parents[1]
REAL=ROOT/'Workspace/4_training_datasets/chars/YOLO_MegaDataset_Chars_20261004_141352_Split_20261007_204718'

@pytest.fixture
def legacy_crop(tmp_path,monkeypatch):
    monkeypatch.setattr(aug,'is_cuda_available',lambda:False)
    name='mega_000010e6_plate_000541'
    source=REAL/'images/train'/(name+'.jpg')
    if not source.is_file():pytest.skip('Retained real MZ crop is unavailable')
    root=tmp_path/'legacy'
    for folder in ('images/train','labels/train'):(root/folder).mkdir(parents=True)
    shutil.copy2(source,root/'images/train'/source.name)
    label=REAL/'labels/train'/(name+'.txt');shutil.copy2(label,root/'labels/train'/label.name)
    (root/'data.yaml').write_text(yaml.safe_dump(dict(path=str(root),train='images/train',val='images/val',test='images/test',
        nc=36,names=list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'))),'utf-8')
    # This fixture intentionally has no invented source quad or homography.
    return root/'images/train'/source.name

def profile():
    return aug.AugmentationProfile(mz_work_area_mode='original',enabled=True,extra_count=1,task_target='char',randomness_mode='fixed',perspective_horizontal=-.04)

def test_saved_crop_works_without_source_reference(legacy_crop):
    before=hashlib.sha256(legacy_crop.read_bytes()).hexdigest()
    ok,message,payload=aug.preview_augmentation_image(legacy_crop,profile())
    assert ok,message
    assert payload['preview_state']=='augmented'
    assert payload['geometry']['stage']=='mz_crop'
    assert len(payload['original_annotations'])==len(payload['augmented_annotations'])==7
    ok,message,stats=aug.augment_yolo_dataset_train_split(legacy_crop.parents[2],profile())
    assert ok,message
    assert stats['generated']==1
    assert hashlib.sha256(legacy_crop.read_bytes()).hexdigest()==before


def test_explicit_crop_geometry_and_detail_only_work_without_photo(legacy_crop):
    ok,message,payload=aug.preview_augmentation_image(legacy_crop,replace(profile(),mz_geometry_on_crop=True))
    assert ok,message
    assert payload['geometry']['stage']=='mz_crop'
    assert payload['source_geometry_status']['available']
    assert len(payload['augmented_annotations'])==7
    ok,message,detail=aug.preview_augmentation_image(legacy_crop,replace(profile(),perspective_horizontal=0,detail_scale=.3))
    assert ok,message
    assert detail['geometry']['raster_detail']['requested_scale']==.3
    assert np.allclose(detail['geometry']['matrix'],np.eye(3))

def test_geometry_rejection_also_preserves_the_original(legacy_crop):
    ok,_,payload=aug.preview_augmentation_image(legacy_crop,replace(profile(),mz_geometry_on_crop=True,geometry_scale=2))
    assert not ok and payload['preview_state']=='original_only'
    assert payload['original_rgb'].shape[:2]==(64,256)

def test_native_crop_editor_zoom_resize_and_rejection(legacy_crop,tmp_path):
    root=tk.Tk();root.withdraw();errors=[]
    root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    dialog=Step4AugmentationModal(root,target='char',profile=profile(),sample_images=[legacy_crop])
    def wait(predicate):
        deadline=time.monotonic()+25;done=[]
        def poll():
            if predicate():done.append(True);root.quit()
            elif time.monotonic()>deadline:root.quit()
            else:root.after(25,poll)
        root.after(25,poll);root.mainloop()
        assert done,str(dialog.preview_status_lbl.cget('text'))
    try:
        dialog.window.geometry('1920x1080+0+0');dialog._select_toolbox('geometry')
        wait(lambda:hasattr(dialog,'_last_preview_payload') and not dialog._effect_preview_worker_running)
        assert not hasattr(dialog,'geometry_crop_mode_check')
        assert len(dialog._last_preview_payload['augmented_annotations'])==7
        assert sum(dialog.augmented_canvas.type(i)=='image' for i in dialog.augmented_canvas.find_all())==1
        for size in ('1280x900+0+0','1920x1080+0+0'):
            dialog.window.geometry(size);root.update_idletasks()
            dialog._preview_zoom=1.5;dialog._refresh_preview(redraw_only=True)
            assert dialog._last_preview_payload['geometry']['stage']=='mz_crop'
        dialog.geometry_scale_var.set(2)
        wait(lambda:hasattr(dialog,'_last_original_preview_payload') and not dialog._effect_preview_worker_running)
        assert not hasattr(dialog,'_last_preview_payload')
        dialog.geometry_scale_var.set(1);dialog.detail_scale_var.set(.3)
        wait(lambda:getattr(dialog,'_last_preview_payload',{}).get('sample_profile',{}).get('detail_scale')==.3 and not dialog._effect_preview_worker_running)
        assert not errors,errors
    finally:
        dialog._cancel();root.update();root.destroy()
