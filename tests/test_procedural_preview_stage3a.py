"""Targeted PZ1 stage 3A regression, no production data."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import threading

import cv2
import numpy as np
import pytest
from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.batch import _write_sample
from auto_annotation_tool.training import dataset_augmentation as a
from auto_annotation_tool.training.procedural_preview_snapshot import (
    sample_snapshot,checked_snapshot,procedural_preview_seed,_entries)


PROFILE=a.AugmentationProfile(task_target='char',randomness_mode='fixed',
    dark_relief_strength=0,night_light_strength=0)


@contextmanager
def sample_fixture(root,backend,geometry,text,category,quality):
    base=r.qualify(r.render_clean(text,category,seed=55,backend=backend,
        quality={'supersampling':quality},geometry=geometry))
    row=_write_sample(root,'preview',base)
    (root/'data.yaml').write_text('names: '+json.dumps(list(r.ALPHABET)),encoding='utf-8')
    with sample_snapshot(base,root,row) as descriptor:
        manifest=dict(items=[dict(row,plate_layout_gt=base.reference['plate_layout_gt'],procedural_preview=descriptor)])
        (root/'metadata_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        yield base,root/row['image_path'],descriptor


def test_shared_seed_and_deliberate_reroll():
    sample=SimpleNamespace(reference={'seed':55})
    assert procedural_preview_seed(sample,PROFILE)==55
    rerolled=replace(PROFILE,seed=123)
    assert procedural_preview_seed(sample,rerolled)!=55
    assert procedural_preview_seed(sample,rerolled)==procedural_preview_seed(sample,rerolled)
    assert procedural_preview_seed(sample,replace(rerolled,rotation_limit=3))==procedural_preview_seed(sample,rerolled)


@pytest.mark.parametrize('kind,geometry,text,category,quality,mode,layout_seed',[
    ('cpu','car_single','CNA39','historic',4,'fixed',42),
    ('cpu','motorcycle','SBI8K88','ordinary',2,'realistic',321),
    ('gpu','car_single','CNA39','historic',4,'realistic',42),
    ('gpu','motorcycle','SBI8K88','ordinary',4,'fixed',321),
])
def test_default_modal_matches_generator(tmp_path,kind,geometry,text,category,quality,mode,layout_seed,monkeypatch):
    backend=create_backend(kind)
    try:
        with sample_fixture(tmp_path,backend,geometry,text,category,quality) as (base,path,desc):
            profile=replace(PROFILE,randomness_mode=mode,seed=layout_seed,rotation_limit=1.5,
                noise_strength=.008,plate_reflect_curve_strength=.025)
            seed=procedural_preview_seed(base,profile)
            expected=r.qualify(r.with_effects(base,profile,seed,backend=backend))
            before=copy.deepcopy(base.reference)
            def forbidden(*args,**kwargs):raise AssertionError('Do not rerender sealed base')
            monkeypatch.setattr(r,'render_clean',forbidden)
            ok,msg,payload=a.preview_augmentation_image(path,profile,procedural_backend=backend)
            assert ok,msg
            assert payload['geometry']['procedural_effect_seed']==seed
            assert payload['geometry']['procedural_effect_execution']==expected.reference['effect_execution']
            assert np.array_equal(payload['augmented_rgb'],cv2.cvtColor(expected.image,cv2.COLOR_BGR2RGB))
            assert len(payload['augmented_annotations'])==len(expected.reference['glyphs'])
            for g,row in zip(expected.reference['glyphs'],payload['augmented_annotations']):
                assert g['class_id']==row['class_id']
                assert np.allclose(r.yolo_box(g['bbox'],expected.image.shape[1::-1]),row['bbox'])
            assert base.reference==before
    finally:backend.close()
    assert not _entries


@pytest.mark.parametrize('outcome',['apply','cancel','stale'])
def test_generator_modal_uses_existing_executor_and_guards_apply(tmp_path,monkeypatch,outcome):
    from auto_annotation_tool.gui.synthetic_plate_generator import PlateGeneratorWindow
    from auto_annotation_tool.gui import z4_augmentation_modal as modal
    backend=create_backend('cpu')
    base=r.qualify(r.render_clean('CNA39','historic',seed=55,backend=backend))
    calls=[];messages=[];spec=('CNA39','historic',55,'car_single','cpu',{'supersampling':4,'downsample':'area'})
    original=copy.deepcopy(PROFILE);changed=replace(original,seed=99)
    with ThreadPoolExecutor(max_workers=1) as executor:
        owner=executor.submit(threading.get_ident).result()
        host=SimpleNamespace(busy=False,closed=False,_editing_effects=False,preview_running=False,
            clean=base,serial=1,ready_preview=(1,spec),render_backend=backend,worker=executor,
            status=SimpleNamespace(set=messages.append),profile=original,
            _preview_spec=lambda:spec,preview=lambda:calls.append('preview'))
        def render_on_owner(path,profile,**kwargs):
            assert threading.get_ident()==owner
            assert kwargs['procedural_backend'] is backend
            assert Path(path).exists()
            return True,'OK',{}
        monkeypatch.setattr(a,'preview_augmentation_image',render_on_owner)
        def dialog(master,**kwargs):
            assert kwargs['preview_renderer'](kwargs['sample_images'][0],changed)[0]
            if outcome=='stale':host.serial+=1
            return None if outcome=='cancel' else changed
        monkeypatch.setattr(modal,'ask_step4_augmentation_profile',dialog)
        PlateGeneratorWindow.edit_effects(host)
        assert host.profile==(changed if outcome=='apply' else original)
        assert calls==(['preview'] if outcome=='apply' else [])
        assert host._editing_effects is False
    assert not _entries


def test_snapshot_closed_during_lease_is_rejected(tmp_path):
    backend=create_backend('cpu')
    cm=sample_fixture(tmp_path,backend,'car_single','CNA39','historic',4)
    base,path,descriptor=cm.__enter__()
    try:
        with pytest.raises(ValueError,match='wygasła'):
            with checked_snapshot(descriptor,base.image,path):
                cm.__exit__(None,None,None)
    finally:backend.close()
    assert not _entries
