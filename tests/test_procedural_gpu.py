"""Small hardware checks. Skip with an explicit reason when GL is unavailable."""
import copy
import json
import threading
import cv2
import numpy as np
import pytest
from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.gpu import hardware_renderer
from auto_annotation_tool.synthetic_plates.viewport import viewport
from auto_annotation_tool.synthetic_plates.batch import generate_batch,verify_dataset


@pytest.fixture(scope='module')
def gpu():
    try:b=create_backend('gpu')
    except RuntimeError as exc:pytest.skip(str(exc))
    yield b
    b.close()


@pytest.mark.parametrize('geometry,text', [('car_single','SBI8K88'),('car_double','SBI8K88'),
    ('car_reduced','W1A1'),('motorcycle','SBI8K88'),('moped','SBI8K88')])
@pytest.mark.parametrize('scale',[4,8])
def test_geometry_masks_and_repeatability(gpu,geometry,text,scale):
    cpu=r.render_clean(text,'ordinary',geometry=geometry,quality={'supersampling':scale})
    a=r.qualify(r.render_clean(text,'ordinary',geometry=geometry,quality={'supersampling':scale},backend=gpu))
    b=r.render_clean(text,'ordinary',geometry=geometry,quality={'supersampling':scale},backend=gpu)
    assert np.array_equal(a.image,b.image)
    assert all(np.array_equal(x,y) for x,y in zip(a.masks,b.masks))
    assert a.reference['plate_quad']==cpu.reference['plate_quad']
    assert [g['class_id'] for g in a.reference['glyphs']]==[g['class_id'] for g in cpu.reference['glyphs']]
    for ca,ga,cm,gm in zip(cpu.reference['glyphs'],a.reference['glyphs'],cpu.masks,a.masks):
        assert np.max(np.abs(np.array(ca['bbox'])-ga['bbox']))<=1
        # A one-pixel symmetric boundary allowance, not a stroke-width change.
        for x,y in [(cm,gm),(gm,cm)]:
            support=(x>=128).astype('uint8');other=(y>=128).astype('uint8')
            assert not np.any((support>0)&(cv2.dilate(other,np.ones((3,3),np.uint8))==0))
    assert gpu.peak_bytes<=96*1024**2


def test_shared_warp_math_on_identical_input(gpu):
    from auto_annotation_tool.training.dataset_augmentation import _warp_mz_raster
    rng=np.random.default_rng(42);native=rng.integers(0,256,(64,256,3),dtype='uint8')
    source=cv2.resize(native,(1024,256),interpolation=cv2.INTER_LINEAR)
    geometry=dict(input_size=[256,64],output_size=[280,90],deferred_curve_strength=.3,
        matrix=[[.98,.02,7],[-.01,1.02,8],[.0001,-.00015,1]])
    cpu=_warp_mz_raster(source,geometry,(1120,360),source_sample_scale=4,center_aligned=True)
    gl=gpu.warp(source,geometry,(1120,360),scale=4)
    difference=np.abs(cpu.astype(float)-gl)
    assert difference.mean()<.6
    assert difference.max()<=9


def test_mz_pixel_and_one_to_one_views(gpu):
    sample=r.render_clean('SBI8K88','ordinary',geometry='motorcycle',backend=gpu)
    for mode in ('pixels','smooth'):
        actual=viewport(sample,(256,128),(0,0),1,mode,gpu)
        assert np.array_equal(actual,sample.image)
    magnified=viewport(sample,(768,384),(0,0),3,'pixels',gpu)
    assert np.array_equal(magnified,np.repeat(np.repeat(sample.image,3,axis=0),3,axis=1))


def test_effect_keeps_same_mask_geometry(gpu):
    from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile
    sample=r.render_clean('SBI8K88','ordinary',geometry='motorcycle')
    profile=AugmentationProfile(task_target='char',plate_reflect_curve_strength=.2,
        rotation_limit=2,perspective_horizontal=.03,randomness_mode='fixed')
    cpu=r.with_effects(sample,profile,19,sample_variation=False)
    gl=r.with_effects(sample,profile,19,sample_variation=False,backend=gpu)
    assert cpu.reference['geometry']==gl.reference['geometry']
    assert np.allclose(cpu.reference['plate_quad'],gl.reference['plate_quad'])
    for ca,ga,cm,gm in zip(cpu.reference['glyphs'],gl.reference['glyphs'],cpu.masks,gl.masks):
        assert np.max(np.abs(np.array(ca['bbox'])-ga['bbox']))<=1
        assert np.abs(cm.astype(float)-gm).mean()<.6


def test_vector_view_uses_paths_not_mz_bitmap(gpu):
    sample=r.render_clean('SBI8K88','ordinary',geometry='motorcycle',backend=gpu)
    expected=viewport(sample,(720,500),(-30,-20),1,'vector',gpu)
    sample.image[:]=0
    actual=viewport(sample,(720,500),(-30,-20),1,'vector',gpu)
    assert np.array_equal(expected,actual)
    assert np.count_nonzero(actual)>10000


def test_cpu_fallback_and_software_detection(monkeypatch):
    assert not hardware_renderer('Microsoft','GDI Generic')
    assert not hardware_renderer('Mesa','llvmpipe')
    assert hardware_renderer('Intel','Intel UHD Graphics')
    assert create_backend('auto',training_active=True).kind=='cpu'
    with pytest.raises(RuntimeError,match='Trwa trening'):create_backend('gpu',training_active=True)
    def unavailable():raise RuntimeError('No hardware')
    monkeypatch.setattr('auto_annotation_tool.synthetic_plates.gpu.OpenGLRenderer',unavailable)
    assert create_backend('auto').kind=='cpu'
    with pytest.raises(RuntimeError,match='No hardware'):create_backend('gpu')


def test_saved_batch_backend_pinning_and_resume(gpu,tmp_path):
    config=dict(entries=[dict(geometry='motorcycle',category='ordinary',count=2)],seed=16,clean_percent=100,backend='gpu')
    cancelled=threading.Event()
    partial=generate_batch(tmp_path,'GPU',config,backend=gpu,cancel=cancelled,progress=lambda _:cancelled.set())
    assert partial['state']=='paused'
    saved=json.loads((__import__('pathlib').Path(partial['path'])/'generation_config.json').read_text('utf-8'))
    wrong=dict(saved,execution_backend=dict(saved['execution_backend'],version='other'))
    with pytest.raises(ValueError,match='wymaga zapisanego'):generate_batch(tmp_path,'GPU',wrong,backend=gpu)
    complete=generate_batch(tmp_path,'GPU',saved,backend=gpu)
    assert complete['state']=='complete';verify_dataset(complete['path'])
    assert generate_batch(tmp_path,'GPU',saved,backend=gpu)['reused']
