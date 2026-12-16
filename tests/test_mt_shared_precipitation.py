"""MT camera adapter contracts for the existing MZ volume/optics engine."""
from dataclasses import replace
import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_air, plate_optics, precipitation
from auto_annotation_tool.synthetic_plates import backend as shared
from auto_annotation_tool.training import dataset_augmentation as api, mt_volume
from auto_annotation_tool.training.augmentation_compute import NumpyArrays
from auto_annotation_tool.training.mt_scene_profile import FrameProfile, optics


def photograph():
    image=np.full((120,192,3),(44,55,64),'uint8')
    image[:30]=(160,180,200)
    cv2.rectangle(image,(20,60),(150,84),(220,220,220),-1)
    cv2.circle(image,(40,35),2,(255,255,255),-1)
    return image


def projected(amount,**values):
    p=optics(FrameProfile(mt_air_rain=amount,**values))
    return precipitation.projected(p,900,(1050.,656.25),(192,120),(),
        geometry=dict(input_size=(192,120),output_size=(192,120),matrix=np.eye(3)),full_frame=True)


def test_drizzle_to_downpour_is_repeatable_and_does_not_replace_the_source():
    source=photograph();original=source.copy()
    counts=[]
    for level in (0,10,30,60,100):
        rows=projected(level)
        assert np.array_equal(rows,projected(level))
        counts.append(len(rows))
        result=precipitation.composite(source,rows,continuous=True)
        assert result.shape==source.shape and result.dtype==source.dtype
        if not level:assert np.array_equal(result,source)
        else:assert np.any(result!=source)
    assert counts==sorted(set(counts)) and counts[-1]>2500
    assert np.array_equal(source,original)
    light,heavy=projected(10),projected(100)
    assert np.median(np.linalg.norm(light[:,2:4],axis=1))<np.median(np.linalg.norm(heavy[:,2:4],axis=1))
    p=optics(FrameProfile(mt_air_rain=10))
    assert plate_air._medium(p,900,.625,full_frame=True)[-1]<plate_air._medium(p,900,.625)[-1]*.03


def test_wind_and_shutter_use_the_existing_exposure_geometry():
    a,b=projected(65,mt_motion_ms=1),projected(65,mt_motion_ms=7)
    # A longer shutter changes the paths, never the number of source images.
    assert np.median(np.linalg.norm(b[:,2:4],axis=1))>5*np.median(np.linalg.norm(a[:,2:4],axis=1))
    windy=projected(65,mt_wind_force=.8,mt_wind_angle=0)
    assert np.median(np.abs(windy[:,2]))>np.median(np.abs(a[:,2]))+.1


def test_cpu_choice_and_explicit_gpu_failure_preserve_rendered_pixels(monkeypatch):
    source=photograph();p=optics(FrameProfile(mt_air_rain=65));far=mt_volume.limits(source,False)
    def forbidden(*args):raise AssertionError('Manual CPU must not create a GL context')
    monkeypatch.setattr(shared,'shared_pass',forbidden)
    expected,meta=mt_volume.render(source,p,900,(),far,NumpyArrays(),backend='cpu')
    assert meta['particle_device']=='cpu'
    monkeypatch.setattr(shared,'shared_pass',lambda *a:(None,dict(kind='cpu',reason='GPU unavailable in test')))
    actual,meta=mt_volume.render(source,p,900,(),far,NumpyArrays(),backend='auto')
    assert np.array_equal(actual,expected)
    assert meta['volume_fallback']=='GPU unavailable in test'


def test_shared_shader_matches_cpu_and_obeys_the_depth_stop():
    source=photograph();rows=projected(80)
    stop=np.zeros(source.shape[:2],'f');stop[:,:80]=2.
    expected=precipitation.composite(source,rows,scene_z=stop,continuous=True)
    try:
        actual,meta=shared.shared_pass('photo_particles',source,rows,stop)
        if actual is None:pytest.skip(meta.get('reason','Hardware OpenGL unavailable'))
        assert np.array_equal(actual[:,:80],source[:,:80])
        assert int(cv2.absdiff(actual,expected).max())<=1
        repeated,_=shared.shared_pass('photo_particles',source,rows,stop)
        assert np.array_equal(actual,repeated)
    finally:
        shared.close_shared_backend()


def test_prism_also_disperses_the_existing_light_effects():
    source=photograph();p=optics(FrameProfile(mt_prism=80,mt_lens_flare=75,mt_starburst=60))
    highlights=((40,35,np.ones(3,'f')),)
    without=plate_optics.lens(source,replace(p,prism=0),(),1,image_sources=highlights)
    actual=plate_optics.lens(source,p,(),1,image_sources=highlights,disperse_lights=True)
    assert np.array_equal(actual,plate_optics.disperse(without,p.prism))
    assert np.array_equal(actual[:,:,1],without[:,:,1])
    assert np.any(actual!=without)
    dark=np.zeros_like(source)
    assert not plate_optics.lens(dark,p,(),1,disperse_lights=True).any()


def test_runoff_joins_the_same_refracting_water_surface():
    from auto_annotation_tool.synthetic_plates import glass_water
    from auto_annotation_tool.training import mt_glass
    shape=(288,384)
    base=glass_water._footprint(shape,.65,900)
    streaks=glass_water._footprint(shape,.65,900,runoff=True)
    changed=np.argwhere(streaks-base>.03)
    assert len(changed)>200 and np.ptp(changed[:,0])>shape[0]*.35
    assert np.array_equal(streaks,glass_water._footprint(shape,.65,900,runoff=True))
    assert not glass_water._footprint(shape,0.,900,runoff=True).any()
    field=mt_glass.film(384,288,FrameProfile(mt_camera_drops=65),900)[0]
    points=np.float64([[30,40],[200,70],[230,210],[10,230]])
    inverse=mt_glass.inverse(points,field,(384,288))
    assert np.isfinite(inverse).all()
    assert sum(np.abs(np.diff(field,axis=axis)).max() for axis in (0,1))<.781


def test_windscreen_shape_changes_flow_normals_and_refraction():
    from auto_annotation_tool.training import mt_glass
    from auto_annotation_tool.synthetic_plates import glass_water
    flat=FrameProfile(mt_camera_drops=65,mt_glass_shape='flat')
    car=replace(flat,mt_glass_shape='car',mt_glass_tilt=35,mt_glass_curve=40)
    a,b=mt_glass.film(384,288,flat,900),mt_glass.film(384,288,car,900)
    assert not np.array_equal(a[0],b[0]) and not np.array_equal(a[1],b[1])
    assert not np.array_equal(b[0],mt_glass.film(384,288,replace(car,mt_glass_curve=80),900)[0])
    normals=glass_water.pane_normals((120,192),mt_glass.pane(car))
    assert np.ptp(normals[:,:,0])>.2 and normals[:,:,1].mean()<-.4
    assert np.allclose(np.linalg.norm(normals,axis=2),1.,atol=1.e-6)


def test_glass_master_switch_is_physical_and_preserves_saved_settings(monkeypatch):
    from dataclasses import asdict
    from auto_annotation_tool.training import mt_glass,mt_scene_profile
    from auto_annotation_tool.gui.z4_preset_deviation import active_parameters,chance_specs
    p=FrameProfile(mt_glass_enabled=False,mt_camera_drops=75,mt_glass_dust=48,mt_glass_insects=32)
    saved=asdict(p)
    assert not mt_scene_profile.active(p)
    assert not any((optics(p).camera_drops,optics(p).glass_dust,optics(p).glass_insects))
    assert not any(s.group=='glass' for s in (*active_parameters(p),*chance_specs(p)))
    image=photograph()
    actual,_=api._apply_mt_scene_postprocess_cuda(image,p,seed=900,backend='cpu')
    expected,_=api._apply_mt_scene_postprocess_cuda(image,replace(p,mt_camera_drops=0,mt_glass_dust=0,mt_glass_insects=0),seed=900,backend='cpu')
    assert np.array_equal(actual,expected)
    monkeypatch.setattr(mt_glass,'film',lambda *a:pytest.fail('Disabled pane must not transform annotations'))
    result={'geometry':{},'keypoints':[]};mt_glass.transform(result,p,900)
    assert result=={'geometry':{},'keypoints':[]} and asdict(p)==saved
    assert mt_scene_profile.active(replace(p,mt_air_rain=20))


def test_new_and_archived_glass_settings_roundtrip():
    from dataclasses import asdict
    p=FrameProfile(mt_glass_enabled=False,mt_glass_tilt=48,mt_glass_curve=62,mt_camera_drops=70).normalized()
    assert api.augmentation_profile_from_mapping(asdict(p),target='plate')==p
    old=asdict(p)
    old['frame_version']='mt_frame_v1'
    for key in ('mt_glass_shape','mt_glass_tilt','mt_glass_curve','mt_glass_enabled'):old.pop(key)
    restored=api.augmentation_profile_from_mapping(old,target='plate')
    assert restored.mt_glass_shape=='flat' and restored.mt_glass_tilt==restored.mt_glass_curve==0
    assert restored.mt_glass_enabled and restored.mt_camera_drops==70
    assert restored.frame_version=='mt_frame_v2'


def test_retained_night_material_invalidates_for_source_and_sensor_changes():
    image=photograph();p=FrameProfile(night_strength=.4,night_light_strength=.2)
    api._mt_night_snapshot.cache_clear()
    for image,p in ((image,p),(image,replace(p,traffic_headlight_strength=.8)),
                    (image,replace(p,night_strength=.7)),(255-image,p)):
        assert np.array_equal(api._mt_cached_night(image,p),api._apply_night_effect(image,p))
    assert api._mt_night_snapshot.cache_info().hits==1


def test_rain_lights_and_prism_preview_replays_saved_train_pixels(tmp_path):
    import json
    import hashlib
    from test_augmentation_gpu_variants import fixture
    root=fixture(tmp_path/'base')
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*')
               if p.is_file() and p.parent.name in ('val','test')}
    p=FrameProfile(enabled=True,extra_count=1,randomness_mode='fixed',
        mt_air_rain=67,traffic_headlight_strength=.7,mt_prism=64,mt_lens_flare=53,
        mt_starburst=34,night_light_strength=0,dark_relief_strength=0).normalized()
    ok,message,stats=api.augment_yolo_dataset_train_split(root,p)
    assert ok,message
    row=json.loads((root/'augmentation_manifest.json').read_text('utf-8'))['generated_files'][0]
    source=root/row['source_image']
    ok,message,payload=api.preview_augmentation_image(source,p,sample_seed=row['augmentation_seed'])
    assert ok,message
    assert np.array_equal(payload['augmented_rgb'][:,:,::-1],cv2.imread(str(root/row['image'])))
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==digest for path,digest in protected.items())
