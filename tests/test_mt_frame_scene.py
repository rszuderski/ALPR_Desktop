"""Production MT checks. The input fixture contains two independent YOLO poses."""
from dataclasses import asdict,replace
import json
import random

import cv2
import numpy as np
import pytest

from auto_annotation_tool.training import dataset_augmentation as api, mt_glass, mt_volume
from auto_annotation_tool.training.mt_scene_profile import FrameProfile, optics
from auto_annotation_tool.training.augmentation_ranges import RangeDraft, public_specs
from auto_annotation_tool.training.pz1_effect_presets import normalize
from auto_annotation_tool.gui.z4_preset_deviation import active_parameters,chance_specs
from auto_annotation_tool.synthetic_plates import precipitation
from test_augmentation_gpu_variants import fixture,sha


def frame(**kw):
    return replace(FrameProfile(enabled=True,extra_count=1,randomness_mode='fixed',
                                night_light_strength=0,dark_relief_strength=0),**kw).normalized()


def photograph():
    img = np.full((224,384,3),[56,38,27],'uint8')
    img[:50]=[189,160,121]
    cv2.rectangle(img,(47,80),(211,140),(171,179,174),-1)
    cv2.putText(img,'XP 845',(58,124),cv2.FONT_HERSHEY_SIMPLEX,1.,(15,15,15),2)
    cv2.circle(img,(270,125),4,(255,255,255),-1)
    return img


def render(p,device="cpu",seed=900):
    return api._apply_mt_scene_postprocess_cuda(photograph(),p,seed=seed,backend=device)[0]


def test_fixed_old_profile_does_not_enable_weather_or_sheet():
    old=api.AugmentationProfile(task_target='plate',night_strength=.53,rain_strength=.22,
                                 dark_relief_strength=2.,plate_reflect_curve_strength=.7)
    assert np.array_equal(render(old),render(FrameProfile(**asdict(old))))
    q=api._effective_image_profile(FrameProfile(**asdict(old)))
    assert q.plate_reflect_curve_strength==q.dark_relief_strength==q.tyndall_strength==0
    assert not hasattr(q,'scene_version')
    with pytest.raises(ValueError):
        api.augmentation_profile_from_mapping(asdict(q),target="char")


def test_typed_ranges_and_draws_are_exclusive_to_frame():
    p=frame(mt_camera_drops=20,mt_air_dust=21,mt_air_smoke=38)
    d=RangeDraft(p)
    params={s.key:s for s in active_parameters(p)}
    assert 'mt_air_dust' in params and 'mt_air_tint' in params and 'mt_glass_dust' not in params
    gates={s.key:s for s in chance_specs(p)}
    assert 'mt_glass_dust' in gates and 'strap_count' not in gates
    d.set(params['mt_air_dust'],True,6)
    d.set_probability(gates['mt_air_smoke'],0)
    payload=api.build_augmentation_preset_payload(d.render_profile())
    q=api.augmentation_profile_from_mapping(payload,target="plate")
    assert q.mt_air_dust==21 and q.randomness_mode=='manual'
    series=[api._jitter_augmentation_profile(q,random.Random(i)) for i in range(24)]
    assert all(15<=r.mt_air_dust<=27 and not r.mt_air_smoke for r in series)
    assert len(set(r.mt_air_dust for r in series))>1
    assert not any(s.key.startswith('mt_') for s in public_specs('char',spatial=True))


@pytest.mark.parametrize('param',('mt_air_fog','mt_air_smoke','mt_air_dust','mt_air_rain',
                                  'mt_camera_snow','mt_camera_drops','mt_glass_insects',
                                  'mt_glass_dust','mt_travel','mt_prism','mt_lens_flare',
                                  'mt_bokeh','mt_interference','mt_starburst','mt_crepuscular'))
def test_effect_is_real_and_repeatable(param):
    p=frame(**{param:80})
    a=render(p)
    assert np.array_equal(a,render(p))
    assert np.any(a!=render(frame())),param


def test_depth_and_occlusion():
    depth=mt_volume.limits(photograph(),True)
    assert depth is mt_volume.limits(photograph(),True)
    assert np.std(depth)>.05 and depth[-1].mean()<depth[0].mean()
    p=frame(mt_air_fog=62)
    assert np.any(render(p)!=render(replace(p,mt_depth='estimated')))
    img=np.zeros((20,40,3),'uint8')
    row=np.float32([[20,10,30,0,1.3,1,.6,0,1,1,1,0]])
    z=np.zeros((20,40),'f');z[:,:20]=1.
    out=precipitation.composite(img,row,scene_z=z)
    assert out[:,20:].any() and not out[:,:20].any()


def test_light_path_checks_front_surface_without_inventing_offscreen_blockers():
    x,y,z = [np.zeros((2,2),'f') for _ in range(3)]
    z.fill(.78)
    stop=np.zeros((80,120),'f')
    source=(.05,.05,.04)
    assert np.all(mt_volume._shadow(stop,2/3,1.53,source,x,y,z)==1.)
    stop.fill(.64)
    assert np.all(mt_volume._shadow(stop,2/3,1.53,source,x,y,z)<.5)
    assert np.all(mt_volume._shadow(stop,2/3,1.53,(3.,.05,.04),x+2.,y,z)==1.)


def test_refraction_map_corner_residual_and_pose_replay(tmp_path,monkeypatch):
    from auto_annotation_tool import desktop_device
    monkeypatch.setattr(desktop_device,'cuda_allowed',lambda:False)
    root=fixture(tmp_path/'base')
    path=root/'images/train/x0.png'
    cv2.imwrite(str(path),photograph())
    label=root/'labels/train/x0.txt'
    label.write_text('0 .325 .5 .45 .3 .1 .35 2 .55 .35 2 .55 .65 2 .1 .65 2\n'
                     '1 .75 .4 .2 .2 .65 .3 2 .85 .3 2 .85 .5 2 .65 .5 2\n',encoding='utf8')
    p=frame(mt_camera_drops=94,mt_air_fog=28,mt_depth="estimated",mt_glass_insects=32)
    ok,reason,stats=api.augment_yolo_dataset_train_split(root,p)
    assert ok,reason
    entry=json.loads((root/'augmentation_manifest.json').read_text('utf8'))['generated_files'][0]
    ok,reason,preview=api.preview_augmentation_image(path,p,sample_seed=entry['augmentation_seed'])
    assert ok,reason
    geo=entry['geometry']
    assert geo['stage']=='mt_windscreen' and len(geo['objects'])==2
    assert geo['frame_effects']['depth']=='relative_rgb_v1'
    assert np.array_equal(preview['augmented_rgb'][:,:,::-1],cv2.imread(str(root/entry['image'])))
    output=(root/entry['label']).read_text('utf8').splitlines()
    for i,(row,ann) in enumerate(zip(output,preview['augmented_annotations'],strict=True)):
        values=list(map(float,row.split()))
        assert values[0]==ann['class_id']==i
        assert np.allclose(values[1:5],ann['bbox'],atol=1.e-6)
        kpt=np.float64(values[5:]).reshape(4,3)
        assert np.all(kpt[:,2]==2)
        assert np.allclose(kpt[:,:2],ann['keypoints'],atol=1.e-6)
    field=mt_glass.film(384,224,p,geo['seed'])[0]
    y,x=np.unravel_index(np.linalg.norm(field,axis=2).argmax(),field.shape[:2])
    dst=np.float64([x+.5,y+.5])
    src=dst+field[y,x]
    assert np.linalg.norm(src-dst)>.1
    assert np.allclose(mt_glass.inverse([src],field,(field.shape[1],field.shape[0]))[0],dst,atol=.0001)


def test_quota_and_holdout(tmp_path):
    root=fixture(tmp_path/'base')
    protected={f:sha(f) for f in root.rglob('*') if f.is_file() and f.parent.name in ('val','test')}
    items=[dict(name='Kurz',counts={'train':2},effects=asdict(frame(mt_glass_dust=48))),
           dict(name='Smugi',counts={'train':1},effects=asdict(frame(mt_travel=10)))]
    p=frame(extra_count=4,mt_presets=items,brightness_limit=.05)
    ok,msg,stats=api.augment_yolo_dataset_train_split(root,p)
    assert ok,msg
    assert stats['preset_counts']==dict(Kurz=2,Smugi=1) and stats['current_profile_count']==1
    assert all(sha(f)==digest for f,digest in protected.items())
    data=json.loads((root/'augmentation_manifest.json').read_text('utf8'))
    assert len(data['generated_files'])==4
    # JSON stores the inherited profile curve tuples as arrays.
    assert data['profile']['mt_presets']==json.loads(json.dumps(items))
    for row in data['generated_files']:
        tag=row.get('effect_preset',{}).get('name')
        applied=row['applied_profile']
        assert applied['mt_travel']==(10 if tag=='Smugi' else 0)
        assert applied['mt_glass_dust']==(48 if tag=='Kurz' else 0)
        assert applied['brightness_limit']==(.05 if tag is None else 0.)
    with pytest.raises(ValueError):
        normalize([dict(items[0],counts={'val':1})],frames=True)
    with pytest.raises(ValueError):
        api.augment_yolo_dataset_train_split(root,replace(p,extra_count=2))


@pytest.mark.parametrize('kind',('spot','street','sun','image'))
def test_tyndall_only_with_light_and_medium(kind):
    p=frame(mt_light_1=kind,traffic_headlight_strength=.8,mt_air_fog=56,mt_air_scatter=0)
    q=replace(p,mt_air_scatter=90)
    assert np.any(render(p)!=render(q))
    assert np.array_equal(render(replace(p,traffic_headlight_strength=0)),
                          render(replace(q,traffic_headlight_strength=0)))
    assert np.array_equal(render(replace(p,mt_air_fog=0)),render(replace(q,mt_air_fog=0)))


def test_wind_and_shutter_are_independent_of_camera_travel():
    p=frame(mt_air_rain=86,mt_camera_snow=55,mt_air_smoke=45)
    assert not p.mt_travel
    assert np.any(render(p)!=render(replace(p,mt_motion_ms=8)))
    assert np.any(render(p)!=render(replace(p,mt_wind_force=.65,mt_wind_angle=25)))


def test_cuda_comparison():
    from auto_annotation_tool.config import is_cuda_available
    if not is_cuda_available():pytest.skip('CUDA unavailable')
    for p in (frame(mt_air_dust=51,mt_air_rain=55,mt_air_fog=44,mt_depth='estimated',traffic_headlight_strength=.6),
              frame(mt_air_smoke=60,mt_camera_snow=80,mt_wind_force=.45,mt_camera_drops=61)):
        image,device=api._apply_mt_scene_postprocess_cuda(photograph(),p,seed=900,backend='cuda')
        assert any(stage in device for stage in ('OpenGL/MZ volume','CUDA/Torch volume'))
        # MZ shader transport/composition and the CUDA glass remap each have
        # independent byte rounding; their combined bound is three levels.
        assert np.max(cv2.absdiff(image,render(p)))<=3
        if p.mt_camera_drops:assert 'CUDA/Torch glass' in device
