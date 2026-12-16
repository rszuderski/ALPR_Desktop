"""Visible and physical contracts for the V8 glass, air and fill light."""
from dataclasses import replace
import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_air, plate_optics, glass_water, render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.training.plate_scene_profile import SURFACE_V7
from auto_annotation_tool.training.augmentation_ranges import unavailable_reason, public_specs
from test_procedural_scene_view import camera, profile


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU","ordinary",quality={"supersampling":2})


def test_contact_smoothly_joins_without_an_internal_meniscus():
    pool=np.zeros((80,170),"f")
    for x in (67,102):
        glass_water._patch(pool,x,40,38,27,0.,1.)
    nx,ny,r=glass_water._surface(pool,1.)
    assert np.min(r[40,67:103])>26
    assert np.abs(nx[40,84:86]).max()<.03
    assert nx[40,45]<-.05 and nx[40,124]>.05
    assert np.isfinite(ny).all()


@pytest.mark.parametrize("seed",[77,109,312,654,853])
def test_one_control_supports_beads_and_large_contiguous_lenses(seed):
    def measure(amount):
        _,mask,normal,hit,bent=glass_water.lenses((128,512),amount,seed)
        assert np.isfinite(normal).all()
        assert not bent[~hit].any()
        assert np.mean(bent[mask>.6])>.88
        n,_,cc,_ = cv2.connectedComponentsWithStats((mask>.5).astype("uint8"))
        return n-1,cc[1:,-1].max()/mask.size,mask
    small,sm,mask=measure(.2)
    _,big,full=measure(1.)
    assert small>8 and sm<.04
    assert big>.28 and full.mean()>mask.mean()*3.
    assert np.array_equal(full,measure(1.)[2])


def test_lens_position_is_independent_of_resolution_and_camera_pose(plate):
    p=profile(camera_drops=84.,mz_work_area_mode="original")
    small=plate_optics._beads((64,256),p,77,1)
    large=plate_optics._beads((256,1024),p,77,4)
    assert np.mean(abs(cv2.resize(large[1],(256,64),interpolation=cv2.INTER_AREA)-small[1]))<.04
    a=render.with_effects(plate,p,77)
    b=render.with_effects(plate,replace(p,geometry_translate_x=-.055),77)
    assert a.image.shape==b.image.shape
    assert np.array_equal(a.visibility['refraction'],b.visibility['refraction'])
    assert np.array_equal(a.masks,plate.masks)
    assert render.evaluate_quality(a)["status"]=="rejected"
    assert np.array_equal(a.image,render.with_effects(plate,p,77).image)
    assert not np.array_equal(a.image,render.with_effects(plate,replace(p,scene_version=SURFACE_V7),77).image)


@pytest.mark.parametrize("kind",["air_fog","air_dust","air_smoke"])
def test_wind_moves_and_deforms_each_volume_not_only_the_display(kind):
    q=profile(**{kind:58.},air_phase=44.)
    def density(angle,force):
        p=replace(q,dirt_flow_air_angle=angle,dirt_flow_wind_strength=force)
        return plate_air._extinction(plate_air._medium(p,77,114/520))
    calm=density(0.,0.)
    assert np.array_equal(calm,density(117.,0.))
    left,right,up,down=[density(angle,.94) for angle in (-180.,0.,90.,-90.)]
    def centroid(vol,axis):
        line=vol.sum(axis=tuple(d for d in range(3) if d!=axis))
        return np.dot(np.arange(len(line)),line)/line.sum()
    assert centroid(left,2)<centroid(right,2)
    assert centroid(down,1)<centroid(up,1)
    # The wake broadens and curls with depth, rather than translating rigidly.
    assert not np.allclose(calm.sum(axis=(1,2)),right.sum(axis=(1,2)))
    assert np.mean(abs(density(0.,.24)-right))>.008
    assert np.array_equal(right,density(0.,.94))
    legacy=replace(q,scene_version=SURFACE_V7)
    assert plate_air.wind(legacy)==(0.,0.)
    wind=[s for s in public_specs("char",spatial=q.scene_version) if s.group=="wind"]
    assert wind and not any(unavailable_reason(s,q) for s in wind)


@pytest.mark.parametrize("strength",[.08,.72,1.])
def test_temperature_survives_daylight_clipping(plate,strength):
    p=profile(night_light_strength=strength)
    white=plate.image.min(axis=2)>222
    def rgb(value):
        out=render.with_effects(plate,replace(p,night_light_warmth=value),77)
        return out.image[white,::-1].mean(axis=0)
    cold,neutral,warm=[rgb(v) for v in (0.,.5,1.)]
    assert cold[2]>cold[0]+15 and warm[0]>warm[2]+15
    assert cold[0]<neutral[0] and warm[2]<neutral[2]
    assert np.ptp(neutral)<8


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_observer_wind_light_and_water_do_not_rebuild_solid(plate,device):
    p=profile(camera_drops=64.,air_dust=48.,night_light_strength=.62)
    back=create_backend(device)
    s=Scene(plate,back)
    try:
        f=Frame(camera(),p,77,tuple(plate_optics.emitters(p,(64,256),include_disabled=True)))
        cold=s.draw(replace(f,profile=replace(p,night_light_warmth=0.)))
        mask=s.glass["mask"]
        warm=s.draw(replace(f,profile=replace(p,night_light_warmth=1.)))
        assert cold[...,2].mean()>cold[...,0].mean()
        assert warm[...,0].mean()>warm[...,2].mean()
        other=s.draw(replace(f,profile=replace(p,night_light_warmth=1.,dirt_flow_air_angle=152.)))
        assert cv2.absdiff(other,warm).mean()>.5
        assert s.glass["mask"] is mask and s.stats["mesh"]==1
    finally:
        s.close()
        if device=="gpu":
            assert back.allocated_bytes==0
        back.close()


def test_zero_base_temperature_preserves_local_lamp_rgb(plate):
    p=profile(traffic_headlight_strength=.45,night_strength=.54,lamp1_enabled=True)
    cold,warm=[replace(p,night_light_warmth=v) for v in (0.,1.)]
    assert plate_optics.emitters(cold,(64,256))[0][2]==plate_optics.emitters(warm,(64,256))[0][2]
    assert np.array_equal(render.with_effects(plate,cold,77).image,render.with_effects(plate,warm,77).image)
