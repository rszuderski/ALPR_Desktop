"""Causal tests for stamped plate geometry, material lighting and exposure."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_relief as relief
from auto_annotation_tool.synthetic_plates import render, plate_optics
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.plate_exposure import Exposure, projected_motion
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.training import dataset_augmentation as d
from auto_annotation_tool.training.augmentation_ranges import public_specs
from auto_annotation_tool.training.plate_scene_profile import CURRENT, SURFACE_V5, DETAIL_KEYS, scene_record
from auto_annotation_tool.training.procedural_preview_snapshot import procedural_preview_seed
from test_procedural_scene_view import camera, lights, profile
from test_procedural_preview_stage3a import sample_fixture


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU","ordinary",quality={"supersampling":2})


def test_each_stamp_uses_the_photographic_bezier_profile_without_segmentation(plate,monkeypatch):
    cap = Mock(wraps=d._formed_symbol_profile)
    monkeypatch.setattr(d,"_formed_symbol_profile",cap)
    d._build_contour_profile_surface(plate.working_masks[0].astype('f')/255,profile(dark_relief_strength=1.84))
    cap.assert_called_once()
    cap.reset_mock()
    def forbidden(*args, **kw):
        raise AssertionError("Synthetic glyphs already have paths")
    monkeypatch.setattr(d,"_build_solid_symbol_surface_mask",forbidden)
    q = profile(dark_relief_strength=1.84)
    formed = relief.formed(plate,q,77,{})
    assert cap.call_count==len(plate.masks)==len(formed.glyphs)
    for i,patch in enumerate(formed.glyphs):
        assert patch.name == str(i)+"-"+plate.reference["text"][i]
        assert patch.height_mm==pytest.approx(1.84) and len(patch.mesh.faces)>0
        assert patch.mesh.positions[...,2].min()==0
    z = formed.glyphs[4].mesh.positions[...,2]
    assert z[z.shape[0]//2,z.shape[1]//2]==0  # open centre of the zero
    def cross_section(preset,curve=None):
        p = replace(q,relief_profile_preset=preset,relief_profile_curve=curve or q.relief_profile_curve)
        part = relief.formed(plate,p,77,{}).glyphs[2]
        heights = part.mesh.positions[...,2]
        return heights[heights.shape[0]//2]
    rounded = cross_section("rounded")
    assert ((rounded>.07)&(rounded<1.78)).sum()>=5
    soft = cross_section("soft")
    assert np.abs(soft-rounded).max()>.2
    custom = cross_section("custom",d.relief_profile_curve_for_preset("soft"))
    np.testing.assert_allclose(custom, soft)


def test_shadow_crosses_the_I_when_the_lamp_crosses_the_plate(plate):
    formed = relief.formed(plate,profile(dark_relief_strength=1.84),77,{})
    x = formed.ground[...,0]
    middle = formed.glyphs[2].mesh.positions[...,0].mean()
    band = (abs(x-middle)<25)&(abs(formed.ground[...,1])<25)
    for direction in (-1,1):
        field = 1.-formed._transmission((direction*.64,0.,.19),.018)
        signed = np.average(x,weights=field*band)-middle
        assert direction*signed < -3.
    blank = relief.formed(plate,profile(),77,{})
    assert blank._transmission((-.64,0.,.19),.018).min()==1.


def test_rim_and_raised_head_cast_a_shadow_even_without_ink_relief(plate):
    a = relief.formed(plate,profile(strap_count=1,pressure_mm=0,strap_head=5,rim_mm=1.9),77,{})
    mask = a._transmission((-.42,0.,.17),.025)
    assert np.count_nonzero(mask<.5)>120
    assert a.crest>5


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_observer_lamps_apply_without_camera_switch_and_rear_is_not_lit(plate,device):
    back = create_backend(device)
    scene = Scene(plate,back)
    try:
        p = profile(night_strength=.94,dark_relief_strength=1.84)
        f = Frame(camera(),p,77,lights())
        dark = scene.draw(f)
        lit = scene.draw(replace(f,lights=lights(strength=.65)))
        assert lit.max()==255 and lit.mean()>dark.mean()+7
        assert all(src[2]>0 for src,*_ in scene.lights)
        red = replace(p,lamp1_enabled=True,lamp1_red=255,lamp1_green=0,lamp1_blue=0)
        only_left = scene.draw(replace(f,profile=red))
        # Compare increments so the blue-tinted viewport background cancels.
        delta = only_left.astype('i')-dark.astype('i')
        assert delta[...,0].mean()>7
        assert not delta[...,1:].any()
        both = scene.draw(replace(f,profile=replace(red,lamp2_enabled=True)))
        assert both[...,2].mean()>only_left[...,2].mean()
        assert scene.stats['mesh']==1
        rear = replace(f,view=camera(-90.))
        assert np.array_equal(scene.draw(rear),scene.draw(replace(rear,lights=lights(strength=.9))))
    finally:
        scene.close()
        back.close()


@pytest.mark.parametrize("layer",["mud","plate_snow","slush","plate_ice","plate_frost","plate_dust","plate_insects","water_spots"])
def test_deposits_follow_embossing_and_take_light_colour(plate,layer):
    setting = {layer:63} if layer!="mud" else dict(mud_mm=4.,mud_cover=38,mud_water=56)
    red = profile(**setting,night_strength=.91,dark_relief_strength=1.84,lamp1_enabled=True,
                  lamp1_green=0,lamp1_blue=0,lamp2_enabled=True,lamp2_green=0,lamp2_blue=0)
    blue = replace(red,lamp1_red=0,lamp1_blue=255,lamp2_red=0,lamp2_blue=255)
    model = relief.formed(plate,red,77,{})
    relief_z = model.sheet.positions[...,2]
    height = model.top.positions[...,2]-relief_z
    assert height.min()>=-.0001
    assert np.any((relief_z>1.) & (height>.01))
    a,b = [render.with_effects(plate,p,77) for p in (red,blue)]
    mask = cv2.resize(height,(a.image.shape[1],a.image.shape[0]))>.01
    assert a.image[...,2][mask].mean()>a.image[...,0][mask].mean()+3
    assert b.image[...,0][mask].mean()>b.image[...,2][mask].mean()+3
    assert np.array_equal(a.masks,b.masks)


def test_sparse_soil_is_real_geometry_and_wetness_affects_roughness(plate):
    p = profile(mud_mm=.5,mud_cover=3,mud_water=11)
    model = relief.formed(plate,p,77,{})
    patch, = model.elevations
    assert patch.name=="mud" and patch.height_mm==pytest.approx(.5)
    assert patch.mesh.normals[...,0].std()>.003
    def sample(water):
        q = replace(p,mud_water=water)
        return relief.formed(plate,q,77,{}).texture(plate.image,q,77,1,plate.masks[0]/255.)
    a, dry, _ = sample(0)
    b, wet, _ = sample(100)
    assert not np.array_equal(a,b) and wet[...,2].mean()<dry[...,2].mean()


def test_exposure_has_physical_extent_and_keeps_centre():
    p = profile(motion_kmh=36.,motion_ms=1.)
    shutter = projected_motion(p,(520,114),(256,64),np.eye(3),1)
    assert shutter.delta==pytest.approx((256/52,0))
    impulse = np.zeros((99,251,3),"uint8")
    impulse[49,125] = 255
    for vector in ((0.,8.),(8.,0.),(25.,-25.),(100.,0.)):
        image = Exposure(vector).integrate(impulse,(0,0,0))
        y,x = np.nonzero(image[...,0])
        assert x.mean()==pytest.approx(125,abs=.1) and y.mean()==pytest.approx(49,abs=.1)
        assert np.ptp(x)==pytest.approx(abs(vector[0]),abs=2)
        assert np.ptp(y)==pytest.approx(abs(vector[1]),abs=2)
    assert np.array_equal(Exposure((0.,0.)).integrate(impulse,(0,0,0)),impulse)


def test_swept_glyphs_and_stationary_glass(plate):
    p = profile(camera_drops=55,motion_kmh=36.,motion_ms=1.)
    a,b,c = [render.with_effects(plate,q,54) for q in
             (replace(p,motion_kmh=0.),p,replace(p,motion_direction=90.))]
    assert not np.array_equal(a.image,b.image)
    assert a.reference["scene"]["camera_mask_sha256"]==b.reference["scene"]["camera_mask_sha256"]
    assert np.array_equal(a.visibility['refraction'],b.visibility['refraction'])
    for original,lateral,vertical in zip(a.masks,b.masks,c.masks):
        x,y,u,v = render.tight_box(original)
        xx,yy,uu,vv = render.tight_box(lateral)
        assert xx<x and uu>u and (yy,vv)==(y,v)
        xx,yy,uu,vv = render.tight_box(vertical)
        assert yy<y and vv>v and (xx,uu)==(x,u)


@pytest.mark.parametrize('device',['cpu','gpu'])
def test_combined_preview_is_the_camera_output(tmp_path, device):
    backend = create_backend(device)
    try:
        with sample_fixture(tmp_path,backend,"car_single","TPI309UU","ordinary",2) as (base,path,_):
            p = profile(dark_relief_strength=1.84,motion_kmh=24,lamp1_enabled=True,lamp2_enabled=True,
                        night_strength=.75,mud_mm=.5,mud_cover=3,glass_dust=13,plate_dust=33)
            expected = render.with_effects(base,p,procedural_preview_seed(base,p),backend=backend)
            ok,reason,payload = d.preview_augmentation_image(path,p,procedural_backend=backend)
            assert ok,reason
            np.testing.assert_array_equal(payload["augmented_rgb"],expected.image[:,:,::-1])
    finally:
        backend.close()


def test_version_and_bundled_examples(tmp_path):
    p = profile(motion_kmh=36.,lamp2_enabled=True,glass_dust=18.,glass_insects=63.)
    old = replace(profile(),scene_version=SURFACE_V5)
    assert not set(scene_record(old)) & DETAIL_KEYS
    assert not DETAIL_KEYS & {s.key for s in public_specs("char",spatial=SURFACE_V5)}
    assert DETAIL_KEYS <= {s.key for s in public_specs("char",spatial=CURRENT)}
    path=d.save_augmentation_preset(p,"scene",destination=tmp_path/"scene.json")
    assert scene_record(d.load_augmentation_preset(path,target="char"))==scene_record(p)
    folder=Path(__file__).parents[1]/"auto_annotation_tool"/"assets"/"plate_scene_v6"
    manifest=json.loads((folder/"SOURCES.json").read_text("utf8"))
    from auto_annotation_tool.training.plate_scene_profile import SURFACE_V6
    assert manifest["version"]==SURFACE_V6
    for name,row in manifest["images"].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==row["sha256"]


def test_straps_are_closed_solids_and_cast_one_continuous_shadow(plate):
    p = profile(strap_count=1,strap_width=7.,strap_head=6.,strap_height=2.,strap_tail=25.,pressure_mm=0.)
    model = relief.formed(plate,p,77,{})
    assert [name for name,_ in model.parts]==["band","head","tail"]
    for _,obj in model.parts:
        edges = np.vstack([obj.faces[:,[0,1]],obj.faces[:,[1,2]],obj.faces[:,[2,0]]])
        _,counts = np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
        assert np.all(counts==2)
    src = (-.64,0.,.115)
    shadow = 1.-model._transmission(src,.035)
    clear = relief.formed(plate,replace(p,strap_material="translucent"),77,{})
    assert 0 < (1.-clear._transmission(src,.035)).sum() < shadow.sum()
    # Along the midline the body, away from the head, produces one connected shadow.
    row = shadow[len(shadow)//2]>.5
    assert np.count_nonzero(row[1:] & ~row[:-1])==1
    assert row.sum()>4
    # The protruding head also casts onto the band itself.
    part = model.parts[0][1]
    light = [(src,(0.,0.,0.),(1.,1.,1.),1.,.5,.035)]
    n = len(part.positions)//2
    pts=part.positions[:n,3,:].astype('f')*np.float32([1,-1,1])/model.dim[0]
    transmission=model.contact_shadows(pts,light)[0]
    assert transmission.min()<.25 and transmission.max()>.95


def test_recesses_bends_and_edges_modify_local_visibility(plate):
    for settings in (dict(rim_mm=2.8),dict(fold_mm=11.),dict(dent_mm=8.),
                     dict(bend_mm=-24.),dict(vertical_mm=-4.),dict(ripple_mm=3.)):
        model = relief.formed(plate,profile(**settings),33,{})
        # A shallow concavity has no cast shadow until the source drops
        # below its tangent. An above-tangent reference must remain clear.
        src = (.8,.26,.061)
        if "bend_mm" in settings:
            assert model._transmission((-.8,0.,.061),.012).min()>.88
            src = (-1.3,0.,.04)
        elif "vertical_mm" in settings:
            src = (0.,-.7,.04)
        blocked = int(np.sum(model._transmission(src,.012)<.88))
        assert blocked>12, (settings,blocked)
        assert np.std(model.top.normals[...,0])+np.std(model.top.normals[...,1])>.001


def test_separate_gloss_channels_and_fixed_geometry(plate):
    p = profile(night_strength=.95,traffic_headlight_strength=.074,
                traffic_headlight_source_world_x=.125,traffic_headlight_source_world_y=.082,
                traffic_headlight_source_world_z=.85,traffic_headlight_target_world_x=0.,
                traffic_headlight_target_world_y=.0,traffic_headlight_1_cone=1.65,
                traffic_headlight_1_source_radius=.043,dark_relief_strength=1.84)
    model = relief.formed(plate,p,77,{})
    ink = np.maximum.reduce(plate.working_masks).astype("f")/255
    def texture(q):
        return model.texture(plate.working_image,q,77,2,ink)
    base,matte,_=texture(p)
    for name in ('gloss','ink_gloss'):
        q = replace(p,**{name:100.})
        rgb,rough,_ = texture(q)
        assert np.array_equal(base,rgb)
        selected = ink==1 if name=="ink_gloss" else ink==0
        assert np.all(rough[...,2][selected]<matte[...,2][selected])
        assert np.all(rough[...,2][~selected]==matte[...,2][~selected])
    p=replace(p,strap_count=1,strap_x=51.,strap_width=11.,strap_height=1.4,pressure_mm=0.)
    a,b=[render.with_effects(plate,replace(p,strap_gloss=level),73) for level in (0.,100.)]
    assert np.array_equal(a.visibility['opaque'],b.visibility['opaque'])
    assert np.array_equal(a.masks,b.masks)
    assert cv2.absdiff(a.image,b.image).max()>25


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_specular_lobe_moves_when_observer_rotates(plate,device):
    backend = create_backend(device)
    scene = Scene(plate,backend)
    try:
        p = profile(night_strength=.9,gloss=100,ink_gloss=100)
        lamp = ((0.,0.,1.),(0.,0.,0.),(1.,1.,1.),.05,1.2,.03)
        f = Frame(camera(),p,52,(lamp,*lights()[:2]))
        a = scene.draw(f)
        initial = scene.mesh
        b = scene.draw(replace(f,view=camera(86.,0.)))
        assert initial is scene.mesh
        assert a.max() > 210 and b.max()>210
        centroids=[]
        for img in (a,b):
            y,x = np.nonzero(img[...,0]>200)
            centroids.append(y.mean())
        assert abs(centroids[1]-centroids[0])>8
    finally:
        scene.close()
        backend.close()
