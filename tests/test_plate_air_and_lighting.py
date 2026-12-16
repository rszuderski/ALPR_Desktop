"""Procedural V7. Compare controlled pairs with the same plate and seed."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_air, plate_relief, render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.plate_deposits import deposits
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.training import dataset_augmentation as engine
from auto_annotation_tool.training.augmentation_ranges import public_specs
from auto_annotation_tool.training.plate_scene_profile import (
    AIR_KEYS, CURRENT, SURFACE_V6, current_scene, lamp_layout, scene_record)
from test_procedural_scene_view import camera, lights, profile


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU","ordinary")


@pytest.mark.parametrize("kind,text,expected,count", [
    ("car_single","TPI309UU","pair",2), ("car_double","WI5404R","mini",4),
    ("car_reduced","W1A1","mini",4), ("motorcycle","SBI8K88","rear",1),
    ("moped","SBI8K88","rear",1)])
def test_resolve_at_render_time_not_when_editor_opens(kind,text,expected,count):
    base = render.render_clean(text,"ordinary",geometry=kind)
    p = profile(night_strength=.95)
    model = plate_relief.formed(base,p,77,{})
    assert lamp_layout(p,kind)==expected
    assert not any(row[3] for row in model.lighting(p,()))
    lit = replace(p,lamp1_enabled=True,lamp2_enabled=True)
    local = model.lighting(lit,())[3:]
    assert len(local)==count and all(src[2]>dst[2] and src[1]>dst[1] and energy>0
                                    for src,dst,_,energy,*_ in local)
    assert np.mean([row[0][0] for row in local])==pytest.approx(0.,abs=1.e-6)
    result = render.with_effects(base,lit,77)
    assert result.reference["scene"]["lighting"]["layout"]==expected
    assert result.image.mean()>render.with_effects(base,p,77).image.mean()+24
    other = replace(lit,double_layout="frame")
    if kind!="car_double":
        assert local==model.lighting(other,())[3:]
    else:
        frame = model.lighting(other,())[3:]
        assert len(frame)==7
        assert np.ptp([row[0][0] for row in frame])>.8
        edges = np.r_[0:42,214:256]
        assert render.with_effects(base,other,77).image[:,edges].mean()>result.image[:,edges].mean()+10
    bolts = model.lighting(replace(lit,lamp_layout="bolts"),())[3:]
    assert len(bolts)==2 and bolts[0][-1]*model.dim[0]==pytest.approx(3.)


def test_versions_ranges_and_layout_roundtrip(tmp_path):
    p = profile(lamp1_enabled=True, double_layout="frame", air_tint=-62., air_fog=15.,
                air_dust=24., air_smoke=17., air_direction=35., air_phase=28., air_scatter=83.)
    saved = engine.save_augmentation_preset(p,"scene",destination=tmp_path/"scene.json")
    assert scene_record(engine.load_augmentation_preset(saved,target="char"))==scene_record(p)
    assert AIR_KEYS <= {s.key for s in public_specs("char",spatial=CURRENT)}
    for specs in (public_specs("char",spatial=SURFACE_V6), public_specs("plate"),public_specs("char")):
        assert not AIR_KEYS.intersection(s.key for s in specs)
    for values in (dict(air_fog=101),dict(air_direction=-1),dict(air_smoke=np.nan),
                   dict(lamp_layout="old"),dict(double_layout="bolts")):
        with pytest.raises(ValueError):
            profile(**values)
    old = replace(profile(lamp2_enabled=True),scene_version=SURFACE_V6)
    data = scene_record(old)
    assert not data.keys() & (AIR_KEYS | {"lamp_layout","double_layout"})
    assert engine.augmentation_profile_from_mapping(data)==old
    assert lamp_layout(old,"motorcycle")==lamp_layout(current_scene(old),"motorcycle")=="pair"
    assert not profile(air_direction=18.,air_phase=15.,air_tint=60.,air_scatter=36.).active()


@pytest.mark.parametrize("layer",["air_fog","air_dust","air_smoke"])
def test_wake_varies_by_location_and_phase_even_after_stopping(plate,layer):
    p = profile(**{layer:78},motion_kmh=0.,air_direction=20.)
    a = render.with_effects(plate,p,77,sample_variation=False,include_debug=True)
    b = render.with_effects(plate,p,77,sample_variation=False)
    assert np.array_equal(a.image,b.image)
    assert np.array_equal(a.masks,b.masks)
    att = a.visibility["attenuation"]
    per_char = [att[m>128].mean() for m in a.masks]
    assert np.ptp(per_char)>.13
    assert not a.visibility["opaque"].any() and not a.visibility["refraction"].any()
    assert "exposure" not in a.reference["scene"]
    stages = a.reference["rasterization"]["pipeline"]
    assert stages.index("participating_medium")<stages.index("camera_medium")
    for q,seed in [(p,28),(replace(p,air_direction=180),77),(replace(p,air_phase=87),77)]:
        other = render.with_effects(plate,q,seed,sample_variation=False)
        assert np.mean(abs(att-other.visibility["attenuation"]))>.015
        assert np.array_equal(other.masks,a.masks)


def test_dust_colour_changes_only_air_scattering(plate):
    p = profile(air_dust=87.,air_tint=-100.)
    a,b = [render.with_effects(plate,q,77) for q in (p,replace(p,air_tint=100.))]
    assert a.image[:,:,0].mean()>b.image[:,:,0].mean()
    assert a.image[:,:,2].mean()<b.image[:,:,2].mean()
    assert np.array_equal(a.visibility["attenuation"],b.visibility["attenuation"])
    assert np.array_equal(render.with_effects(plate,replace(p,air_dust=0.,air_scatter=100.),77).image,plate.image)


@pytest.mark.parametrize("layout",["pair","mini","rear","bolts","frame"])
def test_scatter_from_every_emitter_is_directional_and_coloured(plate,layout):
    p = profile(lamp_layout=layout,lamp1_enabled=True,lamp2_enabled=True,
                air_fog=40.,air_dust=36.,air_smoke=16.,air_scatter=100.,night_strength=.98)
    m = plate_relief.formed(plate,p,77,{})
    sources = m.lighting(p,lights(strength=.65))
    def run(profile,beams):
        return plate_air.transport(profile,77,114/520,(128,32),beams,
                 geometry={"input_size":(128,32),"output_size":(128,32),"matrix":np.eye(3)})
    baseline, dark = run(p,[])
    without, off = run(replace(p,air_scatter=0),sources)
    assert np.array_equal(baseline,without) and np.array_equal(off,dark)
    for i,beam in enumerate(sources):
        row = (*beam[:2],(1.,0.,0.),*beam[3:])
        only = [(*b[:3],0.,*b[4:]) for b in sources]
        only[i] = row
        att, image = run(p,only)
        assert np.array_equal(baseline,att)
        assert np.array_equal(image[...,:2],dark[...,:2])
        assert (image[...,2]-dark[...,2]).max()>.0001
    if layout=="pair":
        left = [((-.36,0.,.75),(-.34,0.,0.),(1.,1.,1.),.4,.15,.02)]
        right = [((.36,0.,.75),(.34,0.,0.),(1.,1.,1.),.4,.15,.02)]
        for beam,side in ((left,-1),(right,1)):
            change = run(p,beam)[1]-dark
            assert np.sign(change.sum(axis=(0,2)).argmax()-64)==side


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_observer_relights_without_moving_wake_or_deposits(plate,device):
    backend = create_backend(device)
    scene = Scene(plate,backend)
    try:
        p = profile(air_fog=48.,air_dust=65.,night_strength=.95,plate_dust=40.,
                    lamp1_enabled=True,lamp_layout="frame",air_scatter=0.)
        frame = Frame(camera(),p,77,lights(strength=.22))
        plain = scene.draw(frame)
        depths = scene.light_depths
        through = scene.air[1][0].copy() if device=="cpu" else None
        lit = replace(frame,profile=replace(p,air_scatter=100.))
        image = scene.draw(lit)
        assert len(scene.lights)==10 and image.mean()>plain.mean()+1.
        assert all(a is b for a,b in zip(depths,scene.light_depths))
        if device=="cpu":
            assert np.array_equal(through,scene.air[1][0])
        assert np.array_equal(image,scene.draw(lit))
        tilted = scene.draw(replace(lit,view=camera(52.,15.)))
        assert not np.array_equal(image,tilted)
        if device=="cpu":
            assert not np.array_equal(through,scene.air[1][0])
        else:
            assert scene.stats["volume_passes"]==scene.stats["reads"]==scene.stats["frames"]==4
            assert scene.air is None
        assert scene.stats["mesh"]==1
    finally:
        scene.close()
        if device=="gpu":
            assert backend.allocated_bytes==0
        backend.close()


def test_three_dimensional_density_blocks_light_on_both_paths(plate):
    p = profile(air_fog=62.,night_strength=.94,lamp1_enabled=True)
    m = plate_relief.formed(plate,p,77,{})
    beams = m.lighting(p,lights(strength=.65))
    depths = plate_air.incident(p,77,m.dim[1]/m.dim[0],beams)
    assert len(depths)==5 and depths[4] is None
    assert np.ptp(depths[0][:,21,28])>.1
    assert np.ptp(depths[0][0,:,:])>.1
    assert (depths[0]>=0).all() and (depths[3]>=0).all()
    dry,wet = m.shadows(beams),m.shadows(beams,depths)
    for k in (0,1,2,3):
        assert np.all(wet[k]<=dry[k]) and wet[k].mean()<dry[k].mean()
    assert np.array_equal(dry[4],wet[4])
    assert plate_air._phase(1.,.4)>plate_air._phase(0.,.4)>plate_air._phase(-1.,.4)
    assert plate_air._phase(1.,0.)==plate_air._phase(-1.,0.)


def test_volume_is_visible_in_profile_even_with_zero_projected_sheet_area(plate):
    p = profile(air_fog=46.,air_dust=35.,night_strength=.98,air_scatter=95.)
    beams = (((-.38,.14,.67),(.10,-.01,0.),(1.,.51,.19),.81,.16,.017),
             ((.42,-.036,.73),(-.07,0.,0.),(.36,.67,1.),.78,.14,.014),lights()[0])
    pair = []
    for device in ("cpu","gpu"):
        backend = create_backend(device)
        scene = Scene(plate,backend)
        try:
            frame = Frame(camera(0.),p,77,beams)
            lit = scene.draw(frame)
            unlit = scene.draw(replace(frame,profile=replace(p,air_scatter=0.)))
            extra = cv2.subtract(lit,unlit)[:165]
            assert extra[:,:310,0].max()>15 and extra[:,360:,2].max()>15
            assert np.count_nonzero(extra.max(axis=2)>12)>500
            pair.append(extra)
        finally:
            scene.close()
            backend.close()
    assert cv2.absdiff(*pair).mean()<6


def test_changing_light_does_not_change_qc_transmission_or_motion(plate):
    p = profile(air_fog=42.,air_smoke=12.,air_dust=26.,air_scatter=0.,night_strength=.94,
                motion_kmh=32.,lamp1_enabled=True,lamp2_enabled=True)
    a,b = [render.with_effects(plate,q,77) for q in (p,replace(p,air_scatter=100.))]
    assert b.image.mean()>a.image.mean() and np.array_equal(a.masks,b.masks)
    assert np.array_equal(a.visibility["attenuation"],b.visibility["attenuation"])
    stages = a.reference["rasterization"]["pipeline"]
    assert stages.index("global_shutter_motion")<stages.index("participating_medium")
    assert a.reference["scene"]["air"]==b.reference["scene"]["air"]


def test_gpu_clear_air_unlit_billows_and_moving_plate_do_not_reuse_wrong_pass(plate):
    backend = create_backend("gpu")
    scene = Scene(plate,backend)
    try:
        p = profile(air_fog=40.,air_smoke=63.)
        frame = Frame(camera(),p,77,lights())
        fog = scene.draw(frame)
        assert scene.stats["volume_passes"]==1
        clean = scene.draw(replace(frame,profile=profile()))
        assert np.mean(cv2.absdiff(fog,clean))>6.
        moving = replace(p,motion_kmh=32)
        scene.draw(replace(frame,profile=moving))
        assert scene.air is not None and not scene.gpu_air
        assert scene.stats["volume_passes"]==1
        assert np.array_equal(fog,scene.draw(frame))
        assert scene.stats["volume_passes"]==2
        assert scene.stats["reads"]==4
    finally:
        scene.close()
        backend.close()


def test_model_input_and_visibility_are_independent_of_observer(plate):
    p = profile(air_fog=38.,air_dust=24.,air_smoke=15.,air_tint=60.,night_strength=.77,
                motion_kmh=18.,dark_relief_strength=1.6,strap_count=1,strap_x=18.,
                lamp1_enabled=True,lamp_layout="mini",glass_insects=35.,plate_dust=27.)
    a = render.with_effects(plate,p,77,sample_variation=False,include_debug="surface")
    backend = create_backend("gpu")
    scene = Scene(plate,backend)
    try:
        scene.draw(Frame(camera(27.),p,77,lights()))
        scene.draw(Frame(camera(-54.),replace(p,motion_kmh=0.),12,lights(strength=.92)))
    finally:
        scene.close()
        backend.close()
    b = render.with_effects(plate,p,77,sample_variation=False)
    assert np.array_equal(a.image,b.image)
    assert np.array_equal(a.masks,b.masks)
    assert all(np.array_equal(a.visibility[k],b.visibility[k]) for k in a.visibility)
    assert a.reference["scene"]["lighting"]["layout"]=="mini"
    assert len(a.reference["scene"]["light_optical_depth_sha256"])==7


@pytest.mark.parametrize("surface",["glass","plate"])
def test_impacts_are_varied_raised_and_sometimes_rust_coloured(surface):
    mask, height, tone = deposits((171,780),77,surface,95.,0.,1.5)
    _,_,stats,_ = cv2.connectedComponentsWithStats((height>.10).astype("uint8"))
    area = stats[1:,cv2.CC_STAT_AREA]
    assert len(area)>5 and max(area)>6*min(area)
    rust = (tone[:,:,2]>106)&(tone[:,:,1]<61)&(mask>.31)
    assert 4<rust.sum()<np.count_nonzero(mask>.31)*.55
    assert np.array_equal(mask,deposits((171,780),77,surface,95.,0.,1.5)[0])
    assert not np.array_equal(mask,deposits((171,780),78,surface,95.,0.,1.5)[0])


def test_powder_collects_on_rim_and_stays_translucent(plate):
    opacity,_,_ = deposits((160,720),77,"plate",0.,80.,1.38)
    assert opacity[:7].mean()>opacity[50:100].mean()+.06
    assert opacity.max()<.91 and opacity.std()>.08
    result = render.with_effects(plate,profile(plate_dust=65.),77)
    assert not result.visibility["opaque"].any()
    assert result.visibility["attenuation"].mean()>.1


def test_examples_match_version_and_every_air_control_has_help():
    from auto_annotation_tool.gui.z4_plate_scene_ui import guide, _EXAMPLES, SCENE_GUIDE, _SURFACE_HELP
    folder = Path(__file__).parents[1]/"auto_annotation_tool"/"assets"/"plate_scene_v7"
    catalogue = json.loads((folder/"SOURCES.json").read_text("utf8"))
    from auto_annotation_tool.training.plate_scene_profile import SURFACE_V7, SURFACE_V8
    assert catalogue["version"]==SURFACE_V7
    for name,row in catalogue["images"].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==row["sha256"]
    for key in (*AIR_KEYS,"lamp_layout","double_layout","plate_dust","glass_insects"):
        topic = guide(key)
        assert SCENE_GUIDE[topic] and topic!="damage"
        selected = catalogue
        if topic in _SURFACE_HELP:
            selected = json.loads((folder.parent/"plate_scene_v8"/"SOURCES.json").read_text("utf8"))
            assert selected["version"]==SURFACE_V8
        assert all(name+".png" in selected["images"] for name,_ in _EXAMPLES[topic])
