"""Stationary and moving procedural plates in lit 3D precipitation."""
from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_air, plate_optics, plate_relief, precipitation, render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.training.plate_scene_profile import CURRENT,SURFACE_V7,scene_record
from auto_annotation_tool.training.augmentation_ranges import public_specs
from test_procedural_scene_view import camera,profile


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU","ordinary",quality={"supersampling":2})


@pytest.mark.parametrize("snow",[False,True])
def test_same_world_centres_longer_traces_wind_gravity_and_depth(snow):
    p=profile(camera_snow=85.,air_rain=85.,motion_ms=1.,dirt_flow_wind_strength=0.)
    xyz,travel,_,_=precipitation.particles(p,77,520,snow)
    assert np.ptp(xyz[:,2])>1.
    assert (travel[:,1]<0).all()
    duplicate,long,_,_=precipitation.particles(replace(p,motion_ms=5.),77,520,snow)
    assert np.array_equal(xyz,duplicate)
    assert np.allclose(long,5.*travel)
    for angle,sign in ((0.,1.),(-180.,-1.)):
        _,wind,_,_=precipitation.particles(replace(p,dirt_flow_air_angle=angle,
                                                   dirt_flow_wind_strength=.94),77,520,snow)
        assert np.mean(wind[:,0])*sign>0.
    assert not np.array_equal(precipitation.particles(p,78,520,snow)[0],xyz)
    other=precipitation.particles(p,77,520,not snow)[1]
    assert (np.mean(travel[:,1])>np.mean(other[:,1]))==snow


@pytest.mark.parametrize("key",["air_rain","camera_snow"])
def test_wet_volume_reacts_to_every_source_in_xyz(plate,key):
    p=profile(**{key:80.},night_strength=.97,lamp1_enabled=True,lamp2_enabled=True)
    m=plate_relief.formed(plate,p,77,{})
    lights=m.lighting(p,plate_optics.emitters(p,(64,256),include_disabled=True))
    for i,(src,end,_,_,angle,radius) in enumerate(lights):
        # One point on each lamp axis and a source without output.
        xyz=np.float32([np.float32(src)*.41+np.float32(end)*.59])
        eye=np.float32([[0.,0.,1.]])
        medium=plate_air._medium(p,77,114/520)
        values=[]
        for rgb in [(1.,0.,0.),(0.,0.,1.)]:
            selected=[(*beam[:3],0.,*beam[4:]) for beam in lights]
            selected[i]=(src,end,rgb,.75,angle,radius)
            depths=plate_air.incident(p,77,114/520,selected)
            color,_=precipitation._light(p,xyz,eye,selected,depths,medium,key=="camera_snow",np.float32([.5]))
            values.append(color[0])
        assert values[0][0]>values[0][2]+.03
        assert values[1][2]>values[1][0]+.03
    short=render.with_effects(plate,p,77)
    long=render.with_effects(plate,replace(p,motion_ms=5.),77)
    info=short.reference["scene"]
    assert info["air"]["snow_count" if key=="camera_snow" else "rain_count"]>5
    assert "exposure" not in info and info["air"]["shutter_ms"]==1.
    assert np.array_equal(short.masks,plate.masks)
    assert short.visibility["attenuation"].max()>.05
    assert not short.visibility["refraction"].any()
    assert np.count_nonzero(cv2.absdiff(short.image,long.image)>1)>50
    assert np.array_equal(short.image,render.with_effects(plate,p,77).image)


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_particle_observer_rotates_and_releases_resources(plate,device):
    p=profile(air_rain=85.,camera_snow=62.,night_strength=.89,lamp1_enabled=True)
    backend=create_backend(device)
    s=Scene(plate,backend)
    try:
        f=Frame(camera(),p,77,tuple(plate_optics.emitters(p,(64,256),include_disabled=True)))
        view=s.draw(f)
        side=s.draw(replace(f,view=camera(47.,13.)))
        assert np.array_equal(s.draw(f),view)
        assert np.mean(cv2.absdiff(side,view))>2.
        if device=="gpu":
            assert s.stats["particle_draws"]==s.stats["reads"]==s.stats["frames"]==3
        moving=s.draw(replace(f,profile=replace(p,motion_kmh=35.,camera_drops=34.)))
        assert not np.array_equal(moving,view)
        assert not s.gpu_air and len(s.air[2])>0
    finally:
        s.close()
        if device=="gpu":
            assert backend.allocated_bytes==0
        backend.close()


def test_v7_keeps_archived_snow_and_photographic_rain_stays_separate():
    p=profile(camera_snow=82.)
    old=replace(p,scene_version=SURFACE_V7)
    assert not precipitation.active(old) and not plate_air.enabled(old)
    assert precipitation.active(p) and plate_air.enabled(p)
    assert "air_rain" not in scene_record(old)
    assert "air_rain" not in {s.key for s in public_specs("plate")}
    specs={s.key:s for s in public_specs("char",spatial=CURRENT)}
    assert "air_rain" in specs and "rain_strength" not in specs
    assert not specs["motion_ms"].requires
    assert {s.key for s in public_specs("plate")} >= {"rain_strength"}
    from auto_annotation_tool.gui.z4_plate_scene_ui import guide,_EXAMPLES
    folder=Path(__file__).parents[1]/"auto_annotation_tool"/"assets"/"plate_scene_v8"
    source=json.loads((folder/"SOURCES.json").read_text("utf8"))
    for key in ("air_rain","camera_snow","air_direction","camera_drops"):
        for stem,_ in _EXAMPLES[guide(key)]:
            assert stem+".png" in source["images"]
