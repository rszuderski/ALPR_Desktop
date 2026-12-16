"""Observer/capture separation, UV alignment and v3 replay boundaries."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import random

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene, View, ViewSession, surface_point, surface_uv
from auto_annotation_tool.training import dataset_augmentation as d
from auto_annotation_tool.training.augmentation_ranges import public_specs
from auto_annotation_tool.training.plate_scene_profile import (
    current_scene, PREVIOUS, CURRENT, scene_record,
)
from auto_annotation_tool.gui.z4_plate_scene_ui import migration_rows


def camera(degrees=90., yaw=0.):
    a,b = np.deg2rad([degrees,yaw])
    c,s = np.cos(a),np.sin(a)
    k,j = np.cos(b),np.sin(b)
    return View.fitted((672,392),((k,-j,0.),(c*j,c*k,-s),(s*j,s*k,c)),.25)


def profile(**values):
    return current_scene(d.AugmentationProfile(task_target="char",randomness_mode="fixed",
                                              night_light_strength=0.,dark_relief_strength=0.), **values)


def lights(x=-.29, strength=0.):
    lamp = ((x,.04,.95),(.08,0.,0.),(1.,.88,.54),strength,.33,.06)
    return (lamp,)*3


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("SBI8K88","ordinary",quality={"supersampling":2},seed=31)


def test_current_and_legacy_material_owners():
    keys = {"plate_reflect_gradient_strength","contour_detection_sensitivity"}
    specs = public_specs("char",spatial=CURRENT)
    assert not keys & {key for spec in specs for key in spec.fields}
    assert not [s for s in specs if s.group == "relief"]
    assert keys <= {s.key for s in public_specs("char")}
    assert keys <= {s.key for s in public_specs("char",spatial=PREVIOUS)}
    legacy = replace(profile(bend_mm=14.), scene_version=PREVIOUS,
                     contour_detection_sensitivity=.9,plate_reflect_gradient_strength=.3)
    record = scene_record(legacy)
    assert d.augmentation_profile_from_mapping(record) == legacy
    assert len(migration_rows(legacy)) == 2
    with pytest.raises(ValueError):
        current_scene(legacy)
    migrated = current_scene(legacy,discard_conflicts=True)
    assert not keys & set(scene_record(migrated))
    assert scene_record(legacy) == record
    assert migrated.bend_mm == 14. and migrated.scene_version == CURRENT


@pytest.mark.parametrize("bend", [-23.5,0.,23.5])
def test_handler_moves_only_the_selected_light(plate,bend):
    scene = Scene(plate,create_backend("cpu"))
    p = profile(bend_mm=bend)
    try:
        for view in (camera(),camera(56.,-18.),camera(0),camera(0,90)):
            scene.prepare(Frame(view,p,73,lights()))
            mesh = scene.mesh
            corners = [view.project(surface_point(mesh,scene.dim,u,v)) for u,v in ((0,0),(1,0),(1,1),(0,1))]
            for pixel in ((3,185),(662,184),(352,5),(354,389)):
                xyz = view.drag((.1,0.,.95),pixel)
                assert np.allclose(view.project(xyz),pixel)
                scene.prepare(Frame(view,p,73,lights(xyz[0],.6)))
                assert mesh is scene.mesh
                assert corners == [view.project(surface_point(mesh,scene.dim,u,v)) for u,v in ((0,0),(1,0),(1,1),(0,1))]
        for view in (camera(),camera(47.,13.)):
            point = view.project(surface_point(mesh,scene.dim,.67,.43))
            assert np.allclose(surface_uv(mesh,scene.dim,view,point,(.5,.5)),(.67,.43),atol=.0002)
        assert scene.stats["mesh"] == scene.stats["ink"] == 1
    finally:
        scene.close()


def test_source_masks_are_not_rediscovered(plate,monkeypatch):
    spy = Mock(wraps=d._build_symbol_contour_height_map)
    monkeypatch.setattr(d,"_build_symbol_contour_height_map",spy)
    p = profile(bend_mm=18.,dark_relief_strength=.5,traffic_headlight_strength=.6,
                rain_strength=.38,rain_edge_mist_strength=.3)
    out = render.with_effects(plate,p,99,include_debug="surface")
    change = render.with_effects(plate,replace(p,traffic_headlight_strength=.3),99,include_debug="surface")
    assert not np.array_equal(out.image,change.image)
    assert np.array_equal(out.masks,change.masks)
    spy.assert_not_called()


def test_capture_parallax_changes_projected_masks_not_observer(plate):
    p = profile(bend_mm=23.5)
    near = replace(p,scene_camera_z=.75)
    a = render.with_effects(plate,p,72,include_debug="surface")
    b = render.with_effects(plate,near,72,include_debug="surface")
    fresh = render.with_effects(plate,near,72)
    assert not np.array_equal(a.masks,b.masks)
    assert np.array_equal(b.masks,fresh.masks)
    assert not np.array_equal(a.image,b.image)
    assert a.reference["glyphs"] != b.reference["glyphs"]
    view = camera(56.)
    scene = Scene(plate,create_backend("cpu"))
    scene.prepare(Frame(view,p,72,lights()))
    before = scene.mesh
    scene.prepare(Frame(view,near,72,lights()))
    assert scene.mesh is before


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_oblique_texture_and_mask_follow_uv(plate,device):
    try:
        backend = create_backend(device)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    # These synthetic fiducials live only in this test, never in the generator.
    texture = np.zeros_like(plate.working_image)
    h,w = texture.shape[:2]
    marks = [(w//4,h//3),(w//2,h//2),(w*3//4,h*2//3)]
    for x,y in marks:
        texture[y-3:y+3,x-3:x+3,2]=255
    marked = replace(plate,working_image=texture)
    scene = Scene(marked,backend)
    try:
        for bend in (0.,23.5):
            for view in (camera(),camera(51.,17.)):
                f = Frame(view,profile(bend_mm=bend),73,lights())
                pixels = scene.draw(f)
                n,_,_,centers = cv2.connectedComponentsWithStats((pixels[:,:,0]>150).astype("uint8"))
                assert n == 4
                for x,y in marks:
                    point = view.project(surface_point(scene.mesh,scene.dim,x/w,y/h))
                    assert np.linalg.norm(centers[1:]+.5-point,axis=1).min() < 1.
                overlay = scene.draw(replace(f,annotations=True,wire=True))
                assert not np.array_equal(pixels,overlay)
                assert np.array_equal(scene.draw(f),pixels)
        if device == "gpu":
            assert scene.stats['source_uploads'] == scene.stats['indices'] == 1
            assert scene.stats['reads'] == scene.stats['frames']
    finally:
        scene.close()
        assert backend.kind == "cpu" or backend.allocated_bytes == 0
        backend.close()


def test_closed_view_refuses_stale_jobs(plate):
    with ThreadPoolExecutor(1) as owner:
        s = ViewSession(plate,create_backend("cpu"),owner,lambda:True)
        s.close()
        with pytest.raises(InterruptedError):
            s.submit(Frame(camera(),profile(),73,lights()))


@pytest.mark.parametrize("sampling",["soft","realistic","wide"])
def test_light_does_not_shift_random_geometry(sampling):
    p = profile(bend_mm=14.,rim_mm=2.,strap_count=1,scene_camera_z=.85,
                geometry_scale=.95,rotation_limit=2.,randomness_mode=sampling)
    q = replace(p,traffic_headlight_strength=.6,traffic_headlight_source_world_x=.32,
                traffic_headlight_source_world_y=-.17,night_light_strength=.42,
                rain_strength=.5,wet_plate=28.)
    for seed in range(10):
        a,b = [d._jitter_augmentation_profile(current,random.Random(seed)) for current in (p,q)]
        for field in ("scene_camera_z","bend_mm","rim_mm","strap_x","strap_height",
                      "rotation_limit","geometry_scale"):
            assert getattr(a,field)==getattr(b,field),field
    assert a.bend_mm != p.bend_mm


def test_native_lighting_fields_share_only_identical_inputs(monkeypatch):
    call = Mock(wraps=d._compute_scene_headlights)
    monkeypatch.setattr(d, "_compute_scene_headlights", call)
    p = profile(traffic_headlight_strength=.6, scene_camera_z=1.1)
    with d.procedural_lighting(True):
        a = d._combined_scene_headlight_fields(p, 64, 256)
        b = d._combined_scene_headlight_fields(replace(p,brightness_limit=.1), 64, 256)
        assert a is b and a is not None
        near = d._combined_scene_headlight_fields(replace(p,scene_camera_z=.75), 64, 256)
        assert near is not a
        d._combined_scene_headlight_fields(p, 128, 256)
        assert call.call_count == 3
    d._combined_scene_headlight_fields(p, 64, 256)
    assert call.call_count == 4
