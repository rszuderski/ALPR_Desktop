"""V9 wear tracks, seeded sheet geometry and migration of saved MZ samples."""
from dataclasses import replace
import random

import cv2
import numpy as np
import pytest

from auto_annotation_tool.gui import z4_plate_scene_ui as ui
from auto_annotation_tool.gui.z4_preset_deviation import (
    active_parameters, adjust_probability, chance_specs, probability)
from auto_annotation_tool.synthetic_plates import plate_damage, plate_mesh, plate_relief, render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.training import dataset_augmentation as engine
from auto_annotation_tool.training.augmentation_ranges import RangeDraft, public_specs, unavailable_reason
from auto_annotation_tool.training.plate_scene_profile import (
    CURRENT, SURFACE_V8, RUST_SITES, current_scene, scene_record)
from auto_annotation_tool.training.pz1_effect_presets import normalize
from test_procedural_scene_view import camera, lights, profile


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU","ordinary",quality={"supersampling":4})


@pytest.mark.parametrize("kind,text",[
    ("car_single","TPI309UU"),("car_double","WI5404R"),("car_reduced","W1A1"),
    ("motorcycle","SBI8K88"),("moped","SBI8K88")])
def test_each_dent_has_the_requested_depth_on_every_blank(kind,text):
    dim = tuple(render.render_clean(text,"ordinary",geometry=kind).reference["physical_size_mm"])
    p = profile(dent_count=12,dent_mm=8.)
    deep = plate_mesh.plate_mesh(dim,p,seed=77)
    shallow = plate_mesh.plate_mesh(dim,replace(p,dent_mm=2.),seed=77)
    assert np.array_equal(deep.uv,shallow.uv)
    assert np.allclose(deep.positions[...,2],4*shallow.positions[...,2])
    assert not np.array_equal(deep.normals,shallow.normals)
    assert np.isfinite(deep.normals).all()
    assert deep.positions[...,2].min()==pytest.approx(-8.)
    sites = np.array(plate_mesh.dent_sites(dim,77))[:,:2]/dim
    assert not np.array_equal(sites,np.array(plate_mesh.dent_sites(dim,78))[:,:2]/dim)
    assert np.allclose(deep.at(*sites.T)[:,2],-8.)
    assert cv2.connectedComponents((deep.positions[...,2]<-7.99).astype("uint8"))[0]==13
    some = plate_mesh.plate_mesh(dim,replace(p,dent_count=3),seed=77)
    assert np.allclose(some.at(*sites[:3].T)[:,2],-8.)
    assert np.all(some.at(*sites[3:].T)[:,2]>-7.99)
    for off in (replace(p,dent_count=0),replace(p,dent_mm=0.)):
        assert not off.active()
        assert not plate_mesh.plate_mesh(dim,off,seed=77).positions[...,2].any()


def test_dent_cache_tracks_seed_and_reuses_the_die_for_a_change_in_age(plate):
    p = profile(dent_count=5,dent_mm=5.,dent_age=62.)
    cache = {}
    first = plate_relief.formed(plate,p,77,cache)
    old = plate_relief.formed(plate,replace(p,dent_age=93.),77,cache)
    assert first.sheet is old.sheet
    assert not np.array_equal(first.damage.colour,old.damage.colour)
    assert old.sheet is not plate_relief.formed(plate,p,78,cache).sheet
    assert np.array_equal(first.sheet.positions,plate_relief.formed(plate,p,77,cache).sheet.positions)


@pytest.mark.parametrize("key",RUST_SITES)
def test_local_rust_contains_dark_and_light_deposits_and_grows_with_age(plate,key):
    parent = RUST_SITES[key][0]
    strength = {"dent_mm":6.,"fold_mm":-10.}.get(parent,84.)
    p = profile(dent_count=5,**{parent:strength,key:0.})
    dim = tuple(plate.reference["physical_size_mm"])
    def paint(settings):
        coat = plate_damage.build(plate,dim,(158,719),settings,77)
        if coat is None:
            return plate.working_image.astype("f")
        return coat.apply(plate.working_image)[0]
    fresh,early,weathered = (paint(replace(p,**{key:x})) for x in (0,30,95))
    def rust(image):
        b,g,r = cv2.split(image)
        return (r>g+18)&(g>b+4)&(np.abs(image-fresh).max(axis=-1)>15)
    changed = rust(weathered)
    assert changed.sum()>rust(early).sum()>60
    assert np.count_nonzero(changed & (weathered[...,2]<88))>20
    assert np.count_nonzero(changed & (weathered[...,2]>184))>20
    assert np.array_equal(fresh,paint(replace(p,**{k:90 for k in RUST_SITES if k!=key})))
    assert plate_damage.build(plate,dim,(158,719),replace(p,**{parent:0,key:95}),77) is None


def test_rust_does_not_add_light_or_change_labels(plate):
    p = profile(scratches=84.,scratch_age=95.,dark_relief_strength=1.6)
    day = render.with_effects(plate,p,77)
    fresh = render.with_effects(plate,replace(p,scratch_age=0.),77)
    night = render.with_effects(plate,replace(p,night_strength=1.),77)
    assert np.array_equal(day.masks,fresh.masks)
    assert not day.visibility["opaque"].any()
    delta = cv2.absdiff(day.image,fresh.image).max(axis=2)>20
    assert delta.sum()>100
    assert day.image[delta].mean()>night.image[delta].mean()*3
    assert day.reference["scene"]["parameters"]["scratch_age"]==95.


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_live_scene_updates_each_age_and_each_depth_without_moving_the_camera(plate,device):
    p = profile(dent_count=4,dent_mm=6.,dent_age=85.,wear=70.,wear_age=85.)
    backend = create_backend(device)
    scene = Scene(plate,backend)
    try:
        frame = Frame(camera(71.,9.),p,77,lights(strength=.21))
        before = scene.draw(frame)
        for change in (dict(dent_age=0.),dict(wear_age=0.),dict(dent_count=2),dict(dent_mm=1.)):
            after = scene.draw(replace(frame,profile=replace(p,**change)))
            assert (cv2.absdiff(before,after)>10).sum()>100
            assert np.array_equal(before,scene.draw(frame))
    finally:
        scene.close()
        backend.close()


def test_old_preset_remains_replayable_and_changes_require_explicit_review(monkeypatch,tmp_path):
    old = replace(profile(dent_mm=4.,wear=72.,scratches=81.,corrosion=61.),scene_version=SURFACE_V8)
    record = scene_record(old)
    assert not (set(RUST_SITES)|{"dent_count"}).intersection(record)
    assert engine.augmentation_profile_from_mapping(record)==old
    assert normalize([dict(name="A",counts={"train":1},effects=record)])[0]["effects"]==record
    path = engine.save_augmentation_preset(old,"A",destination=tmp_path/"a.json")
    original = path.read_bytes()
    monkeypatch.setattr(ui,"confirm_migration",lambda *_:False)
    with pytest.raises(ui.MigrationCancelled):
        ui.import_preset(path,None)
    monkeypatch.setattr(ui,"confirm_migration",lambda _,rows:len(rows)==2)
    new,protected = ui.import_preset(path,None)
    assert path.read_bytes()==original and protected and new.scene_version==CURRENT
    assert new.dent_count==1 and new.dent_mm==old.dent_mm
    assert new.scratch_age==new.wear_age==new.edge_age==new.corrosion==61.
    assert new.dent_age==new.rim_age==new.sand_age==new.fold_age==0.
    assert not ui.migration_rows(new)
    assert current_scene(new)==new


def test_v8_age_range_and_gate_are_visible_before_migration():
    old = replace(profile(scratches=87.,corrosion=61.),scene_version=SURFACE_V8)
    spec = next(s for s in public_specs("char",spatial=SURFACE_V8) if s.key=="corrosion")
    draft = RangeDraft(old)
    draft.set(spec,True,10.)
    draft.set_probability(spec,40)
    original = draft.render_profile().normalized()
    before = scene_record(original)
    rows = ui.migration_rows(original)
    assert len(rows)==1 and "40%" in rows[0][0] and "± 10" in rows[0][0]
    new = ui.proposed_profile(original,rows)
    updated = new.manual_randomness["overrides"]
    assert updated["corrosion"]["probability"]==40.
    for key in ("scratch_age","edge_age"):
        assert updated[key]==dict(enabled=True,delta=10.)
    assert scene_record(original)==before


def test_assigned_preset_reaches_real_output_and_reopens_in_the_table(tmp_path):
    import json
    from auto_annotation_tool.gui.z4_effect_picker import read_entries
    from auto_annotation_tool.training import pz1_protocol as protocol
    from auto_annotation_tool.training import pz1_procedural_plan as proc
    from auto_annotation_tool.training import pz1_unified_plan as unified
    from auto_annotation_tool.training.pz1_material_recipe import materialize
    from test_pz1_procedural_stage3b2a import config
    chosen = profile(scratches=76.,scratch_age=97.,dent_count=4,dent_mm=3.,dent_age=24.)
    settings = scene_record(chosen)
    cfg = config()
    cfg.update(clean_percent=0,variants=1,effects=settings,effect_presets=[
        dict(name="Rdza",counts=dict(train=1,val=1,test=1),effects=settings)])
    recipe = dict(shared=cfg,exceptions={})
    bound = protocol.synthetic_binding(cfg["context"])
    jobs = {role:materialize(recipe,role,1) for role in protocol.ROLES}
    plan = unified.create_plan(proc.create_plan(jobs["train"],bound),bound,{},
        protocol=protocol.SYNTHETIC,evaluation=dict(val=jobs["val"],test=jobs["test"]),
        material_recipe=recipe)
    target = tmp_path/"out"
    proc.execute_plan(None,plan,tmp_path/"parts",target,workspace=tmp_path/"workspace")
    manifest = json.loads((target/"metadata_manifest.json").read_text("utf8"))
    items = [r for r in manifest["items"] if not r.get("reference_only")]
    assert {r["split"] for r in items}==set(protocol.ROLES)
    for item in items:
        scene = item["synthetic_reference"]["scene"]
        assert item["effect_preset"]["name"]=="Rdza" and scene["version"]==CURRENT
        assert all(scene["parameters"][k]==settings[k] for k in ("dent_count","dent_mm",*RUST_SITES))
    entry, = read_entries(target/protocol.EXPERIMENT_FILE,"train")
    assert entry.profile==chosen and not entry.review


def test_sampling_is_integer_and_only_exposes_applicable_ranges(tmp_path):
    keys = {*RUST_SITES,"dent_count"}
    for old in (SURFACE_V8,False):
        assert keys.isdisjoint(s.key for s in public_specs("char",spatial=old))
    assert keys.isdisjoint(s.key for s in chance_specs(profile()))
    assert keys.isdisjoint(s.key for s in active_parameters(profile()))
    p = profile(dent_count=5,dent_mm=6.,dent_age=25.,fold_mm=-8.,fold_age=83.)
    specs = {s.key:s for s in active_parameters(p)}
    assert keys.intersection(specs)=={"dent_count","dent_age","fold_age"}
    assert not unavailable_reason(specs["fold_age"],p)
    draft = RangeDraft(p)
    draft.set(specs["dent_count"],True,3)
    draft.set(specs["dent_age"],True,8.)
    path = engine.save_augmentation_preset(draft.render_profile(),"A",destination=tmp_path/"a.json")
    saved = engine.load_augmentation_preset(path,target="char")
    assert saved==draft.render_profile().normalized()
    samples = [engine._jitter_augmentation_profile(saved,random.Random(i)) for i in range(24)]
    assert len({q.dent_count for q in samples})>1
    assert all(type(q.dent_count) is int and 2<=q.dent_count<=8 and
               17<=q.dent_age<=33 and q.fold_age==83. for q in samples)
    draft = RangeDraft(replace(p,dent_count=0))
    assert probability(draft,specs["dent_mm"])==0
    adjust_probability(draft,specs["dent_mm"],100)
    assert draft.render_profile().dent_count==1


@pytest.mark.parametrize("key,value",[("dent_count",-1),("dent_count",13),("dent_count",1.5),
                                     ("dent_count",True),("dent_mm",8.01),("wear_age",-1),
                                     ("fold_age",np.nan),("edge_age",101)])
def test_out_of_range(key,value):
    with pytest.raises(ValueError):
        current_scene(**{key:value})
