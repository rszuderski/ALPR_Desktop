"""Cross-section, material and compatibility tests for plate damage."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_relief, plate_damage, render, plate_optics
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.training import dataset_augmentation as engine
from auto_annotation_tool.training.plate_scene_profile import (
    CURRENT, SURFACE_V7, SURFACE_V8, COATING_KEYS, scene_record, current_scene)
from auto_annotation_tool.training.augmentation_ranges import public_specs
from test_procedural_scene_view import camera, profile


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU","ordinary",quality={"supersampling":4})


def test_one_track_has_a_bend_local_width_and_a_changing_depth():
    shape = 342,1560
    cut,transfer = plate_damage._tracks(shape,77,3.,.21,np.zeros(shape,'f'))
    x = np.where(cut.max(axis=0)>.16)[0]
    assert np.ptp(x)>200
    depths = cut[:,x].max(axis=0)
    center = (cut[:,x]**3).T @ np.arange(shape[0])/(cut[:,x]**3).sum(axis=0)
    fit = np.polyval(np.polyfit(x, center,1),x)
    assert np.std(fit-center)>6
    assert np.ptp((cut[:,x]>.12).sum(axis=0))>=4
    assert np.ptp(depths)>.23
    assert np.count_nonzero(transfer) > np.count_nonzero(cut>.2)


def test_cut_follows_normals_of_bent_embossed_metal(plate):
    p = profile(dark_relief_strength=1.64,rim_mm=1.35,bend_mm=18.,dent_mm=6.,
                fold_mm=10.,scratches=84.)
    m = plate_relief.formed(plate,p,77,{})
    dh = m.damage.displacement
    delta = m.top.positions-m.sheet.positions
    assert dh.min()<-.10 and dh.max()<=0
    assert np.allclose(delta,m.sheet.normals*dh[...,None],atol=2.e-5)
    assert np.max(np.abs(delta[...,:2]))>.005
    assert np.count_nonzero(np.linalg.norm(m.top.normals-m.sheet.normals,axis=2)>.01)>100
    assert np.allclose(plate_relief.formed(plate,replace(p,bend_mm=0.),77,{}).damage.displacement,dh)


@pytest.mark.parametrize("version",[SURFACE_V8,CURRENT])
def test_light_primer_dark_score_and_exposed_metal_change_on_one_track(plate,version):
    p = profile(dark_relief_strength=1.64,rim_mm=1.35,scratches=84.,gloss=44.,ink_gloss=40.)
    p = replace(p,scene_version=version)
    m = plate_relief.formed(plate,p,77,{})
    source = plate.working_image
    ink = np.maximum.reduce(plate.working_masks)/np.float32(255.)
    color,material,qc = m.texture(source,p,77,4,ink)
    assert material.shape[2]==4
    metal = material[...,3]
    assert ((ink>.94)&(color[...,1]>155)&(metal<.14)).sum()>20
    assert ((ink>.94)&(color[...,1]<135)&(metal>.6)).sum()>6
    assert ((source[...,1]>218)&(color[...,1]<125)).sum()>50
    assert not qc.any()
    aged = replace(p,corrosion=86.) if version==SURFACE_V8 else replace(p,scratch_age=86.)
    old = plate_relief.formed(plate,aged,77,{})
    dry,coat,_ = old.texture(source,aged,77,4,ink)
    core = metal>.55
    assert coat[core,3].mean()<metal[core].mean()*.55
    assert coat[core,2].mean()>material[core,2].mean()+.17
    assert dry[core].mean()<color[core].mean()+12
    _,wet,_ = m.texture(source,replace(p,wet_plate=100.),77,4,ink)
    assert not wet[...,3].any()


def test_exposed_metal_reflects_only_in_lit_geometry():
    p = profile(night_strength=.96)
    xyz = np.zeros((1,3),'f')
    normal = np.float32([[0.,0.,1.]])
    def shine(x,metal):
        lamps = [((x,0.,1.),(0.,0.,0.),(.85,.55,.31),.35,1.,.04)]
        return plate_relief.shade(np.full_like(xyz,88.),normal,xyz,normal,.32,lamps,[1.],p,
                                  metal=metal).mean()
    assert shine(0.,1.)>shine(1.,1.)*2.
    assert shine(0.,1.)>shine(0.,0.)


@pytest.mark.parametrize("prop",["scratches","wear","sand_impacts","corrosion"])
def test_wear_is_seeded_and_preserves_canonical_labels(plate,prop):
    p = profile(dark_relief_strength=1.64,**{prop:78})
    store = {}
    a = plate_relief.formed(plate,p,77,store)
    assert plate_relief.formed(plate,replace(p,night_strength=.97),77,store) is a
    b = plate_relief.formed(plate,replace(p,**{prop:38}),77,store)
    assert b is not a and b.sheet is a.sheet
    other = plate_relief.formed(plate,p,912,store)
    assert not np.array_equal(other.damage.displacement,a.damage.displacement)
    src = render.render_clean("TPI309UU","ordinary")
    plain = render.with_effects(src,replace(p,**{prop:0}),77)
    result = render.with_effects(src,p,77)
    assert np.array_equal(plain.masks,result.masks)
    assert np.count_nonzero(cv2.absdiff(plain.image,result.image)>8)>80
    assert not result.visibility["opaque"].any()


def test_archived_v7_preserves_its_schema_and_light_layout(tmp_path):
    p = profile(scratches=64.,wear=12.,air_fog=18.,lamp_layout="bolts",lamp1_enabled=True)
    old = replace(p,scene_version=SURFACE_V7)
    assert COATING_KEYS.isdisjoint(scene_record(old))
    assert engine.augmentation_profile_from_mapping(scene_record(old))==old
    assert not COATING_KEYS.intersection(s.key for s in public_specs("char",spatial=SURFACE_V7))
    assert COATING_KEYS.issubset(s.key for s in public_specs("char",spatial=CURRENT))
    assert COATING_KEYS.isdisjoint(s.key for s in public_specs("plate"))
    assert current_scene(old).lamp_layout=="bolts"
    with pytest.raises(ValueError):
        replace(old,corrosion=50.).normalized()
    for v in [-10,101,float("nan")]:
        with pytest.raises(ValueError):
            profile(sand_impacts=v)
    q = replace(p,sand_impacts=80.,corrosion=74.)
    path = engine.save_augmentation_preset(q,"damage",destination=tmp_path/"test.json")
    assert engine.load_augmentation_preset(path,target="char")==q


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_coating_updates_on_same_surface_and_can_be_removed(plate,device):
    p = profile(dark_relief_strength=1.64,gloss=42.,ink_gloss=53.)
    backend = create_backend(device)
    scene = Scene(plate,backend)
    try:
        f=Frame(camera(68.,7.),p,77,tuple(plate_optics.emitters(p,(64,256),include_disabled=True)))
        clear=scene.draw(f)
        scratch=scene.draw(replace(f,profile=replace(p,scratches=84.)))
        old=scene.draw(replace(f,profile=replace(p,scratches=84.,corrosion=83.)))
        assert np.count_nonzero(cv2.absdiff(clear,scratch)>12)>350
        assert np.count_nonzero(cv2.absdiff(scratch,old)>12)>200
        assert np.array_equal(scene.draw(f),clear)
        assert scene.stats["mesh"]==1
        if device=="gpu":
            assert scene.stats["reads"]==4
    finally:
        scene.close()
        if device=="gpu":
            assert backend.allocated_bytes==0
        backend.close()


def test_damage_help_contains_real_rendered_examples():
    from auto_annotation_tool.gui.z4_plate_scene_ui import guide,_EXAMPLES,_DAMAGE_HELP
    from auto_annotation_tool.training.plate_scene_profile import RUST_SITES
    for key in ("scratches","wear","sand_impacts","corrosion","dent_count","dent_mm",*RUST_SITES):
        current = guide(key) in _DAMAGE_HELP
        folder = Path(__file__).parents[1]/"auto_annotation_tool"/"assets"/("plate_scene_v9" if current else "plate_scene_v8")
        source = json.loads((folder/"SOURCES.json").read_text("utf8"))
        # Frozen illustrations retain their producing renderer version.
        from auto_annotation_tool.training.plate_scene_profile import SURFACE_V9
        assert source["version"]==(SURFACE_V9 if current else SURFACE_V8)
        rows=_EXAMPLES[guide(key)]
        assert len(rows)==4 and rows[0][0]!=rows[1][0]
        for name,_ in rows:
            path=folder/(name+".png")
            assert hashlib.sha256(path.read_bytes()).hexdigest()==source["images"][path.name]["sha256"]
