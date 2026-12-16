"""Angular plots, physical foil, curvature damage and layout-bound fasteners."""
from dataclasses import replace
import random
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import render,plate_damage,plate_mesh,plate_seal,lamp_housing
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame,Scene
from auto_annotation_tool.training.plate_scene_profile import current_scene,scene_record,SURFACE_V9
from auto_annotation_tool.training.augmentation_ranges import RangeDraft,public_specs
from auto_annotation_tool.training.dataset_augmentation import _jitter_augmentation_profile,preview_augmentation_image,augmentation_profile_from_mapping
from auto_annotation_tool.training.procedural_preview_snapshot import editor_input
from test_procedural_scene_view import camera


def test_characteristic_uses_live_emission_and_power_without_mutating_profile():
    p=current_scene(lamp1_enabled=True,lamp1_power=70)
    before=scene_record(p)
    angles,clean=lamp_housing.characteristic(p,1,77)
    _,dirty=lamp_housing.characteristic(replace(p,lamp1_dirt=70),1,77)
    _,failed=lamp_housing.characteristic(replace(p,lamp1_damage=100),1,77)
    _,narrow=lamp_housing.characteristic(replace(p,lamp1_angle=35),1,77)
    assert clean.shape==(len(angles),len(angles)) and 0<clean.max()<=70
    assert np.all(dirty<=clean+1e-5) and not failed.any()
    assert np.count_nonzero(narrow>1)<np.count_nonzero(clean>1)
    assert not np.array_equal(clean[len(angles)//2],clean[:,len(angles)//2])
    assert scene_record(p)==before
    strip=replace(p,lamp_layout='frame',lamp2_enabled=True)
    assert lamp_housing.characteristic(strip,1,77)[1].any()
    assert not lamp_housing.characteristic(strip,2,77)[1].any()


def test_peeling_follows_curvature_and_depth_without_moving_the_dents():
    dim=(520.,114.);p=current_scene(dent_count=3,dent_mm=8)
    depths=[plate_damage.dent_peeling(dim,replace(p,dent_mm=d),77) for d in (0,1,2,4,8)]
    areas=[np.count_nonzero(d>.1) for d in depths]
    assert areas[0]==areas[1]==0 and 0<areas[2]<areas[3]<areas[4]
    h,w=depths[-1].shape
    u,v=np.meshgrid((np.arange(w,dtype='f')+.5)/w,(np.arange(h,dtype='f')+.5)/h)
    bowls=plate_mesh.dent_field(u,v,dim,77,3)
    assert not np.any(depths[-1][bowls<.0001])
    assert np.array_equal(depths[-1],plate_damage.dent_peeling(dim,replace(p,lamp1_enabled=True),77))
    assert not np.array_equal(depths[-1],plate_damage.dent_peeling(dim,p,78))
    assert not plate_damage.dent_peeling(dim,replace(p,dent_count=0),77).any()
    assert not plate_damage.dent_peeling(dim,replace(p,dent_peeling=False),77).any()


@pytest.mark.parametrize('geometry,text',[
    ('car_single','TPI309UU'),('car_double','WI5404R'),('car_reduced','W1A1'),
    ('motorcycle','SBI8K88'),('moped','SBI8K88'),('moped','WPR8K88')])
def test_seal_fits_gap_without_adding_a_character(geometry,text):
    base=render.render_clean(text,'ordinary',geometry=geometry,quality={'supersampling':1})
    rect=plate_seal.placement(base.reference)
    assert rect is not None
    x,y,w,h=rect
    assert 0<x-w/2<x+w/2<1 and 0<y-h/2<y+h/2<1
    assert w*base.reference['physical_size_mm'][0]==pytest.approx(18)
    assert h*base.reference['physical_size_mm'][1]==pytest.approx(30)
    p=current_scene(randomness_mode='fixed')
    assert p.plate_seal
    result=render.with_effects(base,p,77)
    assert result.reference['scene']['plate_seal']['placed']
    assert [g['character'] for g in result.reference['glyphs']]==list(text)
    assert len(result.masks)==len(base.masks)==len(text)
    bottom=base.reference['physical_size_mm'][1]*(1-y-h/2)
    assert bottom==pytest.approx({'car_double':142,'motorcycle':85,'moped':17.5}.get(geometry,42))


def test_legal_label_has_numbering_and_spatial_angular_diffraction():
    import re
    from PIL import Image
    base=render.render_clean('TPI309UU','ordinary',quality={'supersampling':1})
    assert re.fullmatch(r'NL/[A-Z]{3}[0-9]{7}',plate_seal.serial(base.reference))
    assert plate_seal.serial_mask(plate_seal.serial(base.reference)).max()==1
    pattern=plate_seal.pattern()
    assert pattern.shape==(600,360,3) and all(pattern[...,i].any() for i in range(3))
    u,v=np.meshgrid(np.linspace(0,1,100,dtype='f'),np.linspace(0,1,160,dtype='f'))
    uv=np.stack((u,v),axis=-1);rect=(.5,.5,1.,1.)
    a=plate_seal.tint(uv,np.float32([.35,.2,1.8]),rect)
    b=plate_seal.tint(uv,np.float32([.1,.55,1.8]),rect)
    assert np.max(np.abs(a-b))>.1 and 0<=a.min()<a.max()<=1
    assert np.std((a-b).mean(axis=-1))>.01
    bent=plate_seal.tint(uv,np.float32([.35,.2,1.8]),rect,np.float32([.2,0,.9797959]))
    assert not np.array_equal(a,bent)


@pytest.mark.parametrize('device',['cpu','gpu'])
def test_foil_responds_to_view_and_reuses_geometry(device):
    base=render.render_clean('TPI309UU','ordinary',quality={'supersampling':1})
    p=current_scene(randomness_mode='fixed',plate_seal=False,lamp1_enabled=True,night_strength=.5)
    backend=create_backend(device);scene=Scene(base,backend)
    try:
        plain=scene.draw(Frame(camera(),p,77,()))
        model=scene.model
        foil=scene.draw(Frame(camera(),replace(p,plate_seal=True),77,()))
        assert scene.model is model
        assert np.count_nonzero(np.any(plain!=foil,axis=2))>20
        moved=scene.draw(Frame(camera(65.,10.),replace(p,plate_seal=True),77,()))
        assert not np.array_equal(foil,moved)
        assert np.array_equal(foil,scene.draw(Frame(camera(),replace(p,plate_seal=True),77,())))
    finally:
        scene.close()
        if device=='gpu':assert backend.allocated_bytes==0
        backend.close()


def straps_profile():
    p=current_scene(randomness_mode='fixed')
    spec=next(s for s in public_specs('char',spatial=p.scene_version) if s.key=='strap_count')
    draft=RangeDraft(p);draft.set(spec,True,2)
    return draft.render_profile()


def test_single_row_draws_zero_or_two_and_does_not_change_other_draws():
    p=straps_profile()
    single=[_jitter_augmentation_profile(p,random.Random(s),source_layout='single_row') for s in range(100)]
    double=[_jitter_augmentation_profile(p,random.Random(s),source_layout='two_row') for s in range(100)]
    assert {q.strap_count for q in single}=={0,2}
    assert {q.strap_count for q in double}=={0,1,2}
    for a,b in zip(single,double):
        a,b=scene_record(a),scene_record(b);a.pop('strap_count');b.pop('strap_count');assert a==b
    record=scene_record(p)
    restored=augmentation_profile_from_mapping(record,target='char')
    assert restored==p
    old=replace(p,scene_version=SURFACE_V9,lamp1_housing='legacy',lamp2_housing='legacy',dent_peeling=False,plate_seal=False)
    assert 1 in {_jitter_augmentation_profile(old,random.Random(s),source_layout='single_row').strap_count for s in range(30)}


def test_gallery_preview_and_dataset_renderer_agree_on_straps():
    base=render.render_clean('TPI309UU','ordinary',quality={'supersampling':1})
    p=straps_profile();values=[]
    with editor_input(base,render.GEOMETRY_POLICY) as (path,_):
        for seed in (0,2,7):
            generated=render.with_effects(base,p,seed)
            count=generated.reference.get('sampled_effects_delta',{}).get('strap_count',p.strap_count)
            ok,message,preview=preview_augmentation_image(path,p,sample_seed=seed,procedural_quality_policy=render.GEOMETRY_POLICY)
            assert ok,message
            assert preview['sample_profile']['strap_count']==count
            assert count in (0,2)
            values.append(count)
    assert set(values)=={0,2}


def test_single_row_probability_and_imported_narrow_range_cannot_create_one_strap():
    p=current_scene(randomness_mode='fixed',strap_count=1)
    spec=next(s for s in public_specs('char',spatial=p.scene_version) if s.key=='strap_count')
    draft=RangeDraft(p);draft.set_probability(spec,70)
    q=draft.render_profile()
    assert {_jitter_augmentation_profile(q,random.Random(s),source_layout='single_row').strap_count for s in range(40)}=={0,2}
    draft.set(spec,True,0)
    assert all(_jitter_augmentation_profile(draft.render_profile(),random.Random(s),source_layout='single_row').strap_count in (0,2) for s in range(40))
    # A fixed historical value is still an exact replay, not a random draw.
    assert _jitter_augmentation_profile(p,random.Random(1),source_layout='single_row').strap_count==1


def test_new_surface_flags_roundtrip_without_changing_v9():
    p=current_scene(plate_seal=True,dent_mm=8)
    assert p.dent_peeling
    assert augmentation_profile_from_mapping(scene_record(p),target='char')==p
    old=replace(p,scene_version=SURFACE_V9,plate_seal=False,dent_peeling=False,lamp1_housing='legacy',lamp2_housing='legacy')
    record=scene_record(old)
    assert not {'plate_seal','dent_peeling'}&record.keys()
    assert augmentation_profile_from_mapping(record,target='char')==old
