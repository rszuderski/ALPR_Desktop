"""Physical cues in the two MZ cameras and the shared glass material."""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_deposits, plate_mesh, plate_relief, render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.gui import z4_plate_scene_ui as scene_ui
from auto_annotation_tool.training.dataset_augmentation import augmentation_profile_from_mapping, preview_augmentation_image
from auto_annotation_tool.training.plate_scene_profile import CURRENT, SURFACE_V9, current_scene, scene_record
from auto_annotation_tool.training.procedural_preview_snapshot import editor_input
from test_procedural_scene_view import camera, profile


def test_v9_surface_replay_survives_editor_and_save_until_material_is_changed():
    old = replace(profile(rim_mm=1.6, dent_mm=4., plate_insects=61, glass_insects=26),
                  scene_version=SURFACE_V9)
    assert 'v9_surface' not in scene_record(old)
    assert augmentation_profile_from_mapping(json.loads(json.dumps(asdict(old)))) == old
    upgraded = current_scene(old)
    restored = augmentation_profile_from_mapping(json.loads(json.dumps(scene_record(upgraded))))
    assert restored == upgraded and restored.material_version == SURFACE_V9
    import tkinter as tk
    editor = SimpleNamespace(target='char', window=tk.Tcl(), initial_profile=restored, _preview_renderer=object())
    scene_ui.setup(editor)
    replay = scene_ui.profile(editor, profile())
    assert replay.material_version == SURFACE_V9
    base = render.render_clean('TPI309UU', 'ordinary', quality={'supersampling':1})
    before = render.with_effects(base, old, 77)
    after = render.with_effects(base, replay, 77)
    np.testing.assert_array_equal(before.image, after.image)
    assert before.reference['scene']['layers'] == after.reference['scene']['layers']
    assert after.reference['scene']['material_version'] == SURFACE_V9
    assert 'v9_surface' not in after.reference['sampled_effects_delta']
    editor._scene_controls['rim_mm'].set(1.8)
    edited = scene_ui.profile(editor, profile())
    assert edited.material_version == CURRENT and 'v9_surface' not in scene_record(edited)
    cache = {}
    assert plate_relief.formed(base, replay, 77, cache).rim is None
    assert plate_relief.formed(base, replace(edited, rim_mm=1.6), 77, cache).rim is not None
    assert plate_relief.formed(base, replay, 77, cache).rim is None


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_sky_lights_the_lower_wall_of_a_recess_in_both_cameras(device):
    base = render.render_clean("TPI309UU", "ordinary", quality={"supersampling": 2})
    # Uniform paint isolates illumination from the ink and peeling.
    base = replace(base, working_image=np.full_like(base.working_image, 185))
    dim = tuple(base.reference['physical_size_mm'])
    p = profile(dent_mm=8., dent_count=1, dent_peeling=False)
    x,y,a,b,c,s = plate_mesh.dent_sites(dim,77)[0]
    points = np.float64([[x,y-b*.43],[x,y],[x,y+b*.43],[x-a*1.1,y]])/dim
    backend = create_backend(device)
    scene = Scene(base,backend)
    try:
        view = camera()
        frame = Frame(view,p,77,())
        live = scene.draw(frame)
        positions = scene.mesh.at(*points.T)
        assert positions[1,2] == pytest.approx(-8.)
        xy = [view.project(row*[1,-1,1]/dim[0]) for row in positions]
        result = render.with_effects(base,p,77,backend=backend)
        w,h = result.working_image.shape[1::-1]
        z = positions[:,2]
        projected = .5+(positions[:,:2]+z[:,None]*[.10,-.08])/dim/(1.-z[:,None]/(3.5*dim[0]))
        for pixels,coords in ((live,xy),(result.working_image,projected*[w,h])):
            upper,floor,lower,blank = [pixels[int(v),int(u)].mean() for u,v in coords]
            assert upper+15 < floor < blank-3 < lower-10
        # The GPU must also release the extra sky channel on a flat sheet.
        neutral = scene.draw(replace(frame,profile=replace(p,dent_mm=0.)))
        assert np.ptp([neutral[int(v),int(u)].mean() for u,v in xy]) <= 1
        assert np.array_equal(live,scene.draw(frame))
    finally:
        scene.close()
        backend.close()


@pytest.mark.parametrize('geometry,text',[
    ('car_single','TPI309UU'),('car_double','WI5404R'),('car_reduced','W1A1'),
    ('motorcycle','SBI8K88'),('moped','SBI8K88')])
def test_flat_painted_rim_follows_the_rounded_die_on_every_format(geometry,text):
    base = render.render_clean(text,'ordinary',geometry=geometry,quality={'supersampling':4})
    p = profile(rim_mm=1.8)
    model = plate_relief.formed(base,p,77,{})
    width,height = model.dim
    # A 4 mm plateau with two distinct shoulders, flat metal on the inside.
    distance = np.array([0.,.75,1.5,3.5,5.5,6.25,7.,9.])
    expected = [0.,.9,1.8,1.8,1.8,.9,0.,0.]
    for u,v in ((distance/width,.5),(.5,1.-distance/height)):
        assert np.allclose(model.sheet.at(*np.broadcast_arrays(u,v))[:,2],expected,atol=.01)
    arc = np.linspace(0,np.pi/2,20)
    u,v = (10.-6.5*np.cos(arc))/width,(10.-6.5*np.sin(arc))/height
    assert np.allclose(model.sheet.at(u,v)[:,2],1.8)
    assert model.sheet.positions[0,0,2]==0
    material = base.working_image
    ink = np.maximum.reduce(base.working_masks)/np.float32(255)
    colour,_,_ = model.texture(material,p,77,4,ink)
    column = colour[:,colour.shape[1]//2].mean(axis=-1)
    d = (np.arange(len(column))+.5)*height/len(column)
    assert column[(d>2.)&(d<5.)].max()<30
    assert column[(d>6.5)&(d<9.)].min()>200
    assert np.array_equal(colour[ink>.98],material[ink>.98])


def test_rim_self_occlusion_is_allowed_but_a_folded_over_sheet_is_rejected():
    dim = (520.,114.)
    mesh = plate_mesh.plate_mesh(dim,profile(rim_mm=3.))
    mesh.project(dim,distance=.75,check_faces=True)
    wrong = mesh.positions.copy()
    wrong[:,wrong.shape[1]//2,0] += 18.
    with pytest.raises(ValueError,match='trójkąt'):
        replace(mesh,positions=wrong).project(dim,distance=.75,check_faces=True)


@pytest.mark.parametrize('location',['plate','glass'])
def test_swarms_are_small_local_and_stable_across_density_and_sampling(location):
    def draw(level,scale=1):
        return plate_deposits._impacts((114*scale,520*scale),77,location,level,scale)
    many = draw(100)
    for smaller in (draw(40),draw(100,4)):
        for a,b in zip(smaller,many):
            np.testing.assert_array_equal(a,b[:len(a)])
    assert not draw(0).radius.size
    sizes = np.bincount(many.group)
    assert np.all(many.radius[sizes[many.group]>1]<2.)
    assert np.all(sizes[many.group[many.radius>2.]]==1)
    scatter = []
    for group in np.flatnonzero(sizes>1):
        members = many.group==group
        scatter.append(np.hypot(many.x[members].std(),many.y[members].std()))
    assert 4 < np.median(scatter) < 40
    assert len(set(many.species))>=3


def test_size_mix_is_dominated_by_tiny_swarming_insects():
    samples = [plate_deposits._impacts((114,520),seed,'plate',100,1.) for seed in range(40)]
    sizes = np.concatenate([p.radius for p in samples])
    assert np.mean(sizes<2.)>.85
    assert 0<np.mean(sizes>=3.8)<.04
    assert len(set(np.concatenate([p.species for p in samples])))==5


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_pressed_material_editor_and_dataset_use_identical_pixels(device):
    backend = create_backend(device)
    try:
        base = render.render_clean("TPI309UU","ordinary",seed=77,quality={"supersampling":2},backend=backend)
        p = current_scene(randomness_mode='fixed',rim_mm=2.,dent_mm=6.,dent_count=5,
                          plate_insects=81,glass_insects=48,plate_dust=19,dark_relief_strength=1.6)
        expected = render.with_effects(base,p,77,backend=backend)
        with editor_input(base,render.GEOMETRY_POLICY) as (path,_):
            ok,message,preview = preview_augmentation_image(path,p,sample_seed=77,
                procedural_quality_policy=render.GEOMETRY_POLICY,procedural_backend=backend)
            assert ok,message
            np.testing.assert_array_equal(preview['augmented_rgb'],expected.image[:,:,::-1])
        assert all(np.isfinite(v).all() for v in expected.visibility.values())
        assert expected.visibility['attenuation'].max()>.4
    finally:
        backend.close()
