"""The adhesive film and the lacquer share a contact path, not a failure mode."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import plate_damage, plate_relief, plate_seal, render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.training.plate_scene_profile import current_scene
from test_procedural_scene_view import camera


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU", "ordinary", seed=77, quality={"supersampling": 4})


def material(base, model, profile, seed=14):
    ink = np.maximum.reduce(base.working_masks).astype("f") / 255.
    return model.texture(base.working_image, profile, seed, 4, ink)


def test_film_bridges_paint_flakes_and_rubs_less_than_lacquer(plate, monkeypatch):
    p = current_scene(randomness_mode="fixed", wear=100.)
    model = plate_relief.formed(plate, p, 14, {})
    area, uv = plate_seal.window(model.grid, model.seal_rect, 0)
    inside = plate_seal.coverage(uv, model.seal_rect) > .99
    loss, scuff, lift = cv2.split(model.damage.seal_wear[area])
    lacquer = plate_damage._resize(model.damage.coverage, model.grid)[area]
    assert 0 < scuff[inside].mean() < lacquer[inside].mean()
    assert not loss.any() and not lift.any()
    # Force flaking directly under the seal, without an external cutting tool.
    def flakes(dim, profile, seed, ppm):
        y,x = np.indices((round(dim[1]*ppm), round(dim[0]*ppm)))
        return ((x+y)%5 == 0).astype("f")
    monkeypatch.setattr(plate_damage, "dent_peeling", flakes)
    dents = replace(p, wear=0., dent_mm=7., dent_count=5)
    m = plate_relief.formed(plate, dents, 14, {})
    assert m.damage.coverage.max() > .5
    assert np.all(m.seal_intact == 1.)
    assert not m.damage.seal_wear[...,2].any()


def test_only_crossing_scratches_tear_film_and_lift_stays_local(plate):
    p = current_scene(randomness_mode="fixed", scratches=100.)
    cache = {}
    # The same intensity misses the label entirely at seed 0.
    untouched = plate_relief.formed(plate, p, 0, cache)
    assert untouched.damage.coverage.max() > .5 and untouched.seal_intact is None
    m = plate_relief.formed(plate, p, 14, cache)
    area, _ = plate_seal.window(m.grid, m.seal_rect, 0)
    bare = plate_relief.formed(plate, replace(p, plate_seal=False), 14, cache)
    assert bare.seal_intact is None and bare.sheet is m.sheet
    np.testing.assert_array_equal(m.damage.coverage, bare.damage.coverage)
    trace = plate_damage._resize(bare.damage.coverage, m.grid)
    loss, _, lift = cv2.split(m.damage.seal_wear)
    assert loss.max() > .9 and lift.max() > .2
    assert 0 < loss[area].mean() < trace[area].mean()
    assert not np.any((loss > .01) & (cv2.dilate(trace, np.ones((5,5),'uint8')) == 0))
    assert not np.any((lift > .05) & (cv2.dilate(loss, np.ones((5,5),'uint8')) == 0))
    assert np.any(m.damage.displacement != bare.damage.displacement)
    repeated = plate_relief.formed(plate, p, 14, cache)
    np.testing.assert_array_equal(m.seal_intact, repeated.seal_intact)
    shallow = plate_relief.formed(plate, replace(p, scratches=3.), 14, cache)
    assert np.all(shallow.seal_intact == 1.) and shallow.damage.seal_wear[...,1].any()


@pytest.mark.parametrize("effect", ["wet_plate","plate_frost","plate_ice"])
def test_weather_covers_the_foil(effect, plate):
    dry = current_scene(randomness_mode="fixed")
    wet = replace(dry, **{effect:100.})
    a = plate_relief.formed(plate,dry,14,{})
    b = plate_relief.formed(plate,wet,14,{})
    area, uv = plate_seal.window(plate.working_image.shape[:2], a.seal_rect, 0)
    inside = plate_seal.coverage(uv,a.seal_rect) > .99
    old, coating, _ = material(plate,a,dry)
    new, weather, _ = material(plate,b,wet)
    assert cv2.absdiff(new[area],old[area])[inside].max() > 5
    assert weather[area][inside,3].mean() < coating[area][inside,3].mean()


def test_switching_foil_does_not_move_shadow_or_change_unrelated_frost(plate):
    p = current_scene(randomness_mode="fixed", scratches=100., plate_frost=40.,
                      overhang_shadow_strength=1., overhang_shadow_depth=.6)
    m = plate_relief.formed(plate,p,14,{})
    area, _ = plate_seal.window(plate.working_image.shape[:2],m.seal_rect)
    with_foil = material(plate,m,p)[0]
    off = replace(p,plate_seal=False)
    bare = plate_relief.formed(plate,off,14,{})
    without = material(plate,bare,off)[0]
    dry_on = material(plate,m,replace(p,plate_frost=0.))[0]
    dry_off = material(plate,bare,replace(off,plate_frost=0.))[0]
    footprint = np.any(dry_on != dry_off,axis=2).astype('uint8')
    # Frost scatters the colour immediately underneath. Only pixels within
    # the actual frost kernel can see the foil outside the dry footprint.
    scatter = cv2.GaussianBlur(footprint.astype('f'),(0,0),1.05*4)
    footprint[area] = 0
    assert not footprint.any()
    diff = cv2.absdiff(with_foil,without)
    assert diff[area].max() > 5
    assert not diff[scatter == 0].any()
    unshaded = material(plate,m,replace(p,overhang_shadow_strength=0.))[0]
    assert with_foil[area].mean() < unshaded[area].mean()


@pytest.mark.parametrize("device",["cpu","gpu"])
def test_exposed_alloy_cannot_replay_foil_number_or_grating(plate, device):
    # The alloy and damaged label can have the same metallic response.
    # Hold the metal fixed and remove only the optical identity of the film.
    backend = create_backend(device)
    scene = Scene(plate, backend)
    p = current_scene(randomness_mode="fixed", scratches=100., lamp1_enabled=True)
    try:
        frame = Frame(camera(),p,14,())
        intact = scene.draw(frame)
        m = scene.model
        assert m.seal_intact is not None
        if device == "gpu":
            assert scene.renderer.objects["heights"].components == 4
        # Compare the same material under identical light with the optical
        # mask closed, and with the seal rectangle absent.
        original = m.seal_intact
        rect = m.seal_rect
        m.seal_intact = np.zeros_like(original)
        if device == "gpu":
            scene.renderer.blocker_model = None
        removed = scene.draw(frame)
        m.seal_rect = None
        reference = scene.draw(frame)
        np.testing.assert_array_equal(removed,reference)
        assert np.any(intact != removed)
        m.seal_rect = rect
        m.seal_intact = original
        if device == "gpu":
            scene.renderer.blocker_model = None
        np.testing.assert_array_equal(intact,scene.draw(frame))
    finally:
        scene.close()
        backend.close()
