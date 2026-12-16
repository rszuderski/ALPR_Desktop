"""Observer, stored camera raster and optical receipts for procedural MZ."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from auto_annotation_tool.gui import z4_plate_scene_ui as ui
from auto_annotation_tool.synthetic_plates import plate_optics, render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame, Scene
from auto_annotation_tool.training import dataset_augmentation as engine
from auto_annotation_tool.training.augmentation_ranges import public_specs, RangeDraft
from auto_annotation_tool.training.plate_scene_profile import (
    CURRENT, SURFACE_V4, SURFACE_V5, FRAME_RAIN, OPTICAL_KEYS, current_scene, scene_record)
from auto_annotation_tool.training.procedural_preview_snapshot import procedural_preview_seed
from test_procedural_preview_stage3a import sample_fixture
from test_procedural_scene_view import camera, lights, profile


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU", "ordinary", seed=55, quality={"supersampling": 2})


def lamp(**kw):
    return profile(traffic_headlight_strength=.89, traffic_headlight_source_world_x=-.24,
                   traffic_headlight_source_world_y=.04, traffic_headlight_source_world_z=.48,
                   traffic_headlight_target_world_x=-.2, traffic_headlight_target_world_y=.035,
                   traffic_headlight_1_source_radius=.035, traffic_headlight_1_cone=.12, **kw)


def test_current_ownership_migration_and_roundtrip(tmp_path, monkeypatch):
    specs = {s.key: s for s in public_specs("char", spatial=CURRENT)}
    assert all(specs[k].group == "sensor" for k in OPTICAL_KEYS)
    assert not set(specs) & FRAME_RAIN
    assert "rain_strength" in {s.key for s in public_specs("plate")}
    old_specs = {s.key for s in public_specs("char", spatial=SURFACE_V4)}
    assert "rain_strength" in old_specs and not old_specs & OPTICAL_KEYS
    old = replace(profile(), scene_version=SURFACE_V4, rain_strength=.45, rain_lens_strength=.6)
    saved = scene_record(old)
    assert not saved.keys() & OPTICAL_KEYS
    assert engine.augmentation_profile_from_mapping(saved) == old
    assert len(ui.frame_rain_rows(old)) == 2
    monkeypatch.setattr(ui, "confirm_migration", lambda *a: False)
    with pytest.raises(ui.MigrationCancelled):
        ui.import_recipe(old, None)
    monkeypatch.setattr(ui, "confirm_migration", lambda *a: True)
    migrated = ui.import_recipe(old, None)
    assert migrated.rain_strength == migrated.camera_drops == 0
    assert scene_record(old) == saved
    draft = RangeDraft(replace(migrated, **{k: 18 for k in OPTICAL_KEYS}))
    draft.set(specs["starburst"], True, 12)
    p = draft.render_profile()
    path = engine.save_augmentation_preset(p, "optics", destination=tmp_path/"lens.json")
    assert scene_record(engine.load_augmentation_preset(path, target="char")) == scene_record(p)
    with pytest.raises(ValueError):
        current_scene(prism=101)


def test_real_crop_does_not_inherit_atmospheric_controls(monkeypatch):
    from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
    modal = Step4AugmentationModal.__new__(Step4AugmentationModal)
    modal._scene_controls = {}
    modal._procedural_settings = None
    modal.target = "char"
    assert "weather" not in dict(modal._domain_toolboxes())
    assert modal._toolbox_fields("weather") == []
    modal.target = "plate"
    assert "weather" in dict(modal._domain_toolboxes())
    old = engine.AugmentationProfile(task_target="char", rain_strength=.45, brightness_limit=.12)
    monkeypatch.setattr(ui, "confirm_migration", lambda *args: False)
    with pytest.raises(ui.MigrationCancelled):
        ui.review_crop(old, None)
    monkeypatch.setattr(ui, "confirm_migration", lambda *args: True)
    updated = ui.review_crop(old, None)
    assert updated.rain_strength == 0 and old.rain_strength == .45
    assert updated.brightness_limit == old.brightness_limit


def test_strap_is_resolved_and_its_material_controls_transmission(plate):
    p = profile(pressure_mm=0, strap_count=1, strap_x=35, strap_width=7)
    black = render.with_effects(plate, p, 212)
    clear = render.with_effects(plate, replace(p, strap_material="translucent"), 212)
    strip = black.visibility['opaque'][32]
    assert 2 <= np.count_nonzero(strip) <= 5
    assert np.count_nonzero((strip > 0) & (strip < 1)) <= 2
    assert not clear.visibility['opaque'].any()
    assert np.all(clear.visibility['attenuation'][32,strip == 1] > 0)
    assert np.all(clear.visibility['attenuation'][32,strip == 1] < 1)
    assert np.array_equal(clear.masks, black.masks)
    assert not np.array_equal(clear.working_image, black.working_image)


def test_changing_view_does_not_move_the_glass(plate):
    scene = Scene(plate, create_backend("cpu"))
    try:
        f = Frame(camera(), profile(camera_drops=61.), 64, lights())
        scene.draw(f)
        mask = scene.glass["mask"]
        scene.draw(replace(f, view=camera(57., 27.)))
        assert mask is scene.glass["mask"]
        scene.draw(replace(f, profile=profile()))
        assert not scene.glass
    finally:
        scene.close()
        scene.backend.close()


@pytest.mark.parametrize("key", sorted(OPTICAL_KEYS))
def test_lens_reacts_to_bright_source_without_illuminating_darkness(key):
    dark = np.zeros((91, 251, 3), "uint8")
    bright = dark.copy()
    bright[41:44, 64:67] = (235, 250, 255)
    p = lamp(**{key: 90})
    emitters = plate_optics.emitters(p, dark.shape[:2])
    assert not plate_optics.lens(dark, p, emitters, 1).any()
    out = plate_optics.lens(bright, p, emitters, 1)
    assert not np.array_equal(out, bright)
    assert np.array_equal(out, plate_optics.lens(bright, p, emitters, 1))
    assert np.array_equal(plate_optics.lens(bright, lamp(), emitters, 1), bright)


def test_camera_glass_bends_rays_at_fixed_screen_positions(plate):
    p = profile(camera_drops=60)
    a = render.with_effects(plate, p, 212)
    # Translate towards the EU strip, leaving all eight characters in frame.
    b = render.with_effects(plate, replace(p, geometry_translate_x=-.08, mz_work_area_mode="original"), 212)
    assert a.visibility["refraction"].max() > 0
    assert np.array_equal(a.visibility["refraction"], b.visibility["refraction"])
    assert not np.array_equal(a.image, b.image)
    assert np.array_equal(a.masks, plate.masks)
    assert render.evaluate_quality(a)["status"] == "rejected"
    assert np.array_equal(a.image, render.with_effects(plate, p, 212).image)


@pytest.mark.parametrize("key", ["wet_plate", "plate_ice", "plate_frost"])
def test_material_response_depends_on_light_not_only_on_base_image(plate, key):
    left = lamp()
    right = replace(left, traffic_headlight_source_world_x=.37, traffic_headlight_target_world_x=.21)
    a, b = [render.with_effects(plate, replace(q, **{key: 72}), 328) for q in (left, right)]
    dry_a, dry_b = [render.with_effects(plate, q, 328) for q in (left, right)]
    delta_a = a.image.astype("i")-dry_a.image
    delta_b = b.image.astype("i")-dry_b.image
    assert np.abs(delta_a-delta_b).mean() > .1
    assert np.array_equal(a.masks, b.masks)
    assert np.array_equal(a.visibility["refraction"], b.visibility["refraction"])


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_real_3d_observer_updates_without_baking_camera_into_source(plate, device):
    backend = create_backend(device)
    scene = Scene(plate, backend)
    original = plate.working_image.copy()
    try:
        p = lamp()
        lamps = (*plate_optics.emitters(p, plate.image.shape[:2]), *lights()[:2])
        f = Frame(camera(71., 9.), p, 83, lamps)
        initial = scene.draw(f)
        for key in ["brightness_limit","contrast_limit","saturation_limit","wet_plate","plate_frost",
                    "plate_ice","camera_drops","wear","scratches",*sorted(OPTICAL_KEYS)]:
            value = {"brightness_limit":.15, "contrast_limit":.12, "saturation_limit":.2}.get(key,76.)
            out = scene.draw(replace(f, profile=replace(p, **{key:value})))
            assert np.count_nonzero(initial != out) > 40, key
        scene.draw(replace(f, view=camera(49., 31.)))
        assert np.array_equal(initial, scene.draw(f))
        assert np.array_equal(original, plate.working_image)
        assert scene.stats["mesh"] == 1
        if device == "gpu":
            assert scene.stats["reads"] == scene.stats["frames"]
    finally:
        scene.close()
        if device == "gpu":
            assert not backend.allocated_bytes
        backend.close()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_camera_view_is_exact_generator_output(tmp_path, device):
    backend = create_backend(device)
    try:
        with sample_fixture(tmp_path, backend, "car_single", "TPI309UU", "ordinary", 2) as (base,path,_):
            p = lamp(wet_plate=64, plate_frost=42, strap_count=1, strap_x=43, lens_flare=53,
                     bokeh=22, camera_drops=46, brightness_limit=.08, starburst=28, seed=217)
            seed = procedural_preview_seed(base, p)
            expected = render.with_effects(base, p, seed, backend=backend)
            ok, reason, payload = engine.preview_augmentation_image(path, p, procedural_backend=backend)
            assert ok, reason
            np.testing.assert_array_equal(payload["augmented_rgb"], expected.image[:,:,::-1])
            assert payload["geometry"]["procedural_effect_seed"] == seed
    finally:
        backend.close()


def test_bundled_illustrations_are_bound_to_actual_examples():
    folder = Path(__file__).parents[1]/"auto_annotation_tool"/"assets"/"plate_scene_v5"
    sources = json.loads((folder/"SOURCES.json").read_text("utf8"))
    assert sources["version"] == SURFACE_V5
    for name, row in sources["images"].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == row["sha256"]
    for key in OPTICAL_KEYS:
        assert sources["images"][key+".png"]["changes"][key] == 90
        assert ui.guide(key) == key and key in ui.SCENE_GUIDE
