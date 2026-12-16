"""Procedural scene contracts. Never use an operator's input or project."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import render, batch
from auto_annotation_tool.synthetic_plates.plate_mesh import plate_mesh
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.training import dataset_augmentation as engine
from auto_annotation_tool.training.plate_scene_profile import PARAMETERS, PlateSceneProfile, VERSION
from auto_annotation_tool.training.augmentation_ranges import public_specs, RangeDraft


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("SBI8K88", "ordinary", seed=31, quality={"supersampling": 2})


def recipe(**changes):
    p = PlateSceneProfile(dark_relief_strength=0., night_light_strength=0., seed=24,
                          randomness_mode="fixed", mz_work_area_mode="original")
    return replace(p, **changes).normalized()


def test_neutral_scene_uses_original_pipeline_and_old_preset(tmp_path, plate):
    p = recipe()
    old = engine.AugmentationProfile(**{k: getattr(p, k) for k in engine.AugmentationProfile.__dataclass_fields__})
    path = engine.save_augmentation_preset(old, "old", destination=tmp_path / "old.json")
    assert "scene_version" not in path.read_text("utf-8")
    a = render.with_effects(plate, engine.load_augmentation_preset(path), 8)
    b = render.with_effects(plate, p, 8)
    assert b.visibility is None
    assert np.array_equal(a.image, b.image)
    assert np.array_equal(a.masks, b.masks)
    assert a.reference["glyphs"] == b.reference["glyphs"]
    assert render.evaluate_quality(a) == render.evaluate_quality(b)


@pytest.mark.parametrize("changes", [dict(scene_version="unknown"), dict(task_target="plate"),
    dict(bend_mm=25.), dict(plate_reflect_curve_strength=.5), dict(strap_count=.5), dict(gloss=float("nan"))])
def test_bad_input_fails_before_render(changes):
    with pytest.raises(ValueError):
        recipe(**changes)


def test_typed_ranges_and_snapshot_round_trip(tmp_path):
    p = recipe(bend_mm=-12., strap_count=1)
    specs = {s.key: s for s in public_specs("char", spatial=True)}
    assert all(s.key in specs for s in PARAMETERS)
    assert "plate_reflect_curve_strength" not in specs
    assert "bend_mm" not in {s.key for s in public_specs("char")}
    draft = RangeDraft(p)
    draft.set(specs["bend_mm"], True, 6.)
    draft.set_probability(specs["strap_count"], 0)
    draft.set_choices(specs["strap_material"], ["translucent"])
    profile = draft.render_profile()
    path = engine.save_augmentation_preset(profile, "new", destination=tmp_path / "scene.json")
    restored = engine.load_augmentation_preset(path, target="char")
    assert asdict(restored) == asdict(profile)
    with pytest.raises(ValueError):
        engine.load_augmentation_preset(path, target="plate")
    angles = set()
    for i in range(10):
        sampled = engine._jitter_augmentation_profile(restored, random.Random(i))
        assert sampled == engine._jitter_augmentation_profile(profile, random.Random(i))
        assert sampled.strap_count == 0 and sampled.strap_material == "translucent"
        assert -18 <= sampled.bend_mm <= -6
        angles.add(sampled.bend_mm)
    assert len(angles) > 1


@pytest.mark.parametrize("bend", [-24, 0, 24])
def test_arc_and_normals(bend):
    mesh = plate_mesh((520, 114), recipe(bend_mm=bend))
    assert np.allclose(np.linalg.norm(mesh.normals, axis=-1), 1)
    assert np.isclose(mesh.at(np.asarray(.5), np.asarray(.5))[2], bend, atol=.001)
    assert np.all(mesh.normals[..., 2] > 0)
    assert np.allclose(mesh.at(*mesh.uv.transpose(2, 0, 1)), mesh.positions)


def test_only_shape_inputs_can_rebuild_mesh():
    p = recipe(bend_mm=14.)
    a = plate_mesh((520, 114), p)
    assert a is plate_mesh((520, 114), replace(p, traffic_headlight_strength=.8))
    assert a is not plate_mesh((520, 114), replace(p, bend_mm=12.))
    assert not a.positions.flags.writeable


def test_opacity_and_final_measurement(plate, tmp_path):
    x1, _, x2, _ = plate.reference["glyphs"][3]["bbox"]
    p = recipe(strap_count=1, strap_x=(x1+x2)*50/256, strap_width=10, strap_angle=4, rim_mm=2)
    a = render.with_effects(plate, p, 91)
    b = render.with_effects(plate, replace(p, strap_material="translucent"), 91, include_debug=True)
    assert np.array_equal(a.masks, b.masks)
    assert b.debug["scene_tracks"]["straps"]
    assert {row[0] for row in b.reference["scene"]["components"]} == {"head", "tail", "band"}
    assert a.reference["scene"]["strap_sha256"] == b.reference["scene"]["strap_sha256"]
    bad = render.inspect_quality(a)
    assert "OCCLUSION_UNVERIFIED" in {f["code"] for f in bad["failures"]}
    assert bad["checks"][3]["visible_pixels"] < bad["checks"][3]["physical_pixels"]
    with pytest.raises(render.QualityRejected):
        batch._write_sample(tmp_path, "rejected", a)
    assert not list(tmp_path.rglob("*.png"))
    good = render.inspect_quality(b)
    assert good["status"] == "qualified" and 0 < good["checks"][3]["mean_transmission"] < 1
    original = b.image.copy()
    strict = render.evaluate_quality(b, render.QualificationPolicy(min_median_contrast=255.))
    assert "MEDIAN_CONTRAST" in {f["code"] for f in strict["failures"]}
    assert np.array_equal(original, b.image)
    b.visibility["attenuation"][0, 0] = .65
    assert render.evaluate_quality(b)["status"] == "integrity_error"


@pytest.mark.parametrize("key", ["camera_drops", "camera_snow", "camera_ice", "camera_frost"])
def test_locked_medium_and_physical_gt(plate, key):
    p = recipe(**{key: 71})
    a = render.with_effects(plate, p, 91)
    b = render.with_effects(plate, replace(p, geometry_scale=.75, geometry_translate_x=.09), 91)
    c = render.with_effects(plate, replace(p, traffic_headlight_strength=.6), 91)
    assert a.reference["scene"]["camera_mask_sha256"] == b.reference["scene"]["camera_mask_sha256"]
    assert a.reference["scene"]["camera_mask_sha256"] == c.reference["scene"]["camera_mask_sha256"]
    assert not np.array_equal(a.masks, b.masks) and np.array_equal(a.masks, c.masks)
    if key in ("camera_drops", "camera_ice"):
        assert "REFRACTION_UNVERIFIED" in {f["code"] for f in render.evaluate_quality(a)["failures"]}


def test_mixed_recipe_determinism_and_version(plate):
    p = recipe(bend_mm=20, strap_count=2, strap_x=15, strap_angle=3, slush=41, wet_plate=45,
               rim_mm=2, traffic_headlight_strength=.4, light_normal_strength=.2)
    a = render.with_effects(plate, p, 91, include_debug="surface")
    b = render.with_effects(plate, p, 91)
    assert a.reference["scene"] == b.reference["scene"]
    assert a.reference["scene"]["version"] == VERSION
    assert np.array_equal(a.image, b.image) and np.array_equal(a.masks, b.masks)
    assert render.evaluate_quality(a) == render.evaluate_quality(b)
    b.visibility = None
    assert render.evaluate_quality(b)["status"] == "integrity_error"
    with pytest.raises(ValueError, match="proceduralnej"):
        engine._render_mz_sample(plate.image, [], p, 91)


def test_optics_on_identical_input_and_no_hidden_cpu_fallback(plate, monkeypatch):
    try:
        gpu = create_backend("gpu")
    except RuntimeError as error:
        pytest.skip(str(error))
    try:
        p = recipe(rain_strength=.64, rain_lens_strength=.7, bend_mm=12.)
        ref = render.with_effects(plate, p, 91)
        actual = render.with_effects(plate, p, 91, backend=gpu)
        diff = cv2.absdiff(ref.image, actual.image)
        assert "OpenGL" in actual.reference["effect_execution"]["material"]
        assert diff.max() <= 2 and diff.mean() <= .1
        assert np.array_equal(ref.masks, actual.masks)
        assert render.evaluate_quality(ref)["status"] == render.evaluate_quality(actual)["status"]

        def lost(*a, **kwargs):
            raise RuntimeError("context lost")
        monkeypatch.setattr(gpu, "lens", lost)
        with pytest.raises(RuntimeError):
            render.with_effects(plate, p, 91, backend=gpu)
    finally:
        gpu.close()


def test_examples_match_the_registry():
    folder = Path(__file__).parents[1] / "auto_annotation_tool/assets/plate_scene_v2"
    register = json.loads((folder / "SOURCES.json").read_text("utf-8"))
    assert register["version"] == VERSION
    for name, digest in register["images"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
