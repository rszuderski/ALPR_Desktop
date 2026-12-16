"""Scoped checks of the common ALPR device, recipe and material dependencies."""
from dataclasses import asdict, replace
import copy
import json
import random
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from auto_annotation_tool import desktop_device
from auto_annotation_tool.gui.app import AutoAnnotationApp
from auto_annotation_tool.gui.z4_pz1_copy import GPU_IN_USE
from auto_annotation_tool.gui import z4_plate_scene_ui as scene_ui
from auto_annotation_tool.training import dataset_augmentation as d
from auto_annotation_tool.training.augmentation_ranges import public_specs, RangeDraft
from auto_annotation_tool.training.plate_scene_profile import (
    current_scene, scene_record, scene_from, CURRENT, RETIRED, VERSION,
)
from auto_annotation_tool.synthetic_plates import plate_scene, render
from auto_annotation_tool.synthetic_plates.backend import create_backend


def gate():
    app = object.__new__(AutoAnnotationApp)
    app._processing_state_lock = threading.RLock()
    app._exclusive_operation = None
    app._refresh_processing_state = Mock()
    app.update_status = Mock()
    app.append_global_terminal = Mock()
    app.global_yolo_device_var = Mock()
    app.global_yolo_device_var.get.return_value = "Auto"
    app._save_global_yolo_device_preference = Mock()
    return app


def test_local_gpu_ownership_survives_conflict_and_device_change():
    app = gate()
    assert app.try_begin_exclusive_operation("z4.training.run", "stub")[0]
    active = copy.deepcopy(app._exclusive_operation)
    assert not app.try_begin_exclusive_operation("z4.plates.7", "preview")[0]
    app.end_exclusive_operation("z4.plates.7")
    assert app.set_global_yolo_device_choice("CPU") is False
    app.update_status.assert_called_once_with(GPU_IN_USE, "warning")
    app.global_yolo_device_var.set.assert_not_called()
    app._save_global_yolo_device_preference.assert_not_called()
    assert app._exclusive_operation == active
    app.end_exclusive_operation("z4.training.run")
    assert app.try_begin_exclusive_operation("z4.training.run", "remote", remote=True)[0]
    assert app.try_begin_exclusive_operation("z4.plates.1", "preview")[0]
    app.end_exclusive_operation("z4.training.run")
    assert app._exclusive_operation["owner"] == "z4.plates.1"
    app.end_exclusive_operation("z4.plates.1")
    assert not app._exclusive_operation


def test_explicit_cpu_and_unavailable_gl(monkeypatch):
    from auto_annotation_tool.synthetic_plates import gpu
    ctor = Mock()
    monkeypatch.setattr(gpu, "OpenGLRenderer", ctor)
    monkeypatch.setattr(desktop_device, "preference", lambda: "CPU")
    assert create_backend().kind == "cpu"
    with pytest.raises(RuntimeError):
        create_backend("gpu")
    ctor.assert_not_called()
    monkeypatch.setattr(desktop_device, "preference", lambda: "cuda:0 (NVIDIA GTX)")
    ctor.return_value.description = {"name": "Intel UHD Graphics"}
    with pytest.raises(RuntimeError):
        create_backend()
    ctor.return_value.close.assert_called_once()


def recipe(**kw):
    return current_scene(d.AugmentationProfile(task_target="char", randomness_mode="fixed",
                                              night_light_strength=0., dark_relief_strength=0.,
                                              mz_work_area_mode="original"), **kw)


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("SBI8K88", "ordinary", seed=31, quality={"supersampling": 2})


def test_flat_is_current_and_exact(plate):
    original = recipe()
    x = render.with_effects(plate, original, 91)
    assert x.reference["effect_stage"] == CURRENT == x.reference["scene"]["version"]
    assert x.reference["scene"]["flat"]
    assert x.reference["rasterization"]["pipeline"][1] == CURRENT
    assert np.array_equal(x.image, plate.image) and np.array_equal(x.masks, plate.masks)
    assert render.evaluate_quality(x)["status"] == render.evaluate_quality(plate)["status"]


def test_cache_only_skips_precolor_layers(plate, monkeypatch):
    p = recipe(bend_mm=14., rim_mm=1., camera_drops=45., rain_strength=.34)
    call = Mock(wraps=plate_scene._paint_plate)
    monkeypatch.setattr(plate_scene, "_paint_plate", call)
    x = render.with_effects(plate, p, 67, include_debug="surface")
    edit = replace(p, brightness_limit=.1)
    y = render.with_effects(plate, edit, 67, include_debug="surface")
    assert call.call_count == 1
    assert not np.array_equal(x.image, y.image)
    assert np.array_equal(x.masks, y.masks)
    assert x.reference["scene"]["layers"] == y.reference["scene"]["layers"]
    fresh = render.with_effects(plate, edit, 67)
    assert np.array_equal(fresh.image, y.image)
    assert render.evaluate_quality(fresh) == render.evaluate_quality(y)
    assert call.call_count == 2
    z = render.with_effects(plate, edit, 68, include_debug="surface")
    assert z.reference["scene"]["camera_mask_sha256"] != y.reference["scene"]["camera_mask_sha256"]


def test_light_does_not_change_physical_projection(plate, monkeypatch):
    p = recipe(bend_mm=17., rim_mm=1., gloss=40, strap_count=1)
    raster = Mock(wraps=plate_scene._raster)
    monkeypatch.setattr(plate_scene, "_raster", raster)
    a = render.with_effects(plate, p, 91, include_debug=True)
    b = render.with_effects(plate, replace(p, traffic_headlight_strength=.7), 91, include_debug=True)
    assert sum(bool(c.kwargs.get("check")) for c in raster.call_args_list) == 1
    assert np.array_equal(a.masks, b.masks) and not np.array_equal(a.image, b.image)
    assert a.reference["scene"]["strap_sha256"] == b.reference["scene"]["strap_sha256"]


def test_one_parameter_owner_and_roundtrip(tmp_path):
    p = recipe(bend_mm=-7, strap_material="translucent")
    specs = public_specs("char", spatial=CURRENT)
    keys = [field for s in specs for field in s.fields]
    assert not RETIRED.intersection(keys)
    assert len(set(keys)) == len(keys)
    assert {s.key: s.group for s in specs}["dark_relief_strength"] == "material"
    draft = RangeDraft(p)
    draft.set(next(s for s in specs if s.key=="wet_plate"), True, 18)
    profile = draft.render_profile()
    path = d.save_augmentation_preset(profile, "new", destination=tmp_path / "new.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert not RETIRED.intersection(saved["profile"])
    restored = d.load_augmentation_preset(path, target="char")
    assert scene_record(profile) == scene_record(restored)
    assert any(d._jitter_augmentation_profile(restored, random.Random(i)).wet_plate > 0 for i in range(10))
    with pytest.raises(ValueError):
        d.augmentation_profile_from_mapping(dict(saved["profile"], water_film_strength=.7))


def test_old_recipe_can_be_cancelled_or_migrated_without_editing_it(tmp_path, monkeypatch):
    old = d.AugmentationProfile(task_target="char", plate_reflect_curve_strength=.5, water_film_strength=.4)
    path = d.save_augmentation_preset(old, "old", destination=tmp_path / "old.json")
    original = path.read_bytes()
    loaded = d.load_augmentation_preset(path, target="char")
    assert loaded.plate_reflect_curve_strength == .5
    with pytest.raises(ValueError):
        current_scene(loaded)
    rows = scene_ui.migration_rows(loaded)
    assert len(rows) == 2 and all(len(row)==3 for row in rows)
    monkeypatch.setattr(scene_ui, "confirm_migration", lambda *args: False)
    with pytest.raises(scene_ui.MigrationCancelled):
        scene_ui.import_recipe(loaded, None)
    monkeypatch.setattr(scene_ui, "confirm_migration", lambda *args: True)
    migrated = scene_ui.import_recipe(loaded, None)
    assert migrated.scene_version == CURRENT and migrated.bend_mm == migrated.wet_plate == 0.
    assert original == path.read_bytes()
    historic = scene_from(d.AugmentationProfile(task_target="char"), bend_mm=12.)
    assert historic.scene_version == VERSION and current_scene(historic).bend_mm == 12.


def test_legacy_and_current_are_distinct(plate):
    from auto_annotation_tool.training.plate_scene_profile import SURFACE_V5
    v2 = scene_from(d.AugmentationProfile(task_target="char", randomness_mode="fixed"), bend_mm=14.)
    legacy = d.augmentation_profile_from_mapping(asdict(v2), target="char")
    a = render.with_effects(plate, legacy, 91)
    migrated = current_scene(legacy)
    # V2–V5 shaded flat glyphs. Preserve the exact historic projection and
    # require the same projection in V6 with an explicitly flat impression.
    b = render.with_effects(plate, replace(migrated, dark_relief_strength=0.), 91)
    assert a.reference["effect_stage"] == VERSION and b.reference["effect_stage"] == CURRENT
    assert np.array_equal(a.masks, b.masks)
    historical = render.with_effects(plate, replace(migrated, scene_version=SURFACE_V5), 91)
    assert np.array_equal(a.masks, historical.masks)
    raised = render.with_effects(plate, migrated, 91)
    assert not np.array_equal(a.masks, raised.masks)
    assert len(raised.reference["scene"]["glyph_meshes"]) == len(a.masks)


def test_lossy_parameters_and_unknown_fields_require_confirmation(tmp_path, monkeypatch):
    legacy = d.AugmentationProfile(task_target="char", vehicle_speed=.6,
                                   water_film_unevenness=.66, dirt_flow_mass_min=.36)
    path = d.save_augmentation_preset(legacy, "older", destination=tmp_path / "older.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["profile"]["future_field"] = 17
    data["profile"]["scene_view_pitch"] = 63
    ranges = data["profile"]["manual_randomness"]["groups"]["dirt"]
    ranges["fields"]["dirt_flow_points"].update(enabled=True, amount=14.)
    path.write_text(json.dumps(data), encoding="utf-8")
    initial = path.read_bytes()
    prompt = Mock(return_value=False)
    monkeypatch.setattr(scene_ui, "confirm_migration", prompt)
    with pytest.raises(scene_ui.MigrationCancelled):
        scene_ui.import_preset(path, None)
    changes = prompt.call_args.args[1]
    assert len(changes) == 6 and any("future_field" in field for field, _, _ in changes)
    assert any("±14%" in field for field, _, _ in changes)
    assert any("63°" in field for field, _, _ in changes)
    prompt.return_value = True
    new, protected = scene_ui.import_preset(path, None)
    assert protected and path.read_bytes() == initial
    assert not RETIRED.intersection(scene_record(new))
    prompt.reset_mock()
    now = d.save_augmentation_preset(new, "current", destination=tmp_path / "v3.json")
    assert scene_ui.import_preset(now, None) == (new, False)
    prompt.assert_not_called()


def test_photo_workers_serialize_and_keep_slot_after_window_closes(monkeypatch):
    from types import SimpleNamespace
    app = gate()
    callbacks = []
    app.root = SimpleNamespace(after=lambda ms, job: callbacks.append(job))
    monkeypatch.setattr(desktop_device, "_desktop", lambda: app)
    editor = SimpleNamespace()
    started, stop, done = threading.Event(), threading.Event(), threading.Event()
    def task():
        started.set()
        stop.wait(5)
        raise InterruptedError()
    assert not desktop_device.submit_preview(editor, task, "render")
    assert started.wait(5)
    assert not desktop_device.submit_preview(editor, done.set, "series")
    assert not done.is_set()
    assert desktop_device.submit_preview(SimpleNamespace(), done.set, "other")
    callbacks.pop()()
    assert not app.try_begin_exclusive_operation("z4.training.run", "stub")[0]
    stop.set()
    assert done.wait(5)
    editor._photo_queue[1][-1].result(timeout=5)
    callbacks.pop()()
    assert app._exclusive_operation is None and not callbacks


@pytest.mark.parametrize("saturation", [0., .34, .88, .9995, 1., 1.15, 2.])
def test_final_colour_preserves_direct_tuning_bytes(saturation):
    image = np.random.default_rng(413).integers(0, 256, (129, 301, 3), dtype=np.uint8)
    profile = recipe(contrast_limit=.14, brightness_limit=.12, saturation_limit=saturation)
    expected = d._apply_direct_image_tuning(image, profile)
    assert np.array_equal(plate_scene._final_colour(image, profile), expected)


def test_reopening_grid_checks_lease_recipe_and_seeds(monkeypatch, tmp_path):
    import queue
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z4_randomness_modal import RandomnessModal
    calls = []

    def render_series(path, profile, sample_seed, **options):
        calls.append(sample_seed)
        return True, "ok", {"augmented_rgb": np.zeros((22, 38, 3), np.uint8)}

    def deliver(editor, task, name):
        task()
        return ""

    render_series.validate_series = Mock()
    monkeypatch.setattr(desktop_device, "submit_preview", deliver)
    owner = SimpleNamespace(_preview_renderer=render_series)
    profile = recipe()
    path = tmp_path / "snapshot.png"

    def display(current=profile, seeds=(2, 4, 6)):
        form = object.__new__(RandomnessModal)
        form.closed = form._busy = False
        form.owner, form._revision, form._results = owner, 1, queue.Queue()
        form._pending, form.window = (1, path, current, seeds), Mock()
        form._display_previews = Mock()
        form._start_preview()
        form._poll_preview()
        return form._display_previews.call_args.args[0]

    assert all(x["ok"] for x in display())
    assert calls == [2, 4, 6]
    assert all(x["ok"] for x in display())
    render_series.validate_series.assert_called_once_with(path)
    assert calls == [2, 4, 6]
    render_series.validate_series.side_effect = ValueError("expired")
    assert all(not x["ok"] for x in display())
    assert calls == [2, 4, 6]
    display(replace(profile, bend_mm=12.))
    display(replace(profile, bend_mm=12.), (5, 6, 8))
    assert calls == [2, 4, 6, 2, 4, 6, 5, 6, 8]
