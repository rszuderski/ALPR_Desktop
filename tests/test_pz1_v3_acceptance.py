"""V3 regressions for resources, pixel inspection and interrupted TRAIN writes."""
import random
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from auto_annotation_tool.gui import z4_effects_ui as ui
from auto_annotation_tool.gui.z4_sample_inspection import measurements
from auto_annotation_tool.synthetic_plates import batch, render
from auto_annotation_tool.training import dataset_augmentation as aug, resource_monitor
from auto_annotation_tool.training.plate_scene_profile import current_scene, scene_record


def test_system_warning_is_not_adapter_pressure(monkeypatch):
    label = Mock(_memory_notice=None)
    paint = Mock()
    monkeypatch.setattr(ui.help_ui, "status", paint)
    for load in (87, 88, 88, 86):
        ui.memory(label, None, dict(ram_percent=load, ram_available_mib=523,
                                     gpu={"devices": [{"free_mib": 4000}]}))
    assert paint.call_count == 2
    text = paint.call_args_list[0].args[2]
    assert "RAM systemu" in text and "523 MiB" in text and "88%" in text and "4000" not in text
    assert "≥" not in paint.call_args.args[2]
    ui.memory(label, None, dict(ram_percent=84, ram_available_mib=1300))
    assert not label._memory_notice
    for data in ({}, {"ram_percent": 94}, {"ram_percent": 93, "ram_available_mib": 0, "stale": True}):
        ui.memory(label, None, data)
        assert not label._memory_notice


def test_missing_gpu_or_commit_is_unavailable():
    text = resource_monitor.format_desktop_resources(dict(ram_used_mib=7330, ram_total_mib=8000,
        ram_percent=91.6, ram_available_mib=670, process_mib=231, gpu={"available": False}))
    assert "670 MiB" in text and "231 MiB" in text and "VRAM: N/D" in text and "N/D/N/D" in text
    assert "RAM: N/D" in resource_monitor.format_desktop_resources({})


def test_trace_detach_is_scoped_to_the_owner():
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.withdraw()
    try:
        model = tk.StringVar(root)
        callbacks = []
        model.trace_add("write", lambda *_: callbacks.append("outside"))
        for _ in range(10):
            frame = ttk.Frame(root)
            ui.watch_value(frame, model, lambda *_: callbacks.append("inside"))
            frame.destroy()
            assert len(model.trace_info()) == 1
        model.set("next")
        assert callbacks == ["outside"]
    finally:
        root.destroy()


def test_noop_preserves_direct_tuning_without_loading_optional_backends(monkeypatch):
    p = aug.AugmentationProfile(brightness_limit=.2, blur_enabled=False, blur_strength=0, flare_strength=0)
    image = np.full((32, 96, 3), 101, np.uint8)
    monkeypatch.setattr(aug, "_load_albumentations", lambda: pytest.fail("unnecessary import"))
    assert np.array_equal(aug._apply_albumentations_image_effects(image, p, seed=4),
                          aug._apply_direct_image_tuning(image, p))


def test_cached_paths_resolve_each_new_surface_independently():
    rng = random.Random(64)
    paths = [(rng.randint(-5, 65), rng.randint(0, 40), rng.uniform(-1, 1),
              rng.uniform(-1, 1), rng.uniform(.25, 16)) for _ in range(750)]
    cache = {}
    for y in (18, 30, 0):
        edge = np.zeros((40, 64), np.float32)
        edge[y, :] = 1.
        surface = (edge, np.zeros_like(edge), np.ones_like(edge))
        hits = aug._phase_contacts(surface, paths, cache)
        expected = {i: hit for i, p in enumerate(paths)
                    if (hit := aug._first_rain_contact(surface, *p)) is not None}
        assert hits == expected
        assert hits == aug._stream_phase_contacts(surface, paths)


def test_native_output_is_distinct_from_render_and_view():
    payload = dict(full_output_size=[256, 64], full_raster_size=[256, 64],
                   geometry=dict(procedural_rasterization=dict(working_size=[1024, 256])),
                   procedural_quality={"status": "rejected"}, train_qualified=False)
    text = ui.image_status(payload, 1.)
    assert all(value in text for value in ("256×64", "1024×256", "100%", "Tylko podgląd"))
    assert "100%" not in ui.image_status(payload, 1., scene=True)


def test_measurement_table_uses_the_production_receipt():
    base = render.render_clean("SBI8K88", "ordinary", seed=31, quality={"supersampling": 2})
    # 50% is an inter-character gap for this registration. Aim at the 8.
    left, _, right, _ = base.reference["glyphs"][3]["bbox"]
    profile = current_scene(aug.AugmentationProfile(task_target="char"), strap_count=1,
                            strap_x=(left+right)*50/base.image.shape[1], strap_angle=4., strap_width=10.)
    result = render.with_effects(base, profile, 91, sample_variation=False)
    report = render.inspect_quality(result)
    rows = list(measurements(report))[1:]
    assert report["status"] == "rejected" and len(rows) == len(result.masks)
    assert any(f["code"] == "OCCLUSION_UNVERIFIED" for f in report["failures"])
    for row, check in zip(rows, report["checks"]):
        assert row[3] == f"{check['visible_pixels']} / {check['physical_pixels']}"
        assert row[5] == check["refracted_pixels"]


def _config():
    profile = current_scene(aug.AugmentationProfile(task_target="char", randomness_mode="fixed"),
                            bend_mm=12.)
    return dict(entries=[dict(geometry="car_single", category="ordinary", count=3, prefixes=[])],
                seed=65, mode="random", targets={}, clean_percent=0, variants=1,
                effects=scene_record(profile), render_quality={"supersampling": 2, "downsample": "area"},
                context={"project": "", "iteration": 0}, backend="cpu",
                qualification_policy=render.qualification_policy_record())


@pytest.mark.parametrize("stage", ["label", "journal", "memory"])
def test_failed_attempt_resumes_with_same_seed_and_no_loss(tmp_path, monkeypatch, stage):
    root, config = tmp_path / "isolated", _config()
    progress = []
    atomic, append, effect = batch.atomic, batch._append, batch.with_effects

    def write(path, data):
        if len(progress) == 1 and Path(path).suffix == ".txt":
            raise OSError("V3 controlled label failure")
        atomic(path, data)

    def journal(path, entry):
        if len(progress) == 1:
            raise OSError("V3 controlled journal failure")
        append(path, entry)

    def render_effect(*args, **kwargs):
        if len(progress) == 1:
            raise MemoryError("V3 controlled RAM exhaustion")
        return effect(*args, **kwargs)

    with monkeypatch.context() as mp:
        name, action = {"label": ("atomic", write), "journal": ("_append", journal),
                        "memory": ("with_effects", render_effect)}[stage]
        mp.setattr(batch, name, action)
        with pytest.raises((OSError, MemoryError), match="V3 controlled"):
            batch.generate_batch(root, "sample", config, progress=progress.append)
    partial = next(root.glob("*.pending"))
    fatal = batch.read(partial/"last_generation_failure.json")
    assert fatal["reason_code"] == ("RESOURCE_ERROR" if stage == "memory" else "IO_ERROR")
    assert not (partial/"data.yaml").exists()
    first, = list(batch._journal(partial))
    assert first["status"] == "accepted"
    digest = batch.sha(partial/first["item"]["image_path"])
    result = batch.generate_batch(root, "sample", config, progress=progress.append)
    ready = Path(result["path"])
    records = list(batch._journal(ready))
    assert len(records) == len(progress) == 3 and records[0] == first
    assert records[1]["effect_seed"] == fatal["request"]["effect_seed"]
    assert batch.sha(ready/first["item"]["image_path"]) == digest
    assert batch.verify_dataset(ready)["total"] == 3


def test_incomplete_pair_cannot_overwrite_an_unexpected_file(tmp_path):
    base = render.render_clean("SBI8K88", "ordinary", seed=31, quality={"supersampling": 2})
    dest = tmp_path / "labels/train/example.txt"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"other")
    with pytest.raises(render.SampleIntegrityError):
        batch._write_sample(tmp_path, "example", base)
    assert dest.read_bytes() == b"other" and not (tmp_path/"images/train/example.png").exists()
