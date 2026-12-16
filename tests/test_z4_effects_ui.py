"""Interaction contracts for the two real Tk dialogs, without starting training."""
from dataclasses import asdict, replace
import random
import tkinter as tk
from tkinter import ttk
from unittest.mock import Mock

import pytest

from auto_annotation_tool.gui.form_scroll import FormScroll
from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
from auto_annotation_tool.gui.z4_effects_ui import plan_summary
from auto_annotation_tool.gui.z4_pz1_copy import EFFECTS, EFFECT_MODES
from auto_annotation_tool.training import dataset_augmentation as engine
from auto_annotation_tool.training.augmentation_ranges import SPEC_BY_KEY
from auto_annotation_tool.training.pz1_image_count import fit_image_count
from auto_annotation_tool.training.pz1_procedural_plan import planned_requests


@pytest.fixture
def root():
    app = tk.Tk()
    app.geometry("840x540+0+0")
    yield app
    app.destroy()


def children(w):
    for child in w.winfo_children():
        yield child
        yield from children(child)


def wheel(w, delta):
    w.event_generate("<MouseWheel>", delta=delta, x=3, y=3)
    w.update_idletasks()


def test_nested_wheel_native_widgets_endpoints_drag_and_cleanup(root):
    outer = tk.Canvas(root, highlightthickness=0, height=400, width=500, scrollregion=(0, 0, 500, 3000))
    outer.pack()
    form = ttk.Frame(outer)
    outer.create_window(0, 0, anchor="nw", window=form)
    canvas = tk.Canvas(form, height=210, width=420, highlightthickness=0, scrollregion=(0, 0, 420, 2000))
    canvas.pack(side="left")
    bar = ttk.Scrollbar(form, command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    bar.pack(side="left", fill="y")
    fields = ttk.Frame(canvas)
    canvas.create_window(0, 0, anchor="nw", window=fields)
    number = ttk.Spinbox(fields, from_=0, to=10)
    number.set("7")
    number.pack()
    choice = ttk.Combobox(fields, values=("A", "B", "C"), state="readonly")
    choice.current(1)
    choice.pack()
    table = ttk.Treeview(fields, show="tree", height=3)
    table.pack()
    for i in range(24):
        table.insert("", "end", text=str(i))
    FormScroll(outer, outer)
    control = FormScroll(form, canvas)
    control.attach()
    root.update()
    choice.focus_force()
    root.update()
    start = canvas.canvasy(0)
    for delta in (-15, -15, -30, -60):
        wheel(number, delta)
    assert canvas.canvasy(0) - start == control.step
    wheel(choice, -360)
    wheel(choice, 120)
    assert canvas.canvasy(0) - start == 3 * control.step
    assert number.get() == "7" and choice.get() == "B" and root.focus_get() == choice
    assert outer.yview()[0] == 0
    before = canvas.yview()
    wheel(table, -120)
    assert table.yview()[0] > 0 and canvas.yview() == before and not table.selection()
    canvas.yview_moveto(1)
    wheel(canvas, -120)
    assert canvas.yview()[1] == 1 and outer.yview()[0] == 0
    canvas.yview_moveto(0)
    root.update()
    thumb = next(y for y in range(bar.winfo_height()) if str(bar.identify(bar.winfo_width()//2, y)).endswith("thumb"))
    center = bar.winfo_width() // 2
    bar.event_generate("<ButtonPress-1>", x=center, y=thumb)
    bar.event_generate("<B1-Motion>", x=center, y=thumb+50)
    bar.event_generate("<ButtonRelease-1>", x=center, y=thumb+50)
    root.update()
    assert canvas.yview()[0] > 0 and tuple(map(float, bar.get())) == canvas.yview()
    assert outer.yview()[0] == 0
    overlay = tk.Toplevel(root)
    overlay.update()
    overlay.grab_set()
    before = canvas.yview()
    wheel(number, -120)
    assert canvas.yview() == before
    overlay.destroy()
    wheel(number, 120)
    tag = control.tag
    form.destroy()
    root.update()
    assert not root.tk.call("bind", tag, "<MouseWheel>")


def test_edit_profile_and_wheel_transactions(root, tmp_path, monkeypatch):
    draft = dict(clean_percent=50, variants=1, scope="TRAIN",
                 entries=[{"count": 10}], counts={"train": 10})
    original = engine.AugmentationProfile(task_target="char", seed=173,
                                           rain_strength=0, randomness_mode="realistic")
    dialog = Step4AugmentationModal(root, target="char", profile=original, procedural_settings=draft)
    try:
        root.update()
        assert dialog.window.title() == EFFECTS["E01"]
        assert len(dialog._toolbox_buttons) == 8
        dialog._toolbox_buttons["weather"].invoke()
        root.update()
        # Compact rows may fit in the initial window. Exercise the wheel
        # with a genuinely overflowing viewport, independent of screen DPI.
        if dialog.toolbox_body_canvas.yview()==(0.,1.):
            dialog.window.state("normal")
            dialog.window.geometry("1010x560+0+0")
            root.update()
        assert dialog.toolbox_body_canvas.yview()[1]<1.
        before = asdict(dialog._profile_from_vars())
        view = dialog.toolbox_body_canvas
        revision = (dialog._raw_preview_request_id, dialog._effect_preview_request_id)
        for cls in ("TLabel", "TScale", "TEntry"):
            field = next(w for w in children(dialog.toolbox_body) if w.winfo_class() == cls)
            view.yview_moveto(0)
            wheel(field, -60)
            assert view.canvasy(0) == dialog.inspector_scroll.step // 2
        wheel(next(w for w in children(dialog.footer_frame) if isinstance(w, ttk.Spinbox)), -120)
        assert dialog._material_fields["clean_percent"].get() == "50"
        assert before == asdict(dialog._profile_from_vars())
        assert revision == (dialog._raw_preview_request_id, dialog._effect_preview_request_id)
        field = next(w for w in children(dialog.toolbox_body) if w.winfo_class() == "TEntry")
        field.delete(0, "end")
        field.insert(0, "0,35")
        field.focus_force()
        root.update()
        field.event_generate("<Return>")
        assert dialog.rain_var.get() == pytest.approx(.35)
        dialog.rain_var.set(0)
        edited = asdict(dialog._profile_from_vars())
        child = dialog._open_manual_randomness_modal()
        root.update()
        assert child.group_state.cget("text") == EFFECTS["E12"]
        initial = child.draft.export(), child._revision, child.preview_seeds
        for widget in (child.nav, child.mode_choice, child.view_selector, child.preview_status,
                       next(w for w in children(child.fields) if isinstance(w, ttk.Spinbox))):
            wheel(widget, -120)
        assert initial == (child.draft.export(), child._revision, child.preview_seeds)
        child._set(SPEC_BY_KEY["rain_strength"], True, .5)
        assert child.group_state.cget("text") == EFFECTS["E12.draw"]
        child.reroll()
        assert initial[2] != child.preview_seeds
        child.close()
        assert edited == asdict(dialog._profile_from_vars())
        child = dialog._open_manual_randomness_modal()
        child._set(SPEC_BY_KEY["rain_drop_size"], True, .03)
        child.apply()
        saved = dialog._profile_from_vars()
        assert saved.seed == 173 and saved.randomness_mode == "manual"
        assert dialog.randomness_mode_var.get() == EFFECT_MODES["manual"]
        target = tmp_path / "saved.json"
        monkeypatch.setattr(dialog, "_augmentation_preset_initial_dir", lambda: tmp_path)
        monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(target))
        monkeypatch.setattr("tkinter.filedialog.askopenfilename", lambda **kw: str(target))
        monkeypatch.setattr("tkinter.messagebox.showinfo", Mock())
        dialog._save_augmentation_profile_to_preset()
        dialog.rain_var.set(.2)
        dialog._load_augmentation_profile_from_file()
        assert asdict(saved) == asdict(dialog._profile_from_vars())
        assert draft["clean_percent"] == 50 and draft["variants"] == 1
        dialog._material_fields["variants"].set("3")
    finally:
        dialog._cancel()
    assert draft["variants"] == 1


@pytest.mark.parametrize("percent", [0, 50, 98, 100])
@pytest.mark.parametrize("variants", [1, 3])
def test_balance_uses_native_plan_per_role(percent, variants):
    config = dict(entries=[dict(count=25), dict(count=10)], clean_percent=percent, variants=variants)
    requested = planned_requests(config)
    fit = fit_image_count(config, requested)
    text = plan_summary(dict(config, counts={"train": requested, "val": 0}), percent, variants)
    assert "TRAIN" in text and "VAL" in text and "TEST" not in text
    assert f"maks. {planned_requests(fit)} " in text
    if percent == 0 and variants == 3:
        assert "Nie można uzgodnić" in plan_summary(dict(config, counts={"train": 4}), percent, variants)


@pytest.mark.parametrize("target", ["plate", "char"])
def test_opening_and_cancelling_variability_preserves_sampler(root, target):
    base = engine.AugmentationProfile(task_target=target, rain_strength=.4, seed=73).normalized()
    dialog = Step4AugmentationModal(root, target=target, profile=base)
    try:
        for mode in EFFECT_MODES:
            dialog._apply_profile_to_vars(replace(base, randomness_mode=mode))
            before = dialog._profile_from_vars().normalized()
            assert before.randomness_mode == mode
            variation = dialog._open_manual_randomness_modal()
            assert variation.draft.render_profile() == before
            variation._set_group(True)
            variation.close()
            after = dialog._profile_from_vars().normalized()
            assert after == before
            for seed in [42, 59, 20261213]:
                assert engine._jitter_augmentation_profile(before, random.Random(seed)) == (
                    engine._jitter_augmentation_profile(after, random.Random(seed)))
    finally:
        dialog._cancel()
