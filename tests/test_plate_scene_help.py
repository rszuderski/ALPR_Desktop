"""Exercise the actual contextual cards without an image job or external resources."""
import tkinter as tk
from tkinter import ttk

from auto_annotation_tool.gui import z4_effects_ui as ui
from auto_annotation_tool.gui.z4_plate_scene_ui import SCENE_GUIDE, guide
from auto_annotation_tool.training.plate_scene_profile import PARAMETERS
from auto_annotation_tool.synthetic_plates import render


def test_all_scene_cards_use_bundled_examples_and_restore_grab(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Opening help must not render a new sample")

    monkeypatch.setattr(render, "with_effects", forbidden)

    def walk(widget):
        for child in widget.winfo_children():
            yield child
            yield from walk(child)

    root = tk.Tk()
    errors = []
    root.report_callback_exception = lambda *error: errors.append(error)
    try:
        root.geometry("960x620+0+0")
        root.update()
        root.grab_set()
        style = ui.DialogStyle(root)
        keys = {item.key: item.label for item in PARAMETERS}
        keys.update(strap_material="Materiał opaski", rain_lens_strength="Załamanie światła przez krople",
                    rain_alpha="Widoczność kropli", tyndall_strength="Efekt Tyndalla")
        for key, title in keys.items():
            anchor = ui.hint(root, style, "E02", title=title, text=SCENE_GUIDE[guide(key)], scene_key=key)
            anchor.pack()
            root.update()
            anchor.invoke()
            root.update()
            card = anchor.card
            assert card.title() == title and root.grab_current() is card
            photos = [w for w in walk(card.viewport) if isinstance(w, ttk.Label) and w.cget("image")]
            assert len(photos) >= 2, key
            if key in ("bend_mm", "fold_mm", "rain_alpha", "rain_lens_strength", "tyndall_strength"):
                assert any(isinstance(w, tk.Canvas) and w.find_all() for w in walk(card.viewport))
            next(w for w in walk(card) if isinstance(w, ttk.Button) and w["text"] == "Zamknij").invoke()
            root.update()
            assert root.grab_current() is root
            assert not errors, errors
            anchor.destroy()
    finally:
        root.destroy()


def test_reopen_spatial_recipe_does_not_restore_default_lighting():
    import pytest
    from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
    from auto_annotation_tool.training.plate_scene_profile import PlateSceneProfile

    p = PlateSceneProfile(bend_mm=-13, strap_count=1, strap_material="translucent",
                          night_light_strength=0., dark_relief_strength=0., randomness_mode="fixed")
    root = tk.Tk()
    try:
        with pytest.raises(ValueError, match="proceduralnej"):
            Step4AugmentationModal(root, target="char", profile=p)
        dialog = Step4AugmentationModal(root, target="char", profile=p, preview_renderer=lambda *_: None)
        root.update()
        reopened = dialog._profile_from_vars()
        assert reopened.night_light_strength == reopened.dark_relief_strength == 0.
        assert reopened.bend_mm == -13 and reopened.strap_material == "translucent"
        assert "mounts" in dialog._toolbox_buttons
        from auto_annotation_tool.training.plate_scene_profile import CURRENT
        assert not hasattr(dialog, "scene_toggle")
        assert reopened.scene_version == CURRENT
        assert "mounts" in dialog._toolbox_buttons
        for key in dialog._toolbox_buttons:
            dialog._toolbox_buttons[key].invoke()
            root.update_idletasks()
            assert dialog._profile_from_vars() == reopened
        dialog._reset_all_parameters()
        assert dialog._profile_from_vars().scene_version == CURRENT
        assert dialog._profile_from_vars().bend_mm == 0
        dialog._cancel()
    finally:
        root.destroy()
