from pathlib import Path
import inspect
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace

from auto_annotation_tool.gui import z4_fine_tune_protocol as ft


def test_panel_is_not_removed_from_geometry():
    source = inspect.getsource(ft.refresh_visibility)
    assert "pack_forget" not in source
    assert "_fine_tune_active" not in source


def test_build_panel_registers_runtime_controls():
    source = inspect.getsource(ft.build_panel)
    for token in ("AMP", "Cache", "Workers", "Wykresy", "Seed", "Optimizer"):
        assert token in source
    assert "_ft_protocol_controls" in source
    assert "disclosure(host,parent,'Ustawienia zaawansowane')" in source


def test_refresh_disables_instead_of_hiding():
    source = inspect.getsource(ft.refresh_visibility)
    assert "widget.configure" in source
    assert "'disabled' if active or busy or pinned" in source


def test_advanced_form_edits_normal_training_and_locks_for_protocol():
    root=tk.Tk();root.withdraw()
    try:
        host=SimpleNamespace(frame=ttk.Frame(root),app=SimpleNamespace(palette={}),
            train_recommendation_note_var=tk.StringVar(root,value=''),mz_mode_var=tk.BooleanVar(root,value=False))
        fold=ft.build_panel(host,host.frame)
        assert not fold.body.winfo_manager()
        recipe=ft.request_protocol(host)
        assert recipe['online_augmentation']['profile']==ft.online.NEUTRAL
        assert recipe['augmentations']==[] and recipe['mosaic']==0
        assert 'ui_fine_tune_protocol' not in recipe  # preserve memory/optimizer policy
        fold.toggle();assert fold.body.winfo_manager()=='pack'
        assert all(str(w.cget('state'))==state for w,state in host._ft_protocol_controls)
        host.ft_workers_var.set(3);host.ft_seed_var.set(17)
        assert ft.request_protocol(host)['workers']==3 and ft.collect(host)['seed']==17
        host._mz_protocol={'schema':'test'};host.mz_mode_var.set(True);ft.refresh_visibility(host)
        assert all(str(w.cget('state'))=='disabled' for w,_ in host._ft_protocol_controls)
        host.mz_mode_var.set(False);ft.refresh_visibility(host)
        assert all(str(w.cget('state'))==state for w,state in host._ft_protocol_controls)
    finally:root.destroy()


def test_runtime_forces_refresh_after_selecting_fine_tune_parent():
    root = Path(__file__).resolve().parents[1]
    runtime = (root / "auto_annotation_tool/gui/z4_training_runtime.py").read_text(encoding="utf-8-sig")
    start = runtime.index("def _select_selected_run_as_fine_tune_base")
    end = runtime.find("\ndef ", start + 10)
    chunk = runtime[start:end if end > start else len(runtime)]
    assert "z4_fine_tune_protocol.refresh_visibility(self)" in chunk


def test_collapsing_deep_group_does_not_leave_blank_scrolled_viewport():
    root=tk.Tk();root.geometry('420x260')
    try:
        canvas=tk.Canvas(root);canvas.pack(fill='both',expand=True)
        content=tk.Frame(canvas);canvas.create_window(0,0,window=content,anchor='nw',width=380)
        host=SimpleNamespace(frame=content,app=SimpleNamespace(palette={}),
            _sync_train_left_scrollregion=lambda:canvas.configure(scrollregion=canvas.bbox('all')))
        fold=ft.disclosure(host,content,'Augmentacja')
        for i in range(40):ttk.Label(fold.body,text=str(i)).pack()
        fold.toggle();root.update();canvas.yview_moveto(1);root.update()
        fold.toggle();root.update()
        assert canvas.canvasy(0)<=canvas.bbox('all')[3]
        assert canvas.yview()[0]==0
    finally:root.destroy()


def test_start_hint_tracks_profile_edits_and_reset_without_changing_gate():
    root=tk.Tk();root.withdraw()
    try:
        host=SimpleNamespace(frame=ttk.Frame(root),app=SimpleNamespace(palette={}),
            train_recommendation_note_var=tk.StringVar(root,value=''),
            mz_mode_var=tk.BooleanVar(root,value=False),
            _get_selected_training_target=lambda:'plate',
            train_start_gate_hint_lbl=ttk.Label(root,text='Materiał sprawdzony.\nPlan augmentacji: Neutralny ALPR.'))
        ft.build_panel(host,host.frame)
        host.ft_aug_profile_var.set(ft.online.LIBRARY);ft.apply_augmentation_profile(host)
        assert host.train_start_gate_hint_lbl.cget('text')=='Materiał sprawdzony.\nPlan augmentacji: '+ft.online.LIBRARY+'.'
        previous_hsv=host.ft_aug_hsv_v_var.get()
        host.ft_aug_profile_var.set(ft.online.CUSTOM);ft.apply_augmentation_profile(host)
        assert host.train_start_gate_hint_lbl.cget('text').endswith('Plan augmentacji: Własny.')
        assert host.ft_aug_hsv_v_var.get()==previous_hsv
        host.ft_aug_hsv_v_var.set('.2')
        assert host.train_start_gate_hint_lbl.cget('text').endswith('Plan augmentacji: Własny.')
        host.ft_aug_profile_var.set(ft.online.NEUTRAL);ft.apply_augmentation_profile(host)
        assert host.train_start_gate_hint_lbl.cget('text').endswith('Plan augmentacji: Neutralny ALPR.')
        host.train_start_gate_hint_lbl.configure(text='Brak materiału. Wybierz dataset.')
        host.ft_aug_hsv_v_var.set('.1')
        assert host.train_start_gate_hint_lbl.cget('text')=='Brak materiału. Wybierz dataset.'
    finally:root.destroy()
