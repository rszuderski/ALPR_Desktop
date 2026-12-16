from copy import deepcopy
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_semantic_ui import close
from test_pz1_procedural_stage3b2a import config
from test_pz1_effect_sets_v6 import mixture,profile
from auto_annotation_tool.gui.z4_effect_set_dialog import EffectSetDialog
from auto_annotation_tool.synthetic_plates import render
from auto_annotation_tool.training import dataset_augmentation as api


def wait_preview(root,dialog):
    deadline=time.monotonic()+35
    while time.monotonic()<deadline and (not dialog.ready or not dialog.rendered):pump(root,.03)
    assert dialog.ready and dialog.rendered,dialog.notice.cget('text')


def test_native_preview_cancels_stale_work_and_wheel_does_not_change_choices(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    from auto_annotation_tool import desktop_device
    monkeypatch.setattr(desktop_device,'selection',lambda *a:'cpu')
    library=tmp_path/'library';library.mkdir();monkeypatch.setattr(api,'get_augmentation_presets_dir',lambda *a:library)
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._ensure_step4_train_tab_built();host.main_nb.select(host.tab_train);pump(root,.2)
        panel=host._dynamic_mz_panel;panel.override=config();panel.effect_set=mixture((10000,));panel._effects_initialized=True
        dialog=EffectSetDialog(panel);wait_preview(root,dialog)
        visible=[label.master for label,canvas in dialog.cards if label.master.winfo_ismapped()]
        assert len(visible)==2
        assert abs(visible[0].winfo_width()-visible[1].winfo_width())<=1
        assert sum(w.winfo_width() for w in visible)>=dialog.preview_frame.winfo_width()-16
        for i in range(10):dialog.draft.add(profile('Własny profil '+str(i),motion_kmh=12+i))
        dialog.refresh_rows();dialog.window.geometry('1100x650');pump(root,.2)
        calls=[];original=render.with_effects
        def counted(*a,**kw):calls.append(kw.get('cancel'));return original(*a,**kw)
        monkeypatch.setattr(render,'with_effects',counted)
        for i in range(30):dialog.show_selection(i%len(dialog.draft.rows))
        wait_preview(root,dialog)
        assert dialog.rendered[1][0]==dialog.draft.rows[29%len(dialog.draft.rows)]['profile']['name']
        assert len(calls)<=4, len(calls)
        from auto_annotation_tool.training import pz1_effect_sets as sets
        from auto_annotation_tool.training.plate_scene_profile import current_scene,scene_record
        library_profile=sets.snapshot(scene_record(current_scene(randomness_mode='soft',night_strength=.15)),name='Inny profil biblioteki',origin='test:library')
        key=library_profile['id']+'@'+library_profile['version'];dialog.entries[key]=library_profile;dialog.populate()
        draft_before=deepcopy(dialog.draft.rows);dialog.library.selection_set(key);dialog.library_selected();wait_preview(root,dialog)
        assert dialog.preview_source=='library' and dialog.rendered[1][0]==library_profile['name']
        dialog.reroll();wait_preview(root,dialog)
        assert dialog.rendered[1][0]==library_profile['name'] and dialog.draft.rows==draft_before
        assert str(dialog.next.cget('state'))==str(dialog.previous.cget('state'))=='disabled'
        dialog.show_selection(0);wait_preview(root,dialog)
        before=deepcopy(dialog.draft.rows);generation=dialog.generation
        canvas=dialog.selected_canvas;canvas.yview_moveto(0);pump(root)
        start=canvas.yview();assert start[1]<1
        for _ in range(4):canvas.event_generate('<MouseWheel>',delta=-15);pump(root,.015)
        assert canvas.yview()[0]>start[0]
        field=next(w for w in dialog.rows.winfo_children() if isinstance(w,ttk.Entry))
        field.event_generate('<MouseWheel>',delta=-120);pump(root,.05)
        assert dialog.draft.rows==before and dialog.generation==generation
        original_quality=render.inspect_quality
        def failed_quality(*a,**kw):raise ValueError('controlled_base_quality_error')
        monkeypatch.setattr(render,'inspect_quality',failed_quality)
        dialog.show_selection(0);deadline=time.monotonic()+3
        while time.monotonic()<deadline and dialog.notice.cget('text')!='controlled_base_quality_error':pump(root,.03)
        assert dialog.notice.cget('text')=='controlled_base_quality_error' and not dialog.rendered
        monkeypatch.setattr(render,'inspect_quality',original_quality)
        dialog.show_selection(0);dialog.close();pump(root,.2)
        assert not errors,errors
    finally:close(root)
