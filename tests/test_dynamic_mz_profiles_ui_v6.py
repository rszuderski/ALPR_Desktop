from copy import deepcopy
from pathlib import Path
import time
import weakref
import tkinter as tk
from tkinter import filedialog,messagebox

from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_semantic_ui import close
from test_pz1_procedural_stage3b2a import config
from test_pz1_effect_sets_v6 import profile,mixture
from auto_annotation_tool.training import pz1_effect_sets as sets
from auto_annotation_tool.training import dataset_augmentation as api
from auto_annotation_tool.gui.z4_effect_set_dialog import EffectSetDialog
from auto_annotation_tool.gui import z4_augmentation_modal as editor


def test_native_library_draft_new_profile_and_cancel_preserve_previous_choice(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    for name in ('showerror','showwarning'):monkeypatch.setattr(messagebox,name,lambda *a,**k:errors.append(str(a)))
    monkeypatch.setattr(messagebox,'showinfo',lambda *a,**k:None)
    library=tmp_path/'library';library.mkdir()
    monkeypatch.setattr(api,'get_augmentation_presets_dir',lambda *a:library)
    from auto_annotation_tool import desktop_device
    monkeypatch.setattr(desktop_device,'selection',lambda *a:'cpu')
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._ensure_step4_train_tab_built();host.main_nb.select(host.tab_train);pump(root,.2)
        panel=host._dynamic_mz_panel;panel.override=config();panel.effect_set=mixture((9900,100));panel._effects_initialized=True
        before=deepcopy(panel.effect_set)
        dialog=EffectSetDialog(panel)
        until=time.monotonic()+35
        while time.monotonic()<until and (not dialog.ready or not dialog.rendered):pump(root,.04)
        assert dialog.ready and dialog.rendered, (errors,dialog.notice.cget('text'))
        assert abs(dialog.cancel.winfo_width()-dialog.apply.winfo_width())<=1
        assert len(dialog.draft.rows)==2 and len(dialog.share_vars)==2
        assert dialog.draft.collect()==before
        dialog.show_selection(1)
        until=time.monotonic()+20
        while time.monotonic()<until and len(dialog.rendered)<2:pump(root,.04)
        assert dialog.rendered[1][0]==before['items'][1]['profile']['name']
        assert str(dialog.shuffle.cget('state'))=='disabled'
        # Create with the actual PZ1 editor, preserving the selection window.
        destination=library/'Noc w ruchu.json'
        monkeypatch.setattr(filedialog,'asksaveasfilename',lambda **k:str(destination))
        def edit(master,**kwargs):
            modal=editor.Step4AugmentationModal(master,**kwargs)
            modal._scene_controls['motion_kmh'].set(18)
            modal.night_var.set(.2)
            modal._accept()
            return modal.result
        monkeypatch.setattr(editor,'ask_step4_augmentation_profile',edit)
        dialog.edit(create=True);pump(root,.3)
        assert destination.exists() and dialog.window.winfo_exists()
        added=sets.load_profile(destination)
        assert added['effects']['motion_kmh']==18 and added['effects']['night_strength']==.2
        assert any(r['profile']['version']==added['version'] for r in dialog.draft.rows)
        assert dialog.draft.rows[0]['share']=='99.00' and dialog.draft.rows[1]['share']=='1.00'
        assert panel.effect_set==before
        original_bytes=destination.read_bytes();copy_path=library/'Kopia noc w ruchu.json'
        dialog.active_profile=added
        monkeypatch.setattr(filedialog,'asksaveasfilename',lambda **k:str(copy_path))
        def save_copy(master,**kwargs):
            modal=editor.Step4AugmentationModal(master,**kwargs)
            modal._scene_controls['motion_kmh'].set(26)
            modal._save_augmentation_profile_to_preset();modal._cancel()
            return modal.result
        monkeypatch.setattr(editor,'ask_step4_augmentation_profile',save_copy)
        dialog.edit();pump(root,.2)
        assert destination.read_bytes()==original_bytes
        copied=sets.load_profile(copy_path)
        assert copied['effects']['motion_kmh']==26 and copied['id']!=added['id']
        # Import through the same file action used for profiles outside the library.
        monkeypatch.setattr(filedialog,'askopenfilename',lambda **k:str(copy_path))
        dialog.import_profile();dialog.add_selected();pump(root,.2)
        assert any(r['profile']['version']==copied['version'] for r in dialog.draft.rows)
        saved_rows=deepcopy(dialog.draft.rows);dialog.active_profile=copied
        def cancel_edit(master,**kwargs):
            modal=editor.Step4AugmentationModal(master,**kwargs)
            modal._scene_controls['motion_kmh'].set(99);modal._cancel()
            return modal.result
        monkeypatch.setattr(editor,'ask_step4_augmentation_profile',cancel_edit)
        dialog.edit();pump(root,.2)
        assert dialog.draft.rows==saved_rows and sets.load_profile(copy_path)==copied
        dialog.close();pump(root,.3)
        assert panel.effect_set==before and not errors,errors
    finally:close(root)


def test_native_apply_reopens_latest_draft_and_preserves_other_saved_version(tmp_path,monkeypatch):
    from auto_annotation_tool.training.plate_scene_profile import current_scene
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    for name in ('showerror','showwarning'):monkeypatch.setattr(messagebox,name,lambda *a,**k:errors.append(str(a)))
    # Saving effects is explicitly distinct from qualifying a training sample.
    monkeypatch.setattr(messagebox,'askyesno',lambda *a,**k:True)
    from auto_annotation_tool import desktop_device
    monkeypatch.setattr(desktop_device,'selection',lambda *a:'cpu')
    library=tmp_path/'library';library.mkdir();path=library/'Własny.json'
    monkeypatch.setattr(api,'get_augmentation_presets_dir',lambda *a:library)
    api.save_augmentation_preset(current_scene(randomness_mode='fixed',night_strength=.1),'Własny',destination=path,target='char')
    first=sets.load_profile(path)
    api.save_augmentation_preset(current_scene(randomness_mode='fixed',night_strength=.2),'Własny',destination=path,target='char')
    second=sets.load_profile(path);saved=path.read_bytes()
    opened=[];levels=iter((.12,.18))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._ensure_step4_train_tab_built();host.main_nb.select(host.tab_train);pump(root,.2)
        panel=host._dynamic_mz_panel;panel.override=config();panel.effect_set=sets.make([dict(profile=first,weight=6000),dict(profile=second,weight=4000)])
        panel._effects_initialized=True;parent=deepcopy(panel.effect_set)
        dialog=EffectSetDialog(panel);deadline=time.monotonic()+35
        while time.monotonic()<deadline and (not dialog.ready or not dialog.rendered):pump(root,.04)
        assert dialog.ready and dialog.rendered
        dialog.show_selection(0)
        def apply_editor(master,**kwargs):
            modal=editor.Step4AugmentationModal(master,**kwargs)
            variables=[weakref.ref(v) for v in vars(modal).values() if isinstance(v,tk.Variable)]
            try:
                opened.append(modal.night_var.get());modal.night_var.set(next(levels))
                deadline=time.monotonic()+35
                while time.monotonic()<deadline:
                    pump(root,.04)
                    expected=(modal._effect_preview_request_id,Path(modal._current_sample),modal._profile_from_vars(),True)
                    if getattr(modal,'_procedural_completion',None)==expected:break
                modal._accept();pump(root,.03)
                assert modal.result is not None,modal.preview_status_lbl.cget('text')
                assert all(ref() is None for ref in variables)
                return modal.result
            finally:
                if modal.window.winfo_exists():modal._cancel()
        monkeypatch.setattr(editor,'ask_step4_augmentation_profile',apply_editor)
        dialog.edit();pump(root,.1)
        assert dialog.active_profile['effects']['night_strength']==.12
        assert dialog.draft.rows[1]['profile']==second
        dialog.edit();pump(root,.1)
        assert opened==[.1,.12]
        assert dialog.draft.rows[0]['profile']['effects']['night_strength']==.18
        assert dialog.draft.rows[1]['profile']==second and [r['share'] for r in dialog.draft.rows]==['60.00','40.00']
        assert path.read_bytes()==saved and panel.effect_set==parent
        dialog.accept();assert dialog.result['items'][0]['profile']['effects']['night_strength']==.18
        assert not errors,errors
    finally:close(root)
