"""Native MT editor and the common TRAIN assignment path, isolated from the library."""
import gc
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import time

from auto_annotation_tool.gui import z4_augmentation_modal as editor
from auto_annotation_tool.gui import z4_effect_picker as picker
from auto_annotation_tool.gui import z4_pz1_mt_view as mt
from auto_annotation_tool.training import dataset_augmentation as api
from auto_annotation_tool.training.mt_scene_profile import FrameProfile
from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_semantic_ui import close
from test_pz1_funnel import mt_fixture,wait_ready
from test_pz1_procedural_stage3b2a import digests


def test_native_mt_create_select_edit_assign_and_generate(tmp_path,monkeypatch):
    root=tk.Tk()
    root.geometry('1366x768')
    errors=[]
    def issue(t,e,b):
        import traceback
        errors.append(str(e))
        traceback.print_exception(t,e,b)
    root.report_callback_exception=issue
    for name in ('showerror','showwarning'):
        monkeypatch.setattr(messagebox,name,lambda *a,**kw:errors.append(str(a)))
    try:
        host=make_native_host(root,tmp_path/'home',monkeypatch)
        host._set_step4_dataset_mode('plate',show_locked_message=False)
        src=mt_fixture(tmp_path/'input')
        before=digests(src)
        host.creator_source_mode_var.set('ready')
        host.creator_ready_dataset_var.set(str(src))
        host._on_creator_source_mode_change()
        host.creator_aug_extra_var.set('4')
        host._refresh_dataset_creator_cta_state()
        pump(root)
        lib=tmp_path/'lib'
        lib.mkdir()
        monkeypatch.setattr(picker,'iter_augmentation_preset_files',lambda target:sorted(lib.glob('*.json')))
        monkeypatch.setattr(editor.filedialog,'asksaveasfilename',lambda **kw:str(lib/'Kurz.json'))
        api.save_augmentation_preset(FrameProfile(mt_travel=10,randomness_mode='fixed'),
                                     'Ruch',target='plate',destination=lib/'Ruch.json')
        def ask(master,**kwargs):
            m=editor.Step4AugmentationModal(master,**kwargs)
            assert m.target=='plate' and m._current_sample.parent.name=='train'
            if m._create_preset:
                m._toolbox_buttons['glass'].invoke()
                m._mt_controls['mt_glass_dust'].set(62)
                pump(root,.45)
                m._accept()
                return m.result
            t=m._effect_picker
            assert t.frames and not t.deviation.current
            def ready():
                until=time.monotonic()+35
                while time.monotonic()<until and (t.busy or t.pending or t.delayed):
                    pump(root,.04)
                assert all(row.result for row in t.rows.values()), (t.pending,t.busy,[(r.name,r.picture.cget('text'))for r in t.rows.values()])
            ready()
            assert len(t.rows)==2 and t.roles==('train',)
            key=next(k for k,r in t.rows.items() if r.name=='Kurz')
            r=t.rows[key]
            t.deviation.toggle(key)
            pump(root,.4)
            assert 'mt_glass_dust' in t.deviation.labels
            t.deviation.hide()
            pump(root,.4)
            r.enabled.set(True)
            t.choose(key)
            r.counts['train'].set('5')
            t.refresh()
            assert t.valid and t.total['train']==5
            t.edit()
            assert m._editing_crop is t
            m._mt_controls['mt_glass_dust'].set(42)
            m._accept()
            assert m._effect_picker is t
            ready()
            m._accept()
            return m.result
        monkeypatch.setattr(editor,'ask_step4_augmentation_profile',ask)
        host._pz1_mt_presets.create.invoke()
        assert (lib/'Kurz.json').exists(),errors
        assert host.creator_aug_extra_var.get()=='4'
        pump(root,.3)
        gc.collect()  # Finalize the previous dialog's Tcl variables on its owner.
        host._pz1_mt_presets.select.invoke()
        pump(root)
        assert not errors,errors
        profile=host._get_step4_augmentation_profile('plate')
        assert profile.extra_count==5 and profile.mt_presets[0]['effects']['mt_glass_dust']==42
        assert api.load_augmentation_preset(lib/'Kurz.json',target='plate').mt_glass_dust==62
        host.creator_aug_extra_var.set('3')
        pump(root)
        assert host.btn_step4_create.instate(['disabled'])
        host.creator_aug_extra_var.set('5')
        pump(root)
        monkeypatch.setattr(host,'_show_step4_dataset_result_modal',lambda **kw:'close')
        host.btn_step4_create.invoke()
        result=wait_ready(root,host,mt.ready_result)
        output=Path(result['path'])
        manifest=json.loads((output/'augmentation_manifest.json').read_text('utf8'))
        assert manifest['stats']['preset_counts']=={'Kurz':5}
        assert manifest['profile']['mt_presets'][0]['counts']=={'train':5}
        assert result['counts']['train']==6 and digests(src)==before
        for role in ('val','test'):
            for kind in ('labels','images'):
                assert digests(src/kind/role)==digests(output/kind/role)
        assert not errors
    finally:
        close(root)
