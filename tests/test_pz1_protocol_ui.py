"""Native Tk PZ1: layout, protocol changes, stale-result and CTA contracts."""
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk
import pytest

from auto_annotation_tool.config import CONFIG
from auto_annotation_tool.gui import z4_procedural_plan as ui
from auto_annotation_tool.training import pz1_protocol as q
from test_pz1_protocol_split import synthetic_plan
from test_pz1_procedural_stage3b2a import real_fixture


def pump(root,seconds=.4):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        root.update();time.sleep(.01)


def make_native_host(root,workspace,monkeypatch,theme='dark_visual_cs'):
    from auto_annotation_tool.gui.app import AutoAnnotationApp
    from auto_annotation_tool.gui.app_theme_definitions import THEME_DEFINITIONS,get_theme_palette
    from auto_annotation_tool.gui.app_style_setup import setup_style
    from auto_annotation_tool.gui.tab_training import TrainingTab
    old=Path(CONFIG.WORKSPACE_DIR)
    for name in dir(CONFIG):
        value=getattr(CONFIG,name)
        if isinstance(value,Path) and value.is_relative_to(old):monkeypatch.setattr(CONFIG,name,workspace/value.relative_to(old))
    app=AutoAnnotationApp.__new__(AutoAnnotationApp)
    app.root=root;app.campaign_free_mode=True;app.themes=THEME_DEFINITIONS
    app.current_theme_key=theme;app.palette=get_theme_palette(theme,THEME_DEFINITIONS)
    app.style=ttk.Style(root);app.tabs={};app._theme_refresh_after_ids=[]
    app._global_terminal_max_lines=1600;app._global_terminal_entries=[];app._global_terminal_text=None
    import threading
    app._processing_state_lock=threading.RLock();app._manual_processing=False;app._exclusive_operation=None;app.is_processing=False
    setup_style(app,theme)
    # Catalog/network/device startup is unrelated to PZ1 and kept out of this fixture.
    monkeypatch.setattr(TrainingTab,'_schedule_initial_step4_refresh',lambda self:None)
    host=TrainingTab(root,app);host.frame.pack(fill='both',expand=True)
    host._set_step4_dataset_mode('char',show_locked_message=False)
    return host


@pytest.mark.parametrize('size,scaling', [('1649x928',1.33333),('1366x768',1.33333),('1649x928',2.0)])
def test_native_protocol_layout_and_state(tmp_path,monkeypatch,size,scaling):
    root=tk.Tk();root.maxsize(3000,2000);root.geometry(size);root.tk.call('tk','scaling',scaling)
    errors=[];root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch);pump(root)
        assert host.step4_route_panel_frame.winfo_ismapped()
        def surface_geometry():
            return [(w.winfo_rootx(),w.winfo_rooty(),w.winfo_width(),w.winfo_height())
                    for w in (host.step4_route_panel_frame,host.step4_mode_right_host)]
        shell=surface_geometry()
        assert not hasattr(host,'_pz1_dataset_switch')
        methods=host.split_augmentation_frame;table=host._pz1_balance_table
        if scaling<2:
            assert host.ds_split_frame.winfo_reqheight()<=host.ds_mode_canvas.winfo_height()
            assert not host.ds_mode_scrollbar.winfo_ismapped()
            assert 0<=table.winfo_rootx()-(methods.winfo_rootx()+methods.winfo_width())<=24
        else:
            # The added direct effects/QC controls retain native font metrics.
            # A narrow high-DPI canvas stacks the same sections and scrolls only its body.
            assert host.ds_mode_scrollbar.winfo_ismapped()
            cta_y=host.btn_step4_split.winfo_rooty()
            host.ds_mode_canvas.yview_moveto(1);pump(root,.1)
            assert host.btn_step4_split.winfo_rooty()==cta_y
            assert table.winfo_rooty()+table.winfo_height()<=host.ds_mode_canvas.winfo_rooty()+host.ds_mode_canvas.winfo_height()+2
            host.ds_mode_canvas.yview_moveto(0);pump(root,.1)
        assert table.winfo_rootx()+table.winfo_width()<=host.ds_mode_canvas.winfo_rootx()+host.ds_mode_canvas.winfo_width()
        assert str(host.btn_step4_next.cget('state'))=='disabled'
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host);pump(root)
        assert not host._pz1_real_source_frame.winfo_manager()
        assert all(not w.winfo_ismapped() for w in host._pz1_real_only_widgets)
        assert not host._pz1_real_reason_label.winfo_ismapped()
        assert all(row[1].get()=='—' for row in host._pz1_population_rows.values())
        assert surface_geometry()==shell
        assert host._resolve_dataset_split_inputs()['ok'] and not host.split_src_var.get()
        bound=ui.current_binding(host,host._resolve_dataset_split_inputs());plan=synthetic_plan(bound=bound)
        host._pz1_procedural_plan=plan['procedural']
        host._pz1_protocol_state['evaluation']={r:plan['evaluation'][r] for r in ('val','test')}
        host._refresh_dataset_split_cta_state();pump(root)
        assert str(host.btn_step4_split.cget('state'))=='normal'
        if scaling<2:assert host.ds_split_frame.winfo_reqheight()<=host.ds_mode_canvas.winfo_height()
        else:assert host.ds_mode_scrollbar.winfo_ismapped()
        captured=ui.capture_plan(host,host._resolve_dataset_split_inputs(),host._get_step4_augmentation_profile('char'))
        assert captured['protocol']==q.SYNTHETIC and captured['binding']['source'] is None
        ui.remember_result(host,tmp_path/'ready',dict(train=2,val=2,test=2))
        assert ui.ready_result(host)
        ui.save_class_goals(host,bound,{'Q':1})
        assert ui.ready_result(host)  # Pending goals do not mutate a published dataset.
        assert host.btn_step4_split.cget('text')=='Dodaj obrazy do TRAIN'
        host._pz1_protocol_var.set(q.REAL_MIXED);ui.switch_protocol(host)
        source=real_fixture(tmp_path/'real');host.split_src_var.set(str(source));pump(root)
        assert host._resolve_dataset_split_inputs()['prepared_split']
        assert not host._pz1_synthetic_eval_frame.winfo_manager()
        assert str(host.btn_step4_split.cget('text'))=='Użyj gotowego datasetu'
        assert host._pz1_pick_source.cget('takefocus') in (1, '1')
        assert not host.step4_dataset_summary_frame.winfo_manager()
        if scaling<2:assert host.ds_split_frame.winfo_reqheight()<=host.ds_mode_canvas.winfo_height()
        else:assert host.ds_mode_scrollbar.winfo_ismapped()
        assert host.btn_step4_split.winfo_rooty()+host.btn_step4_split.winfo_height()<=host.step4_mode_right_host.winfo_rooty()+host.step4_mode_right_host.winfo_height()
        host._pz1_protocol_var.set(q.SYNTHETIC_TRAIN);ui.switch_protocol(host);pump(root,.2)
        assert host._pz1_population_rows['train'][0].get()=='0'
        assert host._pz1_population_rows['train'][1].get()=='—'
        assert 'Wycinki do augmentacji: 1' in host._pz1_real_reason.get()
        assert str(host.btn_step4_split.cget('state'))=='disabled'
        host._pz1_protocol_var.set(q.REAL_MIXED);ui.switch_protocol(host);pump(root,.2)
        host._set_step4_dataset_mode('plate',show_locked_message=False);pump(root)
        assert host.ds_creator_frame.winfo_ismapped()
        assert surface_geometry()==shell
        assert host.ds_mode_header_frame.winfo_rooty()+host.ds_mode_header_frame.winfo_height()<=host.ds_mode_scroll_host.winfo_rooty()
        host._set_step4_dataset_mode('char',show_locked_message=False);pump(root)
        assert host.ds_split_frame.winfo_ismapped()
        assert surface_geometry()==shell
        assert all(w.winfo_ismapped() for w in host._pz1_real_only_widgets)
        ui.remember_result(host,source,dict(train=1,val=1,test=1))
        assert ui.ready_result(host)
        manifest=source/'metadata_manifest.json';manifest.write_text(manifest.read_text('utf-8')+'\n',encoding='utf-8')
        assert ui.ready_result(host) is None
        assert not errors
    finally:
        for job in root.tk.call('after','info'):
            try:root.after_cancel(job)
            except tk.TclError:pass
        try:root.destroy()
        except tk.TclError:root.tk.call('destroy','.')


def test_native_cta_creates_c_and_selects_it_in_pz2_without_training(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');root.maxsize(3000,2000)
    errors=[];messages=[];root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    from tkinter import messagebox
    for method in ('showerror','showwarning','showinfo'):
        monkeypatch.setattr(messagebox,method,lambda *a,**k:messages.append(a))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch);pump(root)
        monkeypatch.setattr(host,'_show_step4_dataset_result_modal',lambda **kwargs:'close')
        monkeypatch.setattr(host,'_refresh_training_recommendation_table',lambda:None)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        plan=synthetic_plan(bound=ui.current_binding(host,host._resolve_dataset_split_inputs()),count=1)
        host._pz1_procedural_plan=plan['procedural'];host._pz1_protocol_state['evaluation']={r:plan['evaluation'][r] for r in ('val','test')}
        host._refresh_dataset_split_cta_state();host.btn_step4_split.invoke()
        deadline=time.monotonic()+35
        while time.monotonic()<deadline and (host.dataset_split_is_running or not ui.ready_result(host)):
            pump(root,.04)
            if messages or errors:break
        result=ui.ready_result(host)
        assert result,(messages,errors,host.split_status.cget('text'))
        assert q.read_experiment(result['path'])['counts']==dict(train=1,val=1,test=1)
        assert host._pz1_protocol_state['evaluation']['reuse_from']==result['path']
        host._refresh_dataset_split_cta_state();pump(root,.1)
        assert all(str(button.cget('state'))=='disabled' for button in host._pz1_recipe_actions)
        assert all(not field.winfo_ismapped() for field in host._pz1_role_count_widgets.values())
        assert host.btn_step4_split.cget('text')=='Dodaj obrazy do TRAIN' and str(host.btn_step4_split.cget('state'))=='normal'
        assert 'Wybrano zapisany dataset' in host._pz1_eval_identity.get()
        assert host._pz1_procedural_plan is None
        host._step4_dataset_go_next();pump(root,.6)
        assert host.main_nb.select()==str(host.tab_train)
        actual=Path(host.dataset_var.get());actual=actual.parent if actual.is_file() else actual
        assert actual.resolve()==Path(result['path']).resolve()
        assert host._get_selected_training_target()=='char'
        from auto_annotation_tool.gui.z4_training_metrics import _validate_training_source_lightweight
        validation=_validate_training_source_lightweight(host)
        assert validation['ok'],validation
        ok,message,stats=host.trainer.validate_dataset(result['path'])
        assert ok,message
        assert stats['train_images']==1 and stats['val_images']==1 and stats['test_images']==1
        assert not messages and not errors
    finally:
        for job in root.tk.call('after','info'):
            try:root.after_cancel(job)
            except tk.TclError:pass
        try:root.destroy()
        except tk.TclError:root.tk.call('destroy','.')


def test_native_ready_a_uses_original_variant_without_copy_or_generation(tmp_path,monkeypatch):
    from test_pz1_procedural_stage3b2a import digests
    from auto_annotation_tool.synthetic_plates import batch
    root=tk.Tk();root.geometry('1366x768')
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        source=real_fixture(tmp_path/'existing');before=digests(source)
        modal=[]
        monkeypatch.setattr(host,'_show_step4_dataset_result_modal',lambda **kwargs:modal.append(kwargs) or 'close')
        monkeypatch.setattr(batch,'generate_batch',lambda *a,**k:pytest.fail('Ready A must not generate'))
        host.split_src_var.set(str(source));pump(root)
        host.btn_step4_split.invoke()
        end=time.monotonic()+10
        while time.monotonic()<end and not ui.ready_result(host):pump(root,.04)
        result=ui.ready_result(host)
        assert result and Path(result['path'])==source
        assert before==digests(source)
        assert not list(host._get_datasets_base_dir().rglob('data.yaml'))
        assert modal and modal[0]['allow_delete'] is False
    finally:
        for job in root.tk.call('after','info'):
            try:root.after_cancel(job)
            except tk.TclError:pass
        try:root.destroy()
        except tk.TclError:root.tk.call('destroy','.')


def test_native_val_config_apply_cancel_keeps_train_separate(tmp_path,monkeypatch):
    import copy
    from test_pz1_procedural_stage3b2a import config
    root=tk.Tk();root.geometry('1366x768')
    errors=[];root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        host._pz1_protocol_state['evaluation']['val']=config()
        before=copy.deepcopy(host._pz1_protocol_state['evaluation'])
        ui.open_config(host,'val');window=host._procedural_plate_window
        assert window.population_role=='val' and 'VAL' in window.title()
        window.seed.set('56');window._close();pump(root,.1)
        assert host._pz1_protocol_state['evaluation']==before
        ui.open_config(host,'val');window=host._procedural_plate_window
        window.seed.set('56');window._accept_plan();pump(root,.1)
        assert host._pz1_protocol_state['evaluation']['val']['seed']==56
        assert host._pz1_protocol_state['evaluation']['val']['entries']==before['val']['entries']
        assert host._pz1_protocol_state['material_recipe']['exceptions']['val']['seed']==56
        assert getattr(host,'_pz1_procedural_plan',None) is None
        assert not list(host._get_datasets_base_dir().rglob('data.yaml'))
        from auto_annotation_tool.campaign_manager import CAMPAIGN
        from tkinter import messagebox
        from auto_annotation_tool.workflow_context import WorkContext
        host.app.campaign_free_mode=False
        monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'ISOLATED-PROJECT')
        monkeypatch.setattr(CAMPAIGN,'get_current_iteration_num',lambda:1)
        monkeypatch.setattr(messagebox,'showinfo',lambda *a,**k:None)
        host._pz1_protocol_state['protocol']=q.REAL_MIXED;host._pz1_protocol_var.set(q.REAL_MIXED)
        ui.refresh_compact(host,{'ok':False,'message':'No project fixture'})
        assert str(host.split_src_entry.cget('state'))=='readonly'
        assert str(host._pz1_pick_source.cget('state'))=='disabled'
        assert str(host._pz1_mode_buttons[q.SYNTHETIC].cget('state'))=='disabled'
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        assert host._pz1_protocol_state['protocol']==q.REAL_MIXED
        assert not errors
    finally:
        window=getattr(locals().get('host'),'_procedural_plate_window',None)
        if window and window.winfo_exists():window._close()
        for job in root.tk.call('after','info'):
            try:root.after_cancel(job)
            except tk.TclError:pass
        try:root.destroy()
        except tk.TclError:root.tk.call('destroy','.')
