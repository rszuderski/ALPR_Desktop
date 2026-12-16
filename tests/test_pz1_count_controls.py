import copy
import time
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_procedural_stage3b2a import config,real_fixture,digests
from test_pz1_semantic_ui import close
from auto_annotation_tool.gui import z4_procedural_plan as ui
from auto_annotation_tool.training import pz1_protocol as q


def open_small_config(host,role,n):
    ui.open_config(host,role)
    window=host._procedural_plate_window
    window._restore_controls(config(),None)
    window.image_count_var.set(str(n))
    window._accept_plan()


def wait_histogram(root,dialog):
    # Data can arrive before Tk maps the table and completes its first chart draw.
    deadline=time.monotonic()+5
    def done():
        if dialog.result is not None and dialog.table_shell.winfo_ismapped() and dialog._chart_bar_slots:
            root.quit()
        elif time.monotonic()>=deadline:
            root.quit()
        else:
            root.after(20,done)
    root.after(20,done);root.mainloop()
    assert dialog.result is not None


def test_counts_sync_cancel_zero_freeze_and_native_c(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    for name in ('showerror','showwarning','showinfo'):monkeypatch.setattr(messagebox,name,lambda *a,**k:errors.append(str(a)))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host);pump(root)
        for role,n in [('train',5),('val',2),('test',2)]:
            open_small_config(host,role,n);pump(root,.15)
            assert host._pz1_image_counts[role].get()==str(n)
        host._pz1_image_counts['train'].set('7');pump(root)
        assert host._pz1_procedural_plan['planned_requests']==7
        before=copy.deepcopy(host._pz1_procedural_plan)
        ui.open_config(host);window=host._procedural_plate_window
        assert window.image_count_var.get()=='7'
        window.image_count_var.set('8');window._close();pump(root,.1)
        assert host._pz1_procedural_plan==before and host._pz1_image_counts['train'].get()=='7'
        host._pz1_image_counts['train'].set('0');pump(root,.1)
        assert host._pz1_procedural_plan is None and str(host.btn_step4_split.cget('state'))=='disabled'
        host._pz1_image_counts['train'].set('5');pump(root,.2)
        assert host._pz1_procedural_plan['planned_requests']==5
        assert host._pz1_population_rows['total'][1].get()=='9'
        assert not list(host._get_datasets_base_dir().rglob('data.yaml'))
        monkeypatch.setattr(host,'_show_step4_dataset_result_modal',lambda **k:'close')
        host.btn_step4_split.invoke();end=time.monotonic()+35
        while time.monotonic()<end and not ui.ready_result(host):pump(root,.04)
        result=ui.ready_result(host);assert result,(errors,host.split_status.cget('text'))
        assert result['counts']==dict(train=5,val=2,test=2,total=9)
        source=Path(result['path']);before_files=digests(source)
        assert host._pz1_requested_rows['train'].get()=='5'
        host._pz1_image_counts['val'].set('3')
        assert host._pz1_image_counts['val'].get()=='0' and ui.ready_result(host)
        assert host._pz1_existing['val'].cget('text')=='2'
        host._pz1_image_counts['train'].set('1')
        assert host._pz1_image_counts['train'].get()=='0' and ui.ready_result(host)
        assert host._pz1_existing['train'].cget('text')=='5'
        host.btn_step4_split.invoke();pump(root,.2)
        assert host._pz1_protocol_state['phase']=='extend' and host._pz1_image_counts['train'].get()=='0'
        assert str(host.btn_step4_split.cget('state'))=='disabled'
        host._pz1_image_counts['train'].set('1');pump(root,.2)
        assert not ui.ready_result(host)
        assert host._pz1_population_rows['train'][1].get()=='6'
        host.btn_step4_split.invoke();end=time.monotonic()+35
        while time.monotonic()<end and not ui.ready_result(host):pump(root,.04)
        result=ui.ready_result(host);assert result,(errors,host.split_status.cget('text'))
        assert result['counts']==dict(train=6,val=2,test=2,total=10)
        assert q.read_experiment(source)['evaluation_files']==q.read_experiment(result['path'])['evaluation_files']
        assert digests(source)==before_files and not errors
    finally:close(root)


def test_histogram_apply_stays_open_cancel_preserves_last_apply(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        ui.open_histogram(host);dialog=host._pz1_histogram_dialog;wait_histogram(root,dialog)
        assert dialog.table_shell.winfo_ismapped() and len(dialog.table.get_children())==36
        assert len(dialog._chart_bar_slots)==36
        dialog._set_symbol_extra('A',3);dialog._set_symbol_extra('Q',1);dialog.plan_btn.invoke();pump(root,.1)
        assert dialog.window.winfo_exists() and 'Zapisano' in dialog.status_var.get()
        assert host._pz1_class_goals['increments']=={'A':3,'Q':1}
        assert host._pz1_goal_mode.get()==ui.TRAIN_SELECTIONS[1]
        assert dialog.summary_value_labels['total_labels'].cget('text')=='0'
        assert dialog.summary_value_labels['requested'].cget('text')=='4'
        dialog._set_symbol_extra('A',8);dialog.window.destroy();pump(root,.1)
        assert host._pz1_class_goals['increments']=={'A':3,'Q':1}
        ui.open_histogram(host);dialog=host._pz1_histogram_dialog;wait_histogram(root,dialog)
        assert dialog.requested_extra_by_symbol=={'A':3,'Q':1}
        dialog.requested_extra_by_symbol['B']=-1
        assert dialog._accept_current_settings() is False
        assert host._pz1_class_goals['increments']=={'A':3,'Q':1}
        dialog.requested_extra_by_symbol.pop('B');dialog._set_symbol_extra('B',4);dialog.save_close_btn.invoke();pump(root,.1)
        assert not dialog.window.winfo_exists()
        assert host._pz1_class_goals['increments']=={'A':3,'Q':1,'B':4}
        ui.clear_class_goals(host);pump(root,.1)
        assert host._pz1_class_goals is None and host._pz1_goal_mode.get()==ui.TRAIN_SELECTIONS[0]
        assert not list(host._get_datasets_base_dir().rglob('data.yaml')) and not errors
    finally:close(root)


def test_ab_method_alignment_and_retained_settings(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768')
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch);source=real_fixture(tmp_path/'real')
        host.split_src_var.set(str(source));pump(root)
        open_small_config(host,'train',3);host.split_aug_extra_var.set('2');pump(root)
        assert host._pz1_new_total_var.get()=='5'
        assert host._pz1_real_budget.winfo_width()==host._pz1_proc_budget.winfo_width()
        assert host._pz1_real_budget.winfo_rootx()==host._pz1_proc_budget.winfo_rootx()
        assert host._pz1_real_effects.winfo_width()==host._pz1_proc_config_button.winfo_width()
        assert host._pz1_real_effects.winfo_height()==host._pz1_proc_config_button.winfo_height()
        host._pz1_real_toggle.invoke();pump(root,.2)
        assert host.split_aug_extra_var.get()=='0'
        host._pz1_real_toggle.invoke();pump(root,.2)
        assert host.split_aug_extra_var.get()=='2'
        template=copy.deepcopy(host._pz1_count_templates['train'])
        host._pz1_proc_toggle.invoke();pump(root,.1)
        assert host._pz1_image_counts['train'].get()=='0' and host._pz1_procedural_plan is None
        host._pz1_proc_toggle.invoke();pump(root,.1)
        assert host._pz1_image_counts['train'].get()=='3' and host._pz1_count_templates['train']==template
    finally:close(root)


def test_incompatible_n_blocks_creation_and_busy_edit_keeps_plan(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768')
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        open_small_config(host,'val',2);open_small_config(host,'test',2)
        ui.open_config(host,'train');window=host._procedural_plate_window
        recipe=config();recipe.update(clean_percent=0,variants=2)
        window._restore_controls(recipe,None);window.image_count_var.set('6');window._accept_plan();pump(root)
        assert str(host.btn_step4_split.cget('state'))=='normal'
        host._pz1_image_counts['train'].set('5');pump(root)
        assert str(host.btn_step4_split.cget('state'))=='disabled'
        assert 'proporcjonalnym' in host.split_status.cget('text')
        host._pz1_image_counts['train'].set('8');pump(root)
        assert host._pz1_procedural_plan['planned_requests']==8
        previous=copy.deepcopy(host._pz1_procedural_plan)
        monkeypatch.setattr(host,'_step4_has_active_operation',lambda:True)
        host._pz1_image_counts['train'].set('10')
        assert host._pz1_image_counts['train'].get()=='8' and host._pz1_procedural_plan==previous
        assert not list(host._get_datasets_base_dir().rglob('data.yaml'))
    finally:close(root)
