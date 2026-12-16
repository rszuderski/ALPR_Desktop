"""Operator wording must preserve native actions, counts and execution binding."""
import copy
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_procedural_stage3b2a import config,real_fixture
from auto_annotation_tool.gui import z4_procedural_plan as ui
from auto_annotation_tool.training import pz1_protocol as q


def close(root):
    for job in root.tk.call('after','info'):
        try:root.tk.call('after','cancel',job)
        except tk.TclError:pass
    try:root.destroy()
    except tk.TclError:root.tk.call('destroy','.')


def menu_labels(menu):
    return [menu.entrycget(i,'label') for i in range((menu.index('end') or 0)+1) if menu.type(i)!='separator']


def test_three_c_roles_cancel_apply_resume_and_start_new(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host);pump(root)
        assert not host._pz1_proc_toggle.winfo_ismapped()
        assert [w.cget('text') for w in host._pz1_recipe_actions]==['Konfiguruj…','Kryteria jakości…']
        assert host._pz1_create_effects.cget('text')=='Utwórz efekty…'
        assert host._pz1_pick_effects.cget('text')=='Wybierz presety efektów dla datasetu…'
        assert all(w.winfo_ismapped() for w in (host._pz1_create_effects,host._pz1_pick_effects))
        assert 'Numery tablic' in [w.cget('text') for w in host._pz1_c_goal_choice.master.winfo_children()
                                 if w.winfo_class()=='TLabel']
        assert set(host._pz1_role_count_widgets)=={'train','val','test'}
        def edit_role(role):
            if role=='train':host._pz1_recipe_actions[0].invoke()
            else:host._pz1_more_menu.invoke(recipe_index(host._pz1_more_menu,role))
        def recipe_index(menu,role):
            return next(i for i in range(menu.index('end')+1) if menu.type(i)=='command'
                        and menu.entrycget(i,'label').startswith(role.upper()+' · osobna'))
        assert 'Wpisz dodatnie liczby obrazów: TRAIN, VAL, TEST.'==host.split_status.cget('text')
        assert all(v[1].get()=='—' for v in host._pz1_population_rows.values())
        assert not any(w.winfo_ismapped() for w in host._pz1_source_column_widgets)
        assert not any('nowy dataset' in t for t in menu_labels(host._pz1_more_menu))
        assert any('Wczytaj zapisaną operację' in t for t in menu_labels(host._pz1_more_menu))
        assert not any('Wznów generowanie' in t for t in menu_labels(host._pz1_more_menu))
        for role in q.ROLES:
            old_eval=copy.deepcopy(host._pz1_protocol_state['evaluation'])
            old_train=copy.deepcopy(getattr(host,'_pz1_procedural_plan',None))
            edit_role(role);window=host._procedural_plate_window
            assert window.population_role==role
            window.seed.set('155');window._close();pump(root,.1)
            assert host._pz1_protocol_state['evaluation']==old_eval
            assert host._pz1_procedural_plan==old_train if old_train else getattr(host,'_pz1_procedural_plan',None) is None
            edit_role(role);window=host._procedural_plate_window
            window._restore_controls(config(),None);window.image_count_var.set('2');window.seed.set('155');window._accept_plan();pump(root,.15)
            if role=='train':
                assert host._pz1_procedural_plan['config']['seed']==155
                assert host._pz1_protocol_state['evaluation']==old_eval
            else:
                assert host._pz1_protocol_state['evaluation'][role]['seed']==155
                assert host._pz1_procedural_plan==old_train
            assert str(host.btn_step4_split.cget('state'))==('normal' if role=='test' else 'disabled')
        assert host._pz1_population_rows['total'][1].get()=='6'
        assert 'Gotowy do utworzenia' in host.split_status.cget('text')
        assert str(host.btn_step4_next.cget('state'))=='disabled'
        plan=ui.capture_plan(host,host._resolve_dataset_split_inputs(),host._get_step4_augmentation_profile('char'))
        saved=tmp_path/'execution_plan.json';saved.write_text(json.dumps(plan),encoding='utf-8');before=saved.read_bytes()
        monkeypatch.setattr(messagebox,'askyesno',lambda *a,**k:False)
        ui.new_synthetic_experiment(host)
        assert ui.capture_plan(host,host._resolve_dataset_split_inputs(),host._get_step4_augmentation_profile('char'))==plan
        monkeypatch.setattr(messagebox,'askyesno',lambda *a,**k:True)
        ui.new_synthetic_experiment(host);pump(root,.1)
        assert ui.missing_configuration(host)==['TRAIN','VAL','TEST'] and saved.read_bytes()==before
        monkeypatch.setattr(filedialog,'askopenfilename',lambda **k:str(saved))
        ui.resume_synthetic_plan(host);pump(root,.2)
        resumed=ui.capture_plan(host,host._resolve_dataset_split_inputs(),host._get_step4_augmentation_profile('char'))
        assert resumed==plan  # Includes minimum_accepted; no new execution identity.
        assert str(host.btn_step4_split.cget('state'))=='normal'
        assert host._pz1_protocol_state['resume_path']==str(saved)
        assert not errors
    finally:close(root)


def test_b_zero_active_train_is_separate_from_real_parents(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768')
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        source=real_fixture(tmp_path/'source');host.split_src_var.set(str(source));pump(root)
        host._pz1_protocol_var.set(q.SYNTHETIC_TRAIN);ui.switch_protocol(host);pump(root)
        assert host._pz1_population_rows['train'][0].get()=='0'
        assert host._pz1_population_rows['train'][1].get()=='—'
        assert '1 (poza aktywnym TRAIN)' in host._pz1_real_reason.get()
        assert host._pz1_population_rows['val'][0].get()=='1'
        assert host._pz1_population_rows['test'][0].get()=='1'
        assert host._pz1_evaluation_section.cget('text')=='2. Przygotowanie obrazów'
        assert not host._pz1_more_button.winfo_ismapped()
        host.split_aug_extra_var.set('2');pump(root)
        manifest=source/'metadata_manifest.json';data=json.loads(manifest.read_text('utf-8'))
        for row in data['items']:
            if row['split']=='train':
                (source/row['image_path']).unlink();(source/row['label_path']).unlink()
        data['items']=[row for row in data['items'] if row['split']!='train']
        data.update(plate_count=2,character_count=2);manifest.write_text(json.dumps(data),encoding='utf-8')
        host._refresh_dataset_split_cta_state();pump(root)
        assert host._resolve_dataset_split_inputs()['ok']
        assert str(host._pz1_real_toggle.cget('state'))=='disabled'
        assert host.split_aug_extra_var.get()=='0' and host._pz1_real_last_count==2
        ui.open_config(host);window=host._procedural_plate_window
        assert window.population_role=='train';window._restore_controls(config(),None);window.image_count_var.set('2');window._accept_plan();pump(root)
        assert str(host.btn_step4_split.cget('state'))=='normal'
        assert host._pz1_population_rows['train'][1].get()=='2'
        assert host._pz1_population_rows['total'][1].get()=='4'
    finally:close(root)


def test_histogram_unknown_train_and_q_increment_are_explicit(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    monkeypatch.setattr(messagebox,'showwarning',lambda *a,**k:errors.append(str(a)))
    monkeypatch.setattr(messagebox,'showerror',lambda *a,**k:errors.append(str(a)))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch)
        source=real_fixture(tmp_path/'unsplit')
        data=json.loads((source/'metadata_manifest.json').read_text('utf-8'))
        for row in data['items']:
            for key,folder in (('image_path','images'),('label_path','labels')):
                previous=source/row[key];new=source/folder/previous.name;previous.replace(new)
                row[key]=new.relative_to(source).as_posix()
            row['split']='unsplit'
        for role in q.ROLES:
            for folder in ('images','labels'):(source/folder/role).rmdir()
        import yaml
        definition=yaml.safe_load((source/'data.yaml').read_text('utf-8'))
        definition.update(train='images',val='',test='')
        (source/'data.yaml').write_text(yaml.safe_dump(definition),encoding='utf-8')
        (source/'metadata_manifest.json').write_text(json.dumps(data),encoding='utf-8')
        host.split_src_var.set(str(source));pump(root)
        assert host._resolve_dataset_split_inputs()['ok'],host._resolve_dataset_split_inputs()
        assert all(v[1].get()=='—' for v in host._pz1_population_rows.values())
        ui.open_histogram(host);dialog=host._pz1_histogram_dialog
        # Histogram dispatches a result from its reader thread through Tk.after;
        # run the native event loop so Tcl can service that cross-thread call.
        def loaded():
            if dialog.result is not None or errors:root.quit()
            else:root.after(20,loaded)
        timeout=root.after(5000,root.quit);root.after(20,loaded);root.mainloop()
        root.after_cancel(timeout)
        assert dialog.result and dialog.result.summary['train_unassigned']
        assert dialog.result.diagnostic_split=='train'
        assert 'Źródło przed podziałem' in dialog._pz1_scope_var.get()
        assert str(dialog.export_json_btn.cget('state'))=='disabled'
        assert all(dialog.table.item(i,'values')[1]=='—' for i in dialog.table.get_children())
        assert 'TRAIN nie został' in dialog.status_var.get()
        dialog._set_symbol_extra('Q',100)
        assert 'nie generują Q' in dialog.status_var.get()
        dialog.plan_btn.invoke();pump(root,.2)
        assert host._pz1_class_goals['increments']=={'Q':100}
        assert not ui.ready_result(host)
        assert not errors
    finally:close(root)
