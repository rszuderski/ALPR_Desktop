"""Shared funnel: explicit revisions, origin evidence and native MT execution."""
import copy
import json
import time
from dataclasses import replace,asdict
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk
from tkinter import messagebox
import pytest
from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_semantic_ui import close
from test_pz1_count_controls import open_small_config
from test_pz1_procedural_stage3b2a import config,digests
from test_augmentation_gpu_variants import fixture as augmentation_fixture
from auto_annotation_tool.gui import z4_procedural_plan as ui,z4_pz1_mt_view as mt
from auto_annotation_tool.training import pz1_protocol as q
from auto_annotation_tool.training.pz1_composition import read_composition,percentages,project_counts,balance_rows
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


def mt_fixture(root):
    source=augmentation_fixture(root,'plate')
    import yaml
    from PIL import Image,ImageDraw
    cfg=yaml.safe_load((source/'data.yaml').read_text('utf-8'));cfg.update(names=['plate'],nc=1)
    (source/'data.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
    for i,role in enumerate(q.ROLES):
        image=Image.new('RGB',(320,160),(40+30*i,55+15*i,65+10*i));draw=ImageDraw.Draw(image)
        draw.rectangle((30,30,290,140),fill=(75+10*i,100,130))
        draw.rectangle((70,70,250,114),fill='white',outline='black',width=2)
        draw.text((108,86),'AB 1234',fill='black')
        image.save(source/f'images/{role}/x{i}.png')
        (source/f'labels/{role}/x{i}.txt').write_text('0 .5 .575 .5625 .275 .21875 .4375 2 .78125 .4375 2 .78125 .7125 2 .21875 .7125 2\n',encoding='utf-8')
    import hashlib
    rows=[]
    for role in q.ROLES:
        image=next((source/'images'/role).iterdir());label=source/'labels'/role/(image.stem+'.txt')
        rows.append(dict(image_path=image.relative_to(source).as_posix(),label_path=label.relative_to(source).as_posix(),split=role,
            material_origin='original',image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),label_sha256=hashlib.sha256(label.read_bytes()).hexdigest()))
    (source/'metadata_manifest.json').write_text(json.dumps(dict(items=rows)),encoding='utf-8')
    return source


def wait_ready(root,host,ready,seconds=50):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline and not ready(host):pump(root,.04)
    assert ready(host),host.split_status.cget('text') if ready is ui.ready_result else host.ds_status.cget('text')
    return ready(host)


def test_shared_percentages_do_not_resplit_and_unknown_is_not_zero():
    before=dict(train=800,val=100,test=100);plan=project_counts(before,dict(train=800))
    assert plan==dict(train=1600,val=100,test=100)
    assert percentages(plan)['train']==pytest.approx(88.8888888889)
    assert percentages(dict(train=1500,val=100,test=100))['train']==pytest.approx(88.2352941176)
    assert project_counts({},dict(train=5))==dict.fromkeys(q.ROLES,None)
    assert percentages(dict(train=None,val=0,test=0)) is None
    assert next(r for r in balance_rows({'N':2},{'N':11},{'N':9}) if r['symbol']=='N')['remaining']==4


def test_effect_coordinates_are_stable_before_and_after_first_preview(tmp_path):
    from PIL import Image
    from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
    one=tmp_path/'one.png';two=tmp_path/'two.png'
    Image.new('RGB',(256,64),'white').save(one);Image.new('RGB',(256,128),'white').save(two)
    host=SimpleNamespace(target='char',sample_images=[one,two],_current_sample=one,_rejected_preview=lambda:{})
    before=Step4AugmentationModal._scene_plate_size(host)
    host._last_preview_payload={'full_raster_size':[256,64]}
    assert Step4AugmentationModal._scene_plate_size(host)==before==(1.,.25)
    host._current_sample=two
    assert Step4AugmentationModal._scene_plate_size(host)==(1.,.5)  # No stale aspect from the previous sample.


def test_read_only_origins_do_not_call_unknown_images_real(tmp_path):
    source=augmentation_fixture(tmp_path/'old','plate');before=digests(source)
    result=read_composition(source)
    assert result['counts']==dict(train=1,val=1,test=1,total=3)
    assert result['origins']==dict(real=0,augmentation=0,procedural=0,unknown=3)
    assert result['created']=='—' and digests(source)==before


def test_native_mt_before_maximum_actual_and_holdouts(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[];root.report_callback_exception=lambda *a:errors.append(str(a[1]))
    for name in ('showerror','showwarning'):monkeypatch.setattr(messagebox,name,lambda *a,**k:errors.append(str(a)))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch);host._set_step4_dataset_mode('plate',show_locked_message=False)
        source=mt_fixture(tmp_path/'base');before=digests(source)
        host.creator_source_mode_var.set('ready');host.creator_ready_dataset_var.set(str(source));host._on_creator_source_mode_change()
        host._set_step4_augmentation_profile('plate',AugmentationProfile(task_target='plate',enabled=True,extra_count=2,brightness_limit=.18,randomness_mode='fixed').normalized())
        host.creator_aug_extra_var.set('2');host._refresh_dataset_creator_cta_state();pump(root)
        assert host._pz1_mt_composition.table.item('train','values')==('TRAIN','1','2','3','—')
        assert percentages(host._pz1_mt_composition._counts)==dict(train=60.,val=20.,test=20.)
        monkeypatch.setattr(host,'_show_step4_dataset_result_modal',lambda **k:'close')
        host.btn_step4_create.invoke();result=wait_ready(root,host,mt.ready_result)
        assert result['counts']==dict(train=3,val=1,test=1,total=5)
        output=Path(result['path']);assert digests(source)==before
        for role in ('val','test'):
            for kind in ('images','labels'):
                for p in (source/kind/role).iterdir():assert p.read_bytes()==(output/p.relative_to(source)).read_bytes()
        manifest=json.loads((output/'augmentation_manifest.json').read_text('utf-8'))
        assert manifest['stats']['generated']==2
        assert manifest['profile']['brightness_limit']==.18
        assert read_composition(output)['origins']==dict(real=3,augmentation=2,procedural=0,unknown=0)
        from PIL import Image
        import numpy as np
        first_generated=output/manifest['generated_files'][0]['image']
        original=source/manifest['generated_files'][0]['source_image']
        assert not np.array_equal(np.asarray(Image.open(first_generated)),np.asarray(Image.open(original)))
        assert host._pz1_mt_composition.table.item('train','values')==('TRAIN','1','2','3','3')
        assert host._pz1_mt_composition.caption.cget('text')=='Zapisany skład'
        host.btn_step4_create.invoke();pump(root)
        assert host.creator_aug_extra_var.get()=='0' and not mt.ready_result(host)
        host.btn_step4_create.invoke();used=wait_ready(root,host,mt.ready_result)
        assert Path(used['path'])==source and digests(source)==before
        assert host._pz1_mt_composition.table.item('train','values')==('TRAIN','—','—','—','1')
        assert host._pz1_mt_composition.reference.cget('text')==source.name
        monkeypatch.setattr(host,'_refresh_training_recommendation_table',lambda:None)
        host.dataset_var.set(str(tmp_path/'unrelated_selection'))
        host._step4_dataset_go_next();pump(root,.5)
        selected=Path(host.dataset_var.get());selected=selected.parent if selected.is_file() else selected
        assert selected.resolve()==source.resolve() and host._get_selected_training_target()=='plate'
        assert host.main_nb.select()==str(host.tab_train)
        assert not errors
    finally:close(root)


def test_native_c_explicit_extension_goals_and_origin_catalog(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768');errors=[];root.report_callback_exception=lambda *a:errors.append(str(a[1]))
    for name in ('showerror','showwarning'):monkeypatch.setattr(messagebox,name,lambda *a,**k:errors.append(str(a)))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch);host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        for role,n in [('train',6),('val',5),('test',4)]:open_small_config(host,role,n);pump(root,.1)
        monkeypatch.setattr(host,'_show_step4_dataset_result_modal',lambda **k:'close')
        host.btn_step4_split.invoke();first=wait_ready(root,host,ui.ready_result);base=Path(first['path']);before=digests(base)
        assert first['counts']==dict(train=6,val=5,test=4,total=15)
        origins=read_composition(base);assert origins['origins']==dict(real=0,augmentation=0,procedural=15,unknown=0)
        from auto_annotation_tool.gui.z4_dataset_builder import _collect_saved_dataset_browser_rows
        fake=SimpleNamespace(_find_ready_dataset_candidates=lambda p:[(base,'char',0)],_dataset_variant_choices=[])
        row=_collect_saved_dataset_browser_rows(fake)[0]
        assert (row['originals'],row['procedural'],row['synthetic'])==(0,15,15)
        ui.save_class_goals(host,ui.current_binding(host,host._resolve_dataset_split_inputs()),{'1':3,'N':11})
        assert ui.ready_result(host) and host._pz1_image_counts['train'].get()=='0'
        assert host._pz1_existing['train'].cget('text')=='6'
        host.btn_step4_split.invoke();pump(root)
        assert host._pz1_image_counts['train'].get()=='0' and str(host.btn_step4_split.cget('state'))=='disabled'
        ui.open_config(host);window=host._procedural_plate_window;cfg=config()
        cfg.update(clean_percent=0,effects=asdict(replace(AugmentationProfile(task_target='char').normalized(),brightness_limit=.12,randomness_mode='fixed')))
        window._restore_controls(cfg,None);window.image_count_var.set('20');window._accept_plan();pump(root)
        assert host._pz1_population_rows['train'][1].get()=='26'
        host.btn_step4_split.invoke();second=wait_ready(root,host,ui.ready_result)
        assert second['counts']['train']<=26 and second['counts']['val']==5 and second['counts']['test']==4
        assert digests(base)==before
        assert q.read_experiment(base)['evaluation_files']==q.read_experiment(second['path'])['evaluation_files']
        report=json.loads((Path(second['path'])/'pz1_train_composition.json').read_text('utf-8'))
        assert report['plan']['goals']=={'1':3,'N':11} and host._pz1_class_goals is None
        from auto_annotation_tool.training.pz1_unified_plan import histogram
        actual=histogram(Path(second['path']));old=histogram(base)
        assert host._pz1_protocol_state['last_balance']['rows']==balance_rows(old,report['plan']['goals'],actual)
        host.btn_step4_split.invoke();pump(root)
        assert host._pz1_class_goals is None and host._pz1_image_counts['train'].get()=='0'
        host._pz1_image_counts['train'].set('1');pump(root)
        host.btn_step4_split.invoke();third=wait_ready(root,host,ui.ready_result)
        assert third['counts']['train']==second['counts']['train']+1
        assert q.read_experiment(third['path'])['evaluation_files']==q.read_experiment(base)['evaluation_files']
        ui.open_histogram(host);pump(root,.3)
        histogram_dialog=host._pz1_histogram_dialog
        assert histogram_dialog.content_frame.master.master.winfo_class()=='TNotebook'
        assert histogram_dialog.table.winfo_ismapped()
        histogram_dialog.window.destroy()
        ui.use_saved(host,base,require_synthetic=True)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline and (not ui.ready_result(host) or ui.ready_result(host)['path']!=str(base)):
            pump(root,.04)
        assert ui.ready_result(host)['path']==str(base)
        # Reloading the first experiment shows the operation recorded for that ID.
        assert host._pz1_composition.table.item('train','values')==('TRAIN','0','6','6','6')
        assert host._pz1_composition.reference.cget('text')==base.name
        assert host._pz1_image_counts['train'].get()=='0'
        host.btn_step4_split.invoke();pump(root,.1)
        assert host._pz1_protocol_state['phase']=='extend'
        host._pz1_protocol_var.set(q.REAL_MIXED);ui.switch_protocol(host);pump(root,.1)
        assert host._pz1_protocol_state['phase']=='prepare' and 'extension_base' not in host._pz1_protocol_state
        assert not errors
    finally:close(root)


def test_direct_effect_editor_uses_role_snapshot_and_cancel_is_atomic(tmp_path,monkeypatch):
    from auto_annotation_tool.gui import z4_augmentation_modal
    root=tk.Tk();root.geometry('1366x768');errors=[];root.report_callback_exception=lambda *a:errors.append(str(a[1]))
    calls=[];accept=[True]
    def editor(parent,**kwargs):
        changed=replace(kwargs['profile'],brightness_limit=.16,randomness_mode='fixed')
        ok,message,payload=kwargs['preview_renderer'](kwargs['sample_images'][0],changed)
        assert ok,message
        assert payload['geometry']['procedural_effect_execution']
        assert payload['augmented_annotations'] and payload['train_qualified']
        calls.append(payload['geometry']['procedural_effect_seed'])
        return changed if accept[0] else None
    monkeypatch.setattr(z4_augmentation_modal,'ask_step4_augmentation_profile',editor)
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch);host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        for role,n in [('train',6),('val',5),('test',4)]:open_small_config(host,role,n);pump(root,.1)
        before_train=copy.deepcopy(host._pz1_procedural_plan);before_test=copy.deepcopy(host._pz1_protocol_state['evaluation']['test'])
        ui.open_config(host,'val',action='effects');deadline=time.monotonic()+25
        while host._pz1_procedural_editing and time.monotonic()<deadline:pump(root,.05)
        assert not host._pz1_procedural_editing and len(calls)==1
        assert host._pz1_protocol_state['evaluation']['val']['effects']['brightness_limit']==.16
        assert host._pz1_procedural_plan==before_train and host._pz1_protocol_state['evaluation']['test']==before_test
        before=copy.deepcopy(host._pz1_protocol_state['evaluation']);accept[0]=False
        ui.open_config(host,'test',action='effects');deadline=time.monotonic()+25
        while host._pz1_procedural_editing and time.monotonic()<deadline:pump(root,.05)
        assert not host._pz1_procedural_editing and len(calls)==2
        assert host._pz1_protocol_state['evaluation']==before and not errors
    finally:close(root)
