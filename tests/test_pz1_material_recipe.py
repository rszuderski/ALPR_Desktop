"""Shared recipe, explicit exceptions, historical plans and frozen evaluation."""
import copy
import json
from dataclasses import asdict,replace
from pathlib import Path
import tkinter as tk
from tkinter import filedialog,messagebox
import pytest

from test_pz1_procedural_stage3b2a import config,digests
from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_semantic_ui import close
from auto_annotation_tool.gui import z4_procedural_plan as ui,z4_image_counts as counts
from auto_annotation_tool.gui import z4_pz1_recipe_view as view
from auto_annotation_tool.training import pz1_protocol as q,pz1_procedural_plan as p,pz1_unified_plan as u
from auto_annotation_tool.training.pz1_material_recipe import materialize,from_plan
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile
from auto_annotation_tool.synthetic_plates import render


def test_pre_rounding_weights_are_sealed_and_role_draws_are_independent():
    cfg=config()
    cfg['entries'].append(dict(geometry='car_single',category='historic',count=1,prefixes=[]))
    cfg['clean_percent']=50
    recipe=dict(shared=cfg,exceptions={})
    bound=q.synthetic_binding(cfg['context'],'same-recipe')
    roles={r:materialize(recipe,r,n) for r,n in zip(q.ROLES,(6,5,4))}
    assert [[row['count'] for row in roles[r]['entries']] for r in q.ROLES]==[[4,2],[3,2],[3,1]]
    plan=u.create_plan(p.create_plan(roles['train'],bound),bound,AugmentationProfile(task_target='char'),
        goals={'N':2},protocol=q.SYNTHETIC,evaluation={r:roles[r] for r in ('val','test')},material_recipe=recipe)
    assert plan['evaluation']['minimum_accepted']=={'val':5,'test':4}
    allocation=q.make_allocation(plan)
    assert [job['role'] for job in allocation['jobs']]==['val','test','train']
    assert len({job['seed'] for job in allocation['jobs']})==3
    assert [job['config']['targets'] for job in allocation['jobs']]==[{}, {}, {'N':2}]
    assert allocation==q.make_allocation(u.validate_plan(plan))
    previous=copy.deepcopy(plan)
    roles['train']['entries'][0]['count']=12;cfg['clean_percent']=100
    assert plan==previous
    changed=copy.deepcopy(plan);changed['material_recipe']['shared']['clean_percent']=0
    with pytest.raises(ValueError,match='receptura'):u.validate_plan(changed)


def test_one_apply_preserves_exception_until_explicit_relink(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768')
    try:
        host=make_native_host(root,tmp_path/'work',monkeypatch)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        for role,n in zip(q.ROLES,(6,5,4)):host._pz1_image_counts[role].set(str(n))
        info=host._resolve_dataset_split_inputs();bound=ui.current_binding(host,info)
        def capture():return ui.capture_plan(host,info,host._get_step4_augmentation_profile('char'))
        host._pz1_recipe_actions[0].invoke();win=host._procedural_plate_window
        win._restore_controls(config(),None);win._accept_plan();pump(root,.2)
        first=capture()
        assert first['material_recipe']['exceptions']=={}
        assert [p.planned_requests(c) for c in (first['procedural']['config'],first['evaluation']['val'],first['evaluation']['test'])]==[6,5,4]
        assert all(first['evaluation'][r]['clean_percent']==100 for r in ('val','test'))
        assert host._pz1_recipe_actions[0].winfo_ismapped()
        special=config();special.update(seed=777,clean_percent=0)
        special['effects']=asdict(replace(AugmentationProfile(task_target='char'),brightness_limit=.14).normalized())
        counts.accept_recipe(host,special,bound,role='test')
        common=config();common.update(clean_percent=50,seed=812)
        common['qualification_policy']=render.qualification_policy_record(render.QualificationPolicy(min_median_contrast=21))
        counts.accept_recipe(host,common,bound)
        after=capture()
        assert after['evaluation']['test']['seed']==777 and after['evaluation']['test']['clean_percent']==0
        assert after['evaluation']['test']['qualification_policy']==render.qualification_policy_record()
        assert after['evaluation']['val']['qualification_policy']==common['qualification_policy']
        assert after['procedural']['config']['seed']==812
        assert from_plan(after)['exceptions']['test']['effects']['brightness_limit']==.14
        impossible=copy.deepcopy(common);impossible.update(clean_percent=0,variants=2)
        with pytest.raises(ValueError,match='VAL'):counts.accept_recipe(host,impossible,bound)
        assert capture()==after
        monkeypatch.setattr(messagebox,'askyesno',lambda *a,**k:False)
        view.link_role(host,'test');assert capture()==after
        monkeypatch.setattr(messagebox,'askyesno',lambda *a,**k:True)
        view.link_role(host,'test')
        linked=capture()
        assert not linked['material_recipe']['exceptions']
        assert linked['evaluation']['test']['qualification_policy']==common['qualification_policy']
        assert linked['evaluation']['minimum_accepted']=={'val':5,'test':4}
        assert not list(tmp_path.rglob('data.yaml'))
    finally:close(root)


def test_legacy_plan_round_trip_keeps_different_recipes_and_identity(tmp_path,monkeypatch):
    root=tk.Tk();root.geometry('1366x768')
    try:
        host=make_native_host(root,tmp_path/'work',monkeypatch)
        host._pz1_protocol_var.set(q.SYNTHETIC);ui.switch_protocol(host)
        host._pz1_image_counts['val'].set('bad draft')
        cfg=config();bound=q.synthetic_binding(cfg['context'],'historical')
        val,test=copy.deepcopy(cfg),copy.deepcopy(cfg)
        val['seed']=919;test.update(clean_percent=0,seed=703)
        test['qualification_policy']=render.qualification_policy_record(render.QualificationPolicy(min_height=10))
        plan=u.create_plan(p.create_plan(cfg,bound),bound,host._get_step4_augmentation_profile('char'),
            protocol=q.SYNTHETIC,evaluation={'val':val,'test':test})
        saved=tmp_path/'execution_plan.json';saved.write_text(json.dumps(plan),'utf-8');before=saved.read_bytes()
        monkeypatch.setattr(filedialog,'askopenfilename',lambda **k:str(saved))
        ui.resume_synthetic_plan(host);pump(root,.15)
        assert set(host._pz1_protocol_state['material_recipe']['exceptions'])=={'val','test'}
        assert 'VAL' in host._pz1_recipe_note.cget('text') and 'TEST' in host._pz1_recipe_note.cget('text')
        assert host.btn_step4_split.cget('text')!='Wznów generowanie'
        assert ui.capture_plan(host,host._resolve_dataset_split_inputs(),host._get_step4_augmentation_profile('char'))==plan
        assert saved.read_bytes()==before
    finally:close(root)


def test_new_effects_and_quality_do_not_rewrite_the_saved_populations(tmp_path):
    cfg=config();cfg.update(clean_percent=50)
    cfg['effects']=asdict(replace(AugmentationProfile(task_target='char'),brightness_limit=.16,randomness_mode='fixed').normalized())
    bound=q.synthetic_binding(cfg['context'],'recipe-revision')
    recipe=dict(shared=cfg,exceptions={})
    def plan(n,ev,goals=None):
        return u.create_plan(p.create_plan(materialize(recipe,'train',n),bound),bound,
            AugmentationProfile(task_target='char'),protocol=q.SYNTHETIC,evaluation=ev,goals=goals,material_recipe=recipe)
    first=plan(6,dict(val=materialize(recipe,'val',5),test=materialize(recipe,'test',4)))
    workspace=tmp_path/'work';old=tmp_path/'before';new=tmp_path/'after'
    p.execute_plan(None,first,tmp_path/'parts',old,workspace=workspace)
    before=digests(old);previous=q.read_experiment(old)
    assert previous['counts']=={'train':6,'val':5,'test':4}
    assert [previous['population_stats'][r]['effect_variants'] for r in q.ROLES]==[3,3,2]
    cfg['effects']['brightness_limit']=.12;cfg['clean_percent']=25
    cfg['qualification_policy']=render.qualification_policy_record(render.QualificationPolicy(min_median_contrast=20))
    second=plan(20,{'reuse_from':str(old)},goals={'1':3,'N':11})
    result=p.execute_plan(None,second,tmp_path/'parts',new,workspace=workspace)
    receipt=q.read_experiment(new)
    assert digests(old)==before and previous['evaluation_files']==receipt['evaluation_files']
    assert receipt['allocation']['jobs'][:-1]==previous['allocation']['jobs']
    assert receipt['allocation']['jobs'][-1]['config']['qualification_policy']==cfg['qualification_policy']
    assert receipt['jobs'][-1]['accounting']['processed_requests']==20
    assert receipt['counts']['train']<=26 and receipt['counts']['val']==5 and receipt['counts']['test']==4
    added=u.difference(u.histogram(new),u.histogram(old))
    assert added==result['unified_pz1']['accepted_additional_characters']
    assert result['unified_pz1']['unmet_goals']==u.remaining(second['goals'],added)
    assert u.validate_plan(first)==first
