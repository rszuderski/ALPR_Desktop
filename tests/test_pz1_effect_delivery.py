"""Applying a procedural effect is a draft transaction, independent of stored populations."""
import json
import tkinter as tk
from unittest.mock import Mock

import numpy as np
import pytest

from auto_annotation_tool.gui import z4_effect_picker as picker
from auto_annotation_tool.gui import z4_effects_ui as ui
from auto_annotation_tool.gui import z4_plate_scene_ui as scene
from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
from auto_annotation_tool.gui.z4_pz1_copy import EFFECTS
from auto_annotation_tool.training import dataset_augmentation as engine
from auto_annotation_tool.training import pz1_protocol as protocol
from auto_annotation_tool.training import pz1_procedural_plan as proc
from auto_annotation_tool.training import pz1_unified_plan as unified
from auto_annotation_tool.training.plate_scene_profile import current_scene, scene_record
from auto_annotation_tool.training.pz1_material_recipe import materialize, saved_effects
from test_pz1_procedural_stage3b2a import config


def saved_plan():
    default = config()
    default.update(effects=scene_record(current_scene(air_rain=24)), clean_percent=100, variants=14)
    val = dict(default, effects=scene_record(current_scene(camera_snow=41)))
    recipe = dict(shared=default, exceptions={'val':val})
    binding = protocol.synthetic_binding(default['context'])
    train = proc.create_plan(materialize(recipe,'train',10),binding)
    evaluation = {role:materialize(recipe,role,5) for role in ('val','test')}
    return unified.create_plan(train,binding,engine.AugmentationProfile(task_target='char'),
        protocol=protocol.SYNTHETIC, evaluation=evaluation, material_recipe=recipe)


def test_load_verified_plan_and_dataset_preserving_role_and_settings(tmp_path):
    plan = saved_plan()
    original = json.dumps(plan,sort_keys=True)
    episode = protocol.sealed(dict(plan=plan,state='complete',schema=protocol.EXPERIMENT_SCHEMA))
    for payload in (plan,episode):
        assert saved_effects(payload,'train')['air_rain']==24
        assert saved_effects(payload,'val')['camera_snow']==41
        result = saved_effects(payload,'test')
        result['air_rain'] = 1
        assert json.dumps(plan,sort_keys=True)==original
        path = tmp_path / 'input.json'
        path.write_text(json.dumps(payload),encoding='utf8')
        row, = picker.read_entries(path,'train')
        assert row.profile.air_rain==24 and not row.review
        assert scene.import_preset(path,None,'val')[1]
    episode['plan']['evaluation']['val']['effects']['camera_snow']=36
    for payload in (episode,episode['plan']):
        with pytest.raises(ValueError):
            saved_effects(payload)


@pytest.mark.parametrize('bad',[{}, {'schema':'unknown'}, {'profile':{}}, {'seedless':True}])
def test_bad_files_are_not_default_profiles(tmp_path,bad):
    path = tmp_path/'whatever.json'
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        picker.read_entries(path,'train')


@pytest.mark.parametrize('clean, expected',[(100,[0,0,0]),(0,[10,5,5]),(50,[4,3,3]),(98,[0,0,0])])
def test_plan_rounding_per_category(clean,expected):
    draft=dict(entries=[dict(count=5) for _ in range(3)],counts=dict(train=10,val=5,test=5))
    rows=ui.plan_rows(draft,clean,1)
    assert [r[2] for r in rows]==expected
    assert [r[3] for r in rows]==[10,5,5]


@pytest.fixture
def editor(tmp_path,monkeypatch):
    root=tk.Tk()
    errors=[]
    root.report_callback_exception=lambda t,v,bt:errors.append(str(v))
    monkeypatch.setattr(picker,'iter_augmentation_preset_files',lambda target: sorted(tmp_path.glob('*.json')))
    monkeypatch.setattr(picker,'submit_preview',lambda editor,job,name:job() or '')
    for name,p in [('a',current_scene(air_rain=21.)), ('b',current_scene(camera_snow=60.))]:
        engine.save_augmentation_preset(p,name,target='char',destination=tmp_path/(name+'.json'))
    draft=dict(entries=[dict(count=5) for _ in range(3)],counts=dict(train=10,val=5,test=5),scope='TRAIN/VAL/TEST',
               clean_percent=100,variants=14)
    dialog=Step4AugmentationModal(root,target='char',profile=current_scene(),
            procedural_settings=draft,preview_renderer=lambda *a,**kw:(False,'',{}))
    root.update()
    dialog._current_sample=tmp_path/'source.png'
    def render(sample,profile,**kwargs):
        return True,'',dict(augmented_rgb=np.full((24,80,3),profile.air_rain,'uint8'),
                            procedural_quality={'status':'qualified'},train_qualified=True)
    dialog._preview_renderer=render
    yield dialog,draft
    if dialog.window.winfo_exists():
        dialog._cancel()
    root.update()
    root.destroy()
    assert not errors


def pump(table):
    for _ in range(10):
        if not table.poll:
            break
        table.frame.after_cancel(table.poll)
        table._pump()


def test_check_two_previews_and_commit(editor):
    dialog,draft=editor
    dialog._choose_created_effects()
    table=dialog._effect_picker
    assert dialog.apply_button.instate(['disabled'])
    first,second=table.rows.values()
    first.check.invoke()
    pump(table)
    assert first.image and second.image
    assert table._values(first)==dict(train=10,val=5,test=5)
    assert 'TRAIN 10/10' in dialog.clean_notice.cget('text')
    second.check.invoke()
    assert first.check.instate(['selected']) and second.check.instate(['selected'])
    assert table._values(first)==dict(train=5,val=3,test=2)
    assert table._values(second)==dict(train=5,val=2,test=3)
    assert draft['variants']==14 and draft['clean_percent']==100
    assert dialog.apply_button.cget('text')==EFFECTS['apply_effects']
    first.caption.set('Deszcz nocą')
    second.caption.set('Śnieg')
    dialog.apply_button.invoke()
    assert dialog.result==first.profile
    assert draft['variants']==1 and draft['clean_percent']==0
    assert [row['name'] for row in draft['effect_presets']]==['Deszcz nocą','Śnieg']
    assert draft['requested_counts']==dict(train=10,val=5,test=5)


def test_locked_totals_validation_and_release(editor):
    dialog,draft=editor
    dialog._choose_created_effects()
    table=dialog._effect_picker
    pump(table)
    table.check_all.invoke()
    first,second=table.checked()
    table.lock.invoke()
    assert table.limit==dict(train=10,val=5,test=5)
    initial=table.lock.image
    first.counts['train'].set('9')
    assert table.over and table.fade and initial is not table.lock.image
    assert table.total['train']==10 and not table.valid
    dialog.apply_button.invoke()
    assert draft['clean_percent']==100
    table.lock.invoke()
    assert table.valid and not table.over and not table.fade and table.total['train']==14
    first.caption.set(second.caption.get())
    assert not table.valid
    first.caption.set('Inny')
    assert table.valid
    first.counts['test'].set('-1')
    assert not table.valid
    first.counts['test'].set('0')
    assert table.valid
    table.check_all.invoke()
    assert not table.checked() and not table.valid
    table.back()
    assert table.cancel.is_set()
    assert not draft.get('effect_presets')


def test_count_limit_and_unused_plain(editor):
    dialog,draft=editor
    draft['counts']=dict(train=1,val=0,test=0)
    draft['entries']=[dict(count=1)]
    dialog._choose_created_effects()
    table=dialog._effect_picker
    pump(table)
    first,second=table.rows.values()
    first.check.invoke()
    second.check.invoke()
    assert table.checked()==[first] and table.total['train']==1
    second.counts['train'].set('1')
    assert len(table.checked())==2 and table.total['train']==2
    table.lock.invoke()
    second.check.invoke()
    first.counts['train'].set('1')
    assert table.lines['plain_plates','train'].cget('text')=='1'
    assert table.valid
    dialog._cancel()
    assert not draft.get('effect_presets')


def test_partial_is_preserved_and_infeasible_count_repaired(editor):
    dialog,draft=editor
    controls=dialog.effect_scope_control
    controls.choices.items['part'].invoke()
    controls.share.set('35')
    assert int(controls.clean.get())==65
    assert dialog.apply_button.instate(['disabled'])
    dialog.single_variant.invoke()
    assert not dialog.apply_button.instate(['disabled'])
    controls.share.set('2')
    assert dialog.apply_button.instate(['disabled'])
    controls.share.set('35')
    dialog._choose_created_effects()
    table=dialog._effect_picker
    next(iter(table.rows.values())).check.invoke()
    assert int(controls.clean.get())==65
    controls.choices.items['all'].invoke()
    table.back()
    assert table.cancel.is_set() and controls.share.get()=='35'
    controls.choices.items['off'].invoke()
    assert controls.variant_field.instate(['disabled'])
    dialog._cancel()
    assert draft['variants']==14 and draft['clean_percent']==100


def test_selecting_stale_or_rejected_preview_never_auto_commits(editor,monkeypatch):
    dialog,draft=editor
    dialog._choose_created_effects()
    table=dialog._effect_picker
    pump(table)
    row=next(iter(table.rows.values()))
    row.check.invoke()
    row.result['train_qualified']=False
    confirm=Mock(return_value=False)
    monkeypatch.setattr('tkinter.messagebox.askyesno',confirm)
    dialog.apply_button.invoke()
    confirm.assert_called_once()
    assert draft['clean_percent']==100
    row.path.write_text('{}')
    errors=Mock()
    monkeypatch.setattr('tkinter.messagebox.showerror',errors)
    dialog.apply_button.invoke()
    errors.assert_called_once()
    assert draft['clean_percent']==100 and dialog.window.winfo_exists()
