"""Final PZ1 presentation checks. No alternative qualification implementation."""
from dataclasses import replace
from types import SimpleNamespace
import hashlib
import tkinter as tk
from tkinter import ttk

import numpy as np
import pytest

from auto_annotation_tool.gui import z4_pz1_copy as words
from auto_annotation_tool.gui.z4_pz1_help import Hint
from auto_annotation_tool.gui.z4_pz1_lifecycle import recorded_balance
from auto_annotation_tool.gui.z4_pz1_composition_view import CompositionView
from auto_annotation_tool.gui.z4_quality_graphics import explain_field
from auto_annotation_tool.gui.z4_quality_measurements import display,measure,result
from auto_annotation_tool.synthetic_plates import render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


@pytest.fixture(scope='module')
def reference():
    engine=create_backend('cpu')
    try:
        base=render.render_clean('FZI099ML','ordinary',seed=78,quality={'supersampling':4,'downsample':'area'},backend=engine)
        profile=AugmentationProfile(task_target='char',brightness_limit=.16,randomness_mode='fixed').normalized()
        sample=render.with_effects(base,profile,78,backend=engine)
        yield sample,profile
    finally:
        engine.close()


def identity(sample,profile):
    def sha(v):return hashlib.sha256(v).hexdigest()
    return sha(sample.image.tobytes()),sha(b''.join(m.tobytes() for m in sample.masks)),repr(profile)


@pytest.mark.parametrize('threshold,minimum,count,passed',[
    (170,.80,314,True),(170,.90,314,False),(170,.8156,314,False),
    (0,.65,385,True),(255,.65,0,False)])
def test_fraction_is_the_only_pixel_decision(reference,threshold,minimum,count,passed):
    sample,profile=reference
    before=identity(sample,profile)
    policy=render.QualificationPolicy(pixel_contrast=threshold,min_contrasting_fraction=minimum)
    report,pixels=measure(sample,policy)
    assert report==render.evaluate_quality(sample,policy)
    row=report['checks'][0]
    assert (row['character'],row['ink_pixels'])==('F',385)
    assert pixels[0]['clear'].sum()==count
    for key in ('pixel_contrast','min_contrasting_fraction'):
        assert result(row,policy,pixels[0],key)==(count/385,minimum,passed)
    assert ('CONTRAST_FRACTION' in {x['code'] for x in row['failures']}) is not passed
    if minimum==.8156:
        assert display(count/385,'min_contrasting_fraction')==display(minimum,'min_contrasting_fraction')=='81,56%'
    if threshold==170:
        assert row['background_median']==251
        assert {182.,169.}<=set(pixels[0]['contrast'])
    assert identity(sample,profile)==before


def test_share_does_not_override_other_criteria(reference):
    sample,_=reference
    policy=render.QualificationPolicy(pixel_contrast=170,min_contrasting_fraction=.80,min_width=25)
    report,pixels=measure(sample,policy)
    row=report['checks'][0]
    assert result(row,policy,pixels[0],'pixel_contrast')[2] is True
    assert row['status']=='FAIL' and report['status']=='rejected'
    assert any(f['code']=='BBOX_WIDTH' for f in row['failures'])


def test_missing_background_has_no_positive_status(reference):
    sample,profile=reference
    before=identity(sample,profile)
    no_background=replace(sample,masks=[np.full_like(m,255) for m in sample.masks])
    policy=render.QualificationPolicy()
    report,pixels=measure(no_background,policy)
    assert report==render.evaluate_quality(no_background,policy)
    assert report['checks'][0]['ring_pixels']==0
    for key in ('pixel_contrast','min_contrasting_fraction'):
        assert result(report['checks'][0],policy,pixels[0],key)==(None,.65,None)
    assert identity(sample,profile)==before


def test_revision_uses_latest_job_only_and_refuses_unsupported_history():
    def job(role,planned,accepted):
        return dict(role=role,accounting=dict(planned_requests=planned,accepted_outputs=accepted))
    receipt=dict(plan={'evaluation':{'reuse_from':'verified'}},counts=dict(train=23,val=5,test=4),
                 val_test_unchanged=True,jobs=[job('train',6,6),job('train',20,17)])
    assert recorded_balance(receipt)==dict(existing=dict(train=6,val=5,test=4),requested=dict(train=20,val=0,test=0))
    assert recorded_balance(dict(receipt,jobs=[])) is None
    assert recorded_balance(dict(receipt,val_test_unchanged=False)) is None
    assert recorded_balance(dict(receipt,jobs=[job('train',10,22)])) is None


def descendants(widget):
    yield widget
    for child in widget.winfo_children():yield from descendants(child)


@pytest.fixture
def ui():
    root=tk.Tk();root.geometry('750x500')
    errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    host=SimpleNamespace(app=SimpleNamespace(palette=dict(bg='#ffffff',fg='#112211',panel='#eeeeee',
                              muted='#333333',success='#236623',error='#882222',warning='#885511')))
    try:
        yield root,host
        assert not errors
    finally:root.destroy()


def test_balances_do_not_substitute_forecast_for_actual_or_unknown(ui):
    root,host=ui
    view=CompositionView(root,host);view.pack(fill='x')
    before=dict(train=6,val=5,test=4);requested=dict(train=20,val=0,test=0)
    maximum=dict(train=26,val=5,test=4);actual=dict(train=23,val=5,test=4)
    view.update_counts(before,requested,maximum,extending=True,reference='first')
    assert view.title.cget('text')==words.BALANCE_TITLE['extend']
    assert view.table.item('train','values')==('TRAIN','6','20','26','—')
    assert view.caption.cget('text')=='Przewidywany skład' and view._counts==maximum
    view.update_counts(before,requested,maximum,actual,reference='revision')
    assert view.title.cget('text')==words.BALANCE_TITLE['ready']
    assert view.reference.cget('text')=='revision'
    assert view.table.item('train','values')==('TRAIN','6','20','26','23')
    assert view._counts==actual and view.caption.cget('text')=='Zapisany skład'
    view.update_counts({},{},{},actual,reference='older')
    assert view.table.item('total','values')==('Razem','—','—','—','32')
    assert view.reference.cget('text')=='older'
    view.update_counts(before,requested,maximum)
    assert view.title.cget('text')==words.BALANCE_TITLE['prepare']
    assert not view.reference.winfo_manager()


def test_seven_disclosures_keyboard_scroll_and_live_measurements(ui,reference,monkeypatch):
    root,host=ui
    sample,profile=reference
    original=identity(sample,profile)
    policy=render.QualificationPolicy(pixel_contrast=170,min_contrasting_fraction=.8)
    report,pixels=measure(sample,policy)
    strict=replace(policy,min_contrasting_fraction=.9)
    strict_report,strict_pixels=measure(sample,strict)
    session=SimpleNamespace(selected=0,choice=tk.StringVar(root,value='Po efektach'),
                            current=(sample,policy,report,pixels),refresh_card=None)
    def no_measure(*a,**kw):pytest.fail('Expanding a description must not evaluate or render')
    monkeypatch.setattr('auto_annotation_tool.gui.z4_quality_measurements.evaluate_quality',no_measure)
    for key in words.QUALITY_FIELDS:
        anchor=Hint(root,host,key)
        anchor.pack();root.update()
        win=explain_field(anchor,host,key,session);root.update()
        def find(text):
            return next(w for w in descendants(win) if w.winfo_class() in ('TLabel','TButton') and w.cget('text')==text)
        def visible():
            return [w.cget('text') for w in descendants(win) if w.winfo_class()=='TLabel' and w.winfo_ismapped()]
        line=find(words.LABELS['method']);close=find('Zamknij')
        assert line.winfo_class()=='TLabel' and close.winfo_class()=='TButton'
        assert words.QUALITY_EXPLANATION not in visible()
        down=str(line.cget('image'))
        close.focus_force();root.update();close.event_generate('<Tab>');root.update()
        assert root.focus_get()==line and 'underline' in str(line.cget('font'))
        line.event_generate('<Return>');root.update()
        assert words.QUALITY_EXPLANATION in visible() and str(line.cget('image'))!=down
        win.geometry(f'{win.winfo_width()}x320');root.update()
        assert win.viewport.yview()[1]-win.viewport.yview()[0]<1
        assert close.winfo_ismapped() and close.winfo_rooty()<win.viewport.winfo_rooty()
        line.event_generate('<space>');root.update()
        assert words.QUALITY_EXPLANATION not in visible() and str(line.cget('image'))==down
        line.event_generate('<Button-1>');root.update()
        assert words.QUALITY_EXPLANATION in visible()
        if key in ('pixel_contrast','min_contrasting_fraction'):
            assert {'170 / 255','314 z 385','81,56%','80%',words.SHARE_OK}<=set(visible())
            if key=='pixel_contrast':assert words.PIXEL_EXPLANATION in visible()
            session.current=(sample,strict,strict_report,strict_pixels);session.refresh_card();root.update()
            assert {'90%',words.SHARE_LOW}<=set(visible()) and words.SHARE_OK not in visible()
            session.current=None;session.refresh_card();root.update()
            assert words.SHARE_MISSING in visible() and words.SHARE_OK not in visible()
            session.current=(sample,policy,report,pixels)
        close.focus_force();root.update();close.event_generate('<Escape>');root.update()
        assert not win.winfo_exists() and session.refresh_card is None
        anchor.destroy()
    assert original==identity(sample,profile)


def test_native_action_columns_and_route_cards(tmp_path,monkeypatch):
    from test_pz1_protocol_ui import make_native_host,pump
    from test_pz1_count_controls import open_small_config
    from test_pz1_procedural_stage3b2a import real_fixture
    from test_pz1_semantic_ui import close
    from auto_annotation_tool.gui import z4_procedural_plan as controller
    from auto_annotation_tool.training import pz1_protocol as modes
    root=tk.Tk();root.geometry('1366x768')
    errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    try:
        host=make_native_host(root,tmp_path/'work',monkeypatch)
        host.split_src_var.set(str(real_fixture(tmp_path/'real')));pump(root)
        open_small_config(host,'train',3);pump(root)
        def verify(actions):
            assert all(w.winfo_ismapped() for w in actions)
            assert len({(w.winfo_rootx(),w.winfo_width(),w.winfo_height()) for w in actions})==1
            hints=[w for w in descendants(host._pz1_evaluation_section)
                   if isinstance(w,Hint) and not w.general and w.winfo_ismapped()]
            assert len(hints)>=4 and len({w.winfo_rootx() for w in hints})==1
            assert host.step4_char_route_desc_lbl.cget('text')==words.MZ_DESCRIPTION
            assert host.step4_char_route_card.winfo_height()==host.step4_plate_route_card.winfo_height()
        for size in ('1366x768','1649x928'):
            root.geometry(size);pump(root)
            verify((host._pz1_real_effects,host._pz1_proc_config_button,host._pz1_histogram_button,host._pz1_proc_quality))
            assert len({w.winfo_rootx() for w in host._pz1_pool_select.values()})==1
            pair=host._pz1_train_presets
            assert pair.create.winfo_ismapped() and pair.select.winfo_ismapped()
            assert abs(pair.create.winfo_width()-pair.select.winfo_width())<=1
            material=next(w for w in host._pz1_train_methods.winfo_children()
                          if isinstance(w,ttk.Label) and w.cget('text')=='Materiał')
            assert host._pz1_proc_config_button.winfo_rootx()==material.winfo_rootx()
            assert len({(w.winfo_width(),w.winfo_height()) for w in (
                host._pz1_pick_source,host._pz1_preview_button,host._pz1_split_button)})==1
        host._pz1_protocol_var.set(modes.SYNTHETIC);controller.switch_protocol(host);pump(root)
        verify(host._pz1_recipe_actions)
        assert not host._pz1_histogram_button.winfo_ismapped()
        assert not host._pz1_c_goal_choice.winfo_ismapped()
        assert host._pz1_number_summary.winfo_ismapped()
        create,select=host._pz1_create_effects,host._pz1_pick_effects
        assert abs(create.winfo_width()-select.winfo_width())<=1
        assert create.winfo_height()==select.winfo_height()
        assert not errors
    finally:close(root)
