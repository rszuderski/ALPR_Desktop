"""Counts belong to PZ1. The generator edits only a normalized composition."""
from copy import deepcopy
from math import cos, sin, tau
import tkinter as tk
import time

import pytest

from auto_annotation_tool.gui import z4_procedural_plan as ui
from auto_annotation_tool.gui.z4_plate_shares import label_sides, parse_percent, percent, overall_display
from auto_annotation_tool.training import pz1_protocol as protocol
from auto_annotation_tool.training.pz1_image_count import (
    group_forecast, redistribute, share_units, fit_image_count)
from auto_annotation_tool.training.pz1_procedural_plan import planned_requests
from test_pz1_protocol_ui import make_native_host, pump
from test_pz1_semantic_ui import close


def test_original_recipe_is_only_projected_when_not_edited():
    weights=[5,5,0,5]
    assert share_units(weights)==[3334,3333,0,3333]
    assert group_forecast(weights,10,100,1)==[4,3,0,3]
    assert group_forecast(weights,5,0,1)==[2,2,0,1]
    assert group_forecast(weights,0,0,1)==[0,0,0,0]
    with pytest.raises(ValueError):
        group_forecast(weights,2,0,1)
    assert weights==[5,5,0,5]


@pytest.mark.parametrize('bad',['NaN','-1','1.2.3','100,01','99,998','1e1',''])
def test_invalid_percentage(bad):
    with pytest.raises(ValueError):
        parse_percent(bad)


def test_hundredths_stay_exact_and_zero_never_reactivates_on_its_own():
    assert [parse_percent(s) for s in ('0%', ' 0,01 ', '25.50','100')]==[0,1,2550,10000]
    original=[1,1,1,0,0]
    for pct in (5000,3077,1,0,33,9998):
        weights=redistribute(original,0,pct)
        assert sum(weights)==10000 and weights[0]==pct and weights[3:]==[0,0]
        assert abs(weights[1]-weights[2])<=1
        assert parse_percent(percent(pct))==pct
    assert redistribute(weights,3,10000)==[0,0,0,10000,0]
    with pytest.raises(ValueError):
        redistribute([1,0],0,123)


def test_rounded_overall_totals_stay_exact():
    for value in (1,733,3566,9999,10000):
        result=overall_display(value,dict(a=2231,b=527,c=5002,d=0,e=2240))
        assert sum(result.values())==value and result['d']==0
    assert overall_display(3566,dict(a=7162,b=2838))==dict(a=2554,b=1012)


def test_forecast_includes_legacy_image_variants():
    weights=[5,0,2,8]
    cfg=dict(clean_percent=50,variants=3,entries=[dict(count=n) for n in weights])
    n=planned_requests(cfg)
    counts=group_forecast(weights,n,50,3)
    assert sum(counts)==n
    expected=fit_image_count(cfg,n)
    assert counts==[planned_requests(dict(expected,entries=[row])) for row in expected['entries']]


def test_thirteen_wheel_labels_do_not_crowd_one_side():
    anchors=[(cos(a),sin(a),i,'') for i,a in enumerate([i*.04 for i in range(12)]+[3.])]
    right,left=label_sides(anchors)
    assert sorted([len(right),len(left)])==[6,7]
    assert sorted(a[2] for a in right+left)==list(range(13))


def test_native_wheel_forecast_apply_reopen_and_cancel(tmp_path,monkeypatch):
    root=tk.Tk()
    root.geometry('1366x768')
    errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    try:
        host=make_native_host(root,tmp_path/'work',monkeypatch)
        host._pz1_protocol_var.set(protocol.SYNTHETIC)
        ui.switch_protocol(host)
        for role,n in zip(protocol.ROLES,(10,5,5)):
            host._pz1_image_counts[role].set(str(n))
        pump(root)
        host._pz1_render_menus[None][0].invoke(1)
        host._pz1_recipe_actions[0].invoke()
        win=host._procedural_plate_window
        pump(root,.3)
        editor=win.number_editor
        wheel=editor.wheel
        assert win.supersampling.get()=='2×'
        assert not hasattr(win,'image_count_entry') and not hasattr(win,'effect_scope_control')
        assert editor.counts==dict(train='10',val='5',test='5')
        assert win.batch_table.get_children()==('ordinary','historic','individual')
        assert win.batch_table.set('ordinary','count')=='33,34'
        key='ordinary'
        deadline=time.monotonic()+8
        def thumb(k):
            x1,y1,x2,y2=wheel.labels[k]
            return dict(x=round(x1+(x2-x1)*.34),y=round((y1+y2)*.5-16*wheel.dpi))
        def click(k):
            spot=thumb(k)
            wheel.event_generate('<ButtonPress-1>',**spot)
            wheel.event_generate('<ButtonRelease-1>',**spot)
        def rotate(delta,shift=False):
            wheel.event_generate('<MouseWheel>',delta=delta,state=int(shift),x=10,y=20)

        while (key not in wheel.labels or wheel.future or wheel.job or win.preview_running) and time.monotonic()<deadline:
            pump(root,.05)
        win.focus_force()
        pump(root)
        original=deepcopy(editor.groups)
        old_weights=editor.weights()
        rotate(120)
        assert editor.groups==original and not wheel.adjustment
        a,end=wheel.sectors[key]
        cx,cy=wheel.center
        wheel.event_generate('<ButtonPress-1>',x=round(cx+wheel.radius*.74*cos((a+end)/2)),
                             y=round(cy+wheel.radius*.74*sin((a+end)/2)))
        assert not wheel.adjustment
        pump(root)
        click(key)
        pump(root)
        assert wheel.adjustment.key==key and wheel.find_withtag('active_share')
        rotate(60)
        rotate(60)
        assert wheel.data[key]==3434
        rotate(-120,True)
        assert wheel.data[key]==3433
        wheel.event_generate('<Escape>')
        pump(root)
        assert not wheel.adjustment and editor.groups==original and editor.weights()==old_weights
        click(key)
        pump(root)
        # A burst of ticks should still present intermediate completed frames.
        rotate(7*120)
        wheel.after_cancel(wheel.job)
        wheel.paint()
        first=wheel.data[key]
        assert first==4034
        wheel.future.result(timeout=8)
        rotate(10*120)
        wheel.after_cancel(wheel.job)
        wheel.paint()
        start,end=wheel.sectors[key]
        assert (end-start)*10000/tau==pytest.approx(first)
        pump(root)
        assert wheel.data[key]==5034
        start,end=wheel.sectors[key]
        assert (end-start)*10000/tau==pytest.approx(wheel.data[key])
        editor.hint.event_generate('<ButtonPress-1>',x=5,y=5)
        rotate(120)
        assert not wheel.adjustment and wheel.data[key]==5034
        assert sum(wheel.data.values())==10000
        click('ordinary')
        rotate(-120*120)
        assert wheel.data['ordinary']==0
        wheel.event_generate('<Return>')
        pump(root)
        assert not wheel.adjustment and editor.category is None
        click('ordinary')
        rotate(120)
        assert wheel.data['ordinary']==100
        wheel.event_generate('<Escape>')
        pump(root)
        assert wheel.data['ordinary']==0
        click('ordinary')
        rotate(120*30)
        wheel.event_generate('<ButtonPress-1>',x=5,y=5)
        assert wheel.data['ordinary']==3000
        editor.change(key,3334)
        for value in (5000,3077,1,0,33,9998):
            editor.change(key,value)
            assert abs(editor.weights()[1]-editor.weights()[2])<=1
        editor.change(key,5000)
        editor.change('historic',2500)
        pump(root,.3)
        wheel.event_generate('<Button-3>',**thumb('historic'))
        pump(root,.65)
        assert editor.category=='historic' and wheel.phase==1
        assert len(wheel.data)==5 and wheel.data['car_single']==10000
        assert int(win.batch_table['height'])==5
        assert not editor.bar.winfo_ismapped()
        assert all(win.batch_table.bbox(k,'count') for k in wheel.data)
        left=deepcopy(editor.groups['ordinary'])
        start=deepcopy(editor.groups)
        click('car_double')
        pump(root)
        lanes=wheel.lanes.copy()
        assert wheel.data['car_double']==0
        rotate(20*120)
        pump(root)
        assert wheel.lanes==lanes and wheel.data['car_double']==2000
        assert editor.groups['ordinary']==left
        assert win.batch_table.set('car_double','overall')=='5'
        assert win.batch_table.set('car_single','count')=='80'
        assert wheel.adjustment.key=='car_double'
        rotate(100*120)
        assert wheel.data['car_double']==10000
        rotate(-120)
        assert wheel.data['car_double']==9900
        wheel.event_generate('<Escape>')
        pump(root)
        assert not wheel.adjustment and editor.category=='historic' and editor.groups==start
        click('motorcycle')
        wheel.event_generate('<Button-4>')
        assert wheel.data['motorcycle']==100
        wheel.event_generate('<Button-5>')
        assert wheel.data['motorcycle']==0
        wheel.event_generate('<ButtonPress-1>',x=round(wheel.center[0]),y=round(wheel.center[1]))
        assert not wheel.adjustment and editor.category=='historic'
        win.focus_force()
        pump(root)
        x,y,w,h=win.batch_table.bbox('motorcycle','count')
        win.batch_table.event_generate('<ButtonPress-1>',x=x+w//2,y=y+h//2)
        win.batch_table.event_generate('<ButtonRelease-1>',x=x+w//2,y=y+h//2)
        pump(root)
        assert editor.edit and editor.cell==('motorcycle','count')
        editor.edit.delete(0,'end')
        editor.edit.insert(0,'28,38')
        editor.edit.event_generate('<Tab>')
        pump(root)
        assert editor.cell==('moped','count') and wheel.data['motorcycle']==2838
        editor.edit.event_generate('<Escape>')
        pump(root)
        assert editor.edit is None and editor.category=='historic'
        a,b,c,d=wheel.percent_boxes['motorcycle']
        wheel.event_generate('<ButtonPress-1>',x=round((a+c)/2),y=round((b+d)/2))
        wheel.event_generate('<ButtonRelease-1>',x=round((a+c)/2),y=round((b+d)/2))
        pump(root)
        assert editor.edit.master==wheel and editor.edit.get()=='28,38'
        editor.edit.delete(0,'end')
        editor.edit.insert(0,'40')
        editor.edit.event_generate('<Return>')
        pump(root)
        assert editor.edit is None and wheel.data['motorcycle']==4000
        wheel.event_generate('<Shift-Right>')
        pump(root)
        assert wheel.data['motorcycle']==4001
        wheel.event_generate('<Shift-Left>')
        pump(root)
        assert wheel.data['motorcycle']==4000
        before=deepcopy(editor.groups)
        editor.change('motorcycle',4000)
        assert win.batch_table.set('motorcycle','overall')=='10'
        assert win.batch_table.set('motorcycle','count')=='40'
        assert editor.groups['historic']['share']==2500
        assert all(editor.groups[k]==before[k] for k in ('ordinary','individual'))
        editor.navigate(None)
        pump(root,.65)
        assert wheel.phase==0 and len(wheel.data)==3
        for role,n in zip(protocol.ROLES,(10,5,5)):
            assert sum(int(win.batch_table.set(i,role)) for i in win.batch_table.get_children())==n
        editor.set_goals({'A':4})
        assert not getattr(host,'_pz1_class_goals',None)
        win.generate_button.invoke()
        pump(root,.2)
        assert win.closed and host._pz1_class_goals['increments']=={'A':4}
        recipe=deepcopy(host._pz1_protocol_state['material_recipe'])
        assert [e['count'] for e in recipe['shared']['entries']]==[5000,1500,2500,1000]
        host._pz1_recipe_actions[0].invoke()
        win=host._procedural_plate_window
        editor=win.number_editor
        assert editor.goals=={'A':4}
        editor.set_goals({})
        assert editor.groups['historic']['variants']['motorcycle']==4000
        for category in ('individual','ordinary','historic'):
            editor.navigate(category)
            assert len(editor.values())==(3 if category=='individual' else 5)
            for k,v in editor.values().items():
                if not v:editor.change(k,400)
            editor.navigate(None)
        assert sum(bool(n) for n in editor.weights())==13
        assert str(win.generate_button.cget('state'))=='disabled'
        assert 'TRAIN' in win.plan.get()
        win.cancel_config_button.invoke()
        pump(root,.2)
        assert host._pz1_protocol_state['material_recipe']==recipe
        assert host._pz1_class_goals['increments']=={'A':4}
        assert [v.get() for v in host._pz1_image_counts.values()]==['10','5','5']
        assert not errors
    finally:
        close(root)


def test_share_preview_stays_visible_and_toggle_only_changes_view(tmp_path,monkeypatch):
    from auto_annotation_tool.training.plate_scene_profile import current_scene,scene_record
    root=tk.Tk()
    root.geometry('1366x768')
    errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    try:
        host=make_native_host(root,tmp_path/'work',monkeypatch)
        host._pz1_protocol_var.set(protocol.SYNTHETIC)
        ui.switch_protocol(host)
        for role,n in zip(protocol.ROLES,(17,9,9)):
            host._pz1_image_counts[role].set(str(n))
        pump(root)
        host._pz1_recipe_actions[0].invoke()
        win=host._procedural_plate_window
        def ready():
            until=time.monotonic()+15
            while time.monotonic()<until:
                pump(root,.04)
                assert not errors,errors
                if (win.ready_preview and win._displayed_view and not win.preview_running
                        and not win.view_running and win.view_pending is None):
                    return
            pytest.fail(str((win.preview_error,win.status.get(),win.effect_warning)))
        ready()
        checks={w.cget('text'):w for w in win.effects_toggle.master.winfo_children()
                if w.winfo_class()=='TCheckbutton'}
        assert set(checks)=={'Efekty','AZ','GT'}
        assert not win.show_plate.get() and not win.show_effect.get()
        assert win.sample is None
        before=win.canvas.winfo_height()
        heights=[]
        win.canvas.bind('<Configure>',lambda e:heights.append(e.height),add='+')
        old=win.info.get()
        previous=win._displayed_view
        # The next sample is pending. Existing marks, image and caption must
        # survive even when the preview worker has not produced any pixels.
        win.category.set('Zabytkowa')
        win._geometry_changed()
        root.update_idletasks()
        assert win.canvas.find_withtag('plate') and win.info.get()==old
        assert win._displayed_view is previous and win.canvas.winfo_height()==before
        ready()
        assert win._displayed_view is not previous
        win._set_effect_presets([dict(name='Noc',counts={'train':3},
            effects=scene_record(current_scene(randomness_mode='fixed',night_strength=.74)))])
        base=win.clean
        config=deepcopy(win.config())
        checks['Efekty'].invoke()
        ready()
        assert win.show_effect.get() and win._displayed_view['effect']
        assert win.clean is base and win.sample is not None
        assert (win.sample.image!=base.image).any()
        assert 'Noc' in win.status.get()
        checks['AZ'].invoke()
        checks['GT'].invoke()
        assert not win.show_boxes.get() and not win.show_text.get()
        assert win.show_effect.get()
        checks['Efekty'].invoke()
        ready()
        assert not win._displayed_view['effect'] and win.clean is base
        assert win.preview_style.get()=='Wzorzec wektorowy'
        assert win.config()==config and not errors
        assert all(h==before for h in heights)
        win.cancel_config_button.invoke()
    finally:
        close(root)
