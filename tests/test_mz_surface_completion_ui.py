"""New physical material controls inside the existing editor and recipe panel."""
import time
from tkinter import ttk
import numpy as np

from auto_annotation_tool.gui import z4_effects_ui as ui,z4_plate_scene_ui as scene
from auto_annotation_tool.gui.z4_lamp_characteristic import LampCharacteristic
from auto_annotation_tool.gui.z4_pz1_copy import SCENE_GUIDE
from test_pz1_effect_delivery import editor,pump
from test_mz_lamp_housing_ui import descendants


def tick(window,seconds=.2):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        window.update();time.sleep(.01)


def test_characteristic_is_live_readonly_and_stops_when_closed(editor):
    dialog,_=editor
    dialog._toolbox_buttons['illumination'].invoke()
    dialog._light_tabs.items['plate'].invoke()
    chart=next(w for w in descendants(dialog.toolbox_body) if isinstance(w,LampCharacteristic) and w.index==1)
    dialog._scene_controls['lamp1_enabled'].set(True)
    before=dialog._profile_from_vars()
    chart.button.invoke();tick(dialog.window)
    assert chart.data is not None and chart.photo is not None
    assert before==dialog._profile_from_vars()
    original=chart.data[1].copy()
    dialog._scene_controls['lamp1_dirt'].set(80);tick(dialog.window)
    assert np.all(chart.data[1]<=original+1e-5) and not np.array_equal(chart.data[1],original)
    chart.button.invoke();assert chart.job is None
    dialog._scene_controls['lamp1_dirt'].set(0)
    chart.button.invoke();tick(dialog.window)
    assert np.array_equal(chart.data[1],original)
    dialog._cancel()
    assert chart.job is None and chart.photo is None


def test_single_row_recipe_shows_discrete_strap_domain_and_pair_activation(editor):
    dialog,_=editor
    dialog._preview_renderer.plate_layout='single_row'
    dialog._choose_created_effects();table=dialog._effect_picker
    pump(table);first=next(iter(table.rows.values()));first.tool.invoke()
    panel=table.deviation
    panel.query.set('opaski');tick(dialog.window)
    spec=next(s for s in panel.specs if s.key=='strap_count')
    assert spec.step==2
    from auto_annotation_tool.gui.z4_preset_deviation import adjust_probability
    adjust_probability(first.draft,spec,100)
    assert first.draft.profile.strap_count==2
    panel.query.set('liczba opasek');tick(dialog.window)
    line=next(w for w in panel.pool if w.enabled and w.spec.key=='strap_count')
    line.set_delta(2)
    assert line.discrete==(0,2) and line.interval.cget('text')=='0 lub 2'


def test_material_flags_and_frozen_help_examples(editor,monkeypatch):
    dialog,_=editor
    from auto_annotation_tool.synthetic_plates import render
    def forbidden(*args,**kwargs):raise AssertionError('Help must use frozen examples')
    monkeypatch.setattr(render,'with_effects',forbidden)
    controls=dialog._scene_controls
    assert controls['dent_peeling'].get() and controls['plate_seal'].get()
    controls['plate_seal'].set(False)
    assert not dialog._profile_from_vars().plate_seal
    controls['plate_seal'].set(True);controls['dent_peeling'].set(False)
    assert dialog._profile_from_vars().plate_seal and not dialog._profile_from_vars().dent_peeling
    for key in ('plate_seal','dent_peeling'):
        anchor=ui.hint(dialog.footer_frame,dialog.ui,'E02',title=key,text=SCENE_GUIDE[key],scene_key=key)
        anchor.grid(row=9,column=0);anchor.invoke();dialog.window.update()
        assert len([w for w in descendants(anchor.card.viewport) if isinstance(w,ttk.Label) and w.cget('image')])==2
        next(w for w in descendants(anchor.card) if isinstance(w,ttk.Button) and w.cget('text')=='Zamknij').invoke()
        anchor.destroy()


def test_full_light_names_and_hud_keep_all_six_targets(editor):
    dialog,_=editor
    dialog._toolbox_buttons['illumination'].invoke()
    dialog._light_tabs.items['plate'].invoke();dialog.window.update()
    assert all(button.cget('text').startswith(f'Podświetlenie {i}') for i,button in dialog._lamp_tabs.items.items())
    canvas=dialog.augmented_canvas
    canvas.delete('headlight_switches')
    dialog._canvas_overlay_regions=[]
    dialog._draw_headlight_toggle_bar(canvas,960,540,2)
    names={canvas.itemcget(item,'text') for item in canvas.find_withtag('headlight_switches') if canvas.type(item)=='text'}
    assert {'Reflektor 1','Reflektor 2','Reflektor 3'}<=names
    regions=[r for r in dialog._canvas_overlay_regions if r['kind'] in ('headlight_toggle','headlight_cone_toggle')]
    assert len(regions)==6
    assert {(r['kind'],r['index']) for r in regions}=={(k,i) for k in ('headlight_toggle','headlight_cone_toggle') for i in (1,2,3)}
