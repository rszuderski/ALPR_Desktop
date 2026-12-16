"""Approved Podświetlenie controls, filtering and static contextual examples."""
from tkinter import ttk

from auto_annotation_tool.gui import z4_effects_ui as ui,z4_plate_scene_ui as scene
from auto_annotation_tool.gui.z4_pz1_copy import EFFECTS as E,SCENE_GUIDE
from test_pz1_effect_delivery import editor,pump


def descendants(parent):
    for child in parent.winfo_children():
        yield child
        yield from descendants(child)


def test_podswietlenie_keeps_both_channels_independent_and_disables_off_controls(editor):
    dialog,draft=editor
    dialog._toolbox_buttons['illumination'].invoke()
    dialog._light_tabs.items['plate'].invoke()
    dialog.window.update()
    assert str(dialog._light_tabs.items['plate'].cget('text'))==E['plate_lamps']
    variables=dialog._scene_controls
    choices=[w for w in descendants(dialog.toolbox_body) if isinstance(w,ttk.Combobox)
             and tuple(w.cget('values'))==tuple(scene.HOUSINGS.values())]
    assert len(choices)==2 and all(w.instate(['disabled']) for w in choices)
    variables['lamp1_enabled'].set(True)
    variables['lamp1_housing'].set('led');variables['lamp1_dirt'].set(41);variables['lamp1_damage'].set(23)
    dialog.window.update()
    assert sum(not w.instate(['disabled']) for w in choices)==1
    p=dialog._profile_from_vars()
    assert (p.lamp1_housing,p.lamp1_dirt,p.lamp1_damage)==('led',41,23)
    assert (p.lamp2_housing,p.lamp2_dirt,p.lamp2_damage)==('bulb',0,0)
    dialog._lamp_tabs.items[2].invoke()
    dialog.window.update()
    assert dialog._profile_from_vars()==p
    variables['lamp1_enabled'].set(False)
    assert all(w.instate(['disabled']) for w in choices)


def test_filter_finds_podswietlenie_even_with_zero_base(editor):
    dialog,draft=editor
    dialog._choose_created_effects();table=dialog._effect_picker
    pump(table);next(iter(table.rows.values())).tool.invoke()
    strip=table.deviation
    strip.query.set('podswietlenie')
    keys={s.key for s in strip.filtered}
    assert {'lamp1_power','lamp2_power','lamp1_dirt','lamp2_damage'}<=keys
    assert all(key.startswith('lamp') for key in keys)
    strip.query.set('podświetlenie uszkodzenie')
    assert {s.key for s in strip.filtered}=={'lamp1_damage','lamp2_damage'}


def test_new_help_uses_frozen_renderer_examples(editor,monkeypatch):
    dialog,draft=editor
    from auto_annotation_tool.synthetic_plates import render
    def forbidden(*args,**kwargs):raise AssertionError('Help must not render')
    monkeypatch.setattr(render,'with_effects',forbidden)
    for key,label in (('lamp1_housing','Oprawa lampki'),('lamp1_dirt','Zabrudzenie klosza [%]'),
                      ('lamp2_damage','Uszkodzenie lampki [%]')):
        anchor=ui.hint(dialog.footer_frame,dialog.ui,'E02',title=label,
                       text=SCENE_GUIDE[scene.guide(key)],scene_key=key)
        anchor.grid(row=9,column=0);anchor.invoke();dialog.window.update()
        assert anchor.card.title()==label
        assert len([w for w in descendants(anchor.card.viewport) if isinstance(w,ttk.Label) and w.cget('image')])==2
        next(w for w in descendants(anchor.card) if isinstance(w,ttk.Button) and w.cget('text')=='Zamknij').invoke()
        anchor.destroy()
