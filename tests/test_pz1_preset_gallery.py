"""Read-only gallery, grouped ranges and the actual picker interaction contract."""
from copy import deepcopy
from dataclasses import replace
import queue
import random
import threading
import time

import numpy as np

from auto_annotation_tool.gui import z4_preset_gallery as gallery
from auto_annotation_tool.gui import z4_effects_ui as ui
from auto_annotation_tool.training.dataset_augmentation import _jitter_augmentation_profile
from auto_annotation_tool.training.plate_scene_profile import scene_record
from test_pz1_effect_delivery import editor,pump


def wait_for(window,condition,timeout=4):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        window.update()
        if condition():return
        time.sleep(.015)
    assert condition()


def opened(editor):
    dialog,draft=editor
    dialog.ui.style.configure('PanelStatusSuccess.TLabel',foreground='#287a36')
    dialog._choose_created_effects()
    table=dialog._effect_picker
    pump(table)
    entry=next(iter(table.rows.values()))
    entry.tool.invoke()
    wait_for(table.window,lambda:table.comparison.progress==1.)
    return dialog,draft,table,entry


def test_group_icons_match_editor_and_accent_survives_recycled_rows(editor):
    dialog,draft,table,entry=opened(editor)
    bar=table.deviation
    assert entry.tool.instate(['selected'])
    assert str(table.info.cget('text'))=='' and str(table.info.cget('image'))==''
    assert bar.context_rail.winfo_ismapped()
    assert bar.context_rail.cget('background')==bar.accent
    for group,image in bar.group_icons.items():
        tool=dialog.wind_button if group=='wind' else dialog._toolbox_buttons[group]
        assert tool.kind==ui.TOOLBOX_ICONS[group] and image.width()>0
    bar.select_parameter('air_rain' if entry.profile.air_rain else 'camera_snow')
    assert bar.active.modified and str(bar.active.name.cget('foreground'))==bar.accent
    bar.select_parameter('lens_flare')
    assert not bar.active.modified
    assert str(bar.active.name.cget('foreground'))==table.app.palette['fg']
    bar.active.set_delta(20)
    assert bar.active.limits==(0,20) and not bar.active.modified
    assert entry.profile.lens_flare==0
    bar.tabs['probability'].invoke()
    assert bar.active.spec.key=='lens_flare' and bar.active.delta==100
    bar.active.set_delta(30)
    assert entry.profile.lens_flare==0
    bar.tabs['deviation'].invoke()
    bar.query.set('kierunek')
    assert len({bar.category(s) for s in bar.filtered})>1
    assert len(bar.group_positions)>1
    bar.query.set('')
    bar.select_parameter('lens_flare')
    assert bar.active.delta==20 and not bar.active.modified
    bar.hide()
    wait_for(table.window,lambda:table.comparison.progress==0)
    assert not bar.context_rail.winfo_ismapped()
    assert not entry.tool.instate(['selected'])


def test_click_opens_sampled_gallery_without_changing_allocation_or_base(editor,monkeypatch):
    dialog,draft,table,entry=opened(editor)
    table.deviation.select_parameter('lens_flare')
    table.deviation.active.set_delta(20)
    calls=[]
    def render(path,profile,**options):
        seed=options['sample_seed']
        sampled=_jitter_augmentation_profile(profile,random.Random(seed))
        if options.get('max_pixels')==650_000:calls.append((path,seed,sampled.lens_flare))
        return True,'',dict(augmented_rgb=np.full((24,80,3),round(sampled.lens_flare)*10,dtype='uint8'),
                           sample_profile=scene_record(sampled))
    table.renderer=render
    monkeypatch.setattr(gallery,'submit_preview',lambda owner,job,name:job() or '')
    before=deepcopy(draft),scene_record(entry.profile),table._values(entry),entry.enabled.get()
    table.comparison.canvas.event_generate('<Button-1>',x=100,y=30)
    view=table.gallery
    assert view is not None
    wait_for(view.window,lambda:all(view.photos))
    assert view.columns==2 and view.wide_source
    first=list(calls)
    assert len(calls)==6 and tuple(c[1] for c in calls)==view.seeds
    assert all(0<=c[2]<=20 for c in calls) and len({c[2] for c in calls})>1
    assert all(c[0]==table.sample for c in calls)
    view.inspect(0)
    view.window.update()
    assert view.inspection.canvas.original_image is not None
    view.close(object())  # Escape from the zoom view returns to the gallery.
    assert view.inspection is None and not view.closed
    view.shuffle.invoke()
    wait_for(view.window,lambda:all(view.photos))
    assert len(calls)==12 and [x[1] for x in calls[6:]]!=[x[1] for x in first]
    view.done.invoke()
    assert table.gallery is None and table.window.grab_current() is table.window
    assert (draft,scene_record(entry.profile),table._values(entry),entry.enabled.get())==before


def test_gallery_closed_before_queued_job_does_not_render_or_mutate(editor,monkeypatch):
    dialog,draft,table,entry=opened(editor)
    jobs=[]
    monkeypatch.setattr(gallery,'submit_preview',lambda owner,job,name:jobs.append(job) and '')
    calls=[]
    table.renderer=lambda *args,**kwargs:calls.append(args)
    before=deepcopy(draft)
    table.open_gallery()
    view=table.gallery
    view.close()
    for job in jobs:job()
    assert not calls and view.cancel.is_set() and table.gallery is None
    assert draft==before


def test_rapid_rerolls_render_only_latest_series_with_picker_collapsed(editor,monkeypatch):
    dialog,draft,table,entry=opened(editor)
    entry.check.invoke()
    table.deviation.hide()
    wait_for(table.window,lambda:table.comparison.progress==0)
    assert table.gallery_entry() is entry
    queued=[];rendered=[]
    monkeypatch.setattr(gallery,'submit_preview',lambda owner,job,name:queued.append(job) and '')
    def render(path,profile,**options):
        if options.get('max_pixels')==650_000:rendered.append(options['sample_seed'])
        return True,'',dict(augmented_rgb=np.zeros((4,4,3),dtype='uint8'))
    table.renderer=render
    table.comparison.canvas.event_generate('<Button-1>',x=100,y=30)
    view=table.gallery
    for _ in range(3):view.reroll()
    latest=view.seeds
    assert len(queued)==1
    queued[0]()
    wait_for(view.window,lambda:len(queued)==2)
    assert not rendered
    queued[1]()
    wait_for(view.window,lambda:all(view.photos))
    assert tuple(rendered)==latest
    view.close()


def test_failed_samples_stay_in_gallery_and_cancellation_stops_remaining_jobs():
    results=queue.Queue();cancel=threading.Event();calls=[]
    def render(path,profile,**options):
        calls.append(options['sample_seed'])
        if len(calls)==1:raise ValueError('bad sample')
        cancel.set()
        return True,'',dict(augmented_rgb=np.zeros((4,4,3),dtype='uint8'))
    gallery.render_variants(render,'source',object(),(1,2,3),cancel,results,7)
    revision,index,payload=results.get_nowait()
    assert (revision,index)==(7,0) and payload['ok'] is False and payload['message']=='bad sample'
    assert results.get_nowait()==(7,None,None)
    assert calls==[1,2] and results.empty()
