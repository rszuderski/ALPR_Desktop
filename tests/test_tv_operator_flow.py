"""Bounded regression of the universal viewer; physical acceptance is separate."""
import io
import time
from copy import deepcopy
from types import SimpleNamespace as NS
import pytest
from PIL import Image
from auto_annotation_tool.ranking import usb_preview as usb, presentation_profile as pixels, photo_material as material
from auto_annotation_tool.ranking import final180_markers as markers, final180_reference as reference, sorter_bridge
from test_usb_preview import fixture_profile,raw_image
from test_photo_material_workflow import selected
from test_final180_final_blockers import app_fixture,close_app


def pump(root,predicate,timeout=20):
    deadline=time.monotonic()+timeout
    while not predicate() and time.monotonic()<deadline:root.update();time.sleep(.01)
    root.update();assert predicate()


def test_raw_camera_preview_without_calibration_keeps_qr_identity():
    scene=usb.presentation_scene(raw_image(),markers.layout_f3(1920,1080))
    profile=fixture_profile();actual=pixels.camera_preview(scene['board'],profile['actual_measurement']['H_TV_to_camera'],(1080,1440))
    metadata=dict(source_geometry=profile['actual_measurement']['camera'])
    result=usb.qualify_frame(actual,metadata,scene,'ANY_AUTHORIZED_PHONE')
    assert result['ok'] and result['station_verified'] is None
    other=usb.presentation_scene(raw_image(),markers.layout_f3(1920,1080))
    assert not usb.qualify_frame(actual,metadata,other,'ANY_AUTHORIZED_PHONE')['ok']


def test_ordinary_display_of_incomplete_study_never_freezes_or_qualifies_it(selected,tmp_path):
    selected.data['presentation']['study']='FINAL500'
    before=selected.default_output.read_bytes() if selected.default_output.exists() else None
    with pytest.raises(ValueError,match='FINAL500'):material.prepare_presentation(selected,screen=(1920,1080),dwell_seconds=5)
    prepared,_=material.prepare_presentation(selected,screen=(1920,1080),dwell_seconds=5,ordinary=True)
    manifest,_,_=reference.load(prepared,strict_reference=False)
    assert not manifest.get('study_freeze')
    assert manifest['presentation_scope']=='ORDINARY_DISPLAY_NOT_RESEARCH_QUALIFIED'
    assert len(manifest['exposures'])==3
    assert (selected.default_output.read_bytes() if selected.default_output.exists() else None)==before


@pytest.fixture
def gui(selected,tmp_path,monkeypatch):
    monkeypatch.setattr(sorter_bridge,'project_station',lambda *a,**k:None)
    root,app,errors=app_fixture(tmp_path,monkeypatch)
    # Actual Tk images/controllers; the external display surface stays hidden.
    monkeypatch.setattr(app,'show_usb_preview',app.show_usb_preview)
    from auto_annotation_tool.gui import final180_tv as tv
    monkeypatch.setattr(tv.monitor_dpi,'final_window_geometry',lambda *a,**k:{'host_only':True})
    app.window.deiconify();app.use_material(selected)
    pump(root,lambda:app._photo_scene is not None and app.material_preview.tv_image is not None)
    yield root,app,errors
    close_app(root,app)


def test_single_workspace_full_rasters_and_offline_show(gui):
    root,app,errors=gui
    assert app.workspace_tabs.cget('style')=='Focus.Station.TNotebook'
    assert not app.phone_panel.winfo_ismapped()
    assert app.material_preview.canvas.original_image.size==app.material_preview.image.size
    app.material_preview.view_mode.set('TV');app.material_preview.paint()
    assert app.material_preview.canvas.original_image.size==(1920,1080)
    app.material_preview.view_mode.set('Fotografia');app.material_preview.paint()
    assert not app.calibration_active and not getattr(app,'station_window',None)
    app.station_start_gate=lambda *a:(_ for _ in ()).throw(AssertionError('Ordinary show used research gate'))
    app.begin_countdown();pump(root,lambda:app.mode=='RUNNING')
    assert app.manifest['countdown_seconds']==0
    assert not any(e.get('reason')=='COUNTDOWN' for e in app.run.events)
    assert app.start_btn.cget('text')=='Zatrzymaj pokaz' and app.start_btn.winfo_ismapped()
    assert not app.stop_btn.winfo_ismapped() and not app.new_show_btn.winfo_ismapped()
    assert app.material_preview.view_mode.get()=='TV'
    assert app.run.state['presentation_purpose']=='ORDINARY_DISPLAY'
    assert app.run.state['research_qualification']=='NOT_CLAIMED'
    app.start_btn.invoke();assert app.mode=='STOPPED'
    assert app.material_preview.view_mode.get()=='Fotografia'
    pump(root,lambda:app.display_state=='PHOTO_PREVIEW')
    assert app.start_btn.cget('text')=='Rozpocznij pokaz' and app.material_actions_available()
    assert sum(e['event']=='PHOTO_VIEW_UPDATED' for e in app.run.events)==1
    assert app.run.state['status']=='STOPPED'
    assert not errors


def test_navigation_replaces_tv_identity_without_phone_or_gt(gui):
    root,app,errors=gui
    before=app._photo_scene['source_sha256'];app.material_preview.move(1)
    pump(root,lambda:app._photo_scene is not None and app._photo_scene['source_sha256']!=before)
    assert app.display_state=='PHOTO_PREVIEW'
    assert app._display_scene['source_sha256']==app._photo_scene['source_sha256']
    assert app.material_preview.tv_image.tobytes()==app._display_scene['board'].tobytes()
    assert not app.source_material.default_output.exists()
    assert not errors


def test_safe_calibration_exit_restores_photo_only_after_release(gui):
    root,app,errors=gui
    selected=app._display_scene;callbacks=[]
    app._presentation_before_calibration=selected;app.calibration_active=True;app.display_state='CALIBRATION'
    app.station_window=NS(close=lambda callback:callbacks.append(callback))
    app.leave_calibration()
    assert app.calibration_active and len(callbacks)==1
    app.station_window=None;callbacks[0]()
    assert not app.calibration_active and app.display_state=='PHOTO_PREVIEW'
    assert app._display_scene['source_sha256']==selected['source_sha256']
    assert not errors


def test_new_pending_revision_restores_display_identity_without_approving_it(tmp_path,monkeypatch):
    from auto_annotation_tool.ranking import station_geometry
    pending=dict(status='AWAITING_VERIFICATION',sha256='b'*64,revision=13)
    monkeypatch.setattr(sorter_bridge,'project_station',lambda *a,**k:dict(path='HOST_ONLY',sha256='a'*64,revision=5))
    monkeypatch.setattr(station_geometry,'bound_profile',lambda _:(_ for _ in ()).throw(ValueError('old project binding')))
    monkeypatch.setattr(station_geometry,'load',lambda _:deepcopy(pending))
    monkeypatch.setattr(station_geometry,'select_monitor',lambda profile,monitors:monitors[0])
    root,app,errors=app_fixture(tmp_path,monkeypatch)
    try:
        assert app._current_monitor()['name']=='HOST_ONLY'
        assert app._station_profile==pending and not app.calibration_active
        assert not app._station_problem and not errors
    finally:close_app(root,app)


@pytest.mark.parametrize('existing',[False,True])
def test_explicit_open_restores_first_or_reused_window_but_poll_does_not(gui,monkeypatch,existing):
    from auto_annotation_tool.gui import final180_tv as tv
    root,app,errors=gui
    app.window.state('zoomed');root.update()
    app.workspace_placement.state='zoomed'
    app.window.iconify();root.update()
    assert app.window.state()=='iconic'
    created=[]
    monkeypatch.setattr(tv,'accepted_arguments',lambda:[])
    monkeypatch.setattr(tv,'main',lambda *a,**k:created.append(True) or app)
    if existing:root._alpr_final_presentation=app
    else:root._alpr_final_presentation=None
    assert tv.open_from_desktop(root) is app
    root.update()
    assert app.window.state()=='zoomed' and app.window.winfo_viewable()
    assert len(created)==(0 if existing else 1)
    app.window.iconify();root.update()
    # Idle USB/UI refresh must not undo the operator's next minimization.
    deadline=time.monotonic()+.7
    while time.monotonic()<deadline:root.update();time.sleep(.01)
    assert app.window.state()=='iconic' and not errors


def test_background_tv_owner_stays_hidden_until_operator_opens_it(gui,monkeypatch):
    from auto_annotation_tool.gui import final180_tv as tv
    root,app,errors=gui
    monkeypatch.setattr(tv,'accepted_arguments',lambda:[])
    monkeypatch.setattr(tv,'main',lambda *a,**k:app)
    root._alpr_final_presentation=None
    assert tv.open_from_desktop(root,activate=False) is app
    root.update();assert app.window.state()=='withdrawn'
    tv.open_from_desktop(root);root.update()
    assert app.window.state() in ('normal','zoomed') and app.window.winfo_viewable()
    app.window.iconify();root.update()
    tv.open_from_desktop(root,activate=False);root.update()
    assert app.window.state()=='iconic' and not errors


def test_stop_cancels_pending_preparation_even_with_photo_on_tv(gui,monkeypatch):
    import threading
    from auto_annotation_tool.gui import photo_material_ui
    root,app,errors=gui
    started=threading.Event();release=threading.Event()
    def pending(*a,**k):started.set();assert release.wait(5);raise ValueError('cancelled private preparation')
    monkeypatch.setattr(photo_material_ui.model,'prepare_presentation',pending)
    assert app.usb_preview is not None
    try:
        app.start_btn.invoke();pump(root,started.is_set)
        assert app.mode=='PREPARING' and app.start_btn.cget('text')=='Zatrzymaj pokaz'
        app.start_btn.invoke();release.set()
        pump(root,lambda:all(f.done() for f in app._background_futures))
        deadline=time.monotonic()+.2
        while time.monotonic()<deadline:root.update();time.sleep(.01)
        assert app.mode not in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION')
        assert app.run is None and not errors
    finally:release.set()


@pytest.mark.parametrize('surface',['operator','tv'])
def test_escape_cancels_research_countdown_without_changing_protocol(gui,monkeypatch,surface):
    from auto_annotation_tool.gui import final180_tv as tv
    root,app,errors=gui
    prepared,_=material.prepare_presentation(app.source_material,screen=(1920,1080),dwell_seconds=5)
    parent_bytes=(prepared/'manifest.json').read_bytes()
    app.loaded(prepared);app.research_mode=True
    monkeypatch.setattr(app,'station_start_gate',lambda *_:None)
    app.begin_countdown();pump(root,lambda:app.mode=='COUNTDOWN')
    assert app.manifest['countdown_seconds']==5 and app.manifest['transition_seconds']==.5
    assert app.start_btn.cget('text')=='Zatrzymaj pokaz'
    window=app.window if surface=='operator' else app.viewer
    window.deiconify();window.focus_force();root.update()
    window.event_generate('<Escape>');root.update()
    assert app.run.status=='STOPPED' and app.display_state!='SHOW'
    pump(root,lambda:app.display_state=='PHOTO_PREVIEW')
    assert app.material_actions_available() and not app.research_mode
    assert not any(e['event']=='PHOTO_VIEW_UPDATED' for e in app.run.events)
    assert (prepared/'manifest.json').read_bytes()==parent_bytes and not errors


def test_ordinary_start_versions_saved_countdown_plan_and_preserves_original(gui):
    root,app,errors=gui
    prepared,_=material.prepare_presentation(app.source_material,screen=(1920,1080),dwell_seconds=5)
    original=(prepared/'manifest.json').read_bytes()
    app.loaded(prepared);app.primary_action();pump(root,lambda:app.mode=='RUNNING')
    assert app.prepared!=prepared and (prepared/'manifest.json').read_bytes()==original
    assert app.manifest['countdown_seconds']==0 and app.manifest['parent_plan']['previous_countdown_seconds']==5
    assert app.manifest['transition_seconds']==.5
    assert not any(e.get('reason')=='COUNTDOWN' for e in app.run.events)
    assert app.run.events[-1]['event']=='PHOTO_VIEW_UPDATED'
    assert 'postęp' in app.clock.get() and not errors
    app.primary_action();assert app.run.status=='STOPPED'


def test_cancelled_phone_preview_drain_never_starts_show_later(gui,monkeypatch):
    from auto_annotation_tool.gui.phone_connection import owner_for
    root,app,errors=gui;phone=owner_for(root);callbacks=[]
    app.sync_phone.set(True)  # Only an actual phone analysis drains images now.
    phone.last_probe=float('inf');phone.controller.state['connected']=True
    phone.controller.channel=NS(serial='HOST_ONLY',interrupt=lambda:None,cancel=lambda:None,disconnect=lambda **_:dict(drained=True))
    def draining(callback,*a,**k):phone.busy=True;callbacks.append(callback);return True
    monkeypatch.setattr(phone,'before_experiment',draining)
    try:
        app.primary_action();pump(root,lambda:bool(callbacks))
        assert app.mode=='PREPARING' and app.run is None
        app.primary_action();phone.busy=False;callbacks[0]();root.update()
        assert app.run is None and app.mode not in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION') and not errors
    finally:phone.busy=False
