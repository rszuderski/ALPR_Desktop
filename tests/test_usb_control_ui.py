"""Existing TV/Tk entrypoints on synthetic fixtures. Never maps onto the TV."""
import threading,time,json
from types import SimpleNamespace as NS
from pathlib import Path
import pytest
from test_final180_final_blockers import app_fixture,close_app,plan
from test_final180_desktop import material
from auto_annotation_tool.gui import final180_tv as tv
from auto_annotation_tool.gui.phone_connection import owner_for
from auto_annotation_tool.ranking import final180_reference as ref,station_geometry


@pytest.fixture(autouse=True)
def no_real_station_restore(monkeypatch):
    from auto_annotation_tool.ranking import sorter_bridge
    monkeypatch.setattr(sorter_bridge,'latest_project',lambda:None)


def pump(root,predicate,seconds=6):
    end=time.monotonic()+seconds
    while not predicate() and time.monotonic()<end:root.update();time.sleep(.01)
    assert predicate()


def test_icons_share_controller_and_advanced_is_explicit(tmp_path,monkeypatch):
    root,app,errors=app_fixture(tmp_path,monkeypatch);phone=owner_for(root)
    try:
        phone.last_probe=float('inf')  # State projection fixture; no device I/O.
        assert not hasattr(app,'phone_status') and phone.dialog is None
        assert app.phone_btn.winfo_manager()=='grid'
        connected=[];monkeypatch.setattr(phone,'connect_default',lambda:connected.append(True))
        app.phone_btn.invoke();assert connected==[True] and phone.dialog is None
        phone.controller.state.update(connected=True,phase='WAITING',message='USB bez klatki')
        pump(root,lambda:app.phone_btn.icon_state=='CONNECTED')
        phone.controller.result=({},b'fixture');phone.controller.state['phase']='READY'
        phone.controller.frame_seen=time.monotonic();phone.controller.frame_generation=phone.controller.generation
        pump(root,lambda:app.phone_btn.icon_state=='CURRENT_FRAME')
        assert app.phone_btn.cget('text')=='' and app.phone_btn.cget('image')
        phone.controller.clear();pump(root,lambda:app.phone_btn.icon_state=='CONNECTED')
        app.sync_phone_btn.invoke()
        assert app.start_btn.cget('text')=='Rozpocznij pokaz'
        from auto_annotation_tool.gui import mobile_import_preferences as prefs
        assert prefs.session().get('usb_preview','sync_experiment','')=='true'
        assert not errors
    finally:close_app(root,app)


@pytest.mark.parametrize('finalized',[False,True])
def test_tv_waits_for_ready_blocks_double_start_and_propagates_stop(tmp_path,monkeypatch,finalized):
    prepared=ref.freeze(material(tmp_path/'fixture'),tmp_path/'prepared',dwell_seconds=5)
    root,app,errors=app_fixture(tmp_path,monkeypatch);phone=owner_for(root)
    try:
        app.loaded(prepared);app.sync_phone.set(True)
        # Controlled fixture only. Real station_start_gate is tested separately.
        original=ref.load
        def bound(*args,**kwargs):
            result=list(original(*args,**kwargs));result[0].setdefault('configuration',{})['station_geometry']={'path':'HOST_ONLY'};return tuple(result)
        monkeypatch.setattr(ref,'load',bound)
        # Native PresentationRun requires the exact disk manifest, so give the fixture a binding once.
        manifest=json.loads((prepared/'manifest.json').read_text(encoding='utf-8'));manifest.setdefault('configuration',{})['station_geometry']={'path':'HOST_ONLY'}
        tv._atomic_write_json(prepared/'manifest.json',manifest)
        monkeypatch.setattr(station_geometry,'load',lambda _:dict(device_identity=dict(adb_serial='TEST'),actual_measurement=dict(camera={})))
        monkeypatch.setattr(app,'station_start_gate',lambda *_:None)
        monkeypatch.setattr(tv.monitor_dpi,'final_window_geometry',lambda *_:None)
        phone.controller.state['connected']=True;phone.controller.channel=NS(serial='TEST',interrupt=lambda:None,cancel=lambda:None,disconnect=lambda **_:dict(drained=True))
        pending=[];control=NS(stop_requested=threading.Event())
        control.request_stop=lambda **_:control.stop_requested.set()
        def start(*args,**kwargs):pending.append((args,kwargs));return control
        monkeypatch.setattr(phone,'start_experiment',start)
        app.begin_countdown();assert app.mode=='PREPARING' and len(pending)==1 and app.cache is None
        app.begin_countdown();assert len(pending)==1
        assert str(app.stop_btn.cget('state'))=='normal'
        assert app._phone_ready({}) and app.mode=='COUNTDOWN'
        app.start_btn.invoke();assert control.stop_requested.is_set() and app._phone_wait
        assert app.start_btn.cget('text')=='Kończę zapis na telefonie…' and str(app.start_btn.cget('state'))=='disabled'
        if finalized:
            app._phone_finished(dict(phase='FINALIZED',native=dict(finalized=True,recording_complete=True,running=False,finalizing=False)),None)
            assert app.mode=='STOPPED' and not app._phone_wait and app.material_actions_available()
            assert app.run.state['status']=='STOPPED' and 'Telefon potwierdził' in app.status.get()
        else:
            app._phone_finished(None,'TEST_ONLY missing STOP acknowledgement')
            assert app.mode=='ERROR' and 'niepotwierdzone' in app.status.get() and not app._phone_wait
            assert app.show_state.get()=='Zakończenie niepotwierdzone'
        assert not errors
    finally:app._phone_wait=False;app._phone_error=None;close_app(root,app)


def test_no_go_is_checked_before_usb_start(tmp_path,monkeypatch):
    prepared=ref.freeze(material(tmp_path/'fixture'),tmp_path/'prepared',dwell_seconds=5)
    root,app,errors=app_fixture(tmp_path,monkeypatch);phone=owner_for(root)
    try:
        app.loaded(prepared);app.sync_phone.set(True);app.research_mode=True
        monkeypatch.setattr(app,'station_start_gate',lambda *_:(_ for _ in ()).throw(ValueError('NO_GO recording')))
        monkeypatch.setattr(phone,'before_experiment',lambda *_:pytest.fail('NO_GO must precede phone operations'))
        monkeypatch.setattr(phone,'start_experiment',lambda *_:pytest.fail('NO_GO bypass'))
        app.begin_countdown();assert app.run is None and 'nie można rozpocząć eksperymentu' in app.status.get()
    finally:close_app(root,app)


def test_final_exposure_waits_for_native_finalization_without_rewriting_pc_history(tmp_path,monkeypatch):
    prepared,manifest=plan(tmp_path,1)
    root,app,errors=app_fixture(tmp_path,monkeypatch)
    try:
        app.loaded(prepared)
        clock=NS(value=1000);app.run=tv.PresentationRun(prepared,manifest,clock=lambda:clock.value)
        app.run.present(0,{},lambda:None);clock.value=app.run.deadline
        app.mode='RUNNING';app.cache=NS(close=lambda:None);app._phone_wait=True
        stop=threading.Event();app._phone_control=NS(stop_requested=stop,request_stop=lambda **_:stop.set())
        monkeypatch.setattr(app,'draw',lambda *_:None)
        app._tick()
        assert stop.is_set() and app.mode=='PREPARING' and app.run.status=='COMPLETED'
        assert 'Czekam' in app.status.get()
        original=(app.run.directory/'run.json').read_bytes()
        app._phone_finished({'phase':'FINALIZED'},None)
        assert app.mode=='COMPLETED' and 'Telefon potwierdził' in app.status.get()
        assert (app.run.directory/'run.json').read_bytes()==original
    finally:app._phone_wait=False;close_app(root,app)


def test_desktop_close_waits_for_phone_without_a_new_dialog(monkeypatch):
    from test_integrated_tool_shutdown import host
    from auto_annotation_tool.gui import app_shutdown as shutdown
    from auto_annotation_tool.ranking import sorter_bridge
    from unittest.mock import Mock
    callbacks=[];presenter=NS(closed=False,_phone_wait=True,_close=Mock(return_value=False))
    phone=NS(shutdown=Mock(return_value=True),finish_shutdown=Mock())
    root=NS(_alpr_final_presentation=presenter,_alpr_phone_connection=phone,after=lambda _,f:callbacks.append(f))
    app=host(root);finished=Mock()
    monkeypatch.setattr(shutdown,'_finish_closing',finished)
    monkeypatch.setattr(sorter_bridge,'request_close',lambda:True)
    monkeypatch.setattr(shutdown.messagebox,'showerror',lambda *_a,**_k:pytest.fail('No error dialog for normal finalization wait'))
    shutdown._on_closing(app)
    assert callbacks and not phone.shutdown.called and not finished.called
    presenter.closed=True;presenter._phone_wait=False;callbacks.pop()()
    assert phone.shutdown.called and phone.finish_shutdown.called and finished.called
