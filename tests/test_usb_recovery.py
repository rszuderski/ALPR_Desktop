"""Scoped disconnect/recovery contracts; fixtures never contact a real phone."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import hashlib,json,time,xml.etree.ElementTree as ET
import pytest
from auto_annotation_tool.ranking import usb_preview as pv,usb_indicator as icons
from auto_annotation_tool.ranking.usb_phone import PhoneChannel,PhoneError
from auto_annotation_tool.ranking.usb_experiment import ExperimentControl
from auto_annotation_tool.gui.phone_connection import PhoneConnection
from test_station_window_ux import window,isolated

@pytest.fixture
def c():
    value=pv.PreviewController(lambda *_:None,lambda:None)
    yield value
    value.close()

def channel():
    return NS(serial='HOST',connection_id='ONE',active_http=None,interrupt=Mock(),remove_forward=Mock(),
        disconnect=Mock(return_value={'drained':True}),cancel=Mock(),request_json=Mock())

@pytest.mark.parametrize('usb,icon',[('absent','unplug'),('unauthorized','shield-alert')])
def test_presence_invalidates_controlled_transfer_without_remote_stop(c,monkeypatch,usb,icon):
    native=channel();native.active_http=object();c.channel=native;c.state.update(connected=True,controlled=True)
    c.result=({'frame_id':'old'},b'png');c.frame_seen=time.monotonic()
    adb=NS(devices=Mock(return_value=[] if usb=='absent' else [dict(serial='HOST',state=usb)]))
    monkeypatch.setattr(pv,'Adb',lambda _:adb);before=c.connection_epoch
    assert c.poll_health('host','HOST')=='WAIT'
    assert not c.snapshot()['connected'] and c.snapshot()['icon_name']==icon and c.connection_epoch>before
    assert c.result is None and not c.connection_valid(before)
    native.interrupt.assert_called_once();native.disconnect.assert_not_called();native.request_json.assert_not_called()
    assert not c.recording_uncertain  # Calibration lease was not a research run.

def test_present_phone_is_not_a_healthy_application(c,monkeypatch):
    native=channel();native.request_json.side_effect=PhoneError('no application reply')
    c.channel=native;c.state['connected']=True
    monkeypatch.setattr(pv,'Adb',lambda _:NS(devices=lambda:[dict(serial='HOST',state='device')]))
    assert c.poll_health('host','HOST')=='WAIT'
    state=c.snapshot();assert state['health']['usb_state']=='device' and state['icon_name']=='usb'
    assert not state['connected'];native.disconnect.assert_not_called()

def test_native_analysis_reuses_existing_replies_and_loss_does_not_finalize(c,monkeypatch):
    native=channel();c.channel=native;c.state.update(connected=True,phase='RUNNING')
    c.observe_native(dict(running=True,pending_start=False,finalizing=False,native_session_id='original'))
    adb=NS(devices=Mock(return_value=[dict(serial='HOST',state='device')]))
    monkeypatch.setattr(pv,'Adb',lambda _:adb)
    assert c.poll_health('host','HOST')=='WAIT';native.request_json.assert_not_called()
    assert c.snapshot()['icon_name']=='scan-line'
    adb.devices.return_value=[];c.poll_health('host','HOST')
    assert c.recording_uncertain and c.native_observed['native_session_id']=='original'
    with pytest.raises(PhoneError,match='Zakończenie poprzedniej'):ExperimentControl(c,'HOST_TEST').start()
    native.request_json.assert_not_called()

def test_heartbeat_verifies_ui_thread_and_camera_not_just_socket(c,monkeypatch):
    native=channel();c.channel=native;c.state.update(connected=True)
    def reply(path,body,**_):
        if path=='/v1/camera/status':return dict(camera_ready=False,camera_reason='NO_FRESH_CAMERA_FRAME')
        return dict(body,protocol='alpr.usb_experiment.v1',acknowledged=True,phase='PREFLIGHT',
            native=dict(running=False,pending_start=False,finalizing=False,finalized=True))
    native.request_json.side_effect=reply
    monkeypatch.setattr(pv,'Adb',lambda _:NS(devices=lambda:[dict(serial='HOST',state='device')]))
    assert c.poll_health('host','HOST')=='OK' and c.snapshot()['icon_name']=='smartphone'
    assert c.snapshot()['camera_state']=='WAITING_FOR_FRAME' and c.snapshot()['camera_available']
    assert [v.args[0] for v in native.request_json.call_args_list]==['/v1/camera/status','/v1/experiment/preflight']

def test_recovery_attaches_existing_server_without_enabling_images():
    adb=NS(devices=lambda:[dict(serial='HOST',state='device',model='Phone')],
        endpoint=Mock(return_value=dict(active=True,port=123,token='a'*64,connection_id='live')),
        activate_preview=Mock(),run=Mock(return_value='456'))
    ch=PhoneChannel(adb,'HOST');ch.request_json=Mock(return_value=dict(active=True,protocol='alpr.usb_preview.v1',connection_id='live'))
    ch.connect(activate=False);adb.activate_preview.assert_not_called()
    assert ch.port==456
    adb.endpoint.return_value={'active':False}
    with pytest.raises(PhoneError,match='Stan zapisu'):ch.connect(activate=False)
    adb.activate_preview.assert_not_called()

def test_recovery_never_restarts_a_busy_or_uncertain_native_run(c,monkeypatch):
    owner=PhoneConnection.__new__(PhoneConnection);owner.controller=c
    owner.closing=owner.stopped=owner.busy=owner.recover_pending=False;owner.auto_reconnect=True;owner.reconnect_after=0
    owner.station_serial='HOST';owner.serial='HOST';owner.adb_path='host';owner.root=NS()
    owner.post=lambda fn:fn();owner._background=lambda work,done:done(work());owner.restore_station_camera=Mock()
    c.recording_uncertain=True;c.native_observed={'running':True}
    def connect(*args,**kw):
        assert kw==dict(activate=False);c.channel=channel();c.state['connected']=True
    monkeypatch.setattr(c,'connect',connect)
    monkeypatch.setattr('auto_annotation_tool.gui.phone_connection.find_adb',lambda _: 'host')
    with patch.object(ExperimentControl,'command',return_value={'native':{'running':True,'finalizing':False}}):
        owner._recover_connection()
    assert c.blocked and c.recording_uncertain;owner.restore_station_camera.assert_not_called()

def test_reconnected_native_status_must_match_owned_session_before_stop(c):
    old=channel();new=channel();c.channel=old
    control=ExperimentControl(c,'HOST_OWNER');control.started=True;control.native_id='owned'
    c.channel=new
    def reply(path,body,**_):
        return dict(body,protocol='alpr.usb_experiment.v1',acknowledged=True,phase='STOPPING',
            native_session_id='foreign',native={'running':True})
    new.request_json.side_effect=reply
    with pytest.raises(PhoneError,match='zmienił sesję'):control.command('stop')
    assert [v.args[0] for v in new.request_json.call_args_list]==['/v1/experiment/status']
    assert control.channel is old and control.native_id=='owned'
    new.request_json.reset_mock()
    def matching(path,body,**_):
        return dict(reply(path,body),native_session_id='owned',native={'finalizing':True,'native_session_id':'owned'})
    new.request_json.side_effect=matching;control.command('stop')
    assert control.channel is new
    assert [v.args[0] for v in new.request_json.call_args_list]==['/v1/experiment/status','/v1/experiment/stop']
    assert not any(v.args[0].endswith('/start') for v in new.request_json.call_args_list)

def test_old_analysis_observation_is_not_presented_as_current_after_reconnection(c):
    c.channel=channel();c.state['connected']=True;c.observe_native({'running':True,'pending_start':False,'finalizing':False})
    assert c.snapshot()['icon_name']=='scan-line'
    c.transport_lost('absent','Telefon odłączony.');c.channel=channel();c.state.update(connected=True,phase='IDLE')
    c.health.update(usb_state='device',application='responsive',camera_ready=True);c.connection_epoch+=1
    assert not c.snapshot()['native_current'] and c.snapshot()['icon_name']=='smartphone'
    assert c.snapshot()['recording_uncertain']

def test_native_start_freshness_is_separate_from_working_full_frame_preview(c):
    c.channel=channel();c.state['connected']=True
    c.observe_frame(dict(connection_id='ONE'))
    c.health.update(camera_ready=False,camera_reason='NO_FRESH_CAMERA_FRAME')
    state=c.snapshot()
    assert state['health']['camera_ready'] is False and state['camera_available'] is True
    assert state['icon_name']=='camera'
    c.frame_seen-=11
    assert c.snapshot()['icon_name']=='smartphone' and c.snapshot()['camera_available']
    assert c.snapshot()['frame_state']=='STALE' and not c.snapshot()['frame_current']
    c.frame_seen=time.monotonic();c.health['camera_reason']='CAMERA_UNAVAILABLE'
    assert c.snapshot()['icon_name']=='triangle-alert'


def test_idle_camera_readiness_fluctuations_do_not_become_connection_faults(c):
    c.channel=channel();c.state.update(connected=True,phase='IDLE')
    c.health.update(usb_state='device',application='responsive')
    observed=[]
    for ready in (True,False,False,True,False,False,False,True,True,False,False,True):
        c.health.update(camera_ready=ready,camera_reason='' if ready else 'NO_FRESH_CAMERA_FRAME · Czekam na świeżą klatkę')
        state=c.snapshot();observed.append(state['icon_state'])
        assert state['health']['camera_ready'] is ready
        assert state['camera_available'] and not state['request_active'] and state['frame_state']=='NONE'
        assert 'kalibr' not in state['message'].lower()
    assert set(observed)=={'CONNECTED'}


def test_new_source_invalidates_previous_current_frame_and_idle_is_not_fetching(c):
    c.channel=channel();c.state.update(connected=True,phase='READY')
    client=c.register_client();c.clear(client,1)
    c.observe_frame(dict(connection_id='ONE'));c.result=({'frame_id':'A'},b'A')
    assert c.snapshot()['frame_current']
    c.clear(client,2);state=c.snapshot()
    assert not state['frame_current'] and not state['frame_ready']
    assert state['frame_state']=='SUPERSEDED' and not state['request_active']
    assert state['icon_state']=='CONNECTED' and 'bieżącej fotografii' in state['message']
    with c.condition:
        c.working_generation=c.generation;fetching=c.snapshot()
    assert fetching['request_active'] and fetching['icon_state']=='WAITING_FRAME'
    with c.condition:c.working_generation=None


def test_calibration_status_is_not_camera_status_but_research_gate_stays_strict(c):
    c.channel=channel();c.state.update(connected=True,phase='STATION_NOT_READY',message='Kalibracja wymaga sprawdzenia.')
    c.health.update(usb_state='device',application='responsive',camera_ready=True)
    c.station_verified=False;c.station_reason='Profil zmieniony.'
    state=c.snapshot()
    assert state['camera_available'] and state['icon_state']=='CONNECTED'
    assert 'kalibr' not in state['message'].lower() and state['station_verified'] is False
    with pytest.raises(pv.station.StationNotReady):c.stop_for_experiment()


def test_corrupt_frame_is_a_transfer_failure_not_a_camera_lifecycle_failure(c):
    c.channel=channel();c.state.update(connected=True,phase='ERROR',frame_error='Niezgodny SHA wartości pikseli RGB.')
    c.health.update(usb_state='device',application='responsive',camera_ready=True)
    state=c.snapshot()
    assert state['icon_state']=='FRAME_ERROR' and state['camera_available']
    assert 'SHA' in state['message'] and 'kalibr' not in state['message'].lower()

def test_busy_camera_operation_checks_usb_without_competing_ui_heartbeat(c,monkeypatch):
    native=channel();native.last_ui_response=time.monotonic();c.channel=native;c.state['connected']=True
    adb=NS(devices=Mock(return_value=[dict(serial='HOST',state='device')]))
    monkeypatch.setattr(pv,'Adb',lambda _:adb)
    assert c.poll_health('host','HOST',heartbeat=False)=='WAIT';adb.devices.assert_called_once()
    native.request_json.assert_not_called()
    adb.devices.return_value=[]
    c.poll_health('host','HOST',heartbeat=False)
    assert not c.snapshot()['connected'];native.interrupt.assert_called_once()

def test_stalled_busy_operation_cannot_suppress_application_health_check(c,monkeypatch):
    native=channel();native.last_ui_response=time.monotonic()-20;native.request_json.side_effect=PhoneError('UI not responding')
    c.channel=native;c.state['connected']=True
    monkeypatch.setattr(pv,'Adb',lambda _:NS(devices=lambda:[dict(serial='HOST',state='device')]))
    c.poll_health('host','HOST',heartbeat=False)
    assert not c.snapshot()['connected'] and c.snapshot()['icon_name']=='usb'
    native.request_json.assert_called_once()

def test_missing_native_activity_is_unknown_not_idle_or_finalized(c):
    from auto_annotation_tool.ranking.usb_experiment import native_idle
    from auto_annotation_tool.gui.phone_connection import require_session_finalized
    assert not native_idle({}) and not native_idle({'running':False,'pending_start':False})
    c.observe_native({'running':True,'pending_start':False,'finalizing':False})
    c.observe_native({})
    assert not c.snapshot()['native_current'] and c.native_observed['running'] is True
    control=NS(started=True,phase='STOPPING',native_id='original',command=lambda _:dict(native={'finalized':True}))
    with pytest.raises(PhoneError):require_session_finalized(control)

def test_local_assets_are_pinned_original_svg_and_shared_with_sorter():
    from PIL import Image
    info=json.loads((icons.ASSETS/'SOURCES.json').read_bytes())
    assert info['commit']=='f12b0de177fbc2a6795e99be065887e72b237123' and len(info['icons'])==9
    assert hashlib.sha256((icons.ASSETS/'LICENSE').read_bytes()).hexdigest()==info['license_sha256']
    for row in info['icons']:
        source=icons.ASSETS/'svg'/(row['name']+'.svg');node=ET.fromstring(source.read_bytes())
        assert node.attrib['stroke-width']=='2' and node.attrib['viewBox']=='0 0 24 24'
        assert hashlib.sha256(source.read_bytes()).hexdigest()==row['svg_sha256']
        for size in icons.SIZES:
            png=icons.ASSETS/f'png{size}'/(row['name']+'.png')
            assert hashlib.sha256(png.read_bytes()).hexdigest()==row['png_sha256'][str(size)]
            with Image.open(png) as im:assert im.mode=='RGBA' and im.size==(size,size) and im.getextrema()[3][0]==0
    sorter=Path(__file__).resolve().parents[2]/'menadzer_obrazow/alpr_eval_sorter/assets/lucide_usb'
    if sorter.exists():
        for p in icons.ASSETS.rglob('*'):
            if p.is_file():assert p.read_bytes()==(sorter/p.relative_to(icons.ASSETS)).read_bytes()

def test_fixed_button_bounds_for_all_icons_and_four_windows_scales(monkeypatch):
    import tkinter as tk
    root=tk.Tk();root.withdraw();owner=PhoneConnection.__new__(PhoneConnection);owner.root=root;owner.icon_images={}
    bar=tk.Frame(root);bar.pack();button=tk.Button(bar,text='');button.pack(side='left');neighbour=tk.Button(bar,text='Next');neighbour.pack(side='left')
    try:
        for scale,size in [(1,24),(1.25,30),(1.5,36),(2,48)]:
            monkeypatch.setattr(button,'winfo_fpixels',lambda _,factor=scale:96*factor)
            bounds=[]
            for name in icons.ICONS:
                state=dict(icon_state=name,icon_pngs={str(n):icons.pictogram(name,size=n) for n in icons.SIZES})
                owner._paint_icon(button,state);root.update_idletasks()
                bounds.append((button.winfo_reqwidth(),button.winfo_reqheight(),neighbour.winfo_x()))
                assert button.cget('text')=='' and int(button.cget('width'))==size+8
            assert len(set(bounds))==1
    finally:root.destroy()

def test_disconnect_cancels_pending_acceptance_keeps_auto_and_last_pixels(window,monkeypatch,tmp_path):
    import threading
    from test_geometry_operator_panel import prepare
    from test_calibration_workflow_finish import pump
    root,app,station,p,_=prepare(window,monkeypatch,tmp_path)
    app.calibration_active=True  # Explicit calibration; generic preview never reopens it.
    c=p.owner.controller;c.channel=channel();c.state['connected']=True
    image=p.preview.original_image;p.auto_refresh.set(True);p.pending_acceptance={'action_id':'old-click'}
    gate=threading.Event();saved=Mock();failed=Mock()
    p.run(lambda:gate.wait(2),saved,on_error=failed)
    try:
        c.transport_lost('absent','Telefon odłączony. Podłącz przewód USB.')
        p.connection_changed(c.snapshot());root.update()
        assert p.auto_refresh.get() and p.pending_acceptance is None and not p.preview_ready
        assert p.preview.original_image is image and 'nieaktualny' in p.age_text.get()
        assert station.accept_button.instate(['disabled']) and station.board_button.instate(['disabled'])
        gate.set();pump(root,lambda:not p.busy)
        saved.assert_not_called();failed.assert_called_once()
        c.channel=channel();c.state['connected']=True;c.connection_epoch+=1
        with patch.object(p,'start') as start:p.resume_connection();start.assert_called_once()
        assert p.auto_refresh.get() and not p.connection_problem and p.last is None
    finally:gate.set();p.active=False;p.pending_acceptance=None
