"""Focused host checks. Synthetic monitors are not physical station acceptance."""
from copy import deepcopy
from types import SimpleNamespace as NS
import hashlib,io,time
from unittest.mock import Mock
import pytest
from PIL import Image
from auto_annotation_tool.ranking import station_geometry as station,usb_phone,usb_preview,usb_indicator


def monitors():
    return [dict(name='DISPLAY1',w=1920,h=1080,primary=True,signal_size=[1920,1080],dpi=dict(scale_percent=125),
                 display_path=dict(device_path='PANEL',rotation=1),verified=True),
            dict(name='DISPLAY4',w=1920,h=1080,primary=False,signal_size=[1920,1080],dpi=dict(scale_percent=100),
                 display_path=dict(device_path='LG_DEVICE_ID',rotation=1),verified=True)]


def test_profile_identity_survives_reorder_but_missing_tv_or_changed_dpi_fails_closed():
    items=monitors();profile=dict(status='VERIFIED',tv=dict(monitor=station.monitor_identity(items[1])))
    reordered=list(reversed(deepcopy(items)));reordered[0]['name']='DISPLAY9'
    assert station.select_monitor(profile,reordered)['name']=='DISPLAY9'
    with pytest.raises(station.StationNotReady):station.select_monitor(profile,items[:1])
    items[1]['dpi']['scale_percent']=125
    with pytest.raises(station.StationNotReady,match='dpi'):station.select_monitor(profile,items)


def test_bootstrap_uses_native_adb_activation_only_after_consent(monkeypatch):
    monkeypatch.setattr(usb_phone.uuid,'uuid4',lambda:NS(hex='request_one'))
    adb=usb_phone.Adb.__new__(usb_phone.Adb);calls=[]
    state=dict(active=False,remote_preview_protocol='alpr.usb_remote_preview.v1',remote_preview_allowed=False,device_locked=False)
    adb.endpoint=lambda *_,**__:deepcopy(state)
    def run(*args,**kwargs):
        calls.append(args)
        if 'content' in args:state.update(remote_request_id='request_one',remote_request_state='WAITING_FOR_APP')
        if 'am' in args:state.update(remote_request_state='ACTIVE',active=True,preview_enabled=True)
        return ''
    adb.run=run
    with pytest.raises(usb_phone.PhoneUnavailable,match='Jednorazowo'):adb.activate_preview('TEST')
    assert calls==[]
    state.update(remote_preview_allowed=True,device_locked=True)
    with pytest.raises(usb_phone.PhoneUnavailable,match='zablokowany'):adb.activate_preview('TEST')
    assert calls==[]
    state['device_locked']=False;result=adb.activate_preview('TEST')
    assert result['active'] and any('preview_enable' in c for c in calls) and any('am' in c for c in calls)
    assert not any('experiment' in str(c) or 'keyevent' in str(c) or 'grant' in c for c in calls)


def test_station_error_is_not_a_transmission_failure(monkeypatch):
    scene=dict(profile=dict(station_id='s',sha256='a'*64),source_sha256=hashlib.sha256(b'a').hexdigest(),run_id='s')
    monkeypatch.setattr(usb_preview,'technical_scene',lambda *_:scene)
    channel=NS(cancel=lambda:None,interrupt=lambda:None,disconnect=lambda **_:dict(drained=True),frame=Mock())
    draw=Mock(side_effect=station.StationNotReady('TV missing'))
    controller=usb_preview.PreviewController(draw,lambda:None)
    try:
        client=controller.register_client();controller.channel=channel;controller.state['connected']=True
        controller.clear(client,1);controller.submit(client,1,b'a',{},scene['source_sha256'])
        deadline=time.monotonic()+3
        while controller.snapshot()['phase']!='STATION_NOT_READY' and time.monotonic()<deadline:time.sleep(.01)
        state=controller.snapshot()
        assert state['connected'] and state['icon_state']=='CONNECTED' and not state['frame_ready']
        channel.frame.assert_not_called()
        channel.pause_images=Mock()
        with pytest.raises(station.StationNotReady,match='START badania wstrzymany.*TV missing'):controller.stop_for_experiment()
        channel.pause_images.assert_not_called()
    finally:controller.close()


def test_nine_requested_lucide_pictograms_and_actual_frame_qualification():
    import base64
    values=[dict(connected=False,health={'usb_state':'absent'}),dict(connected=False,health={'usb_state':'device'}),
        dict(connected=False,health={'usb_state':'unauthorized'}),dict(phase='CONNECTING',connected=False),
        dict(phase='IDLE',connected=True),dict(phase='READY',connected=True,frame_ready=True),
        dict(connected=True,health={'camera_ready':False}),dict(connected=True,native={'running':True}),
        dict(connected=True,native={'finalizing':True})]
    icons=[usb_indicator.fields(v) for v in values]
    assert len({i['icon_state'] for i in icons})==len({i['icon_png'] for i in icons})==9
    for icon in icons:
        for size in (24,30,36,48):
            with Image.open(io.BytesIO(base64.b64decode(icon['icon_pngs'][str(size)]))) as image:
                assert image.size==(size,size) and image.mode=='RGBA' and image.getextrema()[3][0]==0
    assert usb_indicator.fields(dict(phase='READY',connected=True,frame_ready=False))['icon_state']=='CONNECTED'


def test_current_photo_can_be_viewed_but_shifted_station_is_never_qualified(monkeypatch):
    from test_usb_preview import fixture_profile,raw_image
    from auto_annotation_tool.ranking import presentation_profile
    profile=fixture_profile();monkeypatch.setattr(usb_preview.station,'load',lambda _:deepcopy(profile))
    scene=usb_preview.technical_scene(raw_image(),dict(path='HOST_ONLY',station_id=profile['station_id'],sha256=profile['sha256']))
    shifted=deepcopy(profile['actual_measurement']['H_TV_to_camera']);shifted[1][2]+=60
    image=presentation_profile.camera_preview(scene['board'],shifted,(1080,1440))
    proof=usb_preview.qualify_frame(image,dict(source_geometry=profile['actual_measurement']['camera']),scene,'TEST_USB')
    assert proof['ok'] and proof['qualification']['pair_verified']
    assert proof['station_verified'] is False and proof['profile_residual_max_px']>50
    assert usb_indicator.fields(dict(phase='STATION_NOT_READY',connected=True,frame_ready=True))['icon_state']=='CONNECTED'


def test_tv_restores_bound_profile_instead_of_saved_primary(tmp_path,monkeypatch):
    import tkinter as tk
    from auto_annotation_tool import config
    from auto_annotation_tool.session import SessionManager
    from auto_annotation_tool.gui import final180_tv as tv
    from auto_annotation_tool.ranking import sorter_bridge
    items=monitors()
    for i,m in enumerate(items):m.update(x=i*1920,y=0,geometry_source='HOST_ONLY')
    profile=dict(status='VERIFIED',tv=dict(monitor=station.monitor_identity(items[1])))
    config_session=SessionManager(tmp_path/'prefs.json');monkeypatch.setattr(config,'SESSION',config_session)
    config_session.set('photo_workflow','display',tv.display_identity(items[0]))
    monkeypatch.setattr(sorter_bridge,'project_station',lambda:dict(path='HOST_ONLY'))
    monkeypatch.setattr(station,'bound_profile',lambda _:profile)
    monkeypatch.setattr(tv.monitor_dpi,'final_monitors',lambda:items)
    root=tk.Tk();root.withdraw();app=None
    try:
        app=tv.make_app(tv.legacy_module(tv.LEGACY_DEFAULT),NS(xml=None,positives=None,negatives=None,output=tmp_path,dwell=5,negatives_declared=False,unreadable_ids=[]),parent=root)
        assert app._current_monitor()['display_path']['device_path']=='LG_DEVICE_ID'
        items.reverse();app.refresh_monitors();assert app._current_monitor()['display_path']['device_path']=='LG_DEVICE_ID'
        items[:]=[m for m in items if m['primary']];app.refresh_monitors()
        with pytest.raises(ValueError):app._current_monitor()
        assert app._selected_display['device']=='LG_DEVICE_ID'
    finally:
        if app:app._close()
        root.destroy()
