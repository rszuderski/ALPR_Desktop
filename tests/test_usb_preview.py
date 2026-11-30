"""Bounded host checks: never certify a physical phone or start a research run."""
from copy import deepcopy
import hashlib
import io
import json
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from PIL import Image
from auto_annotation_tool.ranking import usb_phone as phone,usb_preview as preview,final180_markers as markers
from auto_annotation_tool.ranking import presentation_profile as presentation


def fixture_profile():
    camera=dict(camera_id='0',physical_camera_id=None,source_image_width=1080,source_image_height=1440,
        buffer_width=1080,buffer_height=1440,crop_rect_px=[0,0,1080,1440],rotation_degrees=0,
        zoom_ratio=1,display_rotation_degrees=0,coordinate_space='camera_bitmap_after_camerax_crop_rotation_before_tv_bbox')
    layout=markers.layout_f3(1920,1080)
    return dict(status='VERIFIED',sha256='a'*64,station_id='TEST_ONLY',device_identity=dict(adb_serial='TEST_USB'),
        selected_capture='c',captures=[dict(capture_id='c',technical_display=dict(manifest=dict(layout=layout)))],
        actual_measurement=dict(camera=camera,frame_size=[1080,1440],H_TV_to_camera=[[.48,0,70],[0,.5,450],[0,0,1]]))


def raw_image():
    raw=io.BytesIO();source=Image.new('RGB',(1366,2048),'gray');source.save(raw,format='PNG');return raw.getvalue()


def wait_for(predicate):
    deadline=time.monotonic()+6
    while not predicate():
        if time.monotonic()>deadline:raise AssertionError('Timed out')
        time.sleep(.005)


def test_fresh_f3_pair_for_a_b_a_exact_same_frame_and_camera_guard(monkeypatch):
    profile=fixture_profile();monkeypatch.setattr(preview.station,'load',lambda _:deepcopy(profile))
    binding=dict(path='TEST_ONLY',sha256=profile['sha256'],station_id=profile['station_id'])
    scenes=[preview.technical_scene(raw_image(),binding) for _ in range(3)]
    assert len({s['run_id'] for s in scenes})==3 and len({tuple(s['tokens']) for s in scenes})==3
    scene=scenes[0];camera=presentation.camera_preview(scene['board'],profile['actual_measurement']['H_TV_to_camera'],(1080,1440))
    metadata=dict(source_geometry=profile['actual_measurement']['camera'])
    result=preview.qualify_frame(camera,metadata,scene,'TEST_USB')
    assert result['ok'] and result['qualification']['status']=='N/A' and result['qualification']['phase']=='T'
    assert not preview.qualify_frame(camera,metadata,scenes[1],'TEST_USB')['ok']
    wrong=deepcopy(metadata);wrong['source_geometry']['zoom_ratio']=2
    with pytest.raises(preview.station.StationNotReady,match='kalibracja'):preview.qualify_frame(camera,wrong,scene,'TEST_USB')
    with pytest.raises(preview.station.StationNotReady,match='telefon'):preview.qualify_frame(camera,metadata,scene,'OTHER_USB')


def test_payload_identity_hash_limits_and_only_owned_forward():
    request=dict(request_id='r',scene_id='s',source_sha256='a'*64,station_id='station',station_sha256='b'*64)
    png=b'test';meta=dict(protocol=phone.PROTOCOL,purpose='TECHNICAL_PREVIEW_NOT_RESEARCH',connection_id='c',
        request_id='r',request_scene_id='s',source_sha256='a'*64,station_id='station',station_sha256='b'*64,
        width=1080,height=1440,format='PNG',pixel_format='RGB8_ROW_MAJOR',png_length=4,png_sha256=hashlib.sha256(png).hexdigest(),
        timestamp_domain='CAMERAX_SENSOR',source_sequence=1,source_timestamp_nanos=2)
    phone.validate_frame(meta,png,request,'c')
    for changes in (dict(request_id='old'),dict(png_sha256='0'*64),dict(width=100000),dict(timestamp_domain='PC')):
        with pytest.raises(phone.PhoneError):phone.validate_frame({**meta,**changes},png,request,'c')
    adb=Mock();adb.run.side_effect=['OTHER tcp:100 tcp:300\nUSB tcp:101 tcp:400','']
    channel=phone.PhoneChannel(adb,'USB');channel.port=101;channel.remote_port=400;channel.remove_forward()
    assert adb.run.call_args_list[1].args==('forward','--remove','tcp:101')
    assert all('remove-all' not in call.args and 'kill-server' not in call.args for call in adb.run.call_args_list)


def test_latest_only_suppresses_late_frame_and_failed_drain_blocks_start(monkeypatch):
    entered=threading.Event();release=threading.Event();drawn=[]
    scene=dict(profile=dict(station_id='s',sha256='a'*64),source_sha256=hashlib.sha256(b'a').hexdigest(),run_id='scene',placement={})
    monkeypatch.setattr(preview,'technical_scene',lambda *_:deepcopy(scene))
    monkeypatch.setattr(preview,'qualify_frame',lambda *_:dict(ok=True))
    def frame(request):
        entered.set();release.wait(4)
        return dict(source_sequence=1,encode_nanos=3,host_roundtrip_ms=1,host_payload_read_ms=1),b'png',Image.new('RGB',(10,10))
    channel=NS(serial='TEST_USB',cancel=lambda:None,interrupt=lambda:None,frame=frame,
        pause_images=lambda:dict(drained=False,active=True),
        disconnect=lambda **_:dict(drained=False))
    controller=preview.PreviewController(lambda s,c:drawn.append(s),lambda:None)
    try:
        client=controller.register_client();controller.channel=channel;controller.state['connected']=True;controller.must_drain=True
        controller.clear(client,1);controller.submit(client,1,b'a',{},scene['source_sha256']);assert entered.wait(3)
        controller.clear(client,2);release.set();time.sleep(.08)
        assert controller.frame(client,1) is None and controller.frame(client,2) is None
        assert not controller.submit(client,1,b'a',{},scene['source_sha256'])
        with pytest.raises(phone.PhoneError,match='START'):controller.stop_for_experiment()
        assert controller.must_drain and controller.blocked
    finally:controller.close()


def test_authorized_usb_selection_and_inactive_application(monkeypatch):
    adb=phone.Adb.__new__(phone.Adb)
    adb.run=lambda *_:'List of devices attached\nUSB unauthorized model:SM_A125F\n192.168.1.2:5555 device\nemulator-5554 device'
    assert adb.devices()==[dict(serial='USB',state='unauthorized',model='SM A125F')]
    with pytest.raises(phone.PhoneError,match='debugowanie'):phone.PhoneChannel(adb,'USB').connect()
    import base64
    value=dict(protocol=phone.PROTOCOL,active=False)
    adb.run=lambda *_:'Row: 0 endpoint_b64='+base64.b64encode(json.dumps(value).encode()).decode()
    with pytest.raises(phone.PhoneError,match='Podgląd USB'):adb.endpoint('USB')


def test_real_loopback_bridge_and_sorter_client_latest_photo(monkeypatch):
    import sys
    from pathlib import Path
    from auto_annotation_tool.ranking.usb_preview_ipc import PreviewBridge
    sorter=Path(__file__).resolve().parents[2]/'menadzer_obrazow'
    if not sorter.exists():pytest.skip('Local integrated Sortownia required')
    monkeypatch.syspath_prepend(str(sorter))
    LiveClient=pytest.importorskip('alpr_eval_sorter.live_preview', reason='Matching Sortownia USB module required for integration test').LiveClient
    profile=fixture_profile();monkeypatch.setattr(preview.station,'load',lambda _:deepcopy(profile))
    binding=dict(path='HOST_TEST',station_id=profile['station_id'],sha256=profile['sha256'])
    board={};drawn=[];events=[]
    def draw(scene,current):
        assert current();board['scene']=scene;drawn.append(scene['run_id'])
    def frame(request):
        image=presentation.camera_preview(board['scene']['board'],profile['actual_measurement']['H_TV_to_camera'],(1080,1440))
        raw=io.BytesIO();image.save(raw,format='PNG');png=raw.getvalue()
        return dict(request_id=request['request_id'],width=image.width,height=image.height,source_sequence=len(drawn),
            source_geometry=deepcopy(profile['actual_measurement']['camera']),
            png_sha256=hashlib.sha256(png).hexdigest(),rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            encode_nanos=1,host_roundtrip_ms=1,host_payload_read_ms=1),png,image
    controller=preview.PreviewController(draw,lambda:None)
    controller.channel=NS(serial='TEST_USB',frame=frame,cancel=lambda:None,interrupt=lambda:None,disconnect=lambda **_:dict(drained=True))
    controller.state['connected']=True
    bridge=PreviewBridge(controller,lambda:None);client=None
    try:
        environment=bridge.environment();client=LiveClient(events.append,next(iter(environment.values())))
        raw=raw_image();sha=hashlib.sha256(raw).hexdigest()
        client.select('A');client.attach_source('A',raw,sha,binding)
        try:wait_for(lambda:any(e[0]=='usb_frame' for e in events))
        except AssertionError:
            pytest.fail(repr((controller.snapshot(),[e[:2] for e in events],drawn)))
        first=next(e for e in events if e[0]=='usb_frame')
        assert first[1]['scene_verified'] and first[2].size==(1080,1440)
        client.select('B');client.attach_source('B',raw,sha,binding)
        client.select('A');client.attach_source('A',raw,sha,binding)
        final_generation=client.generation
        wait_for(lambda:any(e[0]=='usb_frame' and e[3]==final_generation for e in events))
        last=next(e for e in events if e[0]=='usb_frame' and e[3]==final_generation)
        assert first[1]['technical_scene_id']!=last[1]['technical_scene_id']
        assert last[1]['source_sha256']==sha
    finally:
        if client:client.close();client.thread.join(2)
        controller.close();bridge.close()
