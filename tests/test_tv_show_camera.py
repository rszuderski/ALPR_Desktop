"""Show-driven preview identity and independent exposure scheduling; host-only."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock
import hashlib,io,threading,time
import pytest
from PIL import Image
from test_tv_operator_flow import gui,pump,selected
from test_usb_preview import fixture_profile,wait_for,raw_image
from auto_annotation_tool.ranking import usb_preview as usb,final180_markers as markers,presentation_profile as pixels

def scenes():
    manifest=dict(layout=markers.layout_f3(1920,1080),exposures=[dict(position=i+1,exposure_id='e'+str(i),image_id='p'+str(i),photo_sha256=chr(97+i)*64) for i in range(3)])
    sha='f'*64;run='d'*32;values=[]
    for i,e in enumerate(manifest['exposures']):
        tokens=markers.payload(manifest,sha,run,e['exposure_id'],'P')
        image,placement=markers.render(Image.new('RGB',(800,600),'gray'),manifest['layout'],tokens)
        placement.update(display_token=tokens,binding=dict(manifest_sha256=sha,run_id=run,exposure_id=e['exposure_id'],photo_sha256=e['photo_sha256']))
        values.append((usb.presented_scene(manifest,sha,run,i,placement),image))
    return values

def test_actual_exposure_pair_is_qualified_and_previous_photograph_is_rejected():
    values=scenes();profile=fixture_profile();a,board=values[0]
    camera=pixels.camera_preview(board,profile['actual_measurement']['H_TV_to_camera'],(1080,1440))
    meta=dict(source_geometry=profile['actual_measurement']['camera'])
    proof=usb.qualify_frame(camera,meta,a,'HOST')
    assert proof['ok'] and proof['qualification']['exposure_id']=='e0'
    assert not usb.qualify_frame(camera,meta,values[1][0],'HOST')['ok']
    assert a['scene_id']!=values[1][0]['scene_id']

@pytest.mark.parametrize('browsing',[False,True])
def test_show_preview_never_redraws_tv_or_queues_obsolete_photographs(monkeypatch,browsing):
    values=scenes()
    if browsing:
        values=[(usb.presentation_scene(raw_image(),markers.layout_f3(1920,1080)),None) for _ in values]
    entered=threading.Event();release=threading.Event();requests=[]
    def frame(request):
        requests.append(request['scene_id'])
        if len(requests)==1:entered.set();assert release.wait(5)
        return dict(connection_id='HOST',source_sequence=len(requests),frame_id=str(len(requests)),encode_nanos=1,host_roundtrip_ms=1,host_payload_read_ms=1),b'png',Image.new('RGB',(1,1))
    monkeypatch.setattr(usb,'qualify_frame',lambda *a:dict(ok=True))
    draw=Mock(side_effect=AssertionError('USB must not repaint timed TV'))
    controller=usb.PreviewController(draw,lambda:None)
    controller.channel=NS(connection_id='HOST',serial='HOST',frame=frame,cancel=lambda:None,interrupt=lambda:None,disconnect=lambda **k:dict(drained=True))
    controller.state['connected']=True
    try:
        client=controller.register_client();controller.clear(client,1);controller.submit_presented(client,1,values[0][0]);assert entered.wait(3)
        for generation in (2,3):controller.clear(client,generation);controller.submit_presented(client,generation,values[generation-1][0])
        release.set()
        try:wait_for(lambda:controller.frame(client,3) is not None)
        except AssertionError:pytest.fail(repr((controller.snapshot(),requests)))
        assert requests==[v[0].get('scene_id',v[0]['run_id']) for v in (values[0],values[2])]
        assert controller.frame(client,1) is None and controller.frame(client,2) is None
        assert controller.frame(client,3)[0]['presentation_exposure_id']==(None if browsing else 'e2');draw.assert_not_called()
    finally:release.set();controller.close()

def test_gui_follows_displayed_photo_without_waiting_for_usb_and_restores_pair(gui,monkeypatch):
    from auto_annotation_tool.gui.phone_connection import owner_for
    root,app,errors=gui;phone=owner_for(root);phone.last_probe=float('inf');controller=phone.controller
    controller.state['connected']=True;controller.channel=NS(serial='HOST',interrupt=lambda:None,cancel=lambda:None,disconnect=lambda **k:dict(drained=True))
    sent=[];monkeypatch.setattr(controller,'submit_presented',lambda client,generation,scene:sent.append(deepcopy(scene)) or True)
    monkeypatch.setattr(controller,'submit',lambda *a:True)
    monkeypatch.setattr(phone,'before_experiment',Mock(side_effect=AssertionError('ordinary show must not stop preview')))
    app.phone_preview_enabled.set(True);app.material_preview.select(2);pump(root,lambda:app._photo_scene is not None)
    app.primary_action();pump(root,lambda:app.mode=='RUNNING' and any(s['scope']=='ORDINARY_SHOW_PREVIEW' for s in sent))
    assert app.run.current==app.material_preview.index==0
    app.run.deadline=time.perf_counter_ns()-1;pump(root,lambda:app.run.current==1 and app.mode=='RUNNING')
    assert app.material_preview.index==1 and '2 / 3' in app.material_preview.caption.get()
    assert sent[-1]['exposure_id']==app.manifest['exposures'][1]['exposure_id']
    shown=[s for s in sent if s['scope']=='ORDINARY_SHOW_PREVIEW']
    assert len({s['scene_id'] for s in shown})==2 and app.run.deadline>time.perf_counter_ns()
    buf=io.BytesIO();Image.new('RGB',(24,32)).save(buf,format='PNG');scene=app._photo_scene
    stale=dict(frame_id='old',request_scene_id=shown[0]['scene_id'],source_sha256=scene['source_sha256'],scene_verified=True)
    monkeypatch.setattr(controller,'frame',lambda *a:(stale,buf.getvalue()))
    app.poll_photo_camera();assert app.phone_canvas.original_image is None
    stale.update(frame_id='new',request_scene_id=scene['scene_id']);app.poll_photo_camera();assert app._phone_frame_id=='new'
    monkeypatch.setattr(controller,'frame',lambda *a:None)
    app.primary_action();pump(root,lambda:app.display_state=='PHOTO_PREVIEW')
    assert app.run.status=='STOPPED' and app.material_preview.index==1
    assert app._display_scene['source_sha256']==app._photo_scene['source_sha256'] and not errors

def test_research_and_synchronized_show_keep_preview_suspended(gui,monkeypatch):
    root,app,errors=gui
    app.phone_preview_enabled.set(True);app.research_mode=True;app.mode='RUNNING'
    app.presentation_gap();app.poll_photo_camera()
    assert app.phone_canvas.original_image is None and 'wstrzymany' in app.phone_info.get()
    app.mode='IDLE';app.research_mode=False;assert not errors


def test_native_admission_is_authoritative_with_bounded_legacy_recovery(monkeypatch):
    from auto_annotation_tool.ranking.usb_phone import PhoneError
    scene,_=scenes()[0];calls=[];attempts=[]
    def status(path,body):
        calls.append(path);return dict(camera_ready=len(calls)>1,camera_reason='NO_FRESH_CAMERA_FRAME' if len(calls)==1 else '')
    def frame(request):
        attempts.append(request)
        if len(attempts)==1:raise PhoneError('FRAME_UNAVAILABLE: IOException: CAMERA_CONFIGURATION_NOT_READY')
        return dict(connection_id='HOST',source_sequence=1,frame_id='fresh',encode_nanos=1,host_roundtrip_ms=1,host_payload_read_ms=1),b'png',Image.new('RGB',(1,1))
    monkeypatch.setattr(usb,'qualify_frame',lambda *a:dict(ok=True))
    c=usb.PreviewController(Mock(side_effect=AssertionError('Do not redraw show')),lambda:None)
    c.channel=NS(connection_id='HOST',serial='HOST',request_json=status,frame=frame,cancel=lambda:None,interrupt=lambda:None,disconnect=lambda **k:dict(drained=True));c.state['connected']=True
    try:
        client=c.register_client();c.clear(client,1);c.submit_presented(client,1,scene);wait_for(lambda:c.frame(client,1) is not None)
        assert calls==['/v1/camera/status'] and len(attempts)==2
        assert len(c.frame(client,1)[0]['camera_admission_retries'])==1
    finally:c.close()


def test_refresh_interval_persists_and_never_queues_overlapping_requests(gui,monkeypatch):
    from auto_annotation_tool.gui import photo_material_ui as ui
    from auto_annotation_tool.gui.phone_connection import owner_for
    root,app,errors=gui;phone=owner_for(root);phone.last_probe=float('inf');controller=phone.controller
    state=dict(connected=True,connection_epoch=2,retry_epoch=0,request_active=False,native={})
    monkeypatch.setattr(controller,'snapshot',lambda:dict(state))
    monkeypatch.setattr(controller,'clear',lambda *a:True)
    store=Mock();monkeypatch.setattr(ui.prefs,'session',lambda:store)
    submitted=[]
    def submit(*args):
        submitted.append(args);state['request_active']=True;return True
    monkeypatch.setattr(controller,'submit_presented',submit)
    app.phone_preview_enabled.set(True);app._photo_connection_epoch=(2,0)
    app.phone_refresh_choice.set('Co 0,5 s');app.phone_refresh_changed()
    store.set.assert_called_once_with('tv_viewer','phone_refresh_seconds',.5);store.save_session.assert_called_once()
    buf=io.BytesIO();Image.new('RGB',(24,32)).save(buf,format='PNG');scene=app._photo_scene
    frame=[dict(frame_id='first',request_scene_id=scene['run_id'],source_sha256=scene['source_sha256'],scene_verified=True)]
    monkeypatch.setattr(controller,'frame',lambda *a:(frame[0],buf.getvalue()) if frame[0] else None)
    app.poll_photo_camera();assert app._phone_refresh_due>time.monotonic()
    app._phone_refresh_due=time.monotonic()-1;state['request_active']=True
    app.poll_photo_camera();assert not submitted
    state['request_active']=False;app.poll_photo_camera();assert len(submitted)==1 and app._phone_refresh_due is None
    frame[0]=None
    for _ in range(10):app.poll_photo_camera()
    assert len(submitted)==1 and 'odświeżam' in app.phone_info.get()
    app.phone_refresh_choice.set('Po zmianie');app.phone_refresh_changed()
    state['request_active']=False
    frame[0]=dict(frame_id='second',request_scene_id=scene['run_id'],source_sha256=scene['source_sha256'],scene_verified=True)
    app.poll_photo_camera();assert app._phone_frame_id=='second' and app._phone_refresh_due is None
    app.mode='RUNNING';app.run=NS(deadline=time.perf_counter_ns()+200_000_000)
    app._phone_metadata['source_to_qualified_ms']=1500;app._phone_refresh_due=time.monotonic()-1
    app.poll_photo_camera();assert len(submitted)==1  # reserve the imminent next TV exposure
    app.run=None
    app.research_mode=True;app.mode='RUNNING';app._phone_refresh_due=time.monotonic()-1
    app.poll_photo_camera();assert len(submitted)==1
    app.mode='IDLE';app.research_mode=False
    assert not errors
