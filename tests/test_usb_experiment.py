"""Control-plane tests only: no phone, model execution or research material."""
from types import SimpleNamespace as NS
import pytest
from auto_annotation_tool.ranking.usb_experiment import ExperimentControl,PROTOCOL
from auto_annotation_tool.ranking.usb_phone import PhoneError


class Phone:
    def __init__(self):
        self.phase='PREFLIGHT';self.calls=[];self.id='';self.corrupt=False;self.lost=False;self.complete=True
    def request_json(self,path,body):
        if self.lost:raise PhoneError('lost cable')
        action=path.rsplit('/',1)[-1];self.calls.append((action,body))
        if action=='start':self.phase='STARTING';self.id='native'
        elif action=='status' and self.phase=='STARTING':self.phase='RUNNING'
        elif action=='stop':self.phase='FINALIZED' if self.complete else 'FAILED'
        return dict(protocol=PROTOCOL,acknowledged=True,command_id='wrong' if self.corrupt else body['command_id'],
            control_session_id=body['control_session_id'],pc_run_id=body['pc_run_id'],native_session_id=self.id,phase=self.phase,
            native=dict(can_start=True,configuration_id='config',running=self.phase=='RUNNING',analysis_ready=self.phase=='RUNNING',
                first_admitted_source_sequence=12,first_admitted_source_timestamp_nanos=100000,
                finalized=self.phase=='FINALIZED',recording_complete=self.complete,finalizing=False,pending_start=self.phase=='STARTING'))


def control(phone=None):
    phone=phone or Phone();events=[];preview=NS(channel=phone,stopped=False)
    preview.stop_for_experiment=lambda:setattr(preview,'stopped',True)
    c=ExperimentControl(preview,'pc',record=events.append,wait=lambda _:None)
    return c,phone,preview,events


def test_confirmed_native_start_stop_and_command_identity():
    c,p,preview,events=control()
    assert c.start()['phase']=='RUNNING' and preview.stopped
    assert c.stop()['phase']=='FINALIZED'
    assert c.native_id=='native'
    ids=[body['command_id'] for _,body in p.calls];assert len(ids)==len(set(ids))
    assert all(body['control_session_id']==c.control_id and body['pc_run_id']=='pc' for _,body in p.calls)
    assert all(e['purpose']=='CONTROL_NOT_ACQUISITION_TIME' for e in events)


def test_missing_activity_flags_never_authorize_start_or_finalization():
    c,p,preview,events=control();original=p.request_json
    def missing(path,body):
        value=original(path,body);value['native'].pop('pending_start');return value
    p.request_json=missing
    with pytest.raises(PhoneError,match='nie potwierdził zakończenia'):c.start()
    assert not c.started and not preview.stopped and not any(a=='start' for a,_ in p.calls)
    p.request_json=original;c.start();p.request_json=missing
    with pytest.raises(PhoneError,match='niepotwierdzony'):c.stop()
    assert c.phase!='FINALIZED'


def test_second_technical_preflight_never_adopts_an_old_session():
    from auto_annotation_tool.ranking import station_geometry as g,final180_markers as markers
    c,p,preview,events=control();p.id='OLDER_FINALIZED_SESSION'
    preview.state={'controlled':True};p.pause_images=lambda:None
    manifest=dict(layout=markers.layout_f3(1920,1080),exposures=[])
    sha=g.fingerprint(manifest);tid='1'*32
    ticket=g.seal(dict(purpose='TEST_ONLY_NO_RESEARCH_PHOTOS',manifest=manifest,
        identity=dict(manifest_sha256=sha,technical_id=tid,token=markers.payload(manifest,sha,tid,'TEST_ONLY','T',test_only=True))))
    assert c.start(technical_ticket=ticket)['phase']=='RUNNING'
    assert c.native_id=='native'
    assert [a for a,_ in p.calls].count('preflight')==2
    assert [a for a,_ in p.calls].count('start')==1
    p.id='UNRELATED_SESSION'
    with pytest.raises(PhoneError,match='zmienił sesję'):c.monitor()


def test_double_start_missing_ack_and_no_fabricated_success():
    c,p,_,_=control();c.start()
    with pytest.raises(PhoneError,match='już'):c.start()
    assert len([a for a,_ in p.calls if a=='start'])==1
    c,p,preview,events=control();p.corrupt=True
    with pytest.raises(PhoneError,match='potwierdzenia'):c.start()
    assert not preview.stopped and not c.started
    assert events[0]['status']=='INTENT'


def test_lost_connection_and_partial_recording_never_complete():
    c,p,_,_=control();c.start();p.lost=True
    with pytest.raises(PhoneError):c.monitor()
    with pytest.raises(PhoneError):c.stop()
    assert c.phase!='FINALIZED'
    c,p,_,_=control();c.start();p.complete=False
    with pytest.raises(PhoneError,match='niepotwierdzony'):c.stop()


def test_cancelled_start_and_no_ready_frame_are_not_accepted():
    c,p,_,_=control();c.request_stop()
    with pytest.raises(PhoneError,match='Anulowano'):c.start()
    assert not p.calls
    c,p,_,_=control();original=p.request_json
    def missing(path,body):
        answer=original(path,body);answer['native']['first_admitted_source_sequence']=0;return answer
    p.request_json=missing
    with pytest.raises(PhoneError,match='klatki'):c.start()


def test_preview_pause_keeps_control_channel_and_manual_mode_issues_no_start():
    from auto_annotation_tool.ranking.usb_preview import PreviewController
    calls=[]
    channel=NS(cancel=lambda:None,interrupt=lambda:None,
        pause_images=lambda:(calls.append('pause') or dict(drained=True,active=True)),
        disconnect=lambda **_:(calls.append('disconnect') or dict(drained=True)))
    controller=PreviewController(lambda *_:None,lambda:None)
    try:
        controller.channel=channel;controller.state.update(connected=True);controller.must_drain=True
        controller.stop_for_experiment()
        assert calls==['pause'] and controller.channel is channel and not controller.must_drain
        assert controller.snapshot()['connected'] and not controller.snapshot()['frame_ready']
        assert controller.snapshot()['icon_name']=='smartphone' and 'icon_text' not in controller.snapshot()
        controller.result=({},b'frame');controller.state['phase']='READY'
        assert controller.snapshot()['icon_name']=='camera'
        controller.clear();assert controller.snapshot()['icon_name']!='camera'
    finally:controller.close()


def test_ready_timeout_and_lost_start_ack_leave_owned_stop_available():
    c,p,_,_=control();now=[0.0];c.clock=lambda:now[0];c.wait=lambda delay:now.__setitem__(0,now[0]+70)
    original=p.request_json
    def never_ready(path,body):
        answer=original(path,body)
        if path.endswith('/status'):answer['phase']='STARTING'
        return answer
    p.request_json=never_ready
    with pytest.raises(PhoneError,match='czas oczekiwania'):c.start()
    assert c.started and c.phase!='RUNNING';c.request_stop(failure=True);assert c.stop()['phase']=='FINALIZED'
    c,p,_,_=control();original=p.request_json
    def lost_start_ack(path,body):
        answer=original(path,body)
        if path.endswith('/start'):raise PhoneError('Lost START acknowledgement')
        return answer
    p.request_json=lost_start_ack
    with pytest.raises(PhoneError,match='Lost START'):c.start()
    assert c.started;c.request_stop(failure=True);assert c.stop()['phase']=='FINALIZED'
    assert len([a for a,_ in p.calls if a=='start'])==1
