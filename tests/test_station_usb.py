"""One technical native trial, with separate geometry and recording outcomes."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import json,threading
import pytest
from PIL import Image
from auto_annotation_tool.ranking import station_usb as s,station_geometry as g,final180_markers as m
from auto_annotation_tool.ranking.usb_experiment import ExperimentControl
from auto_annotation_tool.ranking.usb_phone import PhoneError
from test_usb_experiment import Phone
from test_station_photometry import scene as measured_scene


def ticket():
    manifest=dict(layout=m.layout_f3(1920,1080),exposures=[]);sha=g.fingerprint(manifest);run='a'*32
    return g.seal(dict(manifest=manifest,purpose='TEST_ONLY_NO_RESEARCH_PHOTOS',
        identity=dict(technical_id=run,manifest_sha256=sha,token=m.payload(manifest,sha,run,'TEST_ONLY','T',test_only=True))))


def trial(monkeypatch,tmp_path,*,partial=False,transfer_failure=False):
    phone=Phone();phone.complete=not partial;phone.pause_images=Mock();phone.resume_images=Mock()
    preview=NS(channel=phone,state={'controlled':True},stop_for_experiment=Mock())
    native=phone.request_json
    image,meta,value=measured_scene();camera=meta['source_geometry']
    def answer(path,body):
        result=native(path,body);result['native']['camera_observation']={'source_geometry':camera}
        if result['phase']=='FAILED':result['native']['finalized']=True
        return result
    phone.request_json=answer
    controls=[];now=[0]
    def factory(*args,**kwargs):
        c=ExperimentControl(*args,**kwargs,clock=lambda:now[0],wait=lambda t:now.__setitem__(0,now[0]+t));controls.append(c);return c
    monkeypatch.setattr(s,'ExperimentControl',factory)
    monkeypatch.setattr(s,'verify_technical_configuration',lambda _:dict(technical=True))
    monkeypatch.setattr(s.phot,'camera_command',lambda *a,**kw:dict(camera_ready=True))
    monkeypatch.setattr(s.phot,'request_frame',lambda *a:(meta,b'png',image))
    monkeypatch.setattr(s.phot,'save_measurement',lambda *a:None)
    monkeypatch.setattr(s,'spatial_precheck',lambda *a:dict(camera=camera))
    monkeypatch.setattr(s,'resume_camera',Mock())
    archive=tmp_path/'native.alprsession'
    pull=Mock(side_effect=PhoneError('transfer failed') if transfer_failure else None,return_value=archive)
    monkeypatch.setattr(s,'pull_native_session',pull)
    capture=dict(status='PASS',session_id='native',recording_readiness={'status':'NO_GO' if partial else 'NO_LOSSES_RECORDED'})
    monkeypatch.setattr(g,'read_android_capture',lambda *a:deepcopy(capture))
    return preview,value,controls,pull


@pytest.mark.parametrize('partial',[False,True])
def test_one_native_start_exports_even_partial_recording_without_upgrading_it(monkeypatch,tmp_path,partial):
    preview,value,controls,pull=trial(monkeypatch,tmp_path,partial=partial);started=Mock()
    result=s.run_trial(preview,value,ticket(),tmp_path/'trial',{},on_start_intent=started)
    assert [a for a,_ in preview.channel.calls].count('start')==1
    assert [a for a,_ in preview.channel.calls].count('stop')==1
    preview.channel.pause_images.assert_called_once();preview.stop_for_experiment.assert_not_called()
    started.assert_called_once();pull.assert_called_once()
    assert result['capture']['status']=='PASS'
    assert result['capture']['recording_readiness']['status']==('NO_GO' if partial else 'NO_LOSSES_RECORDED')
    assert bool(result['recording_error']) is partial


def test_transfer_retry_uses_same_archive_without_another_native_start(monkeypatch,tmp_path):
    preview,value,controls,pull=trial(monkeypatch,tmp_path,transfer_failure=True)
    with pytest.raises(PhoneError,match='transfer failed'):s.run_trial(preview,value,ticket(),tmp_path/'trial',{})
    pull.side_effect=None
    result=s.recover_trial(preview,tmp_path/'trial')
    assert result['capture']['session_id']=='native'
    assert [a for a,_ in preview.channel.calls].count('start')==1 and pull.call_count==2


def test_cancel_before_start_and_research_ticket_never_start(monkeypatch,tmp_path):
    preview,value,controls,pull=trial(monkeypatch,tmp_path);cancel=threading.Event();cancel.set()
    with pytest.raises(PhoneError,match='Anulowano'):s.run_trial(preview,value,ticket(),tmp_path/'cancelled',{},cancel=cancel)
    assert not any(a=='start' for a,_ in preview.channel.calls)
    bad=ticket();bad['manifest']['exposures']=[{'photo':'research'}];bad=g.seal(bad)
    with pytest.raises(PhoneError,match='planszy technicznej'):s.run_trial(preview,value,bad,tmp_path/'bad',{})
    assert not any(a=='start' for a,_ in preview.channel.calls)


def test_lost_connection_preserves_unfinished_trial_and_does_not_retry_start(monkeypatch,tmp_path):
    preview,value,controls,pull=trial(monkeypatch,tmp_path);phone=preview.channel;original=phone.request_json
    def lost(path,body):
        result=original(path,body)
        if path.endswith('/start'):phone.lost=True
        return result
    phone.request_json=lost
    with pytest.raises(PhoneError):s.run_trial(preview,value,ticket(),tmp_path/'lost',{})
    with pytest.raises(PhoneError,match='potwierdzenia zakończenia'):s.recover_trial(preview,tmp_path/'lost')
    assert [a for a,_ in phone.calls].count('start')==1
    pull.assert_not_called()


def test_spatial_precheck_uses_current_h_but_keeps_roi_and_margin_rules():
    image,meta,value=measured_scene();r=s.phot.measure(image,meta,value)
    roi=dict(source_width_px=1240,source_height_px=900,photo_roi_camera_xy=dict(left=250,top=180,right=990,bottom=675))
    camera=dict(photo_roi_enabled=True,photo_roi_record=json.dumps(roi));profile={'optimization':{'margin_fraction':[.05,.05]}}
    result=s.spatial_precheck(value,r,camera,profile);assert result['purpose'].endswith('NATIVE_MT_STILL_REQUIRED')
    roi['photo_roi_camera_xy']['left']=700;camera['photo_roi_record']=json.dumps(roi)
    with pytest.raises(PhoneError,match='wychodzi poza ROI'):s.spatial_precheck(value,r,camera,profile)
    r['chart_content']['status']='N/A'
    with pytest.raises(PhoneError,match='zasłonięte'):s.spatial_precheck(value,r,camera,profile)


def test_transient_native_freshness_is_waited_for_without_duplicate_start(monkeypatch,tmp_path):
    preview,value,controls,pull=trial(monkeypatch,tmp_path);phone=preview.channel;original=phone.request_json;seen=[0]
    def delayed(path,body):
        reply=original(path,body)
        if path.endswith('/preflight'):
            seen[0]+=1
            if seen[0]<=3:reply['native'].update(can_start=False,reason='NO_FRESH_CAMERA_FRAME')
        return reply
    phone.request_json=delayed
    result=s.run_trial(preview,value,ticket(),tmp_path/'delayed',{})
    assert seen[0]>=4 and [a for a,_ in phone.calls].count('start')==1
    assert result['capture']['status']=='PASS'


def test_native_recording_reports_cancelled_final_mt_even_with_zero_drops(monkeypatch,tmp_path):
    from test_final500_station import synthetic_capture
    from auto_annotation_tool.ranking import mobile_package_experiments as importer
    from auto_annotation_tool.gui import station_messages
    capture,display=synthetic_capture(tmp_path,monkeypatch,session_state='PARTIAL')
    bundle=importer.read_mobile_report_bundle(None)
    bundle.collection_session.update(dropped_sample_count=0,dropped_telemetry_count=0)
    bundle.f6_evidence['available']=True
    for key,call in bundle.f6_evidence['mt_invocations'].items():
        call.update(frame_key=key,final_population_complete=key!='2')
    bundle.f6_evidence['frames']['2']['finished']={'details':{'cancel_reason':'session_stopped'}}
    bundle.f6_display_evidence={'available':True,'summary':{'pixel_images_verified':7,'pixel_images_missing_or_invalid':0}}
    checked=g.read_android_capture(Path(capture['archive_path']),display)
    r=checked['recording_readiness']
    assert checked['status']=='PASS' and r['status']=='NO_GO'
    assert r['mt_invocation_count']==3 and r['mt_final_result_missing_count']==r['mt_stopped_before_final_result_count']==1
    assert r['display_pixels_verified']==7 and r['display_pixels_missing']==0
    message=station_messages.recording({'recording_readiness':r})
    assert 'zatrzymanie analizy' in message and '1 z 3' in message and 'Nie można rozpocząć eksperymentu' in message
    assert 'NO_GO' not in message


@pytest.mark.parametrize('tamper',['source','coordinates',None])
def test_stored_and_session_roi_keep_distinct_verified_identities(monkeypatch,tmp_path,tamper):
    from test_final500_station import synthetic_capture,monitor
    capture,display=synthetic_capture(tmp_path,monkeypatch)
    record=dict(capture['photo_roi'],schema='alpr.f6_photo_roi.v1',coordinate_space='camera_full_bitmap_xy',
        source_width_px=1280,source_height_px=720,corners_norm=[],tv_bbox_crop_digest_sha256='1'*64,digest_sha256='2'*64)
    path=tmp_path/'camera_before_mt.json';s.write(path,{'photo_roi_record':json.dumps(record)})
    s.bind_roi_configuration(capture,tmp_path)
    capture['photo_roi']=dict(record,tv_bbox_crop_digest_sha256='3'*64,digest_sha256='4'*64)
    doc=g.new_profile(tmp_path/'p.sortownia.json','a'*32)
    doc['technical_display_sha256']=display['sha256'];doc=g.seal(doc)
    if tamper=='source':s.write(path,{'photo_roi_record':json.dumps(dict(record,digest_sha256='5'*64))})
    if tamper=='coordinates':capture['photo_roi']['photo_roi_camera_xy']=dict(left=500,top=139,right=971,bottom=581)
    def confirm():return g.confirm_measurement(doc,capture,monitor(),overscan_checked=True,focus_checked=True,position_unchanged=True)
    if tamper:
        with pytest.raises(ValueError,match='ROI'):confirm()
    else:
        accepted=confirm()['actual_measurement']
        assert accepted['native_roi_sha256']=='2'*64 and accepted['session_roi_sha256']=='4'*64
        assert accepted['measured_distance_mm'] is None
