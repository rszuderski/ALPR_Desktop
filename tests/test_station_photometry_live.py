"""Bounded checks for serialized preview and exclusion of menu/preview evidence."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import hashlib,io,json,time
import cv2
import numpy as np
import pytest
from PIL import Image,ImageDraw
from test_station_photometry import scene
from auto_annotation_tool.ranking import station_photometry as phot
from auto_annotation_tool.gui.station_photometry_panel import PhotometryPanel


def test_obscured_middle_fails_even_with_both_qr_and_four_markers():
    image,meta,value=scene();valid=phot.measure(image,meta,value)
    assert valid['chart_content']['status']=='PASS'
    # Menu wholly inside a gray field: QR and the marker geometry remain intact.
    rgb=np.array(image);quad=np.round(valid['patches'][5]['polygon_camera_px']).astype(np.int32)
    cv2.fillConvexPoly(rgb,quad,(45,45,45))
    center=quad.mean(axis=0).astype(int)
    cv2.putText(rgb,'MENU',tuple(center+[-20,0]),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
    covered=phot.measure(Image.fromarray(rgb),meta,value)
    assert covered['status']=='MEASURED' and covered['qr']['pair_verified']
    assert covered['chart_content']['status']=='N/A'
    assert covered['chart_content']['reason']=='CHART_OBSCURED_OR_CONTENT_UNPROVEN'


def test_preview_or_known_menu_can_never_be_final_evidence():
    image,meta,value=scene();row=phot.measure(image,meta,value)
    phot.qualify_final_frame(row,menu_open=True)
    assert row['capture_purpose']=='DIAGNOSTIC_ONLY' and row['tv_menu_state']=='OPEN'
    phot.qualify_final_frame(row,menu_open=False)
    assert row['capture_purpose']==phot.FINAL_FRAME
    row={};phot.qualify_final_frame(row)
    assert row['capture_purpose']=='DIAGNOSTIC_ONLY' and row['tv_menu_state']=='NOT_DECLARED'
    phot.qualify_final_frame(row,menu_open=True,operator_acceptance={'action_id':'test-click'})
    assert row['capture_purpose']=='DIAGNOSTIC_ONLY' and row['tv_menu_state']=='OPEN'
    assert 'operator_acceptance' not in row


def test_frame_age_is_receipt_age_not_cross_clock_subtraction():
    meta=dict(host_roundtrip_ms=2500,source_timestamp_nanos=999999999999999999)
    age=phot.frame_age(meta,10_000_000_000,now_ns=12_000_000_000)
    assert age['since_received_seconds']==2 and age['request_duration_seconds']==2.5
    assert age['sensor_age_seconds'] is None
    assert phot.frame_age({},10,now_ns=20)['request_duration_seconds'] is None


class Value:
    def __init__(self,v):self.v=v
    def get(self):return self.v
    def set(self,v):self.v=v


class Scheduler:
    def __init__(self):self.jobs={};self.next=0
    def winfo_ismapped(self):return True
    def after(self,delay,fn):self.next+=1;self.jobs[self.next]=fn;return self.next
    def after_cancel(self,key):self.jobs.pop(key,None)


def panel():
    p=object.__new__(PhotometryPanel);p.active=True;p.closed=False;p.busy=False;p.preview_job=None;p.preview_count=0;p.view_generation=0;p.pending_close=None
    p.auto_refresh=Value(True);p.state=Value('');p.frame=Scheduler();p.scene={};p._display_frame=Mock()
    p.station=NS(doc={},update_accept=Mock());p.connection_problem=''
    jobs=[];p.owner=NS(busy=False,controls=NS(submit=lambda job:jobs.append(job)),post=lambda fn:fn(),
        controller=NS(channel=object(),connection_epoch=1,require_connection=lambda _:None,connection_valid=lambda _:True))
    return p,jobs


def test_refresh_is_serial_reschedules_only_on_completion_and_stops():
    p,jobs=panel()
    with patch.object(phot,'request_frame',return_value=({},b'png',Image.new('RGB',(20,30)))) as request,patch.object(phot,'measure',return_value={'qr':{'pair_verified':True}}):
        p._auto_frame();assert p.busy and p.owner.busy and len(jobs)==1
        p.refresh_preview();p._auto_frame();assert len(jobs)==1
        jobs.pop()();assert request.call_count==1 and not p.busy and p.preview_count==1
        assert len(p.frame.jobs)==1
        p.auto_refresh.set(False);p.auto_changed();assert not p.frame.jobs
        p.refresh_preview();assert len(jobs)==1  # manual refresh stays available
        p.view_generation+=1;jobs.pop()()
        assert p.preview_count==1  # delayed live frame cannot replace a saved frame
        assert not p.frame.jobs


def test_failure_releases_busy_without_parallel_retry():
    p,jobs=panel()
    with patch.object(phot,'request_frame',side_effect=ValueError('SHA mismatch')):
        p.refresh_preview();jobs.pop()()
    assert not p.busy and not p.owner.busy and p.preview_count==0
    assert 'Suma kontrolna obrazu' in p.state.get() and len(p.frame.jobs)==1


def test_close_during_request_cancels_repeat_and_defers_release_until_complete():
    p,jobs=panel();callback=Mock()
    p.busy=True;p.owner.busy=True;p.close(callback=callback)
    assert p.pending_close==(callback,) and not p.auto_refresh.get()
    with patch.object(p,'close') as close:p.idle()
    close.assert_called_once_with(callback=callback)
    assert p.pending_close is None and not p.frame.jobs


def test_unchanged_camera_does_not_need_rebinding_but_stale_focus_does():
    state=dict(camera_ready=True,analysis_override='1440x1080',photometry=dict(status='OBSERVED_MATCH',requested={'awb_mode':5},observed={'af_state':4}),camera_observation=dict(focus=dict(status='HELD',point_source_xy=[540,780])))
    assert phot.baseline_camera_matches(state,deepcopy(state))
    for field,value in [('camera_ready',False),('analysis_override','1280x960')]:
        changed=deepcopy(state);changed[field]=value;assert not phot.baseline_camera_matches(state,changed)
    changed=deepcopy(state);changed['camera_observation']['focus']['status']='NOT_HELD'
    assert not phot.baseline_camera_matches(state,changed)


def test_fresh_status_confirmation_is_readonly_and_uses_three_sensor_frames():
    channel=Mock()
    channel.request_json.side_effect=[dict(camera_ready=False,photometry={'observed':{}})]+[
        dict(camera_ready=True,photometry=dict(status='OBSERVED_MATCH',observed={'sensor_timestamp_ns':i})) for i in (1,2,3)]
    with patch.object(phot.time,'sleep'):result=phot.camera_command(channel,'status',confirm=True)
    assert result['photometry']['observed']['sensor_timestamp_ns']==3
    channel.pause_images.assert_not_called();channel.resume_images.assert_not_called()
    assert all(call.args==('/v1/camera/status',{}) for call in channel.request_json.call_args_list)
