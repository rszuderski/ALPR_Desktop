"""Separate actual preview from calibration/recording acceptance (host only)."""
from copy import deepcopy
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import pytest
from PIL import Image
from auto_annotation_tool.gui import station_messages as msg
from auto_annotation_tool.ranking import station_geometry as g, station_photometry as phot, usb_preview as usb
from test_station_autorestore import monitors
from test_station_photometry import scene
from test_station_photometry_live import panel,Value
from test_usb_preview import fixture_profile,raw_image


def test_stale_profile_and_failed_recording_allow_technical_scene_but_not_normal_preview(monkeypatch):
    profile=fixture_profile();profile.update(status='STALE',recording_readiness={'status':'NO_GO'})
    monkeypatch.setattr(g,'load',lambda _:deepcopy(profile))
    binding=dict(path='host-only',sha256=profile['sha256'],station_id=profile['station_id'])
    value=phot.scene(binding)
    assert value['profile']==profile and value['board'].size==(1920,1080)
    assert value['manifest']['layout']==usb.markers.layout_f3(1920,1080)
    with pytest.raises(g.StationNotReady):usb.technical_scene(raw_image(),binding)
    with pytest.raises(ValueError):phot.scene({**binding,'sha256':'bad'})


def test_new_unsaved_profile_can_preview_without_inventing_h_or_acceptance(tmp_path):
    profile=g.new_profile(tmp_path/'project.json','host-only');before=deepcopy(profile)
    value=phot.scene(None,profile=profile)
    assert profile==before and value['profile']['actual_measurement'] is None
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):phot.accepted_revision(profile,[],{},tv_note='',meter_request={},operator_source='OPERATOR_GUI_ACCEPT')
    profile['status']='STALE';profile=g.seal(profile)
    path=tmp_path/'station.json';g.save(path,profile)
    from auto_annotation_tool.gui.final_station import StationActions
    with pytest.raises(ValueError,match='Stanowisko'):
        StationActions().station_start_gate(dict(configuration=dict(station_geometry=g.binding(path))),monitors()[1])


def test_measurement_without_frozen_geometry_still_uses_real_pixels():
    image,metadata,value=scene();value['profile']['actual_measurement']=None
    measured=phot.measure(image,metadata,value)
    assert measured['status']=='MEASURED' and measured['qr']['pair_verified']
    assert measured['camera_matches_frozen_profile'] is None
    assert measured['profile_residual_max_px'] is None and measured['profile_geometry_verified'] is False
    assert measured['patches'] and value['profile']['actual_measurement'] is None


def test_stale_h_does_not_hide_tv_identity_but_dpi_and_missing_tv_still_rejected():
    items=monitors();profile=dict(status='STALE',tv=dict(monitor=g.monitor_identity(items[1])))
    assert g.select_monitor(profile,items) is items[1]
    with pytest.raises(g.StationNotReady):g.select_monitor(profile,items[:1])
    items[1]['dpi']['scale_percent']=125
    with pytest.raises(g.StationNotReady):g.select_monitor(profile,items)


@pytest.mark.parametrize('result',[
    dict(status='N/A',reason='ARUCO_MISSING_OR_DUPLICATED'),
    dict(status='MEASURED',qr={'pair_verified':True},profile_geometry_verified=False,profile_residual_max_px=28),
])
def test_valid_camera_image_is_shown_even_when_markers_or_calibration_fail(result):
    p,jobs=panel();p.station=NS(doc={},update_warnings=Mock(),update_accept=Mock())
    image=Image.new('RGB',(90,120));metadata={'source_timestamp_nanos':123}
    with patch.object(phot,'request_frame',return_value=(metadata,b'png',image)),patch.object(phot,'measure',return_value=result):
        p.refresh_preview();jobs.pop()()
    p._display_frame.assert_called_once_with(image,metadata,live=True)
    assert p.last['capture_purpose']=='LIVE_PREVIEW_ONLY'
    p.station.update_warnings.assert_called_once_with(p.last)


def test_tv_failure_keeps_camera_channel_and_controls_available(tmp_path):
    p,jobs=panel();p.active=False;p.age_job=1;p.baseline=None
    p.station=NS(path=tmp_path/'station.json',doc=g.new_profile(tmp_path/'p.json','test'),update_accept=Mock(),
        app=NS(show_usb_preview=Mock(side_effect=g.StationNotReady('TV jest odłączony. Sprawdź HDMI.'))))
    p.owner.controller=NS(channel=Mock(),pause_for_station_measurement=Mock())
    def post(fn):
        f=Future()
        try:f.set_result(fn())
        except Exception as e:f.set_exception(e)
        return f
    p.owner.post=post;p.ready=Mock()
    with patch('auto_annotation_tool.ranking.usb_experiment.ExperimentControl') as control,patch.object(phot,'camera_command',return_value={'camera_ready':True}):
        control.return_value.command.return_value={'native':{'running':False,'pending_start':False,'finalizing':False}}
        p.start();jobs.pop()()
    p.ready.assert_called_once_with({'camera_ready':True});p.owner.controller.channel.resume_images.assert_called_once()
    assert 'TV jest odłączony' in p.tv_problem
    p._measure_three=Mock()
    p.accept_calibration();p._measure_three.assert_not_called()


def test_operator_messages_identify_actual_missing_data_without_status_codes():
    doc=dict(status='STALE',recording_readiness=dict(status='NO_GO',session_id='trial-a',dropped_sample_count=9),
        captures=[dict(session_id='trial-a',archive_path='trial-a.alprsession',examined_frames=6,
            frames=[dict(reason='F6_ACTUAL_MT_INPUT_NOT_RECORDED')])])
    detail=msg.recording(doc,details=True)
    assert '1 z 6' in detail and 'próbek: 9' in detail and 'trial-a.alprsession' in detail
    assert 'fotografii: 9' not in detail
    text='\n'.join([detail,msg.calibration(doc),*(msg.problem(k) for k in msg.REASONS)])
    assert not any(code in text for code in ('STALE','NO_GO','VERIFIED','niekompletne dowody'))
    assert 'nie podaje liczby' in msg.recording({'recording_readiness':{'status':'NO_GO'}})
    assert '0' not in msg.recording({})
