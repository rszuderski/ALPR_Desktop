"""Final calibration workflow contracts; no phone command or research run."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import threading,time
import pytest
from auto_annotation_tool.ranking import station_photometry as phot
from auto_annotation_tool.gui.station_photometry_panel import PhotometryPanel
from auto_annotation_tool.gui import station_messages
from test_station_window_ux import window,isolated
from test_station_photometry_live import Value
from test_geometry_operator_panel import prepare,tab_bounds


def test_diagnostics_preserve_every_existing_sensor_condition():
    for mode,af,ae,awb,wbmode,manual in product([None,1,4],[None,0,1,2,4,5],[None,0,1,2,3],[None,0,1,2,3],[1,5],[False,True]):
        actual=dict(af_mode=mode,af_state=af,ae_state=ae,awb_state=awb,awb_mode=wbmode,sensor_timestamp_ns=123)
        requested=dict(manual_exposure=manual)
        old=(mode==1 and af==4 and ae in ((0,) if manual else (2,3)) and awb in ((0,2,3) if wbmode!=1 else (2,3)))
        p=dict(status='MATCHED_SENSOR_TIMESTAMP',observed=actual,requested=requested,comparison={'matches':True})
        assert (not phot.frame_camera_issues(p,123))==old
        assert phot.frame_camera_issues(p,124)==['FRAME_CAMERA_TIMESTAMP_MISMATCH']
    p['status']='NO_CAPTURE_RESULT';assert phot.frame_camera_issues(p,123)==['FRAME_CAMERA_SETTINGS_MISSING']


def test_existing_settings_with_lost_focus_are_repaired_without_rebinding():
    settings=dict(ae_compensation=-7,awb_mode=5,ae_antibanding_mode=2)
    meter=dict(x=500.,y=700.,flags=7,size=.3)
    profile=dict(photometry=dict(camera_settings=settings,analysis_resolution=[1440,1080],metering_request=meter))
    status=dict(photometry=dict(requested=settings,status='OBSERVED_MATCH',observed=dict(af_mode=4,af_state=2)),
        camera_observation=dict(analysis=dict(buffer_width_px=1440,buffer_height_px=1080),focus=dict(status='LOST',point_source_xy=[500.,700.])))
    with patch.object(phot,'camera_command',return_value=status) as command:
        phot.restore_camera(object(),profile)
        assert [c.args[1] for c in command.call_args_list]==['status','meter','status']
        assert command.call_args_list[-1].kwargs==dict(confirm=True,require_calibration_ready=True)
    status['photometry']['observed'].update(af_mode=1,af_state=4)
    status['camera_observation']['focus']['status']='HELD'
    with patch.object(phot,'camera_command',return_value=status) as command:
        phot.restore_camera(object(),profile)
        assert [c.args[1] for c in command.call_args_list]==['status','status']


def test_autofocus_waits_for_identified_chart_and_uses_its_current_geometry(tmp_path):
    settings=dict(ae_compensation=-7,awb_mode=5,ae_antibanding_mode=2)
    old_meter=dict(x=500.,y=700.,flags=7,size=.3)
    profile=dict(photometry=dict(camera_settings=settings,analysis_resolution=[1440,1080],metering_request=old_meter))
    value=dict(manifest={'layout':{'photo_rect':[300,100,1620,980]}})
    status=dict(photometry=dict(requested=settings,status='OBSERVED_MATCH',observed=dict(af_mode=1,af_state=4),
        capabilities=dict(max_regions_ae=1,max_regions_awb=0)),camera_observation=dict(
        analysis=dict(buffer_width_px=1440,buffer_height_px=1080),focus=dict(status='HELD',point_source_xy=[500.,700.])))
    measurement=dict(status='MEASURED',profile_geometry_verified=False,
        geometry={'matrix_tv_to_camera':[[.5,0,40],[0,.5,400],[0,0,1]]})
    events=[]
    channel=Mock();channel.resume_images.side_effect=lambda:events.append('resume_images')
    def command(channel,action,**kw):events.append(action);return deepcopy(status)
    def frame(*args):events.append('identified_frame');return {},b'png',object()
    with patch.object(phot,'camera_command',side_effect=command) as calls, \
            patch.object(phot,'request_frame',side_effect=frame), \
            patch.object(phot,'measure',return_value=measurement),patch.object(phot,'save_measurement') as save:
        result=phot.restore_camera(channel,profile,scene=value,evidence_directory=tmp_path)
        assert events==['status','resume_images','identified_frame','meter','status']
        assert calls.call_args_list[1].kwargs==dict(x=520.,y=670.,flags=3,size=.3)
        assert result['host_metering_request']==calls.call_args_list[1].kwargs
        assert save.call_args.args[-1]['capture_purpose']=='CAMERA_PREPARATION_ONLY'
        assert profile['photometry']['metering_request']==old_meter
    events.clear()
    with patch.object(phot,'camera_command',side_effect=command),patch.object(phot,'request_frame',side_effect=frame), \
            patch.object(phot,'measure',return_value={'status':'NO_MARKERS'}):
        with pytest.raises(phot.PhoneError,match='planszy w trzech klatkach'):
            phot.restore_camera(channel,profile,scene=value)
        assert events==['status','resume_images']+['identified_frame']*3
    events.clear()
    with patch.object(phot,'camera_command',side_effect=command),patch.object(phot,'request_frame',side_effect=frame), \
            patch.object(phot,'measure',side_effect=[{'status':'N/A','reason':'CURRENT_TECHNICAL_CHART_QR_NOT_CONFIRMED'},measurement]):
        phot.restore_camera(channel,profile,scene=value)
        assert events==['status','resume_images','identified_frame','identified_frame','meter','status']


def test_new_reference_never_rewrites_the_displayed_board_or_request():
    p=PhotometryPanel.__new__(PhotometryPanel)
    old=dict(sha256='OLD',actual_measurement={'H_TV_to_camera':[[1,0,32],[0,1,0],[0,0,1]]})
    new=dict(sha256='NEW',actual_measurement={'H_TV_to_camera':[[1,0,0],[0,1,0],[0,0,1]]})
    p.scene=dict(profile=old,run_id='REAL_ACQUISITION_ID',tokens=['left','right'],manifest_sha='a'*64)
    p.station=NS(doc=new);before=deepcopy(p.scene)
    result=p.assessment_scene()
    assert result['profile']==new and p.scene==before
    assert result['run_id']==p.scene['run_id'] and result['tokens']==p.scene['tokens']
    result['profile']['sha256']='ISOLATED_COPY';assert p.station.doc==new


def test_defocused_restart_bootstraps_saved_focus_but_still_requires_current_chart():
    settings=dict(ae_compensation=-7,awb_mode=5)
    meter=dict(x=500.,y=700.,flags=7,size=.3)
    profile=dict(photometry=dict(camera_settings=settings,analysis_resolution=[1440,1080],metering_request=meter))
    current=dict(photometry=dict(requested=settings,status='OBSERVED_MATCH',observed=dict(af_mode=4,af_state=6)),
        camera_observation=dict(analysis=dict(buffer_width_px=1440,buffer_height_px=1080),focus={'status':'NOT_REQUESTED'}))
    events=[]
    def command(channel,action,**kw):events.append(action);return deepcopy(current)
    channel=Mock();channel.resume_images.side_effect=lambda:events.append('resume')
    def frame(*args):events.append('frame');return {},b'png',object()
    with patch.object(phot,'camera_command',side_effect=command),patch.object(phot,'request_frame',side_effect=frame), \
            patch.object(phot,'measure',return_value={'status':'N/A','reason':'ARUCO_MISSING_OR_DUPLICATED'}):
        with pytest.raises(phot.PhoneError,match='trzech klatkach'):
            phot.restore_camera(channel,profile,scene={'manifest':{}})
    assert events==['status','meter','resume','frame','frame','frame']
    assert profile['photometry']['metering_request']==meter


def pump(root,test,seconds=4):
    deadline=time.monotonic()+seconds
    while not test() and time.monotonic()<deadline:root.update();time.sleep(.01)
    assert test()


@pytest.mark.parametrize('failed',[False,True])
def test_exclusive_operation_locks_conflicts_but_not_window_or_zoom(window,failed):
    root,app,s,errors=window
    with patch.object(PhotometryPanel,'start'):p=s.ensure_preview()
    gate=threading.Event();before=tab_bounds(s.notebook);active=s.notebook.select()
    def work():
        assert gate.wait(3)
        if failed:raise ValueError('SYNTHETIC_FAILED_MEASUREMENT')
    try:
        p.run(work,operation='measurement');root.update()
        assert s.actions_button.instate(['disabled']) and s.capture_combo.instate(['disabled'])
        assert s.auto_button.instate(['disabled']) and p.apply_button.instate(['disabled'])
        assert not app.material_actions_available()
        s.show_view('photo');root.update();assert s.notebook.select()==active
        assert not root.grab_current() and not s.window.attributes('-topmost') and s.window.resizable()==(1,1)
        assert tab_bounds(s.notebook)==before
        gate.set();pump(root,lambda:not p.busy)
        assert not s.actions_button.instate(['disabled']) and not s.auto_button.instate(['disabled'])
        assert all(s.notebook.tab(tab,'state')=='normal' for tab in s.notebook.tabs())
        assert not errors
    finally:gate.set();p.active=False


def test_click_during_preview_keeps_clicked_frame_and_runs_once(window,monkeypatch,tmp_path):
    root,app,s,p,_=prepare(window,monkeypatch,tmp_path)
    original=deepcopy(s.live_frame_metadata);p.busy=True;p.owner.busy=True;p.operation='preview'
    confirm=Mock();monkeypatch.setattr(s,'confirm',confirm)
    try:
        s.approve_current();first=deepcopy(p.pending_acceptance);s.approve_current()
        assert first['displayed_frame']==original and s.operation_in_progress()
        s.live_frame_metadata=dict(original,frame_id='NEXT_FRAME');p.preview_metadata=s.live_frame_metadata
        with patch.object(p,'_schedule_preview'):p.idle()
        confirm.assert_called_once_with(acceptance_context=first)
        assert p.pending_acceptance is None and not s.operation_in_progress()
    finally:p.active=False;p.busy=False;p.owner.busy=False


def test_ev_and_unchanged_television_values_are_not_reinterpreted():
    p=PhotometryPanel.__new__(PhotometryPanel);p.state=Value('');p.command=Mock()
    p.capabilities={'ae_compensation_step_ev':.1};p.ev=Value('-0,7');p.awb=Value('Dzienne');p.antibanding=Value('60 Hz')
    p.wb_values={'Dzienne':5};p.band_values={'60 Hz':2}
    p.apply();p.command.assert_called_once_with('apply',settings={'ae_compensation':-7,'awb_mode':5,'ae_antibanding_mode':2})
    p.command.reset_mock();p.ev.set('-0,75');p.apply();p.command.assert_not_called()
    original=dict(tv_operator_note='original preserved note',tv_settings=dict(contrast=90,backlight=100))
    p.tv_original_note=original['tv_operator_note'];p.tv_initial_display=station_messages.television_note(original);p.tv=Value(p.tv_initial_display)
    assert p.tv_note()==original['tv_operator_note']
    p.tv.set(p.tv.get().replace('90','85'));assert '85' in p.tv_note() and '100' in p.tv_note()
