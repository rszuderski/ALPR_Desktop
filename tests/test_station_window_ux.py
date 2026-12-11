"""Station presentation and approval orchestration; no device acceptance claim."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import time
import pytest
import windows_dpi
windows_dpi.enable_windows_dpi_awareness()
from auto_annotation_tool.gui.final_station import StationWindow,read_context
from auto_annotation_tool.gui.station_photometry_panel import PhotometryPanel
from auto_annotation_tool.gui import mobile_import_preferences as prefs
from auto_annotation_tool.ranking import station_photometry as phot
from test_station_photometry_live import Value,panel as scheduled_panel
from test_final500_station import synthetic_project,isolated
from test_final180_final_blockers import app_fixture,close_app


@pytest.fixture
def window(isolated,monkeypatch):
    tmp_path=isolated
    project,_=synthetic_project(tmp_path)
    root,app,errors=app_fixture(tmp_path,monkeypatch)
    with patch.object(PhotometryPanel,'start'):
        station=StationWindow(app,*read_context(project));app.station_window=station;station.show_view('geometry');app.window.deiconify();root.update()
    if getattr(station,'photometry_panel',None):station.photometry_panel.entered=False
    yield root,app,station,errors
    close_app(root,app)


def test_native_window_separates_views_and_keeps_warning_and_one_cta(window):
    root,app,s,errors=window
    s.window.geometry('1500x950+0+0');root.update()
    assert not s.window.transient() and s.window.resizable()==(1,1)
    assert [s.notebook.tab(t,'text') for t in s.notebook.tabs()]==['Pokaz fotografii','Geometria','Obraz i optyka']
    assert s.window is app.window and s.embedded
    assert s.accept_button.cget('text')=='Zatwierdź geometrię'
    assert s.geometry_preview.winfo_height()>s.window.winfo_height()*.65
    s.doc['recording_readiness']={'status':'NO_GO'};s.describe();root.update()
    assert s.warning_label.winfo_ismapped() and 'Nie można rozpocząć eksperymentu' in s.warning.get() and 'NO_GO' not in s.warning.get()
    with patch.object(PhotometryPanel,'start') as start:
        s.open_photometry();root.update()
        assert not s.geometry_view.winfo_ismapped() and s.photometry_panel.frame.winfo_ismapped()
        assert not s.photometry_panel.sidebar.frame.winfo_ismapped()
        assert s.photometry_panel.preview.winfo_height()>s.window.winfo_height()*.65
        assert s.accept_button.instate(['disabled'])
        start.assert_called_once()  # technical preview is independent of calibration/recording acceptance
    assert not errors


def test_size_position_restore_and_controls_do_not_change_calibration(window):
    root,app,s,errors=window
    before=s.path.read_bytes() if s.path.exists() else None
    s.window.geometry('1240x810+32+42');root.update();s.placement.save()
    remembered=prefs.session().get('station_window','placement')
    assert remembered['normal'].startswith('1240x810')
    s.toggle_geometry_settings();root.update();assert not s.geometry_side.frame.winfo_ismapped()
    s.toggle_geometry_settings();root.update();assert s.geometry_side.frame.winfo_ismapped()
    s.toggle_full_view();root.update();assert s.window.attributes('-fullscreen') and s.warning_label.winfo_exists()
    s.toggle_full_view();root.update();assert not s.window.attributes('-fullscreen')
    assert (s.path.read_bytes() if s.path.exists() else None)==before
    assert not errors


def test_ready_view_enters_once_without_operator_checkbox(window):
    root,app,s,errors=window
    s.doc['status']='VERIFIED'  # UI-only fixture; no sealed profile or real connection is created.
    with patch.object(PhotometryPanel,'start') as start,patch.object(app,'_select_monitor',return_value={}):
        s.open_photometry();root.update();s._view_changed()
        start.assert_called_once()
        p=s.photometry_panel;assert p.auto_refresh.get() and not hasattr(p,'operator_check')
        assert not s.operator_area.winfo_children() or s.operator_area.winfo_children()==[s.geometry_hint]
        epoch=p.menu_epoch;p.last={'old':True}
        p.tv.set('Changed TV setting');assert p.menu_epoch>epoch and p.last is None
    assert not errors


def test_empty_geometry_explains_missing_frame_and_does_not_retain_previous_image(window):
    from PIL import Image
    root,app,s,errors=window
    s.geometry_preview.set_image(Image.new('RGB',(40,30)))
    s.load_capture_image();root.update()
    assert s.geometry_preview.original_image is None
    labels=[s.geometry_preview.itemcget(i,'text') for i in s.geometry_preview.find_withtag('station_empty')]
    assert len(labels)==1 and 'wczytaj sesję' in labels[0] and 'Obraz i optyka' in labels[0]
    s.window.geometry('1250x850');root.update();s.geometry_canvas_view.render()
    assert s.geometry_preview.find_withtag('station_empty') and not errors


def test_calibration_cta_does_not_inherit_android_recording_failure(window):
    root,app,s,errors=window
    with patch.object(PhotometryPanel,'start'):
        s.open_photometry();root.update();p=s.photometry_panel
        # UI gate only; native acceptance still validates all saved evidence.
        p.active=True;p.preview_ready=True;p.preview_received=1
        p.last=dict(profile_geometry_verified=True,chart_content={'status':'PASS'},source_timestamp_nanos=123,
            photometry=dict(status='MATCHED_SENSOR_TIMESTAMP',requested={},comparison={'matches':True},
                observed=dict(sensor_timestamp_ns=123,af_mode=1,af_state=4,ae_state=2,awb_mode=5,awb_state=0)))
        s.doc.update(status='VERIFIED',recording_readiness={'status':'NO_GO'})
        s.update_accept();assert not s.accept_button.instate(['disabled'])
        s.doc['status']='STALE';s.update_accept();assert s.accept_button.instate(['disabled'])
        s.doc['status']='VERIFIED';p.last['profile_geometry_verified']=False
        s.update_accept();assert s.accept_button.instate(['disabled'])
        p.active=False
    assert not errors


def approval_panel(tmp_path):
    p,jobs=scheduled_panel();p.menu_epoch=1;p.preview_received=1
    p.preview_metadata=dict(frame_id='visible:1',source_timestamp_nanos=456,png_sha256='a'*64,rgb_sha256='b'*64)
    p.tv=Value('real operator note');p.meter_request={'x':1,'y':2}
    p.station=NS(doc={'status':'VERIFIED','sha256':'c'*64},path=tmp_path/'station.json',update_accept=Mock())
    p._measure_three=Mock(return_value=[(tmp_path/str(i),{}) for i in range(3)]);p.accepted_result=Mock()
    return p,jobs


def test_one_cta_uses_three_new_measurements_and_existing_acceptance(tmp_path):
    p,jobs=approval_panel(tmp_path)
    with patch.object(phot,'camera_command',return_value={'camera_ready':True}) as status,patch.object(phot,'accepted_revision',return_value={'verified':'by-existing-code'}) as accept,patch('auto_annotation_tool.gui.final_station.save_context',return_value={'revision':6}) as save:
        p.accept_calibration();p.accept_calibration();assert len(jobs)==1
        jobs.pop()()
        acceptance=accept.call_args.kwargs['operator_acceptance']
        p._measure_three.assert_called_once_with('real operator note',acceptance,1)
        assert acceptance['source']=='CALIBRATION_ACCEPT_BUTTON' and acceptance['displayed_frame']==p.preview_metadata
        assert acceptance['clicked_at'] and acceptance['action_id'] and acceptance['scope']=='VISUAL_ACCEPTANCE_ONLY_NO_NEW_PHYSICAL_MEASUREMENTS'
        assert accept.call_args.args[1]==[tmp_path/str(i)/'measurement.json' for i in range(3)]
        assert accept.call_args.kwargs['operator_source']=='OPERATOR_GUI_ACCEPT'
        assert status.call_count==2
        assert status.call_args_list[0].kwargs=={'confirm':True,'require_calibration_ready':True}
        assert status.call_args_list[1].kwargs=={'confirm':True}
        save.assert_called_once();p.accepted_result.assert_called_once_with({'revision':6})


def test_no_current_frame_or_changed_settings_never_saves(tmp_path):
    p,jobs=approval_panel(tmp_path);p.preview_received=None
    p.accept_calibration();assert not jobs
    assert 'Odśwież' in p.state.get()
    p.preview_received=1
    def revoked(*_):p.invalidate_confirmation();return [(tmp_path/str(i),{}) for i in range(3)]
    p._measure_three.side_effect=revoked
    with patch.object(phot,'camera_command',return_value={}),patch.object(phot,'accepted_revision') as accept,patch('auto_annotation_tool.gui.final_station.save_context') as save:
        p.accept_calibration();jobs.pop()();accept.assert_not_called();save.assert_not_called()
        assert 'cofnięte' in p.state.get()


def test_diagnostic_capture_and_legacy_save_do_not_reuse_old_acceptance(tmp_path):
    p,jobs=approval_panel(tmp_path)
    p.capture();jobs.pop()();p._measure_three.assert_called_once_with('real operator note',None,1)
    with patch.object(p,'accept_calibration') as accept:p.save_candidate()
    accept.assert_called_once_with()


def test_auto_off_survives_tabs_reentry_and_is_saved(window):
    root,app,s,errors=window
    with patch.object(PhotometryPanel,'start'):
        s.open_photometry();root.update();p=s.photometry_panel
        p.auto_refresh.set(False);p.auto_changed()
        assert prefs.session().get('station_window','preview_auto') is False
        s.notebook.select(s.geometry_view);root.update()
        s.open_photometry();root.update()
        p.entered=False;p.enter()
        assert not p.auto_refresh.get() and not s.preview_auto.get()
        assert s.board_button.cget('text')=='Wykonaj pomiar geometrii'
    assert not errors


def test_same_camera_frame_reaches_geometry_canvas_without_new_connection(window):
    from PIL import Image
    root,app,s,errors=window
    with patch.object(PhotometryPanel,'start'):
        p=s.ensure_preview();frame=Image.new('RGB',(123,157),'#123456')
        p._display_frame(frame,{},live=True);root.update()
        assert s.geometry_preview.original_image is frame and p.preview.original_image is frame
        p._tick_age();assert '123 × 157' in s.geometry_info.get()
        assert not errors


def test_station_button_switches_existing_view_and_preserves_one_controller(window):
    root,app,s,errors=window
    with patch.object(PhotometryPanel,'start') as start:
        p=s.ensure_preview();p.active=True;p.preview_ready=True;p.auto_refresh.set(False)
        app.mode='USB_PREVIEW'
        assert app.material_actions_available()
        s.geometry_measuring=True;assert not app.material_actions_available();s.geometry_measuring=False
        owner=p.owner;before=tuple(root.winfo_children());p.close=Mock()
        s.notebook.select(app.presentation_page);root.update()
        assert s.header.winfo_ismapped()
        app.station_btn.invoke();root.update()
        assert s.notebook.select()==str(s.geometry_view)
        s.open_photometry();root.update();s.show_view('geometry');root.update()
        assert app.station_window is s and s.photometry_panel is p and p.owner is owner
        assert tuple(root.winfo_children())==before and not p.auto_refresh.get()
        p.close.assert_not_called();p.active=False
        del p.close
    assert not errors


def test_material_choice_releases_only_calibration_and_keeps_recording_gate(window):
    root,app,s,errors=window
    from auto_annotation_tool.gui import photo_material_ui
    with patch.object(PhotometryPanel,'start'):
        p=s.ensure_preview();p.active=True;p.busy=False;app.mode='USB_PREVIEW'
        app.refresh_plan()
        assert not app.choose_material_btn.instate(['disabled']) and not app.choose_set_btn.instate(['disabled'])
        assert not app.sync_phone_btn.instate(['disabled'])
        app.advanced_btn.invoke();root.update();assert app.advanced.winfo_manager()=='grid'
        app.advanced_btn.invoke();root.update();assert not app.advanced.winfo_manager()
        release=[];original=p.close;p.close=lambda callback=None:release.append(callback)
        try:
            with patch.object(photo_material_ui.filedialog,'askdirectory',return_value='') as choose:
                app.choose_photographs();app.choose_photographs()
                assert len(release)==1;choose.assert_not_called()
                p.active=False;app.mode='IDLE';release.pop()();root.update();choose.assert_called_once()
            p.active=True;app.mode='USB_PREVIEW';s.geometry_measuring=True
            assert app.release_station_preview(Mock()) and not release
            s.geometry_measuring=False;p.active=False;app.mode='IDLE'
        finally:p.close=original
    assert not errors


def test_failed_native_geometry_keeps_old_profile(tmp_path):
    p,jobs=approval_panel(tmp_path)
    with patch.object(phot,'camera_command',return_value={}),patch.object(phot,'accepted_revision',side_effect=ValueError('H/ROI mismatch')),patch('auto_annotation_tool.gui.final_station.save_context') as save:
        p.accept_calibration();jobs.pop()();save.assert_not_called()
        assert 'obszar analizy obrazu' in p.state.get() and not p.busy


def test_automatic_preview_never_interrupts_native_recording(tmp_path):
    p,jobs=approval_panel(tmp_path);p.active=False;p.age_job=1;p.baseline=None
    p.owner.controller=NS(channel=object(),pause_for_station_measurement=Mock())
    p.station.app=NS(show_usb_preview=Mock())
    with patch('auto_annotation_tool.gui.station_photometry_panel.geometry.binding',return_value={}),patch('auto_annotation_tool.ranking.usb_experiment.ExperimentControl') as control:
        control.return_value.command.return_value={'native':{'running':True,'pending_start':False,'finalizing':False}}
        p.start();jobs.pop()()
        p.owner.controller.pause_for_station_measurement.assert_not_called()
        p.station.app.show_usb_preview.assert_not_called()
        assert not p.active and 'obraz TV nie został zmieniony' in p.state.get()


def test_failed_preview_start_stops_automatic_requests(tmp_path):
    p,jobs=approval_panel(tmp_path);p.active=False;p.age_job=1;p.baseline=None
    p.owner.controller=NS(channel=object(),pause_for_station_measurement=Mock())
    p.station.app=NS(show_usb_preview=Mock())
    with patch('auto_annotation_tool.gui.station_photometry_panel.geometry.binding',return_value={}),patch('auto_annotation_tool.ranking.usb_experiment.ExperimentControl') as control,patch.object(phot,'camera_command',side_effect=ValueError('CAMERA_UNAVAILABLE')):
        control.return_value.command.return_value={'native':{'running':False,'pending_start':False,'finalizing':False}}
        p.start();jobs.pop()()
        assert p.auto_refresh.get() and not p.preview_ready and not p.frame.jobs  # keep the user's preference; readiness stops retries
        p.station.app.show_usb_preview.assert_not_called()


def test_close_after_failed_status_does_not_reset_camera(tmp_path):
    p,jobs=approval_panel(tmp_path);p.baseline=None;p.accepted=False;p.directory=tmp_path;p._hide=Mock()
    p.owner.controller=NS(channel=object(),finish_station_measurement=Mock())
    with patch.object(phot,'camera_command') as command:
        p.close();jobs.pop()();command.assert_not_called()
        p.owner.controller.finish_station_measurement.assert_called_once()
