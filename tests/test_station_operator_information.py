"""Operator meaning and preserved provenance, independent of calibration maths."""
from copy import deepcopy
from test_station_window_ux import window,isolated
from test_geometry_operator_panel import prepare,tab_bounds

def test_saved_distance_is_visible_and_unchanged_value_is_never_a_new_measurement(window):
    root,app,s,errors=window
    original=deepcopy(s.doc);s._distance_initial_mm=800;s.final_distance.set('80')
    assert s.entered_distance_mm() is None
    s.final_distance.set('80,0');assert s.entered_distance_mm() is None
    s.final_distance.set('81');assert s.entered_distance_mm()==810
    s.final_distance.set('');assert s.entered_distance_mm() is None
    assert s.doc==original and not errors
    assert s.distance_scheme.winfo_exists()

def test_current_failure_is_not_overridden_by_historical_pass(window,monkeypatch,tmp_path):
    root,app,s,p,capture=prepare(window,monkeypatch,tmp_path)
    try:
        assert capture['status']=='PASS'
        p.last=dict(status='MEASURED',qr={'pair_verified':True},profile_geometry_verified=False,
            profile_residual_max_px=28.4,chart_content={'status':'PASS'})
        s.update_warnings(p.last)
        assert 'nie zgadza' in s.control_result.get()
        assert '28.4' not in s.control_result.get() and 'klatek' not in s.control_result.get()
        assert 'spełnia kryteria' not in s.control_result.get()
        assert '28.4' in s.current_details.get()
        assert '28.4' not in s.warning.get()
        assert not s.can_accept_geometry()
        p._measurement_status(p.last)
        assert p.owner.controller.station_verified is False
        p.last['profile_geometry_verified']=True;s.doc['status']='VERIFIED';s.update_warnings(p.last)
        assert 'zgodny z zapisaną geometrią' in s.control_result.get()
        assert not window[3]
    finally:p.active=False;p.busy=False

def test_measurement_details_and_connection_icon_do_not_move_tabs(window):
    root,app,s,errors=window;root.update();before=tab_bounds(s.notebook)
    s.measurement_details.set(True);root.update()
    assert s.phone_button.winfo_ismapped() and tab_bounds(s.notebook)==before
    s.measurement_details.set(False);root.update()
    assert tab_bounds(s.notebook)==before and not errors

def test_known_station_starts_one_preview_without_enabling_auto(window,monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    root,app,s,errors=window
    s.preview_auto.set(False);s.photometry_panel=None
    s.doc['device_identity']={'adb_serial':'HOST_ONLY'}
    panel=NS(closed=False,preview_received=None,_schedule_preview=Mock())
    start=Mock(return_value=panel);monkeypatch.setattr(s,'ensure_preview',start)
    s._view_changed()
    start.assert_called_once();assert not s.preview_auto.get() and not errors
