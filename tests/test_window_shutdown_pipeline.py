"""Shutdown/focus contracts using private fixtures; no real phone START."""
from concurrent.futures import Future,ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import ctypes,threading,time
import pytest
from auto_annotation_tool.gui import app_shutdown as shutdown
from auto_annotation_tool.gui.phone_connection import PhoneConnection,require_session_finalized
from auto_annotation_tool.gui.station_photometry_panel import PhotometryPanel
from auto_annotation_tool.gui.app_window_recovery import iter_recoverable_toplevels
from auto_annotation_tool.ranking import sorter_bridge
from auto_annotation_tool.ranking.usb_phone import PhoneError
from test_integrated_tool_shutdown import host
from test_station_window_ux import window,isolated


def test_desktop_waits_for_async_viewer_without_error_or_repeat_close(monkeypatch):
    pending=[];presenter=NS(closed=False,_close=Mock(return_value=False),_close_error=None)
    root=NS(_alpr_final_presentation=presenter,after=lambda ms,fn:pending.append(fn))
    app=host(root);finished=Mock();error=Mock()
    monkeypatch.setattr(shutdown,'_finish_closing',finished)
    monkeypatch.setattr(shutdown.messagebox,'showerror',error)
    monkeypatch.setattr(sorter_bridge,'request_close',Mock(return_value=True))
    shutdown._on_closing(app);shutdown._on_closing(app)
    for _ in range(3):pending.pop(0)()
    presenter._close.assert_called_once();error.assert_not_called();finished.assert_not_called()
    sorter_bridge.request_close.assert_not_called()
    presenter.closed=True;pending.pop(0)();finished.assert_called_once_with(app)


def pump(root,condition,timeout=8):
    limit=time.monotonic()+timeout
    while not condition() and time.monotonic()<limit:root.update();time.sleep(.01)
    assert condition()


@pytest.mark.parametrize('measuring',[False,True])
def test_native_close_waits_for_frame_or_owned_measurement(window,monkeypatch,measuring):
    root,app,station,errors=window
    with patch.object(PhotometryPanel,'start'):panel=station.ensure_preview()
    panel.active=True;panel.baseline=None
    panel.scene={};panel.preview_ready=True
    stopped=threading.Event();released=threading.Event();order=[]
    control=NS(started=True,phase='STOPPING',native_id='SYNTHETIC_OWNED',
        request_stop=lambda **_:stopped.set(),command=lambda _:dict(native=dict(finalized=released.is_set(),running=False,finalizing=False)))
    station.geometry_measuring=measuring
    if measuring:station.geometry_control=control
    monkeypatch.setattr(panel.owner.controller,'finish_station_measurement',lambda:order.append('preview_released'))
    def work():
        if measuring:assert stopped.wait(3)
        assert released.wait(3)
        order.append('frame_or_recording_finished')
    def done(_):station.geometry_measuring=False;station.geometry_control=None
    assert panel.run(work,done)
    assert app._close() is False
    root.update();assert not app.closed and not order
    assert app._close() is False
    released.set();pump(root,lambda:app.closed)
    assert order==['frame_or_recording_finished','preview_released']
    assert app.workers._shutdown and not errors
    assert panel.owner.shutdown() is False
    pump(root,panel.owner.shutdown);panel.owner.finish_shutdown()


def test_finalized_partial_is_safe_to_close_but_active_session_is_not():
    proof=dict(native=dict(finalized=True,running=False,pending_start=False,finalizing=False,recording_complete=False),phase='FAILED')
    control=NS(started=True,phase='STOPPING',native_id='SYNTHETIC',command=Mock(return_value=proof))
    assert require_session_finalized(control) is proof
    assert proof['native']['recording_complete'] is False
    proof['native'].update(finalized=False,finalizing=True)
    with pytest.raises(PhoneError,match='Telefon nie potwierdził zakończenia'):require_session_finalized(control)


def test_close_waits_for_owned_material_writer_and_never_runs_queued_ui_action(window):
    root,app,station,errors=window
    gate=threading.Event();started=threading.Event();finished=threading.Event();ui_action=Mock()
    def write():started.set();gate.wait(3);finished.set()
    app.background(write,ui_action)
    assert started.wait(1)
    try:
        assert app._close() is False
        root.update();assert not app.closed
        gate.set();pump(root,lambda:app.closed)
        assert finished.is_set() and not errors
        ui_action.assert_not_called()
    finally:gate.set()


def test_failed_station_save_keeps_tool_and_desktop_available_for_retry(window,monkeypatch):
    from auto_annotation_tool.gui import final_station
    root,app,station,errors=window
    original=final_station.save_context
    monkeypatch.setattr(final_station,'save_context',Mock(side_effect=OSError('SYNTHETIC_DISK_FULL')))
    assert app._close() is False
    assert not app.closed and app.window.winfo_exists()
    assert 'SYNTHETIC_DISK_FULL' in app._close_error and not app._closing_station
    monkeypatch.setattr(final_station,'save_context',original)
    app._close();pump(root,lambda:app.closed)
    assert not errors


def test_phone_shutdown_waits_for_bridge_and_preserves_failed_finalization():
    owner=PhoneConnection.__new__(PhoneConnection)
    owner.closing=False;owner.stopped=False;owner.experiment_future=None;owner.experiment=None
    owner.probe_pending=False;owner.recover_pending=False
    owner.controls=ThreadPoolExecutor(max_workers=1);gate=threading.Event();order=[]
    owner.controller=NS(close=lambda:order.append('camera'))
    owner.bridge=NS(close=lambda:(gate.wait(3),order.append('bridge')))
    try:
        assert owner.shutdown() is False
        time.sleep(.05);assert owner.shutdown() is False and order==['camera']
        gate.set();owner.closing_future.result(timeout=3)
        assert owner.shutdown() is True and order==['camera','bridge']
    finally:gate.set();owner.controls.shutdown(wait=True)
    owner.controls=ThreadPoolExecutor(max_workers=1);owner.closing_future=None
    owner.experiment=NS(started=True,phase='STOPPING',native_id='SYNTHETIC',command=lambda _:dict(native=dict(finalized=False)))
    owner.controller.close=Mock()
    try:
        assert owner.shutdown() is False
        with pytest.raises(PhoneError):owner.closing_future.result(timeout=3)
        with pytest.raises(PhoneError):owner.shutdown()
        assert owner.closing_future is None and not owner.closing
        owner.controller.close.assert_not_called()
    finally:owner.controls.shutdown(wait=True)


def test_operator_window_and_tv_are_excluded_from_root_recovery(window):
    root,app,station,errors=window
    import tkinter as tk
    import windows_dpi
    board=tk.Toplevel(app.window);board.withdraw();board.overrideredirect(True)
    board._aat_skip_window_recovery=True;board.geometry('120x80+30+30')
    windows_dpi.show_passive_window(board);root.update()
    try:
        assert app.window not in iter_recoverable_toplevels(host(root))
        assert board not in iter_recoverable_toplevels(host(root))
        assert not app.window.transient() and not app.window.attributes('-topmost')
        assert root.grab_current() is None
        api=windows_dpi.display_api();assert api.u.GetWindowLongPtrW(api.hwnd(board),-20)&0x08000000
        assert not errors
    finally:board.destroy()
