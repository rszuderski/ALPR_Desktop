"""Owned tool shutdown: real Windows child + native save, only private fixtures."""
import importlib.util
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from auto_annotation_tool.gui import app_shutdown as shutdown, final180_tv as tv
from auto_annotation_tool.ranking import sorter_bridge as bridge

SORTER = Path(__file__).resolve().parents[2] / "menadzer_obrazow"


@pytest.fixture(autouse=True)
def isolated_bridge(monkeypatch):
    monkeypatch.setattr(bridge, "_running_process", None)
    monkeypatch.setattr(bridge, "_closing", False)
    monkeypatch.setattr(bridge, "_close_sent_to", None)


def host(root):
    return NS(root=root, tabs={}, _closing_in_progress=False, is_processing=False,
              _iter_loaded_tabs=lambda: [], update_status=Mock(),
              _save_active_main_tab_preference=Mock(), _flush_loaded_tab_runtime_state=Mock(),
              _cancel_dynamic_after_callbacks=Mock(), _release_runtime_references=Mock())


def test_close_requests_only_owned_process_once_and_waits_for_exit(monkeypatch):
    process = Mock(pid=123, poll=Mock(return_value=None))
    monkeypatch.setattr(bridge, "_running_process", process)
    post = Mock(side_effect=[False, True])  # Startup has not produced a window yet.
    monkeypatch.setattr(bridge, "_post_window_close", post)
    assert not bridge.request_close()
    assert not bridge.request_close()
    assert not bridge.request_close()
    assert post.call_count == 2
    assert all(call.args == (process,) for call in post.call_args_list)
    with pytest.raises(ValueError):
        bridge.launch()
    process.poll.return_value = 0
    assert bridge.request_close() and bridge._running_process is None
    process.terminate.assert_not_called()
    process.kill.assert_not_called()


def test_desktop_waits_and_repeated_close_does_not_duplicate_cleanup(monkeypatch):
    pending = []
    presenter = NS(closed=False, _close=Mock(return_value=True))
    presenter._close.side_effect=lambda:setattr(presenter,'closed',True) or True
    root = NS(_alpr_final_presentation=presenter, after=lambda delay, cb: pending.append(cb))
    app = host(root)
    finished = Mock()
    monkeypatch.setattr(shutdown, "_finish_closing", finished)
    monkeypatch.setattr(bridge, "request_close", Mock(side_effect=[False, True]))
    shutdown._on_closing(app)
    assert app._closing_in_progress and root._alpr_tools_closing
    assert len(pending) == 1
    finished.assert_not_called()
    shutdown._on_closing(app)
    presenter._close.assert_called_once()
    pending.pop()()
    finished.assert_called_once_with(app)


@pytest.mark.parametrize("failure", ["viewer_save", "sorter_timeout", "cancel_busy"])
def test_incomplete_close_keeps_desktop_open(monkeypatch, failure):
    root = NS(after=Mock())
    app = host(root)
    finished, error = Mock(), Mock()
    monkeypatch.setattr(shutdown, "_finish_closing", finished)
    monkeypatch.setattr(shutdown.messagebox, "showerror", error)
    if failure == "viewer_save":
        root._alpr_final_presentation = NS(closed=False, _close=lambda: False, _close_error='Nie zapisano dziennika pokazu.')
        shutdown._on_closing(app)
        error.assert_called_once()
    elif failure == "sorter_timeout":
        monkeypatch.setattr(bridge, "request_close", lambda: False)
        app._closing_in_progress = True
        root._alpr_tools_closing = True
        shutdown._wait_for_integrated_tools(app, time.monotonic() - 1)
        error.assert_called_once()
    else:
        app.is_processing = True
        monkeypatch.setattr(shutdown.messagebox, "askokcancel", lambda *a: False)
        shutdown._on_closing(app)
        error.assert_not_called()
    assert not app._closing_in_progress and not bridge._closing
    assert not getattr(root, "_alpr_tools_closing", False)
    finished.assert_not_called()


@pytest.mark.skipif(os.name != "nt" or not SORTER.is_dir(), reason="Windows + local Sortownia integration")
def test_native_desktop_protocol_closes_real_sorter_and_tv(tmp_path, monkeypatch):
    import tkinter as tk
    from auto_annotation_tool import config
    from auto_annotation_tool.session import SessionManager

    monkeypatch.setattr(config, "SESSION", SessionManager(tmp_path / "desktop.json"))
    monkeypatch.setenv("ALPR_SORTER_PROJECT_HOME", str(tmp_path / "sorter_home"))
    monkeypatch.setattr(shutdown, "logger", Mock(handlers=[]))
    monkeypatch.setattr(shutdown, "cleanup_gpu_memory", lambda: None)
    monkeypatch.setattr(shutdown.gc, "collect", lambda: None)
    monkeypatch.setattr(shutdown.messagebox, "showerror", lambda *a, **kw: pytest.fail(str(a)))
    monkeypatch.setattr(tv.monitor_dpi, "final_monitors", lambda: [
        dict(name="HOST_TEST_ONLY", w=1920, h=1080, x=0, y=0, verified=True, geometry_source="TEST_ONLY")])
    root = tk.Tk()
    root.withdraw()
    args = NS(xml=None, positives=None, negatives=None, output=tmp_path / "plans", dwell=5,
              negatives_declared=False, unreadable_ids=[])
    presenter = tv.make_app(tv.legacy_module(tv.LEGACY_DEFAULT), args, parent=root)
    presenter.window.withdraw()
    root._alpr_final_presentation = presenter
    # Native owned window; no board, photographs, experiment or physical TV.
    viewer = tk.Toplevel(presenter.window)
    viewer.withdraw()
    presenter.viewer = viewer
    presenter.canvas = tk.Canvas(viewer)
    abort = Mock(wraps=presenter.abort)
    monkeypatch.setattr(presenter, "abort", abort)
    app = host(root)
    root.protocol("WM_DELETE_WINDOW", lambda: shutdown._on_closing(app))
    process = bridge.launch(checkout=SORTER)
    (tmp_path / "owned_process.json").write_text(json.dumps(dict(pid=process.pid)), encoding="utf-8")
    try:
        # Invoke the actual main-window close protocol, then pump its event loop.
        root.tk.call(root.protocol("WM_DELETE_WINDOW"))
        limit = time.monotonic() + 25
        while time.monotonic() < limit:
            try:
                root.update()
                if not root.winfo_exists():
                    break
            except tk.TclError:
                break
            time.sleep(.01)
        (tmp_path / "close_result.json").write_text(json.dumps(dict(
            close_sent=bridge._close_sent_to is process, exit_code=process.poll(),
            viewer_closed=presenter.closed)), encoding="utf-8")
        assert process.poll() == 0, "Sortownia must exit through its own close/save handler"
        assert presenter.closed and presenter.workers._shutdown
        abort.assert_called_once()
        with pytest.raises(tk.TclError):
            root.winfo_exists()
        last = json.loads((tmp_path / "sorter_home/last_project.json").read_text(encoding="utf-8"))
        assert json.loads(Path(last["path"]).read_text(encoding="utf-8"))["schema"] == "alpr.sorter_project.v1"
        assert not (tmp_path / "plans").exists()
    finally:
        # Never kill a child, even if a regression prevents the normal exit.
        if process.poll() is None:
            bridge.cancel_shutdown()
            limit = time.monotonic() + 5
            while process.poll() is None and not bridge._close_sent_to and time.monotonic() < limit:
                bridge.request_close()
                time.sleep(.05)
            process.wait(timeout=15)
        try:
            root.destroy()
        except tk.TclError:
            pass


@pytest.mark.skipif(not SORTER.is_dir(), reason="Local Sortownia integration")
def test_native_sorter_close_flushes_pending_project_and_selection(tmp_path, monkeypatch):
    import tkinter as tk
    monkeypatch.syspath_prepend(str(SORTER))
    from alpr_eval_sorter.ui import SorterApp
    from alpr_eval_sorter.session import SortingSession

    spec = importlib.util.spec_from_file_location("sorter_shutdown_fixtures", SORTER / "tests/conftest.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    source = tmp_path / "photos"
    fixture.image(source / "one.png", "red")
    package = fixture.read_package(fixture.model_package(tmp_path / "model.alprmodel", {"a" * 64: ["train"]}))
    session = SortingSession.scan(source, tmp_path / "selection", [package],
        selection_mode="multilabel", experiment_contract=fixture.experiment_contract(package))
    root = tk.Tk()
    root.withdraw()
    app = SorterApp(root, project_home=tmp_path / "sorter_home")
    try:
        app._use_session(session)
        session.toggle_selection()
        session.toggle_tag(session.classification_names[0])
        app.target_var.set("507")  # Pending autosave; do not wait for the timer.
        project_path = app.project.path
        app.close()
        limit = time.monotonic() + 15
        while not app._closed and time.monotonic() < limit:
            root.update()
            time.sleep(.01)
        assert app._closed
        resumed = SortingSession.resume(tmp_path / "selection")
        try:
            assert resumed.counts()["selected_unique"] == 1
            assert resumed.current["tags"] == [resumed.classification_names[0]]
            assert resumed.draft["selection_target"] == 507
        finally:
            resumed.close()
        assert json.loads(project_path.read_text(encoding="utf-8"))["session"]["output_dir"] == str(tmp_path / "selection")
    finally:
        if not app._closed:
            app.close()
            while not app._closed:
                root.update()
                time.sleep(.01)
