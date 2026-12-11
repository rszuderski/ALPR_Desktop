"""Tray exit must wait for the daemon and preserve independent training jobs."""
import queue
import socket
import threading
from unittest.mock import Mock

import psutil
import pytest

from alpr_worker import local,operator
from alpr_worker.common import sha256,atomic_json,read_json
from alpr_worker.security import initialize


@pytest.mark.parametrize('state,word',[
    (dict(daemon=True,jobs=[dict(status='running')]),'treningi'),
    (dict(daemon=True,jobs=[dict(status='queued')]),'kolejce'),
    (dict(daemon=True,error='stale'), 'stanu zadań'),
])
def test_refusing_shutdown_keeps_daemon_and_icon(tmp_path,monkeypatch,state,word):
    monkeypatch.setattr(operator,'status',lambda root:state)
    stop=Mock();monkeypatch.setattr(operator,'stop_and_wait',stop)
    events=queue.Queue();confirm=Mock(return_value=False)
    shutdown=operator.TrayShutdown(tmp_path,events,confirm)
    assert not shutdown.request()
    assert word in confirm.call_args.args[0]
    assert not shutdown.pending and events.empty()
    stop.assert_not_called()


def test_tray_waits_for_confirmed_exit_without_blocking_ui(tmp_path,monkeypatch):
    monkeypatch.setattr(operator,'status',lambda root:dict(daemon=True,jobs=[]))
    started=threading.Event();release=threading.Event();calls=[]
    def stop(root):
        calls.append(root);started.set();assert release.wait(2)
    monkeypatch.setattr(operator,'stop_and_wait',stop)
    events=queue.Queue();confirm=Mock()
    shutdown=operator.TrayShutdown(tmp_path,events,confirm)
    try:
        assert shutdown.request() and started.wait(1)
        assert shutdown.pending and events.empty()
        assert not shutdown.request()
        confirm.assert_not_called()
    finally:release.set()
    assert events.get(timeout=2)==('shutdown_done',None)
    assert calls==[tmp_path]


def test_stop_failure_keeps_tray_available(tmp_path,monkeypatch):
    monkeypatch.setattr(operator,'status',lambda root:dict(daemon=True,jobs=[]))
    monkeypatch.setattr(operator,'stop_and_wait',Mock(side_effect=RuntimeError('still alive')))
    events=queue.Queue();shutdown=operator.TrayShutdown(tmp_path,events,Mock())
    assert shutdown.request()
    assert events.get(timeout=2)==('shutdown_error','still alive')
    assert not shutdown.pending and events.empty()


def test_wait_timeout_does_not_force_terminate(tmp_path,monkeypatch):
    monkeypatch.setattr(local,'alive',lambda root:True)
    atomic_json(tmp_path/'daemon.json',dict(pid=123,created=9))
    process=Mock();process.create_time.return_value=9
    process.wait.side_effect=psutil.TimeoutExpired(.03)
    monkeypatch.setattr(psutil,'Process',Mock(return_value=process))
    stop=Mock();monkeypatch.setattr(local,'stop',stop)
    with pytest.raises(RuntimeError,match='nie potwierdził zamknięcia'):
        local.stop_and_wait(tmp_path,timeout=.03)
    stop.assert_called_once_with(tmp_path)
    process.terminate.assert_not_called();process.kill.assert_not_called()


def test_real_idle_daemon_exits_and_releases_port(tmp_path):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    root=tmp_path/'worker';initialize(root,port=port,name='shutdown fixture')
    historical=root/'retained.txt';historical.write_text('fixture result',encoding='utf-8')
    preserved={p:sha256(p) for p in (root/'certificate.pem',root/'key.pem',historical)}
    try:
        local.start(root)
        assert local.alive(root)
        process=psutil.Process(read_json(root/'daemon.json')['pid'])
        local.stop_and_wait(root)
        assert not process.is_running() and not local.alive(root) and not (root/'daemon.json').exists()
        with socket.socket() as probe:
            probe.settimeout(.5);assert probe.connect_ex(('127.0.0.1',port))!=0
        assert all(sha256(path)==digest for path,digest in preserved.items())
    finally:
        if local.alive(root):local.stop_and_wait(root)
