from types import SimpleNamespace
from unittest.mock import Mock
import psutil
from auto_annotation_tool.ranking import sorter_bridge as bridge


def test_owned_window_pids_include_only_launcher_descendants(monkeypatch):
    children=Mock(return_value=[SimpleNamespace(pid=102),SimpleNamespace(pid=103)])
    lookup=Mock(return_value=SimpleNamespace(children=children))
    monkeypatch.setattr(psutil,'Process',lookup)
    process=SimpleNamespace(pid=101,poll=lambda:None)
    assert bridge._owned_process_ids(process)=={101,102,103}
    lookup.assert_called_once_with(101)
    children.assert_called_once_with(recursive=True)


def test_exited_launcher_is_not_looked_up_again(monkeypatch):
    lookup=Mock(side_effect=AssertionError('PID may have been reused'))
    monkeypatch.setattr(psutil,'Process',lookup)
    assert bridge._owned_process_ids(SimpleNamespace(pid=101,poll=lambda:0))=={101}
    lookup.assert_not_called()


def test_disappearing_process_keeps_only_owned_launcher(monkeypatch):
    monkeypatch.setattr(psutil,'Process',Mock(side_effect=psutil.NoSuchProcess(101)))
    assert bridge._owned_process_ids(SimpleNamespace(pid=101,poll=lambda:None))=={101}
