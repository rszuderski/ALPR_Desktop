from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from test_z3_simple_views import native

from auto_annotation_tool.gui import z3_shared_ui


def test_retained_project_does_not_override_explicit_free_mode(monkeypatch):
    monkeypatch.setattr(
        z3_shared_ui.CAMPAIGN,
        "get_active_project_name",
        lambda: "train_yolo26n_pose",
    )

    app = SimpleNamespace(
        campaign_free_mode=True,
        set_campaign_mode=Mock(),
    )
    host = SimpleNamespace(
        app=app,
        _step3_linear_mode=False,
    )

    assert z3_shared_ui.is_step3_campaign_runtime(host) is False
    assert host._step3_linear_mode is False
    assert app.campaign_free_mode is True
    app.set_campaign_mode.assert_not_called()


def test_no_active_project_remains_free_mode(monkeypatch):
    monkeypatch.setattr(
        z3_shared_ui.CAMPAIGN,
        "get_active_project_name",
        lambda: "",
    )

    app = SimpleNamespace(
        campaign_free_mode=True,
        set_campaign_mode=Mock(),
    )
    host = SimpleNamespace(
        app=app,
        _step3_linear_mode=False,
    )

    assert z3_shared_ui.is_step3_campaign_runtime(host) is False
    assert host._step3_linear_mode is False
    assert app.campaign_free_mode is True
    app.set_campaign_mode.assert_not_called()


@pytest.mark.parametrize('native',['retained_project'],indirect=True)
def test_z3_init_preserves_explicit_free_mode_with_a_retained_project(native):
    root,host,_=native
    assert host.app.campaign_free_mode and not host._step3_linear_mode
    assert host.extract_entry_cards_frame.winfo_ismapped()
    assert not z3_shared_ui.is_step3_campaign_runtime(host)


def test_campaign_entry_defensively_repairs_context():
    root = Path(__file__).resolve().parents[1]
    source = (
        root
        / "auto_annotation_tool"
        / "gui"
        / "z3_campaign_flow.py"
    ).read_text(encoding="utf-8-sig")

    start = source.index("def open_campaign_step3_entry(")
    end = source.find("\ndef ", start + 1)
    body = source[start:] if end < 0 else source[start:end]

    assert "host._step3_linear_mode = True" in body
    assert "host.app.campaign_free_mode = False" in body
