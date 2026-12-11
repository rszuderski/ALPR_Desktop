from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from auto_annotation_tool.gui import z2_campaign_runtime as runtime


@pytest.mark.parametrize('context', ['', 'another-project'])
def test_shutdown_of_z1_shell_never_resolves_or_promotes_a_fallback_run(monkeypatch, context):
    monkeypatch.setattr(runtime,'CAMPAIGN',SimpleNamespace(get_current_step=lambda:3,get_iteration_target=lambda:'char'))
    monkeypatch.setattr(runtime,'resolve_work_context',lambda host:SimpleNamespace(project='current-project'))
    resolve=Mock(side_effect=AssertionError('An unopened Z2 must not look for a run'))
    host=SimpleNamespace(_is_free_mode_session_context=lambda:False,
        _campaign_context_project_name=context,_resolve_safe_annotation_run_dir=resolve)
    result=runtime._sync_campaign_char_repair_approved_run_to_project_source(host,reason='shutdown')
    assert result=={'ok':False,'reason':'unopened_campaign_context'}
    resolve.assert_not_called()


@pytest.mark.parametrize('reason,context',[('shutdown','current-project'),('save','')])
def test_actual_z2_context_and_explicit_save_keep_existing_sync_path(monkeypatch, reason, context):
    monkeypatch.setattr(runtime,'CAMPAIGN',SimpleNamespace(get_current_step=lambda:3,get_iteration_target=lambda:'char'))
    monkeypatch.setattr(runtime,'resolve_work_context',lambda host:SimpleNamespace(project='current-project'))
    resolve=Mock(return_value=None)
    host=SimpleNamespace(_is_free_mode_session_context=lambda:False,
        _campaign_context_project_name=context,_resolve_safe_annotation_run_dir=resolve,
        _get_campaign_step2_approval_context=lambda:{})
    result=runtime._sync_campaign_char_repair_approved_run_to_project_source(host,reason=reason)
    assert result=={'ok':False,'reason':'missing_run'}
    assert resolve.called
