"""A viewport resize must never invalidate a renderer result still in flight."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from auto_annotation_tool.gui import z4_augmentation_modal as module


def owner():
    return SimpleNamespace(
        _current_sample=Path('source.jpg'), _preview_after_id='scheduled-parameter-change',
        _raw_preview_request_id=12, _raw_preview_pending=True,
        _effect_preview_request_id=7, _effect_preview_worker_running=True,
        _request_effect_preview=Mock(), _draw_vector_overlay=Mock(),
        _draw_preview_images=Mock(), _draw_original_only_preview=Mock(),
        rain_edge_debug_var=SimpleNamespace(get=lambda: True), window=Mock(),
    )


@pytest.mark.parametrize('cache', ['pending_first', 'effect_without_debug_mask', 'rejected'])
def test_repeated_redraw_never_requests_effect_or_cancels_pending_parameters(cache):
    host=owner()
    if cache=='effect_without_debug_mask':host._last_preview_payload={'source':'source.jpg'}
    if cache=='rejected':host._last_original_preview_payload={'source':'source.jpg','original_rgb':object()}
    for _ in range(50):module.Step4AugmentationModal._refresh_preview(host,redraw_only=True)
    host._request_effect_preview.assert_not_called()
    host.window.after_cancel.assert_not_called()
    assert host._effect_preview_request_id==7 and host._raw_preview_request_id==12
    assert host._raw_preview_pending and host._preview_after_id=='scheduled-parameter-change'
    if cache=='effect_without_debug_mask':assert host._draw_preview_images.call_count==50
    if cache=='rejected':assert host._draw_original_only_preview.call_count==50


def test_parameter_refresh_still_requests_a_new_effect():
    host=owner()
    module.Step4AugmentationModal._refresh_preview(host)
    host._request_effect_preview.assert_called_once()
    host.window.after_cancel.assert_called_once_with('scheduled-parameter-change')
    assert host._raw_preview_request_id==13 and not host._raw_preview_pending


def test_latest_real_parameter_request_still_supersedes_older_render():
    host=owner()
    host._capture_memory_snapshot=Mock();host.window.winfo_exists.return_value=True
    host._effect_preview_pending=True;host._effect_preview_pending_job=(7,Path('source.jpg'),object(),False)
    host._start_effect_preview_worker=Mock()
    host.preview_status_lbl=Mock();host.augmented_canvas=Mock()
    finish=module.Step4AugmentationModal._finish_effect_preview_worker
    finish(host,6,Path('source.jpg'),True,'old',{'source':'source.jpg'})
    host._draw_preview_images.assert_not_called()
    host._start_effect_preview_worker.assert_called_once()
    host._effect_preview_pending=False;host._effect_preview_pending_job=None
    newest={'source':'source.jpg','marker':'latest'}
    finish(host,7,Path('source.jpg'),True,'ready',newest)
    host._draw_preview_images.assert_called_once_with(newest)
    assert host._last_preview_payload is newest
