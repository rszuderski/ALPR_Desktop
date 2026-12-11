"""Working state is process-scoped; resources/preferences remain durable."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from auto_annotation_tool.gui import z3_session_state as state
from auto_annotation_tool.gui import z3_preview_run_browser as browser
from auto_annotation_tool.gui import z2_session_runtime as z2


def test_z3_free_start_and_save_preserve_old_file_and_hardware(tmp_path):
    path = tmp_path / 'char_session.json'
    old = dict(char_preview_dir='saved material', char_yolo_model='old.pt',
               char_yolo_conf=0.91, char_preview_layout_filter='TWO_ROW', char_yolo_device='cpu')
    path.write_text(json.dumps(old), 'utf-8'); before = path.read_bytes()
    host = SimpleNamespace(session_file=path, app=SimpleNamespace(campaign_free_mode=True))
    host.local_session = state.load_local_session(host)
    assert host.local_session == {'char_yolo_device': 'cpu'}
    state.save_local_setting(host, 'char_preview_dir', 'new explicit selection')
    state.save_local_setting(host, 'char_yolo_conf', 0.6)
    assert host.local_session['char_preview_dir'] == 'new explicit selection'
    assert path.read_bytes() == before
    state.save_local_setting(host, 'char_yolo_device', 'auto')
    assert json.loads(path.read_bytes()) == {**old, 'char_yolo_device': 'auto'}
    assert state.load_local_session(host) == {'char_yolo_device': 'auto'}


def test_project_sources_stay_owned_by_project_registry(tmp_path):
    path = tmp_path / 'session.json'; path.write_text('{"char_yolo_conf": 0.73}', 'utf-8')
    host = SimpleNamespace(session_file=path, app=SimpleNamespace(campaign_free_mode=False))
    with patch.object(state, 'in_campaign_context', return_value=True):
        host.local_session = state.load_local_session(host)
        assert host.local_session['char_yolo_conf'] == 0.73
        state.save_local_setting(host, 'char_preview_dir', 'campaign material')
        assert 'char_preview_dir' not in json.loads(path.read_bytes())
        state.save_local_setting(host, 'char_yolo_conf', 0.63)
        assert json.loads(path.read_bytes())['char_yolo_conf'] == 0.63


def test_z2_ignores_saved_operation_but_keeps_explicit_history():
    host = SimpleNamespace(_annotation_session_defaults=lambda: z2._annotation_session_defaults(None),
                           _get_annotation_session_text=lambda key, default: 'cpu',
                           _get_annotation_session_list=lambda key, default: [{'run_dir': 'saved'}])
    snapshot = z2._load_free_mode_session_snapshot(host)
    assert snapshot['input_dir'] == snapshot['last_preview_run_dir'] == snapshot['plate_custom'] == ''
    assert snapshot['free_mode_screen'] == 'route_choice'
    assert snapshot['manual_review_history'] == [{'run_dir': 'saved'}]
    host._free_mode_runtime_snapshot = {**snapshot, 'input_dir': 'explicit material', 'conf': .67}
    assert z2._load_free_mode_session_snapshot(host)['conf'] == .67


class Value:
    def __init__(self, value=''): self.value = value
    def get(self): return self.value
    def set(self, value): self.value = value


def make_material(path, rows):
    (path / 'images').mkdir(parents=True, exist_ok=True)
    (path / 'metadata.json').write_text(json.dumps(rows), 'utf-8')
    return path


def test_browser_never_chooses_first_or_active_pz2_and_selection_only_inspects(tmp_path):
    run = make_material(tmp_path / 'chosen', {'a': {'characters': [1, 2], 'gold_state': {'approved': True}}})
    host = SimpleNamespace(_get_step3_chars_root_dir=lambda **kw: tmp_path,
        _is_usable_step3_preview_dir=lambda *a, **kw: True,
        preview_dir_var=Value('different active PZ2'), extract_preview_run_var=Value(),
        extract_preview_run_combo=Mock(), extract_preview_run_use_btn=Mock())
    with patch.object(browser, '_render_selected_candidate'):
        browser.refresh_preview_run_browser(host, force=True)
        assert host.extract_preview_run_var.get() == ''
        assert browser.select_saved_preview_candidate(host, run)
        assert host.preview_dir_var.get() == 'different active PZ2'
        assert browser._get_selected_candidate(host)['character_count'] == 2
        make_material(run, {'a': {'characters': [1, 2, 3], 'gold_state': {'approved': True}}})
        browser.on_preview_run_selection_changed(host)
        assert browser._get_selected_candidate(host)['character_count'] == 3
        assert host.preview_dir_var.get() == 'different active PZ2'


def test_unknown_counts_are_not_zero(tmp_path):
    run = make_material(tmp_path / 'legacy', {'plate': {}})
    record = browser.read_preview_candidate(run)
    assert record['character_count'] is None and record['gold_count'] is None
    assert browser.preview_candidate_summary(record) == 'Tablice: 1 · Zatwierdzone: brak zapisu · Znaki: brak zapisu'
    make_material(run, {'plate': {'characters': [], 'gold_state': {'approved': False}}})
    assert browser.preview_candidate_summary(browser.read_preview_candidate(run)) == 'Tablice: 1 · Zatwierdzone: 0 · Znaki: 0'


def test_real_saved_material_counts_are_20_20_121():
    run = Path(__file__).resolve().parents[1] / 'Workspace/3_cropped_characters/run_001_20261203_230026'
    if not run.exists():
        import pytest
        pytest.skip('Local acceptance material is not part of the repository')
    before = (run / 'metadata.json').read_bytes()
    record = browser.read_preview_candidate(run)
    assert (record['plate_count'], record['gold_count'], record['character_count']) == (20, 20, 121)
    assert browser.format_preview_run_label(record) == '03.12.2026, 23:00 — 20 tablic'
    assert (run / 'metadata.json').read_bytes() == before
