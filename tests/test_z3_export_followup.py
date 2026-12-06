"""One qualified population for presentation, and an exact source-dataset handoff."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from test_z3_simple_views import native
from auto_annotation_tool.gui import z3_extraction_tab_ui as extraction
from auto_annotation_tool.gui import z3_cvat_tab_ui as cvat
from auto_annotation_tool.gui.z3_metadata_cache import mark_preview_metadata_changed


def test_z2_paths_refresh_even_when_whole_layout_refresh_is_deferred(native, tmp_path):
    _, host, _ = native
    images = tmp_path / 'photos'; images.mkdir()
    Image.new('RGB', (100, 100)).save(images / 'source.jpg')
    xml = tmp_path / 'annotations.xml'
    xml.write_text('<annotations><image name="source.jpg" width="100" height="100">'
                   '<polygon label="plate" points="10,20;90,20;90,50;10,50"/>'
                   '</image></annotations>', 'utf-8')
    host._get_preferred_z2_source_candidate = lambda: dict(xml_path=xml, images_dir=images, run_dir=tmp_path)
    host._refresh_extract_workflow_ui = Mock()
    assert extraction.use_z2_source_on_demand(host, notify_on_failure=False)
    assert host.extract_continue_xml_value_lbl.cget('text') == str(xml)
    assert host.extract_continue_images_value_lbl.cget('text') == str(images)


def export_pool(host, tmp_path):
    path = tmp_path / 'plates'; (path / 'images').mkdir(parents=True)
    row = dict(status='perfect', source_image='first.jpg', source_bbox=[1, 2, 20, 10],
               characters=[dict(character='A', bbox=[2, 2, 12, 24])])
    known = copy.deepcopy(row)
    known['source_info'] = dict(bucket='local_manual', origin='preview_editor')
    unknown = copy.deepcopy(row); unknown['source_image'] = 'second.jpg'
    missing = copy.deepcopy(row); missing['source_image'] = 'missing.jpg'
    pending = copy.deepcopy(row); pending.update(source_image='pending.jpg', review_state={'status': 'pending'})
    metadata = dict(known=known, duplicate=copy.deepcopy(known), unknown=unknown, missing=missing, pending=pending)
    for pid in ('known', 'duplicate', 'unknown', 'pending'):
        Image.new('RGB', (80, 30), 'white').save(path / 'images' / f'{pid}.jpg')
    (path / 'metadata.json').write_text(json.dumps(metadata), 'utf-8')
    host.preview_dir_var.set(str(path))
    host.preview_metadata = metadata
    host._loaded_meta_path = path / 'metadata.json'
    mark_preview_metadata_changed(host)
    return path, metadata


def test_expanded_counts_use_export_candidates_and_disclose_unknown_provenance(native, tmp_path):
    root, host, _ = native
    path, metadata = export_pool(host, tmp_path)
    original = copy.deepcopy(metadata); before = (path / 'metadata.json').read_bytes()
    host._ensure_dataset_tab_built(); host._select_subtab(host.tab_dataset)
    host._refresh_pz3_dataset_mode_ui(); root.update()
    actual = host._get_step3_yolo_export_readiness_snapshot()
    assert actual['selected_plate_count'] == 2  # duplicate, missing image and pending approval are omitted
    assert sum(actual['strategy_counts'].values()) == sum(actual['source_counts'].values()) == 2
    assert actual['source_untracked_counts'] == {'auto_preview': 1}
    for row in (host.gold_export_filter_total_row, host.gold_export_source_total_row):
        assert row['plate_label'].cget('text') == '2'
        assert row['char_label'].cget('text') == '2'
    assert 'gotowe do eksportu: 2' in host.pz3_compact_summary.cget('text')
    assert 'tablice: 2, znaki: 2' in host.gold_export_scope_lbl.cget('text')
    auto = next(r for r in host.gold_export_source_rows if r['bucket_key'] == 'auto_preview')
    assert 'nieustalone: 1' in auto['label'].cget('text')
    assert '1 tablic, 1 znaków' in host.gold_export_sources_hint_lbl.cget('text')
    assert metadata == original and (path / 'metadata.json').read_bytes() == before


@pytest.mark.parametrize('blocker', ['invalid_artifact', 'z4_busy'])
def test_handoff_does_not_replace_z4_context_when_artifact_invalid_or_z4_busy(native, tmp_path, blocker):
    root, host, _ = native
    path, _ = export_pool(host, tmp_path)
    host._ensure_dataset_tab_built(); host._select_subtab(host.tab_dataset)
    ready = host._get_step3_yolo_export_readiness_snapshot()
    dataset = tmp_path / 'dataset'; dataset.mkdir()
    (dataset / 'data.yaml').write_text('nc: 36\n', 'utf-8')
    (dataset / 'metadata_manifest.json').write_text('{}', 'utf-8')
    summary = dict(source_preview_dir=str(path), gold_dataset_created=True, gold_dataset_valid=True,
                   gold_dataset_path=str(dataset), total_count=5,
                   gold_source_contract_sha256=ready['gold_source_contract_sha256'])
    (path / 'export_summary.json').write_text(json.dumps(summary), 'utf-8')
    training = SimpleNamespace(_get_active_step4_operation_label=lambda: 'przygotowanie wariantu',
                               _set_step4_dataset_mode=Mock(), split_src_var=Mock())
    host.app._ensure_tab_loaded = Mock(return_value=training)
    if blocker == 'z4_busy':
        # Isolate the operation guard; the full artifact is validated in the Windows receipt.
        with patch('auto_annotation_tool.gui.z3_goldpack_ui.validate_gold_export_artifact_contract', return_value={'ok': True}):
            assert not cvat.open_current_export_in_z4(host)
    else:
        assert not cvat.open_current_export_in_z4(host)
        host.app._ensure_tab_loaded.assert_not_called()
    training._set_step4_dataset_mode.assert_not_called()
    training.split_src_var.set.assert_not_called()
    host.app.select_tab.assert_not_called()
    assert 'Nie przekazano zbioru' in host.pz3_export_result.cget('text')


@pytest.mark.parametrize('change', ['text', 'filter', 'population', 'missing_yaml', 'legacy', 'invalid'])
def test_main_action_never_reuses_a_changed_or_unconfirmed_export(native, tmp_path, change):
    root, host, _ = native
    path, _ = export_pool(host, tmp_path)
    host._ensure_dataset_tab_built(); host._select_subtab(host.tab_dataset)
    ready = host._get_step3_yolo_export_readiness_snapshot()
    dataset = tmp_path / 'dataset'; dataset.mkdir()
    (dataset / 'data.yaml').write_text('nc: 36\n', 'utf-8')
    (dataset / 'metadata_manifest.json').write_text('{}', 'utf-8')
    summary = dict(source_preview_dir=str(path), gold_dataset_created=True, gold_dataset_valid=True,
                   gold_dataset_path=str(dataset), total_count=5,
                   gold_source_contract_sha256=ready['gold_source_contract_sha256'],
                   selected_gold_export_sources=sorted(host._get_selected_gold_export_source_buckets()),
                   selected_gold_export_strategies=sorted(host._get_selected_gold_export_strategy_buckets()))
    (path / 'export_summary.json').write_text(json.dumps(summary), 'utf-8')
    host._refresh_pz3_dataset_mode_ui(); root.update()
    assert host.btn_yolo_gold_export.cget('text') == 'Przejdź do Z4'
    if change == 'text':
        host.preview_metadata['known']['characters'][0]['character'] = 'B'
        mark_preview_metadata_changed(host)
    elif change == 'filter':
        summary['selected_gold_export_sources'] = []
    elif change == 'population':
        summary['total_count'] = 4
    elif change == 'missing_yaml':
        (dataset / 'data.yaml').rename(dataset / 'moved.yaml')
    elif change == 'legacy':
        summary.pop('gold_source_contract_sha256')
    elif change == 'invalid':
        summary['gold_dataset_valid'] = False
    (path / 'export_summary.json').write_text(json.dumps(summary), 'utf-8')
    host._refresh_pz3_dataset_mode_ui(); root.update()
    assert host.btn_yolo_gold_export.cget('text') == 'Utwórz zbiór znaków'
    assert host.pz3_more_exports_menu.entrycget(1, 'state') == 'disabled'
