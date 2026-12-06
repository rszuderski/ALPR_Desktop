"""Native Tk checks of the free Z3 presentation; research data remain isolated."""
import copy
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import tkinter as tk
from PIL import Image

from auto_annotation_tool.gui import z3_extraction_tab_ui as extraction
from auto_annotation_tool.gui import z3_cvat_tab_ui as cvat
from auto_annotation_tool.gui import z3_preview_run_browser as browser


@pytest.fixture
def native(tmp_path, request):
    from auto_annotation_tool.gui.tab_character_annotation import CharacterAnnotationTab
    from auto_annotation_tool.gui import z3_init_runtime as init
    from auto_annotation_tool.gui.app_theme_definitions import get_theme_palette
    root = tk.Tk()
    scale = root.tk.call('tk', 'scaling')
    root.tk.call('tk', 'scaling', 120 / 72)  # 125% layout, not a claim about physical monitor DPI
    root.geometry('1536x820+0+0')
    root.title('ALPR — odbiór Z3 na kopii danych')
    errors = []
    session = {}
    if getattr(request, 'param', '') == 'restore_crops':
        saved, _ = fixture_plates(tmp_path)
        session['char_preview_dir'] = str(saved)
    root.report_callback_exception = lambda *args: errors.append(str(args[1]))
    try:
        with ExitStack() as stack:
            for name in ('_save_local_setting', '_on_app_close', '_clear_project_bound_session_values',
                         '_persist_step3_extract_state', '_sync_campaign_step3_artifact_registry',
                         '_mark_startup_ui_ready', '_force_save_all'):
                stack.enter_context(patch.object(CharacterAnnotationTab, name, Mock()))
            stack.enter_context(patch.object(CharacterAnnotationTab, '_load_local_session', return_value=session))
            stack.enter_context(patch.object(init, '_ensure_ocr_presets_dir_with_legacy_copy', return_value=(tmp_path, tmp_path)))
            stack.enter_context(patch.object(init.CAMPAIGN, 'get_active_project_name',
                return_value='retained-project' if getattr(request, 'param', '')=='retained_project' else ''))
            stack.enter_context(patch.object(init.CAMPAIGN, 'get_current_iteration_num', return_value=1))
            stack.enter_context(patch.object(browser, 'collect_free_preview_run_candidates', return_value=[]))
            app = SimpleNamespace(root=root, palette=get_theme_palette(), campaign_free_mode=True,
                                  tabs={}, update_status=Mock(), select_tab=Mock())
            host = CharacterAnnotationTab(root, app)
            host.frame.pack(fill='both', expand=True)
            host._get_preferred_z2_source_candidate = Mock(return_value={})
            host._use_z2_source_on_demand = Mock(return_value=False)
            root.update()
            yield root, host, errors
            assert not errors, errors
    finally:
        for callback in root.tk.splitlist(root.tk.call('after', 'info')):
            root.tk.call('after', 'cancel', callback)
        root.tk.call('tk', 'scaling', scale)
        root.destroy()


def choose(root, host, index):
    (host.extract_entry_z2_btn, host.extract_entry_xml_btn, host.extract_entry_saved_btn)[index].invoke()
    root.update()
    assert not hasattr(host, 'extract_source_choice')
    primary = host.extract_preview_run_use_btn if index == 2 else host.btn_extract
    assert bool(primary.winfo_ismapped()) == host._free_source_details
    assert bool(host.extract_entry_cards_frame.winfo_ismapped()) != host._free_source_details
    assert not host.extract_main_nav_panel.winfo_ismapped()
    assert not host.extract_step_nav_row.winfo_ismapped()


def fixture_plates(tmp_path):
    path = tmp_path / 'saved_plates'
    (path / 'images').mkdir(parents=True)
    metadata = {
        'plate-a': {'status': 'perfect', 'image_preparation': {'profile': 'android_mz_single_row_v1'},
                    'characters': [{'char': 'A', 'bbox': [3, 3, 15, 25], 'confidence': 1.0}],
                    'gold_state': {'approved': True, 'excluded': False}},
        'plate-b': {'status': 'unknown', 'characters': []},
    }
    for pid in metadata:
        Image.new('RGB', (120, 32), (190, 190, 190)).save(path / 'images' / f'{pid}.png')
    (path / 'metadata.json').write_text(json.dumps(metadata), 'utf-8')
    return path, metadata


def test_restored_tiles_are_static_and_saved_list_refreshes_on_entry(native):
    root, host, _ = native
    cards = [*host._extract_entry_cards.values(), host._free_saved_source_card]
    assert len(cards) == 3
    for parts in cards:
        assert parts['frame'].winfo_ismapped()
        for key in ('frame', 'badge', 'title', 'desc'):
            assert not parts[key].bind('<Button-1>')
        assert int(parts['desc'].cget('wraplength')) <= parts['frame'].winfo_width() - 28
    assert 'zapisanymi anotacjami znaków' in cards[2]['desc'].cget('text')
    with patch.object(browser, 'collect_free_preview_run_candidates', return_value=[]) as collect:
        choose(root, host, 2)
        assert 'metadata.json' in host.extract_saved_format_lbl.cget('text')
        assert 'images' in host.extract_saved_format_lbl.cget('text')
        assert collect.call_count == 1
        assert not host.extract_preview_run_refresh_btn.winfo_ismapped()
        extraction.refresh_free_extract_view(host)
        root.update()
        assert collect.call_count == 1
        host.extract_change_source_btn.invoke()
        root.update()
        assert all(parts['frame'].winfo_ismapped() for parts in cards)


def test_three_sources_one_action_and_no_empty_ready(native, tmp_path):
    root, host, _ = native
    choose(root, host, 0)
    assert host.btn_extract.cget('text') == 'Wyodrębnij tablice'
    assert host.btn_extract.instate(['disabled'])
    assert 'Brak dostępnych' in host._extract_entry_cards['continue']['desc'].cget('text')
    assert 'Gotowy' not in host.ext_status.cget('text')
    assert not host.annotation_run_dir_entry.winfo_ismapped()
    assert not host.extract_profile_row.winfo_ismapped()
    choose(root, host, 1)
    assert host.xml_path_entry.winfo_ismapped() and host.images_dir_entry.winfo_ismapped()
    assert host.btn_extract.instate(['disabled'])
    # A validated source uses the existing extraction command, not a new processor.
    host._extract_last_source_binding_result = {'ok': True}
    host._run_extraction = Mock()
    host._refresh_extract_action_state()
    host.btn_extract.invoke()
    host._run_extraction.assert_called_once()
    host._is_extract_preview_ready_fast = lambda: True
    host._is_extract_preview_ready = lambda: True
    host._get_extract_preview_ready_count = lambda: 2
    host.go_to_substep_2 = Mock()
    host._refresh_extract_action_state()
    assert host.btn_extract.cget('text') == 'Przejdź do PZ2'
    host.btn_extract.invoke()
    host.go_to_substep_2.assert_called_once()
    choose(root, host, 2)
    assert not host.xml_path_entry.winfo_ismapped()
    assert not host.extract_profile_row.winfo_ismapped()
    assert host.extract_preview_run_combo.winfo_ismapped()
    assert host.extract_preview_run_use_btn.cget('text') == 'Przejdź do PZ2'
    assert host.extract_preview_run_use_btn.instate(['disabled'])
    path, metadata = fixture_plates(tmp_path)
    before = (path / 'metadata.json').read_bytes()
    host._open_detection_subtab_with_preview = Mock(return_value=True)
    with patch.object(browser.filedialog, 'askdirectory', return_value=str(path)):
        host.extract_preview_run_external_btn.invoke()
    host._open_detection_subtab_with_preview.assert_not_called()
    root.update()
    assert not hasattr(host, 'extract_applied_profile_lbl')
    assert host.extract_saved_counts_lbl.cget('text') == 'Tablice: 2 · Zatwierdzone: brak zapisu · Znaki: 1'
    assert host._extract_preview_run_photo_refs
    host.extract_preview_run_use_btn.invoke()
    host._open_detection_subtab_with_preview.assert_called_once_with(path, force_reload=True)
    assert (path / 'metadata.json').read_bytes() == before
    assert host.extract_preview_run_use_btn.winfo_rooty() + host.extract_preview_run_use_btn.winfo_height() <= root.winfo_rooty() + root.winfo_height()


@pytest.mark.parametrize('native', ['restore_crops'], indirect=True)
def test_current_pz2_material_does_not_preselect_browser_or_show_historical_preview(native, tmp_path):
    root, host, _ = native
    assert host._free_source_index == 2
    assert host.extract_entry_cards_frame.winfo_ismapped()
    assert not host._extract_preview_run_photo_refs
    choose(root, host, 2)
    assert Path(host.preview_dir_var.get()) == tmp_path / 'saved_plates'
    assert not host.extract_profile_row.winfo_ismapped()
    assert not host.extract_preview_run_var.get()
    assert not host._extract_preview_run_photo_refs
    assert host.extract_preview_run_use_btn.instate(['disabled'])
    host._use_z2_source_on_demand.assert_not_called()


def test_pz3_empty_available_filters_cvat_and_saved_summary(native, tmp_path):
    root, host, _ = native
    host._ensure_dataset_tab_built()
    host._select_subtab(host.tab_dataset)
    root.update()
    assert 'Brak wyodrębnionych' in host.pz3_compact_summary.cget('text')
    assert not host.pz3_dataset_grid.winfo_ismapped()
    assert not host.pz3_scope_toggle.winfo_ismapped()
    assert not host.btn_yolo_gold_export.winfo_ismapped()
    host.btn_back_to_detect.invoke()
    root.update()
    assert host.extract_entry_cards_frame.winfo_ismapped()
    path, metadata = fixture_plates(tmp_path)
    host.preview_dir_var.set(str(path))
    host.preview_metadata = metadata
    # Canonical eligibility is exercised in the export-gate tests; this UI test varies its result.
    readiness = dict(ok=True, selected_plate_count=1, selected_char_count=1, gold_source_contract_sha256='current')
    host._get_step3_yolo_export_readiness_snapshot = lambda **_: dict(readiness)
    host._select_subtab(host.tab_dataset)
    host._refresh_pz3_dataset_mode_ui()
    root.update()
    assert 'gotowe do eksportu: 1' in host.pz3_compact_summary.cget('text')
    assert 'pominięte: 1' in host.pz3_compact_summary.cget('text')
    assert host.btn_yolo_gold_export.winfo_ismapped() and not host.btn_yolo_gold_export.instate(['disabled'])
    assert not host.btn_char_classifier_export.winfo_ismapped()
    assert host.pz3_dataset_grid.winfo_ismapped()
    assert host.pz3_status_shell.winfo_ismapped()
    assert 'Do eksportu: 1 tablic' in host.readiness_console.cget('text')
    assert host.gold_export_filters_lf.winfo_ismapped()
    assert host.gold_export_sources_lf.winfo_ismapped()
    host.pz3_cvat_toggle.invoke(); root.update()
    assert host.pz3_cvat_toggle.winfo_width() < host.pz3_optional_cvat_lf.winfo_width() / 2
    assert host.btn_cvat_export.winfo_ismapped()
    # Both CVAT directions share a disclosure, no nested clickable cards.
    assert host.pz3_cvat_import_section.winfo_ismapped()
    assert not host._pz3_cvat_import_card['frame'].winfo_ismapped()
    assert not host._pz3_review_card['frame'].winfo_ismapped()
    host.pz3_cvat_toggle.invoke()
    readiness.update(ok=False, message='Brak zatwierdzonych ramek znaków.')
    host._refresh_pz3_dataset_mode_ui(); root.update()
    assert host.btn_yolo_gold_export.instate(['disabled'])
    assert 'Brak zatwierdzonych' in host.pz3_compact_summary.cget('text')
    output = tmp_path / 'dataset'; output.mkdir()
    # Display-state fixture only; the handoff separately validates the full artifact.
    (output / 'data.yaml').write_text('nc: 36\n', 'utf-8')
    (output / 'metadata_manifest.json').write_text('{}', 'utf-8')
    summary = dict(source_preview_dir=str(path), gold_dataset_created=True, gold_dataset_valid=True,
                   gold_dataset_path=str(output), exportable_plate_count=1, exportable_char_count=1,
                   gold_source_contract_sha256='earlier')
    (path / 'export_summary.json').write_text(json.dumps(summary), 'utf-8')
    host._refresh_pz3_dataset_mode_ui(); root.update()
    assert 'Zapisany wcześniej' in host.pz3_export_result.cget('text')
    assert 'zmienił się' in host.pz3_export_result.cget('text')
    summary['gold_source_contract_sha256'] = 'current'
    (path / 'export_summary.json').write_text(json.dumps(summary), 'utf-8')
    readiness['ok'] = True
    host._refresh_pz3_dataset_mode_ui(); root.update()
    assert 'Utworzony zbiór: 1 tablic, 1 znaków.' in host.pz3_export_result.cget('text')
    assert not hasattr(host, 'pz3_z4_btn')
    assert host.btn_yolo_gold_export.cget('text') == 'Przejdź do Z4'
    assert host.pz3_more_exports_menu.entrycget(1, 'state') == 'normal'
    readiness['gold_source_contract_sha256'] = 'edited'
    host._refresh_pz3_dataset_mode_ui(); root.update()
    assert host.btn_yolo_gold_export.cget('text') == 'Utwórz zbiór znaków'
    (tmp_path / 'native_receipt.json').write_text(json.dumps(dict(window=[root.winfo_width(), root.winfo_height()],
        tk_scaling=float(root.tk.call('tk', 'scaling')), three_sources=True, missing_material=True,
        pz3_before_after=True, native_controls=True, physical_dpi_claim=False), indent=2), 'utf-8')


def test_profile_is_recorded_not_inferred():
    assert 'brak zapisu' in browser.preparation_profile_text({'metadata': {'x': {'width': 256, 'height': 64}}})
    assert 'Dotychczasowe' in browser.preparation_profile_text({'metadata': {'x': {'image_preparation': {'profile': 'pz1_legacy_v1'}}}})


def test_campaign_does_not_install_free_presentation():
    host = SimpleNamespace(app=SimpleNamespace(campaign_free_mode=False), _step3_linear_mode=True)
    with patch('auto_annotation_tool.gui.z3_paths.CAMPAIGN.get_active_project_name', return_value='project'):
        extraction._install_free_source_view(host)
        cvat._install_free_pz3_view(host)
    assert not hasattr(host, 'extract_source_choice')
    assert not hasattr(host, 'pz3_scope_toggle')


def test_same_tab_restores_project_layout_and_returns_to_free(native):
    root, host, _ = native
    host._get_preferred_step3_preview_dir = Mock(return_value='')
    host._ensure_dataset_tab_built()
    host._select_subtab(host.tab_dataset); root.update()
    with patch('auto_annotation_tool.gui.z3_paths.CAMPAIGN.get_active_project_name', return_value='project'):
        host.app.campaign_free_mode = False
        host._step3_linear_mode = True
        host._refresh_extract_workflow_ui()
        host._refresh_pz3_dataset_mode_ui()
        host._refresh_pz3_cards_ui()
        root.update_idletasks()
        assert not host.pz3_scope_toggle.winfo_ismapped()
        assert host.pz3_status_shell.winfo_ismapped()
        assert host.pz3_dataset_grid.winfo_ismapped()
        assert not host._free_source_active
    host.app.campaign_free_mode = True
    host._step3_linear_mode = False
    host._refresh_extract_workflow_ui()
    host._refresh_pz3_dataset_mode_ui()
    root.update()
    assert host._free_pz3_active and host._free_source_active
    assert not host.pz3_dataset_grid.winfo_ismapped()
    assert 'Brak wyodrębnionych' in host.pz3_compact_summary.cget('text')
    host._select_subtab(host.tab_extract); root.update()
    assert host.extract_entry_cards_frame.winfo_ismapped()
    assert host._free_saved_source_card['frame'].winfo_ismapped()
