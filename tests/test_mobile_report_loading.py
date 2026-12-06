"""Native loading, source gating and stale-callback regressions on private data."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import threading
import time
import tkinter as tk

import pytest
import windows_dpi

windows_dpi.enable_windows_dpi_awareness()

from auto_annotation_tool import config
from auto_annotation_tool.session import SessionManager
from auto_annotation_tool.gui import z4_mobile_report_browser as gui
from auto_annotation_tool.gui.mobile_compare_review_gate import Verification
from auto_annotation_tool.gui.mobile_report_source_recovery import SourceLinkResult
from auto_annotation_tool.ranking.mobile_package_experiments import MobilePackageExperimentStore, MobileReportBundle
from test_mobile_phone_session_metadata import report


def pump(root, until=lambda: False, *, timeout=3):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        root.update()
        if until():
            return
        time.sleep(.005)
    assert until(), 'UI condition timed out'


def bundle(row):
    return MobileReportBundle(path=row.source_path, bundle_kind='test', bundle_schema='test',
        report=row, source_archive_sha256=row.source_archive_sha256, report_payload=row.raw,
        experiment_session=row.experiment_index)


@pytest.fixture(scope='module')
def native_root():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def host(tmp_path, monkeypatch, caplog, native_root):
    settings = SessionManager(tmp_path/'preferences.json')
    monkeypatch.setattr(config, 'SESSION', settings)
    monkeypatch.setattr(gui, 'SESSION', settings)
    monkeypatch.setattr(gui, 'CONFIG', NS(DIR_7_RANKINGS=tmp_path, DIR_7_RANKINGS_MOBILE_PACKAGES=tmp_path/'store'))
    rows = [report('PIERWSZY', key='one'), replace(report('DRUGI', key='two'), source_archive_sha256='b'*64)]
    store = MobilePackageExperimentStore(tmp_path/'store')
    store.reports = rows
    store.save()
    before = store.file_path.read_bytes()
    monkeypatch.setattr(gui, 'MobilePackageExperimentStore', lambda: store)
    monkeypatch.setattr(gui, 'inspect_report_status', lambda *args: (Verification('UNKNOWN', 'Nieustalona', ''), True, {}))
    monkeypatch.setattr(gui, 'restore_source', lambda row, path: SourceLinkResult('missing', 'Nie znaleziono pliku.', path=path))
    monkeypatch.setattr(gui, 'science_from_verified_bundle', lambda value: {'source_archive_sha256': value.source_archive_sha256})
    root = native_root
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    browsers = []
    def create(*, wait=True):
        browser = gui.MobileReportBrowser(NS(app=NS(root=root, palette={})), parent=root)
        browsers.append(browser)
        browser.window.geometry('1240x800+0+0')
        if wait:
            pump(root, lambda: browser.store is not None and not browser._list_status_pending)
        return browser
    yield NS(root=root, rows=rows, store=store, create=create, errors=errors)
    for browser in browsers:
        if not browser._closing:
            browser._request_close()
    root.update()
    assert not errors
    assert store.file_path.read_bytes() == before
    assert 'Nie udało się odświeżyć widoku raportów' not in caplog.text


def test_slow_index_and_review_checks_do_not_block_window_or_filter(host, monkeypatch):
    index_gate, status_gate = threading.Event(), threading.Event()
    index_started, status_started = threading.Event(), threading.Event()
    def load():
        index_started.set()
        assert index_gate.wait(8)
        return host.store
    def check(*args):
        status_started.set()
        assert status_gate.wait(8)
        return Verification('UNKNOWN', 'Nieustalona', ''), True, {}
    monkeypatch.setattr(gui, 'MobilePackageExperimentStore', load)
    monkeypatch.setattr(gui, 'inspect_report_status', check)
    try:
        started = time.monotonic()
        browser = host.create(wait=False)
        assert time.monotonic()-started < 2
        pump(host.root, index_started.is_set)
        pulse = []
        browser.window.after(1, lambda: pulse.append(True))
        pump(host.root, lambda: bool(pulse))
        assert browser.store is None and browser._list_loading
        index_gate.set()
        pump(host.root, lambda: browser.store is not None and status_started.is_set())
        assert len(browser.report_table.tree.get_children()) == 2
        assert browser._list_status_pending == 2
        browser.search_var.set('DRUGI')
        assert len(browser.report_table.tree.get_children()) == 1
        status_gate.set()
        pump(host.root, lambda: browser._list_status_pending == 0)
    finally:
        index_gate.set(); status_gate.set()


def test_source_check_has_stable_controls_and_does_not_ask_for_gt(host, monkeypatch):
    gate, started = threading.Event(), threading.Event()
    row = host.rows[0]
    def restore(*args):
        started.set()
        assert gate.wait(8)
        return SourceLinkResult('verified', 'SHA i sesja zgodne.', bundle(row), row.source_path)
    monkeypatch.setattr(gui, 'restore_source', restore)
    browser = host.create()
    try:
        browser._show_report(row)
        pump(host.root, started.is_set)
        assert browser._source_state_name() == 'loading'
        assert browser.btn_link_archive.winfo_ismapped()
        assert str(browser.btn_link_archive.cget('state')) == 'disabled'
        assert browser.science_panel.review_action_button.cget('state') == 'disabled'
        assert 'GT' not in browser.source_status_var.get()
        height = browser.source_strip.winfo_height()
        tab_y = browser.notebook.winfo_y()
        gate.set()
        pump(host.root, lambda: browser._source_state_name() == 'verified')
        assert browser.science_panel.review_action_button.cget('state') == 'normal'
        assert browser.source_strip.winfo_height() == height and browser.notebook.winfo_y() == tab_y
        browser.btn_link_archive.invoke()
        host.root.update()
        assert browser.notebook.index(browser.notebook.select()) == 3
        assert 'SHA-256' in browser.source_details_var.get()
    finally:
        gate.set()


@pytest.mark.parametrize('state', ['missing', 'invalid', 'mismatch', 'no_fingerprint'])
def test_source_failure_keeps_summary_but_blocks_review(host, monkeypatch, state):
    monkeypatch.setattr(gui, 'restore_source', lambda row, path: SourceLinkResult(state, 'Powód kontroli', path=path))
    browser = host.create()
    browser._show_report(host.rows[0])
    pump(host.root, lambda: browser._source_state_name() == state)
    assert browser.current_report.report_id == 'one' and browser.current_bundle is None
    assert browser.phone_note_text.get('1.0', 'end-1c') == 'PIERWSZY'
    assert browser.science_panel.review_action_button.cget('state') == 'disabled'
    assert browser.btn_link_archive.winfo_ismapped()
    assert 'Powód kontroli' in browser.source_details_var.get()
    if state == 'missing':
        assert browser.btn_link_archive.cget('text') == 'Wskaż plik…'


def test_late_source_result_cannot_overwrite_new_selection(host, monkeypatch):
    gate, started = threading.Event(), threading.Event()
    first, second = host.rows
    def restore(row, path):
        if row.report_id == first.report_id:
            started.set(); assert gate.wait(8)
            return SourceLinkResult('verified', 'OK', bundle(first), path)
        return SourceLinkResult('missing', 'Brak drugiego pliku', path=path)
    monkeypatch.setattr(gui, 'restore_source', restore)
    browser = host.create()
    try:
        browser._show_report(first)
        pump(host.root, started.is_set)
        browser._show_report(second)
        pump(host.root, lambda: browser._source_state_name() == 'missing')
        gate.set()
        pump(host.root, lambda: first.report_id in browser.bundle_by_report_id)
        assert browser.current_report.report_id == second.report_id and browser.current_bundle is None
        assert browser.phone_note_text.get('1.0', 'end-1c') == 'DRUGI'
        assert browser._source_state_name() == 'missing'
    finally:
        gate.set()


def test_old_list_generation_and_wrong_archive_do_not_restore_ready_state(host):
    browser = host.create()
    row = host.rows[0]
    key = browser._comparison_key(row)
    existing = browser._comparison_verification[key]
    browser._finish_report_statuses(browser._list_sequence-1, {key: (Verification('READY', 'Błędny stary wynik', ''), True, {})})
    assert browser._comparison_verification[key] is existing
    browser._remember_source_state(row, 'verified')
    browser._show_report(row, bundle(host.rows[1]))
    assert browser.current_bundle is None and browser.science_panel.review_action_button.cget('state') == 'disabled'


def test_manual_replacement_blocks_review_until_new_file_is_verified(host, monkeypatch):
    browser = host.create()
    row = host.rows[0]
    browser._show_report(row, bundle(row))
    assert browser.science_panel.review_action_button.cget('state') == 'normal'
    monkeypatch.setattr(gui, 'restore_source', lambda row, path: SourceLinkResult('mismatch', 'Inne SHA', path=path))
    monkeypatch.setattr(gui.messagebox, 'showwarning', lambda *args, **kwargs: None)
    browser._begin_source_recovery(row, 'another-file.alprsession', manual=True)
    assert browser.current_bundle is None and browser.science_panel.review_action_button.cget('state') == 'disabled'
    pump(host.root, lambda: browser._source_state_name() == 'mismatch')
    assert browser.current_report.source_archive_sha256 == row.source_archive_sha256
    assert browser.science_panel.review_action_button.cget('state') == 'disabled'


def test_hidden_details_are_lazy_and_invalidated_on_selection(host, monkeypatch):
    browser = host.create()
    calls = []
    monkeypatch.setattr(browser, '_populate_latency', lambda row, source: calls.append(row.report_id))
    browser._show_report(host.rows[0])
    host.root.update()
    assert calls == []
    browser.notebook.select(3)
    browser.technical_notebook.select(2)
    host.root.update()
    assert calls == ['one']
    browser._populate_visible_tab()
    assert calls == ['one']
    browser._show_report(host.rows[1])
    assert calls == ['one', 'two']


def test_narrow_layout_and_material_navigation_preserve_report(host):
    browser = host.create()
    browser._show_report(host.rows[0])
    for width, height in ((980, 680), (1240, 800), (1800, 960)):
        browser.window.geometry(f'{width}x{height}+0+0')
        host.root.update()
        for widget in (browser.material_gt_button, browser.presentation_nav, browser.source_strip,
                       browser.btn_link_archive, browser.notebook):
            assert widget.winfo_ismapped()
            assert widget.winfo_rootx() >= browser.window.winfo_rootx()
            assert widget.winfo_rootx()+widget.winfo_width() <= browser.window.winfo_rootx()+browser.window.winfo_width()+1
        assert browser.btn_link_archive.winfo_width() >= browser.btn_link_archive.winfo_reqwidth()
        assert browser.report_table.tree.xview() == (0.0, 1.0)
        assert browser._reports_nav_mark.cget('bg') == browser.accent
    browser.material_gt_button.invoke(); host.root.update()
    assert browser.material_workspace.winfo_ismapped() and not browser.report_workspace.winfo_ismapped()
    assert browser._materials_nav_mark.cget('bg') == browser.accent
    browser.reports_nav.invoke(); host.root.update()
    assert browser.report_workspace.winfo_ismapped() and browser.current_report.report_id == 'one'


def test_close_discards_queued_ui_callbacks(host):
    browser = host.create()
    calls = []
    assert browser._run_on_ui(lambda: calls.append(True))
    browser._request_close()
    host.root.update()
    assert not browser._run_on_ui(lambda: calls.append(False))
    assert calls == []
