"""Stage I — real Tk controls, immutable examples and presentation of the engine verdict."""
import hashlib
import json
import tkinter as tk
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from auto_annotation_tool.gui import z4_pz1_copy as words
from auto_annotation_tool.gui import z4_pz1_help as help_ui
from auto_annotation_tool.gui import z4_dataset_builder as builder
from auto_annotation_tool.gui import z4_procedural_plan as controller
from auto_annotation_tool.gui.z4_pz1_composition_view import metrics
from auto_annotation_tool.gui.z4_quality_measurements import display_pair, failure_text
from auto_annotation_tool.gui.z4_shared_ui import _step4_route_panel_copy
from auto_annotation_tool.cvat_tools.source_resolver import resolve_xml_images
from auto_annotation_tool.training.dataset_augmentation import _validate_geometry_quad
from auto_annotation_tool.training.pz1_protocol import SYNTHETIC
from test_pz1_funnel import mt_fixture
from test_pz1_procedural_stage3b2a import real_fixture
from test_pz1_protocol_ui import make_native_host, pump
from test_pz1_semantic_ui import close


def widgets(parent):
    for w in parent.winfo_children():
        yield w
        yield from widgets(w)


@pytest.mark.parametrize('n,images,objects', [
    (0, '0 obrazów', '0 oznaczonych obiektów'),
    (1, '1 obraz', '1 oznaczony obiekt'),
    (2, '2 obrazy', '2 oznaczone obiekty'),
    (3, '3 obrazy', '3 oznaczone obiekty'),
    (5, '5 obrazów', '5 oznaczonych obiektów'),
    (12, '12 obrazów', '12 oznaczonych obiektów'),
    (22, '22 obrazy', '22 oznaczone obiekty'),
    (None, '— obrazów', '— oznaczonych obiektów'),
])
def test_mt_material_count_forms(n, images, objects):
    status = words.mt_source_status(dict(matched=n, object_count=n, scene_classification={}))
    assert status == (f'Materiał źródłowy: {images} · {objects}. '
                      'Klasyfikacja scen: nie zapisano. Nie zapisano grup obrazów.')


def test_mt_object_count_is_not_plate_count(tmp_path):
    # The source resolver counts boxes and polygons before the YOLO Pose label filter.
    xml = tmp_path/'annotations.xml'
    xml.write_text('<annotations><image name="frame.png" width="32" height="32">'
                   '<polygon label="plate" points="1,1;15,1;15,9;1,9"/>'
                   '<box label="vehicle" xtl="0" ytl="0" xbr="31" ybr="31"/>'
                   '</image></annotations>', encoding='utf-8')
    Image.new('RGB', (32,32)).save(tmp_path/'frame.png')
    source = resolve_xml_images(xml)
    assert source['object_count'] == 2
    assert '1 obraz · 2 oznaczone obiekty.' in words.mt_source_status(source)


def test_mt_classification_and_group_records_are_independent():
    data = dict(population_sha256=['a','b','c'], classification_by_sha256={'a':'REVIEWED'})
    def status():
        return words.mt_source_status(dict(matched=3,object_count=1,scene_classification=data))
    assert 'Klasyfikacja scen: 1/3' in status() and 'Nie zapisano grup obrazów.' in status()
    data['groups_by_sha256'] = {}
    assert 'Zapisane grupy obrazów: 0.' in status()
    data['groups_by_sha256'] = {'a':{'dataset_group':'x'}, 'b':{'dataset_group':'x'},
                                  'c':{'session_group':'x'}}
    assert 'Klasyfikacja scen: 1/3' in status() and 'Zapisane grupy obrazów: 2.' in status()
    data['groups_by_sha256'] = None
    assert 'Zapisane grupy obrazów: —.' in status()
    assert 'Klasyfikacja scen: —. Zapisane grupy obrazów: —.' in words.mt_source_status({})


def test_mt_description_is_limited_to_free_mode():
    free = _step4_route_panel_copy(False)
    assert free['plate_desc'] == words.MT_DESCRIPTION == (
        'YOLO Pose. Wybierz plik XML i odpowiadający mu katalog obrazów albo zapisany dataset. '
        'Po wyborze XML program spróbuje znaleźć katalog obrazów.')
    assert 'wycinków fotografii' in free['char_desc']
    assert 'zatwierdzonych anotacji tablic' in _step4_route_panel_copy(True)['plate_desc']
    assert words.LABELS['mt_split'] == 'Materiał źródłowy'
    assert 'nie są rozdzielane między TRAIN, VAL i TEST' in words.HELP['mt_split']


def test_mt_source_help_explains_both_status_fields(tmp_path, monkeypatch):
    root = tk.Tk()
    try:
        host = make_native_host(root, tmp_path/'workspace', monkeypatch)
        host._set_step4_dataset_mode('plate', show_locked_message=False)
        pump(root)
        anchor = host._pz1_mt_source.help_icon
        anchor.invoke()
        win = anchor.card
        root.update()
        assert win.title() == words.LABELS['mt_split']
        labels = [w for w in widgets(win) if w.winfo_class() == 'TLabel']
        assert [name for name, _ in words.MT_SOURCE_TERMS] == ['Klasyfikacja scen', 'Grupy obrazów']
        for column in zip(*words.MT_SOURCE_TERMS):
            cells = [w for w in labels if w.cget('text') in column]
            assert len(cells) == 2 and cells[0].winfo_rootx() == cells[1].winfo_rootx()
            assert all(w.winfo_width() >= w.winfo_reqwidth() for w in cells)
        assert win.viewport.winfo_ismapped()
        win.destroy()
        host._set_step4_dataset_mode('char', show_locked_message=False)
        pump(root)
        host._pz1_split_hint.invoke()
        other = host._pz1_split_hint.card
        texts = [w.cget('text') for w in widgets(other) if w.winfo_class() == 'TLabel']
        assert not any(name in texts for name, _ in words.MT_SOURCE_TERMS)
    finally:
        close(root)


def test_share_precision_keeps_boundary_and_missing_data_distinct():
    key = 'min_contrasting_fraction'
    assert display_pair(314/385, .8156, key) == ('81,5584%', '81,5600%', '')
    # Stay below the next four-place rounding boundary, also with binary floats.
    close_limit = .81558445
    assert 314/385 < close_limit
    assert display_pair(314/385, close_limit, key) == ('81,5584%', '81,5584%', words.SHARE_ROUNDING)
    assert display_pair(.8156, .8156, key) == ('81,56%', '81,56%', '')
    assert display_pair(None, .8156, key) == ('—', '81,56%', '')
    assert display_pair(0, .8, key) == ('0%', '80%', '')
    failure = dict(code='CONTRAST_FRACTION', character='F', actual=314/385, required=.8156)
    reason = failure_text(failure)
    assert '81,5584%' in reason and '81,5600%' in reason
    assert words.SHARE_ROUNDING in failure_text(dict(failure, required=close_limit))


def test_offline_examples_have_one_scene_and_a_real_control_outline():
    source = json.loads((help_ui.EXAMPLES/'SOURCES.json').read_text('utf-8'))
    info = source['mt']
    assert info['author'] and info['license'] and info['source_sha256']
    for name, sha in info['hashes'].items():
        assert hashlib.sha256((help_ui.EXAMPLES/name).read_bytes()).hexdigest() == sha
    with Image.open(help_ui.EXAMPLES/'mt_original.png') as a, Image.open(help_ui.EXAMPLES/'mt_brightness.png') as b:
        assert a.size == b.size == tuple(info['preview_size'])
        original, changed = np.asarray(a).astype(int), np.asarray(b).astype(int)
        delta = (changed-original)[changed < 255]
        assert delta.min() == delta.max() > 0
    pts = np.asarray(info['outline_xy'])
    _validate_geometry_quad(pts, *info['preview_size'], where='example')
    with pytest.raises(ValueError):
        _validate_geometry_quad(pts[[0,1,3,2]], *info['preview_size'], where='example')
    histogram = source['histogram']
    assert histogram['counts']['N'] == 20 and histogram['increment']['N'] == 10


def test_mt_validation_keeps_zero_and_missing_split_diagnostics(tmp_path, monkeypatch):
    root = tk.Tk()
    root.withdraw()
    try:
        source = mt_fixture(tmp_path/'base')
        host = SimpleNamespace(creator_ready_dataset_var=tk.StringVar(root,value=str(source)),
                               creator_aug_extra_var=tk.StringVar(root,value='0'),
                               _get_dataset_split_image_counts=lambda _: dict(train=1,val=0,test=1))
        invalid = builder._resolve_ready_plate_dataset_source(host)
        assert not invalid['ok'] and words.MT_INCOMPLETE in invalid['message']
        assert 'VAL 0' in invalid['message']
        messages = []
        monkeypatch.setattr(builder.messagebox,'showinfo',lambda title,text,**kw:messages.append((title,text)))
        builder._open_step4_augmentation_modal(host,'plate')
        assert messages == [(words.LABELS['mt_effects'], words.MT_EFFECTS_DISABLED)]
    finally:
        close(root)


@pytest.mark.parametrize('size,scale', [('1366x768', 96/72), ('1366x768', 120/72), ('1649x928', 144/72)])
def test_mt_axes_survive_long_values_and_messages(tmp_path, monkeypatch, size, scale):
    root = tk.Tk()
    errors = []
    root.report_callback_exception = lambda t, e, tb: errors.append(str(e))
    try:
        root.tk.call('tk', 'scaling', scale)
        root.geometry(size)
        host = make_native_host(root, tmp_path/'workspace', monkeypatch)
        host._set_step4_dataset_mode('plate', show_locked_message=False)
        pump(root)
        assert host.step4_plate_route_desc_lbl.cget('text') == words.MT_DESCRIPTION
        assert host.step4_plate_route_card.winfo_height() == host.step4_char_route_card.winfo_height()
        for label in (host.step4_plate_route_desc_lbl,host.step4_char_route_desc_lbl):
            assert label.winfo_height() >= label.winfo_reqheight()
        assert host._pz1_mt_split_text.cget('text').endswith(' · grupy obrazów')
        host.ds_status.configure(text=words.mt_source_status(dict(matched=22,object_count=12,scene_classification={})))
        pump(root,.18)
        assert host.ds_status.winfo_reqwidth() <= host.ds_status.master.winfo_width()
        assert host.ds_status.winfo_rootx()+host.ds_status.winfo_width() < host.btn_step4_create.winfo_rootx()
        source = mt_fixture(tmp_path/'base')
        host.creator_source_mode_var.set('ready')
        host.creator_ready_dataset_var.set(str(source))
        host._on_creator_source_mode_change()
        pump(root)
        field, action = host._pz1_mt_count, host._pz1_mt_effects
        group = field.master
        hint = next(w for w in widgets(group) if isinstance(w,help_ui.Hint) and w.key=='mt_effects')
        headers = [w for w in group.winfo_children() if w.grid_info().get('row') == 0]
        assert len(headers) == 3
        assert headers[2].cget('text') == words.LABELS[hint.key] == 'Efekty obrazu'
        reference = None
        for n in ('0','2','0','100000','100001'):
            host.creator_aug_extra_var.set(n)
            host._refresh_dataset_creator_cta_state()
            pump(root,.18)
            if n == '100000':
                host._pz1_mt_effect_text.configure(text=words.MT_NO_EXTRA * 8)
                root.update()
            axes = [(w.winfo_rootx(), w.winfo_width()) for w in (*headers,field,action,hint)]
            reference = reference or axes
            assert axes == reference
            assert headers[1].winfo_rootx()+headers[1].winfo_width() == field.winfo_rootx()+field.winfo_width()
            assert headers[2].winfo_rootx() == action.winfo_rootx()
            assert hint.winfo_rootx()-action.winfo_rootx()-action.winfo_width() == metrics(group)['gap']
            if n in ('0','2'):
                assert action.instate(['disabled']) == (n == '0')
            assert host.btn_saved_dataset_browser.winfo_height() == host.btn_step4_next.winfo_height()
        assert not errors
    finally:
        close(root)


@pytest.mark.parametrize('scale', [96/72, 120/72, 144/72])
def test_saved_result_actions_share_one_gap(tmp_path, monkeypatch, scale):
    root = tk.Tk()
    try:
        root.tk.call('tk','scaling',scale)
        root.geometry('1366x768')
        host = make_native_host(root,tmp_path/'workspace',monkeypatch)
        source = real_fixture(tmp_path/'saved')
        host.split_src_var.set(str(source))
        pump(root)
        controller.remember_result(host,source,dict(train=1,val=1,test=1))
        host._refresh_dataset_split_cta_state()
        pump(root)
        buttons = [host._pz1_details_button, host._pz1_result_preview, host.btn_step4_split]
        assert [w.cget('text') for w in buttons] == [
            'Szczegóły datasetu…', 'Przeglądaj dataset', 'Dodaj obrazy do TRAIN']
        assert all(w.winfo_ismapped() and w.winfo_width() >= w.winfo_reqwidth() for w in buttons)
        assert len({(w.winfo_width(),w.winfo_height(),w.winfo_rooty()) for w in buttons}) == 1
        for left,right in zip(buttons,buttons[1:]):
            assert right.winfo_rootx()-left.winfo_rootx()-left.winfo_width() == metrics(root)['gap']
        assert host.split_status.winfo_rootx()+host.split_status.winfo_width() <= buttons[0].winfo_rootx()
    finally:
        close(root)


def test_contextual_help_respects_the_current_protocol(tmp_path, monkeypatch):
    root = tk.Tk()
    root.geometry('1366x768')
    try:
        host = make_native_host(root,tmp_path/'workspace',monkeypatch)
        pump(root)
        assert host._pz1_split_hint.key == 'split'
        host.split_src_var.set(str(real_fixture(tmp_path/'source')))
        pump(root)
        assert host._pz1_split_hint.key == 'saved_split'
        assert host._pz1_split_button.cget('text') == words.LABELS['saved_split']
        assert host._pz1_balance_hint.key == 'balance'
        assert host._pz1_qc_note.cget('text') == words.QC_CROPS
        host._pz1_protocol_var.set(SYNTHETIC)
        controller.switch_protocol(host)
        pump(root)
        assert host._pz1_qc_note.cget('text') == words.QC_PLATES
        assert 'wycinki' not in words.HELP[host._pz1_balance_hint.key]
        assert host._pz1_balance_hint.key == 'balance_procedural'
        assert any(isinstance(w,help_ui.Hint) and w.key=='generator' for w in widgets(host.frame))
        assert words.LABELS['generator'] != words.LABELS['procedural']
        assert words.LABELS['mt_prep'] == words.SECTIONS[1].split('. ',1)[1]
        assert words.LABELS['mt_split'] == words.SECTIONS[0].split('. ',1)[1]
    finally:
        close(root)
