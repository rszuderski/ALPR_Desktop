from types import SimpleNamespace

from auto_annotation_tool.gui import z2_manifest_runtime as runtime
from auto_annotation_tool.gui import resource_list_presentation as presentation


def test_pending_cells_do_not_rebuild_approval_union_or_verify_rasters():
    host = SimpleNamespace(_preview_approved_filenames={'accepted.jpg'},
                           _campaign_pending_approved_filenames=set())
    for i in range(10616):
        assert not runtime._preview_annotation_is_explicitly_approved(
            host, SimpleNamespace(filename=f'pending-{i}.jpg'))
        assert not runtime._preview_annotation_is_explicitly_approved(
            host, SimpleNamespace(filename=f'pending-{i}.jpg'), approved_names={'accepted.jpg'})


def test_narrow_list_preserves_five_digit_ordinals_and_protected_destinations():
    from auto_annotation_tool.gui.z2_image_listbox import column_widths
    for width in (400,620):
        sizes=column_widths(width,(8,23,34,19,16),(48,0,0,0,80))
        assert abs(sum(sizes)-width)<.01
        assert sizes[0]>=48 and sizes[4]>=80


def test_approved_set_only_validates_candidates(monkeypatch):
    monkeypatch.setattr(runtime, '_get_campaign_hidden_project_approved_filenames_runtime', lambda host: {'hidden.jpg'})
    names = ['ok.jpg', 'invalid.jpg', 'hidden.jpg', 'flag.jpg']
    annotations = [SimpleNamespace(filename=n, _approved_for_training=n == 'flag.jpg') for n in names]
    annotations += [SimpleNamespace(filename=f'pending-{i}.jpg') for i in range(10616)]
    checked = []
    host = SimpleNamespace(current_annotations=annotations,
        _get_preview_approved_filenames_base=lambda: {'ok.jpg', 'invalid.jpg', 'hidden.jpg'},
        _preview_annotation_can_be_approved_for_export=lambda ann: checked.append(ann.filename) or ann.filename != 'invalid.jpg')
    assert runtime._get_preview_approved_filenames(host) == {'ok.jpg', 'flag.jpg'}
    assert set(checked) == {'ok.jpg', 'invalid.jpg', 'flag.jpg'}


def test_search_rejects_nonmatching_names_before_geometry_checks(monkeypatch):
    monkeypatch.setattr(presentation, 'photo_index', lambda host: {'sha.jpg': {'name_display': '01626.jpg'}})
    def unexpected(*args, **kwargs):
        raise AssertionError('Geometry/approval accessed for a nonmatching search row')
    monkeypatch.setattr(presentation, 'describe', unexpected)
    host = SimpleNamespace(_resource_list_filters=[SimpleNamespace(get=lambda v=v: v)
        for v in ('missing-name', 'Wszystkie', 'Wszystkie', 'Wszystkie')])
    assert not presentation.matches(host, SimpleNamespace(filename='sha.jpg', detections=[]))


def test_zero_counter_version_reuses_statistics_on_selection():
    from auto_annotation_tool.gui.z2_run_io_runtime import _get_current_preview_plate_count_state
    ann = SimpleNamespace(filename='image.jpg', detections=[object()])
    host = SimpleNamespace(current_annotations=[ann], _preview_counter_version=0,
        _preview_approval_version=0, _preview_approved_filenames=set(),
        _campaign_pending_approved_filenames=set(),
        _get_plate_detections=lambda ann: ann.detections,
        _get_preview_approved_filenames=lambda: set(),
        _preview_annotation_is_explicitly_approved=lambda ann, **kwargs: False)
    first = _get_current_preview_plate_count_state(host)
    host._get_plate_detections = lambda ann: (_ for _ in ()).throw(AssertionError('Recount on selection'))
    assert _get_current_preview_plate_count_state(host) is first


def test_geometry_edit_keeps_campaign_resource_counters_visible():
    from auto_annotation_tool.gui.z2_gt_review import schedule_annotation_state_refresh
    jobs=[];calls=[]
    host=SimpleNamespace(frame=SimpleNamespace(after_idle=lambda callback: jobs.append(callback) or 1),
        _is_free_mode_session_context=lambda:False,
        _refresh_preview_list_summary=lambda:calls.append('list'),
        _refresh_step2_action_states=lambda:calls.append('campaign'),
        _refresh_free_mode_manual_right_panel=lambda:(_ for _ in ()).throw(AssertionError('Free panel hides campaign counters')),
        _set_plate_annotation_export_button_state=lambda:calls.append('export'))
    schedule_annotation_state_refresh(host)
    schedule_annotation_state_refresh(host)
    assert len(jobs)==1
    jobs[0]()
    assert calls==['list','campaign','export']


def test_identity_cache_invalidates_for_raster_and_manifest_changes(tmp_path, monkeypatch):
    from auto_annotation_tool.gui.z2_view_loading import verified_image_identity
    from auto_annotation_tool.campaign_manager import CAMPAIGN
    raster = tmp_path / 'image.jpg'; raster.write_bytes(b'original')
    manifest = tmp_path / 'manifest.json'; manifest.write_text('{}')
    calls = []
    monkeypatch.setattr(CAMPAIGN, 'get_active_project_name', lambda: 'project')
    monkeypatch.setattr(CAMPAIGN, 'get_ingest_manifest_path', lambda: manifest)
    monkeypatch.setattr(CAMPAIGN, 'photograph_identity_key', lambda **kwargs: calls.append(kwargs) or f'sha-{len(calls)}')
    host = SimpleNamespace()
    assert verified_image_identity(host, raster) == 'sha-1'
    assert verified_image_identity(host, raster) == 'sha-1'
    raster.write_bytes(b'new photograph')
    assert verified_image_identity(host, raster) == 'sha-2'
    manifest.write_text('{"revision": 2}')
    assert verified_image_identity(host, raster) == 'sha-3'
