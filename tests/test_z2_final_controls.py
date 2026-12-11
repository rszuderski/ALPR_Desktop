import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from auto_annotation_tool.data_models import Detection,ImageAnnotation
from auto_annotation_tool.plate_ground_truth import plate_text_reference
from auto_annotation_tool.project_resource_import import project_at_resource_counts
from auto_annotation_tool.gui.z2_auto_run_result import accept_selected_proposal_shortcut
from auto_annotation_tool.gui import z2_plate_gt_inline as inline


QUAD=[[10,10],[100,10],[100,35],[10,35]]


def test_project_counts_use_sha_and_active_objects_not_az_or_history(tmp_path):
    paths=[tmp_path/'ingest.json',tmp_path/'approved.json']
    for path in paths:path.write_text('{}')
    sha=lambda n:str(n)*64
    rows=[dict(source_image_id='img-sha256-'+sha(n),annotation_quality=q,external_annotation=dict(plates=ps)) for n,q,ps in [(1,'ready',[dict(quad=QUAD)]),(2,'needs_fix',[dict(quad=QUAD),dict(quad=[[120,10],[180,10],[180,35],[120,35]])]),(3,'ready',[]),(4,'missing',[])]]
    entries=[dict(source_image_id='img-sha256-'+sha(n),plates=ps,approval_history=[{'plates':[dict(polygon=QUAD)]}]) for n,ps in [(1,[dict(polygon=QUAD,attributes={'source_object_key':'one'}),dict(polygon=QUAD,attributes={'source_object_key':'one'})]),(2,[dict(polygon=QUAD)]),(3,[])]]
    manager=SimpleNamespace(get_active_project_name=lambda:'P',get_ingest_manifest_path=lambda:paths[0],get_plate_approved_set_path=lambda p:paths[1],load_ingest_manifest=Mock(return_value={'selected_images':rows+[rows[0]]}),list_plate_approved_entries=Mock(return_value=entries))
    result=project_at_resource_counts(manager)
    assert result==dict(photographs=4,AT_ready_photographs=2,AT_accepted_photographs=3,AT_partial_photographs=1,AT_negative_photographs=1,AT_ready_plates=2,AT_missing=1,AT_requires_fix=1)
    assert project_at_resource_counts(manager)==result
    manager.load_ingest_manifest.assert_called_once()
    manager.list_plate_approved_entries.assert_called_once()


@pytest.mark.parametrize('attrs,expected',[
    ({'ground_truth_text':'WX123','external_text_reference':'W*123'},('full','WX123')),
    ({'external_text_reference':'1*35JX*','ground_truth_source':'external_partial'},('partial','1*35JX*')),
    ({'external_character_boxes':'[{"char":"A"}]'},('missing','')),
    ({'ground_truth_text':'A?12'},('partial','A?12')),
])
def test_gt_display_does_not_infer_missing_characters(attrs,expected):
    before=copy.deepcopy(attrs)
    assert plate_text_reference(attrs)==expected
    assert attrs==before


def test_masked_input_is_not_silently_saved_as_complete_gt(monkeypatch):
    det=Detection('plate',1,(10,10,100,35),polygon=QUAD,attributes={'external_text_reference':'A*12'})
    record=dict(var=SimpleNamespace(get=lambda:'A*12'),ann=ImageAnnotation('a.jpg',200,100,[det]),det=det)
    host=SimpleNamespace(_preview_inline_gt_editors={'plate':record},_update_preview_edit_status=Mock())
    monkeypatch.setattr(inline,'_editor_store',lambda host:host._preview_inline_gt_editors)
    monkeypatch.setattr(inline,'_cancel_pending_save',lambda *args:None)
    save=Mock();monkeypatch.setattr(inline,'queue_inline_plate_gt_value',save)
    assert inline._commit_record(host,'plate',final=True)=='break'
    assert not det.attributes.get('ground_truth_text')
    save.assert_not_called()


@pytest.mark.parametrize('key',['source_pose_proposal','auto_pose_proposal'])
def test_shift_space_accepts_only_active_pose_and_preserves_reference_data(key):
    attrs={key:json.dumps(QUAD), 'source_sha256':'a'*64,'source_annotation_id':'plate-1','external_character_boxes':'saved AZ','external_text_reference':'A*12'}
    det=Detection('plate',1,(10,10,100,35),attributes=copy.deepcopy(attrs))
    ann=ImageAnnotation('photo.jpg',200,100,[det])
    host=SimpleNamespace(_preview_shortcuts_enabled=lambda *a,**kw:True,_preview_shortcut_is_duplicate=lambda *a:False,_preview_is_editable=lambda:True,_get_preview_annotation=lambda:ann,_get_plate_detections=lambda a:a.detections,_get_selected_plate_index_for_ann=lambda a:0,_push_preview_history_snapshot=Mock(),_mark_preview_image_dirty=Mock(),_refresh_preview_canvas=Mock(),_schedule_preview_post_interaction_refresh=Mock(),_preview_approved_filenames=set(),_update_preview_edit_status=Mock())
    event=SimpleNamespace(state=1,widget=SimpleNamespace(winfo_class=lambda:'Canvas'))
    assert accept_selected_proposal_shortcut(host,event)=='break'
    assert [list(p) for p in det.polygon]==QUAD
    assert key not in det.attributes and det.attributes['manually_edited']=='true'
    for field in ('source_sha256','source_annotation_id','external_character_boxes','external_text_reference'):assert det.attributes[field]==attrs[field]
    assert host._preview_approved_filenames==set()
    host._push_preview_history_snapshot.assert_called_once()


def test_shift_space_does_not_accept_from_text_entry():
    host=SimpleNamespace(_preview_shortcuts_enabled=lambda *a,**kw:True)
    assert accept_selected_proposal_shortcut(host,SimpleNamespace(state=1,widget=SimpleNamespace(winfo_class=lambda:'Entry'))) is None


def test_shift_space_is_not_photo_approval():
    from auto_annotation_tool.gui.z2_canvas_interaction import _on_preview_toggle_image_approval_shortcut
    assert _on_preview_toggle_image_approval_shortcut(object(),SimpleNamespace(state=1)) is None
