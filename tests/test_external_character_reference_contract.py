from copy import deepcopy
import pytest
from auto_annotation_tool.gui.z3_review_runtime import (
    accept_external_character_reference,external_character_reference_is_current,
    reconcile_review_gold_integrity)
from auto_annotation_tool.gui.z3_goldpack_ui import is_gold_export_eligible_data
from auto_annotation_tool.registry.pz2_az_adapter import (
    derive_pz2_revision_context,pz2_metadata_to_az_payload,az_revision_to_pz2_metadata)
from auto_annotation_tool.registry.az_revision_store import compute_az_payload_sha256


def reference():
    row=dict(crop_identity_sha256='a'*64,plate_image_width=100,plate_image_height=40,
        characters=[dict(character='A',bbox=[20,2,30,38],reading_row=1)],
        ground_truth_text='',ocr_reference=dict(complete=False),gold_state={})
    accept_external_character_reference(row,revision_id='AZR-test',payload_sha256='b'*64,provider='uc3m')
    return row


def test_detection_acceptance_is_independent_of_full_ocr_and_split():
    row=reference()
    for split in ('train','val','test'):
        row['assigned_split']=split
        assert is_gold_export_eligible_data(row)
        assert not row['gold_state']['approved']
        assert not row['ocr_reference']['complete']
        assert not reconcile_review_gold_integrity(row)
    assert derive_pz2_revision_context(row).effective_status=='accepted_external_reference'


@pytest.mark.parametrize('change',['character','bbox','identity','geometry','excluded','conflict'])
def test_reference_does_not_survive_content_changes(change):
    row=reference()
    if change=='character':row['characters'][0]['character']='B'
    if change=='bbox':row['characters'][0]['bbox'][0]+=1
    if change=='identity':row['crop_identity_sha256']='c'*64
    if change=='geometry':row['source_geometry_hash']='d'*64
    if change=='excluded':row['gold_state']['excluded']=True
    if change=='conflict':row['az_version_conflict']={'candidates':['one','two']}
    assert not external_character_reference_is_current(row)
    assert not is_gold_export_eligible_data(row)


def test_reference_survives_native_revision_reuse_without_becoming_human_gold():
    row=reference();payload=pz2_metadata_to_az_payload(row)
    revision=dict(crop_id='CROP-test',payload=payload,payload_sha256=compute_az_payload_sha256(payload),
        az_revision_id='AZR-test',source_kind='uc3m_reference',effective_status='accepted_external_reference')
    restored=az_revision_to_pz2_metadata({},revision,image_width=100,image_height=40)
    assert is_gold_export_eligible_data(restored)
    assert not restored['gold_state']['approved']
    assert not restored['review_state']['human_edited']
    assert restored.get('ground_truth_text','')==''
    # OCR row inference does not change the character detection annotation.
    restored['characters'][0]['reading_row']=2
    assert is_gold_export_eligible_data(restored)


def test_operator_can_revoke_external_acceptance(monkeypatch):
    from types import SimpleNamespace
    from auto_annotation_tool.gui import z3_review_runtime as runtime
    row=reference();host=SimpleNamespace(preview_metadata={'crop':row},_preview_active_pid='crop')
    result=runtime.reopen_review_gold(host,'crop',persist=False,refresh=False,quiet=True)
    assert result['ok']
    assert row['review_state']['human_edited']
    assert not is_gold_export_eligible_data(row)
