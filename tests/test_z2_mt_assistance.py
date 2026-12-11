import copy,json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from auto_annotation_tool.annotators.plate_roi import roi_bounds,bbox_inference,translate_detection,needs_pose
from auto_annotation_tool.data_models import Detection,ImageAnnotation
from auto_annotation_tool.gui.z2_auto_run_result import merge_plate_proposals


def reference():
    return Detection(label='plate',confidence=1,bbox=(100,100,200,130),attributes=dict(source_provider='wasilewski',source_annotation_id='wasilewski:1',ground_truth_text='AB123',external_character_boxes='source-AZ'))


def predicted(bbox=(100,100,200,130)):
    x,y,r,b=bbox
    return Detection(label='plate',confidence=.9,bbox=bbox,polygon=[(x,y),(r,y),(r,b),(x,b)])


def test_roi_clamps_margin_and_translates_once():
    assert roi_bounds((5,5,45,25),50,30,.2)==(0,1,50,29)
    d=translate_detection(predicted((1,2,21,12)),100,200,500,500)
    assert d.bbox==(101,202,121,212)
    assert d.polygon==[(101,202),(121,202),(121,212),(101,212)]


@pytest.mark.parametrize('count',[0,2])
def test_roi_no_result_or_ambiguity_never_invents_pose(count):
    seed=ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[reference()])
    runtime=NS(is_stopped=lambda:False,process_image=lambda *a,**kw:ImageAnnotation(filename='roi',width=140,height=42,detections=[predicted((20,6,120,36)) for _ in range(count)]))
    result=bbox_inference(runtime,Path('one.jpg'),np.zeros((500,500,3),dtype=np.uint8),seed)
    assert result.detections==[]
    assert seed.detections[0].attributes['ground_truth_text']=='AB123'


def test_bbox_proposal_preserves_source_geometry_identity_gt_az():
    seed=ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[reference()]);before=copy.deepcopy(seed)
    p=predicted();p.attributes['auto_target_detection_index']='0'
    result=merge_plate_proposals(seed,ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[p]))
    plate=result.detections[0]
    assert len(result.detections)==1 and plate.bbox==before.detections[0].bbox and plate.polygon is None
    assert json.loads(plate.attributes['auto_pose_proposal'])==[[100,100],[200,100],[200,130],[100,130]]
    for key,value in before.detections[0].attributes.items():assert plate.attributes[key]==value
    assert seed==before


def test_valid_manual_pose_not_replaced_and_mixed_pass_does_not_duplicate():
    manual=predicted();manual.attributes=dict(manually_edited='true',ground_truth_text='AB123')
    seed=ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[manual]);before=copy.deepcopy(seed)
    assert not needs_pose(manual)
    result=merge_plate_proposals(seed,ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[predicted(),predicted()]))
    assert result==before


def test_explicit_roi_target_cannot_switch_adjacent_plate():
    first=reference();second=reference();second.attributes['source_annotation_id']='wasilewski:2'
    second.bbox=(190,100,290,130)
    seed=ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[first,second])
    p=predicted((190,100,290,130));p.attributes['auto_target_detection_index']='1'
    result=merge_plate_proposals(seed,ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[p]))
    assert 'auto_pose_proposal' not in result.detections[0].attributes
    assert 'auto_pose_proposal' in result.detections[1].attributes


def test_failed_roi_attempt_is_cached_in_native_plate_attributes():
    seed=ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[reference()]);calls=[]
    def infer(*args,**kwargs):
        calls.append(True)
        return ImageAnnotation(filename='roi',width=140,height=42,detections=[])
    runtime=NS(is_stopped=lambda:False,process_image=infer)
    pixels=np.zeros((500,500,3),dtype=np.uint8)
    predicted=bbox_inference(runtime,Path('one.jpg'),pixels,seed)
    merged=merge_plate_proposals(seed,predicted)
    assert merged.detections[0].attributes['mt_roi_attempt']
    bbox_inference(runtime,Path('one.jpg'),pixels,merged)
    assert len(calls)==1
    runtime.roi_margin=.4
    bbox_inference(runtime,Path('one.jpg'),pixels,merged,margin=.4)
    assert len(calls)==2


def test_pending_extra_detection_cannot_be_approved_as_reference_before_acceptance():
    from auto_annotation_tool.gui.z2_gt_readiness import approval_block_reason
    d=predicted();d.attributes['auto_proposal']='true'
    ann=ImageAnnotation(filename='one.jpg',width=500,height=500,detections=[d])
    assert 'Shift' in approval_block_reason(None,ann)


def test_worker_posts_to_native_queue_without_tk_registration():
    import threading,queue
    from auto_annotation_tool.gui.tab_annotation import AnnotationTab
    owner=NS(_ui_dispatch_queue=queue.Queue(),_ensure_ui_dispatch_pump=lambda:pytest.fail('Tk registration on worker'))
    callback=lambda:None
    worker=threading.Thread(target=lambda:AnnotationTab._post_to_ui(owner,callback))
    worker.start();worker.join(1)
    assert not worker.is_alive()
    assert owner._ui_dispatch_queue.get_nowait() is callback


def test_identity_view_reuses_native_fingerprint_proof_and_rechecks_changed_file(tmp_path,monkeypatch):
    import os
    from auto_annotation_tool.campaign_manager import CAMPAIGN
    from auto_annotation_tool.gui.z2_view_loading import verified_image_identity
    manifest=tmp_path/'state/ingest/manifest.json';manifest.parent.mkdir(parents=True);manifest.write_text('{}')
    photo=tmp_path/'image.jpg';photo.write_bytes(b'old');stat=photo.stat()
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'p')
    monkeypatch.setattr(CAMPAIGN,'get_current_iteration_num',lambda:1)
    monkeypatch.setattr(CAMPAIGN,'get_ingest_manifest_path',lambda:manifest)
    monkeypatch.setattr(CAMPAIGN,'_photograph_identity_indexes',{str(manifest.parent.parent):NS(data={'path_cache':{os.path.normcase(str(photo)):{'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':'a'*64}}})},raising=False)
    monkeypatch.setattr(CAMPAIGN,'_photograph_identity_aliases',dict(stamp=(str(manifest),manifest.stat().st_mtime_ns),by_sha={'a'*64:'b'*64}),raising=False)
    calls=[]
    monkeypatch.setattr(CAMPAIGN,'photograph_identity_key',lambda **kw:calls.append(kw) or 'img-sha256-'+'c'*64)
    host=NS()
    assert verified_image_identity(host,photo)=='img-sha256-'+'b'*64
    assert calls==[]
    photo.write_bytes(b'changed raster')
    assert verified_image_identity(host,photo)=='img-sha256-'+'c'*64
    assert len(calls)==1
