"""Q8 labels are source decisions; the real motorcycle crop is immutable evidence."""
import copy,hashlib,json,shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pytest
from auto_annotation_tool.ranking.e2e_case_evidence import Q8ReviewStore,q8_gt_text_source,q8_outcome,q8_needs_cause,cases
from auto_annotation_tool.ranking.e2e_case_images import render_case
from auto_annotation_tool.training.research_graph_sources import saved_snapshot,bound_json
from test_q8_simple_review import review_ui


def test_unreadable_decision_is_distinct_from_missing_text_and_pose():
    row=dict(record_kind='GT',scene_sha256='scene',plate_id='plate',readable=False,scoring=None,prediction='')
    plate=dict(plate_id='plate',text_decision='excluded_unreadable',ocr_eligible=False,ground_truth_text=None,pose_eligible=False)
    report=dict(reference=[dict(sha256='scene',plates=[plate])]);before=copy.deepcopy(report)
    decision=q8_gt_text_source(report,row)
    assert decision['status']=='EXCLUDED_UNREADABLE' and 'świadomie' in decision['label']
    assert q8_outcome(dict(row,_gt_text_source=decision))=='UNREADABLE_GT'
    assert report==before
    plate.pop('text_decision')
    missing=q8_gt_text_source(report,row)
    assert missing['status']=='MISSING_ANNOTATION' and 'brak kompletnej anotacji' in missing['label']
    assert q8_outcome(dict(row,_gt_text_source=missing))=='UNKNOWN_EVIDENCE'
    assert not q8_needs_cause(dict(row,_gt_text_source=missing))
    assert q8_gt_text_source({},row)['status']=='NOT_RECORDED'


def test_question_explicitly_refers_to_original_photo(review_ui):
    root,w,p,*_=review_ui
    assert p.q8_readability_label.cget('text')=='1. Czy tablica jest czytelna na oryginalnej fotografii?'
    assert 'fotografię po lewej' in p.q8_save_hint.get()
    p.q8_readability_buttons['CLEAR'].invoke();root.update()
    assert p.q8_store.summary()['rated']==1 and p.q8_current=='Q8-02'


@pytest.fixture(scope='module')
def real_motorcycle():
    root=Path(__file__).resolve().parents[1];state=bound_json(saved_snapshot(root)['sources']);report=state['campaign'];verified=state['verified_mz']
    index=root/'output/CLOSE_12Q_P0_20261124_001/closure_evidence/q8_case_index.json';entry=next(e for e in json.loads(index.read_text('utf-8'))['cases'] if e['case_id']=='Q8-11')
    row=next(r for r in cases(report) if r['pair']==entry['pair'] and r['scene_sha256']==entry['scene_sha256'] and r['plate_id']==entry['plate_id'])
    plate=next(p for s in report['reference'] if s['sha256']==row['scene_sha256'] for p in s['plates'] if p['plate_id']==row['plate_id'])
    assert plate['geometry_issue']=='GT_CORNER_ORDER_REVERSED' and plate['text_decision']=='excluded_unreadable'
    return root,index,report,verified,row,plate


def test_real_motorcycle_reads_saved_gt_crop_without_any_rectifier(real_motorcycle,monkeypatch):
    root,index,report,verified,row,plate=real_motorcycle
    def forbidden(*args,**kwargs):raise AssertionError('Q8 must not rectify this GT or invent an MT crop')
    monkeypatch.setattr('auto_annotation_tool.rectification.plate_rectifier.PlateRectifier.rectify_predicted_quad',forbidden)
    monkeypatch.setattr('auto_annotation_tool.rectification.plate_rectifier.PlateRectifier.rectify',forbidden)
    photo,crop,note,proof=render_case(report,row,verified,simple=True)
    try:
        assert proof['geometry']['mode']=='BBOX_SINGLE' and not proof['geometry']['model']['present']
        assert proof['crop']['kind']=='SAVED_GT_CROP' and proof['crop']['orientation']=='NOT_VERIFIED'
        assert not proof['crop']['gt_quad_used'] and not proof['crop']['rectification_performed_in_this_view']
        assert 'zapisany crop GT z pliku' in note and 'GT poza oceną Pose' in note
        assert proof['crop']['sha256']=='ffcaea8796ab74fab7ea6dd46a4c57c81efcc33d7de4511d4ce4c2678bd2dbd5'
        with Image.open(proof['crop']['path']) as saved:assert crop.tobytes()==saved.convert('RGB').tobytes()
    finally:photo.close();crop.close()


def test_real_motorcycle_historical_order_reproduces_exact_archived_jpeg(real_motorcycle):
    root,index,report,verified,row,plate=real_motorcycle
    # Isolated numerical verification, not a production rectifier or GT repair.
    source=next(s for s in report['prepared']['inputs'][next(p['mt'] for p in report['protocol']['pairs'] if p['id']==row['pair'])] if s['scene_sha256']==row['scene_sha256'])
    path=Path(report['protocol']['source_root'])/source['file'];raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==row['scene_sha256']
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);x1,y1,x2,y2=map(int,plate['bbox']);roi=image[y1:y2,x1:x2]
    points=np.array([(p[0]-x1,p[1]-y1) for p in plate['quad']],np.float32)
    x_sorted=points[np.argsort(points[:,0])];left=x_sorted[:2][np.argsort(x_sorted[:2,1])];right=x_sorted[2:][np.argsort(x_sorted[2:,1])]
    ordered=np.array([left[0],right[0],right[1],left[1]],np.float32)
    assert np.array_equal(ordered,points[[3,2,1,0]])
    H=cv2.getPerspectiveTransform(ordered,np.array([[0,0],[181,0],[181,39],[0,39]],np.float32))
    warp=cv2.warpPerspective(roi,H,(182,40),flags=cv2.INTER_LANCZOS4)
    _,encoded=cv2.imencode('.jpg',cv2.resize(warp,(256,64),interpolation=cv2.INTER_LANCZOS4))
    assert hashlib.sha256(encoded.tobytes()).hexdigest()=='ffcaea8796ab74fab7ea6dd46a4c57c81efcc33d7de4511d4ce4c2678bd2dbd5'


def test_real_existing_database_binding_and_one_click_na_are_preserved(real_motorcycle,tmp_path):
    root,index,report,verified,row,plate=real_motorcycle
    source=root/'output/Q8_GT_CROP_PROVENANCE_20261125_001/baseline/q8_review.sqlite3'
    shutil.copy2(source,tmp_path/'q8_review.sqlite3');before=copy.deepcopy(plate)
    store=Q8ReviewStore(index,tmp_path,report);assert store.binding=='0ad9ec0083eb9358a52a89cebb54e1f5ac0362e360734976f65d30f02f535366'
    assert '_gt_text_source' not in store.rows['Q8-11']
    assert store.display_rows['Q8-11']['_gt_text_source']['status']=='EXCLUDED_UNREADABLE'
    state=store.snapshot();rev=store.rate('Q8-11','UNREADABLE',revision=state['revision'])['revision']
    assert store.snapshot()['answers']['Q8-11']['cause']=='NOT_EVALUABLE'
    assert Q8ReviewStore(index,tmp_path,report).snapshot()['revision']==rev
    assert store.undo(revision=rev)=='Q8-11'
    assert plate==before and store.summary()['outcomes']['UNREADABLE_GT']==['Q8-11','Q8-12','Q8-15']
