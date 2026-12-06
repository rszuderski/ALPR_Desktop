"""Existing scorers, separate FIRST, and source-bound trial views (synthetic fixtures)."""
from copy import deepcopy
from types import SimpleNamespace as NS
import json
import pytest
from test_mobile_image_path import sample_session
from test_final180_desktop import plate,candidate,scoring_state,frozen
from auto_annotation_tool.ranking import mobile_tv_bbox_evidence as tv,final180_mobile as mobile
from auto_annotation_tool.ranking import final180_reference as ref,photo_reference as photo


def assessment_fixture(tmp_path,monkeypatch,objects=None,finals=None,*,execution='COMPLETED'):
    s=sample_session(tmp_path);s.f6_evidence={'available':True}
    e,state,frame=scoring_state(objects if objects is not None else [plate('p')],finals if finals is not None else [candidate('a1',[10,10,40,30])],execution)
    source=s.tv_bbox_evidence['rows'][0];frame.update(frame_key=source['frame_key'],source_stamp=source['source_stamp'],source_image=source['source_image'])
    for aid,a in s.attempts.items():
        a.update(mt_status='VALID_QUAD',mt_executed=True,mt_pose_status='VALID_QUAD',rectification_status='SUCCESS',mz_executed=True)
        a['raw_prediction']=next((c['mz']['raw_prediction'] for c in frame['finals'] if c['attempt_id']==aid),'RAW_SUPPRESSED')
    score=mobile.score_frame(e,state,frame)
    summary={'sentinel':'stored FIRST, never replaced by diagnostics'}
    report=dict(rows=[deepcopy(score)],frames=[frame],summary=summary,policy=deepcopy(ref.POLICY))
    context=dict(official=report,diagnostics={frame['frame_key']:score},states={e['exposure_id']:state},manifest={},
        reference_path='fixture/reference.json',reference_sha256='b'*64,evaluation_path='fixture/evaluation.json',evaluation_sha256='c'*64)
    monkeypatch.setattr(mobile,'saved_trial_views',lambda *args:context)
    return s,dict(session=s,originals={},descriptor=dict(evaluation='fixture/evaluation.json',evaluation_sha256='c'*64)),context


def test_all_trials_keep_official_first_and_do_not_pick_best_text(tmp_path,monkeypatch):
    finals=[candidate('a1',[10,10,40,30],'WRONG',.9),candidate('a2',[10,10,40,30],'TEST',.8)]
    s,src,ctx=assessment_fixture(tmp_path,monkeypatch,finals=finals);before=deepcopy(ctx)
    a=tv.build_image_path_assessment(src);rows={r['attempt_id']:r for r in a['diagnostic_rows']}
    assert a['official_summary']==before['official']['summary'] and a['official_policy']==ref.POLICY
    assert (rows['a1']['detection'],rows['a1']['text_outcome'])==('TP','WRONG')
    assert rows['a1']['correct_characters']==0 and rows['a1']['cer']==1.25
    assert rows['a2']['detection']=='FP' and rows['a2']['max_iou']==1
    assert rows['a2']['gt_text'] is None and rows['a2']['exact_match'] is None and rows['a2']['alignment'] is None
    assert ctx==before and len({r['attempt_id'] for r in rows.values()})==2
    assert all(r['scope']=='DIAGNOSTIC' for r in rows.values())
    assert all(r['scope']=='OFFICIAL' for r in a['official_rows'])


def test_missed_plate_row_never_borrows_another_crop_and_unreadable_text_stays_na(tmp_path,monkeypatch):
    objects=[plate('unreadable',''),plate('missed','ABC',[[50,10],[80,10],[80,30],[50,30]])]
    s,src,_=assessment_fixture(tmp_path,monkeypatch,objects=objects)
    rows=tv.build_image_path_assessment(src)['diagnostic_rows'];hit=next(r for r in rows if r['attempt_id']=='a1');miss=next(r for r in rows if r['detection']=='FN')
    assert hit['detection']=='TP' and hit['na_reason']=='UNREADABLE_GT' and hit['cer'] is None
    assert miss['attempt_id'] is None and miss['unit']=='GT' and miss['gt_text']=='ABC'
    case=tv.image_path_case(s,miss['frame_key'],miss['attempt_id'],select_default_attempt=False)
    assert case['steps']['plate']['status']=='MISSING' and case['result']['prediction'] is None


@pytest.mark.parametrize('kind',['negative','no_detection','missing_geometry','cancelled','not_run','no_characters','missing_mz_record'])
def test_native_qualification_distinguishes_missing_evidence_from_model_errors(tmp_path,monkeypatch,kind):
    finals=[] if kind in ('negative','no_detection') else [candidate('a1',[10,10,40,30],'')]
    s,src,ctx=assessment_fixture(tmp_path,monkeypatch,objects=[] if kind=='negative' else None,finals=finals,
                              execution='CANCELLED' if kind=='cancelled' else 'COMPLETED')
    f=ctx['official']['frames'][0];state=ctx['states']['e0001'];e=scoring_state([],[])[0]
    if kind in ('negative','no_detection'):s.attempts['a1'].update(mt_status='NO_DETECTION',mz_status='NOT_RUN',raw_prediction='')
    if kind=='missing_geometry':f.update(geometry_status='N/A',geometry_reason='GT_TRANSFORM_UNPROVEN')
    if kind=='cancelled':s.attempts['a1'].update(stale_or_cancelled=True,cancel_reason='scene_superseded')
    if kind=='not_run':f['finals'][0]['mz'].update(executed=False,status='NOT_RUN');s.attempts['a1']['mz_status']='NOT_RUN'
    if kind=='no_characters':s.attempts['a1']['mz_status']='NO_CHARACTERS'
    if kind=='missing_mz_record':f['finals'][0]['mz']['raw_field_present']=False
    score=mobile.score_frame(e,state,f);ctx['diagnostics'][f['frame_key']]=score;ctx['official']['rows']=[score]
    a=tv.build_image_path_assessment(src);r=next(r for r in a['diagnostic_rows'] if r['attempt_id']=='a1')
    if kind in ('missing_geometry','cancelled'):
        assert r['detection']=='N/A' and r['cer'] is None and r['exact_match'] is None
    elif kind=='negative':
        assert score['tp']==score['fp']==score['fn']==0 and not any(r['detection']=='FN' for r in a['diagnostic_rows'])
    elif kind=='no_detection':assert any(r['detection']=='FN' for r in a['diagnostic_rows']) and r['first_failure']=='MT_NO_DETECTION'
    elif kind=='not_run':assert r['ocr_class']=='NOT_RUN' and r['text_outcome']=='NO_READ' and r['cer']==1
    elif kind=='no_characters':assert r['ocr_class']=='NO_CHARACTERS' and r['cer']==1
    else:assert r['cer'] is None and r['exact_match'] is None and r['ocr_class']=='N/A'


def test_unverified_f5a_never_uses_final176_text_length_or_consensus_as_gt(tmp_path,monkeypatch):
    s=sample_session(tmp_path)
    def forbidden(*args):raise AssertionError('F6 must not be called for F5A')
    monkeypatch.setattr(mobile,'saved_trial_views',forbidden)
    s.attempts['a1'].update(mt_status='VALID_QUAD',raw_prediction='7');s.attempts['a2'].update(mt_status='VALID_QUAD',raw_prediction='AK9889')
    s.samples['a2'].pop('characters')
    a=tv.build_image_path_assessment(dict(session=s,originals={},descriptor=dict(evaluation='foreign-FINAL176')))
    rows=a['diagnostic_rows'];assert [r['ocr_length'] for r in rows]==[1,6]
    assert [r['character_detections'] for r in rows]==[1,None]
    assert all(r['mt_label']=='Wykryto — niezweryfikowane' and r['exact_match'] is None for r in rows)
    monkeypatch.setattr(tv,'image_path_frames',forbidden);monkeypatch.setattr(tv,'read_image_path_step',forbidden)
    assert tv.filter_image_path_rows(a,short=True)==[rows[0]]
    assert not tv.filter_image_path_rows(a,mt='Trafne MT') and not tv.filter_image_path_rows(a,ocr='Błędny OCR')
    assert tv.filter_image_path_rows(a,mt='Nieocenialne')==rows


def test_f5a_uses_native_own_geometry_and_keeps_manual_exception_separate(tmp_path,monkeypatch):
    s=sample_session(tmp_path);s.attempts['a1'].update(mt_status='VALID_QUAD',raw_prediction='TEST')
    entry=dict(attempt_id='a1',gt_id='own-gt',automatic_iou50_outcome='TP',operational_outcome='FP',origin='OPERATOR_EXCEPTION',
               geometry={'bbox_iou':.75},mz=dict(gtz='TEST',canonical_ocr_eligible=True,exact_match=True,cer=0,edit_distance=0,gt_characters=4,raw_prediction='TEST'))
    monkeypatch.setattr(tv,'_image_path_f5a_calls',lambda session:({'mt1':dict(exposure_id='own-scene',rows=[entry])},{'binding':{'own_reference':'A1/A2'}}))
    r=tv.build_image_path_assessment(dict(session=s,originals={}))['diagnostic_rows'][0]
    assert r['verification']=='NATIVE_F5A_GT' and r['iou']==.75 and r['gt_text']=='TEST' and r['correct_characters']==4
    assert r['detection']=='TP' and r['manual_outcome']=='FP'


@pytest.mark.parametrize('field,value,stage',[('mt_pose_status','INVALID_QUAD','MT_QUAD_INVALID'),('rectification_status','FAILED','RECTIFICATION_FAILED'),('mz_status','NOT_RUN','MZ_NOT_RUN'),('mz_status','NO_CHARACTERS','MZ_NO_CHARACTERS')])
def test_first_recorded_technical_stage_is_not_an_invented_visual_cause(tmp_path,field,value,stage):
    s=sample_session(tmp_path);s.attempts['a1'].update(mt_status='VALID_QUAD');s.attempts['a1'][field]=value
    r=tv.build_image_path_assessment(dict(session=s,originals={}))['diagnostic_rows'][0]
    assert r['first_failure']==stage and r['visual_cause']=='NOT_ASSESSED' and r['cer'] is None


def saved_context(tmp_path):
    prepared=frozen(tmp_path/'material');manifest,material,reference=ref.load(prepared)
    s=sample_session(tmp_path);s.f6_evidence={'available':True};source=s.tv_bbox_evidence['rows'][0];e=manifest['exposures'][0]
    state=reference.state(e['image_id']);_,_,frame=scoring_state(state['objects'],[])
    frame.update(frame_key=source['frame_key'],source_stamp=source['source_stamp'],source_image=source['source_image'],
                 marker_decoding=dict(matrix_tv_to_camera=[[1,0,0],[0,1,0],[0,0,1]]),input_region=[0,0,5000,5000])
    report=dict(schema='alpr.final.evaluation.v2',prepared_path=str(prepared),manifest_sha256=photo.digest(prepared/'manifest.json'),
                source_archive_sha256=s.bundle.source_archive_sha256,session_id=s.session_id,reference_sha256=photo.digest(prepared/'reference.json'),
                policy=manifest['policy'],configuration={'status':'PASS'},pc_requested_exposures=[e['exposure_id']],frames=[frame],
                rows=[dict(exposure_id=x['exposure_id']) for x in manifest['exposures']])
    p=tmp_path/'evaluation.json';p.write_text(json.dumps(report),encoding='utf-8')
    return s,p,report,prepared


def test_projection_is_native_and_sources_and_first_are_immutable(tmp_path):
    s,p,report,prepared=saved_context(tmp_path);before=p.read_bytes();ref_before=(prepared/'reference.json').read_bytes()
    context=mobile.saved_trial_views(s,p,photo.digest(p));e=context['manifest']['exposures'][0];score=context['diagnostics']['frame1']
    _,material,reference=ref.load(prepared);state=reference.state(e['image_id']);f=report['frames'][0]
    projected=mobile.project_reference_frame(f,e,state,context['manifest'],material)
    assert score['evidence']['projected_gt']==projected['projected_gt']
    assert score['fn']==len(state['objects']) and score['status']=='MEASURED'
    assert context['official']==report and p.read_bytes()==before and (prepared/'reference.json').read_bytes()==ref_before


@pytest.mark.parametrize('fault',['sha','session','stamp','source_sha','reference','policy','coverage','duplicate_frame'])
def test_saved_diagnostics_reject_source_and_reference_identity_conflicts(tmp_path,fault):
    s,p,r,prepared=saved_context(tmp_path);expected=photo.digest(p)
    if fault=='sha':p.write_text('{}',encoding='utf-8')
    elif fault=='session':r['session_id']='different'
    elif fault=='stamp':r['frames'][0]['source_stamp']={'source_sequence':999}
    elif fault=='source_sha':r['frames'][0]['source_image']={'sha256':'0'*64}
    elif fault=='reference':r['reference_sha256']='0'*64
    elif fault=='policy':r['policy']={}
    elif fault=='coverage':r['rows'].append(r['rows'][0])
    elif fault=='duplicate_frame':r['frames'].append(r['frames'][0])
    if fault!='sha':p.write_text(json.dumps(r),encoding='utf-8');expected=photo.digest(p)
    with pytest.raises(ValueError,match='SAVED_'):mobile.saved_trial_views(s,p,expected)
