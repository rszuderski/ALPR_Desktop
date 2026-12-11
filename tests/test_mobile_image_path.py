"""Read-only TV/camera projection: identities and missing evidence, not scoring."""
import copy,json,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from PIL import Image
from auto_annotation_tool.ranking import mobile_tv_bbox_evidence as tv


def sample_session(tmp_path):
    p=tmp_path/'source.alprsession';p.write_bytes(b'UNIT TEST SOURCE NOT A REAL ARCHIVE')
    frame=dict(frame_key='frame1',source_stamp={k:i for i,k in enumerate(tv.STAMP)},
        source_image=dict(status='WRITTEN',entry='samples/frames/camera.jpg',sha256='a'*64,exact_model_input=False),
        crop_image=dict(status='WRITTEN',entry='samples/frames/tv.jpg',sha256='b'*64,exact_model_input=False),
        attempt_links=[dict(attempt_id='a1'),dict(attempt_id='a2')],captured_elapsed_nanos=10)
    attempts={a:dict(id=a,mt_invocation_id='mt1',plate_track_id=str(i),evidence_kind='plate_crop',
        evidence_entry=f'samples/crops/{a}.jpg',raw_prediction='RAW'+str(i),consensus_prediction='CONSENSUS',mz_status='READ',attempt_started_elapsed_nanos='0',stale_or_cancelled='false') for i,a in enumerate(('a1','a2'),1)}
    samples={a:dict(id=a,attempt_id=a,image_entry=f'samples/crops/{a}.jpg',characters=[dict(label=str(i))]) for i,a in enumerate(attempts,1)}
    entries={frame['source_image']['entry'],frame['crop_image']['entry'],*[s['image_entry'] for s in samples.values()]}
    bundle=NS(source_archive_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),manifest={'entry_sha256':{e:'c'*64 for e in entries}},collection_session=dict(experiment_type='roi_budget',f5a_evidence_extensions=True))
    return NS(path=p,session_id='session',bundle=bundle,tv_bbox_evidence=dict(available=True,rows=[frame]),scene_frames={},attempts=attempts,samples=samples,sample_ids_by_attempt={a:[a] for a in attempts},entry_names=entries,f6_evidence={},f6_display_evidence={},verify_source=lambda **kwargs:None)


def test_exact_attempt_and_raw_versus_consensus_do_not_cross(tmp_path):
    s=sample_session(tmp_path);before=copy.deepcopy(s.attempts);c=tv.image_path_case(s,'frame1','a2')
    assert c['steps']['original']['status']=='MISSING' and c['steps']['plate']['entry'].endswith('a2.jpg')
    assert c['result']['prediction']=='RAW2' and c['result']['recorded_consensus']=='CONSENSUS'
    assert c['result']['displayed']==[] and c['result']['final_user_result'] is None
    assert 'monotoniczny Android, ns): 0' in tv.image_path_text(c)
    assert s.attempts==before and c['experiment']=='F5A'
    with pytest.raises(ValueError,match='another source frame'):tv.image_path_case(s,'frame1','a3')
    with pytest.raises(ValueError,match='Unknown'):tv.image_path_case(s,'another')


def test_no_mt_negative_and_missing_photos_remain_evidence_gaps(tmp_path):
    s=sample_session(tmp_path);f=s.tv_bbox_evidence['rows'][0];f['attempt_links']=[];f['crop_image']=dict(status='MISSING',missing_reason='writer loss')
    c=tv.image_path_case(s,'frame1');assert c['attempt_id'] is None
    assert c['steps']['camera']['status']=='AVAILABLE' and c['steps']['tv']['reason']=='writer loss'
    assert c['steps']['plate']['status']=='MISSING' and c['result']['prediction'] is None and c['result']['cancelled'] is None
    assert 'Próba przerwana: brak dowodu' in tv.image_path_text(c)
    s.tv_bbox_evidence=dict(available=False);assert tv.image_path_frames(s)==[]


def test_only_bound_evaluable_draw_of_same_attempt_and_frame_is_shown(tmp_path):
    s=sample_session(tmp_path);s.f6_evidence={'available':True}
    def draw(aid,key,evaluable=True):
        return dict(draw_id=1,draw_started_elapsed_nanos=900,evaluable=evaluable,pixels=dict(entry='samples/frames/display.jpg',sha256='d'*64),readings=[dict(binding_status='BOUND',attempt_id=aid,source_frame_key=key,drawn_text='DISPLAY',reading_text='DISPLAY',reading_kind='CONSENSUS',confirmed=True)])
    s.entry_names.add('samples/frames/display.jpg')
    s.f6_display_evidence={'draws':[draw('a1','frame1',False),draw('a2','frame1'),draw('a1','another'),draw('a1','frame1')]}
    c=tv.image_path_case(s,'frame1','a1');assert len(c['result']['displayed'])==1 and c['result']['displayed'][0]['text']=='DISPLAY'
    assert c['experiment']=='F6' and c['result']['final_user_result'] is None


def original_proof(tmp_path,s):
    prep=tmp_path/'prepared';(prep/'images').mkdir(parents=True);p=prep/'images/one.jpg';Image.new('RGB',(40,30),'navy').save(p)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    def write(p,d):p.write_text(json.dumps(d),encoding='utf-8');return sha(p)
    material=dict(images={'im1':dict(relative_path='one.jpg',source_file_sha256=sha(p))})
    ms=write(prep/'material.json',material)
    manifest=dict(material_sha256=ms,exposures=[dict(exposure_id='e1',image_id='im1',photo_sha256=sha(p))]);mh=write(prep/'manifest.json',manifest)
    f=s.tv_bbox_evidence['rows'][0]
    row=dict(frame_key='frame1',identity_status='PASS',marker_decoding={'pair_verified':True},source_archive_sha256=s.bundle.source_archive_sha256,source_stamp=f['source_stamp'],source_image=f['source_image'],exposure_id='e1')
    report=dict(schema='alpr.final.evaluation.v1',source_archive_sha256=s.bundle.source_archive_sha256,session_id=s.session_id,prepared_path=str(prep),manifest_sha256=mh,frames=[row])
    path=tmp_path/'evaluation.json';rh=write(path,report);return path,rh,report,p


def test_original_requires_saved_identity_and_exact_source_binding(tmp_path):
    s=sample_session(tmp_path);s.f6_evidence={'available':True};p,h,d,im=original_proof(tmp_path,s)
    refs=tv.recorded_originals(s,p,h);c=tv.image_path_case(s,'frame1',originals=refs)
    pic=tv.read_image_path_step(s,c['steps']['original']);assert pic.size==(40,30);pic.close()
    d['frames'][0]['source_stamp']={'unrelated':'frame'};p.write_text(json.dumps(d),encoding='utf-8')
    with pytest.raises(ValueError,match='CHANGED'):tv.recorded_originals(s,p,h)
    with pytest.raises(ValueError,match='identity conflict'):tv.recorded_originals(s,p,hashlib.sha256(p.read_bytes()).hexdigest())
    im.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Original photo changed'):tv.read_image_path_step(s,c['steps']['original'])


def test_unqualified_recorded_identity_never_selects_original_by_order(tmp_path):
    s=sample_session(tmp_path);s.f6_evidence={'available':True};p,h,d,_=original_proof(tmp_path,s)
    d['frames'][0]['identity_status']='N/A';p.write_text(json.dumps(d),encoding='utf-8')
    assert tv.recorded_originals(s,p,hashlib.sha256(p.read_bytes()).hexdigest())=={}


def test_export_preserves_gaps_and_never_promotes_consensus(tmp_path,monkeypatch):
    s=sample_session(tmp_path);monkeypatch.setattr(tv,'read_image_path_step',lambda *a:Image.new('RGB',(80,60),'navy'))
    out=tmp_path/'export';payload=tv.export_image_path_examples(dict(session=s,originals={}),[dict(frame_key='frame1',attempt_id='a1')],out)
    assert payload['examples'][0]['case']['steps']['original']['status']=='MISSING'
    assert len(payload['examples'][0]['illustrations'])==3
    assert 'brak dowodu' in (out/'README.md').read_text('utf-8')
    assert payload['examples'][0]['case']['result']['final_user_result'] is None
