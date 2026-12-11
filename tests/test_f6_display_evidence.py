"""Synthetic contract tests; no device or display acceptance is asserted."""
from copy import deepcopy
import hashlib,io,json,zipfile
import pytest
from PIL import Image
from auto_annotation_tool.ranking import mobile_f6_display_evidence as display
from auto_annotation_tool.ranking import mobile_tv_bbox_evidence as tv


def fixture(tmp_path, mutate=None, *, complete=True):
    st=dict(scene_generation=1,visual_epoch=1,camera_transform_generation=0,source_sequence=1,
            source_timestamp_nanos=9007199254740993,source_timestamp_domain='CAMERAX_SENSOR')
    frozen='f'*64;key=tv.digest(dict(source_stamp=st,snapshot=frozen))
    context=dict(source_stamp=st,frame_key=key,observed_elapsed_nanos=1_000_000_000,recorded_elapsed_nanos=1_010_000_000)
    binding=dict(drawn_text='T1: ABC123',consensus_text='ABC123',source_stamp=st,plate_track_id=7,entity_id=4,
        attempt_id='a1',mt_invocation_id='mt1',mz_invocation_id='mz1',confirmed=True,
        source_binding='BOUND',full_text_visible=True,hardware_canvas=True)
    data=io.BytesIO();Image.new('RGB',(64,32),'white').save(data,'JPEG');pixels=data.getvalue();entry='samples/frames/f6-display-2.jpg'
    common=dict(schema=display.SCHEMA,session_id='SYNTHETIC',time_domain='ANDROID_ELAPSED_REALTIME',recorded_elapsed_nanos=1_100_000_000)
    rows=[dict(common,event='CONTEXT',sequence=1,context=context),
          dict(common,event='DRAW',sequence=2,draw_id=1,context=context,draw_started_elapsed_nanos=1_020_000_000,
               frame_commit_elapsed_nanos=1_030_000_000,pixel_copy_completed_elapsed_nanos=1_040_000_000,
               window_visible=True,window_has_focus=True,hardware_accelerated=True,pixel_status='CAPTURED',
               pixels=dict(entry=entry,sha256=hashlib.sha256(pixels).hexdigest(),width=64,height=32),
               overlay=dict(state='DRAWN',readings=[binding]),tray=dict(state='HIDDEN',readings=[]))]
    attempt=dict(st,attempt_id='a1',plate_track_id=7,entity_id=4,mt_invocation_id='mt1',f6_mz_invocation_id='mz1',
                 mz_executed=True,consensus_prediction='ABC123')
    descriptor=dict(capabilities={display.CAPABILITY:True},f6_display_file=display.FILE,
                    f6_display_clock='ANDROID_ELAPSED_REALTIME',f6_display_unit='ns')
    summary=dict(schema='alpr.f6_display_summary.v1',complete=complete,pending_loss_unknown=False,pending_draws=0,loss_count=0,
        events_persisted=2,events_expected=2,events_written=2,draws_requested=1,draws_completed=1)
    session=dict(session_id='SYNTHETIC',f6_display_requested=True,f6_display_evidence=summary,tv_bbox_crop=dict(digest_sha256=frozen))
    f6=dict(available=True,mt_invocations={'mt1':dict(source_stamp=st,frame_key=key)},
            mz_invocations={'mz1':dict(attempt_id='a1',mt_invocation_id='mt1',source_stamp=st,status='RETURNED')})
    evidence=dict(available=True,rows=[dict(frame_key=key,source_stamp=st)])
    if mutate:mutate(rows,attempt,session,descriptor)
    contents={display.FILE:('\n'.join(json.dumps(r) for r in rows)+'\n').encode(),
              'samples/attempts.jsonl':(json.dumps(attempt)+'\n').encode(),entry:pixels}
    manifest=dict(entry_sha256={k:hashlib.sha256(v).hexdigest() for k,v in contents.items()})
    path=tmp_path/'synthetic.alprsession'
    with zipfile.ZipFile(path,'w') as z:
        for name,data in contents.items():z.writestr(name,data)
    return path,descriptor,session,manifest,f6,evidence


def load(args):
    path,*rest=args
    with zipfile.ZipFile(path) as z:return display.read_extension(z,*rest)


def test_verified_pixels_and_attempt_source_are_joined_without_text_identity(tmp_path):
    r=load(fixture(tmp_path));d=r['draws'][0]
    assert r['status']=='VALID' and d['evaluable']
    assert d['readings'][0]['mz_invocation_id']=='mz1'
    assert d['readings'][0]['source_stamp']['source_timestamp_nanos']==9007199254740993
    assert r['physical_acceptance']=='NOT_VERIFIED'


@pytest.mark.parametrize('fault',['track','stamp','mz_parent','text','pixel_sha','clock','false_complete','sequence'])
def test_forged_identity_or_integrity_is_rejected(tmp_path,fault):
    def mutate(rows,a,s,d):
        r=rows[1];reading=r['overlay']['readings'][0]
        if fault=='track':reading['plate_track_id']=99
        if fault=='stamp':reading['source_stamp']=dict(reading['source_stamp'],source_sequence=99)
        if fault=='mz_parent':reading['mz_invocation_id']='foreign'
        if fault=='text':reading['consensus_text']='AB9999'
        if fault=='pixel_sha':r['pixels']['sha256']='0'*64
        if fault=='clock':r['frame_commit_elapsed_nanos']=1
        if fault=='false_complete':s['f6_display_evidence']['pending_draws']=1
        if fault=='sequence':r['sequence']=3
    with pytest.raises(ValueError):load(fixture(tmp_path,mutate))


@pytest.mark.parametrize('state',['hidden_window','clipped','setter_only','no_hardware','unbound'])
def test_missing_render_proof_remains_na_not_no_read(tmp_path,state):
    def mutate(rows,a,s,d):
        r=rows[1]
        if state=='hidden_window':r['window_visible']=False
        if state=='clipped':r['overlay']['readings'][0]['full_text_visible']=False
        if state=='setter_only':r['overlay']['state']='DRAW_NOT_OBSERVED'
        if state=='no_hardware':r.update(pixel_status='NO_HARDWARE_FRAME_COMMIT',frame_commit_elapsed_nanos=None);r.pop('pixels')
        if state=='unbound':r['overlay']['readings'][0]['source_binding']='UNPROVEN'
    r=load(fixture(tmp_path,mutate))
    assert r['status']=='VALID' and r['draws'][0]['evaluable'] is False


def test_legacy_absence_is_not_an_empty_display(tmp_path):
    p=tmp_path/'empty.zip'
    with zipfile.ZipFile(p,'w'):pass
    with zipfile.ZipFile(p) as z:r=display.read_extension(z,{}, {}, {}, {}, {})
    assert r['status']=='ABSENT' and not r['available'] and r['draws']==[]


def test_empty_layers_are_evaluable_only_with_real_render_capture(tmp_path):
    def mutate(rows,*_):rows[1]['overlay']['readings']=[]
    r=load(fixture(tmp_path,mutate));assert r['draws'][0]['evaluable'] and not r['draws'][0]['readings']


def test_declared_loss_is_partial_and_never_auto_complete(tmp_path):
    def mutate(rows,a,s,d):s['f6_display_evidence'].update(pending_draws=1,pending_loss_unknown=True)
    r=load(fixture(tmp_path,mutate,complete=False));assert r['status']=='PARTIAL'


def test_non_reading_flag_cannot_hide_a_real_registration(tmp_path):
    def mutate(rows,*_):rows[1]['overlay']['readings'][0]['non_reading_label']=True
    with pytest.raises(ValueError,match='Non-reading label contradicts'):
        load(fixture(tmp_path,mutate))


def test_raw_display_and_consensus_are_kept_as_different_fields(tmp_path):
    def mutate(rows,a,*_):
        reading=rows[1]['overlay']['readings'][0]
        reading.update(reading_kind='RAW_MZ',reading_text='XYZ',drawn_text='T1: XYZ')
        a['raw_prediction']='XYZ'
    r=load(fixture(tmp_path,mutate));reading=r['draws'][0]['readings'][0]
    assert reading['reading_text']=='XYZ' and reading['consensus_text']=='ABC123' and r['draws'][0]['evaluable']


def test_prefix_of_actual_render_is_not_the_displayed_registration(tmp_path):
    def mutate(rows,*_):rows[1]['overlay']['readings'][0]['drawn_text']='T1: ABC1239'
    with pytest.raises(ValueError,match='Rendered/reading'):load(fixture(tmp_path,mutate))
