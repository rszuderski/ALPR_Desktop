"""Synthetic terminal-display scoring tests; never an Android/TV acceptance."""
from copy import deepcopy
from auto_annotation_tool.ranking.final180_display import evaluate_display

N=1_000_000


def setup():
    exposures=[dict(exposure_id='p',photo_sha256='1'*64,source_role='POSITIVE'),dict(exposure_id='n',photo_sha256='2'*64,source_role='NEGATIVE')]
    states={'p':dict(presence='PRESENT',objects=[dict(object_id='g1',gt_text='ABC',text_state='FULL_TEXT'),
        dict(object_id='g2',gt_text='DEF',text_state='FULL_TEXT'),dict(object_id='g3',gt_text='',text_state='UNREADABLE_TEXT')]),
        'n':dict(presence='NO_PLATES',objects=[])}
    contexts=[];frames=[]
    for i,(time,exposure) in enumerate([(0,'T'),(200,'p'),(400,'p'),(600,'p'),(800,'T'),(1000,'n'),(1200,'n'),(1400,'n'),(1600,'T')]):
        key=f'f{i}';contexts.append(dict(frame_key=key,observed_elapsed_nanos=(time+1)*N))
        frames.append(dict(frame_key=key,identity_status='PASS' if exposure!='T' else 'N/A',exposure_id=exposure if exposure!='T' else None,
                           marker_decoding=dict(pair_verified=True,phase='T' if exposure=='T' else 'P')))
    def reading(a,text):return dict(attempt_id=a,source_frame_key='f1',plate_track_id=1 if a=='a1' else 2,consensus_text=text,
                                  binding_status='BOUND',full_text_visible=True)
    def draw(i,t,context,readings):return dict(draw_id=i,draw_started_elapsed_nanos=t*N,frame_commit_elapsed_nanos=(t+10)*N,
        pixel_copy_completed_elapsed_nanos=(t+20)*N,context=dict(frame_key=context),evaluable=True,reason='',
        window_visible=True,window_has_focus=True,readings=readings,pixels=dict(entry='synthetic.jpg'),
        overlay=dict(state='DRAWN'),tray=dict(state='HIDDEN'))
    draws=[draw(1,250,'f1',[reading('a1','ABC'),reading('a2','WRONG')]),draw(2,450,'f2',[reading('a1','ABC'),reading('a2','WRONG')]),
           draw(3,1050,'f5',[]),draw(4,1250,'f6',[])]
    evidence=dict(available=True,status='VALID',contexts=contexts,draws=draws)
    return evidence,frames,dict(exposures=exposures),states,reading,draw


def run(data,resolver=None):
    e,f,m,s,*_=data
    return evaluate_display(e,f,m,s,association_resolver=resolver or (lambda *args:{'a1':'g1','a2':'g2'}))


def test_multi_plate_wrong_and_negative_silence_are_distinct():
    r=run(setup());p,n=r['rows']
    assert p['status']==n['status']=='MEASURED'
    assert (p['correct'],p['wrong'],p['no_read'])==(1,1,0)
    assert p['plates'][2]['outcome']=='UNREADABLE_GT'
    assert n['negative_correct_silence'] is True
    assert p['plates'][0]['time_to_terminal_read_ms']==59
    assert r['summary']['physical_acceptance']=='NOT_VERIFIED'


def test_no_read_is_known_empty_draw_not_absent_evidence():
    data=setup();data[0]['draws'][0]['readings']=[];data[0]['draws'][1]['readings']=[]
    p=run(data)['rows'][0];assert p['status']=='MEASURED' and p['no_read']==2
    assert all(x['time_to_terminal_read_ms'] is None for x in p['plates'])
    data[0]['available']=False
    r=run(data);assert all(x['correct'] is None and x['no_read'] is None for x in r['rows'])
    assert r['summary']['exact_rate'] is None


def test_duplicate_tray_and_overlay_is_not_two_plates():
    data=setup()
    for d in data[0]['draws'][:2]:d['readings'].append(deepcopy(d['readings'][0]))
    r=run(data);assert r['rows'][0]['correct']==1 and r['rows'][0]['false_positive_reads']==0


def test_conflicting_visible_results_never_choose_correct_text():
    data=setup();data[0]['draws'][1]['readings'].append(data[4]('a1','WRONG'))
    p=run(data)['rows'][0];assert p['plates'][0]['outcome']=='CONFLICTING_VISIBLE_READINGS' and p['correct']==0


def test_last_invalid_draw_does_not_fall_back_to_earlier_success():
    data=setup();data[0]['draws'][1].update(evaluable=False,reason='PIXEL_COPY_BUSY')
    p=run(data)['rows'][0];assert p['status']=='N/A' and p['correct'] is None and p['reason']=='PIXEL_COPY_BUSY'


def test_changed_text_in_uncertain_transition_blocks_terminal_result():
    data=setup();data[0]['draws'].append(data[5](5,700,'f3',[data[4]('a1','DIFFERENT')]))
    p=run(data)['rows'][0];assert p['status']=='N/A' and p['reason']=='TERMINAL_BOUNDARY_AMBIGUOUS'


def test_stale_visible_text_on_negative_is_false_positive():
    data=setup()
    for d in data[0]['draws'][2:]:d['readings']=[data[4]('a1','ABC')]
    p=run(data)['rows'][1];assert p['status']=='MEASURED' and p['false_positive_reads']==1 and p['negative_correct_silence'] is False


def test_same_text_does_not_associate_without_geometry():
    r=run(setup(),resolver=lambda *args:None)
    assert r['rows'][0]['status']=='N/A' and r['rows'][0]['reason']=='DISPLAY_GEOMETRY_ASSOCIATION_UNPROVEN'


def test_missing_end_or_unlocated_context_is_not_negative_success():
    data=setup();data[0]['contexts'].pop()
    p=run(data)['rows'][1];assert p['status']=='N/A' and p['negative_correct_silence'] is None
    data=setup();data[1][6]['identity_status']='N/A';data[1][6]['marker_decoding']={}
    p=run(data)['rows'][1];assert p['status']=='N/A'


def test_global_stream_loss_never_turns_into_model_failure():
    data=setup();data[0]['status']='PARTIAL'
    r=run(data);assert all(x['status']=='N/A' for x in r['rows']) and r['summary']['no_read'] is None


def test_missing_clock_is_unknown_not_an_ignored_source_frame():
    data=setup();data[0]['contexts'][0]['observed_elapsed_nanos']=None
    r=run(data)
    assert all(x['reason']=='CONTEXT_CLOCK_UNPROVEN' and x['correct'] is None for x in r['rows'])


def test_context_only_camera_frames_do_not_replace_first_actual_mt():
    from auto_annotation_tool.ranking.final180_mobile import select_first
    context=dict(exposure_id='p',identity_status='PASS',frame_key='context',captured_elapsed_nanos=10,
                 source_stamp=dict(source_sequence=1),mt_invocation_ids=[])
    model=dict(exposure_id='p',identity_status='PASS',frame_key='model',captured_elapsed_nanos=20,
               source_stamp=dict(source_sequence=2),mt_invocation_ids=['actual-mt'])
    assert select_first('p',[context,model])==(model,'')
    assert select_first('p',[context])==(None,'NOT_RUN_OBSERVED_NO_STARTED_MT')


def test_refresh_of_source_frame_for_same_gt_does_not_create_false_boundary_change():
    data=setup()
    for r in data[0]['draws'][1]['readings']:r['source_frame_key']='f2'
    last=data[5](5,700,'f3',[data[4]('a1','ABC'),data[4]('a2','WRONG')])
    for r in last['readings']:r['source_frame_key']='f3'
    data[0]['draws'].append(last)
    p=run(data)['rows'][0]
    assert p['status']=='MEASURED' and p['plates'][0]['time_to_terminal_read_ms']==59


def test_raw_text_does_not_supply_confirmed_consensus_latency():
    data=setup()
    for r in data[0]['draws'][0]['readings']:r.update(reading_kind='RAW_MZ',confirmed=True)
    for r in data[0]['draws'][1]['readings']:r.update(reading_kind='CONSENSUS',confirmed=True)
    result=run(data);p=result['rows'][0]
    assert p['plates'][0]['confirmed_consensus_texts']==['ABC']
    assert p['plates'][0]['time_to_confirmed_consensus_ms']==259
    assert result['summary']['confirmed_consensus_latency_ms']['n']==2
