"""Evaluate observed F6 display states alongside (never in place of) FIRST-MT.

An exposure's terminal state is the last fully bracketed draw. A changed state
in the uncertain transition interval makes the terminal outcome N/A. Text is
associated by recorded attempt and native geometry, never by text similarity.
"""
from __future__ import annotations
from bisect import bisect_right, bisect_left
from copy import deepcopy
from . import photo_reference as photo
from ..registration_text import normalize_registration

POLICY = 'F6_DISPLAY_BRACKETED_TERMINAL_V1'
MAX_CONTEXT_GAP_NS = 600_000_000


def _signature(draw, source_identity=None):
    readings = [(r.get('plate_track_id'), source_identity(r) if source_identity else r.get('source_frame_key'), r.get('reading_text', r.get('consensus_text')),
                 r.get('binding_status'), r.get('full_text_visible'), r.get('reading_kind','CONSENSUS'), r.get('confirmed'))
                for r in draw.get('readings', []) if r.get('binding_status') != 'NON_READING']
    return (draw.get('window_visible'), draw.get('window_has_focus'), tuple(sorted(readings, key=repr)),
            tuple(draw.get(k, {}).get('state') == 'HIDDEN' for k in ('overlay', 'tray')))


def _empty(exposure, state, reason):
    return dict(exposure_id=exposure['exposure_id'], photo_sha256=exposure['photo_sha256'],
                status='N/A', reason=reason, correct=None, wrong=None, no_read=None, false_positive_reads=None,
                negative_correct_silence=None, selected_draw_id=None,
                plates=[dict(plate_id=o['object_id'], text_state=photo.text_kind(o),
                             gt_text=o.get('gt_text') if photo.text_kind(o)=='FULL_TEXT' else None,
                             outcome='N/A', displayed_texts=None, time_to_terminal_read_ms=None, confirmed_consensus_texts=None, time_to_confirmed_consensus_ms=None) for o in state['objects']])


def native_associations(exposure, state, frame, material, manifest):
    from . import final180_mobile as mobile, final180_markers as markers
    if not frame or frame.get('geometry_status') != 'PASS':
        return None
    copied = deepcopy(frame)
    size = [material.images[exposure['image_id']][k] for k in ('width','height')]
    projected=[]
    for obj in state['objects']:
        if obj.get('quad') is None:return None
        quad, chain = markers.transform_gt(obj['quad'], size, manifest['layout'], frame['marker_decoding'])
        projected.append(dict(plate_id=obj['object_id'], quad=quad, bbox=mobile._bbox(quad), chain=chain))
    copied['projected_gt']=projected
    scored=mobile.score_frame(exposure, state, copied)
    if scored['status']!='MEASURED':return None
    return {p['attempt_id']:p['plate_id'] for p in scored['plates'] if p.get('attempt_id')}


def evaluate_display(evidence, frames, manifest, states, *, association_resolver, pc_rows=()):
    """Pure scorer. The caller supplies the existing native geometry association."""
    exposures=manifest['exposures']; frame_by_key={f['frame_key']:f for f in frames}
    result=dict(schema='alpr.f6_display_evaluation.v1', policy=POLICY,
                time_basis='ANDROID_CAMERA_CALLBACK_RECEIPT_TO_SUBMITTED_DRAW',
                timing_limit='Observed receipt and frame commit; not photon onset or human perception time',
                max_context_gap_ns=MAX_CONTEXT_GAP_NS, physical_acceptance='NOT_VERIFIED',
                source_file=evidence.get('source_file'), source_sha256=evidence.get('source_sha256'), rows=[], draws=[], contexts=[])
    reason='DISPLAY_EVIDENCE_ABSENT' if not evidence.get('available') else 'DISPLAY_STREAM_INCOMPLETE' if evidence.get('status')!='VALID' else ''
    contexts=[]
    for item in evidence.get('contexts',[]):
        f=frame_by_key.get(item['frame_key'],{}); decoded=f.get('marker_decoding') or {}
        phase='P' if f.get('identity_status')=='PASS' else 'T' if decoded.get('pair_verified') is True and decoded.get('phase')=='T' else 'UNKNOWN'
        contexts.append(dict(item, phase=phase, exposure_id=f.get('exposure_id') if phase=='P' else None))
    contexts.sort(key=lambda c:c.get('observed_elapsed_nanos') if c.get('observed_elapsed_nanos') is not None else -1)
    result['contexts']=contexts
    if any(type(c.get('observed_elapsed_nanos')) is not int for c in contexts):reason=reason or 'CONTEXT_CLOCK_UNPROVEN'
    known=[c for c in contexts if type(c.get('observed_elapsed_nanos')) is int]
    times=[c['observed_elapsed_nanos'] for c in known]
    if len(set(times))!=len(times):reason=reason or 'CONTEXT_TIME_AMBIGUOUS'
    draws=sorted(evidence.get('draws',[]),key=lambda r:(r['draw_started_elapsed_nanos'],r['draw_id']))
    qualified=[]
    for draw in draws:
        d=dict(draw, exposure_id=None, context_status='N/A', context_reason='MISSING_CONTEXT_BRACKET')
        start=draw['draw_started_elapsed_nanos'];end=draw.get('pixel_copy_completed_elapsed_nanos',start)
        i=bisect_right(times,start)-1;j=bisect_left(times,end)
        if i>=0 and j<len(known) and i<j:
            before,after=known[i],known[j]
            declared=next((c for c in known if c['frame_key']==(draw.get('context') or {}).get('frame_key')),None)
            if after['observed_elapsed_nanos']-before['observed_elapsed_nanos']>MAX_CONTEXT_GAP_NS:
                d['context_reason']='CONTEXT_GAP_TOO_LARGE'
            elif before['phase']==after['phase']=='P' and before['exposure_id']==after['exposure_id'] and declared and declared['exposure_id']==before['exposure_id']:
                d.update(exposure_id=before['exposure_id'],context_status='PASS',context_reason='',
                         context_before=before['frame_key'],context_after=after['frame_key'])
                qualified.append(d)
            else:d['context_reason']='TRANSITION_OR_UNIDENTIFIED_CONTEXT'
        result['draws'].append(d)
    pc={r['exposure_id']:r for r in pc_rows};associations={}
    def state_of(draw, exposure, state):
        if not draw.get('evaluable'):return None,draw.get('reason') or 'DRAW_NOT_EVALUABLE'
        assigned={o['object_id']:set() for o in state['objects']};extra=[];seen=set()
        for reading in draw.get('readings',[]):
            if reading['binding_status']=='NON_READING':continue
            if reading['binding_status']!='BOUND':return None,'READING_EVIDENCE_INCOMPLETE'
            # Same source reading in tray and overlay is one result, not two plates.
            reading_text=reading.get('reading_text',reading.get('consensus_text'))
            key=(reading['attempt_id'],reading_text)
            if key in seen:continue
            seen.add(key)
            source=frame_by_key.get(reading['source_frame_key'])
            if not source or source.get('identity_status')!='PASS':return None,'READING_PHOTOGRAPH_UNASSIGNED'
            if source.get('exposure_id')!=exposure['exposure_id'] or state['presence']=='NO_PLATES':
                extra.append(dict(reading,reason='STALE_SOURCE_PHOTOGRAPH' if source.get('exposure_id')!=exposure['exposure_id'] else 'NEGATIVE_DISPLAYED_TEXT'));continue
            cache_key=(exposure['exposure_id'],source['frame_key'])
            if cache_key not in associations:associations[cache_key]=association_resolver(exposure,state,source)
            mapping=associations[cache_key]
            if mapping is None:return None,'DISPLAY_GEOMETRY_ASSOCIATION_UNPROVEN'
            pid=mapping.get(reading['attempt_id'])
            if pid is None:extra.append(dict(reading,reason='UNMATCHED_DISPLAYED_TEXT'));continue
            if pid not in assigned:return None,'DISPLAY_GT_ASSOCIATION_CONFLICT'
            assigned[pid].add(reading_text)
        return (assigned,extra),''
    def source_identity(reading, exposure, state):
        source=frame_by_key.get(reading.get('source_frame_key'))
        if not source or source.get('identity_status')!='PASS':return ('UNKNOWN',reading.get('source_frame_key'))
        origin=source.get('exposure_id')
        if origin!=exposure['exposure_id'] or state['presence']=='NO_PLATES':return (origin,reading.get('plate_track_id'))
        key=(exposure['exposure_id'],source['frame_key'])
        if key not in associations:associations[key]=association_resolver(exposure,state,source)
        mapping=associations[key]
        return (origin,mapping.get(reading.get('attempt_id'),('FP',reading.get('plate_track_id')))) if mapping is not None else ('UNKNOWN_GEOMETRY',source['frame_key'])
    def consensus_for(draw, exposure, state, plate_id):
        values=set()
        for r in draw.get('readings',[]):
            if r.get('binding_status')!='BOUND' or r.get('reading_kind','CONSENSUS')!='CONSENSUS' or r.get('confirmed') is not True:continue
            if source_identity(r,exposure,state)==(exposure['exposure_id'],plate_id):values.add(r.get('reading_text',r.get('consensus_text')))
        return sorted(values)
    for exposure in exposures:
        state=states[exposure['exposure_id']];row=_empty(exposure,state,reason)
        result['rows'].append(row)
        if reason:continue
        if state.get('presence')=='UNRESOLVED':row['reason']='REFERENCE_UNRESOLVED';continue
        if pc and pc.get(exposure['exposure_id'],{}).get('status')!='COMPLETED':row['reason']='PC_EXPOSURE_NOT_COMPLETED';continue
        indices=[i for i,c in enumerate(known) if c['exposure_id']==exposure['exposure_id'] and c['phase']=='P']
        eligible=[d for d in qualified if d['exposure_id']==exposure['exposure_id']]
        if not indices or not eligible:row['reason']='NO_BRACKETED_DRAW';continue
        first,last=min(indices),max(indices)
        if any(known[i]['exposure_id']!=exposure['exposure_id'] for i in range(first,last+1)):
            row['reason']='EXPOSURE_CONTEXT_NONCONTIGUOUS';continue
        if last+1>=len(known) or known[last+1]['phase']=='UNKNOWN':row['reason']='EXPOSURE_END_UNPROVEN';continue
        terminal=eligible[-1];closing=known[last+1]['observed_elapsed_nanos'];origin=known[first]['observed_elapsed_nanos']
        signature=lambda d:_signature(d,lambda r:source_identity(r,exposure,state))
        boundary=[d for d in draws if terminal['draw_started_elapsed_nanos']<d['draw_started_elapsed_nanos']<closing]
        if any(signature(d)!=signature(terminal) for d in boundary):row['reason']='TERMINAL_BOUNDARY_AMBIGUOUS';continue
        value,error=state_of(terminal,exposure,state)
        if value is None:row['reason']=error;continue
        assigned,extra=value
        row.update(status='MEASURED',reason='',correct=0,wrong=0,no_read=0,false_positive_reads=len(extra),
                   extra_readings=extra,selected_draw_id=terminal['draw_id'],source_pixel_evidence=terminal.get('pixels'),
                   first_observed_elapsed_nanos=origin,terminal_commit_elapsed_nanos=terminal['frame_commit_elapsed_nanos'],
                   negative_correct_silence=not extra if state['presence']=='NO_PLATES' else None)
        for plate in row['plates']:
            texts=sorted(assigned[plate['plate_id']]);plate['displayed_texts']=texts
            if plate['text_state']!='FULL_TEXT':plate['outcome']='UNREADABLE_GT';continue
            if not texts:plate['outcome']='NO_READ';plate['confirmed_consensus_texts']=[];row['no_read']+=1;continue
            exact=len(texts)==1 and normalize_registration(texts[0])==normalize_registration(plate['gt_text'])
            plate['outcome']='EXACT' if exact else 'WRONG' if len(texts)==1 else 'CONFLICTING_VISIBLE_READINGS'
            row['correct']+=int(exact);row['wrong']+=int(not exact)
            # Start of the final stable suffix, never best-of-later raw OCR.
            first_commit=terminal['frame_commit_elapsed_nanos']
            for earlier in reversed(eligible[:-1]):
                if any(earlier['draw_started_elapsed_nanos'] < d['draw_started_elapsed_nanos'] < first_commit and signature(d) != signature(terminal) for d in draws):break
                previous,_=state_of(earlier,exposure,state)
                if previous is None or sorted(previous[0][plate['plate_id']])!=texts:break
                first_commit=earlier['frame_commit_elapsed_nanos']
            plate['time_to_terminal_read_ms']=(first_commit-origin)/1_000_000
            consensus=consensus_for(terminal,exposure,state,plate['plate_id']);plate['confirmed_consensus_texts']=consensus
            if consensus:
                first_consensus=terminal['frame_commit_elapsed_nanos']
                for earlier in reversed(eligible[:-1]):
                    previous,_=state_of(earlier,exposure,state)
                    if previous is None or consensus_for(earlier,exposure,state,plate['plate_id'])!=consensus:break
                    if any(earlier['draw_started_elapsed_nanos'] < d['draw_started_elapsed_nanos'] < first_consensus and signature(d)!=signature(terminal) for d in draws):break
                    first_consensus=earlier['frame_commit_elapsed_nanos']
                plate['time_to_confirmed_consensus_ms']=(first_consensus-origin)/1_000_000
    result['summary']=summarize_display(result['rows'],planned_exposures=len(exposures))
    return result


def summarize_display(rows, *, planned_exposures):
    """Native render summary, also used for overlapping photograph groups."""
    measured=[r for r in rows if r['status']=='MEASURED']
    readable=sum(p['text_state']=='FULL_TEXT' for r in rows for p in r['plates'])
    covered=sum(p['text_state']=='FULL_TEXT' for r in measured for p in r['plates'])
    latencies=sorted(p['time_to_terminal_read_ms'] for r in measured for p in r['plates'] if p['time_to_terminal_read_ms'] is not None)
    consensus_latencies=sorted(p['time_to_confirmed_consensus_ms'] for r in measured for p in r['plates'] if p['time_to_confirmed_consensus_ms'] is not None)
    def percentile(q,values=latencies):
        if not values:return None
        at=(len(values)-1)*q;lo=int(at);hi=min(lo+1,len(values)-1)
        return values[lo]+(values[hi]-values[lo])*(at-lo)
    correct=sum(r['correct'] for r in measured)
    return dict(planned_exposures=planned_exposures,measured_exposures=len(measured),unknown_exposures=planned_exposures-len(measured),
        readable_gt=readable,covered_readable_gt=covered,correct=correct if measured else None,
        wrong=sum(r['wrong'] for r in measured) if measured else None,no_read=sum(r['no_read'] for r in measured) if measured else None,
        false_positive_reads=sum(r['false_positive_reads'] for r in measured) if measured else None,
        evaluable_negatives=sum(r['negative_correct_silence'] is not None for r in measured),
        negative_correct_silences=sum(r['negative_correct_silence'] is True for r in measured) if measured else None,
        exact_rate=correct/readable if readable and readable==covered else None,
        terminal_read_latency_ms=dict(n=len(latencies),p50=percentile(.5),p95=percentile(.95)),
        confirmed_consensus_latency_ms=dict(n=len(consensus_latencies),p50=percentile(.5,consensus_latencies),p95=percentile(.95,consensus_latencies)),
        evidence_complete=len(measured)==planned_exposures and bool(planned_exposures),physical_acceptance='NOT_VERIFIED')
