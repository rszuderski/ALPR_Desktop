"""Source-bound draw/pixel evidence in the existing F6 session reader.

Transport validity, evaluability and physical-device acceptance are distinct.
A valid legacy archive has ABSENT display evidence, never an invented empty HUD.
"""
from __future__ import annotations
import io
import re
from PIL import Image
from .mobile_f6_execution_evidence import checked_rows, checked_hash
from .mobile_scene_evidence import integer, stamp, safe_path
from . import mobile_tv_bbox_evidence as tv

CAPABILITY = 'f6_display_v1'
FILE = 'samples/f6_display.jsonl'
SCHEMA = 'alpr.f6_display_event.v1'
STAMP = ('scene_generation', 'visual_epoch', 'camera_transform_generation', 'source_sequence',
         'source_timestamp_nanos', 'source_timestamp_domain')


def require(value, reason):
    if not value:
        raise ValueError('F6_DISPLAY_CONTRACT: ' + reason)


def absent():
    return dict(available=False, status='ABSENT', contexts=[], draws=[], physical_acceptance='NOT_VERIFIED')


def _identity(context, frozen, frames):
    require(isinstance(context, dict), 'Context object')
    st = context['source_stamp']; stamp(st)
    key = context['frame_key']
    require(key == tv.digest(dict(source_stamp=st, snapshot=frozen)), 'Frame key/source mismatch')
    require(key in frames and frames[key]['source_stamp'] == st, 'Context absent from native TV frame registry')
    recorded = integer(context['recorded_elapsed_nanos'])
    observed = context.get('observed_elapsed_nanos')
    if observed is not None:
        require(integer(observed) <= recorded, 'Source receipt after capture')
    return key


def _reading(row, attempts, f6):
    value = dict(row, binding_status='N/A', reason='DISPLAY_SOURCE_UNPROVEN')
    require(isinstance(row.get('drawn_text'), str), 'Drawn text type')
    require(type(row.get('non_reading_label', False)) is bool, 'Non-reading flag')
    if row.get('non_reading_label'):
        require(bool(re.fullmatch(r'(?:T|Tablica)\s*#?\d*(?:\s*[\u00b7:]?\s*(?:Weryfikacja|oczekuje|\u2026))?', row['drawn_text'], re.IGNORECASE)) or row['drawn_text']=='MT BBOX \u2014 brak Pose', 'Non-reading label contradicts drawn text')
    if not row['drawn_text'] or row.get('non_reading_label'):
        return dict(value, binding_status='NON_READING', reason='')
    if row.get('source_binding') != 'BOUND':
        return value
    aid = row.get('attempt_id'); attempt = attempts.get(aid)
    if not attempt:
        return dict(value, reason='DRAW_ATTEMPT_MISSING')
    st = row.get('source_stamp'); stamp(st)
    require(all(st[k] == attempt.get(k) for k in STAMP), 'Draw/attempt SourceStamp conflict')
    require(integer(row['plate_track_id']) > 0 and row['plate_track_id'] == attempt.get('plate_track_id'), 'Draw/attempt track conflict')
    mt = row.get('mt_invocation_id')
    require(mt and mt == attempt.get('mt_invocation_id') and mt in f6['mt_invocations'], 'Draw MT identity')
    require(f6['mt_invocations'][mt]['source_stamp'] == st, 'Draw/MT source conflict')
    mz = row.get('mz_invocation_id') or None
    if mz:
        require(mz == attempt.get('f6_mz_invocation_id') and mz in f6['mz_invocations'], 'Draw MZ identity')
        call = f6['mz_invocations'][mz]
        require(call['attempt_id'] == aid and call['mt_invocation_id'] == mt and call['source_stamp'] == st, 'Draw/MZ parent conflict')
        if call['status'] == 'INTERRUPTED':
            return dict(value, reason='DRAW_MZ_INCOMPLETE')
    elif attempt.get('mz_executed') is not False:
        return dict(value, reason='DRAW_MZ_EXECUTION_UNKNOWN')
    kind = row.get('reading_kind', 'CONSENSUS')
    require(kind in {'CONSENSUS', 'RAW_MZ'}, 'Unknown displayed reading kind')
    text = row.get('reading_text', row.get('consensus_text'))
    require(isinstance(text, str) and text.strip() and re.search(r'(?<![A-Za-z0-9])'+re.escape(text.strip())+r'(?![A-Za-z0-9])', row['drawn_text']), 'Rendered/reading text conflict')
    field = 'consensus_prediction' if kind == 'CONSENSUS' else 'raw_prediction'
    require(field in attempt and str(attempt[field]).strip() == text.strip(), 'Attempt/displayed field conflict')
    value.update(reading_text=text, reading_kind=kind)
    require(type(row.get('confirmed')) is bool, 'Confirmation flag')
    if row.get('full_text_visible') is not True or row.get('hardware_canvas') is not True:
        return dict(value, reason='TEXT_CLIPPED_HIDDEN_OR_NOT_HARDWARE_DRAWN')
    return dict(value, binding_status='BOUND', reason='', mt_invocation_id=mt, mz_invocation_id=mz,
                source_frame_key=f6['mt_invocations'][mt]['frame_key'])


def read_extension(archive, descriptor, session, manifest, f6, tv_evidence):
    enabled = (descriptor.get('capabilities') or {}).get(CAPABILITY, False)
    require(type(enabled) is bool, 'Capability boolean')
    require(enabled == (session.get('f6_display_requested') is True), 'Requested/capability mismatch')
    if not enabled:
        require(FILE not in archive.namelist(), 'Undeclared display stream')
        return absent()
    require(f6.get('available') and tv_evidence.get('available'), 'Native F6/TV evidence required')
    require(descriptor.get('f6_display_file') == FILE and descriptor.get('f6_display_clock') == 'ANDROID_ELAPSED_REALTIME'
            and descriptor.get('f6_display_unit') == 'ns', 'Path/clock/unit declaration')
    summary = session.get('f6_display_evidence') or {}
    require(summary.get('schema') == 'alpr.f6_display_summary.v1', 'Summary schema')
    require(type(summary.get('complete')) is bool and type(summary.get('pending_loss_unknown')) is bool, 'Completeness flags')
    frames = {r['frame_key']: r for r in tv_evidence['rows']}
    frozen = session['tv_bbox_crop']['digest_sha256']
    attempts = {r['attempt_id']: r for r in checked_rows(archive, 'samples/attempts.jsonl', manifest,
                                                       allow_malformed=not summary['complete'])}
    contexts, draws, malformed, gaps, ids, by_key = [], [], [], [], set(), {}
    last = count = 0
    for row in checked_rows(archive, FILE, manifest, allow_malformed=not summary['complete'], diagnostics=malformed):
        require(row.get('schema') == SCHEMA and row.get('session_id') == session['session_id'], 'Row identity')
        require(row.get('time_domain') == 'ANDROID_ELAPSED_REALTIME', 'Row clock')
        sequence = integer(row['sequence']); require(sequence > last, 'Sequence duplicate/order')
        if sequence != last + 1: gaps.append([last+1, sequence-1])
        last = sequence; count += 1; integer(row['recorded_elapsed_nanos'])
        event = row.get('event')
        if event == 'GAP':
            gaps.append(row.get('reason') or 'DECLARED_GAP'); continue
        if event == 'CONTEXT':
            context = row['context']; key = _identity(context, frozen, frames)
            require(key not in by_key, 'Duplicate context identity')
            by_key[key] = context; contexts.append(dict(context, event_sequence=sequence)); continue
        require(event == 'DRAW', 'Unknown event')
        draw = dict(row, readings=[], evaluable=False, reason='RENDER_NOT_VERIFIED')
        draw_id = integer(row['draw_id']); require(draw_id not in ids and draw_id > 0, 'Draw duplicate/id'); ids.add(draw_id)
        started = integer(row['draw_started_elapsed_nanos']); committed = row.get('frame_commit_elapsed_nanos')
        copied = integer(row['pixel_copy_completed_elapsed_nanos'])
        require(copied >= started, 'Pixel completion before draw')
        if committed is not None: require(started <= integer(committed) <= copied, 'Commit time order')
        if row.get('context') is not None:
            key = _identity(row['context'], frozen, frames)
            require(key in by_key and by_key[key] == row['context'], 'Draw context not previously registered')
            observed = row['context'].get('observed_elapsed_nanos')
            require(observed is None or observed <= started, 'Future context at draw')
        for surface_name in ('overlay', 'tray'):
            surface = row[surface_name]; require(isinstance(surface, dict), 'Surface object')
            require(surface.get('state') in {'DRAWN', 'CACHED_DRAW', 'HIDDEN', 'DRAW_NOT_OBSERVED'}, 'Surface state')
            require(isinstance(surface.get('readings'), list) and len(surface['readings']) <= 256, 'Reading population')
            require(surface['state'] != 'HIDDEN' or not surface['readings'], 'Hidden surface has drawn readings')
            draw['readings'].extend(dict(_reading(r, attempts, f6), surface=surface_name) for r in surface['readings'])
        pixel_status = row.get('pixel_status')
        if pixel_status == 'CAPTURED':
            pixels = row['pixels']; name = safe_path(pixels['entry'])
            require(name.startswith('samples/frames/f6-display-') and name.endswith('.jpg'), 'Pixel image path')
            require(archive.getinfo(name).file_size <= 20*1024*1024, 'Pixel image size')
            proof = checked_hash(archive, name, manifest)
            require(proof['sha256'] == pixels['sha256'], 'Pixel image SHA')
            with Image.open(io.BytesIO(archive.read(name))) as image:
                require(image.format == 'JPEG' and list(image.size) == [pixels['width'], pixels['height']]
                        and 0 < image.width * image.height <= 32_000_000, 'Pixel image dimensions')
                image.load()
            require(committed is not None, 'Captured pixels without frame commit')
            visible = all(row.get(k) is True for k in ('window_visible', 'window_has_focus', 'hardware_accelerated'))
            surfaces_known = all(row[k]['state'] != 'DRAW_NOT_OBSERVED' for k in ('overlay', 'tray'))
            draw.update(evaluable=visible and surfaces_known and all(r['binding_status'] in {'BOUND', 'NON_READING'} for r in draw['readings']),
                        reason='' if visible and surfaces_known else 'WINDOW_OR_DRAW_NOT_VERIFIED')
            if any(r['binding_status'] == 'N/A' for r in draw['readings']):draw['reason']='READING_EVIDENCE_INCOMPLETE'
        else:
            require('pixels' not in row, 'Pixels supplied with failed capture')
            draw['reason'] = str(pixel_status or 'PIXELS_ABSENT')
        draws.append(draw)
    require(integer(summary['events_persisted']) == count, 'Persisted count')
    loss = bool(malformed or gaps or summary.get('pending_loss_unknown') or summary.get('pending_draws')
                or summary.get('loss_count') or summary.get('projection_error_count'))
    if summary['complete']:
        require(not loss and contexts and draws and summary.get('events_expected') == count == summary.get('events_written')
                and summary.get('draws_requested') == len(draws) == summary.get('draws_completed'), 'False complete display claim')
    return dict(available=True, status='PARTIAL' if loss or not summary['complete'] else 'VALID',
                contexts=contexts, draws=draws, summary=summary, sequence_gaps=gaps, malformed_records=malformed,
                source_file=FILE, source_sha256=manifest['entry_sha256'][FILE], physical_acceptance='NOT_VERIFIED')
