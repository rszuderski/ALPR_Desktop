"""Native TV_BBOX_CROP v1 evidence validation; no inference or TV homography.

Wire decimals are retained for SetupJson/BigDecimal canonical hashes. Float32
rounding below validates the producer's translation; it never rewrites MT/GT.
"""
from __future__ import annotations

import csv
from datetime import datetime
from decimal import Decimal
import hashlib
import io
import json
import math
import re
from pathlib import Path
import struct
from types import SimpleNamespace
import zipfile

from .mobile_scene_evidence import safe_path, stamp, integer, _unique_fields

MODE = 'TV_BBOX_CROP'
FULL = 'CAMERA_FULL_FRAME'
CAPABILITY = 'tv_bbox_crop_v1'
SCHEMA = 'alpr.tv_bbox_crop.v1'
ROW_SCHEMA = 'alpr.tv_bbox_input.v1'
INDEX = 'samples/tv_bbox_inputs.jsonl'
EXPORT_FILE = 'tv_bbox_input_evidence.json'
NAMESPACE = 'tv_bbox_input_evidence'
EXPORT_SCHEMA = 'alpr.desktop_tv_bbox_input_evidence.v1'
STAMP = ('scene_generation', 'visual_epoch', 'camera_transform_generation',
         'source_sequence', 'source_timestamp_nanos', 'source_timestamp_domain')
CAMERA_SPACE, LOCAL_SPACE = 'camera_full_bitmap_xy', 'tv_bbox_local_xy'

IMAGE_PATH_NOTE = ('Obrazy z telefonu pokazują rzeczywiste wejście toru mobilnego; mogą mieć mniej szczegółów niż oryginalna fotografia. '
                   'To podgląd zapisanej sesji, nie nowy pomiar. F5A, F6 i Desktop/EVAL396 pozostają odrębnymi badaniami.')


def require(ok, reason):
    if not ok:
        raise ValueError('TV_BBOX_INPUT_INVALID: ' + reason)


def loads(value):
    def constant(token):
        raise ValueError('Non-finite JSON: ' + token)
    return json.loads(value, parse_float=Decimal, parse_constant=constant, object_pairs_hook=_unique_fields)


def plain(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def quote(value):
    # JSONObject.quote, including its non-ASCII escapes and </ handling.
    out, previous = [], ''
    escapes = {'"': '\\"', '\\': '\\\\', '\b': '\\b', '\t': '\\t',
               '\n': '\\n', '\f': '\\f', '\r': '\\r'}
    for ch in value:
        n = ord(ch)
        if ch in escapes:
            out.append(escapes[ch])
        elif ch == '/' and previous == '<':
            out.append('\\/')
        elif n < 32 or 0x80 <= n < 0xa0 or 0x2000 <= n < 0x2100:
            out.append('\\u%04x' % n)
        else:
            out.append(ch)
        previous = ch
    return '"' + ''.join(out) + '"'


def canonical(value):
    """SetupJson.canonical: sorted UTF-16 keys, plain BigDecimal, UTF-8 JSON."""
    if value is None:
        return 'null'
    if type(value) is bool:
        return 'true' if value else 'false'
    if type(value) is int:
        return str(value)
    if isinstance(value, (Decimal, float)):
        number = value if isinstance(value, Decimal) else Decimal(str(value))
        require(number.is_finite() and math.isfinite(float(number)) and abs(number.adjusted()) <= 1000,
                'Unsafe canonical number')
        if number == 0:
            return '0'
        text = format(number, 'f')
        return text.rstrip('0').rstrip('.') if '.' in text else text
    if isinstance(value, str):
        return quote(value)
    if isinstance(value, list):
        return '[' + ','.join(canonical(v) for v in value) + ']'
    require(isinstance(value, dict) and all(isinstance(k, str) for k in value), 'Canonical object')
    return '{' + ','.join(quote(k) + ':' + canonical(value[k])
        for k in sorted(value, key=lambda k: k.encode('utf-16-be', 'surrogatepass'))) + '}'


def digest(value):
    require(isinstance(value, dict), 'Digest object')
    return hashlib.sha256(canonical({k: v for k, v in value.items() if k != 'digest_sha256'}).encode('utf-8')).hexdigest()


def number(value):
    require(type(value) in (int, float, Decimal) and math.isfinite(float(value)), 'Finite number required')
    return float(value)


def int32(value, *, positive=False):
    require(type(value) is int and (0 < value < 2**31 if positive else 0 <= value < 2**31), 'Integer dimension/boundary')
    return value


def utc(value):
    require(isinstance(value, str), 'UTC timestamp')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0, 'UTC timestamp')
    return parsed


def geometry(value):
    require(isinstance(value, dict), 'Source geometry')
    for key in ('source_image_width', 'source_image_height', 'buffer_width', 'buffer_height', 'preview_width', 'preview_height'):
        require(int32(value[key], positive=True) <= 32768, 'Geometry dimension')
    w, h = value['source_image_width'], value['source_image_height']
    require(max(w, h) <= 12000 and w * h <= 40_000_000, 'Source image budget')
    for key in ('rotation_degrees', 'display_rotation_degrees'):
        require(type(value[key]) is int and value[key] in (0, 90, 180, 270), 'Camera rotation')
    for key in ('binding_generation', 'viewport_revision'):
        integer(value[key])
    require(isinstance(value['camera_id'], str) and value['camera_id']
            and isinstance(value['lens_facing'], str) and value['lens_facing'], 'Camera identity')
    require(value.get('physical_camera_id') is None or isinstance(value['physical_camera_id'], str), 'Physical camera ID')
    require(number(value['zoom_ratio']) > 0 and type(value['mirrored']) is bool, 'Camera zoom/mirroring')
    c, m, u = value['crop_rect_px'], value['source_to_view_matrix'], value['usable_view_rect']
    require(isinstance(c, list) and len(c) == 4 and isinstance(m, list) and len(m) == 9
            and isinstance(u, list) and len(u) == 4, 'Geometry arrays')
    c, m, u = list(map(number, c)), list(map(number, m)), list(map(number, u))
    require(0 <= c[0] < c[2] <= value['buffer_width'] and 0 <= c[1] < c[3] <= value['buffer_height'], 'Camera cropRect')
    a, b = c[2] - c[0], c[3] - c[1]
    if value['rotation_degrees'] % 180:
        a, b = b, a
    require((w, h) == (math.floor(a + .5), math.floor(b + .5)), 'CameraX crop/rotation dimensions')
    determinant = m[0]*(m[4]*m[8]-m[5]*m[7])-m[1]*(m[3]*m[8]-m[5]*m[6])+m[2]*(m[3]*m[7]-m[4]*m[6])
    require(math.isfinite(determinant) and abs(determinant) >= 1e-12, 'Singular source-to-view matrix')
    require(value['mirrored'] == (m[0]*m[4]-m[1]*m[3] < 0), 'Mirroring conflict')
    require(0 <= u[0] < u[2] <= value['preview_width'] and 0 <= u[1] < u[3] <= value['preview_height'], 'Usable preview rectangle')
    projected = []
    for x, y in ((0, 0), (w, 0), (w, h), (0, h)):
        z = m[6]*x+m[7]*y+m[8]
        require(math.isfinite(z) and abs(z) >= 1e-12, 'Singular preview mapping')
        projected.append(((m[0]*x+m[1]*y+m[2])/z, (m[3]*x+m[4]*y+m[5])/z))
    require(u[0] >= min(p[0] for p in projected)-1e-4 and u[2] <= max(p[0] for p in projected)+1e-4
            and u[1] >= min(p[1] for p in projected)-1e-4 and u[3] <= max(p[1] for p in projected)+1e-4,
            'Usable rectangle outside source pixels')


def same_geometry(a, b):
    # Match CameraPreviewGeometry.sameGeometry, including its numeric tolerances.
    exact = ('source_image_width', 'source_image_height', 'buffer_width', 'buffer_height', 'rotation_degrees',
             'display_rotation_degrees', 'camera_id', 'physical_camera_id', 'lens_facing', 'binding_generation',
             'preview_width', 'preview_height', 'mirrored')
    return (all(a.get(k) == b.get(k) for k in exact) and abs(number(a['zoom_ratio'])-number(b['zoom_ratio'])) < 1e-5
            and a['crop_rect_px'] == b['crop_rect_px']
            and all(abs(number(x)-number(y)) <= 1e-4 for k in ('source_to_view_matrix', 'usable_view_rect') for x, y in zip(a[k], b[k])))


def validate_descriptor(value):
    require(isinstance(value, dict) and value.get('schema') == SCHEMA and digest(value) == value.get('digest_sha256'), 'Descriptor digest')
    require(value.get('input_mode') == MODE and value.get('processing_transform') == 'CROP_ONLY_TRANSLATION'
            and value.get('H_TV') == 'NOT_APPLIED', 'TV transform/homography')
    require(value.get('source_coordinate_space') == CAMERA_SPACE and value.get('input_coordinate_space') == LOCAL_SPACE,
            'Descriptor coordinate spaces')
    c, g, setup = value['calibration_snapshot'], value['source_geometry'], value['camera_setup']
    require(isinstance(setup, dict), 'Camera setup object')
    require(isinstance(c, dict) and digest(c) == c.get('digest_sha256') == value['calibration_digest_sha256'], 'Calibration digest')
    require(c.get('schema') == 'alpr.tv_setup_calibration.v1' and c.get('status') == 'READY'
            and c.get('calibration_source') in ('operator_manual_tv_corners','aruco_f3_automatic')
            and c.get('coordinate_space') == 'source_frame_normalized_v1'
            and c.get('corner_order') == 'TL_TR_BR_BL', 'Approved calibration required')
    if c.get('calibration_source')=='aruco_f3_automatic':
        proof=c.get('automatic_geometry') or {}
        require(proof.get('schema')=='alpr.native_auto_geometry.v1' and proof.get('point_count')==16
                and re.fullmatch('[a-f0-9]{64}',str(proof.get('measurement_sha256',''))) is not None
                and bool(proof.get('source_frame_id')), 'Automatic calibration provenance required')
    utc(c['confirmed_at_utc'])
    utc(c['frozen_at_utc'])
    require(c.get('reason_codes') == [], 'READY calibration has invalidation reasons')
    geometry(g)
    geometry(c['source_geometry'])
    require(same_geometry(g, c['source_geometry']), 'Stale calibration geometry')
    require(setup.get('schema') == 'alpr.camera_setup.v1' and setup.get('logical_camera_id') == g['camera_id']
            and setup.get('physical_camera_id') == g.get('physical_camera_id')
            and abs(number(setup['zoom_ratio'])-number(g['zoom_ratio'])) < 1e-5, 'Frozen camera_setup conflict')
    w, h = int32(value['source_width_px'], positive=True), int32(value['source_height_px'], positive=True)
    require((w, h) == (g['source_image_width'], g['source_image_height']), 'Descriptor source dimensions')
    points = value['corners_norm']
    require(points == c['corners_norm'] and isinstance(points, list) and len(points) == 4, 'Calibration corners')
    xy = [(number(p['x']), number(p['y'])) for p in points]
    require(all(0 <= x <= 1 and 0 <= y <= 1 for x, y in xy), 'Corners outside source')
    for i in range(4):
        a, b, d = xy[i], xy[(i+1)%4], xy[(i+2)%4]
        require((b[0]-a[0])*(d[1]-b[1])-(b[1]-a[1])*(d[0]-b[0]) > 1e-12, 'Convex TL/TR/BR/BL order')
    expected = (max(0, math.floor(min(p[0] for p in xy)*w)), max(0, math.floor(min(p[1] for p in xy)*h)),
                min(w, math.ceil(max(p[0] for p in xy)*w)), min(h, math.ceil(max(p[1] for p in xy)*h)))
    box = tuple(int32(value['tv_bbox_px'][k]) for k in ('left', 'top', 'right', 'bottom'))
    require(box == expected and box[2] > box[0] and box[3] > box[1], 'BBOX floor/ceil boundaries')
    require((int32(value['input_width_px'], positive=True), int32(value['input_height_px'], positive=True))
            == (box[2]-box[0], box[3]-box[1]), 'Crop dimensions')
    require((int32(value['offset_to_camera_full']['x']), int32(value['offset_to_camera_full']['y'])) == box[:2], 'BBOX offset')
    return value


def f32(value):
    return struct.unpack('>f', struct.pack('>f', number(value)))[0]


def validate_detection(local, attempt, frozen):
    require(isinstance(local, dict) and local.get('coordinate_space') == LOCAL_SPACE, 'Local MT geometry space')
    box, points = local['bbox'], local['corners_px']
    require(isinstance(box, list) and len(box) == 4 and isinstance(points, list), 'Local MT geometry')
    l, t, r, b = map(number, box)
    require(0 <= l < r <= frozen['input_width_px'] and 0 <= t < b <= frozen['input_height_px'], 'Local MT bbox bounds')
    ox, oy = frozen['offset_to_camera_full']['x'], frozen['offset_to_camera_full']['y']
    for i, key in enumerate(('plate_left', 'plate_top', 'plate_right', 'plate_bottom')):
        require(f32(f32(box[i]) + (ox if i % 2 == 0 else oy)) == f32(attempt[key]), 'MT bbox missing/double offset')
    translated = []
    for point in points:
        require(isinstance(point, list) and len(point) == 2, 'Local MT point')
        require(0 <= number(point[0]) <= frozen['input_width_px'] and 0 <= number(point[1]) <= frozen['input_height_px'], 'Local MT point bounds')
        translated.append((f32(f32(point[0])+ox), f32(f32(point[1])+oy)))
    if attempt.get('mt_pose_status') == 'VALID_QUAD':
        w, h = frozen['source_width_px'], frozen['source_height_px']
        require(attempt.get('mt_pose_coordinate_space') == 'source_frame_normalized_v1'
                and attempt.get('mt_pose_corner_order') == 'TL_TR_BR_BL'
                and attempt.get('mt_pose_source_width_px') == w and attempt.get('mt_pose_source_height_px') == h,
                'MT Pose full-source dimensions/space')
        encoded = [tuple(map(float, p.split(':'))) for p in attempt['mt_pose_corners_norm'].split(';')]
        require(len(encoded) == len(translated) == 4, 'MT Pose point count')
        remaining = [(x/w, y/h) for x, y in translated]
        for point in encoded:
            require(len(point) == 2 and all(math.isfinite(v) and 0 <= v <= 1 for v in point), 'Full MT Pose')
            matches = [p for p in remaining if all(abs(a-b) <= 2*math.ulp(b) for a, b in zip(point, p))]
            require(len(matches) == 1, 'MT Pose missing/double offset')
            remaining.remove(matches[0])


def validate_letterbox(attempt, roi_width, roi_height):
    """Check captured preprocessing metadata; raw MT outputs are not regenerated."""
    width, height = attempt.get('input_width'), attempt.get('input_height')
    if not width or not height:
        require(attempt.get('mt_detection_index') is None, 'Detection without input dimensions')
        return  # failed/NOT_RUN preprocessing may have no model input evidence
    int32(width, positive=True)
    int32(height, positive=True)
    scale = min(f32(width/roi_width), f32(height/roi_height))
    padx = f32(f32(width-f32(roi_width*scale))/2)
    pady = f32(f32(height-f32(roi_height*scale))/2)
    require(f32(attempt['input_scale']) == scale and f32(attempt['input_pad_x']) == padx
            and f32(attempt['input_pad_y']) == pady, 'Inverse-letterbox metadata conflict')


def absent():
    return dict(available=False, status='ABSENT', rows=[], dependencies={})


def read_extension(archive, descriptor, session, manifest, report, *, f6=None):
    caps = descriptor.get('capabilities') or {}
    require(isinstance(caps, dict) and type(caps.get(CAPABILITY, False)) is bool, 'TV capability boolean')
    names = archive.namelist()
    require(len(names) == len(set(names)), 'Duplicate ZIP entry')
    claimed = (session.get('input_mode') == MODE or 'tv_bbox_crop' in session or INDEX in names
               or (session.get('execution') or {}).get('input_mode') == MODE
               or (report.get('research_collection') or {}).get('input_mode') == MODE)
    if not caps.get(CAPABILITY, False):
        require(not claimed, 'Undeclared TV BBOX input')
        return absent()
    require(descriptor.get('tv_bbox_inputs_file') == INDEX, 'TV index path')
    deps = {}
    active_f6=bool(f6 and f6.get('available'))

    def read(name, limit=32*1024*1024):
        safe_path(name)
        info = archive.getinfo(name)
        require(0 <= info.file_size <= limit, 'Missing/oversized entry: ' + name)
        data = archive.read(info)
        hashed = hashlib.sha256(data).hexdigest()
        require(len(data) == info.file_size and manifest.get('entry_sha256', {}).get(name) == hashed, 'Manifest SHA/size: ' + name)
        deps[name] = dict(sha256=hashed, bytes=len(data))
        return data

    def document(name):
        return loads(read(name).decode('utf-8-sig'))

    def rows(name):
        if active_f6:
            from .mobile_f6_execution_evidence import checked_rows, loss_declared
            values=list(checked_rows(archive,name,manifest,loader=loads,
                allow_malformed=name=='samples/attempts.jsonl' and loss_declared(session)))
            deps[name]=dict(sha256=manifest['entry_sha256'][name],bytes=archive.getinfo(name).file_size)
            return values
        text = read(name).decode('utf-8')
        require(not text.startswith('\ufeff'), 'JSONL BOM')
        values = [loads(line) for line in text.splitlines() if line.strip()]
        require(all(isinstance(v, dict) for v in values), 'JSONL row object')
        return values

    require(plain(document('session.json')) == session and plain(document('samples/schema.json')) == descriptor, 'Metadata conflict')
    s, r = document('session.json'), document('report.json')['research_collection']
    require(s['input_mode'] == MODE and s['experiment_type'] == 'roi_budget', 'TV input mode/experiment')
    frozen = validate_descriptor(s['tv_bbox_crop'])
    execution = s['execution']
    require(execution['input_mode'] == MODE and canonical(execution['tv_bbox_crop']) == canonical(frozen), 'Execution descriptor conflict')
    require(execution['feature_flags']['autozoom'] is False, 'TV input requires frozen zoom / AZ OFF')
    require(canonical(execution['camera_setup']) == canonical(frozen['camera_setup']), 'Execution camera_setup')
    require(s['tv_bbox_crop_frozen_at_utc'] == s['started_at'], 'START freeze binding')
    utc(s['started_at'])
    require(utc(frozen['calibration_snapshot']['confirmed_at_utc']) <= utc(s['started_at']), 'Calibration confirmed after START')
    if 'tv_bbox_crop_frozen_at_utc' in execution:
        require(execution['tv_bbox_crop_frozen_at_utc'] == s['started_at'], 'Execution freeze binding')
    for key in ('input_mode', 'tv_bbox_crop', 'tv_bbox_crop_frozen_at_utc', 'tv_bbox_input_evidence', 'tv_bbox_inputs_pending', 'execution'):
        require(canonical(s.get(key)) == canonical(r.get(key)), 'Research collection conflict: ' + key)
    require(plain(r) == report.get('research_collection'), 'Research metadata conflict')
    require(type(s['tv_bbox_inputs_pending']) is bool, 'Pending flag')
    attempts, scenes, roles = {}, {}, {}
    for dest, name, key in ((attempts, 'samples/attempts.jsonl', 'attempt_id'),
                            (scenes, 'samples/scene_evidence.jsonl', 'scene_event_id'),
                            (roles, 'samples/mt_detection_roles.jsonl', 'mt_invocation_id')):
        for row in rows(name):
            identity = row.get(key)
            require(isinstance(identity, str) and identity and identity not in dest and row.get('session_id') == s['session_id'], 'Source identity: ' + key)
            dest[identity] = row
    if active_f6:
        from .mobile_f6_execution_evidence import checked_hash
        deps['samples/attempts.csv']=checked_hash(archive,'samples/attempts.csv',manifest)
        with archive.open('samples/attempts.csv') as stream:
            csv_rows=list(csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8-sig')))
    else:
        csv_rows = list(csv.DictReader(io.StringIO(read('samples/attempts.csv').decode('utf-8-sig'))))
    require(len(csv_rows) == len(attempts) and {a['attempt_id'] for a in csv_rows} == set(attempts), 'Attempt CSV identities')
    for row in csv_rows:
        for key in ('session_id', 'mt_invocation_id', *STAMP):
            require(row.get(key, '') == str(attempts[row['attempt_id']].get(key, '')), 'Attempt CSV identity: ' + key)
    records, keys, linked = rows(INDEX), set(), set()
    require(active_f6 or len(records) <= 4096, 'TV frame limit')
    written = missing = 0
    for row in records:
        require(row['schema'] == ROW_SCHEMA and row['session_id'] == s['session_id'], 'TV frame schema/session')
        require(row['tv_bbox_crop_digest_sha256'] == frozen['digest_sha256'] and row['processing_transform'] == 'CROP_ONLY_TRANSLATION'
                and row['H_TV'] == 'NOT_APPLIED', 'Frame transform/descriptor')
        st = row['source_stamp']
        stamp(st)
        require(set(st) == set(STAMP), 'Full SourceStamp fields')
        key = digest(dict(source_stamp=st, snapshot=frozen['digest_sha256']))
        require(row['frame_key'] == key and key not in keys, 'Frame key/SourceStamp or duplicate index')
        keys.add(key)
        require(type(row['stale_or_cancelled']) is bool and isinstance(row['cancel_reason'], str)
                and isinstance(row['pipeline_status'], str) and row['pipeline_status'], 'Frame status/cancellation')
        for name in ('crop_prepare_elapsed_nanos', 'captured_elapsed_nanos'):
            integer(row[name])
        scene_id = row.get('scene_event_id')
        if scene_id is not None:
            require(isinstance(scene_id, str) and scene_id in scenes, 'Unknown scene event')
            event = scenes[scene_id].get('event_stamp')
            if event:
                require(all(event[k] == st[k] for k in STAMP[:3]), 'Scene generation conflict')
        rejected = row['pipeline_status'] == 'REJECTED_GEOMETRY'
        for field, space, origin, width, height, prefix in (
            ('source_image', CAMERA_SPACE, 'camera_bitmap_after_camerax_crop_rotation_before_tv_bbox',
             frozen['source_width_px'], frozen['source_height_px'], 'tv-camera-'),
            ('crop_image', LOCAL_SPACE, 'crop_only_translation_from_camera_bitmap',
             frozen['input_width_px'], frozen['input_height_px'], 'tv-input-')):
            image = row[field]
            require(image['encoding'] == 'JPEG94' and image['exact_model_input'] is False
                    and image['coordinate_space'] == space and image['origin'] == origin, 'Image context/coordinate space')
            if 'write_elapsed_nanos' in image:
                integer(image['write_elapsed_nanos'])
            if image['status'] == 'MISSING':
                require(image['entry'] is None and image['sha256'] is None
                        and isinstance(image['missing_reason'], str) and image['missing_reason'], 'Missing image reason')
                require((image['width_px'] is None) == (image['height_px'] is None), 'Missing image dimensions')
                if image['width_px'] is not None:
                    int32(image['width_px'], positive=True)
                    int32(image['height_px'], positive=True)
                    require((field == 'source_image' and rejected) or (image['width_px'], image['height_px']) == (width, height), 'Missing image dimensions conflict')
                missing += 1
                continue
            require(image['status'] == 'WRITTEN' and image['missing_reason'] is None, 'Unfinished/final image status')
            expected = 'samples/frames/' + prefix + key + '.jpg'
            shared = field == 'crop_image' and frozen['input_width_px'] == frozen['source_width_px'] and frozen['input_height_px'] == frozen['source_height_px']
            require(image['entry'] == expected or (shared and image['entry'] == row['source_image']['entry']), 'Image identity path')
            data = read(image['entry'], 20*1024*1024)
            require(hashlib.sha256(data).hexdigest() == image['sha256'], 'TV image SHA')
            from PIL import Image
            with Image.open(io.BytesIO(data)) as decoded:
                require(decoded.format == 'JPEG' and max(decoded.size) <= 12000 and decoded.width*decoded.height <= 40_000_000, 'JPEG format/size')
                require(decoded.size == (int32(image['width_px'], positive=True), int32(image['height_px'], positive=True)), 'JPEG metadata dimensions')
                require((field == 'source_image' and rejected) or decoded.size == (width, height), 'Frozen image dimensions')
                decoded.load()
            written += 1
        require(isinstance(row['attempt_links'], list) and (not rejected or not row['attempt_links']), 'Rejected geometry invoked MT')
        for link in row['attempt_links']:
            aid = link['attempt_id']
            require(aid in attempts and aid not in linked, 'Unknown/duplicate attempt link')
            linked.add(aid)
            a = attempts[aid]
            require(a['tv_bbox_frame_key'] == key and a['tv_bbox_coordinate_space'] == LOCAL_SPACE, 'Attempt/frame/space binding')
            if scene_id is not None and a.get('f5a_scene_event_id'):
                require(a.get('f5a_scene_event_id') == scene_id, 'Attempt scene identity conflict')
            stamp(a)
            require(all(a[k] == st[k] for k in STAMP), 'Attempt SourceStamp conflict')
            for field in ('mt_invocation_id', 'mt_detection_index', 'mt_executed'):
                require(a.get(field) == link.get(field), 'MT identity conflict: ' + field)
            require(type(link['mt_executed']) is bool and isinstance(link['mt_invocation_id'], str), 'MT identity types')
            if link['mt_detection_index'] is not None:
                integer(link['mt_detection_index'])
            roi = a['tv_bbox_roi_local_xy']
            require(roi == link['roi_local_xy'], 'ROI link conflict')
            l, t, right, bottom = [int32(roi[k]) for k in ('left', 'top', 'right', 'bottom')]
            require(l < right <= frozen['input_width_px'] and t < bottom <= frozen['input_height_px'], 'ROI outside TV')
            ox, oy = frozen['offset_to_camera_full']['x'], frozen['offset_to_camera_full']['y']
            require([a['roi_' + k] for k in ('left', 'top', 'right', 'bottom')] == [l+ox, t+oy, right+ox, bottom+oy], 'ROI translation')
            if link['mt_executed']:
                validate_letterbox(a, right-l, bottom-t)
            require(a.get('tv_bbox_local_geometry') == link.get('local_geometry'), 'Local geometry link')
            if link['mt_detection_index'] is not None:
                validate_detection(a.get('tv_bbox_local_geometry'), a, frozen)
            if link['mt_executed']:
                gid = link['mt_invocation_id']
                require(gid in roles and link['role_index_file'] == 'samples/mt_detection_roles.jsonl', 'Unknown MT role identity')
                require(roles[gid]['source_stamp'] == st, 'Role SourceStamp conflict')
                if scene_id is not None and roles[gid].get('scene_event_id'):
                    require(roles[gid]['scene_event_id'] == scene_id, 'Role scene identity conflict')
                if link['mt_detection_index'] is not None:
                    require(aid in (roles[gid].get('raw_attempt_ids') or []), 'Detection absent from source RAW')
            else:
                require(link['mt_invocation_id'] == '' and link['mt_detection_index'] is None, 'Invented MT invocation')
    require(linked == set(attempts), 'Attempt without TV input proof')
    summary = s['tv_bbox_input_evidence']
    require(summary['schema'] == ROW_SCHEMA, 'TV summary schema')
    for field, count in (('frames', len(records)), ('images_written', written), ('images_missing', missing)):
        require(type(summary[field]) is int and summary[field] == count, 'TV summary count: ' + field)
    require(type(summary['complete']) is bool and type(summary['pending_loss_unknown']) is bool, 'TV summary flags')
    require(not s['tv_bbox_inputs_pending'] or summary['pending_loss_unknown'], 'Pending loss omitted')
    require(not summary['complete'] or (records and missing == 0 and not summary['pending_loss_unknown']), 'False complete claim')
    if 'samples/tv_bbox_inputs_journal.jsonl' in names:
        if active_f6:
            from .mobile_f6_execution_evidence import checked_hash
            deps['samples/tv_bbox_inputs_journal.jsonl']=checked_hash(archive,'samples/tv_bbox_inputs_journal.jsonl',manifest)
        else:read('samples/tv_bbox_inputs_journal.jsonl')  # recovery log is never a substitute for final index
    return dict(available=True, status='VALID' if summary['complete'] else 'PARTIAL',
                descriptor=plain(frozen), rows=plain(records), summary=plain(summary), dependencies=deps)


def input_context(session, evidence):
    if not evidence.get('available'):
        return {}
    d, execution = evidence['descriptor'], session.get('execution') or {}
    return dict(input_mode=MODE, status=evidence['status'], series_id=session.get('series_id'),
        variant=execution.get('variant'), roi_budget_policy=execution.get('roi_budget_policy'),
        descriptor_sha256=d['digest_sha256'], calibration_sha256=d['calibration_digest_sha256'],
        camera_setup=d['camera_setup'], source_geometry=d['source_geometry'], tv_bbox_px=d['tv_bbox_px'],
        offset_to_camera_full=d['offset_to_camera_full'], frozen_at_utc=session['tv_bbox_crop_frozen_at_utc'],
        models=execution.get('stages') or {}, source_coordinate_space=CAMERA_SPACE)


def cohort_conflict(contexts):
    contexts = list(contexts)
    modes = {c.get('input_mode', FULL) for c in contexts}
    if len(modes) > 1:
        return 'INPUT_MODE_COHORT_MISMATCH'
    if modes == {MODE}:
        keys = set()
        active_mp = set()
        for context in contexts:
            models = context.get('models') or {}
            model_key = {k: models.get(k) for k in ('mt', 'mz')}
            if (models.get('mp') or {}).get('enabled') is True:
                active_mp.add(canonical(models['mp']))
            keys.add(canonical(dict(snapshot=context.get('descriptor_sha256'), series=context.get('series_id'), models=model_key)))
        if len(keys) > 1 or len(active_mp) > 1 or any(not c.get('descriptor_sha256') for c in contexts):
            return 'TV_BBOX_FROZEN_INPUT_COHORT_MISMATCH'
    return None


def diagnostic_text(evidence):
    if not evidence.get('available'):
        return ''
    d = evidence['descriptor']
    lines = [f"TV_BBOX_CROP: {evidence['status']} · pełna kamera pozostaje przestrzenią GT.",
        f"BBOX {d['tv_bbox_px']} · offset {d['offset_to_camera_full']} · crop {d['input_width_px']}×{d['input_height_px']}",
        'CROP_ONLY_TRANSLATION · H_TV=NOT_APPLIED · JPEG94: kontekst · E2E TV: SCENE_UNMAPPED / N/A',
        'Descriptor SHA-256: ' + d['digest_sha256'], 'Kalibracja SHA-256: ' + d['calibration_digest_sha256']]
    for row in evidence['rows']:
        lines.append(f"{row['frame_key']} · {row['pipeline_status']} · kamera={row['source_image']['status']} / TV={row['crop_image']['status']} · links={len(row['attempt_links'])}")
    return '\n'.join(lines)


def decorate_conditions(session, info):
    evidence = getattr(session, 'tv_bbox_evidence', {})
    if evidence.get('available'):
        info['input_mode'] = MODE
        info['input_context'] = input_context(session.bundle.collection_session, evidence)
    return info


def export(session, directory):
    evidence = session.tv_bbox_evidence
    if not evidence.get('available'):
        return []
    directory, paths, deps = Path(directory), [], {}
    with zipfile.ZipFile(session.path) as archive:
        data = archive.read('manifest.json')
        originals = dict(evidence['dependencies'], **{'manifest.json': dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))})
        for name, expected in originals.items():
            data = archive.read(name)
            require(len(data) == expected['bytes'] and hashlib.sha256(data).hexdigest() == expected['sha256'], 'Source dependency changed')
            target = directory / NAMESPACE / safe_path(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            paths.append(target)
            deps[target.relative_to(directory).as_posix()] = expected
    doc = dict(schema=EXPORT_SCHEMA, session_id=session.session_id, source_archive_sha256=session.review.source_archive_sha256,
               review_revision=session.review.review_revision, status=evidence['status'], input_mode=MODE, dependencies=deps)
    target = directory / EXPORT_FILE
    target.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    return paths + [target]


def load_export(directory, manifest, source_session):
    directory = Path(directory)
    path = directory / EXPORT_FILE
    covered = {r['path'] for r in manifest.get('files', [])}
    expected = (source_session or {}).get('input_mode') == MODE or 'tv_bbox_crop' in (source_session or {})
    if not path.exists():
        require(not expected and EXPORT_FILE not in covered and not (directory / NAMESPACE).exists(), 'Missing exported TV evidence')
        return absent()
    require(EXPORT_FILE in covered, 'Unmanifested TV descriptor')
    doc = loads(path.read_text(encoding='utf-8'))
    require(doc['schema'] == EXPORT_SCHEMA and doc['input_mode'] == MODE and all(doc.get(k) == manifest.get(k)
        for k in ('session_id', 'source_archive_sha256', 'review_revision')), 'Export TV identity')
    payloads = {}
    for name, value in doc['dependencies'].items():
        safe_path(name)
        target = directory / name
        require(name.startswith(NAMESPACE + '/') and name in covered and target.is_file() and not target.is_symlink()
                and target.stat().st_size == value['bytes'] and 0 <= value['bytes'] <= 32*1024*1024, 'TV dependency closure/size')
        data = target.read_bytes()
        require(hashlib.sha256(data).hexdigest() == value['sha256'], 'TV dependency SHA')
        payloads[name[len(NAMESPACE)+1:]] = data
    actual = {f.relative_to(directory).as_posix() for f in (directory / NAMESPACE).rglob('*') if f.is_file()}
    require(actual == set(doc['dependencies']), 'Unreferenced TV dependency')

    class Archive:
        def namelist(self): return list(payloads)
        def getinfo(self, name): return SimpleNamespace(filename=name, file_size=len(payloads[name]))
        def read(self, name): return payloads[name if isinstance(name, str) else name.filename]

    session, descriptor, report = [plain(loads(payloads[n])) for n in ('session.json', 'samples/schema.json', 'report.json')]
    require(source_session == session, 'Review/source TV session conflict')
    evidence = read_extension(Archive(), descriptor, session, plain(loads(payloads['manifest.json'])), report)
    require(evidence['status'] == doc['status'] and evidence['available'], 'Export TV status conflict')
    require(set(payloads) == set(evidence['dependencies']) | {'manifest.json'}, 'Export TV dependency closure')
    return evidence


def image_path_frames(session):
    """Project already validated frame identities, including frames without MT."""
    if session.tv_bbox_evidence.get('available'):
        return session.tv_bbox_evidence['rows']
    # A legacy full camera record does not establish a TV crop or an exposure.
    return [dict(frame_key=key,source_stamp=row.get('source_stamp'),
                 source_image=dict(status=row.get('write_status'),entry=row.get('source_frame_entry'),sha256=row.get('source_frame_sha256'),missing_reason=row.get('missing_reason')),
                 crop_image=dict(status='MISSING',missing_reason='Nie zapisano obszaru TV.'),
                 attempt_links=[dict(attempt_id=aid) for aid,a in session.attempts.items() if a.get('mt_invocation_id') in row.get('mt_invocation_ids',[])],
                 captured_elapsed_nanos=row.get('capture_elapsed_nanos')) for key,row in session.scene_frames.items()]


def recorded_originals(session, evaluation_path=None, expected_sha256=None):
    """Reuse recorded F6 identity decisions. Never decode QR or match by OCR/order."""
    if not evaluation_path:return {}
    from ..training.run_evidence import file_sha
    def read_bound(path,expected):
        if not expected or file_sha(path)!=expected:raise ValueError('MOBILE_IMAGE_SOURCE_CHANGED: '+str(path))
        return json.loads(Path(path).read_text(encoding='utf-8'))
    path=Path(evaluation_path).resolve();report=read_bound(path,expected_sha256)
    require(report.get('schema') in {'alpr.final.evaluation.v1','alpr.final.evaluation.v2'},'Saved evaluation schema')
    require(session.f6_evidence.get('available') and report.get('source_archive_sha256')==session.bundle.source_archive_sha256
            and report.get('session_id')==session.session_id,'Saved evaluation belongs to another session')
    prepared=Path(report['prepared_path']).resolve();manifest_path=prepared/'manifest.json'
    manifest=read_bound(manifest_path,report['manifest_sha256']);material_path=prepared/'material.json'
    material=read_bound(material_path,manifest['material_sha256']);images=material['images']
    if isinstance(images,list):images={r['image_id']:r for r in images}
    exposures={r['exposure_id']:r for r in manifest['exposures']};frames={r['frame_key']:r for r in image_path_frames(session)};result={}
    for r in report['frames']:
        if r.get('identity_status')!='PASS' or not r.get('marker_decoding',{}).get('pair_verified'):continue
        key=r['frame_key'];frame=frames.get(key)
        require(frame is not None and r.get('source_archive_sha256')==session.bundle.source_archive_sha256
                and r.get('source_stamp')==frame.get('source_stamp')
                and r.get('source_image',{}).get('sha256')==frame.get('source_image',{}).get('sha256'),'Saved frame identity conflict')
        e=exposures[r['exposure_id']];im=images[e['image_id']]
        require(e['photo_sha256']==im['source_file_sha256'],'Original photo SHA conflict')
        photo=(prepared/'images'/im['relative_path']).resolve()
        require(photo.is_relative_to(prepared/'images'),'Original path outside frozen material')
        value=dict(path=str(photo),sha256=e['photo_sha256'],exposure_id=e['exposure_id'],image_id=e['image_id'],
                   evaluation_path=str(path),evaluation_sha256=expected_sha256,manifest_path=str(manifest_path),manifest_sha256=report['manifest_sha256'],
                   material_path=str(material_path),material_sha256=manifest['material_sha256'],binding='SAVED_TWO_QR_IDENTITY_NOT_RECOMPUTED')
        require(key not in result or result[key]==value,'Ambiguous original binding')
        result[key]=value
    return result


def open_image_path_source(args):
    """The ordinary importer remains the only archive/contract reader."""
    from .mobile_human_review import MobileReviewSession
    session=MobileReviewSession.open(Path(args['archive']))
    require(session.bundle.source_archive_sha256==args['archive_sha256'],'Selected archive SHA mismatch')
    return prepare_image_path_source(session,args)


def prepare_image_path_source(session,args=None):
    if args is None:
        # The existing sealed result catalogue, matched by archive SHA only.
        from ..training.research_graph_sources import saved_snapshot,bound_json
        try:
            graph=bound_json(saved_snapshot(Path(__file__).resolve().parents[2])['graph'])
            matches=[n['details']['image_path_source'] for n in graph['nodes'].values()
                     if n.get('details',{}).get('image_path_source',{}).get('archive_sha256')==session.bundle.source_archive_sha256]
            unique={json.dumps(m,sort_keys=True):m for m in matches}
            args=next(iter(unique.values())) if len(unique)==1 else {}
        except (ValueError,OSError,KeyError):args={}
    originals=recorded_originals(session,args.get('evaluation'),args.get('evaluation_sha256'))
    source=dict(session=session,originals=originals,selection=args.get('selection') or {},descriptor=dict(args))
    source['assessment']=build_image_path_assessment(source)
    return source


def image_path_case(session,frame_key,attempt_id=None,originals=None,*,select_default_attempt=True):
    """A source-bound view of images and text; no scoring or reconstruction."""
    frames=[r for r in image_path_frames(session) if r['frame_key']==frame_key]
    require(len(frames)==1,'Unknown or duplicate image-path frame')
    frame=frames[0];aids=[r['attempt_id'] for r in frame.get('attempt_links',[])]
    if attempt_id is None and select_default_attempt:attempt_id=aids[0] if aids else None
    require(attempt_id is None or attempt_id in aids,'Attempt from another source frame')
    attempt=session.attempts.get(attempt_id,{})
    samples=[session.samples[sid] for sid in session.sample_ids_by_attempt.get(attempt_id,[])]
    entries=session.entry_names;hashes=session.bundle.manifest.get('entry_sha256',{})
    def artifact(label,image):
        entry=image.get('entry');present=image.get('status')=='WRITTEN' and entry in entries
        return dict(label=label,status='AVAILABLE' if present else 'MISSING',entry=entry if present else None,
                    sha256=image.get('sha256') or hashes.get(entry) if present else None,
                    reason='' if present else image.get('missing_reason') or 'Brak zapisanego obrazu.',exact_model_input=image.get('exact_model_input'))
    original=(originals or {}).get(frame_key)
    steps={'original':dict(label='Oryginał',status='AVAILABLE' if original else 'MISSING',
        reason='' if original else 'Brak potwierdzonego powiązania tej klatki z fotografią źródłową.',**(original or {})),
        'camera':artifact('Kamera telefonu',frame.get('source_image') or {}),
        'tv':artifact('Obszar TV',frame.get('crop_image') or {})}
    crop=attempt.get('evidence_entry') if attempt.get('evidence_kind')=='plate_crop' else None
    # An explicit crop must belong to this attempt. Multiple distinct alternatives stay N/A.
    candidates={s.get('image_entry') for s in samples if s.get('image_entry')}
    if not crop and len(candidates)==1:crop=next(iter(candidates))
    if crop and candidates and crop not in candidates:raise ValueError('MOBILE_IMAGE_CROP_BINDING_CONFLICT')
    steps['plate']=artifact('Tablica dla OCR',dict(entry=crop,sha256=hashes.get(crop),status='WRITTEN' if crop in entries else 'MISSING',missing_reason=attempt.get('missing_evidence_reason') or 'Brak zapisanego wycinka tej próby.'))
    same=[s for s in samples if s.get('image_entry')==crop];sample=same[0] if len(same)==1 else {}
    prediction=attempt.get('raw_prediction') if 'raw_prediction' in attempt else attempt.get('prediction')
    displays=[]
    for draw in session.f6_display_evidence.get('draws',[]):
        if not draw.get('evaluable'):continue
        for reading in draw.get('readings',[]):
            if reading.get('binding_status')=='BOUND' and reading.get('attempt_id')==attempt_id and reading.get('source_frame_key')==frame_key:
                displays.append(dict(draw_id=draw['draw_id'],text=reading['drawn_text'],reading_text=reading.get('reading_text'),kind=reading.get('reading_kind'),
                    confirmed=reading.get('confirmed'),surface=reading.get('surface'),elapsed_nanos=draw['draw_started_elapsed_nanos'],
                    pixels=artifact('Zapis ekranu',dict(draw.get('pixels') or {},status='WRITTEN'))))
    lifecycle=[]
    for stage,calls in [('MT',session.f6_evidence.get('mt_invocations',{})),('MZ',session.f6_evidence.get('mz_invocations',{}))]:
        for cid,call in calls.items():
            if call.get('frame_key')==frame_key and (stage=='MT' and cid==attempt.get('mt_invocation_id') or stage=='MZ' and call.get('attempt_id')==attempt_id):
                lifecycle.append(dict(stage=stage,invocation_id=cid,status=call.get('status'),events=call.get('events',{})))
    result=dict(prediction=prediction,mz_status=attempt.get('mz_status'),characters=sample.get('characters'),
                recorded_consensus=attempt.get('consensus_prediction'),displayed=displays,
                final_user_result=None,final_user_result_reason='Brak dowodu końcowego odczytu użytkownika; zapis próby ani pojedynczego narysowania go nie zastępuje.',
                attempt_started_elapsed_nanos=attempt.get('attempt_started_elapsed_nanos'),lifecycle=lifecycle,
                cancelled=(attempt['stale_or_cancelled'] in (True,'true') if 'stale_or_cancelled' in attempt else None),execution_error=attempt.get('execution_error') or None)
    steps['result']=dict(label='Wynik tekstowy',status='AVAILABLE' if attempt else 'MISSING',reason='' if attempt else 'Brak powiązanej próby MT/MZ.')
    return dict(schema='alpr.mobile.image_path.v1',session_id=session.session_id,archive=str(session.path),archive_sha256=session.bundle.source_archive_sha256,
                experiment='F6' if session.f6_evidence.get('available') else 'F5A' if session.bundle.collection_session.get('experiment_type')=='roi_budget' and session.bundle.collection_session.get('f5a_evidence_extensions') else 'Zapis mobilny',
                frame_key=frame_key,source_stamp=frame.get('source_stamp'),captured_elapsed_nanos=frame.get('captured_elapsed_nanos'),
                attempt_id=attempt_id,attempt_ids=aids,mt_invocation_id=attempt.get('mt_invocation_id'),plate_track_id=attempt.get('plate_track_id'),
                steps=steps,result=result,note=IMAGE_PATH_NOTE,inference_performed=False,physical_acceptance='NOT_VERIFIED')


def image_path_text(case):
    r=case['result'];pred=r['prediction'];consensus=r['recorded_consensus']
    lines=[case['experiment']+' · zapisana sesja '+case['session_id'],
           'OCR tej próby: '+('brak dowodu' if pred is None else pred or 'brak odczytu')+' · MZ: '+str(r['mz_status'] or 'N/A'),
           'Znaki MZ: '+('brak dowodu' if r['characters'] is None else ', '.join(str(c.get('label',c.get('character','?'))) for c in r['characters']) or 'zapisano brak znaków'),
           'Konsensus zapisany w próbie: '+('brak dowodu' if consensus is None else consensus or 'pusty')+' — nie potwierdza wyświetlenia.',
           'Faktycznie narysowany tekst: '+('brak dowodu' if not r['displayed'] else '; '.join(d['text']+' ['+str(d['elapsed_nanos'])+' ns]' for d in r['displayed'])),
           'Wynik końcowy użytkownika: N/A. '+r['final_user_result_reason'],
           'Próba przerwana: '+('brak dowodu' if r['cancelled'] is None else 'tak' if r['cancelled'] else 'nie według zapisu'),
           'Identyfikator próby: '+str(case['attempt_id'] or 'N/A'),
           'MT: '+str(case['mt_invocation_id'] or 'N/A')+' · śledzona tablica: '+str(case['plate_track_id'] or 'N/A'),
           'Początek próby (monotoniczny Android, ns): '+str(r['attempt_started_elapsed_nanos'] if r['attempt_started_elapsed_nanos'] is not None else 'N/A')]
    for call in r['lifecycle']:
        for name,event in call['events'].items():lines.append(call['stage']+' / '+name+': '+str(event.get('elapsed_nanos','N/A'))+' ns (Android)')
    lines += ['Znacznik klatki pochodzi z osobnej domeny zegara: '+json.dumps(case['source_stamp'],ensure_ascii=False),
              'Nie wyliczono czasu TV–telefon ani czasu końcowego odczytu z niezsynchronizowanych zegarów.',case['note']]
    return '\n'.join(lines)


def read_image_path_step(session,step):
    """Decode saved bytes only, using existing bounded image readers."""
    require(step['status']=='AVAILABLE','Image is not available')
    from PIL import Image,ImageOps
    from ..training.run_evidence import file_sha
    session.verify_source()
    if step.get('path'):
        path=Path(step['path']);require(file_sha(path)==step['sha256'],'Original photo changed')
        with Image.open(path) as im:
            require(0<im.width*im.height<=40_000_000 and max(im.size)<=12000,'Original image dimensions')
            result=ImageOps.exif_transpose(im).convert('RGB')
    else:
        from .mobile_source_frame_roi import read_mobile_source_frame
        from .mobile_package_experiments import read_mobile_sample_image
        reader=read_mobile_source_frame if step['entry'].startswith('samples/frames/') else read_mobile_sample_image
        result=reader(session.bundle,step['entry'])
    session.verify_source();return result


def export_image_path_examples(source, selections, directory):
    """Small evidence attachment; selected illustrations never become new measurements."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False);session=source['session'];session.verify_source(force=True)
    examples=[];lines=['# Zapisana ścieżka obrazu — tor mobilny','',IMAGE_PATH_NOTE,'']
    for i,selection in enumerate(selections,1):
        case=image_path_case(session,selection['frame_key'],selection.get('attempt_id'),source['originals']);pictures={}
        lines += ['## Przykład '+str(i)+' — '+case['experiment'],'','```text',image_path_text(case),'```','']
        for key,step in case['steps'].items():
            if key=='result':continue
            lines += ['### '+step['label'],'']
            if step['status']=='AVAILABLE':
                im=read_image_path_step(session,step);im.thumbnail((1400,1000));name=f'{i:02d}_{key}.png';im.save(directory/name);im.close()
                pictures[key]=dict(file=name,sha256=hashlib.sha256((directory/name).read_bytes()).hexdigest())
                lines += [f'![{step["label"]}]({name})','']
            else:lines += ['Brak dowodu: '+step['reason'],'']
        examples.append(dict(case=case,illustrations=pictures))
    payload=dict(schema='alpr.mobile.image_paths_export.v1',archive_sha256=session.bundle.source_archive_sha256,examples=examples,
                 note=IMAGE_PATH_NOTE,selection_scope='Selected saved examples; not a new experiment or frequency estimate')
    (directory/'image_paths.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    (directory/'README.md').write_text('\n'.join(lines),encoding='utf-8');session.verify_source(force=True)
    assessment=source.get('assessment') or build_image_path_assessment(source)
    from ..training.evidence_audit import _write_csv
    _write_csv(directory/'official_first.csv',assessment['official_rows'])
    _write_csv(directory/'diagnostic_trials.csv',assessment['diagnostic_rows'])
    (directory/'assessment.json').write_text(json.dumps(assessment,ensure_ascii=False,indent=2),encoding='utf-8')
    with (directory/'README.md').open('a',encoding='utf-8') as f:
        f.write('\n\n## Ocena i diagnostyka — rozłączne zakresy\n\n'
                '[Oficjalne FIRST](official_first.csv) · [Diagnostyka wszystkich prób](diagnostic_trials.csv) · [Źródła, polityka i mianowniki](assessment.json).\n\n'
                +assessment['diagnostic_note']+'\n')
    return payload

# Read-only classifications for the existing image-path view. Numeric quality
# comes exclusively from native F6/F5A scorers; these functions project records.
IMAGE_PATH_MT_FILTERS = ('Wszystkie','Trafne MT','Błędne MT','Brak MT','Nieocenialne')
IMAGE_PATH_OCR_FILTERS = ('Wszystkie','Poprawny OCR','Błędny OCR','Brak znaków','Nie uruchomiono','Brak oceny')
IMAGE_PATH_MODES = ('OCENA OFICJALNA — FIRST','DIAGNOSTYKA WSZYSTKICH POWIĄZANYCH PRÓB')
IMAGE_PATH_REASONS = {
    'SCENE_UNMAPPED':'Brak powiązanej referencji tej sceny',
    'SOURCE_UNMAPPED':'Brak potwierdzonej ekspozycji',
    'NO_SAVED_F6_EVALUATION':'Brak powiązanego zapisanego raportu F6',
    'EARLIER_MT_INPUT_MAY_BE_UNLOCATED':'FIRST: wcześniejsze MT może być nieprzypisane',
    'EXPOSURE_UNASSIGNED':'Brak przypisania ekspozycji',
    'EXPOSURE_CODE_UNREADABLE':'Nie odczytano kodu ekspozycji',
    'TECHNICAL_TRANSITION_FRAME':'Klatka techniczna / przejściowa',
    'GT_TRANSFORM_UNPROVEN':'Brak potwierdzonego przeniesienia GT',
    'PHOTOGRAPH_NOT_FULLY_COVERED_BY_MODEL_INPUT':'Fotografia poza pełnym wejściem MT',
    'GT_OUTSIDE_OR_PARTIAL_MODEL_INPUT':'GT poza wejściem MT lub tylko częściowo w nim',
    'FINAL_POPULATION_UNPROVEN':'Niepełny rejestr końcowych detekcji MT',
    'ACTUAL_MT_INPUT_EVIDENCE_MISSING':'Brak dowodu rzeczywistego wejścia MT',
    'RECORDED_CROP_IMAGE_MISSING':'Brak zapisanego obrazu wycinka TV',
    'CONFIGURATION_MISMATCH':'Niezgodna konfiguracja wykonania',
    'REFERENCE_GEOMETRY_UNRESOLVED':'Nieustalona geometria referencji',
    'NOT_IN_FINAL_POPULATION':'Zapis poza końcową populacją MT',
    'NO_ATTEMPT_RECORDED':'Brak zapisanej próby MT/MZ',
    'MT_NO_DETECTION':'MT nie wykrył tablicy',
    'GT_MISSED':'GT bez dopasowanej detekcji MT (FN)',
    'MT_UNMATCHED_GT':'Detekcja MT bez przypisanego GT (FP)',
    'MT_NOT_RUN':'MT nie uruchomiono',
    'MT_QUAD_INVALID':'Brak lub nieprawidłowe narożniki MT',
    'RECTIFICATION_FAILED':'Nie uzyskano poprawnego wycinka',
    'MZ_NOT_RUN':'MZ nie uruchomiono',
    'MZ_NO_CHARACTERS':'MZ nie zwrócił znaków',
    'OCR_WRONG':'Odczyt różni się od pełnego GT',
    'CANCELLED':'Próba anulowana',
    'ERROR':'Błąd wykonania',
    'EXECUTION_ERROR':'Zapisany błąd wykonania',
    'N/A_MZ_EVIDENCE_MISSING':'Niepełne dowody odczytu MZ',
    'UNREADABLE_GT':'Nieczytelny GT — ocena tekstu N/A',
}


def image_path_program_counts(session):
    from collections import Counter
    attempts=list(session.attempts.values());texts=[a.get('raw_prediction',a.get('prediction')) for a in attempts]
    return dict(source_frames=len(image_path_frames(session)),attempts=len(attempts),
        mt_calls=len({a['mt_invocation_id'] for a in attempts if a.get('mt_invocation_id') and str(a.get('mt_executed')).lower() in ('true','1')}),
        mt_status=dict(Counter(str(a.get('mt_status') or 'N/A') for a in attempts)),
        mz_status=dict(Counter(str(a.get('mz_status') or 'N/A') for a in attempts)),
        short_1_2=sum(isinstance(t,str) and 1<=len(t)<=2 for t in texts),short_1_3=sum(isinstance(t,str) and 1<=len(t)<=3 for t in texts),
        unit='Recorded attempt_id; status counts are not GT quality metrics')


def _image_path_base_row(session,frame,aid,scope,eid=None):
    a=session.attempts.get(aid,{})
    field='raw_prediction' if 'raw_prediction' in a else 'prediction' if 'prediction' in a else None
    text=a.get(field) if field else None
    samples=[session.samples[k] for k in session.sample_ids_by_attempt.get(aid,())]
    chars=samples[0].get('characters') if len(samples)==1 else None
    camera=(frame or {}).get('source_image') or {};tv=(frame or {}).get('crop_image') or {}
    crop=a.get('evidence_entry') if a.get('evidence_kind')=='plate_crop' else None
    if not crop and len(samples)==1:crop=samples[0].get('image_entry')
    return dict(scope=scope,unit='ATTEMPT' if aid else 'FRAME',frame_key=frame.get('frame_key') if frame else None,
        source_sequence=(frame.get('source_stamp') or {}).get('source_sequence') if frame else None,exposure_id=eid,
        attempt_id=aid,mt_invocation_id=a.get('mt_invocation_id'),plate_track_id=a.get('plate_track_id'),
        mt_status=a.get('mt_status'),mt_pose_status=a.get('mt_pose_status'),rectification_status=a.get('rectification_status'),mz_status=a.get('mz_status'),
        prediction=text,prediction_field=field,ocr_length=len(text) if isinstance(text,str) else None,
        character_detections=len(chars) if isinstance(chars,list) else None,gt_id=None,gt_text=None,text_state=None,
        detection='N/A',iou=None,max_iou=None,text_outcome='N/A',exact_match=None,cer=None,edit_distance=None,
        correct_characters=None,gt_characters=None,alignment=None,verification='STATUS_ONLY',na_reason='SCENE_UNMAPPED',
        cancel_reason=a.get('cancel_reason'),cancelled=a['stale_or_cancelled'] in (True,'true') if 'stale_or_cancelled' in a else None,
        execution_error=a.get('execution_error') or a.get('processing_error') or a.get('mz_execution_error'),
        source_archive=str(session.path),camera_entry=camera.get('entry'),camera_sha256=camera.get('sha256'),
        tv_entry=tv.get('entry'),plate_entry=crop,plate_image_available=bool(crop and crop in session.entry_names),
        image_evidence_reason='' if crop and crop in session.entry_names else a.get('missing_evidence_reason') or 'Brak zapisanego wycinka tej próby.',
        source_record=dict(a),geometry=None,manual_outcome=None)


def _image_path_failure(row):
    """Observed stopping stage, not an inferred visual cause."""
    if row['cancelled']:return 'CANCELLED'
    if row['execution_error']:return 'EXECUTION_ERROR'
    if row['mt_status']=='NOT_RUN':return 'MT_NOT_RUN'
    if row['mt_status']=='NO_DETECTION':return 'MT_NO_DETECTION'
    if row['detection']=='FN':return 'GT_MISSED'
    if row['detection']=='FP':return 'MT_UNMATCHED_GT'
    if row['mt_pose_status'] in ('INVALID_QUAD','QUAD_INVALID','MISSING_KEYPOINTS','BBOX_FALLBACK','DETECTION_INVALID_QUAD') or row['mt_status']=='DETECTION_INVALID_QUAD':return 'MT_QUAD_INVALID'
    if row['rectification_status'] in ('FAILED','ERROR','INVALID_QUAD','QUAD_INVALID','RECTIFICATION_FAILED'):return 'RECTIFICATION_FAILED'
    if row['mz_status']=='NOT_RUN':return 'MZ_NOT_RUN'
    if row['mz_status']=='NO_CHARACTERS':return 'MZ_NO_CHARACTERS'
    if row['text_outcome']=='WRONG':return 'OCR_WRONG'
    return row['na_reason'] or ''


def _image_path_finish_row(row):
    row['first_failure']=_image_path_failure(row)
    row['reason_label']=IMAGE_PATH_REASONS.get(row['first_failure'],row['first_failure']) or 'Bez potwierdzonego niepowodzenia'
    row['na_label']=IMAGE_PATH_REASONS.get(row['na_reason'],row['na_reason']) if row['na_reason'] else ''
    if row['detection']=='TP':row['mt_label']='Trafne (GT)'
    elif row['detection']=='FP':row['mt_label']='Nietrafne (FP)'
    elif row['detection']=='FN':row['mt_label']='Nie wykryto (FN)'
    elif row['mt_status']=='NO_DETECTION':row['mt_label']='Nie wykryto'
    elif row['mt_status']=='NOT_RUN':row['mt_label']='Nie uruchomiono'
    else:row['mt_label']='Wykryto — niezweryfikowane' if row['mt_status'] in ('VALID_QUAD','DETECTION_INVALID_QUAD','BBOX_FALLBACK') else 'N/A'
    row['ocr_class']='NOT_RUN' if row['mz_status']=='NOT_RUN' else 'NO_CHARACTERS' if row['mz_status']=='NO_CHARACTERS' else 'CORRECT' if row['exact_match'] is True else 'WRONG' if row['text_outcome']=='WRONG' else 'N/A'
    row['visual_cause']='NOT_ASSESSED'
    return row


def _image_path_native_plate(row,plate):
    from .mobile_human_review import align_plate_text
    row.update(gt_id=plate.get('plate_id'),gt_text=plate.get('gt_text'),text_state=plate.get('text_state'),
        detection=plate.get('detection','N/A'),text_outcome=plate.get('text_outcome','N/A'),exact_match=plate.get('exact_match'),geometry=plate.get('geometry'))
    if row['detection'] in ('TP','FN'):
        row.update(verification='NATIVE_GT',na_reason='')
        if row['text_state']!='FULL_TEXT':row['na_reason']='UNREADABLE_GT'
        elif row['detection']=='FN':row['na_reason']='GT_MISSED'
        elif row['text_outcome'] in ('EXACT','WRONG','NO_READ','MZ_EXECUTION_ERROR'):
            aligned=align_plate_text(row['gt_text'],plate.get('raw_prediction') or '')
            row.update(cer=aligned.cer,edit_distance=aligned.edit_distance,correct_characters=aligned.correct_characters,
                gt_characters=len(aligned.ground_truth),alignment=list(aligned.alignment),
                alignment_method='Native align_plate_text: Levenshtein, max matches, diagonal/missing/extra tie-break',
                alignment_prediction=aligned.prediction)
        else:row['na_reason']=row['text_outcome']
    return row


def _image_path_apply_f6(row,score,aid):
    row['exposure_id']=score['exposure_id'];row['assessment_status']=score['status']
    if score['status']!='MEASURED':row['na_reason']=score['reason'] or 'GT_TRANSFORM_UNPROVEN';return row
    order=score.get('final_order',[]);frame=score.get('evidence') or {}
    if aid in order:
        prediction=next(p for p in score['matching']['predictions'] if p['index']==order.index(aid))
        row.update(detection=prediction['box_status'],iou=prediction.get('iou'),verification='NATIVE_GT',na_reason='')
        plate=next((p for p in score['plates'] if p.get('attempt_id')==aid),None)
        if plate:_image_path_native_plate(row,plate)
        if row['detection']=='FP':
            from .mt_eval_metrics import box_iou
            gt=frame.get('projected_gt',[])
            row['max_iou']=max((box_iou(prediction['bbox'],g['bbox']) for g in gt),default=None)
            row['na_reason']='MT_UNMATCHED_GT'  # No text correspondence; never align to the nearest GT.
    elif row['mt_status']=='NO_DETECTION':
        row.update(detection='NO_DETECTION',verification='NATIVE_GT',na_reason='MT_NO_DETECTION')
    else:row['na_reason']='NOT_IN_FINAL_POPULATION'
    return row


def _image_path_f5a_calls(session):
    """Only the session's own existing A1/A2 + CameraX reference/decisions."""
    from . import mobile_f5a_assisted as assisted
    from . import mobile_f5a_scene_gt as scene_gt
    provenance=getattr(getattr(session,'review',None),'provenance',{})
    if assisted.KEY not in provenance or scene_gt.KEY not in provenance:return {},None
    store=scene_gt.SceneReference(session,assisted.reference(session));native=scene_gt.analyze(store)
    return {u['mt_invocation_id']:u for u in native['units']},native


def build_image_path_assessment(source):
    """Two disjoint presentation layers over native scorers and original records."""
    from copy import deepcopy
    from collections import Counter
    session=source['session'];descriptor=source.get('descriptor') or {};frames=image_path_frames(session);by_key={f['frame_key']:f for f in frames}
    context=None;f5_calls={};f5_native=None;context_error=''
    if session.f6_evidence.get('available'):
        if descriptor.get('evaluation'):
            from .final180_mobile import saved_trial_views
            context=saved_trial_views(session,descriptor['evaluation'],descriptor['evaluation_sha256'])
        else:context_error='NO_SAVED_F6_EVALUATION'
    else:
        try:f5_calls,f5_native=_image_path_f5a_calls(session)
        except (ValueError,OSError,KeyError) as exc:context_error='F5A_REFERENCE_UNVERIFIED: '+str(exc)
    diagnostic=[];seen=set();diagnostic_scores=context['diagnostics'] if context else {}
    def raw(frame,aid,eid=None):
        row=_image_path_base_row(session,frame,aid,'DIAGNOSTIC',eid)
        key=frame.get('frame_key') if frame else None;score=diagnostic_scores.get(key)
        if score:_image_path_apply_f6(row,score,aid)
        elif context:row['na_reason']=next((f.get('geometry_reason') or 'SOURCE_UNMAPPED' for f in context['official']['frames'] if f['frame_key']==key),'SOURCE_UNMAPPED')
        elif context_error:row['na_reason']=context_error
        if not context and f5_calls:
            unit=f5_calls.get(row['mt_invocation_id']);entry=next((r for r in (unit or {}).get('rows',[]) if r['attempt_id']==aid),None)
            if unit:row['exposure_id']=unit.get('exposure_id');row['na_reason']=unit.get('reason') or unit.get('geometry_reason') or 'SCENE_UNMAPPED'
            if entry:
                row['manual_outcome']=entry['operational_outcome'] if entry['origin']=='OPERATOR_EXCEPTION' else None
                if entry.get('automatic_iou50_outcome') in ('TP','FP'):
                    mz=entry['mz'];geometry=entry.get('geometry') or {}
                    row.update(detection=entry['automatic_iou50_outcome'],gt_id=entry.get('gt_id'),gt_text=mz.get('gtz'),
                        iou=geometry.get('bbox_iou'),verification='NATIVE_F5A_GT',na_reason='' if mz.get('canonical_ocr_eligible') else mz.get('quality_reason') or '',
                        exact_match=mz.get('exact_match'),cer=mz.get('cer'),edit_distance=mz.get('edit_distance'),gt_characters=mz.get('gt_characters'),
                        text_outcome='EXACT' if mz.get('exact_match') is True else 'WRONG' if mz.get('exact_match') is False else 'N/A')
                    if mz.get('canonical_ocr_eligible'):
                        from .mobile_human_review import align_plate_text
                        aligned=align_plate_text(mz['gtz'],mz.get('raw_prediction') or '')
                        row.update(correct_characters=aligned.correct_characters,alignment=list(aligned.alignment),text_state='FULL_TEXT',alignment_method='Native F5A align_plate_text: Levenshtein')
        if aid is None:row['na_reason']=row['na_reason'] or 'NO_ATTEMPT_RECORDED'
        return _image_path_finish_row(row)
    for frame in frames:
        aids=[a['attempt_id'] for a in frame.get('attempt_links',[])]
        for aid in aids:
            if aid in seen:raise ValueError('DUPLICATE_ATTEMPT_IMAGE_PATH_BINDING')
            seen.add(aid);diagnostic.append(raw(frame,aid))
        if not aids:diagnostic.append(raw(frame,None))
        score=diagnostic_scores.get(frame['frame_key'])
        if score and score['status']=='MEASURED':
            for plate in score['plates']:
                if plate['detection']=='FN':
                    row=_image_path_base_row(session,frame,None,'DIAGNOSTIC',score['exposure_id']);row['unit']='GT'
                    diagnostic.append(_image_path_finish_row(_image_path_native_plate(row,plate)))
    for aid in session.attempts:
        if aid not in seen:diagnostic.append(raw(None,aid))
    official=[];report=context['official'] if context else None
    if report:
        for score in report['rows']:
            frame=score.get('evidence');state=context['states'][score['exposure_id']];objects={o['object_id']:o for o in state['objects']}
            for plate in score['plates']:
                aid=plate.get('attempt_id');row=_image_path_base_row(session,frame,aid,'OFFICIAL',score['exposure_id']);row['unit']='GT'
                _image_path_native_plate(row,plate)
                if row['gt_text'] is None and plate.get('plate_id') in objects:
                    from .photo_reference import text_kind
                    obj=objects[plate['plate_id']]
                    if text_kind(obj)=='FULL_TEXT':row['gt_text']=obj['gt_text']
                if score['status']!='MEASURED':row.update(verification='N/A',na_reason=score['reason'] or 'GT_TRANSFORM_UNPROVEN')
                elif aid:_image_path_apply_f6(row,score,aid)
                official.append(_image_path_finish_row(row))
            for index in (score.get('matching') or {}).get('unmatched_prediction_indices',[]):
                aid=score['final_order'][index];row=_image_path_base_row(session,frame,aid,'OFFICIAL',score['exposure_id'])
                official.append(_image_path_finish_row(_image_path_apply_f6(row,score,aid)))
            if not score['plates'] and not (score.get('matching') or {}).get('unmatched_prediction_indices'):
                row=_image_path_base_row(session,frame,None,'OFFICIAL',score['exposure_id']);row.update(unit='EXPOSURE',verification='NATIVE_GT' if score['status']=='MEASURED' else 'N/A',na_reason=score['reason'],detection='NO_PLATES' if score['status']=='MEASURED' else 'N/A')
                official.append(_image_path_finish_row(row))
    for scope,rows in [('OFFICIAL',official),('DIAGNOSTIC',diagnostic)]:
        for i,row in enumerate(rows):row['row_id']=scope+':'+str(i)
    counts=image_path_program_counts(session)
    counts.update(mapped_exposures=len({r['exposure_id'] for r in diagnostic if r['exposure_id']}),
        gt_verified_attempts=sum(r['attempt_id'] is not None and r['verification'] in ('NATIVE_GT','NATIVE_F5A_GT') for r in diagnostic),
        unassessable_attempts=sum(r['attempt_id'] is not None and r['verification'] not in ('NATIVE_GT','NATIVE_F5A_GT') for r in diagnostic))
    return dict(schema='alpr.mobile.image_path_assessment.v1',source_archive_sha256=session.bundle.source_archive_sha256,
        session_id=session.session_id,program_counts=counts,official_rows=official,diagnostic_rows=diagnostic,
        official_summary=deepcopy(report['summary']) if report else None,official_policy=deepcopy(report['policy']) if report else None,
        official_available=report is not None,official_reason='' if report else context_error or 'F5A: brak podłączonego oficjalnego raportu; użyto wyłącznie jego własnej referencji, jeśli istnieje.',
        reference_proof={k:context[k] for k in ('reference_path','reference_sha256','evaluation_path','evaluation_sha256')} if context else None,
        f5a_reference_binding=deepcopy(f5_native['binding']) if f5_native else None,
        diagnostic_counts=dict(rows=len(diagnostic),units=dict(Counter(r['unit'] for r in diagnostic)),native_scored_frames=len(diagnostic_scores),
            native_measured_frames=sum(s['status']=='MEASURED' for s in diagnostic_scores.values())),
        diagnostic_note='Wiele prób może dotyczyć tej samej ekspozycji. Diagnostyka nie zmienia FIRST ani oficjalnych mianowników.',
        inference_performed=False,official_results_modified=False)


def filter_image_path_rows(assessment,*,official=False,mt='Wszystkie',ocr='Wszystkie',short=False):
    rows=assessment['official_rows'] if official else assessment['diagnostic_rows'];result=[]
    for row in rows:
        if mt=='Trafne MT' and row['detection']!='TP':continue
        if mt=='Błędne MT' and row['detection']!='FP':continue
        if mt=='Brak MT' and row['detection'] not in ('FN','NO_DETECTION') and row['mt_status']!='NO_DETECTION':continue
        if mt=='Nieocenialne' and row['verification'] in ('NATIVE_GT','NATIVE_F5A_GT'):continue
        wanted={'Poprawny OCR':'CORRECT','Błędny OCR':'WRONG','Brak znaków':'NO_CHARACTERS','Nie uruchomiono':'NOT_RUN','Brak oceny':'N/A'}.get(ocr)
        if wanted and row['ocr_class']!=wanted:continue
        if short and not (row['ocr_length'] is not None and 1<=row['ocr_length']<=3):continue
        result.append(row)
    return result


def image_path_assessment_text(row):
    shown=lambda v:'N/A' if v is None else str(v)
    lines=[('OCENA OFICJALNA — zapisane FIRST' if row['scope']=='OFFICIAL' else 'DIAGNOSTYKA — poza oficjalnymi mianownikami'),
        'Jednostka: '+row['unit']+' · ekspozycja: '+shown(row['exposure_id']),
        'Weryfikacja: '+{'NATIVE_GT':'natywny scorer F6 / zamrożony GT','NATIVE_F5A_GT':'natywny scorer F5A / własna referencja','STATUS_ONLY':'tylko zapisane statusy programu','N/A':'brak kwalifikowanego dowodu'}.get(row['verification'],row['verification']),
        'MT względem GT: '+row['mt_label']+' · IoU dopasowania: '+shown(row['iou']),
        'Maksymalny IoU bez przypisania (diagnostycznie): '+shown(row['max_iou']),
        'GT: '+shown(row['gt_text'])+' · kwalifikacja tekstu: '+shown(row['text_state']),
        'OCR ['+shown(row['prediction_field'])+']: '+shown(row['prediction'])+' · '+shown(row['ocr_length'])+' znaków w zapisie',
        'Detekcje pojedynczych znaków MZ: '+shown(row['character_detections']),
        'MZ: '+shown(row['mz_status'])+' · wynik tekstowy: '+row['text_outcome'],
        'Exact: '+shown(row['exact_match'])+' · CER: '+shown(row['cer'])+' · błędy: '+shown(row['edit_distance']),
        'Zgodne znaki / pełny GT: '+shown(row['correct_characters'])+' / '+shown(row['gt_characters']),
        'Metoda: '+row.get('alignment_method','brak kwalifikowanego porównania tekstu'),
        'Pierwszy potwierdzony etap: '+row['reason_label'],
        'Powód N/A: '+(row['na_label'] or 'nie dotyczy')+' ['+row['na_reason']+']',
        'Zapisane anulowanie/błąd: '+shown(row['cancel_reason'])+' / '+shown(row['execution_error']),
        'Wycinek tej próby: '+('zapisany' if row['plate_image_available'] else row['image_evidence_reason']),
        'Ręczna ocena operacyjna (osobno): '+shown(row['manual_outcome']),
        'Przyczyna wizualna: nie oceniono. Etap techniczny nie dowodzi rozmycia, refleksu ani innej przyczyny.',
        'NOT_RUN oznacza nieuruchomiony MZ. Ewentualne CER dla braku odczytu pochodzi z natywnej polityki, nie z wymyślonych detekcji znaków.']
    if row['alignment']:lines += ['Wyrównanie: '+json.dumps(row['alignment'],ensure_ascii=False)]
    return '\n'.join(lines)
