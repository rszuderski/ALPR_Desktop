"""Adapters for existing external references; no model inference or human-GT flags.

Source parsing is separate from the existing geometry, split and dataset services.
All coordinates retain the decoded source raster's orientation (EXIF != 1 is
rejected until an explicit, label-aware orientation conversion is available).
"""
from __future__ import annotations

from collections import Counter
import itertools
from decimal import Decimal
import math
from pathlib import Path
import re

import cv2
import numpy as np

from ..rectification.plate_rectifier import PlateRectifier
from ..rectification.quad_geometry import analyze_quad, format_pose_label

ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
SCHEMA = 'alpr.external_annotations.v1'


def normalize_provider_polygon(points,size):
    """Reduce redundant boundary vertices, never manufacture reference corners.

    Exact/quantized collinearity may yield an accepted external reference.
    Approximate reductions remain explicit proposals with measurable errors.
    """
    p=np.asarray(points,dtype=float)
    result=dict(policy='source_polygon_quad.v1',original_polygon=points,status='requires_review',quad=None,proposal=None)
    if p.ndim!=2 or p.shape[1]!=2 or not 4<=len(p)<=12 or not np.isfinite(p).all():return result
    original_area=abs(float(cv2.contourArea(p.astype(np.float32))))
    hull=cv2.convexHull(p.astype(np.float32)).reshape(-1,2)
    convexity=original_area/max(abs(float(cv2.contourArea(hull))),1e-12)
    candidates=[]
    for ids in itertools.combinations(range(len(p)),4):
        q=p[list(ids)].astype(np.float32)
        if not cv2.isContourConvex(q):continue
        try:q=PlateRectifier.android_order_quad_points(q).astype(float)
        except ValueError:continue
        if analyze_quad(q.tolist(),size).status!='VALID':continue
        area=abs(float(cv2.contourArea(q.astype(np.float32))))
        short=min(float(np.linalg.norm(q[(i+1)%4]-q[i])) for i in range(4))
        edge_error=max(abs(cv2.pointPolygonTest(q.astype(np.float32),(float(x),float(y)),True)) for x,y in p)
        candidates.append(dict(quad=q.tolist(),retained_vertices=list(ids),edge_deviation_px=float(edge_error),
            edge_deviation_relative=float(edge_error/max(short,1e-12)),area_change=abs(area-original_area)/max(original_area,1e-12),
            convexity=convexity,short_edge_px=short))
    if not candidates:return result
    candidates.sort(key=lambda c:(c['edge_deviation_px'],c['area_change'],c['retained_vertices']))
    best=candidates[0];limit=max(1.,.005*best['short_edge_px'])
    plausible=[c for c in candidates if c['edge_deviation_px']<=limit and c['area_change']<=.01]
    unique=all(max(np.linalg.norm(np.asarray(c['quad'])-np.asarray(best['quad']),axis=1))<=limit for c in plausible)
    safe=bool(plausible and convexity>=.995 and unique)
    result.update(best,status='normalized_reference' if safe else 'proposal_requires_review',
        quad=best['quad'] if safe else None,proposal=None if safe else best['quad'],edge_tolerance_px=limit,
        area_tolerance=.01,unambiguous=unique and bool(plausible))
    if not safe:result['quad']=None
    return result


def source_pairs(source_root, *, provider=None):
    root=Path(source_root).resolve();pairs=[]
    uc=was=root
    if provider is None:
        if (root/'UC3M-LP').is_dir():uc=root/'UC3M-LP'
        if (root/'Wasilewski/prawdziwe').is_dir():was=root/'Wasilewski/prawdziwe'
        elif (root/'prawdziwe').is_dir():was=root/'prawdziwe'
    if provider in (None,'uc3m') and (uc/'train.txt').is_file() and (uc/'test.txt').is_file():
        for split in ('train','test'):
            for stem in (uc/(split+'.txt')).read_text('utf-8-sig').splitlines():
                stem=stem.strip()
                if not stem or Path(stem).name!=stem or not re.fullmatch(r'[A-Za-z0-9_-]+',stem):
                    raise ReferenceError('UNSAFE_OFFICIAL_LIST_ENTRY',stem)
                pairs.append(('uc3m',split,uc/split/(stem+'.jpg'),uc/split/(stem+'.json')))
    if provider in (None,'wasilewski') and (was/'images').is_dir() and (was/'labels').is_dir():
        for image in sorted((was/'images').iterdir()):
            if image.is_file() and image.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}:
                pairs.append(('wasilewski','unassigned',image,was/'labels'/(image.stem+'.txt')))
    if not pairs:raise ReferenceError('NO_SUPPORTED_EXTERNAL_SOURCE',str(root))
    return pairs


def scan_source_records(source_root, progress=None):
    """One decoded source at a time; retain small grayscale grouping signatures."""
    import json
    from PIL import Image
    from .source_inventory import file_sha256
    records=[];pairs=source_pairs(source_root)
    for index,(provider,split,image,label) in enumerate(pairs):
        row=dict(provider=provider,source_split=split,image=str(image),label=str(label),id=image.stem)
        try:
            row.update(image_sha256=file_sha256(image),label_sha256=file_sha256(label),image_bytes=image.stat().st_size,
                label_bytes=label.stat().st_size,image_mtime_ns=image.stat().st_mtime_ns,label_mtime_ns=label.stat().st_mtime_ns)
            with Image.open(image) as raster:
                row.update(size=list(raster.size),exif_orientation=raster.getexif().get(274,1),format=raster.format)
                raster.load()
                small=np.asarray(raster.convert('L').resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32)
                values=cv2.dct(small)[:8,:8];mask=values>np.median(values.flat[1:]);mask[0,0]=False
                row.update(phash=hex(int(''.join('1' if v else '0' for v in mask.flat),2)),thumbnail=small.astype('uint8').ravel().tolist())
            if provider=='uc3m':row['annotation']=json.loads(label.read_text('utf-8-sig'))
            else:row['annotation_text']=label.read_text('utf-8-sig')
        except (OSError,ValueError,TypeError) as exc:row['error']=str(exc)
        records.append(row)
        if progress and index%100==0:progress('scan',index+1,len(pairs))
    return records


class ReferenceError(ValueError):
    def __init__(self, code, detail=''):
        self.code = code
        self.detail = detail
        super().__init__(code + (': ' + detail if detail else ''))


def wasilewski_class(class_id):
    if not isinstance(class_id, int) or isinstance(class_id, bool) or not 0 <= class_id <= 37:
        raise ReferenceError('UNKNOWN_CLASS', str(class_id))
    if class_id < 2:
        return ('vehicle' if class_id == 0 else 'plate'), None
    return 'character', class_id + 8 if class_id <= 27 else class_id - 27 if class_id <= 36 else 0


def _box(points, size):
    values = np.asarray(points, dtype=float)
    if values.shape != (2, 2) or not np.isfinite(values).all():
        raise ReferenceError('INVALID_BBOX', repr(points))
    x1, y1, x2, y2 = values.ravel().tolist()
    w, h = size
    if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        raise ReferenceError('BBOX_OUTSIDE_OR_EMPTY', repr(points))
    return [x1, y1, x2, y2]


def _quantum(token):
    return float(Decimal(10) ** Decimal(token).as_tuple().exponent)


def _yolo_box(tokens, size):
    values = [float(v) for v in tokens]
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ReferenceError('INVALID_COORDINATES')
    cx, cy, width, height = values
    if width <= 0 or height <= 0:
        raise ReferenceError('EMPTY_BBOX')
    edges = [cx-width/2, cy-height/2, cx+width/2, cy+height/2]
    # Independent rounding of center and size; only fine decimal source fields
    # qualify. Coarse integer/one-digit annotations must not gain a large margin.
    eps = [min(7.5e-7, (_quantum(tokens[i]) + _quantum(tokens[i+2])/2)/2)
           for i in (0, 1)]
    corrections = []
    for index, value in enumerate(edges):
        if not 0 <= value <= 1:
            boundary = 0. if value < 0 else 1.
            if abs(value-boundary) > eps[index % 2] + 1e-14:
                raise ReferenceError('BBOX_OUTSIDE_IMAGE', f'edge {index}: {value}')
            corrections.append(dict(edge=index,raw=value,corrected=boundary,
                                    tolerance=eps[index % 2],reason='source_decimal_quantization'))
            edges[index] = boundary
    return [value*size[index % 2] for index,value in enumerate(edges)], corrections


def parse_wasilewski(text, size):
    vehicles, plates, characters, corrections = [], [], [], []
    if not text.strip():
        raise ReferenceError('EMPTY_LABEL_WITHOUT_NEGATIVE_POLICY')
    for index, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or not re.fullmatch(r'\d+',parts[0]):
            raise ReferenceError('INVALID_YOLO38_ROW',str(index+1))
        kind, mapped = wasilewski_class(int(parts[0]))
        bbox, adjustments = _yolo_box(parts[1:],size)
        item = dict(source_index=index,source_class_id=int(parts[0]),bbox=bbox,raw_line=line,
                    class_id=mapped,quantization_adjustments=adjustments)
        corrections.extend(dict(source_index=index,**change) for change in adjustments)
        if kind == 'vehicle':vehicles.append(item)
        elif kind == 'plate':
            item.update(characters=[],quad=None,layout=None,layout_source='not_provided',
                        illumination=None,mz_issues=[],reference_scope='external_provider_char_boxes')
            plates.append(item)
        else:characters.append(item)
    issues=[]
    for character in characters:
        box=character['bbox'];epsilon=max(size)*1.5e-6
        parents=[p for p in plates if box[0]>=p['bbox'][0]-epsilon and box[1]>=p['bbox'][1]-epsilon
                 and box[2]<=p['bbox'][2]+epsilon and box[3]<=p['bbox'][3]+epsilon]
        if len(parents)!=1:
            issues.append(dict(code='CHARACTER_PARENT_AMBIGUOUS' if parents else 'CHARACTER_WITHOUT_PARENT',
                               source_index=character['source_index'],candidates=[p['source_index'] for p in parents]))
        else:parents[0]['characters'].append(character)
    for plate in plates:
        if not plate['characters']:plate['mz_issues'].append('NO_CHARACTER_ANNOTATIONS')
        # Multi-row transcription is deliberately not inferred from X alone.
        chars=sorted(plate['characters'],key=lambda c:(c['bbox'][0]+c['bbox'][2])/2)
        plate['x_ordered_labels']=''.join(ALPHABET[c['class_id']] for c in chars)
        plate['transcription_status']='x_order_only_not_verified_full_number'
    return dict(provider='wasilewski',plates=plates,vehicles=vehicles,issues=issues,
                adjustments=corrections,mt_issues=['NO_REFERENCE_CORNERS'])


def parse_uc3m(data, size, *, image_name):
    if [data.get('imageWidth'),data.get('imageHeight')]!=list(size):
        raise ReferenceError('DECLARED_DIMENSIONS_MISMATCH')
    if not isinstance(data.get('lps'),list) or not data['lps']:
        raise ReferenceError('NO_PLATE_REFERENCE')
    plates=[];mt_issues=[]
    for index, raw in enumerate(data['lps']):
        code=str(raw.get('lp_id',''));prefix,sep,text=code.partition('-')
        plate=dict(source_index=index,provider_plate_id=code,quad=None,bbox=None,characters=[],
                   layout='two_row' if prefix[:1]=='B' else 'single_row' if prefix[:1] in 'ACDE' else None,
                   layout_source='UC3M_plate_type',plate_type=prefix[:1],illumination={'D':'DAY','N':'NIGHT'}.get(prefix[1:2]),
                   masked_positions=[i for i,c in enumerate(text) if c=='*'],source_text=text,
                   reference_scope='external_partial_masked' if '*' in text else 'external_full_provider',mz_issues=[])
        if not sep or len(prefix)!=2 or prefix[0] not in 'ABCDE' or prefix[1] not in 'DN':
            plate['mz_issues'].append('UNKNOWN_PLATE_TYPE_OR_LIGHT')
        quad=raw.get('poly_coord')
        # A provider polygon is a reference even when it is not our Pose quad.
        plate['raw_quad']=quad
        points=np.asarray(quad,dtype=float)
        if points.ndim==2 and points.shape[1]==2 and len(points)>=3 and np.isfinite(points).all():
            plate['bbox']=[float(points[:,0].min()),float(points[:,1].min()),float(points[:,0].max()),float(points[:,1].max())]
        analysis=analyze_quad(quad,size)
        if len(quad or []) in (5,6):
            normalization=normalize_provider_polygon(quad,size)
            plate['polygon_normalization']=normalization
            if normalization['status']=='normalized_reference':
                quad=normalization['quad'];analysis=analyze_quad(quad,size)
        if not analysis.is_geometrically_valid:
            plate['geometry_error']=analysis.to_dict();mt_issues.append(f'plate {index}: {analysis.status}')
            plate['mz_issues'].append('INVALID_SOURCE_QUAD')
        else:
            ordered=PlateRectifier.android_order_quad_points(quad).astype(float)
            if analyze_quad(ordered.tolist(),size).status!='VALID':
                plate['mz_issues'].append('AMBIGUOUS_CANONICAL_QUAD');mt_issues.append(f'plate {index}: AMBIGUOUS_CANONICAL_QUAD')
            else:
                plate.update(quad=ordered.tolist(),source_quad_status=analysis.status,
                    corner_permutation=[int(np.argmin(np.sum((np.asarray(quad)-p)**2,axis=1))) for p in ordered],
                    bbox=[float(ordered[:,0].min()),float(ordered[:,1].min()),float(ordered[:,0].max()),float(ordered[:,1].max())])
        for char_index, raw_char in enumerate(raw.get('characters',[])):
            char=raw_char.get('char_id')
            if not isinstance(char,str) or len(char)!=1 or char not in ALPHABET:
                plate['mz_issues'].append('UNKNOWN_CHARACTER_CLASS');continue
            try:box=_box(raw_char.get('bbox_coord'),size)
            except ReferenceError as exc:plate['mz_issues'].append(exc.code);continue
            plate['characters'].append(dict(source_index=char_index,class_id=ALPHABET.index(char),char=char,bbox=box,raw=raw_char))
        if not plate['characters']:plate['mz_issues'].append('NO_CHARACTER_ANNOTATIONS')
        visible=[c for c in text if c!='*']
        if any(c not in ALPHABET for c in visible) or Counter(visible)!=Counter(c.get('char') for c in plate['characters']):
            plate['mz_issues'].append('VISIBLE_TEXT_AND_BOXES_DISAGREE')
        plates.append(plate)
    return dict(provider='uc3m',plates=plates,vehicles=[],issues=[],mt_issues=mt_issues,
        declared_image_path=data.get('imagePath'),image_path_mismatch=Path(str(data.get('imagePath',''))).name!=image_name,
        pair_policy='official_split_list_and_matching_stems_as_authors_converter',
        original_annotations_unchanged=True)


def precise_detect_label(class_id, box, size):
    """New records only: round-trip precision, then strict parsed-edge checks."""
    x1,y1,x2,y2=_box([box[:2],box[2:]],size)
    from .dataset_augmentation import _validate_geometry_quad
    try:_validate_geometry_quad([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],*size,where='Imported character')
    except ValueError as exc:raise ReferenceError('BELOW_NATIVE_GEOMETRY_PRECISION',str(exc)) from exc
    w,h=map(float,size)
    values=[(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h]
    # Round-trip floats; at exact edges, at most binary arithmetic roundoff.
    line=str(int(class_id))+' '+' '.join(format(v,'.17g') for v in values)
    parsed=list(map(float,line.split()[1:]))
    if min(parsed[2:])<=0 or any(not 0<=v<=1 for v in parsed):
        raise ReferenceError('SERIALIZED_DETECT_INVALID')
    if min(parsed[0]-parsed[2]/2,parsed[1]-parsed[3]/2)<-1e-15 or max(parsed[0]+parsed[2]/2,parsed[1]+parsed[3]/2)>1+1e-15:
        raise ReferenceError('SERIALIZED_DETECT_EDGE_INVALID')
    return line


def prepare_mz(plate, size):
    """Return the native transform and boxes, without allocating an image."""
    # Keep provider characters available in their original BBOX domain when a
    # polygon cannot satisfy Pose or rectification would cut a character box.
    geometry_only={'INVALID_SOURCE_QUAD','AMBIGUOUS_CANONICAL_QUAD'}
    if plate.get('bbox') and set(plate['mz_issues'])<=geometry_only:
        if plate['mz_issues']:
            return _provider_bbox_mz(plate,size,'provider_polygon_requires_pose')
        if plate.get('quad'):
            try:return _prepare_mz(plate,size)
            except ReferenceError as exc:
                if exc.code!='CHARACTER_OUTSIDE_NATIVE_CROP':raise
                return _provider_bbox_mz(plate,size,'rectified_character_envelope_outside_crop')
    return _prepare_mz(plate,size)


def _provider_bbox_mz(plate,size,reason):
    import copy
    source=copy.deepcopy(plate);boxes=[plate['bbox']]+[c['bbox'] for c in plate['characters']]
    source['bbox']=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    source['quad']=None;source['mz_issues']=[]
    trace,characters=_prepare_mz(source,size)
    trace.update(source_polygon=plate.get('raw_quad'),source_quad=plate.get('quad'),fallback_reason=reason,
                 geometry_trace_state='provider_bbox_reference',pose_reference=False)
    return trace,characters


def _prepare_mz(plate,size):
    if plate['mz_issues']:raise ReferenceError('PLATE_REFERENCE_INCOMPLETE',';'.join(plate['mz_issues']))
    if plate.get('quad'):
        trace=PlateRectifier.mz_geometry(plate['quad'],size,layout_gt=plate.get('layout') or '')
        trace['layout_source']=plate['layout_source']
        matrix=np.asarray(trace['source_to_crop'],dtype=np.float64)
    else:
        x1,y1,x2,y2=plate['bbox'];left,top=math.floor(x1),math.floor(y1);right,bottom=math.ceil(x2),math.ceil(y2)
        matrix=np.array([[1.,0.,-left],[0.,1.,-top],[0.,0.,1.]])
        trace=dict(profile='bbox_crop',source_bbox=list(plate['bbox']),crop_rectangle=[left,top,right,bottom],
            output_size=[right-left,bottom-top],source_to_crop=matrix.tolist(),
            layout=None,layout_source='not_provided',resampling='none',scale=[1,1])
    output=trace['output_size'];boxes=[]
    for item in plate['characters']:
        x1,y1,x2,y2=item['bbox'];points=np.array([[x1,y1,1],[x2,y1,1],[x2,y2,1],[x1,y2,1]],dtype=float)
        projected=points@matrix.T
        if not np.isfinite(projected).all() or np.any(abs(projected[:,2])<1e-10):raise ReferenceError('NONFINITE_CHARACTER_PROJECTION')
        xy=projected[:,:2]/projected[:,2:]
        box=[float(xy[:,0].min()),float(xy[:,1].min()),float(xy[:,0].max()),float(xy[:,1].max())]
        try:line=precise_detect_label(item['class_id'],box,output)
        except ReferenceError as exc:raise ReferenceError('CHARACTER_OUTSIDE_NATIVE_CROP',f"character {item['source_index']}: {box}; {exc}") from exc
        boxes.append(dict(source_index=item['source_index'],class_id=item['class_id'],source_bbox=item['bbox'],
                          projected_corners=xy.tolist(),bbox=box,label=line))
    return trace,boxes


def render_mz(image, trace):
    if trace['profile']=='bbox_crop':
        x1,y1,x2,y2=trace['crop_rectangle'];return image[y1:y2,x1:x2].copy()
    return cv2.warpPerspective(image,np.asarray(trace['source_to_crop']),tuple(trace['output_size']),
                               flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0))


def pose_labels(scene, size):
    if scene['mt_issues']:raise ReferenceError('SCENE_POSE_INCOMPLETE',';'.join(scene['mt_issues']))
    return [format_pose_label(p['quad'],size,precision=17) for p in scene['plates']]


def group_source_records(records):
    """Use native transitive groups; near-image links never rely on plate text."""
    from ..dataset_split_assignment import connected_source_group_ids
    unique={r['image_sha256']:r for r in records if not r.get('error')}
    hashes=sorted(unique);parents={h:h for h in hashes};links=[]
    def find(k):
        while parents[k]!=k:
            parents[k]=parents[parents[k]];k=parents[k]
        return k
    prepared=[]
    for h in hashes:
        row=unique[h]
        thumb=np.asarray(row.get('thumbnail',[]),dtype=float)
        prepared.append((h,row,int(row.get('phash','0'),16),thumb))
    for index,(h,row,phash,thumb) in enumerate(prepared):
        if thumb.size!=1024 or thumb.std()<8:continue
        aspect=row['size'][0]/row['size'][1]
        for other,second,other_hash,other_thumb in prepared[index+1:]:
            if other_thumb.size!=1024 or abs(aspect-second['size'][0]/second['size'][1])>.01:continue
            distance=(phash^other_hash).bit_count()
            if distance>4:continue
            error=float(np.abs(thumb-other_thumb).mean())
            if error>5:continue
            a,b=find(h),find(other);parents[max(a,b)]=min(a,b)
            links.append(dict(left=h,right=other,phash_hamming=distance,thumbnail_mae=error,
                              decision='conservative_same_split_not_verified_vehicle_identity'))
    items=[]
    for row in records:
        if row.get('error'):continue
        item=dict(pid=row['provider']+':'+row['id'],dataset_group='near:'+find(row['image_sha256']),
                  provenance=dict(source_image_id='img-sha256-'+row['image_sha256']))
        # A filename hint groups conservatively; it is never used as GT text.
        hint=re.search(r' - ([A-Z0-9]{4,10})$',row['id']) if row['provider']=='wasilewski' else None
        if hint:item['session_group']='wasilewski_filename_hint:'+hint.group(1)
        items.append(item)
    connected=connected_source_group_ids(items)
    return {item['pid']:group for item,group in zip(items,connected)},links


def qualify_records(records, indexes, *, seed=42):
    """One photo assignment for MT and all MZ children; official test is frozen."""
    import hashlib
    from collections import defaultdict
    from ..dataset_split_assignment import build_group_assignment
    groups,near=group_source_records(records);by_hash=defaultdict(list);rejected=[]
    protected=defaultdict(set);historical_train=set()
    for name,hashes in indexes.items():
        if name.startswith('protected_') or name.endswith(('_val','_test')):
            for h in hashes:protected[h].add(name)
        elif name.endswith('_train'):historical_train.update(hashes)
    for row in records:
        if not row.get('error'):by_hash[row['image_sha256']].append(row)
    blocked_groups=defaultdict(set);official_test_groups=set();forced_train_groups=set()
    for row in records:
        if row.get('error'):continue
        group=groups[row['provider']+':'+row['id']]
        blocked_groups[group].update(protected[row['image_sha256']])
        if row['provider']=='uc3m' and row['source_split']=='test':official_test_groups.add(group)
        if row['image_sha256'] in historical_train:forced_train_groups.add(group)
    qualified=[];seen=set()
    def reject(row,reason,detail='',plate=None,role='scene'):
        rejected.append(dict(provider=row['provider'],source_id=row['id'],image=row['image'],
            source_sha256=row.get('image_sha256'),source_split=row['source_split'],role=role,
            plate_index=plate,reason=reason,detail=detail))
    for row in sorted(records,key=lambda r:(r['provider']!='uc3m',r['id'])):
        if row.get('error'):reject(row,'SOURCE_READ_ERROR',row['error']);continue
        h=row['image_sha256'];group=groups[row['provider']+':'+row['id']]
        if blocked_groups[group]:reject(row,'PROTECTED_SOURCE_GROUP',';'.join(sorted(blocked_groups[group])));continue
        if group in official_test_groups and not(row['provider']=='uc3m' and row['source_split']=='test'):
            reject(row,'GROUP_OVERLAPS_OFFICIAL_UC3M_TEST');continue
        duplicates=by_hash[h]
        if len({r['label_sha256'] for r in duplicates})>1:
            reject(row,'DUPLICATE_LABEL_CONFLICT');continue
        if h in seen:reject(row,'EXACT_DUPLICATE');continue
        seen.add(h)
        if row['exif_orientation']!=1:reject(row,'EXIF_REQUIRES_LABEL_AWARE_CONVERSION');continue
        try:
            scene=parse_uc3m(row['annotation'],row['size'],image_name=Path(row['image']).name) if row['provider']=='uc3m' else parse_wasilewski(row['annotation_text'],row['size'])
        except (ReferenceError,ValueError,TypeError,KeyError) as exc:reject(row,'INVALID_REFERENCE',str(exc));continue
        entry=dict(row,group_id=group,scene=scene,mz=[],mt=[])
        if row['provider']=='uc3m':
            try:entry['mt']=pose_labels(scene,row['size'])
            except ReferenceError as exc:reject(row,'MT_SCENE_INCOMPLETE',str(exc),role='MT')
        else:reject(row,'MT_CORNERS_NOT_PROVIDED','Only reference bboxes; no invented Pose corners.',role='MT')
        if scene['issues']:reject(row,'MZ_PARENT_ASSIGNMENT_INCOMPLETE',str(scene['issues']),role='MZ')
        else:
            for plate in scene['plates']:
                try:trace,chars=prepare_mz(plate,row['size'])
                except ReferenceError as exc:reject(row,exc.code,exc.detail,plate['source_index'],'MZ');continue
                entry['mz'].append(dict(plate=plate,geometry=trace,characters=chars))
        if not entry['mt'] and not entry['mz']:continue
        qualified.append(entry)
    assignments={};native=[]
    for entry in qualified:
        if entry['provider']=='uc3m' and entry['source_split']=='test':assignments[entry['group_id']]='test'
    for provider,ratios in [('uc3m',dict(train=.9,val=.1,test=0.)),('wasilewski',dict(train=.8,val=.1,test=.1))]:
        pool=[r for r in qualified if r['provider']==provider and r['group_id'] not in assignments]
        for row in pool:
            if row['group_id'] in forced_train_groups:assignments[row['group_id']]='train'
        pool=[r for r in pool if r['group_id'] not in assignments]
        if pool:
            items=[dict(pid=r['image_sha256'],image_path='images/'+r['image_sha256']+'.jpg',
                label_path='labels/'+r['image_sha256']+'.txt',dataset_group=r['group_id'],
                provenance=dict(source_image_id='img-sha256-'+r['image_sha256'])) for r in pool]
            identity=hashlib.sha256(str(sorted(r['image_sha256'] for r in pool)).encode()).hexdigest()
            assignment=build_group_assignment(dict(items=items),source_dataset_id='external_'+provider,
                source_manifest_sha256=identity,ratios=ratios,seed=seed)
            native.append(assignment)
            by_id={r['image_sha256']:r for r in pool}
            for item in assignment['items']:assignments[by_id[item['source_item_id']]['group_id']]=item['split']
    for row in qualified:row['split']=assignments[row['group_id']]
    return qualified,rejected,dict(near_links=near,native_assignments=native,
        group_policy='native_connected_SHA_near_image_and_Wasilewski_filename_hints; partial_UC3M_text_not_identity',
        limitations='No exhaustive visual vehicle identity review. Small changes outside near-image thresholds may remain.',
        seed=seed,official_test_groups=len(official_test_groups),protected_groups=sum(bool(v) for v in blocked_groups.values()))


def import_records(records, destination, indexes, *, seed=42, source_metadata=None, progress=None):
    """Publish existing native YOLO/metadata/source-inventory products atomically.

    An interrupted directory has no data.yaml and is never registered as ready.
    Reruns only reuse byte-identical owned outputs. Source or output changes fail
    closed; a different source/configuration requires a new destination.
    """
    import csv,hashlib,json,shutil,time,os
    from collections import defaultdict
    import yaml
    from .source_inventory import file_sha256,build_source_inventory
    from ..dataset_split_assignment import canonical_sha256
    destination=Path(destination).resolve()
    for row in records:
        path=Path(row['image']).resolve()
        if destination==path or destination in path.parents or path.parent==destination:
            raise ReferenceError('OUTPUT_OVERLAPS_SOURCE')
    identity=canonical_sha256(dict(schema=SCHEMA,seed=seed,indexes=indexes,source_metadata=source_metadata,
        records=[{k:r.get(k) for k in ('provider','id','image_sha256','label_sha256','source_split','error')}
                 for r in sorted(records,key=lambda r:(r['provider'],r['id']))]))
    destination.mkdir(parents=True,exist_ok=True)
    receipt=destination/'import_receipt.json'
    if receipt.exists():
        old=json.loads(receipt.read_text('utf-8'))
        if old.get('import_id')!=identity:raise ReferenceError('DESTINATION_HAS_DIFFERENT_IMPORT','Use a new destination; existing data preserved.')
    elif any(destination.iterdir()):raise ReferenceError('DESTINATION_NOT_EMPTY')
    def save(path,value):
        path=Path(path);temporary=path.with_name(path.name+'.tmp')
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),'utf-8');temporary.replace(path)
    def put(path,data):
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if hashlib.sha256(path.read_bytes()).digest()!=hashlib.sha256(data).digest():
                raise ReferenceError('EXISTING_OUTPUT_CHANGED',str(path))
        else:
            temporary=path.with_name(path.name+'.part');temporary.write_bytes(data);temporary.replace(path)
    lock=destination/'.import.lock'
    try:handle=lock.open('x')
    except FileExistsError:raise ReferenceError('IMPORT_ALREADY_RUNNING_OR_INTERRUPTED_LOCK',str(lock)) from None
    handle.write(str(os.getpid()));handle.close();started=time.monotonic();items={};work_started=False
    try:
        # Current hashes, not only file mtimes, qualify a preserved inventory.
        for index,row in enumerate(records):
            if row.get('error'):continue
            for path,key in [(row['image'],'image_sha256'),(row['label'],'label_sha256')]:
                if file_sha256(path)!=row[key]:raise ReferenceError('SOURCE_CHANGED',path)
            if progress and index%100==0:progress('verify_source',index,len(records))
        if receipt.exists() and old.get('status')=='complete':
            for relative,digest in old['outputs'].items():
                if file_sha256(destination/relative)!=digest:raise ReferenceError('COMPLETED_OUTPUT_CHANGED',relative)
            return dict(old,reused_existing=True)
        free=shutil.disk_usage(destination).free
        needed=sum(r.get('image_bytes',0) for r in records if r['provider']=='uc3m')+512*1024**2
        if free<needed:raise ReferenceError('INSUFFICIENT_DISK_SPACE',f'{free} free; {needed} needed')
        save(receipt,dict(schema=SCHEMA,import_id=identity,status='incomplete',seed=seed))
        work_started=True
        qualified,rejected,grouping=qualify_records(records,indexes,seed=seed)
        save(destination/'grouping.json',grouping)
        items=defaultdict(list);policies={};scenes=[];output_hashes={}
        for index,row in enumerate(qualified):
            image_path=Path(row['image']);label_path=Path(row['label'])
            raw=image_path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['image_sha256'] or file_sha256(label_path)!=row['label_sha256']:
                raise ReferenceError('SOURCE_CHANGED_DURING_IMPORT',str(image_path))
            from .resource_monitor import sample_system_memory
            available=sample_system_memory().get('ram_available_mib')
            estimate=(row['size'][0]*row['size'][1]*6+len(raw))/1024**2+64
            if available is not None and available<estimate:
                raise ReferenceError('INSUFFICIENT_MEMORY',f'{available:.0f} MiB available; estimated {estimate:.0f} MiB for one source decode and conversion.')
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or list(image.shape[1::-1])!=row['size']:
                raise ReferenceError('IMAGE_DECODE_CHANGED',str(image_path))
            split=row['split'];provider=row['provider'];h=row['image_sha256']
            provenance=dict(source_image_id='img-sha256-'+h,source_image_sha256=h,source_image_path=str(image_path),
                source_annotation_path=str(label_path),source_annotation_sha256=row['label_sha256'],
                source_provider=provider,source_item_id=row['id'],source_split=row['source_split'],
                dataset_group=row['group_id'],annotation_acceptance='accepted_external_reference',
                human_verified=False,source_orientation='decoded_no_exif_transform',
                semantic_scope='provider_reference_with_automatic_checks_and_selective_visual_inspection')
            outputs=[]
            if row['mt']:
                outputs.append(('UC3M_MT_pose','plate',None,raw,'\n'.join(row['mt'])+'\n',image_path.suffix.lower(),
                                dict(source_geometry=row['scene']['plates'],preparation='original_photo',
                                     reference_scope='external_provider_pose')))
            for prepared in row['mz']:
                plate=prepared['plate'];trace=prepared['geometry'];characters=prepared['characters']
                crop=render_mz(image,trace)
                ok,encoded=cv2.imencode('.png',crop)
                if not ok:raise ReferenceError('CROP_ENCODE_FAILED')
                name=('Wasilewski_MZ_bbox' if provider=='wasilewski' else
                      'UC3M_MZ_partial_visible' if plate['masked_positions'] else 'UC3M_MZ_full_reference')
                outputs.append((name,'char',plate['source_index'],encoded.tobytes(),
                    '\n'.join(c['label'] for c in characters)+'\n','.png',
                    dict(preparation=trace['profile'],geometry=trace,characters=characters,reference_scope=plate['reference_scope'],
                         source_plate=plate,full_text_evaluation='not_applicable' if plate.get('masked_positions') or provider=='wasilewski' else 'provider_reference')))
            for name,target,plate_index,pixels,labels,suffix,extra in outputs:
                stem=provider+'_'+h[:20]+('' if plate_index is None else f'_p{plate_index:03d}')
                root=destination/name;ip=Path('images')/split/(stem+suffix);lp=Path('labels')/split/(stem+'.txt')
                put(root/ip,pixels);put(root/lp,labels.encode('utf-8'))
                sample=dict(pid=stem,image_path=ip.as_posix(),label_path=lp.as_posix(),split=split,
                    dataset_group=row['group_id'],group_id=row['group_id'],crop_identity=stem,
                    provenance=dict(provenance),synthetic=False,source_type='external_original',
                    image_sha256=hashlib.sha256(pixels).hexdigest(),label_sha256=hashlib.sha256(labels.encode()).hexdigest(),**extra)
                items[name].append(sample);policies[name]=target
            scenes.append(dict(provider=provider,source_id=row['id'],sha256=h,group=row['group_id'],
                source_split=row['source_split'],split=split,mt_plates=len(row['mt']),mz_crops=len(row['mz']),
                image_path_mismatch=row['scene'].get('image_path_mismatch',False)))
            del image,raw,outputs
            if index%25==0:
                save(destination/'progress.json',dict(stage='write',processed=index+1,total=len(qualified),elapsed_s=time.monotonic()-started))
                if progress:progress('write',index+1,len(qualified))
        summary=[];distributions=[];pending_yaml=[]
        for name,rows in items.items():
            root=destination/name;target=policies[name];counts=Counter(r['split'] for r in rows)
            class_counts={s:Counter() for s in ('train','val','test')}
            for sample in rows:
                for line in (root/sample['label_path']).read_text('utf-8').splitlines():
                    class_counts[sample['split']][int(line.split()[0])]+=1
            reference=dict(provider='uc3m' if name.startswith('UC3M') else 'wasilewski',
                import_id=identity,source_version='content_hash_inventory',source_metadata=source_metadata or {},
                annotation_acceptance='accepted_external_reference',human_verified=False,
                preparation=dict(Counter(r['preparation'] for r in rows)),counts_by_split=dict(counts),
                class_counts={s:dict(c) for s,c in class_counts.items()},
                reference_scopes=dict(Counter(r['reference_scope'] for r in rows)),
                full_number_metrics='N/A for masked numbers and unverified Wasilewski transcription',
                original_photo_acquisition='not_established',split_policy='official_UC3M_test_preserved; new_validation_from_train; native_group_assignment',
                independence='Exact protected hashes and known groups excluded; unknown related scenes and prior checkpoint ancestry not proven.')
            manifest=dict(schema='alpr.dataset_metadata.v1',dataset_type='char_yolo_detect' if target=='char' else 'plate_yolo_pose',
                dataset_id=name+'_'+identity[:12],display_name=name.replace('_',' '),name=name.replace('_',' '),
                split_enabled=True,split_frozen=True,split_seed=seed,source_kind='external_reference',
                provenance_schema='alpr.external_annotations.v1',provenance_counts={'accepted_external_reference':len(rows)},
                external_reference=reference,items=rows,augmentation_mode='source_only',generated_images=0)
            for split in ('train','val','test'):
                (root/'images'/split).mkdir(parents=True,exist_ok=True);(root/'labels'/split).mkdir(parents=True,exist_ok=True)
                for cid in range(36 if target=='char' else 1):
                    distributions.append(dict(dataset=name,target=target,provider=reference['provider'],split=split,
                        class_id=cid,class_name=ALPHABET[cid] if target=='char' else 'plate',objects=class_counts[split][cid],
                        scenes=len({r['provenance']['source_image_sha256'] for r in rows if r['split']==split}),
                        images=counts[split],synthetic_objects=0))
            save(root/'metadata_manifest.json',manifest)
            cfg=dict(path=str(root),train='images/train',val='images/val',test='images/test',
                     nc=36 if target=='char' else 1,names=list(ALPHABET) if target=='char' else ['plate'])
            if target=='plate':cfg.update(kpt_shape=[4,2],flip_idx=[1,0,3,2])
            pending_yaml.append((root/'data.yaml',yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False).encode('utf-8')))
            # Native inventory also supports the standard images/{split} layout
            # before its YAML entrypoint is published.
            inventory=build_source_inventory(root,role=target,dataset_id=manifest['dataset_id'])
            if inventory['status']!='complete':raise ReferenceError('INCOMPLETE_NATIVE_SOURCE_INVENTORY',name)
            save(root/'training_source_hashes.json',inventory)
            save(root/'external_source_report.json',reference)
            summary.append(dict(dataset=name,path=str(root),target=target,counts={s:counts[s] for s in ('train','val','test')},
                original_photographs=len({r['provenance']['source_image_sha256'] for r in rows}),
                objects=sum(sum(c.values()) for c in class_counts.values()),reference=reference))
        for stem,data in [('IMPORT_SUMMARY',summary),('REJECTED',rejected),('SPLIT_PROVENANCE',scenes),('CLASS_DISTRIBUTION',distributions)]:
            save(destination/(stem+'.json'),data)
            keys=list(dict.fromkeys(k for row in data for k in row))
            with (destination/(stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,keys);writer.writeheader()
                writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in data)
        # No identity change at the end of the read/copy interval.
        for row in records:
            if row.get('error'):continue
            for path,key,stamp in [(row['image'],'image_sha256','image_mtime_ns'),(row['label'],'label_sha256','label_mtime_ns')]:
                if Path(path).stat().st_mtime_ns!=row.get(stamp) and file_sha256(path)!=row[key]:
                    raise ReferenceError('SOURCE_CHANGED_AT_FINALIZATION',path)
        for path,data in pending_yaml:put(path,data)
        for root in (destination/name for name in items):
            for path in root.rglob('*'):
                if path.is_file():output_hashes[path.relative_to(destination).as_posix()]=file_sha256(path)
        result=dict(schema=SCHEMA,import_id=identity,status='complete',seed=seed,datasets=summary,
            source_records=len(records),qualified_photographs=len(qualified),rejections=len(rejected),outputs=output_hashes,
            training_performed=False,operator_visual_acceptance=False,elapsed_seconds=time.monotonic()-started)
        save(receipt,result);return result
    except Exception as exc:
        if work_started:
            for name in items:
                path=destination/name/'data.yaml'
                if path.is_file():path.replace(path.with_name('data.yaml.incomplete'))
        save(destination/'last_failure.json',dict(type=type(exc).__name__,reason=str(exc),elapsed_seconds=time.monotonic()-started))
        raise
    finally:lock.unlink(missing_ok=True)
