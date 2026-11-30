"""Versioned F3 station: predictions are distinct from same-frame measurements.

No model/GT/scoring changes. The fallback uses an operator's one distance
measurement and native four-ArUco geometry, never the PreviewView rectangle.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import io
import json
import math
import os
import uuid
import zipfile

import numpy as np
from PIL import Image
from . import presentation_profile as presentation, final180_markers as markers
from ..gt_pack import _atomic_write_json

SCHEMA = 'alpr.station_geometry.v1'
CAMERA_SPACE = 'camera_bitmap_after_camerax_crop_rotation_before_tv_bbox'
POLICY = dict(id='alpr.station_reference.v1', min_consistent_frames=3,
    stability_max_corner_displacement_px=markers.GEOMETRY_POLICY['max_leave_one_marker_out_px'],
    stability_threshold_source='existing F3 leave-one-marker-out pixel budget',
    reference_perspective_budget='relative depth spread must not exceed the smaller requested margin',
    margin_source='operator setting; default 5 percent each edge, not a measurement')


def utc():return datetime.now(timezone.utc).isoformat()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def seal(value):
    result=deepcopy(value);result.pop('sha256',None);result['sha256']=fingerprint(result);return result


def check_seal(value):
    raw=deepcopy(value);expected=raw.pop('sha256',None)
    if expected!=fingerprint(raw):raise ValueError('Niezgodna suma profilu stanowiska.')
    return value


def positive(value,name):
    if isinstance(value,bool):raise ValueError('Nieprawidłowe '+name)
    result=float(value)
    if not math.isfinite(result) or result<=0:raise ValueError('Podaj dodatnie '+name)
    return result


def matrix(value):
    result=np.asarray(value,dtype=float)
    if result.shape!=(3,3) or not np.isfinite(result).all() or abs(np.linalg.det(result))<1e-12:
        raise ValueError('Nieprawidłowa macierz 3 × 3.')
    return result


def project(points,transform):
    result=markers.project(points,matrix(transform))
    if not np.isfinite(result).all():raise ValueError('Rzut poza skończoną płaszczyzną obrazu.')
    return result


def area(points):
    q=np.asarray(points,dtype=float)
    return abs(float(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1))))/2


def camera_identity(geometry):
    """Exact acquisition space; exclude only transient preview/viewport revisions."""
    required=('camera_id','source_image_width','source_image_height','buffer_width','buffer_height',
        'crop_rect_px','rotation_degrees','zoom_ratio')
    if not isinstance(geometry,dict) or any(k not in geometry for k in required):
        raise ValueError('Brak pełnej rzeczywistej geometrii CameraX.')
    g={k:deepcopy(geometry[k]) for k in required}
    for key in ('source_image_width','source_image_height','buffer_width','buffer_height'):
        if type(g[key]) is not int or g[key]<=0:raise ValueError('Nieprawidłowy raster CameraX.')
    l,t,r,b=map(float,g['crop_rect_px']);bw,bh=g['buffer_width'],g['buffer_height']
    if not (0<=l<r<=bw and 0<=t<b<=bh) or g['rotation_degrees'] not in (0,90,180,270):
        raise ValueError('Nieprawidłowy cropRect lub obrót CameraX.')
    size=[r-l,b-t]
    if g['rotation_degrees'] in (90,270):size.reverse()
    if size!=[g['source_image_width'],g['source_image_height']]:raise ValueError('Raster pełnej klatki nie odpowiada cropRect i obrotowi.')
    positive(g['zoom_ratio'],'powiększenie kamery')
    if not g['camera_id'] or geometry.get('mirrored'):raise ValueError('Niepotwierdzona kamera lub odbicie klatki.')
    g.update(physical_camera_id=geometry.get('physical_camera_id'),
        display_rotation_degrees=geometry.get('display_rotation_degrees'),coordinate_space=CAMERA_SPACE)
    return g


def monitor_identity(monitor):
    return dict(device=monitor.get('display_path',{}).get('device_path') or monitor.get('name'),
        raster=[monitor['w'],monitor['h']],signal=monitor.get('signal_size'),
        dpi_percent=monitor.get('dpi',{}).get('scale_percent'),
        rotation=monitor.get('display_path',{}).get('rotation'),verified=monitor.get('verified') is True)


class StationNotReady(ValueError):
    """A station/configuration problem, independent of the USB transport."""


def bound_profile(value):
    try:
        doc=load(value['path'])
        expected=dict(schema='alpr.station_binding.v1',path=str(Path(value['path']).absolute()),sha256=doc['sha256'],
            station_id=doc['station_id'],revision=doc['revision'],status=doc['status'],presentation_sha256=doc['presentation_profile']['sha256'])
        if expected!=value:raise ValueError('Powiązanie nie odpowiada zapisanej wersji stanowiska.')
        return doc
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise StationNotReady('Stanowisko: '+str(exc)) from exc


def select_monitor(doc,monitors):
    """Restore the sealed device identity, never an index or a primary fallback."""
    expected=doc['tv'].get('monitor') or {};device=expected.get('device','')
    if not device:raise StationNotReady('Profil nie wskazuje telewizora. Wybierz TV w Wyświetlarce i pokaż planszę w widoku „Geometria”. Podgląd kamery pozostaje dostępny.')
    matches=[m for m in monitors if str(monitor_identity(m)['device']).casefold()==device.casefold()]
    if len(matches)!=1:raise StationNotReady('TV zapisany w profilu stanowiska jest niedostępny albo niejednoznaczny. Sprawdź połączenie ekranu; monitor główny nie zostanie użyty.')
    monitor=matches[0];actual=monitor_identity(monitor);actual['device']=device
    if actual!=expected:
        changed=', '.join(k for k in expected if actual.get(k)!=expected[k])
        raise StationNotReady('TV jest podłączony, ale nie odpowiada profilowi stanowiska ('+changed+'). Przywróć zapisaną rozdzielczość, DPI i obrót.')
    # Display identity is independent of camera calibration. Experiment START
    # checks current_status; a stale H must not prevent showing a technical board.
    return monitor


def safe_rectangle(size,margins):
    w,h=[positive(v,'wymiary klatki') for v in size]
    mx,my=map(float,margins)
    if not all(math.isfinite(v) and 0<=v<.5 for v in (mx,my)):raise ValueError('Margines każdej krawędzi: od 0 do mniej niż 50%.')
    return [w*mx,h*my,w*(1-mx),h*(1-my)]


def metric_tv_matrix(tv_mm,board_size=(1920,1080)):
    w,h=[positive(v,'wymiary czynnego obszaru TV [mm]') for v in tv_mm]
    bw,bh=[positive(v,'raster TV') for v in board_size]
    return [[w/bw,0,-w/2],[0,h/bh,-h/2],[0,0,1]]


def _prediction(transform,frame_size,distance_mm,ratio,axis,*,method,focus_mm=None,assumptions=()):
    board=presentation.DEFAULT_BOARD;photo=project(markers.rect_points(board['photo_rect']),transform)
    return dict(status='CALCULATED',method=method,distance_mm=distance_mm,
        distance_cm=None if distance_mm is None else distance_mm/10,distance_ratio=ratio,
        limiting_constraint=axis,H_TV_to_camera_predicted=np.asarray(transform).tolist(),
        photo_quad_camera_predicted=photo.tolist(),photo_area_px2=area(photo),
        photo_frame_fraction=area(photo)/(frame_size[0]*frame_size[1]),
        coordinate_space=CAMERA_SPACE,focus_bound_mm=focus_mm,
        focus_status='BOUND_SUPPLIED_NOT_PHYSICAL_ACCEPTANCE' if focus_mm is not None else 'NOT_VERIFIED',
        assumptions=list(assumptions),uncertainty='NOT_MEASURED',physical_status='NOT_VERIFIED')


def from_intrinsics(K,frame_size,tv_mm,*,margins=(.05,.05),focus_mm=None,distortion=None):
    """K must already describe the actual undistorted analysis bitmap, not sensor/preview.

    Nonzero distortion needs a calibrated projection/pose; it is never silently
    ignored. Real captures without such K use the reference-measurement path.
    """
    k=matrix(K);safe=safe_rectangle(frame_size,margins)
    if (not np.allclose(k[2],[0,0,1]) or abs(k[0,1])+abs(k[1,0])>1e-10
            or k[0,0]<=0 or k[1,1]<=0):raise ValueError('K nie opisuje osi rzeczywistej klatki.')
    if distortion is not None and np.any(np.asarray(distortion,dtype=float)!=0):
        raise ValueError('Dystorsja wymaga skalibrowanej projekcji pozy; nie zastosowano przybliżenia pinhole.')
    tw,th=[positive(v,'wymiary TV') for v in tv_mm];cx,cy=k[0,2],k[1,2]
    dx=2*min(cx-safe[0],safe[2]-cx);dy=2*min(cy-safe[1],safe[3]-cy)
    if min(dx,dy)<=0:raise ValueError('Punkt główny leży poza bezpiecznym obszarem klatki.')
    distances={'szerokość':k[0,0]*tw/dx,'wysokość':k[1,1]*th/dy}
    if focus_mm is not None:distances['ostrość']=positive(focus_mm,'granica ostrzenia [mm]')
    axis=max(distances,key=distances.get);d=distances[axis]
    transform=k@np.diag([1/d,1/d,1])@np.asarray(metric_tv_matrix(tv_mm))
    result=_prediction(transform,frame_size,d,None,axis,method='CALIBRATED_K_FRONTOPARALLEL',focus_mm=focus_mm,
        assumptions=['K_IN_ACTUAL_UNDISTORTED_ANALYSIS_BITMAP','TV_CENTER_ON_OPTICAL_AXIS','FRONTOPARALLEL'])
    result.update(distance_constraints_mm=distances,K=k.tolist(),tv_mm=[tw,th])
    return result


def from_reference(H,frame_size,*,distance_mm=None,margins=(.05,.05),focus_mm=None):
    h=matrix(H);safe=safe_rectangle(frame_size,margins);w,ch=map(float,frame_size)
    tv=markers.rect_points([0,0,1920,1080]);q=project(tv,h)
    depths=np.c_[tv,np.ones(4)]@h[2]
    if min(depths)*max(depths)<=0:raise ValueError('TV przecina horyzont projekcji.')
    perspective=float(np.ptp(depths)/abs(np.mean(depths)))
    budget=min(map(float,margins))
    if perspective>budget+1e-12:raise ValueError('Silna perspektywa: wyrównaj telefon prostopadle do TV. Prosta proporcja odległości nie jest wiarygodna.')
    centre=np.array([w/2,ch/2]);tv_centre=project([[960,540]],h)[0]
    offset=np.abs(tv_centre-centre)/np.array([w,ch])
    if np.any(offset>np.array(margins)+1e-12):
        raise ValueError('Wycentruj TV w pełnej klatce kamery przed pomiarem odniesienia.')
    if any(not (safe[i]<centre[i%2]<safe[i+2]) for i in (0,1)):
        raise ValueError('Brak bezpiecznego obszaru wokół osi kamery.')
    ratios={}
    for axis,name in ((0,'szerokość'),(1,'wysokość')):
        deltas=q[:,axis]-centre[axis]
        ratios[name]=float(max(np.max(deltas)/(safe[axis+2]-centre[axis]),
            -np.min(deltas)/(centre[axis]-safe[axis])))
    axis=max(ratios,key=ratios.get);ratio=ratios[axis]
    if ratio<=0:raise ValueError('Nieprawidłowy rzut TV.')
    d=None if distance_mm is None else positive(distance_mm,'zmierzona odległość odniesienia [mm]')*ratio
    if focus_mm is not None:
        focus_mm=positive(focus_mm,'granica ostrzenia [mm]')
        if d is not None and focus_mm>d:d=focus_mm;ratio=d/distance_mm;axis='ostrość'
    scaling=np.array([[1/ratio,0,centre[0]*(1-1/ratio)],[0,1/ratio,centre[1]*(1-1/ratio)],[0,0,1]])
    result=_prediction(scaling@h,frame_size,d,ratio,axis,method='MEASURED_REFERENCE_RATIO' if distance_mm else 'RELATIVE_ONLY',
        focus_mm=focus_mm,assumptions=['NEAR_FRONTO_PARALLEL','PRINCIPAL_POINT_ASSUMED_FRAME_CENTER',
            'SAME_CAMERA_ZOOM_CROP_ROTATION','NO_DISTANCE_FROM_HOMOGRAPHY_ALONE'])
    result.update(reference_distance_mm=distance_mm,reference_H_TV_to_camera=h.tolist(),
        reference_tv_quad_camera=q.tolist(),relative_depth_spread=perspective,perspective_budget=budget,
        centre_offset_fraction=offset.tolist(),distance_ratios=ratios)
    return result


def choose_configuration(candidates):
    valid=[v for v in candidates if v.get('recommendation',{}).get('status')=='CALCULATED']
    identities={(v['camera']['camera_id'],v['camera'].get('physical_camera_id'),v['camera']['zoom_ratio']) for v in valid}
    if len(identities)>1:raise ValueError('Porównuj orientacje tej samej kamery i tego samego zoomu.')
    return max(valid,key=lambda v:v['recommendation']['photo_area_px2']) if valid else None


def validate_mt_preprocessing(record):
    """Shared Android RectF geometry; also used by the read-only Sorter preview."""
    return presentation.mt_input_transform(record)


def new_profile(project_path,project_id):
    return seal(dict(schema=SCHEMA,station_id='station-'+uuid.uuid4().hex,revision=0,updated_at=utc(),
        project_path=str(Path(project_path).absolute()),project_id=project_id,status='NOT_VERIFIED',
        presentation_profile=presentation.descriptor(),tv=dict(name='LG 32LK450',active_size_mm=[708.4,398.5],
            dimensions_source='NOMINAL_32_IN_16_9_HANDOFF_NOT_PHYSICAL_MEASUREMENT',raster=[1920,1080],
            overscan='NOT_VERIFIED',monitor=None),optimization=dict(margin_fraction=[.05,.05],focus_min_mm=None),
        reference_distance=dict(value_mm=None,reference_point='powierzchnia matrycy TV → środek przedniej powierzchni obiektywu',
            source='OPERATOR_MEASUREMENT_REQUIRED',uncertainty_mm=None),captures=[],selected_capture=None,
        actual_measurement=None,operator_checks={},policy=deepcopy(POLICY),limitations=['Brak aktualnego odbioru A12/TV.']))


def validate_profile(doc):
    check_seal(doc)
    if doc.get('schema')!=SCHEMA or doc.get('presentation_profile')!=presentation.descriptor():
        raise ValueError('Nieobsługiwany profil stanowiska / inny profil prezentacji.')
    metric_tv_matrix(doc['tv']['active_size_mm'],doc['tv']['raster'])
    safe_rectangle([1920,1080],doc['optimization']['margin_fraction'])
    if doc['status'] not in ('NOT_VERIFIED','CALCULATED','AWAITING_VERIFICATION','VERIFIED','STALE'):
        raise ValueError('Nieznany stan stanowiska.')
    if doc['status']=='VERIFIED':
        measured=doc.get('actual_measurement') or {};checks=doc.get('operator_checks') or {}
        if measured.get('direction')!='TV_BOARD_PIXELS_TO_ACTUAL_CAMERA_BITMAP':raise ValueError('Niepotwierdzony kierunek homografii stanowiska.')
        matrix(measured['H_TV_to_camera']);camera=camera_identity(measured['camera'])
        if measured['frame_size']!=[camera['source_image_width'],camera['source_image_height']]:raise ValueError('Niezgodny raster pomiaru stanowiska.')
        if (measured.get('ticket_sha256')!=doc.get('technical_display_sha256') or
                any(checks.get(k) is not True for k in ('overscan_absent','technical_target_sharp','position_unchanged'))):
            raise ValueError('Brak spójnego odbioru fizycznego stanowiska.')
        if not measured.get('source_stamp') or len(measured.get('archive_sha256',''))!=64 or len(measured.get('source_image',{}).get('sha256',''))!=64:
            raise ValueError('Brak pinów źródłowej klatki stanowiska.')
    return doc


def load(path):return validate_profile(json.loads(Path(path).read_bytes()))


def save(path,doc,*,expected_sha=None):
    path=Path(path).absolute();path.parent.mkdir(parents=True,exist_ok=True)
    for part in (path,*path.parents):
        if part.is_symlink() or (part.exists() and (getattr(part.stat(),'st_file_attributes',0)&0x400)):
            raise ValueError('Profil stanowiska nie może prowadzić przez dowiązanie.')
    if path.exists():
        if path.stat().st_nlink!=1:raise ValueError('Profil stanowiska ma twarde dowiązanie.')
        previous=load(path)
        if expected_sha is not None and previous['sha256']!=expected_sha:raise ValueError('Profil zmienił się w innym oknie; wczytaj bieżącą wersję.')
        history=path.parent/'history';history.mkdir(exist_ok=True)
        backup=history/(previous['sha256']+'.json')
        if not backup.exists():_atomic_write_json(backup,previous)
    value=deepcopy(doc);value['revision']=int(value.get('revision',0))+1;value['updated_at']=utc();value=seal(value)
    validate_profile(value);_atomic_write_json(path,value);return value


def binding(path):
    doc=load(path)
    return dict(schema='alpr.station_binding.v1',path=str(Path(path).absolute()),sha256=doc['sha256'],
        station_id=doc['station_id'],revision=doc['revision'],status=doc['status'],
        presentation_sha256=doc['presentation_profile']['sha256'])


def current_status(doc,*,monitor=None,camera=None):
    validate_profile(doc);issues=[]
    if doc['status']!='VERIFIED':issues.append('Stanowisko nie ma aktualnego odbioru fizycznego.')
    measured=doc.get('actual_measurement') or {}
    if not measured:issues.append('Brak zmierzonej geometrii końcowego ustawienia.')
    if monitor is not None and monitor_identity(monitor)!=doc['tv']['monitor']:issues.append('Zmieniono monitor, sygnał, obrót lub DPI.')
    if camera is not None and camera_identity(camera)!=measured.get('camera'):issues.append('Zmieniono kamerę, crop, obrót lub zoom.')
    return dict(status='VERIFIED' if not issues else 'STALE' if doc['status']=='VERIFIED' else doc['status'],ok=not issues,reasons=issues)


def technical_record(manifest,identity,monitor,window_geometry):
    if manifest['layout']!=markers.layout_f3(1920,1080):raise ValueError('Stanowisko wymaga zachowanego F3 1920 × 1080.')
    m=monitor_identity(monitor)
    if not m['verified'] or m['raster']!=[1920,1080] or m['signal']!=[1920,1080] or m['dpi_percent']!=100:
        raise ValueError('Próba stanowiska wymaga sygnału 1920 × 1080 i 100% DPI na wybranym TV.')
    if not window_geometry or window_geometry.get('domain')!='PHYSICAL_PIXELS' or window_geometry.get('canvas_verified') is not True:
        raise ValueError('Brak potwierdzenia rzeczywistego Canvas 1:1.')
    return seal(dict(schema='alpr.station_technical_display.v1',observed_at=utc(),manifest=deepcopy(manifest),
        identity=deepcopy(identity),monitor=m,window_geometry=deepcopy(window_geometry),purpose='TEST_ONLY_NO_RESEARCH_PHOTOS'))


def read_android_capture(path,ticket,*,limit=12):
    """Use the native archive validator and F3 decoder; never score MT/MZ here."""
    from .mobile_package_experiments import read_mobile_report_bundle
    check_seal(ticket);path=Path(path).resolve(strict=True)
    before=path.stat();bundle=read_mobile_report_bundle(path)
    if not bundle.validation.ok:raise ValueError('Archiwum telefonu: '+'; '.join(bundle.validation.errors))
    tv=bundle.tv_bbox_evidence
    if not tv.get('available'):raise ValueError('Brak zachowanych pełnych klatek kamery w tej sesji.')
    descriptor=tv['descriptor'];camera=camera_identity(descriptor['source_geometry'])
    frame_size=[camera['source_image_width'],camera['source_image_height']]
    manifest=deepcopy(ticket['manifest']);manifest.setdefault('exposures',[])
    identity=ticket['identity'];sha=identity['manifest_sha256'];run_id=identity['technical_id']
    context=dict(binding=markers.f3_binding(manifest,sha,run_id),technical_tokens=[identity['token']],observed_tokens=[])
    f6=bundle.f6_evidence or {};photo_roi=(f6.get('photo_roi') or {}).get('photo_roi_camera_xy')
    roi=[photo_roi[k] for k in ('left','top','right','bottom')] if photo_roi else None
    rows=[];examined=0
    with zipfile.ZipFile(path) as archive:
        written=[r for r in tv['rows'] if r.get('source_image',{}).get('status')=='WRITTEN']
        # Scene-only frames cannot prove MT isolation. Do not let their higher
        # capture frequency displace all real MT frames from the bounded sample.
        candidates=[r for r in written if f6.get('frames',{}).get(r['frame_key'],{}).get('mt_invocation_ids')]
        # Every sampled MT input still undergoes the same evidence/geometry checks below.
        indices=sorted(set(np.linspace(0,len(candidates)-1,min(limit,len(candidates)),dtype=int).tolist())) if candidates else []
        for index in indices:
            source=candidates[index];image_ref=source['source_image'];raw=archive.read(image_ref['entry']);examined+=1
            if hashlib.sha256(raw).hexdigest()!=image_ref['sha256']:raise ValueError('Niezgodny SHA pełnej klatki.')
            with Image.open(io.BytesIO(raw)) as original:image=original.convert('RGB')
            row=dict(frame_key=source['frame_key'],source_stamp=deepcopy(source['source_stamp']),
                source_image=deepcopy(image_ref),camera=camera,status='N/A',reason='',frame_size=list(image.size))
            rows.append(row)
            if list(image.size)!=frame_size:row['reason']='ACTUAL_CAMERA_RASTER_CONFLICT';continue
            decoded=markers.geometry(image,manifest['layout'])
            row['geometry']=decoded
            if decoded['status']!='PASS':row['reason']=decoded['reason'];continue
            decoded.update(markers.decode_codes(image,manifest['layout'],decoded))
            proof=markers.qualify_f3(decoded['decoded_tokens'],manifest,sha,run_id,context);row['qr_identity']=proof
            if not proof.get('pair_verified') or proof.get('identity')!='TEST_ONLY':row['reason']='CURRENT_TECHNICAL_PAIR_NOT_PROVEN';continue
            if roi is None:row['reason']='F6_PHOTO_ROI_NOT_RECORDED';continue
            calls=[f6.get('mt_invocations',{}).get(key,{}) for key in f6.get('frames',{}).get(source['frame_key'],{}).get('mt_invocation_ids',[])]
            actual_inputs=[i for c in calls for i in c.get('inputs',[])]
            if (not actual_inputs or any(i.get('status')!='WRITTEN' or i.get('roi_camera_xy')!=roi for i in actual_inputs)):
                row['reason']='F6_ACTUAL_MT_INPUT_NOT_RECORDED';continue
            row['actual_mt_inputs']=deepcopy(actual_inputs)
            exclusion=markers.input_exclusion(decoded,manifest['layout'],roi);row['input_exclusion']=exclusion
            if exclusion['status']!='PASS':row['reason']=exclusion['reason'];continue
            photo_quad=project(markers.rect_points(manifest['layout']['photo_rect']),decoded['matrix_tv_to_camera'])
            if not all(roi[0]<=x<=roi[2] and roi[1]<=y<=roi[3] for x,y in photo_quad):
                row['reason']='PHOTO_FIELD_NOT_CONTAINED_IN_MT_ROI';continue
            row.update(status='PASS',H_TV_to_camera=decoded['matrix_tv_to_camera'],photo_quad_camera=photo_quad.tolist(),
                input_region=roi,H_direction='TV_BOARD_PIXELS_TO_ACTUAL_CAMERA_BITMAP')
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Archiwum zmieniło się podczas odczytu.')
    accepted=[r for r in rows if r['status']=='PASS'];stability=None
    if accepted:
        points=np.asarray([project(markers.rect_points([0,0,1920,1080]),r['H_TV_to_camera']) for r in accepted])
        stability=float(np.max(np.linalg.norm(points-np.median(points,axis=0),axis=2)))
    status='PASS' if (len(accepted)>=POLICY['min_consistent_frames'] and stability<=POLICY['stability_max_corner_displacement_px']) else 'NOT_VERIFIED'
    session=bundle.collection_session
    native_state=session.get('state');dropped=session.get('dropped_sample_count');telemetry=session.get('dropped_telemetry_count')
    recording_status=('NO_GO' if native_state=='PARTIAL' or any(isinstance(v,(int,float)) and v>0 for v in (dropped,telemetry))
        else 'NO_LOSSES_RECORDED' if native_state=='COMPLETED' and dropped==0 and telemetry==0 else 'NOT_VERIFIED')
    recording=dict(status=recording_status,scope='SHORT_TECHNICAL_RECORDING_ONLY_NOT_FINAL500_ACCEPTANCE',
        native_session_state=native_state,dropped_sample_count=dropped,dropped_telemetry_count=telemetry,
        session_id=session.get('session_id'))
    if f6.get('available') is True:
        calls=list(f6.get('mt_invocations',{}).values())
        unfinished=[c for c in calls if c.get('final_population_complete') is not True]
        stopped=sum(f6.get('frames',{}).get(c.get('frame_key'),{}).get('finished',{}).get('details',{}).get('cancel_reason')=='session_stopped' for c in unfinished)
        recording.update(mt_invocation_count=len(calls),mt_final_result_missing_count=len(unfinished),mt_stopped_before_final_result_count=stopped)
    display=getattr(bundle,'f6_display_evidence',{}) or {}
    if display.get('available') is True:
        recording.update(display_pixels_verified=display.get('summary',{}).get('pixel_images_verified'),
            display_pixels_missing=display.get('summary',{}).get('pixel_images_missing_or_invalid'))
    return dict(schema='alpr.station_camera_capture.v1',capture_id=uuid.uuid4().hex,imported_at=utc(),
        status=status,camera=camera,frame_size=frame_size,session_id=bundle.collection_session.get('session_id'),
        archive_path=str(path),archive_sha256=bundle.source_archive_sha256,ticket_sha256=ticket['sha256'],
        technical_display=ticket,device=bundle.report_payload.get('device',{}),frames=rows,examined_frames=examined,
        qualified_frames=len(accepted),stability_max_corner_displacement_px=stability,policy=deepcopy(POLICY),
        source_frames_written=len(written),mt_candidate_frames=len(candidates),
        scene_only_frames_not_sampled=len(written)-len(candidates),
        photo_roi=deepcopy(f6.get('photo_roi') or {}),
        recording_readiness=recording,
        representative=accepted[len(accepted)//2] if accepted else None,
        android_calibration=deepcopy(descriptor.get('calibration_snapshot')),physical_status='NOT_VERIFIED')


def recommend_capture(capture,*,distance_mm=None,margins=(.05,.05),focus_mm=None):
    if capture.get('status')!='PASS':raise ValueError('Brak kilku zgodnych technicznych klatek odniesienia.')
    result=from_reference(capture['representative']['H_TV_to_camera'],capture['frame_size'],distance_mm=distance_mm,margins=margins,focus_mm=focus_mm)
    estimates=[from_reference(r['H_TV_to_camera'],capture['frame_size'],distance_mm=distance_mm,margins=margins,focus_mm=focus_mm)
        for r in capture['frames'] if r['status']=='PASS']
    ratios=[v['distance_ratio'] for v in estimates]
    result['observed_ratio_range']=[min(ratios),max(ratios)]
    result['observed_distance_range_mm']=None if distance_mm is None else [distance_mm*min(ratios),distance_mm*max(ratios)]
    result['range_meaning']='OBSERVED_FRAME_SPREAD_NOT_METRIC_MEASUREMENT_UNCERTAINTY_OR_CONFIDENCE_INTERVAL'
    return result


def confirm_measurement(doc,capture,monitor,*,overscan_checked,focus_checked,position_unchanged,measured_distance_mm=None):
    """Human observations are explicit; geometry and identity still require native proof."""
    value=deepcopy(doc);check_seal(value)
    if capture.get('status')!='PASS':raise ValueError('Brak kilku zgodnych klatek technicznych z pełnymi dowodami F3.')
    if doc.get('technical_display_sha256')!=capture['ticket_sha256']:
        raise ValueError('Klatki pochodzą z innej próby stanowiska; wczytaj aktualny zapis telefonu.')
    if measured_distance_mm is not None:measured_distance_mm=positive(measured_distance_mm,'odległość końcowa [mm]')
    if not all(v is True for v in (overscan_checked,focus_checked,position_unchanged)):
        raise ValueError('Potwierdź brak overscanu, ostrość planszy i niezmienione położenie telefonu.')
    if monitor_identity(monitor)!=capture['technical_display']['monitor']:raise ValueError('Monitor zmienił konfigurację od próby.')
    sample=capture['representative'];q=project(markers.rect_points([0,0,1920,1080]),sample['H_TV_to_camera'])
    safe=safe_rectangle(capture['frame_size'],value['optimization']['margin_fraction'])
    if not all(safe[0]<=x<=safe[2] and safe[1]<=y<=safe[3] for x,y in q):raise ValueError('Cały ekran TV nie mieści się w wymaganym marginesie klatki.')
    value.update(status='VERIFIED',selected_capture=capture['capture_id'],operator_checks=dict(source='OPERATOR_OBSERVATION',
        confirmed_at=utc(),overscan_absent=True,technical_target_sharp=True,position_unchanged=True),
        actual_measurement=dict(kind='MEASURED_SAME_TECHNICAL_FRAME',camera=deepcopy(capture['camera']),
            frame_size=capture['frame_size'],H_TV_to_camera=sample['H_TV_to_camera'],direction=sample['H_direction'],
            source_stamp=sample['source_stamp'],source_image=sample['source_image'],archive_sha256=capture['archive_sha256'],
            session_id=capture['session_id'],ticket_sha256=capture['ticket_sha256'],input_region=sample['input_region'],
            measured_distance_mm=measured_distance_mm,measurement_time=utc(),
            geometry_metrics=sample['geometry'],stability_px=capture['stability_max_corner_displacement_px']))
    value['tv'].update(monitor=monitor_identity(monitor),overscan='OPERATOR_VERIFIED_ABSENT')
    configuration=capture.get('native_roi_configuration')
    if configuration:
        raw=Path(configuration['source_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=configuration['source_sha256']:raise ValueError('Zmieniono zapis konfiguracji ROI sprzed próby.')
        recorded=json.loads(json.loads(raw)['photo_roi_record']);archived=capture.get('photo_roi') or {}
        keys=('schema','coordinate_space','source_width_px','source_height_px','corners_norm','photo_roi_camera_xy')
        if recorded!=configuration['record'] or any(recorded.get(k)!=archived.get(k) for k in keys):raise ValueError('ROI w ustawieniach przed próbą różni się od ROI zapisanej sesji. Nie zatwierdzono pomiaru.')
        # The session rebinds the same coordinates to its current TV context;
        # retain both identities, never substitute one digest for the other.
        value['actual_measurement']['native_roi_sha256']=recorded['digest_sha256']
        value['actual_measurement']['session_roi_sha256']=archived['digest_sha256']
    value['verification_scope']='STATION_GEOMETRY_AND_OPERATOR_OBSERVATION'
    value['recording_readiness']=deepcopy(capture.get('recording_readiness',dict(status='NOT_VERIFIED')))
    value['limitations']=['Kalibracja dotyczy wskazanego ustawienia. Ruch telefonu/TV wymaga nowej próby.',
        'Prognoza stanowiska nie zastępuje H konkretnej klatki przy ocenie końcowej.',
        'Liczba pikseli nie mierzy ostrości ani skuteczności modeli.']
    return seal(value)
