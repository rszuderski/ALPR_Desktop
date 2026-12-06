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


def camera_pose_from_markers(measured,layout,metadata,tv):
    """Metric pose is optional; never promote an assumed focal length or AF range.

    Camera2 intrinsics use pixel centres x+.5 in the pre-correction array.
    ArUco/OpenCV use integer-centred pixels. The native SDK transform maps
    sensor coordinates through crop/scale/rotation to the actual CameraX bitmap.
    """
    import cv2
    unavailable=lambda reason:dict(status='N/A',reason=reason,distance_mm=None,orientation=None,
        method='SOLVEPNP_IPPE_REFINE_LM_ALL_16_CORNERS',reference_distance_used=False)
    try:
        evidence=metadata.get('camera_metrology') or {}
        phot=metadata.get('photometry') or {};capture=phot.get('observed') or {}
        caps=phot.get('camera_calibration') or {}
        timestamp=metadata.get('source_timestamp_nanos')
        if (evidence.get('status')!='MAPPED' or phot.get('status')!='MATCHED_SENSOR_TIMESTAMP'
                or not timestamp or capture.get('sensor_timestamp_ns')!=timestamp
                or evidence.get('source_timestamp_nanos')!=timestamp):
            return unavailable('Brak parametrów sensora i transformacji przypisanych do tej samej klatki.')
        camera=metadata.get('source_geometry') or {}
        if evidence.get('camera_id')!=camera.get('camera_id') or evidence.get('mirrored'):
            return unavailable('Niepotwierdzona tożsamość lub odbicie kamery.')
        if evidence.get('source_size_px')!=[metadata.get('width'),metadata.get('height')]:
            return unavailable('Parametry aparatu dotyczą innego rastra CameraX.')
        for observed,available in (('video_stabilization_mode','video_stabilization_modes'),('optical_stabilization_mode','optical_stabilization_modes')):
            actual=capture.get(observed)
            if actual!=0 and not (actual is None and caps.get(available)==[0]):
                return unavailable('Nie potwierdzono wyłączenia stabilizacji zmieniającej projekcję kamery.')
        values=capture.get('intrinsic_calibration')
        intrinsic_source='Camera2 CaptureResult.LENS_INTRINSIC_CALIBRATION'
        if values is None:
            values=caps.get('intrinsic_calibration');intrinsic_source=caps.get('intrinsic_source','Camera2 CameraCharacteristics.LENS_INTRINSIC_CALIBRATION')
        if values is None or len(values)!=5:return unavailable('Aparat nie udostępnia wiarygodnej macierzy wewnętrznej. Można użyć jednorazowej kalibracji aparatu.')
        fx,fy,cx,cy,skew=map(float,values)
        if not np.isfinite(values).all() or min(fx,fy)<=0:return unavailable('Nieprawidłowe parametry wewnętrzne aparatu.')
        K=np.array([[fx,skew,cx],[0,fy,cy],[0,0,1.]])
        distortion=capture.get('lens_distortion')
        distortion_source='Camera2 CaptureResult.LENS_DISTORTION'
        if distortion is None:distortion=caps.get('lens_distortion');distortion_source=caps.get('distortion_source','Camera2 CameraCharacteristics.LENS_DISTORTION')
        if distortion is None or len(distortion)!=5:return unavailable('Brak potwierdzonych współczynników dystorsji; nie zastąpiono ich zerami.')
        if not np.isfinite(distortion).all():return unavailable('Nieprawidłowe współczynniki dystorsji.')
        active=caps.get('active_array_rect_px');pre=caps.get('pre_correction_active_array_rect_px')
        if active is None or pre is None:return unavailable('Brak aktywnego obszaru sensora.')
        if np.any(np.asarray(distortion)!=0) and capture.get('distortion_correction_mode')!=0 and not caps.get('processed_camerax_model'):
            return unavailable('Nie potwierdzono mapowania korekcji dystorsji do CameraX. Wymagana kalibracja rzeczywistego strumienia.')
        transform=matrix(np.asarray(evidence['sensor_to_bitmap_matrix']).reshape(3,3))
        # K origin is the top-left of preCorrectionActiveArray, while the
        # native sensor transform uses the sensor array coordinates.
        transform=transform@np.array([[1,0,pre[0]],[0,1,pre[1]],[0,0,1.]])
        pixels=np.asarray(measured['marker_corners_camera'],dtype=float).reshape(16,2)
        board=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
        if board.shape!=(16,2) or not np.isfinite(pixels).all():return unavailable('Wymagane są wszystkie 16 narożników czterech znaczników.')
        width,height=[positive(n,'wymiary czynnego ekranu') for n in tv['active_size_mm']]
        metric=(board+.5)*[width/layout['width'],height/layout['height']]-[width/2,height/2]
        objects=np.c_[metric,np.zeros(16)]
        sensor=project(pixels+.5,np.linalg.inv(transform))
        normalized=project(sensor,np.linalg.inv(K))
        # Android [k1,k2,k3,p1,p2] -> OpenCV [k1,k2,p1,p2,k3].
        D=np.asarray(distortion,dtype=float)[[0,1,3,4,2]]
        undistorted=cv2.undistortPoints(normalized.reshape(-1,1,2),np.eye(3),D).reshape(-1,2)
        solutions=cv2.solvePnPGeneric(objects,undistorted,np.eye(3),None,flags=cv2.SOLVEPNP_IPPE)
        candidates=[];qualified=[]
        for rv,tv_vector in zip(solutions[1],solutions[2]):
            initial_r=rv.copy();initial_t=tv_vector.copy()
            rv,tv_vector=cv2.solvePnPRefineLM(objects,undistorted,np.eye(3),None,rv,tv_vector)
            R=cv2.Rodrigues(rv)[0];centre=(-R.T@tv_vector).reshape(3)
            projected=cv2.projectPoints(objects,rv,tv_vector,np.eye(3),D)[0].reshape(-1,2)
            predicted=project(project(projected,K),transform)-.5
            errors=np.linalg.norm(predicted-pixels,axis=1)
            positive_depth=bool(np.all((R@objects.T+tv_vector)[2]>0))
            record=dict(initial_rvec=initial_r.reshape(3).tolist(),initial_tvec_mm=initial_t.reshape(3).tolist(),
                rvec=rv.reshape(3).tolist(),tvec_mm=tv_vector.reshape(3).tolist(),camera_centre_tv_mm=centre.tolist(),
                distance_to_plane_mm=abs(float(centre[2])),rotation_camera_to_tv=R.T.tolist(),
                viewing_angle_to_normal_deg=float(np.degrees(np.arccos(np.clip(abs(R[2,2]),0,1)))),
                reprojection_rms_px=float(np.sqrt(np.mean(errors**2))),reprojection_max_px=float(errors.max()),
                positive_depth=positive_depth,qualified=positive_depth and float(errors.max())<=markers.GEOMETRY_POLICY['max_reprojection_px'])
            candidates.append(record)
            if record['qualified'] and not any(np.linalg.norm(centre-np.asarray(q['camera_centre_tv_mm']))<1e-3
                    and np.linalg.norm(R.T-np.asarray(q['rotation_camera_to_tv']))<1e-6 for q in qualified):qualified.append(record)
        common=dict(method='SOLVEPNP_IPPE_REFINE_LM_ALL_16_CORNERS',point_count=16,candidates=candidates,
            intrinsic_source=intrinsic_source,distortion_source=distortion_source,K_sensor=K.tolist(),
            distortion_android=list(distortion),sensor_to_bitmap_matrix=transform.tolist(),
            tv_active_mm=[width,height],tv_dimensions_source=tv.get('dimensions_source'),
            focus_distance_diopters=capture.get('focus_distance_diopters'),focus_used_for_distance=False,
            reference_distance_used=False,accuracy='Niepewność kalibracji aparatu i pomiaru wymiarów TV nie została wyznaczona.',
            coordinate_convention='TV centre: x right, y down, z normal; camera centre = -R.T @ t; distance = abs(centre.z)')
        if len(qualified)!=1:
            return dict(common,status='N/A',distance_mm=None,orientation=None,
                reason='Niejednoznaczna poza płaszczyzny.' if qualified else 'Błąd odwzorowania parametrów kamery przekracza istniejący próg.',
                possible_distances_mm=[q['distance_to_plane_mm'] for q in qualified])
        best=qualified[0]
        return dict(common,status='ESTIMATED',distance_mm=best['distance_to_plane_mm'],orientation=best['rotation_camera_to_tv'],
            camera_centre_tv_mm=best['camera_centre_tv_mm'],viewing_angle_to_normal_deg=best['viewing_angle_to_normal_deg'],
            reprojection_rms_px=best['reprojection_rms_px'],reprojection_max_px=best['reprojection_max_px'])
    except (ValueError,TypeError,KeyError,IndexError,cv2.error) as exc:
        return unavailable('Nie można potwierdzić metrycznej geometrii: '+str(exc))


def automatic_geometry(frames,layout,profile,*,existing_roi=None):
    """Reuse the existing all-marker solver and acceptance bounds; no GT/inference."""
    if len(frames)<POLICY['min_consistent_frames']:raise StationNotReady('Potrzebne są trzy rzeczywiste klatki pomiarowe.')
    measured=[];identities=set();poses=[]
    for metadata,image in frames:
        key=(metadata.get('connection_id'),metadata.get('frame_id'),metadata.get('source_sequence'))
        if not all(key) or key in identities:raise StationNotReady('Powtórzona lub niepotwierdzona klatka pomiarowa.')
        identities.add(key)
        g=markers.geometry(image,layout)
        if g.get('status')!='PASS':raise StationNotReady('Nie rozpoznano poprawnie czterech znaczników: '+str(g.get('reason')))
        size=[image.width,image.height];source=camera_identity(metadata['source_geometry'])
        if size!=[source['source_image_width'],source['source_image_height']]:raise StationNotReady('Raster klatki nie odpowiada metadanym kamery.')
        if measured and source!=measured[0]['camera']:raise StationNotReady('Kamera, obrót, crop lub zoom zmieniły się podczas pomiaru.')
        h=g['matrix_tv_to_camera'];tv_quad=project(markers.rect_points([0,0,layout['width'],layout['height']]),h)
        safe=safe_rectangle(size,profile['optimization']['margin_fraction'])
        if not all(safe[0]<=x<=safe[2] and safe[1]<=y<=safe[3] for x,y in tv_quad):raise StationNotReady('Cały ekran nie mieści się w wymaganych marginesach kamery.')
        photo_quad=project(markers.rect_points(layout['photo_rect']),h)
        measured.append(dict(camera=source,geometry=g,tv_quad_camera=tv_quad.tolist(),photo_quad_camera=photo_quad.tolist(),
            source_frame_id=metadata['frame_id'],source_timestamp_nanos=metadata['source_timestamp_nanos']))
        poses.append(camera_pose_with_profile(g,layout,metadata,profile['tv'],profile.get('camera_intrinsics')))
    corners=np.asarray([m['geometry']['marker_corners_camera'] for m in measured])
    stability=max(float(np.linalg.norm(a-b,axis=1).max()) for a in corners for b in corners)
    if stability>POLICY['stability_max_corner_displacement_px']:raise StationNotReady('Położenie znaczników zmieniło się podczas pomiaru. Pozostaw telefon i TV nieruchome.')
    photo_points=np.asarray([m['photo_quad_camera'] for m in measured]).reshape(-1,2)
    minimum=np.floor(photo_points.min(axis=0)).astype(int);maximum=np.ceil(photo_points.max(axis=0)).astype(int)
    candidate=[int(minimum[0]),int(minimum[1]),int(maximum[0]),int(maximum[1])]
    def valid(box):
        return (box is not None and len(box)==4 and box[0]<=candidate[0]<candidate[2]<=box[2]
            and box[1]<=candidate[1]<candidate[3]<=box[3]
            and all(markers.input_exclusion(m['geometry'],layout,box)['status']=='PASS' for m in measured))
    applied=list(existing_roi) if valid(existing_roi) else candidate
    if not valid(applied):raise StationNotReady('Znaczniki wchodzą do prostokątnego obszaru analizy; nie zmieniono ustawień telefonu.')
    pose_ok=all(p['status']=='ESTIMATED' for p in poses)
    distance=dict(status='ESTIMATED' if pose_ok else 'N/A',distance_mm=float(np.median([p['distance_mm'] for p in poses])) if pose_ok else None,
        observed_range_mm=[min(p['distance_mm'] for p in poses),max(p['distance_mm'] for p in poses)] if pose_ok else None,
        range_meaning='Rozrzut oszacowań tych klatek, nie dokładność metrologiczna.',frames=poses,
        reason='' if pose_ok else next(p.get('reason','Brak parametrów.') for p in poses if p['status']!='ESTIMATED'))
    return dict(schema='alpr.station_auto_geometry.v1',status='MEASURED',frames=measured,stability_px=stability,
        representative=measured[-1],calculated_roi_camera_xy=candidate,applied_roi_camera_xy=applied,
        roi_selection='REUSED_EXISTING_VERIFIED_BOUNDS' if applied==existing_roi else 'AUTOMATIC_OUTWARD_ROUNDING',
        distance=distance,policy=deepcopy(POLICY),physical_distance_measurement=None)


def camera_pose_with_profile(measured,layout,metadata,tv,calibrated=None):
    if not calibrated:return camera_pose_from_markers(measured,layout,metadata,tv)
    try:
        check_seal(calibrated)
        if calibrated.get('schema')!='alpr.camerax_intrinsics.v1' or calibrated.get('status')!='CALIBRATED_WITH_HELDOUT_VIEWS':raise ValueError('Niepotwierdzony model aparatu.')
        if calibrated['camera']!=camera_identity(metadata['source_geometry']):raise ValueError('Parametry aparatu dotyczą innej kamery, orientacji, rozdzielczości lub zoomu.')
        focus=(metadata.get('photometry') or {}).get('observed',{}).get('focus_distance_diopters')
        if focus is None or focus!=calibrated['focus_distance_diopters']:raise ValueError('Zmieniono ostrość od jednorazowej kalibracji aparatu.')
        K=matrix(calibrated['camera_matrix']);dist=np.asarray(calibrated['distortion_opencv'],dtype=float).reshape(5)
        value=deepcopy(metadata);source=value['source_geometry'];w,h=source['source_image_width'],source['source_image_height']
        value['camera_metrology']=dict(status='MAPPED',source_timestamp_nanos=metadata['source_timestamp_nanos'],camera_id=source['camera_id'],
            source_size_px=[w,h],mirrored=False,sensor_to_bitmap_matrix=[1,0,.5,0,1,.5,0,0,1],
            source='CALIBRATED_CAMERAX_PIXEL_CENTRES; no sensor transform inferred')
        actual=value['photometry']['observed'];actual.pop('intrinsic_calibration',None);actual.pop('lens_distortion',None)
        original_caps=(metadata.get('photometry') or {}).get('camera_calibration') or {}
        value['photometry']['camera_calibration']=dict(intrinsic_calibration=[K[0,0],K[1,1],K[0,2],K[1,2],K[0,1]],
            lens_distortion=dist[[0,1,4,2,3]].tolist(),active_array_rect_px=[0,0,w,h],pre_correction_active_array_rect_px=[0,0,w,h],
            intrinsic_source='ONE_TIME_CAMERAX_CALIBRATION:'+calibrated['sha256'],distortion_source='ONE_TIME_CAMERAX_CALIBRATION:'+calibrated['sha256'],
            processed_camerax_model=True,
            optical_stabilization_modes=original_caps.get('optical_stabilization_modes'),video_stabilization_modes=original_caps.get('video_stabilization_modes'))
        out=camera_pose_from_markers(measured,layout,value,tv)
        out['intrinsic_profile_sha256']=calibrated['sha256'];out['camera_model_domain']='ACTUAL_CAMERAX_PROCESSED_BITMAP'
        if 'K_sensor' in out:out['K_camerax']=out.pop('K_sensor')
        if 'sensor_to_bitmap_matrix' in out:out['intrinsics_to_bitmap_matrix']=out.pop('sensor_to_bitmap_matrix')
        return out
    except (ValueError,TypeError,KeyError) as exc:return dict(status='N/A',reason=str(exc),distance_mm=None,reference_distance_used=False)


def calibrate_camera_intrinsics(frames,layout,tv):
    """Optional one-time calibration using technical views and held-out poses.

    A stack of one plane orientation cannot identify intrinsics. Neither a
    manual distance nor recognition results participate in this calculation.
    """
    import cv2
    if not 8<=len(frames)<=24:raise ValueError('Wybierz od 8 do 24 zapisanych klatek planszy z różnych położeń, przy stałej ostrości.')
    board=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
    width,height=map(float,tv['active_size_mm']);obj=np.c_[(board+.5)*[width/layout['width'],height/layout['height']]-[width/2,height/2],np.zeros(16)].astype(np.float32)
    observations=[];homographies=[];identity=None;focus=None;sources=[]
    for metadata,image in frames:
        if metadata.get('purpose')!='TECHNICAL_PREVIEW_NOT_RESEARCH':raise ValueError('Kalibracja aparatu wymaga osobnych klatek technicznych.')
        phot=metadata.get('photometry') or {};capture=phot.get('observed') or {};caps=phot.get('camera_calibration') or {}
        if phot.get('status')!='MATCHED_SENSOR_TIMESTAMP' or capture.get('sensor_timestamp_ns')!=metadata.get('source_timestamp_nanos'):
            raise ValueError('Brak parametrów aparatu przypisanych do tej samej klatki kalibracyjnej.')
        for observed,available in (('video_stabilization_mode','video_stabilization_modes'),('optical_stabilization_mode','optical_stabilization_modes')):
            if capture.get(observed)!=0 and not (capture.get(observed) is None and caps.get(available)==[0]):
                raise ValueError('Nie potwierdzono wyłączenia stabilizacji w klatkach kalibracyjnych.')
        current=camera_identity(metadata['source_geometry']);f=(metadata.get('photometry') or {}).get('observed',{}).get('focus_distance_diopters')
        if f is None or not math.isfinite(f):raise ValueError('Brak zapisu stałej ostrości aparatu.')
        if identity is None:identity=current;focus=f
        if current!=identity or f!=focus:raise ValueError('Kamera, crop, obrót, zoom lub ostrość różnią się między klatkami.')
        g=markers.geometry(image,layout)
        if g['status']!='PASS':raise ValueError('Nie odczytano wszystkich markerów jednej z klatek.')
        observations.append(np.asarray(g['marker_corners_camera'],np.float32));homographies.append(matrix(g['matrix_tv_to_camera']))
        sources.append({k:metadata.get(k) for k in ('frame_id','png_sha256','source_timestamp_nanos')})
    if len({s['frame_id'] for s in sources})!=len(sources):raise ValueError('Powtórzone klatki kalibracyjne.')
    def v(h,i,j):return [h[0,i]*h[0,j],h[0,i]*h[1,j]+h[1,i]*h[0,j],h[1,i]*h[1,j],h[2,i]*h[0,j]+h[0,i]*h[2,j],h[2,i]*h[1,j]+h[1,i]*h[2,j],h[2,i]*h[2,j]]
    constraints=np.asarray([row for h in homographies[:-2] for row in (v(h,0,1),np.asarray(v(h,0,0))-v(h,1,1))])
    norms=np.linalg.norm(constraints,axis=0);norms[norms==0]=1
    singular=np.linalg.svd(constraints/norms,compute_uv=False)
    if len(singular)<5 or singular[-2]<=singular[0]*1e-6:raise ValueError('Klatki nie zawierają wystarczająco różnych pochyleń planszy. Nie wyznaczono pozornej kalibracji.')
    size=(identity['source_image_width'],identity['source_image_height'])
    rms,K,D,rotations,translations=cv2.calibrateCamera([obj]*(len(frames)-2),observations[:-2],size,None,None)
    D=D.reshape(-1)
    if len(D)!=5 or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise ValueError('Nie uzyskano poprawnych parametrów aparatu.')
    errors=[]
    for points in observations[-2:]:
        ok,rv,tv_pose=cv2.solvePnP(obj,points,K,D,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:raise ValueError('Nie można ocenić niezależnej klatki kontrolnej.')
        predicted=cv2.projectPoints(obj,rv,tv_pose,K,D)[0].reshape(-1,2);errors.append(float(np.linalg.norm(predicted-points,axis=1).max()))
    if max(errors)>markers.GEOMETRY_POLICY['max_reprojection_px']:raise ValueError('Parametry aparatu nie przechodzą kontroli na odłożonych klatkach.')
    return seal(dict(schema='alpr.camerax_intrinsics.v1',status='CALIBRATED_WITH_HELDOUT_VIEWS',camera=identity,
        focus_distance_diopters=focus,camera_matrix=K.tolist(),distortion_opencv=D.tolist(),
        method='OpenCV calibrateCamera; 16 F3 corners per frame; final two views withheld',fit_rms_px=float(rms),
        heldout_max_errors_px=errors,fit_frames=len(frames)-2,heldout_frames=2,source_frames=sources,
        tv=deepcopy(tv),manual_distance_used=False,accuracy='Projection validated on held-out views; metric accuracy still requires independent physical comparison.'))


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
    revalidated=capture.get('native_roi_revalidation')
    if revalidated:
        from .mobile_tv_bbox_evidence import digest as native_digest
        raw=Path(revalidated['source_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=revalidated['source_sha256']:raise ValueError('Zmieniono dowód odczytu automatycznego ROI.')
        current=json.loads(json.loads(raw)['photo_roi_record']);archived=capture.get('photo_roi') or {}
        keys=('schema','coordinate_space','source_width_px','source_height_px','corners_norm','photo_roi_camera_xy')
        if (any(k not in current or k not in archived for k in keys)
                or current.get('digest_sha256')!=native_digest(current)
                or archived.get('digest_sha256')!=native_digest(archived)):
            raise ValueError('Niepotwierdzona integralność zapisanej konfiguracji ROI.')
        if any(current[k]!=archived[k] for k in keys):raise ValueError('Nowe ROI zmienia wejście MT; potrzebna jest nowa próba techniczna.')
        value['actual_measurement']['native_roi_sha256']=current['digest_sha256']
        value['actual_measurement']['session_roi_sha256']=archived['digest_sha256']
        value['actual_measurement']['native_roi_revalidation']=deepcopy(revalidated)
    value['verification_scope']='STATION_GEOMETRY_AND_OPERATOR_OBSERVATION'
    value['recording_readiness']=deepcopy(capture.get('recording_readiness',dict(status='NOT_VERIFIED')))
    value['limitations']=['Kalibracja dotyczy wskazanego ustawienia. Ruch telefonu/TV wymaga nowej próby.',
        'Prognoza stanowiska nie zastępuje H konkretnej klatki przy ocenie końcowej.',
        'Liczba pikseli nie mierzy ostrości ani skuteczności modeli.']
    return seal(value)
