"""Bounded calibration orchestration over the existing USB/native F6 path.

No alternate session writer, geometry solver or scorer. Failed recording still
produces inspectable evidence; it is never relabelled as a complete experiment.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from . import station_geometry as geometry,station_photometry as phot,final180_markers as markers
from .usb_experiment import ExperimentControl
from .usb_phone import PhoneError,PACKAGE

TECHNICAL_SECONDS=12  # Same bounded duration as the existing technical MT trial.


def automatic_geometry_request(result,scene,last_metadata,before_roi):
    import math
    import numpy as np
    layout=scene['manifest']['layout'];representative=result['representative'];size=[last_metadata['width'],last_metadata['height']]
    box=result['applied_roi_camera_xy']
    if result['roi_selection']=='REUSED_EXISTING_VERIFIED_BOUNDS':corners=deepcopy(before_roi['corners_norm'])
    else:
        # Stay inside the requested integer bounds by one representable step;
        # native floor/ceil remains authoritative and is checked in its reply.
        l,t,r,b=box
        x1=math.nextafter(l/size[0],math.inf);y1=math.nextafter(t/size[1],math.inf)
        x2=math.nextafter(r/size[0],-math.inf);y2=math.nextafter(b/size[1],-math.inf)
        corners=[dict(x=x1,y=y1),dict(x=x2,y=y1),dict(x=x2,y=y2),dict(x=x1,y=y2)]
    board=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
    symbols=[[r['rect'][0]-r['quiet'],r['rect'][1]-r['quiet'],r['rect'][2]+r['quiet'],r['rect'][3]+r['quiet']] for r in layout['aruco']]+layout['qr_rects']
    keepout=[geometry.project(markers.rect_points(rect),m['geometry']['matrix_tv_to_camera']).tolist() for m in result['frames'] for rect in symbols]
    measurement=dict(schema='alpr.station_auto_geometry_request.v1',frame_count=len(result['frames']),stability_px=result['stability_px'],board_size=[layout['width'],layout['height']],
        H_TV_to_camera=representative['geometry']['matrix_tv_to_camera'],marker_board_xy=board.tolist(),
        marker_camera_xy=representative['geometry']['marker_corners_camera'],tv_corners_camera=representative['tv_quad_camera'],
        all_photo_quads_camera=[m['photo_quad_camera'] for m in result['frames']],roi_camera_xy=box,roi_corners_norm=corners,
        keepout_camera=keepout,policy=deepcopy(markers.GEOMETRY_POLICY))
    return dict(command_id=__import__('uuid').uuid4().hex,measurement=measurement,
        source_frame={k:last_metadata[k] for k in ('frame_id','request_scene_id','png_sha256','rgb_sha256')})


def automatic_geometry(preview,scene,profile,directory,*,progress=lambda _:None,cancel=None):
    """Three native full frames -> existing 16-corner solver -> native approval.

    This does not start MT. Its result tells the caller whether recorded MT
    evidence can be reused or a genuinely necessary technical trial remains.
    """
    import numpy as np
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    channel=preview.channel;epoch=preview.connection_epoch
    before=phot.camera_command(channel,'status');write(directory/'camera_before.json',before)
    if before.get('automatic_geometry_protocol')!='alpr.native_auto_geometry.v1':
        raise PhoneError('Telefon wymaga aktualizacji obsługującej automatyczne ustawienie geometrii.')
    existing=json.loads(before.get('photo_roi_record') or '{}');b=existing.get('photo_roi_camera_xy')
    existing_box=[b[k] for k in ('left','top','right','bottom')] if b else None
    frames=[];measurements=[]
    for i in range(geometry.POLICY['min_consistent_frames']):
        if cancel is not None and cancel.is_set():raise PhoneError('Pomiar anulowano przed zmianą ustawień telefonu.')
        preview.require_connection(epoch);progress(f'Pobieram klatkę pomiarową {i+1}/3…')
        metadata,png,image=phot.request_frame(channel,scene,metrology=True)
        measured=phot.measure(image,metadata,scene)
        phot.save_measurement(directory/f'frame_{i+1}',image,png,metadata,measured)
        if measured.get('status')!='MEASURED' or not measured.get('qr',{}).get('pair_verified'):
            raise PhoneError('Nie rozpoznano bieżącej planszy i jej kodów. Odsłoń ekran TV i ponów pomiar.')
        if measured.get('chart_content',{}).get('status')!='PASS':raise PhoneError('Menu lub inny obraz zasłania planszę. Zamknij menu TV przed kalibracją.')
        frames.append((metadata,image));measurements.append(measured)
    result=geometry.automatic_geometry(frames,scene['manifest']['layout'],profile,existing_roi=existing_box)
    request=automatic_geometry_request(result,scene,frames[-1][0],existing)
    write(directory/'calculation.json',result);write(directory/'native_request.json',request)
    if cancel is not None and cancel.is_set():raise PhoneError('Pomiar anulowano przed zmianą ustawień telefonu.')
    preview.require_connection(epoch);progress('Ustawiam narożniki i obszar analizy przez aplikację telefonu…')
    channel.pause_images()
    try:
        deadline=time.monotonic()+6
        while True:
            try:receipt=channel.request_json('/v1/camera/geometry',request,timeout=3);break
            except PhoneError as exc:
                if 'NO_FRESH_CAMERA_FRAME' not in str(exc) or time.monotonic()>=deadline:raise
                time.sleep(.15)
        write(directory/'native_receipt.json',receipt)
        if receipt.get('applied') is not True or receipt.get('command_id')!=request['command_id']:raise PhoneError('Telefon nie potwierdził zastosowania obszaru analizy.')
        after=phot.camera_command(channel,'status',confirm=True,require_calibration_ready=True);write(directory/'camera_after.json',after)
        applied=json.loads(after.get('photo_roi_record') or '{}');tv=json.loads(after.get('tv_calibration_record') or '{}')
        if (applied.get('digest_sha256')!=receipt.get('photo_roi',{}).get('digest_sha256')
                or tv.get('digest_sha256')!=receipt.get('tv_calibration',{}).get('digest_sha256')):
            raise PhoneError('Odczyt ustawień telefonu nie odpowiada potwierdzeniu zapisu.')
        actual=[applied['photo_roi_camera_xy'][k] for k in ('left','top','right','bottom')]
        if actual!=result['applied_roi_camera_xy']:raise PhoneError('Telefon zastosował inny prostokąt analizy niż obliczony.')
        if not phot.baseline_camera_matches(before,after):raise PhoneError('Podczas ustawiania geometrii zmienił się aparat lub ostrość. Zachowano dowody; kalibracja wymaga ponownego sprawdzenia.')
    finally:channel.resume_images()
    selected=next((c for c in profile['captures'] if c['capture_id']==profile.get('selected_capture')),None)
    reusable=bool(selected and selected.get('status')=='PASS' and selected.get('representative',{}).get('input_region')==result['applied_roi_camera_xy']
        and geometry.camera_identity(selected['camera'])==geometry.camera_identity(result['representative']['camera']))
    board=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(scene['manifest']['layout']['aruco'],key=lambda a:a['id'])])
    if reusable:
        h=selected['representative']['H_TV_to_camera'];predicted=geometry.project(board,h)
        reusable=all(float(np.linalg.norm(predicted-np.asarray(m['geometry']['marker_corners_camera']),axis=1).max())<=markers.GEOMETRY_POLICY['max_reprojection_px'] for m in result['frames'])
    if reusable:
        archive=Path(selected['archive_path'])
        with archive.open('rb') as stream:actual_archive=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual_archive!=selected['archive_sha256']:raise PhoneError('Zmieniono archiwum wcześniejszej próby MT. Nie użyto go ponownie.')
    result.update(directory=str(directory),native_receipt=receipt,native_roi=applied,requires_new_mt=not reusable,
        reused_mt_session_id=selected['session_id'] if reusable else None,
        scope='AUTOMATIC_2D_AND_OPTIONAL_METRIC_POSE; OPERATOR_IMAGE_ACCEPTANCE_SEPARATE')
    write(directory/'result.json',result)
    return result


def write(path,value):
    from ..gt_pack import _atomic_write_json
    _atomic_write_json(Path(path),value)


def bind_roi_configuration(capture,directory):
    path=Path(directory)/'camera_before_mt.json'
    if path.exists():
        raw=path.read_bytes();record=json.loads(raw).get('photo_roi_record')
        if record:capture['native_roi_configuration']=dict(record=json.loads(record),source_path=str(path),source_sha256=hashlib.sha256(raw).hexdigest())
    return capture


def verify_technical_configuration(channel):
    raw=channel.adb.run('-s',channel.serial,'shell','run-as',PACKAGE,'cat','shared_prefs/alpr_ui.xml')
    prefs={e.attrib['name']:e.text or e.attrib.get('value') for e in ET.fromstring(raw)}
    if (prefs.get('experiment_mode_enabled')!='true' or not prefs.get('experiment_series_id','').startswith('TEST_ONLY_')
            or prefs.get('experiment_notes')!='CALIBRATION_BOARD_ONLY_NO_RESEARCH_PHOTOS'):
        raise PhoneError('Telefon nie ma konfiguracji próby technicznej stanowiska. W ustawieniach badań wybierz techniczną serię kalibracji; nie uruchomiono sesji ani nie zmieniono modeli.')
    return {k:v for k,v in prefs.items() if k.startswith('experiment_') or k in ('analysis_timer_enabled','last_experiment_timer_seconds')}


def spatial_precheck(scene,measurement,camera,profile):
    """Use current measured marker geometry, not an obsolete frozen H."""
    if measurement.get('status')!='MEASURED' or not measurement.get('qr',{}).get('pair_verified'):
        raise PhoneError('Nie rozpoznano bieżącej planszy. Odsłoń TV i odśwież CameraX przed pomiarem MT.')
    if measurement.get('chart_content',{}).get('status')!='PASS':
        raise PhoneError('Pola planszy są zasłonięte lub nierozpoznane. Zamknij menu TV i odśwież podgląd.')
    if camera.get('photo_roi_enabled') is not True or not camera.get('photo_roi_record'):
        raise PhoneError('Telefon nie udostępnia aktywnego obszaru fotografii dla MT. Ustaw ROI w kalibracji Androida przed próbą.')
    roi=json.loads(camera['photo_roi_record']);box=roi['photo_roi_camera_xy'];box=[box[k] for k in ('left','top','right','bottom')]
    source=measurement['source_geometry'];size=[source['source_image_width'],source['source_image_height']]
    if [roi.get('source_width_px'),roi.get('source_height_px')]!=size:raise PhoneError('ROI telefonu pochodzi z innej rozdzielczości CameraX. Przelicz ROI przed próbą.')
    h=measurement['geometry']['matrix_tv_to_camera'];layout=scene['manifest']['layout']
    photo=geometry.project(markers.rect_points(layout['photo_rect']),h)
    if not all(box[0]<=x<=box[2] and box[1]<=y<=box[3] for x,y in photo):raise PhoneError('Pole fotografii wychodzi poza ROI telefonu. Dopasuj ROI do aktualnej planszy; nie uruchomiono próbnej sesji.')
    if markers.input_exclusion(measurement['geometry'],layout,box)['status']!='PASS':raise PhoneError('Znaczniki planszy wchodzą do ROI modelu MT. Popraw ROI przed próbą.')
    tv=geometry.project(markers.rect_points([0,0,1920,1080]),h);safe=geometry.safe_rectangle(size,profile['optimization']['margin_fraction'])
    if not all(safe[0]<=x<=safe[2] and safe[1]<=y<=safe[3] for x,y in tv):raise PhoneError('Cała plansza nie mieści się w wymaganych marginesach kamery. Sprawdź kadr przed próbą.')
    return dict(roi=roi,photo_quad_camera=photo.tolist(),camera=geometry.camera_identity(source),purpose='PRECHECK_ONLY_NATIVE_MT_STILL_REQUIRED')


def pull_native_session(channel,session_id,directory):
    """Copy the native finalized archive, with SHA checked on both ends."""
    if not re.fullmatch(r'exp-[0-9]+-[A-Za-z0-9]+',str(session_id)):raise PhoneError('Nie potwierdzono identyfikatora nowej sesji telefonu. Nie pobrano innego archiwum.')
    directory=Path(directory);base=f'files/research/sessions/{session_id}/';adb=channel.adb
    metadata=json.loads(adb.run('-s',channel.serial,'shell','run-as',PACKAGE,'cat',base+'session.json',timeout=20))
    if metadata.get('session_id')!=session_id or metadata.get('state') not in ('COMPLETED','PARTIAL'):
        raise PhoneError('Telefon nie zakończył zapisu wskazanej sesji. Pobieranie pozostaje wstrzymane; nie uruchamiaj kolejnej próby.')
    source=base+f'final/{session_id}.alprsession'
    remote=lambda:adb.run('-s',channel.serial,'shell','run-as',PACKAGE,'sha256sum',source,timeout=30).split()[0]
    expected=remote()
    if not re.fullmatch('[a-f0-9]{64}',expected):raise PhoneError('Telefon nie podał poprawnej sumy archiwum sesji.')
    target=directory/(session_id+'.alprsession')
    def digest(path):
        with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    if target.exists():
        if digest(target)!=expected:raise PhoneError('Zachowana kopia sesji ma inną sumę kontrolną. Nie nadpisano jej.')
    else:
        part=directory/(session_id+'.alprsession.part')
        if part.exists():part=directory/(session_id+'.'+str(time.time_ns())+'.part')
        with part.open('xb') as stream:
            result=subprocess.run([adb.path,'-s',channel.serial,'exec-out','run-as',PACKAGE,'cat',source],
                stdout=stream,stderr=subprocess.PIPE,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if result.returncode or digest(part)!=expected or remote()!=expected:
            raise PhoneError('Nie potwierdzono pełnego transferu sesji z telefonu. Zachowano fragment pobrania; ponów pobranie tej samej sesji, bez nowej próby.')
        part.rename(target)
    write(directory/'archive_transfer.json',dict(session_id=session_id,archive_path=str(target),sha256=expected,
        size=target.stat().st_size,native_session_state=metadata['state'],transfer='ADB_EXEC_OUT_NATIVE_FINAL_ARCHIVE'))
    return target


def resume_camera(preview,before,meter_request):
    native=ExperimentControl(preview,'TEST_ONLY_GEOMETRY_RESUME').command('preflight').get('native',{})
    if any(native.get(k) for k in ('running','pending_start','finalizing')):raise PhoneError('Telefon nadal analizuje lub zapisuje sesję; podgląd pozostaje wstrzymany.')
    preview.channel.resume_images()
    if not before:return
    current=phot.camera_command(preview.channel,'status')
    if phot.baseline_camera_matches(before,current):return
    requested=(before.get('photometry') or {}).get('requested') or {}
    if requested!=(current.get('photometry') or {}).get('requested'):
        phot.camera_command(preview.channel,'apply',settings=requested)
    focus=before.get('camera_observation',{}).get('focus') or {}
    if focus.get('status')=='HELD':
        if not meter_request or focus.get('point_source_xy')!=[meter_request.get('x'),meter_request.get('y')]:
            raise PhoneError('Nie zachowano wcześniejszego punktu utrzymania ostrości. Ustaw AF w „Obraz i optyka” przed kolejnym pomiarem.')
        phot.camera_command(preview.channel,'meter',**meter_request)
    current=phot.camera_command(preview.channel,'status',confirm=True)
    if not phot.baseline_camera_matches(before,current):raise PhoneError('Nie potwierdzono przywrócenia aparatu po próbie MT. Sprawdź ustawienia w „Obraz i optyka”.')


def run_trial(preview,scene,ticket,directory,profile,*,progress=lambda _:None,cancel=None,control_ready=lambda _:None,meter_request=None,on_start_intent=lambda:None):
    """One explicit invocation, one native START. Export partial trials too."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    write(directory/'technical_display.json',ticket)
    control=ExperimentControl(preview,'TEST_ONLY_GEOMETRY_'+scene['run_id'][:24],record=lambda e:record(e))
    events=[];control_ready(control)
    def record(event):
        events.append(event);write(directory/'control_events.json',events)
        if event.get('action')=='start' and event.get('status')=='INTENT':on_start_intent()
    stop_attempted=False;terminal=None;failure=None;camera=None;result=None
    try:
        progress('Sprawdzam konfigurację telefonu i bieżącą planszę; sesja jeszcze nie została uruchomiona.')
        write(directory/'technical_configuration.json',verify_technical_configuration(preview.channel))
        camera=phot.camera_command(preview.channel,'status',confirm=True)
        write(directory/'camera_before_mt.json',camera)
        meta,png,image=phot.request_frame(preview.channel,scene);measurement=phot.measure(image,meta,scene)
        phot.save_measurement(directory/'preflight',image,png,meta,measurement)
        checked=spatial_precheck(scene,measurement,camera,profile);write(directory/'spatial_precheck.json',checked)
        control.expected_camera=checked['camera']
        if cancel is not None and cancel.is_set():raise PhoneError('Anulowano pomiar przed START.')
        progress('Uruchamiam krótką próbę MT. Podgląd obrazu jest na czas analizy wstrzymany.')
        control.start(TECHNICAL_SECONDS,technical_ticket=ticket)
        deadline=control.clock()+TECHNICAL_SECONDS
        while control.clock()<deadline:
            if cancel is not None and cancel.is_set():control.request_stop(failure=True);break
            control.monitor();control.wait(.5)
        progress('Zatrzymuję analizę i czekam na zapis sesji telefonu…')
        stop_attempted=True
        try:terminal=control.stop()
        except PhoneError as exc:
            failure=str(exc);terminal=control.command('status')
        write(directory/'terminal.json',terminal)
        native=terminal.get('native',{})
        if any(native.get(k) for k in ('running','pending_start','finalizing')) or not native.get('finalized'):
            raise PhoneError('Nie potwierdzono finalizacji sesji telefonu. Nie uruchamiaj kolejnej próby; sprawdź zapis tej sesji.')
        progress('Pobieram tę samą sesję i sprawdzam SHA archiwum…')
        archive=pull_native_session(preview.channel,control.native_id,directory)
        progress('Obliczam H z zapisanych klatek i sprawdzam rzeczywiste wejścia MT oraz ROI…')
        capture=bind_roi_configuration(geometry.read_android_capture(archive,ticket),directory)
        if capture['session_id']!=control.native_id:raise PhoneError('Pobrane archiwum wskazuje inną sesję niż potwierdzenie telefonu.')
        write(directory/'capture.json',capture)
        result=dict(capture=capture,ticket=ticket,directory=str(directory),terminal=terminal,recording_error=failure)
        return result
    except Exception as exc:
        write(directory/'error.json',dict(error=str(exc),session_id=control.native_id,start_sent=control.started))
        raise
    finally:
        if control.started and not stop_attempted:
            control.request_stop(failure=True)
            try:write(directory/'cleanup_stop.json',control.stop())
            except Exception as exc:write(directory/'cleanup_error.json',dict(error=str(exc),session_id=control.native_id))
        try:resume_camera(preview,camera,meter_request);write(directory/'preview_resume.json',dict(resumed=True))
        except Exception as exc:
            write(directory/'preview_resume.json',dict(resumed=False,error=str(exc)))
            if result is not None:result['preview_resume_error']=str(exc)
        control_ready(None)


def recover_trial(preview,directory,*,progress=lambda _:None):
    """Retry transfer/import of an existing trial instead of another START."""
    directory=Path(directory);ticket=json.loads((directory/'technical_display.json').read_bytes());geometry.check_seal(ticket)
    terminal_path=directory/'terminal.json';terminal=None
    if terminal_path.exists():terminal=json.loads(terminal_path.read_bytes())
    else:
        events=json.loads((directory/'control_events.json').read_bytes()) if (directory/'control_events.json').exists() else []
        terminal=next((e['response'] for e in reversed(events) if e.get('action')!='preflight' and e.get('response',{}).get('native',{}).get('finalized')),None)
    if terminal is None:raise PhoneError('Poprzednia próba nie ma potwierdzenia zakończenia. Sprawdź jej sesję w telefonie i użyj importu archiwum; nie uruchomiono drugiej próby.')
    sid=terminal.get('native_session_id')
    progress('Ponawiam pobranie istniejącej sesji — bez kolejnego START.')
    archive=pull_native_session(preview.channel,sid,directory);capture=bind_roi_configuration(geometry.read_android_capture(archive,ticket),directory)
    write(directory/'capture.json',capture)
    return dict(capture=capture,ticket=ticket,directory=str(directory),terminal=terminal,recording_error=terminal.get('failure') or None)
