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
