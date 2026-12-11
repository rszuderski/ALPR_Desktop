"""Transient, latest-only USB preview. Uses the native F3 renderer and qualifier.

No dataset, experiment journal, model, GT or calibration is written here.
The Android frame remains full-sized; QR crops exist only inside the decoder.
"""
from copy import deepcopy
import hashlib
import io
import threading
import time
import uuid

import numpy as np
from PIL import Image

from . import final180_markers as markers, final180_reference as reference
from . import station_geometry as station
from .usb_phone import Adb, PhoneChannel, PhoneError
from .usb_indicator import fields as indicator_fields

MAX_SOURCE_BYTES=64*1024*1024
# Technical preview only: let the painted TV frame reach CameraX. A12 measurements
# showed an otherwise stale first capture costing another lossless PNG transfer.
# QR/SHA and all station acceptance thresholds remain authoritative.
PREVIEW_SETTLE_SECONDS=.2


def preview_profile(binding):
    if not binding:return None
    # Raw previews use the current profile, without promoting a pending revision.
    profile=station.load(binding['path'])
    if profile['station_id']!=binding['station_id']:raise station.StationNotReady('Plik dotyczy innego stanowiska.')
    return profile


def technical_scene(raw, binding, nonce=None, *, calibration=False, profile=None):
    if not raw or len(raw)>MAX_SOURCE_BYTES:raise PhoneError('Fotografia przekracza limit podglądu 64 MiB.')
    try:
        if profile is not None:
            if not calibration:raise ValueError('Profil roboczy służy tylko podglądowi kalibracji.')
            profile=station.validate_profile(deepcopy(profile))
        else:profile=station.load(binding['path'])
    except (ValueError,OSError,KeyError,TypeError) as exc:raise station.StationNotReady('Stanowisko: '+str(exc)) from exc
    if binding is not None and (profile['sha256']!=binding['sha256'] or profile['station_id']!=binding['station_id']):
        raise station.StationNotReady('Zmieniono profil stanowiska. Otwórz projekt z aktualnym powiązaniem.')
    if not calibration and profile['status']!='VERIFIED':raise station.StationNotReady('Podgląd fotografii wymaga aktualnej geometrii. Otwórz „Ustaw stanowisko → Obraz i optyka”, aby użyć podglądu technicznego.')
    capture=next((c for c in profile['captures'] if c['capture_id']==profile['selected_capture']),None)
    # Calibration must be observable before its first acceptance. Reuse F3;
    # never fabricate a camera transform or mark the station as accepted.
    layout=capture['technical_display']['manifest']['layout'] if capture else markers.layout_f3(1920,1080)
    if capture is None and not calibration:raise station.StationNotReady('Brak zapisu kalibracji. Wczytaj sesję w widoku „Geometria”.')
    manifest=dict(layout=deepcopy(layout),exposures=[])
    if manifest['layout']['layout_version']!=markers.F3_LAYOUT:raise PhoneError('Profil nie zawiera geometrii F3.')
    source_sha=hashlib.sha256(raw).hexdigest();run_id=nonce or uuid.uuid4().hex
    digest=reference.fingerprint(dict(purpose='USB_TECHNICAL_PREVIEW',source_sha256=source_sha,
        station_sha256=profile['sha256'],nonce=run_id))
    tokens=markers.payload(manifest,digest,run_id,'TEST_ONLY','T',test_only=True)
    with Image.open(io.BytesIO(raw)) as original:
        board,placement=markers.render(original,manifest['layout'],tokens)
    return dict(profile=profile,manifest=manifest,manifest_sha=digest,run_id=run_id,tokens=tokens,
        board=board,placement=placement,source_sha256=source_sha,
        context=dict(binding=markers.f3_binding(manifest,digest,run_id),technical_tokens=[tokens],observed_tokens=[]))


def presentation_scene(raw,layout,nonce=None,*,binding=None):
    """Existing F3 renderer/QR contract, without claiming a calibrated station.

    The native transport requires a context id/digest even without a station.
    In that case the digest identifies this real display layout, not a fictional
    calibration. The explicit scope survives in the preview receipt.
    """
    source_sha=hashlib.sha256(raw).hexdigest();run_id=nonce or uuid.uuid4().hex
    manifest=dict(layout=deepcopy(layout),exposures=[])
    profile=None
    if binding:
        try:profile=preview_profile(binding)
        except (ValueError,OSError,KeyError):pass
    context=dict(schema='alpr.display_preview_context.v1',layout=manifest['layout'],calibration='NOT_REQUIRED_FOR_RAW_PREVIEW')
    request_context=(dict(station_id=profile['station_id'],station_sha256=profile['sha256']) if profile else
        dict(station_id='UNREGISTERED_DISPLAY',station_sha256=reference.fingerprint(context)))
    digest=reference.fingerprint(dict(purpose='USB_PHOTOGRAPH_PREVIEW',source_sha256=source_sha,
        display_context=request_context,nonce=run_id))
    tokens=markers.payload(manifest,digest,run_id,'TEST_ONLY','T',test_only=True)
    with Image.open(io.BytesIO(raw)) as original:board,placement=markers.render(original,manifest['layout'],tokens)
    return dict(profile=profile,manifest=manifest,manifest_sha=digest,run_id=run_id,tokens=tokens,
        board=board,placement=placement,source_sha256=source_sha,request_context=request_context,
        scope='UNQUALIFIED_PHOTOGRAPH_PREVIEW',
        context=dict(binding=markers.f3_binding(manifest,digest,run_id),technical_tokens=[tokens],observed_tokens=[]))


def qualify_frame(image,metadata,scene,serial):
    profile=scene.get('profile') or {};actual=profile.get('actual_measurement') or {}
    ordinary=scene.get('scope') in ('UNQUALIFIED_PHOTOGRAPH_PREVIEW','ORDINARY_SHOW_PREVIEW')
    # Compare the canonical camera representation, not the rendered PreviewView.
    current=station.camera_identity(metadata['source_geometry'])
    matching_camera=bool(actual.get('camera')) and current==station.camera_identity(actual['camera'])
    if not matching_camera and not ordinary:
        raise station.StationNotReady('Niezgodna kalibracja: zmieniła się kamera, rozdzielczość, obrót, crop lub zoom. Profil pozostaje bez zmian.')
    expected_serial=(profile.get('device_identity') or {}).get('adb_serial')
    if expected_serial and serial!=expected_serial and not ordinary:raise station.StationNotReady('Niezgodny telefon w profilu stanowiska.')
    layout=scene['manifest']['layout'];started=time.perf_counter()
    geometry=markers.geometry(image,layout)
    if geometry['status']!='PASS':return dict(ok=False,reason=geometry['reason'],qr_ms=(time.perf_counter()-started)*1000)
    # Same existing geometry tolerance; never change H or the saved acceptance.
    corners=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
    predicted=markers.project(corners,np.asarray(actual['H_TV_to_camera'])) if matching_camera and actual.get('H_TV_to_camera') else None
    residual=float(np.linalg.norm(predicted-np.asarray(geometry['marker_corners_camera']),axis=1).max()) if predicted is not None else None
    station_verified=(residual<=markers.GEOMETRY_POLICY['max_reprojection_px']) if residual is not None else None
    if ordinary and profile.get('status')!='VERIFIED':station_verified=False if profile else None
    station_reason='' if station_verified else ('Kalibracja wymaga sprawdzenia; podgląd fotografii jest dostępny.' if residual is not None else 'Brak kalibracji dla tej kamery; podgląd fotografii jest dostępny.')
    decoded=markers.decode_codes(image,layout,geometry)
    tokens=decoded['decoded_tokens']
    proof=markers.qualify_f3(tokens,scene['manifest'],scene['manifest_sha'],scene['run_id'],scene['context'])
    expected=scene.get('exposure_id','TEST_ONLY')
    ok=bool(proof.get('pair_verified') and proof.get('identity')==expected and tokens==scene['tokens'])
    if scene.get('scope')=='ORDINARY_SHOW_PREVIEW':ok=ok and proof.get('status')=='PASS' and proof.get('phase')=='P'
    return dict(ok=ok,reason='' if ok else proof.get('reason','QR_NIEZGODNE'),
        station_verified=station_verified,station_reason=station_reason,
        decoded_tokens=tokens,qualification=proof,geometry=geometry,profile_residual_max_px=residual,
        qr_ms=(time.perf_counter()-started)*1000)


def presented_scene(manifest,manifest_sha,run_id,index,placement,*,binding=None):
    """Identity of an already committed TV exposure; never render or delay the show."""
    exposure=manifest['exposures'][index]
    expected=dict(manifest_sha256=manifest_sha,run_id=run_id,exposure_id=exposure['exposure_id'],photo_sha256=exposure['photo_sha256'])
    if placement.get('binding')!=expected:raise PhoneError('Nie potwierdzono tożsamości fotografii wyświetlonej na TV.')
    tokens=markers.payload(manifest,manifest_sha,run_id,exposure['exposure_id'],'P')
    if placement.get('display_token')!=tokens or manifest['layout'].get('layout_version')!=markers.F3_LAYOUT:
        raise PhoneError('Podgląd pokazu wymaga istniejącej planszy F3 z potwierdzoną parą kodów.')
    profile=None
    if binding:
        try:profile=preview_profile(binding)
        except (ValueError,OSError,KeyError):pass
    request_context=(dict(station_id=profile['station_id'],station_sha256=profile['sha256']) if profile else
        dict(station_id='UNREGISTERED_DISPLAY',station_sha256=reference.fingerprint(manifest['layout'])))
    return dict(scope='ORDINARY_SHOW_PREVIEW',profile=profile,manifest=manifest,manifest_sha=manifest_sha,run_id=run_id,
        scene_id=run_id+'_'+str(index),exposure_id=exposure['exposure_id'],source_sha256=exposure['photo_sha256'],tokens=tokens,
        placement=placement,request_context=request_context,
        context=dict(binding=markers.f3_binding(manifest,manifest_sha,run_id),technical_tokens=[],observed_tokens=[tokens]))


class PreviewController:
    """One phone channel and one active + one latest pending source.

    draw(scene, is_current) synchronously acknowledges the existing TV surface.
    It is supplied by the Tk owner, which marshals only rendering onto Tk.
    """
    def __init__(self,draw,close_tv):
        self.draw=draw;self.close_tv=close_tv;self.condition=threading.Condition()
        self.control_lock=threading.Lock();self.channel=None;self.closed=False
        # Ownership belongs to this Desktop, not to an ephemeral ADB forward.
        # A transport reconnect must not compete with our still-live native lease.
        self.camera_owner_id=uuid.uuid4().hex
        self.generation=0;self.client=None;self.client_generation=-1;self.pending=None;self.result=None
        self.state=dict(connected=False,message='Telefon niepołączony — wybór offline jest dostępny.',phase='OFFLINE')
        self.must_drain=False;self.blocked=False;self.cancel_requested=None;self.working=False;self.retry_epoch=0
        self.station_verified=None;self.station_reason='';self.photometry_verified=None
        self.connection_epoch=0;self.health=dict(usb_state='unknown',application='unknown')
        self.native_observed={};self.native_seen=0.;self.native_epoch=-1;self.camera_seen=0.;self.frame_seen=0.
        self.frame_generation=-1;self.working_generation=None
        self.recording_uncertain=False;self.connection_observed=False
        self.thread=threading.Thread(target=self._run,daemon=True,name='usb-preview-latest');self.thread.start()

    def snapshot(self):
        with self.condition:
            value=dict(self.state,generation=self.client_generation,frame_ready=self.result is not None,
                       must_drain=self.must_drain,blocked=self.blocked,retry_epoch=self.retry_epoch)
            value['station_verified']=self.station_verified
            value.update(health=deepcopy(self.health),connection_epoch=self.connection_epoch,
                recording_uncertain=self.recording_uncertain,native=deepcopy(self.native_observed),
                native_current=self.native_epoch==self.connection_epoch)
            age=time.monotonic()-self.frame_seen if self.frame_seen else None
            frame_timeout=((getattr(self.channel,'info',{}) or {}).get('request_timeout_ms',10000))/1000
            matches=self.frame_generation==self.generation
            value['frame_matches_current']=matches and age is not None
            value['frame_current']=bool(value['connected'] and matches and age is not None and age<frame_timeout)
            value['frame_age_seconds']=None if age is None else round(age)
            value['frame_state']=('NONE' if age is None else 'SUPERSEDED' if not matches else
                'CURRENT' if value['frame_current'] else 'STALE')
            active=self.pending is not None or self.working_generation==self.generation or bool(getattr(self.channel,'active_http',None))
            value['request_active']=bool(value['connected'] and active)
            value['request_state']='FETCHING' if value['request_active'] else 'IDLE'
            # Native readiness includes a 500 ms admission condition for START.
            # NO_FRESH alone confirms a bound/acknowledged camera waiting for
            # its next frame, not a fault. Preview age never controls this state.
            transient=self.health.get('camera_reason','').startswith('NO_FRESH_CAMERA_FRAME')
            ready=self.health.get('camera_ready')
            value['camera_state']='READY' if ready is True else 'WAITING_FOR_FRAME' if transient else 'UNAVAILABLE' if ready is False else 'UNKNOWN'
            value['camera_available']=bool(value['connected'] and (ready is True or transient))
            value.update(indicator_fields(value))
            return value

    def register_client(self):
        self.clear();self.client=uuid.uuid4().hex;self.client_generation=-1
        return self.client

    def connect(self,path,serial,*,activate=True):
        with self.control_lock:
            if self.channel:self.disconnect()
            with self.condition:self.state.update(phase='CONNECTING',message='Łączę z telefonem…')
            channel=PhoneChannel(Adb(path),serial);info=channel.connect(activate=activate)
            channel.camera_owner_id=self.camera_owner_id
            with self.condition:
                self.channel=channel;self.must_drain=True;self.blocked=False
                self.connection_epoch+=1;self.connection_observed=True;self.frame_seen=0.
                self.health=dict(usb_state='device',application='responsive')
                self.photometry_verified=None;self.station_verified=None;self.station_reason=''
                self.state=dict(connected=True,phase='IDLE',message=f"Połączono: {info['model']} · {serial}",**info)
            return self.snapshot()

    def observe_native(self,native):
        """Reuse actual command replies; never infer finalization from a PID."""
        with self.condition:
            if not all(isinstance(native.get(k),bool) for k in ('running','pending_start','finalizing')):
                self.native_epoch=-1;self.health['native_state_known']=False;return
            self.native_observed=deepcopy(native);self.native_seen=time.monotonic()
            self.native_epoch=self.connection_epoch
            self.health.update(application='responsive',native_state_known=True)

    def observe_frame(self,metadata):
        with self.condition:
            if self.channel and metadata.get('connection_id')==self.channel.connection_id:
                self.frame_seen=time.monotonic()
                self.frame_generation=self.generation
                # A verified fresh full frame is direct evidence of a working
                # camera. Keep optical/calibration acceptance separate.
                self.health.update(application='responsive',camera_ready=True,camera_reason='')

    def connection_valid(self,epoch):
        with self.condition:return bool(self.channel and self.state.get('connected') and self.connection_epoch==epoch)

    def require_connection(self,epoch):
        if not self.connection_valid(epoch):raise PhoneError('Połączenie z telefonem przerwano. Podłącz przewód USB; pomiar nie został zatwierdzony.')

    def transport_lost(self,usb_state,message,*,channel=None):
        """Invalidate data immediately, without a remote STOP/restart or TV reset."""
        with self.condition:
            if channel is not None and channel is not self.channel:return None
            old=self.channel;changed=old is not None or self.health.get('usb_state')!=usb_state
            if any(self.native_observed.get(k) for k in ('running','pending_start','finalizing')) or self.state.get('phase') in ('STARTING','RUNNING','STOPPING'):
                self.recording_uncertain=True
            self.channel=None;self.pending=None;self.result=None;self.cancel_requested=None
            self.generation+=1;self.frame_seen=0.;self.blocked=True;self.photometry_verified=None
            self.station_verified=None;self.station_reason=''
            if changed:self.connection_epoch+=1
            self.connection_observed=True
            self.health.update(usb_state=usb_state,application='unreachable',camera_ready=False)
            self.state.update(connected=False,controlled=False,phase='OFFLINE',message=message)
            self.condition.notify_all()
        if old:old.interrupt()  # No wait for ADB/socket timeouts on the GUI thread.
        return old

    def poll_health(self,path,serial,*,heartbeat=True):
        """One low-rate background observation, independent of tabs/leases.

        Physical USB presence is always checked. Active native analysis uses
        the coordinator's existing replies instead of competing heartbeats.
        """
        adb=Adb(path);rows=adb.devices();row=next((r for r in rows if r['serial']==serial),None)
        usb=row['state'] if row else 'absent'
        if usb!='device':
            message=('Telefon odłączony. Podłącz przewód USB.' if usb=='absent' else
                'Telefon wymaga zgody USB. Odblokuj go i zaakceptuj połączenie.' if usb=='unauthorized' else
                'Telefon nie odpowiada przez USB. Sprawdź przewód.')
            old=self.transport_lost(usb,message)
            if old:
                try:old.remove_forward()
                except PhoneError:pass
            return 'WAIT'
        with self.condition:
            self.health['usb_state']='device';channel=self.channel
            native_age=time.monotonic()-self.native_seen
            native_busy=any(self.native_observed.get(k) for k in ('running','pending_start','finalizing'))
        if channel is None:return 'RECONNECT'
        # Do not add a camera status transaction to a frame transfer or native
        # analysis. USB presence remains independently observed above.
        if native_busy and native_age<3:return 'WAIT'
        ui_age=time.monotonic()-getattr(channel,'last_ui_response',0)
        request_timeout=(getattr(channel,'info',{}) or {}).get('request_timeout_ms',10000)/1000
        if (not heartbeat or channel.active_http is not None) and ui_age<request_timeout:return 'WAIT'
        if ui_age<2:return 'WAIT'
        try:
            camera=channel.request_json('/v1/camera/status',{},timeout=3)
            if not isinstance(camera.get('camera_ready'),bool):raise PhoneError('Brak odpowiedzi aparatu.')
            # PREFLIGHT is read-only and does not acquire control ownership.
            from .usb_experiment import ExperimentControl
            try:proof=ExperimentControl(self,'USB_HEALTH_OBSERVATION').command('preflight')
            except PhoneError as exc:
                if 'CONTROL_SESSION_BUSY' not in str(exc):raise
                proof=None  # Existing owning coordinator supplies its status.
            with self.condition:
                if self.channel is not channel:return 'WAIT'
                self.camera_seen=time.monotonic()
                self.last_camera_observation=deepcopy(camera)
                self.health.update(application='responsive',camera_ready=camera['camera_ready'],camera_reason=camera.get('camera_reason',''))
                if proof:self.observe_native(proof.get('native',{}))
            return 'OK'
        except PhoneError:
            old=self.transport_lost('device','Telefon podłączony. Aplikacja ALPR nie odpowiada; ponawiam połączenie.',channel=channel)
            if old:
                try:old.remove_forward()
                except PhoneError:pass
            return 'WAIT'

    def clear(self,client=None,generation=None):
        with self.condition:
            if client is not None:
                if client!=self.client or type(generation) is not int or generation<self.client_generation:return False
                self.client_generation=generation
            self.generation+=1;self.pending=None;self.result=None
            self.state.pop('frame_error',None)
            if self.state['connected'] and not self.blocked:self.state.update(phase='IDLE',message='Telefon połączony. Brak aktywnego żądania obrazu.')
            channel=self.channel
            self.cancel_requested=channel;self.condition.notify_all()
        # Socket shutdown is bounded and does not perform ADB or file I/O.
        if channel:channel.interrupt()
        return True

    def submit(self,client,generation,raw,binding,source_sha):
        if hashlib.sha256(raw).hexdigest()!=source_sha:raise PhoneError('Niezgodny SHA oryginału fotografii.')
        with self.condition:
            if client!=self.client or generation!=self.client_generation:return False
            if self.blocked:raise PhoneError('Podgląd zatrzymany przed eksperymentem. Połącz telefon ponownie po zakończeniu pokazu.')
            if not self.channel or not self.state['connected']:raise PhoneError('Telefon niepołączony. Wybór offline jest dostępny.')
            self.pending=(self.generation,generation,raw,deepcopy(binding),self.channel)
            self.state.pop('frame_error',None)
            self.state.update(phase='WAITING',message='Pobieram obraz aktualnej fotografii…')
            self.condition.notify_all()
        return True

    def submit_presented(self,client,generation,scene):
        if scene.get('scope') not in ('ORDINARY_SHOW_PREVIEW','UNQUALIFIED_PHOTOGRAPH_PREVIEW'):raise PhoneError('Niepotwierdzony kontekst pokazu.')
        with self.condition:
            if client!=self.client or generation!=self.client_generation:return False
            if self.blocked or self.state.get('controlled'):return False
            if not self.channel or not self.state['connected']:return False
            self.pending=(self.generation,generation,None,deepcopy(scene),self.channel)
            self.state.pop('frame_error',None);self.state.update(phase='WAITING',message='Czekam na obraz fotografii prezentowanej na TV…')
            self.condition.notify_all()
        return True

    def _current(self,generation,channel):
        with self.condition:return not self.closed and not self.blocked and generation==self.generation and channel is self.channel

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.pending is not None or self.cancel_requested is not None or self.closed)
                if self.closed:return
                cancelled=self.cancel_requested;self.cancel_requested=None
                job=self.pending;self.pending=None
                self.working=job is not None
                self.working_generation=job[0] if job is not None else None
            started=time.perf_counter();stages={}
            if cancelled:cancelled.cancel()
            if job is None:continue
            generation,client_generation,raw,binding,channel=job
            current=lambda:self._current(generation,channel)
            stages['cancel_ms']=(time.perf_counter()-started)*1000
            previous=time.perf_counter()
            try:
                presented=raw is None and isinstance(binding,dict) and binding.get('scope') in ('ORDINARY_SHOW_PREVIEW','UNQUALIFIED_PHOTOGRAPH_PREVIEW')
                ordinary=presented or isinstance(binding,dict) and binding.get('scope')=='UNQUALIFIED_PHOTOGRAPH_PREVIEW'
                if self.photometry_verified is False and not ordinary:raise station.StationNotReady('Nie potwierdzono ustawień obrazu z profilu. Otwórz kalibrację stanowiska.')
                if not current():continue
                if cancelled is not channel:channel.cancel()  # Drain once, not twice for every refresh.
                scene=binding if presented else presentation_scene(raw,binding['layout'],binding.get('nonce'),binding=binding.get('station')) if ordinary else technical_scene(raw,binding)
                raw=None
                stages['prepare_ms']=(time.perf_counter()-previous)*1000;previous=time.perf_counter()
                if not current():continue
                if scene.get('profile') and hasattr(channel,'acquire_camera'):
                    acquired=channel.acquire_camera(scene['profile'])
                    if acquired:
                        from .station_photometry import restore_camera
                        restored=restore_camera(channel,scene['profile'])
                        self.photometry_verified=True if restored and restored.get('photometry',{}).get('status')=='OBSERVED_MATCH' else None
                    if not current():continue
                stages['ownership_ms']=(time.perf_counter()-previous)*1000;previous=time.perf_counter()
                try:
                    if not presented:self.draw(scene,current)
                except Exception as exc:raise station.StationNotReady(str(exc)) from exc
                stages['draw_ms']=(time.perf_counter()-previous)*1000;previous=time.perf_counter()
                with self.condition:
                    self.condition.wait_for(lambda:not current(),timeout=PREVIEW_SETTLE_SECONDS)
                if not current():continue
                stages['settle_ms']=(time.perf_counter()-previous)*1000
                request=dict(request_id=uuid.uuid4().hex,scene_id=scene.get('scene_id',scene['run_id']),source_sha256=scene['source_sha256'],
                    **(scene.get('request_context') or dict(station_id=scene['profile']['station_id'],station_sha256=scene['profile']['sha256'])))
                attempts=[];deadline=time.monotonic()+18;last='Nie odczytano pary QR aktualnej fotografii.'
                admission_retries=[]
                while current() and time.monotonic()<deadline and len(attempts)<5:
                    # The native technical observer qualifies the actual
                    # ImageProxy against fresh, acknowledged route/zoom state.
                    # A second host poll can describe a preceding gap and stall
                    # a healthy stream. Keep legacy recovery bounded below.
                    if not current():break
                    try:metadata,png,image=channel.frame(request)
                    except PhoneError as exc:
                        if 'CAMERA_CONFIGURATION_NOT_READY' not in str(exc) or len(admission_retries)>=4:raise
                        admission_retries.append(str(exc))
                        if hasattr(channel,'request_json'):
                            previous=time.perf_counter();channel.request_json('/v1/camera/status',{})
                            stages['legacy_setup_refresh_ms']=stages.get('legacy_setup_refresh_ms',0)+(time.perf_counter()-previous)*1000
                        continue
                    if not current():break
                    proof=qualify_frame(image,metadata,scene,channel.serial)
                    if proof.get('station_verified') is False:
                        with self.condition:self.station_verified=False;self.station_reason=proof.get('station_reason','Stanowisko niegotowe.')
                    attempts.append(dict(source_sequence=metadata['source_sequence'],qr=proof,
                        encode_nanos=metadata['encode_nanos'],host_roundtrip_ms=metadata['host_roundtrip_ms'],
                        host_payload_read_ms=metadata['host_payload_read_ms'],png_length=len(png)))
                    if proof['ok']:
                        metadata.update(scene_verified=True,technical_scene_id=scene.get('scene_id',scene['run_id']),source_sha256=scene['source_sha256'],
                            camera_admission_retries=admission_retries,
                            presentation_exposure_id=scene.get('exposure_id'),presentation_run_id=scene['run_id'] if scene.get('scope')=='ORDINARY_SHOW_PREVIEW' else None,
                            client_generation=client_generation,qr=proof,attempts=attempts,
                            host_preview_stages_ms=dict(stages),
                            source_to_qualified_ms=(time.perf_counter()-started)*1000,placement=scene['placement'],
                            preview_settle_ms=PREVIEW_SETTLE_SECONDS*1000,
                            frame_identity_verified=True,station_verified=proof.get('station_verified'),
                            usable_for_calibrated_projection=proof.get('station_verified') is True,
                            preview_scope=scene.get('scope','CALIBRATED_STATION_PREVIEW'))
                        with self.condition:
                            if current():
                                self.result=(metadata,png)
                                self.observe_frame(metadata)
                                verified=proof.get('station_verified')
                                self.station_verified=verified;self.station_reason=proof.get('station_reason','')
                                self.state.update(phase='READY' if verified or ordinary else 'STATION_NOT_READY',
                                                  message=f"CameraX {image.width} × {image.height} px · fotografia potwierdzona QR i SHA"+
                                                  ('' if verified else '\n'+proof.get('station_reason','Brak potwierdzenia kalibracji.')+' Projekcja według profilu jest niedopuszczona.'),
                                                  request_id=request['request_id'],source_sha256=scene['source_sha256'])
                        break
                    last='Brak zgodnej klatki: '+proof['reason']
                else:
                    if current():
                        with self.condition:self.result=None;self.state.update(phase='WAITING',message=last+' USB jest połączone; nie potwierdzono aktualnej fotografii.')
            except station.StationNotReady as exc:
                if current():
                    with self.condition:
                        self.result=None;self.station_verified=False;self.station_reason=str(exc)
                        self.state.update(phase='STATION_NOT_READY',message=str(exc))
            except Exception as exc:
                if current():
                    with self.condition:self.result=None;self.state.update(phase='ERROR',frame_error=str(exc),message=str(exc))
            finally:
                with self.condition:self.working=False;self.working_generation=None;self.condition.notify_all()

    def frame(self,client,generation):
        with self.condition:
            if client!=self.client or generation!=self.client_generation or not self.result:return None
            return self.result

    def disconnect(self,*,strict=False):
        self.clear();channel=self.channel
        # Keep a failed drain obligation even after the cable/forward disappears.
        result=channel.disconnect(strict=strict) if channel else dict(drained=not self.must_drain)
        with self.condition:
            self.channel=None
            self.connection_epoch+=1;self.frame_seen=0.
            if result.get('drained'):self.must_drain=False
            self.state.update(connected=False,controlled=False,manual_disconnect=True,phase='OFFLINE',message='Telefon rozłączony — wybór offline jest dostępny.'+
                (' Nie potwierdzono zatrzymania podglądu telefonu.' if self.must_drain else ''))
        self.close_tv()
        if strict and self.must_drain:raise PhoneError('Nie potwierdzono zatrzymania podglądu. START wstrzymany; połącz telefon ponownie.')
        return result

    def stop_for_experiment(self,*,require_calibration=True):
        if require_calibration and self.station_verified is False:raise station.StationNotReady('START badania wstrzymany. '+self.station_reason+' Sprawdź kalibrację stanowiska.')
        with self.condition:self.blocked=True
        self.clear()
        with self.control_lock:
            if self.channel is None:
                if self.must_drain:raise PhoneError('Nie potwierdzono zatrzymania obrazów. Połącz telefon ponownie.')
                return dict(drained=True)
            result=self.channel.pause_images()
            if result.get('drained') is not True or result.get('active') is not True:
                raise PhoneError('Nie potwierdzono zwolnienia zasobów telefonu. START wstrzymany.')
        with self.condition:
            if not self.condition.wait_for(lambda:not self.working,timeout=12):
                self.must_drain=True
                raise PhoneError('Podgląd Desktopu jeszcze zwalnia zasoby. START wstrzymany.')
            self.must_drain=False
            self.state.update(phase='CONTROL',message='USB połączone · obrazy zatrzymane, kanał sterujący aktywny.')
        self.close_tv()
        return result

    def pause_for_station_measurement(self):
        """Lease the existing channel for TEST_ONLY measurements, never START.

        Calibration may investigate a geometry mismatch, so the experiment's
        geometry gate does not apply here. Dataset submissions stay suspended.
        """
        with self.condition:
            if self.state.get('controlled'):raise PhoneError('Kanał telefonu jest już zajęty.')
            self.blocked=True
        self.clear()
        deadline=time.monotonic()+12
        with self.condition:
            while self.working or self.cancel_requested is not None:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise PhoneError('Podgląd jeszcze zwalnia zasoby; pomiar wstrzymany.')
                self.condition.wait(min(.1,remaining))
        with self.control_lock:
            if self.channel is None:raise PhoneError('Najpierw połącz telefon.')
            result=self.channel.pause_images()
        with self.condition:
            self.must_drain=False
            self.state.update(controlled=True,phase='CONTROL',message='USB · pomiar stanowiska TEST_ONLY; analiza nie jest uruchomiona.')
        return result

    def finish_station_measurement(self):
        error=None
        try:
            with self.control_lock:
                if self.channel:self.channel.resume_images()
        except Exception as exc:error=exc
        finally:
            with self.condition:
                self.blocked=False;self.must_drain=self.channel is not None;self.retry_epoch+=1
                self.state.update(controlled=False,phase='ERROR' if error else 'IDLE',
                    message='Nie potwierdzono wznowienia podglądu: '+str(error) if error else 'Pomiar stanowiska zakończony. Podgląd można wznowić.')
        if error:raise error

    def retry(self):
        with self.control_lock:
            if self.state.get('controlled'):raise PhoneError('Trwa sterowanie eksperymentem. Podgląd pozostaje zatrzymany.')
            if not self.channel:raise PhoneError('Najpierw połącz telefon.')
            self.channel.resume_images()
            with self.condition:
                self.blocked=False;self.must_drain=True
            self.clear()
            with self.condition:self.retry_epoch+=1

    def close(self):
        with self.condition:self.closed=True;self.condition.notify_all()
        with self.control_lock:result=self.disconnect()
        self.thread.join(timeout=20)
        if self.thread.is_alive():raise PhoneError('Pobieranie klatki nie zakończyło się. Nie zamknięto Desktopu; poczekaj i ponów zamknięcie.')
        return result
