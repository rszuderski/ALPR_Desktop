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


def qualify_frame(image,metadata,scene,serial):
    profile=scene['profile'];actual=profile['actual_measurement']
    # Compare the canonical camera representation, not the rendered PreviewView.
    current=station.camera_identity(metadata['source_geometry'])
    if current!=station.camera_identity(actual['camera']):
        raise station.StationNotReady('Niezgodna kalibracja: zmieniła się kamera, rozdzielczość, obrót, crop lub zoom. Profil pozostaje bez zmian.')
    expected_serial=(profile.get('device_identity') or {}).get('adb_serial')
    if expected_serial and serial!=expected_serial:raise station.StationNotReady('Niezgodny telefon w profilu stanowiska.')
    layout=scene['manifest']['layout'];started=time.perf_counter()
    geometry=markers.geometry(image,layout)
    if geometry['status']!='PASS':return dict(ok=False,reason=geometry['reason'],qr_ms=(time.perf_counter()-started)*1000)
    # Same existing geometry tolerance; never change H or the saved acceptance.
    corners=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
    predicted=markers.project(corners,np.asarray(actual['H_TV_to_camera']))
    residual=float(np.linalg.norm(predicted-np.asarray(geometry['marker_corners_camera']),axis=1).max())
    station_verified=residual<=markers.GEOMETRY_POLICY['max_reprojection_px']
    station_reason='' if station_verified else f'Niezgodność z kalibracją: znaczniki przesunięte o {residual:.2f} px. Sprawdź stanowisko; nie zmieniono profilu.'
    decoded=markers.decode_codes(image,layout,geometry)
    tokens=decoded['decoded_tokens']
    proof=markers.qualify_f3(tokens,scene['manifest'],scene['manifest_sha'],scene['run_id'],scene['context'])
    ok=bool(proof.get('pair_verified') and proof.get('identity')=='TEST_ONLY' and tokens==scene['tokens'])
    return dict(ok=ok,reason='' if ok else proof.get('reason','QR_NIEZGODNE'),
        station_verified=station_verified,station_reason=station_reason,
        decoded_tokens=tokens,qualification=proof,geometry=geometry,profile_residual_max_px=residual,
        qr_ms=(time.perf_counter()-started)*1000)


class PreviewController:
    """One phone channel and one active + one latest pending source.

    draw(scene, is_current) synchronously acknowledges the existing TV surface.
    It is supplied by the Tk owner, which marshals only rendering onto Tk.
    """
    def __init__(self,draw,close_tv):
        self.draw=draw;self.close_tv=close_tv;self.condition=threading.Condition()
        self.control_lock=threading.Lock();self.channel=None;self.closed=False
        self.generation=0;self.client=None;self.client_generation=-1;self.pending=None;self.result=None
        self.state=dict(connected=False,message='Telefon niepołączony — wybór offline jest dostępny.',phase='OFFLINE')
        self.must_drain=False;self.blocked=False;self.cancel_requested=None;self.working=False;self.retry_epoch=0
        self.station_verified=None;self.station_reason='';self.photometry_verified=None
        self.thread=threading.Thread(target=self._run,daemon=True,name='usb-preview-latest');self.thread.start()

    def snapshot(self):
        with self.condition:
            value=dict(self.state,generation=self.client_generation,frame_ready=self.result is not None,
                       must_drain=self.must_drain,blocked=self.blocked,retry_epoch=self.retry_epoch)
            value['station_verified']=self.station_verified
            phase=value['phase']
            if phase in ('ERROR','UNCERTAIN','FAILED'):glyph,color='USB !','#b3261e'
            elif value.get('controlled'):glyph,color='USB ▶','#6b49a8'
            elif value['frame_ready'] and phase=='READY':glyph,color='USB ✓','#22684f'
            elif value['connected']:glyph,color='USB ◌','#b36a00'
            else:glyph,color='USB ×','#68756f'
            value.update(icon_text=glyph,icon_color=color)
            value.update(indicator_fields(value))
            return value

    def register_client(self):
        self.clear();self.client=uuid.uuid4().hex;self.client_generation=-1
        return self.client

    def connect(self,path,serial):
        with self.control_lock:
            if self.channel:self.disconnect()
            channel=PhoneChannel(Adb(path),serial);info=channel.connect()
            with self.condition:
                self.channel=channel;self.must_drain=True;self.blocked=False
                self.photometry_verified=None
                self.state=dict(connected=True,phase='IDLE',message=f"Połączono: {info['model']} · {serial}",**info)
            return self.snapshot()

    def clear(self,client=None,generation=None):
        with self.condition:
            if client is not None:
                if client!=self.client or type(generation) is not int or generation<self.client_generation:return False
                self.client_generation=generation
            self.generation+=1;self.pending=None;self.result=None
            if self.state['connected'] and not self.blocked:self.state.update(phase='WAITING',message='USB połączone. Oczekiwanie na zgodną klatkę tej fotografii…')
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
            if cancelled:cancelled.cancel()
            if job is None:continue
            generation,client_generation,raw,binding,channel=job
            current=lambda:self._current(generation,channel)
            started=time.perf_counter()
            try:
                if self.photometry_verified is False:raise station.StationNotReady('Nie potwierdzono ustawień obrazu z profilu. Otwórz Ustaw stanowisko → Obraz i optyka.')
                if not current():continue
                channel.cancel()  # Drains the superseded request before requesting another.
                scene=technical_scene(raw,binding);raw=None
                if not current():continue
                try:self.draw(scene,current)
                except Exception as exc:raise station.StationNotReady(str(exc)) from exc
                with self.condition:
                    self.condition.wait_for(lambda:not current(),timeout=PREVIEW_SETTLE_SECONDS)
                if not current():continue
                request=dict(request_id=uuid.uuid4().hex,scene_id=scene['run_id'],source_sha256=scene['source_sha256'],
                    station_id=scene['profile']['station_id'],station_sha256=scene['profile']['sha256'])
                attempts=[];deadline=time.monotonic()+18;last='Nie odczytano pary QR aktualnej fotografii.'
                while current() and time.monotonic()<deadline and len(attempts)<5:
                    metadata,png,image=channel.frame(request)
                    if not current():break
                    proof=qualify_frame(image,metadata,scene,channel.serial)
                    if proof.get('station_verified') is False:
                        with self.condition:self.station_verified=False;self.station_reason=proof.get('station_reason','Stanowisko niegotowe.')
                    attempts.append(dict(source_sequence=metadata['source_sequence'],qr=proof,
                        encode_nanos=metadata['encode_nanos'],host_roundtrip_ms=metadata['host_roundtrip_ms'],
                        host_payload_read_ms=metadata['host_payload_read_ms'],png_length=len(png)))
                    if proof['ok']:
                        metadata.update(scene_verified=True,technical_scene_id=scene['run_id'],source_sha256=scene['source_sha256'],
                            client_generation=client_generation,qr=proof,attempts=attempts,
                            source_to_qualified_ms=(time.perf_counter()-started)*1000,placement=scene['placement'],
                            preview_settle_ms=PREVIEW_SETTLE_SECONDS*1000,
                            frame_identity_verified=True,station_verified=proof.get('station_verified'),
                            usable_for_calibrated_projection=proof.get('station_verified') is True)
                        with self.condition:
                            if current():
                                self.result=(metadata,png)
                                verified=proof.get('station_verified') is True
                                self.station_verified=verified;self.station_reason=proof.get('station_reason','')
                                self.state.update(phase='READY' if verified else 'STATION_NOT_READY',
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
                    with self.condition:self.result=None;self.state.update(phase='ERROR',message=str(exc))
            finally:
                with self.condition:self.working=False;self.condition.notify_all()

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
            if result.get('drained'):self.must_drain=False
            self.state.update(connected=False,phase='OFFLINE',message='Telefon rozłączony — wybór offline jest dostępny.'+
                (' Nie potwierdzono zatrzymania podglądu telefonu.' if self.must_drain else ''))
        self.close_tv()
        if strict and self.must_drain:raise PhoneError('Nie potwierdzono zatrzymania podglądu. START wstrzymany; połącz telefon ponownie.')
        return result

    def stop_for_experiment(self):
        if self.station_verified is False:raise station.StationNotReady('START wstrzymany. '+self.station_reason+' Sprawdź aktualny pomiar w „Ustaw stanowisko → Geometria”.')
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
        with self.control_lock:return self.disconnect()
