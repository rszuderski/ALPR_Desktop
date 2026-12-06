"""One selected-device ADB forward and authenticated, lossless preview channel."""
import base64
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import uuid

from PIL import Image

PROTOCOL='alpr.usb_preview.v1'
PACKAGE='com.example.alpr_v1'
MAX_PNG=16*1024*1024
MAX_PIXELS=4*1024*1024


class PhoneError(ValueError):pass
class PhoneUnavailable(PhoneError):pass


def find_adb(saved=None):
    candidates=[saved,shutil.which('adb'),Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'Android/Sdk/platform-tools/adb.exe']
    for path in candidates:
        if path and Path(path).is_file():return str(Path(path).resolve())
    raise PhoneError('Nie znaleziono ADB. Wskaż adb.exe z oficjalnego pakietu Platform-Tools.')


class Adb:
    def __init__(self,path):self.path=find_adb(path)
    def run(self,*args,timeout=6):
        try:
            result=subprocess.run([self.path,*map(str,args)],capture_output=True,timeout=timeout,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        except (OSError,subprocess.TimeoutExpired) as exc:raise PhoneError('ADB nie odpowiedziało w wymaganym czasie.') from None
        if result.returncode:raise PhoneError('Operacja ADB nie powiodła się. Sprawdź połączenie i autoryzację telefonu.')
        return result.stdout.decode('utf-8',errors='replace').strip()
    def devices(self):
        rows=[]
        for line in self.run('devices','-l').splitlines()[1:]:
            parts=line.split()
            if len(parts)<2 or ':' in parts[0] or parts[0].startswith('emulator-'):continue
            attrs=dict(v.split(':',1) for v in parts[2:] if ':' in v)
            rows.append(dict(serial=parts[0],state=parts[1],model=attrs.get('model','Telefon').replace('_',' ')))
        return rows
    def endpoint(self,serial,*,allow_inactive=False):
        text=self.run('-s',serial,'shell','content','query','--uri',f'content://{PACKAGE}.usbpreview/endpoint')
        match=re.search(r'endpoint_b64=([A-Za-z0-9+/=]+)',text)
        if not match:raise PhoneError('Aplikacja nie udostępnia protokołu USB. Otwórz zgodną wersję ALPR na telefonie.')
        try:value=json.loads(base64.b64decode(match[1],validate=True))
        except (ValueError,TypeError):raise PhoneError('Nieprawidłowa odpowiedź protokołu USB.') from None
        if value.get('protocol')!=PROTOCOL:raise PhoneError('Niezgodna wersja protokołu podglądu USB.')
        if not value.get('active'):
            if allow_inactive:return value
            raise PhoneUnavailable('Na telefonie wybierz menu → Podgląd USB.')
        if (type(value.get('port')) is not int or not 0<value['port']<65536
                or not re.fullmatch('[a-f0-9]{64}',str(value.get('token','')))):
            raise PhoneError('Nieprawidłowy punkt dostępu aplikacji.')
        return value

    def activate_preview(self,serial):
        state=self.endpoint(serial,allow_inactive=True)
        if state.get('active') and state.get('preview_enabled') is not False:return state
        if state.get('remote_preview_protocol')!='alpr.usb_remote_preview.v1':
            raise PhoneUnavailable('Zaktualizuj Androida do wersji ze zdalnym podglądem USB.')
        if not state.get('remote_preview_allowed'):
            raise PhoneUnavailable('Jednorazowo na telefonie: menu → Zdalna obsługa stanowiska USB → Zezwól. Zgodę można odwołać w tym samym miejscu.')
        if state.get('device_locked'):raise PhoneUnavailable('Telefon jest zablokowany. Odblokuj go; konektor nie omija blokady Androida.')
        request=uuid.uuid4().hex
        self.run('-s',serial,'shell','content','call','--uri',f'content://{PACKAGE}.usbpreview','--method','preview_enable','--arg',request)
        state=self.endpoint(serial,allow_inactive=True)
        if state.get('remote_request_id')!=request:raise PhoneUnavailable('Telefon nie potwierdził żądania podglądu.')
        if state.get('remote_request_state')=='WAITING_FOR_APP':
            self.run('-s',serial,'shell','am','start','-W','-n',f'{PACKAGE}/.MainActivity',
                '--activity-clear-top','--activity-single-top','--es','alpr_usb_preview_request',request,timeout=15)
        deadline=time.monotonic()+30
        while True:
            state=self.endpoint(serial,allow_inactive=True)
            if state.get('remote_request_id')!=request:raise PhoneUnavailable('Żądanie podglądu zostało zastąpione.')
            phase=state.get('remote_request_state')
            if phase=='ACTIVE' and state.get('active') and state.get('preview_enabled'):return state
            if phase!='WAITING_FOR_APP' or time.monotonic()>=deadline:
                reasons={'CONSENT_REQUIRED':'Włącz jednorazową zgodę na zdalną obsługę USB w menu telefonu.',
                    'CONSENT_REVOKED':'Zgoda na zdalną obsługę została odwołana.',
                    'DEVICE_LOCKED':'Odblokuj telefon; blokada Androida pozostaje aktywna.',
                    'CAMERA_PERMISSION_REQUIRED':'Nadaj aplikacji dostęp do aparatu na telefonie.',
                    'ANALYSIS_BUSY':'Na telefonie trwa analiza. Zatrzymaj ją przed podglądem stanowiska.',
                    'CALIBRATION_EDITOR_OPEN':'Zamknij edytor kalibracji na telefonie bez zmiany geometrii.'}
                raise PhoneUnavailable(reasons.get(phase,'Nie włączono podglądu telefonu: '+str(phase)))
            time.sleep(.2)


class PhoneChannel:
    def __init__(self,adb,serial):
        self.adb=adb;self.serial=serial;self.port=None;self.remote_port=None
        self.token='';self.connection_id='';self.info={};self.lock=threading.Lock();self.active_http=None
        self.requested_frames=False
        self.camera_owner_id=uuid.uuid4().hex;self.camera_profile=None;self.camera_explicit_retry=False
        self.last_ui_response=0.
    def connect(self,*,activate=True):
        device=next((d for d in self.adb.devices() if d['serial']==self.serial),None)
        if device is None:raise PhoneError('Wybrany telefon nie jest podłączony przez USB.')
        if device['state']=='unauthorized':raise PhoneError('Odblokuj telefon i zaakceptuj „Zezwalać na debugowanie USB?”.')
        if device['state']!='device':raise PhoneError('Telefon jest niedostępny: '+device['state'])
        # Reattach a live control server without enabling images or changing
        # its native session. Inactive apps may be launched only by the owner.
        endpoint=self.adb.endpoint(self.serial,allow_inactive=True)
        if not endpoint.get('active'):
            if not activate:raise PhoneUnavailable('Aplikacja nie odpowiada. Stan zapisu na telefonie jest nieustalony.')
            endpoint=self.adb.activate_preview(self.serial)
        self.remote_port=endpoint['port'];self.token=endpoint['token'];self.connection_id=endpoint['connection_id']
        try:
            self.port=int(self.adb.run('-s',self.serial,'forward','tcp:0',f'tcp:{self.remote_port}'))
            self.info=self.request_json('/v1/status')
            if self.info.get('protocol')!=PROTOCOL or self.info.get('connection_id')!=self.connection_id or not self.info.get('active'):
                raise PhoneError('Telefon zmienił sesję podglądu. Połącz ponownie.')
            return dict(serial=self.serial,model=self.info.get('model',device['model']),protocol=PROTOCOL,
                        connection_id=self.connection_id,drained=self.info.get('drained',False))
        except Exception:
            self.remove_forward();raise
    def _http(self,path,body=None,*,track=False,timeout=10):
        if self.port is None:raise PhoneError('Telefon jest rozłączony.')
        connection=http.client.HTTPConnection('127.0.0.1',self.port,timeout=timeout)
        if track:
            with self.lock:self.active_http=connection
        try:
            raw=json.dumps(dict(body or {},connection_id=self.connection_id,camera_owner_id=self.camera_owner_id)).encode() if body is not None else None
            connection.request('POST' if body is not None else 'GET',path,raw,
                headers={'Authorization':'Bearer '+self.token,'Content-Type':'application/json','Connection':'close'})
            response=connection.getresponse()
            length=int(response.getheader('Content-Length','-1'))
            if not 0<=length<=MAX_PNG+65540:raise PhoneError('Nieprawidłowa długość odpowiedzi telefonu.')
            started=time.perf_counter();data=response.read(length+1);transfer_ms=(time.perf_counter()-started)*1000
            if len(data)!=length:raise PhoneError('Niekompletna odpowiedź telefonu.')
            if response.status!=200:
                try:reason=json.loads(data).get('error','Żądanie nie zostało wykonane.')
                except (ValueError,AttributeError):reason='Żądanie nie zostało wykonane.'
                raise PhoneError(str(reason))
            return response.getheader('Content-Type',''),data,transfer_ms
        except (OSError,http.client.HTTPException,ValueError) as exc:
            if isinstance(exc,PhoneError):raise
            raise PhoneError('Utracono kanał telefonu lub minął czas oczekiwania.') from None
        finally:
            with self.lock:
                if self.active_http is connection:self.active_http=None
            connection.close()
    def request_json(self,path,body=None,*,timeout=10):
        kind,raw,_=self._http(path,body,timeout=timeout)
        if kind!='application/json':raise PhoneError('Niezgodny format odpowiedzi USB.')
        value=json.loads(raw)
        if path.startswith(('/v1/camera/','/v1/experiment/')):self.last_ui_response=time.monotonic()
        return value

    def acquire_camera(self,profile):
        """Explicit Desktop use, never invoked by USB presence monitoring."""
        state=self.request_json('/v1/camera/status',{});owner=state.get('camera_ownership') or {}
        if owner.get('protocol')!='alpr.station_camera_ownership.v1':raise PhoneError('Zaktualizuj aplikację telefonu, aby bezpiecznie przełączać ustawienia aparatu.')
        if owner.get('manual_conflict') and not self.camera_explicit_retry:
            raise PhoneError('Ustawienia zmieniono na telefonie. Aby ponownie użyć profilu stanowiska, wybierz „Ponów podgląd” w menu połączenia.')
        if owner.get('active') and not owner.get('release_pending') and owner.get('owner_id')==self.camera_owner_id:
            if owner.get('station_id')!=profile['station_id']:raise PhoneError('Aparatem steruje inny profil. Rozłącz telefon przed zmianą stanowiska.')
            return False
        request=dict(command_id=uuid.uuid4().hex,station_id=profile['station_id'],station_sha256=profile['sha256'],explicit_retry=self.camera_explicit_retry)
        camera=(profile.get('actual_measurement') or {}).get('camera')
        if camera:request['camera_setup']=dict(schema='alpr.camera_setup.v1',logical_camera_id=camera['camera_id'],physical_camera_id=camera.get('physical_camera_id'),zoom_ratio=camera['zoom_ratio'])
        self.pause_images()
        try:
            end=time.monotonic()+6
            while True:
                try:result=self.request_json('/v1/camera/acquire',request);break
                except PhoneError as exc:
                    if not any(reason in str(exc) for reason in ('NO_FRESH_CAMERA_FRAME','CAMERA_RESTORE_PENDING')) or time.monotonic()>=end:raise
                    time.sleep(.15)
            actual=result.get('camera_ownership') or {}
            if not actual.get('active') or actual.get('owner_id')!=self.camera_owner_id or actual.get('station_id')!=profile['station_id']:
                raise PhoneError('Telefon nie potwierdził przejęcia ustawień aparatu.')
            self.camera_profile=profile;self.camera_explicit_retry=False
            return True
        finally:self.resume_images()
    def frame(self,request):
        self.requested_frames=True;started=time.perf_counter()
        kind,raw,read_ms=self._http('/v1/frame',request,track=True)
        if kind!='application/vnd.alpr.usb-frame' or len(raw)<4:raise PhoneError('Nieprawidłowa ramka protokołu USB.')
        size=struct.unpack('>I',raw[:4])[0]
        if size>65536 or len(raw)<4+size:raise PhoneError('Niekompletne metadane klatki USB.')
        metadata=json.loads(raw[4:4+size]);png=raw[4+size:]
        validate_frame(metadata,png,request,self.connection_id)
        with Image.open(io.BytesIO(png)) as loaded:
            if loaded.format!='PNG' or loaded.size!=(metadata['width'],metadata['height']):raise PhoneError('Niezgodny raster PNG.')
            image=loaded.convert('RGB')
        if hashlib.sha256(image.tobytes()).hexdigest()!=metadata['rgb_sha256']:raise PhoneError('Niezgodny SHA wartości pikseli RGB.')
        metadata.update(host_roundtrip_ms=(time.perf_counter()-started)*1000,host_payload_read_ms=read_ms,
                        rgb_integrity='EXACT_ANDROID_RGB8_MATCH',png_integrity='SHA256_MATCH')
        return metadata,png,image
    def interrupt(self):
        with self.lock:connection=self.active_http
        if connection is not None:
            try:
                if connection.sock:connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:pass
            connection.close()
    def cancel(self):
        self.interrupt()
        try:return self.request_json('/v1/cancel',{})
        except PhoneError:return None
    def pause_images(self):
        if self.info.get('control_protocol')!='alpr.usb_experiment.v1':
            raise PhoneError('Zaktualizuj aplikację Androida do wersji z kanałem sterującym USB. START wstrzymany; obrazy i dane pozostają zachowane.')
        self.interrupt()
        value=self.request_json('/v1/preview/pause',{})
        if value.get('drained') is not True or value.get('preview_enabled') is not False or value.get('active') is not True:
            raise PhoneError('Telefon nie potwierdził zwolnienia obrazów i zachowania kanału sterującego.')
        return value
    def resume_images(self):
        value=self.request_json('/v1/preview/resume',{})
        if value.get('preview_enabled') is not True:raise PhoneError('Telefon nie wznowił podglądu.')
        return value
    def remove_forward(self):
        if self.port is None:return
        expected=[self.serial,f'tcp:{self.port}',f'tcp:{self.remote_port}']
        # Exact owned mapping only. Local removal also works after USB unplug.
        listed=[line.split() for line in self.adb.run('forward','--list').splitlines()]
        if expected in listed:self.adb.run('forward','--remove',f'tcp:{self.port}')
        self.port=None
    def disconnect(self,*,strict=False):
        self.interrupt();drained=not self.requested_frames;error=None
        try:
            if self.port is not None:drained=self.request_json('/v1/stop',{}).get('drained') is True
        except PhoneError as exc:error=str(exc)
        finally:self.remove_forward()
        if strict and not drained:raise PhoneError('Nie potwierdzono zwolnienia podglądu telefonu. START wstrzymany.')
        return dict(drained=drained,error=error)


def validate_frame(metadata,png,request,connection_id):
    if metadata.get('protocol')!=PROTOCOL or metadata.get('purpose')!='TECHNICAL_PREVIEW_NOT_RESEARCH':raise PhoneError('Niezgodna domena klatki.')
    expected=dict(connection_id=connection_id,request_id=request['request_id'],request_scene_id=request['scene_id'],
                  source_sha256=request['source_sha256'],station_id=request['station_id'],station_sha256=request['station_sha256'])
    if any(metadata.get(k)!=v for k,v in expected.items()):raise PhoneError('Spóźniona lub obca klatka — pominięto.')
    w,h=metadata.get('width'),metadata.get('height')
    if any(type(v) is not int or v<=0 for v in (w,h)) or w*h>MAX_PIXELS:raise PhoneError('Nieprawidłowy rozmiar klatki.')
    if metadata.get('format')!='PNG' or metadata.get('pixel_format')!='RGB8_ROW_MAJOR':raise PhoneError('Niepotwierdzony format bezstratny.')
    if len(png)!=metadata.get('png_length') or len(png)>MAX_PNG or hashlib.sha256(png).hexdigest()!=metadata.get('png_sha256'):
        raise PhoneError('Niezgodna integralność PNG.')
    if metadata.get('timestamp_domain')!='CAMERAX_SENSOR' or metadata.get('source_sequence',0)<=0 or metadata.get('source_timestamp_nanos',0)<=0:
        raise PhoneError('Brak identyfikacji źródłowej klatki CameraX.')
