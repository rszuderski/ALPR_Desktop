"""One locally licensed Lucide set, shared verbatim with the Sortownia client."""
from functools import lru_cache
from pathlib import Path
import base64

ASSETS=Path(__file__).resolve().parents[1]/'assets/lucide_usb'
SIZES=(24,30,36,48)
ICONS={
    'UNAVAILABLE':('unplug','#C62828','Telefon odłączony. Podłącz przewód USB.'),
    'USB_ONLY':('usb','#C47F17','Telefon podłączony. Aplikacja ALPR nie odpowiada.'),
    'AUTHORIZATION':('shield-alert','#C47F17','Wymagana zgoda USB. Odblokuj telefon i zaakceptuj połączenie.'),
    'CONNECTING':('loader-circle','#2878B5','Łączę z telefonem…'),
    'CONNECTED':('smartphone','#25835B','Telefon połączony. Aplikacja ALPR odpowiada.'),
    'CURRENT_FRAME':('camera','#25835B','Odebrano obraz kamery.'),
    'CAMERA_WARNING':('triangle-alert','#C47F17','Kamera nie jest dostępna. Otwórz podgląd kamery w aplikacji ALPR i ponów pobranie obrazu.'),
    'FRAME_ERROR':('triangle-alert','#C47F17','Nie pobrano poprawnego obrazu. Ponów pobranie z menu ikony.'),
    'RUNNING':('scan-line','#25835B','Trwa analiza na telefonie.'),
    'SAVING':('save','#2878B5','Telefon kończy przetwarzanie i zapis wyników.'),
    'STATION_NOT_READY':('smartphone','#25835B','Telefon połączony. Aplikacja ALPR odpowiada.'),
    'WAITING_FRAME':('smartphone','#25835B','Telefon gotowy. Czekam na obraz aktualnej fotografii.'),
    'TRANSPORT_ERROR':('usb','#C47F17','Telefon podłączony. Nie otrzymano odpowiedzi aplikacji ALPR.'),
}

def pixel_size(scale):return min(SIZES,key=lambda s:abs(s-24*float(scale)))

@lru_cache(maxsize=48)
def pictogram(state,color=None,size=24):
    # color is retained for old callers; the fixed requested palette is in PNG.
    name=ICONS.get(state,ICONS['UNAVAILABLE'])[0]
    return base64.b64encode((ASSETS/f'png{size}'/(name+'.png')).read_bytes()).decode('ascii')

def fields(value):
    phase=value.get('phase','OFFLINE');health=value.get('health') or {};usb=health.get('usb_state')
    native=(value.get('native') or {}) if value.get('native_current',True) else {}
    if usb=='unauthorized':state='AUTHORIZATION'
    elif usb in ('absent','offline'):state='UNAVAILABLE'
    elif phase=='CONNECTING':state='CONNECTING'
    elif not value.get('connected'):state='USB_ONLY' if usb=='device' else 'UNAVAILABLE'
    elif native.get('finalizing'):state='SAVING'
    elif native.get('running'):state='RUNNING'
    elif native.get('pending_start'):state='CONNECTING'
    elif health.get('application')=='unreachable':state='USB_ONLY'
    elif health.get('camera_ready') is False and not str(health.get('camera_reason','')).startswith('NO_FRESH_CAMERA_FRAME'):state='CAMERA_WARNING'
    elif value.get('frame_error'):state='FRAME_ERROR'
    elif phase in ('ERROR','TRANSPORT_ERROR','FAILED','UNCERTAIN'):state='TRANSPORT_ERROR'
    elif value.get('frame_current',value.get('frame_ready') and phase=='READY'):state='CURRENT_FRAME'
    elif value.get('request_active',phase=='WAITING'):state='WAITING_FRAME'
    else:state='CONNECTED'
    name,color,message=ICONS[state]
    if value.get('connected') and state not in ('RUNNING','SAVING','TRANSPORT_ERROR','USB_ONLY'):
        if state=='CONNECTED':
            message+=' Brak aktywnego pobierania obrazu.'
        if value.get('frame_age_seconds') is not None:
            message+=f" Ostatni obraz: {value['frame_age_seconds']} s temu."
            if value.get('frame_state')=='SUPERSEDED':message+=' Nie potwierdza bieżącej fotografii.'
            elif value.get('frame_state')=='STALE':message+=' To zapisany obraz; odśwież go, aby zobaczyć bieżący kadr.'
        elif state in ('CONNECTED','WAITING_FRAME'):message+=' Nie odebrano jeszcze obrazu.'
    if state=='FRAME_ERROR':message+=' '+value['frame_error']
    if value.get('manual_disconnect') and usb=='device':message='Podgląd rozłączony. Kliknij ikonę, aby połączyć telefon.'
    if value.get('recording_uncertain'):message+=' Zakończenie przerwanej analizy nie zostało potwierdzone; nie rozpoczynaj kolejnej.'
    elif health.get('native_state_known') is False:message+=' Telefon nie potwierdził stanu analizy. START pozostaje wstrzymany.'
    return dict(icon_state=state,icon_name=name,icon_color=color,icon_png=pictogram(state),
        icon_pngs={str(n):pictogram(state,size=n) for n in SIZES},message=message)
