"""USB command coordinator for the existing Android session and TV run.

No acquisition clock, exposure assignment, scorer or session writer lives here.
An acknowledgement is control evidence only; QR remains authoritative.
"""
import threading
import time
import uuid
from .usb_phone import PhoneError

PROTOCOL='alpr.usb_experiment.v1'


def native_idle(native):
    """Unknown/missing activity is not a confirmation that writing has ended."""
    return all(native.get(key) is False for key in ('running','pending_start','finalizing'))


class ExperimentControl:
    def __init__(self,preview,pc_run_id,*,record=lambda _:None,clock=time.monotonic,wait=None,expected_camera=None,require_calibration=True):
        self.preview=preview;self.pc_run_id=pc_run_id;self.control_id=uuid.uuid4().hex
        self.record=record;self.clock=clock;self.wait=wait or time.sleep
        self.stop_requested=threading.Event();self.failure=False;self.started=False;self.native_id=''
        self.channel=preview.channel;self.phase='IDLE';self.last_phase=None;self.command_lock=threading.Lock()
        self.expected_camera=expected_camera
        self.require_calibration=require_calibration

    def request_stop(self,failure=False):
        self.failure|=failure;self.stop_requested.set()

    def command(self,action,**fields):
        current=self.preview.channel
        if current is None:raise PhoneError('Utracono połączenie sterujące. Zakończenie niepotwierdzone.')
        replacing=current is not self.channel
        if replacing:
            # Recover only observation / STOP of the already owned native run.
            # A matching transport or PID alone never establishes its identity.
            if (action not in ('status','stop') or not self.started or not self.native_id or self.channel is None
                    or current.serial!=self.channel.serial):
                raise PhoneError('Utracono połączenie sterujące. Zakończenie niepotwierdzone.')
            if action=='stop':self.command('status');replacing=False
        body=dict(command_id=uuid.uuid4().hex,control_session_id=self.control_id,pc_run_id=self.pc_run_id,**fields)
        if action!='status':self.record(dict(action=action,request=body,status='INTENT',purpose='CONTROL_NOT_ACQUISITION_TIME'))
        answer=current.request_json('/v1/experiment/'+action,body)
        if answer.get('protocol')!=PROTOCOL or answer.get('acknowledged') is not True or any(answer.get(k)!=body[k] for k in ('command_id','control_session_id','pc_run_id')):
            raise PhoneError('Nie otrzymano zgodnego potwierdzenia komendy '+action+'.')
        if hasattr(self.preview,'observe_native'):self.preview.observe_native(answer.get('native',{}))
        # PREFLIGHT reports the last native session, not ownership of a future
        # START. The technical flow checks twice, including after image drain.
        if action!='preflight':
            if self.native_id and answer.get('native_session_id')!=self.native_id:raise PhoneError('Telefon zmienił sesję badawczą.')
            if answer.get('native_session_id'):self.native_id=answer['native_session_id']
        if replacing:self.channel=current
        if action!='status' or answer.get('phase')!=self.last_phase:
            self.record(dict(action=action,request=body,response=answer,pc_observed_monotonic=self.clock(),purpose='CONTROL_NOT_ACQUISITION_TIME'))
        self.last_phase=answer.get('phase');return answer

    def start(self,minimum_seconds=0,*,technical_ticket=None):
        with self.command_lock:
            if getattr(self.preview,'recording_uncertain',False):raise PhoneError('Zakończenie poprzedniej analizy nie zostało potwierdzone. Sprawdź zapis jej sesji przed nowym START.')
            if self.started:raise PhoneError('START został już wysłany dla tego pokazu.')
            if self.stop_requested.is_set():raise PhoneError('Anulowano START.')
            def preflight():
                deadline=self.clock()+6
                while True:
                    answer=self.command('preflight');n=answer.get('native',{})
                    if (technical_ticket is None or n.get('can_start') is True or self.clock()>=deadline
                            or not str(n.get('reason','')).startswith(('NO_FRESH_CAMERA_FRAME','CAMERA_NOT_READY'))):return answer
                    if self.stop_requested.is_set():raise PhoneError('Anulowano START.')
                    # Wait for the unchanged native freshness criterion. These
                    # are observations only, never repeated START commands.
                    self.wait(.15)
            proof=preflight();native=proof.get('native',{})
            # Preflight is not ownership; native id here may belong to an older run.
            self.native_id=''
            if native.get('can_start') is not True:raise PhoneError('Telefon niegotowy: '+native.get('reason','brak dowodu gotowości'))
            if not native_idle(native):raise PhoneError('Telefon nie potwierdził zakończenia poprzedniej analizy i zapisu. Nie uruchomiono eksperymentu.')
            self.check_camera(native)
            if native.get('timer_enabled') and native.get('timer_seconds',0)<minimum_seconds+60:
                raise PhoneError('Timer telefonu jest krótszy niż pokaz z rezerwą na gotowość. Zmień go w natywnych ustawieniach telefonu.')
            configuration=native.get('configuration_id')
            if not configuration:raise PhoneError('Brak identyfikatora konfiguracji telefonu.')
            if technical_ticket is None:
                if self.require_calibration:self.preview.stop_for_experiment()
                else:self.preview.stop_for_experiment(require_calibration=False)
            else:
                # The calibration board needs native MT before its H can be
                # accepted. Only a sealed, empty TEST_ONLY board may use this
                # route. All native START/readiness/STOP checks below are shared.
                from . import station_geometry as geometry,final180_markers as markers
                geometry.check_seal(technical_ticket)
                manifest=technical_ticket['manifest'];identity=technical_ticket['identity']
                if (technical_ticket.get('purpose')!='TEST_ONLY_NO_RESEARCH_PHOTOS' or manifest.get('exposures')!=[]
                        or manifest.get('layout')!=markers.layout_f3(1920,1080)
                        or identity.get('token')!=markers.payload(manifest,identity['manifest_sha256'],identity['technical_id'],'TEST_ONLY','T',test_only=True)
                        or not getattr(self.preview,'state',{}).get('controlled')):
                    raise PhoneError('Próba MT wymaga własnej planszy technicznej i zarezerwowanego kanału kalibracji. Nie uruchomiono analizy.')
                # Keep the board on TV and keep the USB control channel open.
                self.channel.pause_images()
                drained=preflight().get('native',{})
                if drained.get('can_start') is not True:raise PhoneError('Telefon niegotowy: '+drained.get('reason','brak bieżącej klatki'))
                if drained.get('configuration_id')!=configuration:raise PhoneError('Konfiguracja telefonu zmieniła się podczas przygotowania próby. Nie wysłano START.')
                self.check_camera(drained)
            if self.stop_requested.is_set():raise PhoneError('Anulowano START.')
            self.started=True
            self.command('start',configuration_id=configuration)
            deadline=self.clock()+125
            while self.clock()<deadline:
                if self.stop_requested.is_set():raise PhoneError('Anulowano START.')
                proof=self.command('status');phase=proof.get('phase')
                if phase=='RUNNING':
                    n=proof.get('native',{})
                    if not self.native_id or n.get('analysis_ready') is not True or not n.get('first_admitted_source_sequence') or not n.get('first_admitted_source_timestamp_nanos'):
                        raise PhoneError('Brak potwierdzonej klatki aktywnej sesji Androida.')
                    self.check_camera(n)
                    self.phase='RUNNING';return proof
                if phase not in ('STARTING',):raise PhoneError('START niepotwierdzony: '+str(phase)+' '+proof.get('failure',''))
                self.wait(.5)
            raise PhoneError('Przekroczono czas oczekiwania na gotowość analizy telefonu.')

    def check_camera(self,native):
        if self.expected_camera is None:return
        from .station_geometry import camera_identity
        try:actual=camera_identity(native.get('camera_observation',{}).get('source_geometry'))
        except (ValueError,AttributeError):raise PhoneError('Telefon nie potwierdził pełnej geometrii CameraX.') from None
        if actual!=camera_identity(self.expected_camera):raise PhoneError('Geometria CameraX nie odpowiada zapisanemu stanowisku.')

    def monitor(self):
        proof=self.command('status')
        if proof.get('phase')!='RUNNING' or proof.get('native',{}).get('running') is not True:
            raise PhoneError('Analiza telefonu przestała działać: '+str(proof.get('phase')))
        return proof

    def stop(self):
        if not self.started:return dict(phase='NOT_STARTED')
        proof=self.command('stop',failure=self.failure)
        deadline=self.clock()+180
        while True:
            phase=proof.get('phase');n=proof.get('native',{})
            if phase=='FINALIZED' and n.get('finalized') is True and n.get('recording_complete') is True and native_idle(n):
                self.phase='FINALIZED';return proof
            if phase not in ('STOPPING',):raise PhoneError('Zapis telefonu niepotwierdzony: '+str(phase)+' '+proof.get('failure',''))
            if self.clock()>=deadline:raise PhoneError('Minął czas finalizacji zapisu telefonu. Zakończenie niepotwierdzone.')
            self.wait(.5);proof=self.command('status')
