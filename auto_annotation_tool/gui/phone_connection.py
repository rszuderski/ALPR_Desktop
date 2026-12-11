"""One USB owner, compact toolbar projections and native session orchestration."""
from concurrent.futures import Future, ThreadPoolExecutor
import queue
import threading
import time
import base64,io
import tkinter as tk
from tkinter import ttk, filedialog

from ..ranking.usb_phone import Adb, find_adb, PhoneError,PhoneUnavailable
from ..ranking.station_geometry import StationNotReady
from ..ranking.usb_preview import PreviewController
from ..ranking.usb_preview_ipc import PreviewBridge
from . import mobile_import_preferences as prefs


def owner_for(widget):
    root=widget._root()
    owner=getattr(root,'_alpr_phone_connection',None)
    if owner is None:
        owner=PhoneConnection(root);root._alpr_phone_connection=owner
    return owner


def open_from_desktop(widget):return owner_for(widget).connect_default()


def require_session_finalized(control):
    """Closing a finalized PARTIAL archive is safe; it is still not a valid run."""
    if control is None or not control.started or control.phase=='FINALIZED':return
    proof=control.command('status');native=proof.get('native',{})
    from ..ranking.usb_experiment import native_idle
    if native.get('finalized') is True and native_idle(native):return proof
    raise PhoneError('Telefon nie potwierdził zakończenia i zamknięcia zapisu sesji '+str(control.native_id)+'. Desktop pozostaje otwarty. Przywróć połączenie, poczekaj na zapis telefonu i ponów zamknięcie.')


class PhoneConnection:
    def __init__(self,root):
        self.root=root;self.dialog=None;self.queue=queue.SimpleQueue();self.stopped=False;self.closing=False
        self.controls=ThreadPoolExecutor(max_workers=1,thread_name_prefix='usb-controls')
        self.health_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='usb-health')
        self.controller=PreviewController(self._draw,self._close_tv)
        self.bridge=PreviewBridge(self.controller,lambda:self.post(self.connect_default),
            action=lambda name:self.post(lambda:self.action(name)),station_selected=lambda value:self.post(lambda:self.station_selected(value)))
        self.station_binding=None;self.station_serial=None;self.icon_images={}
        self.icons=[];self.experiment=None;self.experiment_future=None
        self.status=tk.StringVar(value=self.controller.snapshot()['message']);self.device=tk.StringVar();self.rows=[]
        store=prefs.session();self.adb_path=store.get('usb_preview','adb_path','') if store else ''
        self.serial=store.get('usb_preview','serial','') if store else ''
        self.auto_reconnect=True;self.reconnect_after=0.;self.health_epoch=0;self.recover_pending=False
        self.busy=False;self.last_probe=0;self.probe_pending=False;self._poll_id=self.root.after(50,self._poll)
        self.root.bind('<Destroy>',self._root_destroyed,add='+')
        from ..ranking import sorter_bridge
        sorter_bridge.set_preview_owner(self.bridge.environment)

    def post(self,call):
        future=Future();self.queue.put((call,future));return future

    def station_required(self):
        app=getattr(self.root,'_alpr_final_presentation',None)
        return bool(app and (getattr(app,'calibration_active',False) or getattr(app,'research_mode',False)))

    def target_serial(self):
        return (self.station_serial or self.serial) if self.station_required() else (self.serial or self.station_serial)

    def _draw(self,scene,current):
        def draw():
            if self.closing or getattr(self.root,'_alpr_tools_closing',False) or not current():raise PhoneError('Podgląd został zakończony podczas zamykania Desktopu.')
            from .final180_tv import open_from_desktop
            app=getattr(self.root,'_alpr_final_presentation',None)
            if app is None or app.closed:app=open_from_desktop(self.root,activate=False)
            if not current():raise PhoneError('Anulowano nieaktualny podgląd.')
            return app.show_usb_preview(scene)
        return self.post(draw).result(timeout=15)

    def _close_tv(self):
        if self.stopped:return
        def close():
            app=getattr(self.root,'_alpr_final_presentation',None)
            if app is not None and not app.closed and getattr(app,'display_state',None) not in ('PHOTO_PREVIEW','CALIBRATION'):app.close_usb_preview()
        return self.post(close).result(timeout=15)

    def _poll(self):
        if self.stopped:return
        for _ in range(20):
            try:call,future=self.queue.get_nowait()
            except queue.Empty:break
            if future.cancelled():continue
            try:future.set_result(call())
            except Exception as exc:future.set_exception(exc)
        state=self.controller.snapshot()
        for button,tip in list(self.icons):
            if not button.winfo_exists():self.icons.remove((button,tip));continue
            self._paint_icon(button,state);tip.set(state['message'])
        if not self.busy:self.status.set(state['message'])
        if self.dialog and self.dialog.winfo_exists():
            self.connect_btn.configure(text='Rozłącz' if state['connected'] else 'Połącz',state='disabled' if self.busy else 'normal')
        if state['connection_epoch']!=self.health_epoch:
            self.health_epoch=state['connection_epoch']
            app=getattr(self.root,'_alpr_final_presentation',None)
            station=getattr(app,'station_window',None)
            panel=getattr(station,'photometry_panel',None)
            if panel:panel.connection_changed(state)
        gate=(state['connected'],state.get('camera_available'),state['recording_uncertain'])
        if gate!=getattr(self,'_last_gate',None):
            self._last_gate=gate
            app=getattr(self.root,'_alpr_final_presentation',None)
            if app is not None and not app.closed:
                app.refresh_plan()
                station=getattr(app,'station_window',None)
                if station:station.update_accept()
        # Presence monitoring must not wait behind image transfer / measurement
        # jobs in the control queue. It never requests images or starts analysis.
        serial=self.target_serial()
        if not self.closing and serial and not self.probe_pending and time.monotonic()-self.last_probe>2:
            self.last_probe=time.monotonic();self.probe_pending=True
            def probe():
                try:
                    result=self.controller.poll_health(find_adb(self.adb_path),serial,heartbeat=not self.busy)
                    if result=='RECONNECT':self.post(self._recover_connection)
                except (PhoneError,OSError) as exc:
                    self.controller.transport_lost('unknown','Nie można sprawdzić telefonu. Sprawdź przewód i ustawienia połączenia.')
                finally:self.probe_pending=False
            self.health_worker.submit(probe)
        self._poll_id=self.root.after(50,self._poll)

    def _background(self,work,done=None):
        if self.busy or self.closing or getattr(self.root,'_alpr_tools_closing',False):return
        self.busy=True
        def run():
            try:
                value=work()
                if done:self.post(lambda:done(value))
            except Exception as exc:
                message=str(exc)
                phase='STATION_NOT_READY' if isinstance(exc,StationNotReady) else 'OFFLINE' if isinstance(exc,PhoneUnavailable) else 'ERROR'
                self.post(lambda:self._error(message,phase))
            finally:self.post(lambda:setattr(self,'busy',False))
        self.controls.submit(run)

    def _error(self,message,phase='ERROR'):
        with self.controller.condition:self.controller.state.update(message=message,phase=phase)
        self.status.set(message)

    def _paint_icon(self,button,state):
        from PIL import Image,ImageTk
        from ..ranking.usb_indicator import pixel_size
        size=pixel_size(button.winfo_fpixels('1i')/96);key=(state['icon_state'],size)
        if key not in self.icon_images:
            raw=state['icon_pngs'][str(size)]
            with Image.open(io.BytesIO(base64.b64decode(raw))) as image:
                self.icon_images[key]=ImageTk.PhotoImage(image,master=self.root)
        button.configure(text='',image=self.icon_images[key],width=size+8,height=size+4);button.icon_state=state['icon_state']

    def station_selected(self,value):
        if self.closing or getattr(self.root,'_alpr_tools_closing',False):return
        if self.busy or self.controller.snapshot().get('controlled'):
            raise StationNotReady('Trwa pomiar lub ustawianie aparatu. Poczekaj na jego zakończenie przed zmianą projektu stanowiska.')
        from ..ranking import station_geometry
        from .final180_tv import open_from_desktop
        previous_binding=self.station_binding;self.station_binding=value
        self.station_serial=None
        try:
            profile=station_geometry.bound_profile(value)
            if previous_binding!=value:
                with self.controller.condition:self.controller.station_verified=None;self.controller.station_reason=''
            self.station_serial=(profile.get('device_identity') or {}).get('adb_serial')
            app=getattr(self.root,'_alpr_final_presentation',None)
            if app is None or app.closed:
                app=open_from_desktop(self.root,activate=False)
            app.bind_station(value)
            # Restoring a project never replaces the selected photograph with
            # a technical chart. Only explicit calibration owns that surface.
        except (ValueError,OSError) as exc:self._error(str(exc),'STATION_NOT_READY')
        # One request on project restoration, never a recurrent reconnect or scan.
        self.connect_default()

    def toolbar_icon(self,parent):
        from .photo_presentation_layout import detail_tooltip
        button=tk.Button(parent,text='',command=lambda:self.icon_click(button),font=('Segoe UI',9,'bold'),
            relief='flat',borderwidth=1,highlightthickness=0,padx=5,pady=0,bg='#eef1ef',activebackground='#dde8e1',cursor='hand2',takefocus=True)
        button.bind('<Button-3>',lambda _e:self.show())
        tip=tk.StringVar(master=parent,value=self.status.get());detail_tooltip(button,tip)
        self._paint_icon(button,self.controller.snapshot())
        self.icons.append((button,tip));return button

    def icon_click(self,button):
        if not self.controller.snapshot()['connected']:self.connect_default();return
        menu=tk.Menu(button,tearoff=False)
        app=getattr(self.root,'_alpr_final_presentation',None);station=getattr(app,'station_window',None)
        panel=getattr(station,'photometry_panel',None)
        calibration_preview=bool(panel and panel.active and not station.operation_in_progress())
        enabled=not self.controller.snapshot().get('controlled') or calibration_preview
        menu.add_command(label='Ponów podgląd',command=lambda:self.action('retry'),state='normal' if enabled else 'disabled')
        menu.add_command(label='Rozłącz',command=lambda:self.action('disconnect'),state='normal' if enabled else 'disabled')
        menu.add_separator();menu.add_command(label='Ustawienia zaawansowane konektora…',command=self.show)
        try:menu.tk_popup(button.winfo_rootx(),button.winfo_rooty()+button.winfo_height())
        finally:menu.grab_release()

    def action(self,name):
        if name=='advanced':return self.show()
        if name=='connect':return self.connect_default()
        if self.controller.snapshot().get('controlled'):
            app=getattr(self.root,'_alpr_final_presentation',None);station=getattr(app,'station_window',None)
            panel=getattr(station,'photometry_panel',None)
            if not panel or not panel.active or station.operation_in_progress():
                self.status.set('Trwa pomiar lub analiza. Poczekaj na wynik albo użyj Zatrzymaj w Wyświetlarce.');return
            if name=='retry':
                if panel.busy:panel.pending_manual_frame=True
                else:panel.refresh_preview()
                return
            if name=='disconnect' and self.busy:
                panel._cancel_preview();self.root.after(100,lambda:self.action(name));return
        if name=='disconnect':
            self.auto_reconnect=False;self._background(self.controller.disconnect)
        elif name=='retry':
            def retry():
                if self.controller.channel:self.controller.channel.camera_explicit_retry=True
                if self.controller.photometry_verified is False:self.restore_station_camera()
                self.controller.retry()
            self._background(retry)

    def restore_station_camera(self):
        app=getattr(self.root,'_alpr_final_presentation',None)
        if not app or not getattr(app,'calibration_active',False):return
        from pathlib import Path
        import json,time
        from ..ranking import station_geometry,station_photometry
        if not self.station_binding:return
        profile=station_geometry.bound_profile(self.station_binding)
        if not profile.get('photometry'):return
        self.controller.pause_for_station_measurement()
        try:
            scene=station_photometry.scene(self.station_binding)
            self._draw(scene,lambda:not self.stopped)
            result=station_photometry.restore_camera(self.controller.channel,profile,scene=scene)
            if not result:raise StationNotReady('Brak potwierdzenia fotometrii stanowiska.')
            self.controller.photometry_verified=True
        except Exception as exc:
            self.controller.photometry_verified=False
            if isinstance(exc,station_photometry.CameraCommandError):
                directory=Path(self.station_binding['path']).parent/'photometry'/'restoration_attempts'
                directory.mkdir(parents=True,exist_ok=True)
                (directory/(str(time.time_ns())+'.json')).write_text(json.dumps(dict(status='N/A',action=exc.action,
                    observations=exc.observations,station_sha256=profile['sha256']),indent=2),encoding='utf-8')
            raise
        finally:self.controller.finish_station_measurement()

    def connect_default(self):
        if self.busy or self.controller.snapshot()['connected']:return
        self.auto_reconnect=True
        def work():
            path=find_adb(self.adb_path);rows=Adb(path).devices()
            ready=[r for r in rows if r['state']=='device']
            expected=self.target_serial()
            chosen=next((r for r in ready if r['serial']==expected),None)
            if chosen is None and not self.station_required() and len(ready)==1:chosen=ready[0]
            if chosen is None:raise PhoneError('Brak jednego gotowego telefonu. Sprawdź kabel i zgodę USB albo wybierz urządzenie w ustawieniach zaawansowanych konektora.')
            self.controller.connect(path,chosen['serial'])
            app=getattr(self.root,'_alpr_final_presentation',None)
            panel=getattr(getattr(app,'station_window',None),'photometry_panel',None)
            if not panel or not getattr(panel,'reconnect_preview',False):self.restore_station_camera()
            return path,chosen['serial']
        def done(value):
            self.adb_path,self.serial=value;self._remember()
            if self.station_binding:
                app=getattr(self.root,'_alpr_final_presentation',None)
                try:
                    if app is not None and not app.closed:app.bind_station(self.station_binding)
                except (OSError,ValueError) as exc:self._error(str(exc),'STATION_NOT_READY')
            app=getattr(self.root,'_alpr_final_presentation',None)
            panel=getattr(getattr(app,'station_window',None),'photometry_panel',None)
            if panel and getattr(panel,'reconnect_preview',False):self.root.after(100,panel.resume_connection)
        self.controller.state.update(phase='CONNECTING',message='Łączę z zapamiętanym lub jedynym dostępnym telefonem…')
        self._background(work,done)

    def _recover_connection(self):
        if (self.closing or self.stopped or self.busy or self.recover_pending or not self.auto_reconnect
                or self.controller.channel is not None or time.monotonic()<self.reconnect_after):return
        serial=self.target_serial()
        if not serial:return
        self.recover_pending=True;self.reconnect_after=time.monotonic()+10
        with self.controller.condition:self.controller.state.update(phase='CONNECTING',message='Przywracam połączenie z telefonem…')
        def work():
            from ..ranking.usb_experiment import ExperimentControl,native_idle
            known=self.controller.native_observed
            safe=not self.controller.recording_uncertain and not any(known.get(k) for k in ('running','pending_start','finalizing'))
            self.controller.connect(find_adb(self.adb_path),serial,activate=safe)
            # Do not let a successful transport handshake stand in for the
            # native session state. Reconnection is never a new START.
            proof=ExperimentControl(self.controller,'USB_RECOVERY_OBSERVATION').command('preflight')
            native=proof.get('native',{})
            if not native_idle(native):
                with self.controller.condition:self.controller.blocked=True
                return False
            if self.controller.recording_uncertain:return False
            app=getattr(self.root,'_alpr_final_presentation',None)
            panel=getattr(getattr(app,'station_window',None),'photometry_panel',None)
            if panel and getattr(panel,'reconnect_preview',False):return True
            self.restore_station_camera()
            self.controller.retry()
            return True
        def done(ready):
            self.recover_pending=False
            if not ready:return
            app=getattr(self.root,'_alpr_final_presentation',None)
            panel=getattr(getattr(app,'station_window',None),'photometry_panel',None)
            if panel and getattr(panel,'reconnect_preview',False):
                self.root.after(100,panel.resume_connection)
        def guarded():
            try:return work()
            finally:self.post(lambda:setattr(self,'recover_pending',False))
        self._background(guarded,done)

    def show(self):
        if self.dialog and self.dialog.winfo_exists():self.dialog.deiconify();self.dialog.lift();return self.dialog
        self.dialog=tk.Toplevel(self.root);self.dialog.title('Ustawienia zaawansowane konektora');self.dialog.geometry('650x235');self.dialog.minsize(520,220)
        body=ttk.Frame(self.dialog,padding=18);body.pack(fill='both',expand=True);body.columnconfigure(0,weight=1)
        ttk.Label(body,text='Telefon USB i Android SDK',font=('Segoe UI',12,'bold')).grid(row=0,column=0,columnspan=2,sticky='w',pady=(0,12))
        self.combo=ttk.Combobox(body,textvariable=self.device,state='readonly',width=48);self.combo.grid(row=2,column=0,sticky='ew')
        self.combo.bind('<<ComboboxSelected>>',lambda _e:self._select_device())
        ttk.Button(body,text='Odśwież',command=self.refresh).grid(row=2,column=1,padx=(8,0))
        self.connect_btn=ttk.Button(body,text='Połącz',command=self.toggle);self.connect_btn.grid(row=3,column=0,sticky='w',pady=12)
        ttk.Button(body,text='Wskaż adb.exe…',command=self.choose_adb).grid(row=3,column=1)
        label=ttk.Label(body,textvariable=self.status,wraplength=590);label.grid(row=4,column=0,columnspan=2,sticky='ew')
        label.bind('<Configure>',lambda e:label.configure(wraplength=max(150,e.width)))
        self.refresh();return self.dialog

    def _select_device(self):
        index=self.combo.current()
        if 0<=index<len(self.rows):self.serial=self.rows[index]['serial'];self._remember()

    def refresh(self):
        def work():return Adb(self.adb_path).devices()
        def done(rows):
            self.rows=rows
            labels=[f"{r['model']} · {r['serial']} · "+{'device':'gotowy','unauthorized':'brak zgody USB','offline':'offline'}.get(r['state'],r['state']) for r in rows]
            if self.dialog and self.dialog.winfo_exists():self.combo.configure(values=labels)
            index=next((i for i,r in enumerate(rows) if r['serial']==self.serial),0)
            self.device.set(labels[index] if labels else 'Brak telefonu USB')
            if not rows:self._error('Podłącz A12 kablem z transmisją danych i zaakceptuj debugowanie USB.')
        self._background(work,done)

    def choose_adb(self):
        path=filedialog.askopenfilename(parent=self.dialog,title='ADB z Android SDK Platform-Tools',filetypes=[('ADB','adb.exe')])
        if path:self.adb_path=find_adb(path);self._remember();self.refresh()

    def _remember(self):
        store=prefs.session()
        if store:store.set('usb_preview','adb_path',self.adb_path);store.set('usb_preview','serial',self.serial);store.save_session()

    def toggle(self):
        if self.controller.snapshot().get('controlled'):self._error('Trwa eksperyment — użyj STOP.');return
        if self.controller.snapshot()['connected']:
            self.auto_reconnect=False;self._background(self.controller.disconnect);return
        index=self.combo.current()
        if not 0<=index<len(self.rows):self._error('Wybierz dostępny telefon USB.');return
        if self.station_required() and self.station_serial and self.rows[index]['serial']!=self.station_serial:
            self._error('Wybrany telefon nie odpowiada profilowi stanowiska.','STATION_NOT_READY');return
        self.serial=self.rows[index]['serial']
        self.auto_reconnect=True
        try:self.adb_path=find_adb(self.adb_path);self._remember()
        except Exception as exc:self._error(str(exc));return
        self.status.set('Łączę z aplikacją telefonu…')
        self._background(lambda:self.controller.connect(self.adb_path,self.serial))

    def before_experiment(self,continue_start,on_error,*,require_calibration=True):
        if self.controller.snapshot().get('controlled'):
            on_error('Kanał telefonu jest zajęty. Zakończ pomiar stanowiska lub bieżącą sesję.');return True
        if require_calibration and self.controller.station_verified is False:
            on_error('Badanie nie zostało uruchomione. '+self.controller.station_reason+' Otwórz „Kalibracja stanowiska” i sprawdź aktualny pomiar.');return True
        if not self.controller.must_drain:return False
        if self.busy:on_error('Trwa zmiana połączenia telefonu. Poczekaj i ponów START.');return True
        def work():
            try:
                if require_calibration:self.controller.stop_for_experiment()
                else:self.controller.stop_for_experiment(require_calibration=False)
            except Exception as exc:
                message=str(exc);self.post(lambda:on_error(message));return False
            return True
        self._background(work,lambda ok:continue_start() if ok else None)
        return True

    def start_experiment(self,pc_run_id,minimum_seconds,on_ready,on_end,record,on_fault=lambda _:None,expected_camera=None,require_calibration=True):
        from ..ranking.usb_experiment import ExperimentControl
        if self.experiment_future and not self.experiment_future.done():raise PhoneError('START już trwa.')
        if self.busy:raise PhoneError('Poczekaj na zakończenie zmiany połączenia USB.')
        if self.controller.snapshot().get('controlled'):raise PhoneError('Kanał telefonu jest już zajęty; zakończ pomiar stanowiska.')
        if not self.controller.snapshot()['connected']:raise PhoneError('Połącz telefon ikoną USB przed START.')
        control=ExperimentControl(self.controller,pc_run_id,record=record,expected_camera=expected_camera,require_calibration=require_calibration);self.experiment=control
        self.experiment_future=Future()
        with self.controller.condition:self.controller.state.update(controlled=True,phase='STARTING',message='USB · przygotowanie natywnej sesji telefonu…')
        def work():
            error=None;result=None
            try:
                ready=control.start(minimum_seconds)
                if not self.post(lambda:on_ready(ready)).result(timeout=10):raise PhoneError('Anulowano pokaz przed pierwszą ekspozycją.')
                with self.controller.condition:self.controller.state.update(phase='RUNNING',message='USB · trwa natywna analiza telefonu; podgląd obrazów zatrzymany.')
                while not control.stop_requested.wait(.5):control.monitor()
            except Exception as exc:
                error=str(exc);control.request_stop(failure=True);message=error
                self.post(lambda:on_fault(message))
            try:result=control.stop()
            except Exception as exc:error=(error+'; ' if error else '')+str(exc)
            with self.controller.condition:self.controller.state.update(controlled=False,phase='ERROR' if error else 'CONTROL',
                message=('Zakończenie telefonu niepotwierdzone: '+error) if error else 'USB · zapis telefonu sfinalizowany. Podgląd można ponowić z menu ikony.')
            try:record(dict(action='outcome',result=result,error=error,complete=error is None and bool(result) and result.get('phase')=='FINALIZED'))
            except Exception as exc:
                error='Nie zapisano potwierdzenia USB: '+str(exc)
                with self.controller.condition:self.controller.state.update(phase='ERROR',message=error)
            self.post(lambda:on_end(result,error));self.experiment_future.set_result(dict(result=result,error=error))
        threading.Thread(target=work,name='usb-native-experiment',daemon=True).start()
        return control

    def shutdown(self):
        self.closing=True
        if self.probe_pending or self.recover_pending:return False
        if self.experiment_future and not self.experiment_future.done():
            self.experiment.request_stop(failure=True);return False
        if getattr(self,'closing_future',None):
            if not self.closing_future.done():return False
            try:self.closing_future.result()
            except Exception:
                self.closing_future=None;self.closing=False;raise
            return True
        # Tk continues dispatching while the worker drains transport and TV.
        def finish():
            require_session_finalized(self.experiment)
            self.controller.close()
            self.bridge.close()
        self.closing_future=self.controls.submit(finish)
        return False

    def finish_shutdown(self):
        if self.stopped:return
        self.stopped=True;self.root.after_cancel(self._poll_id)
        self.controls.shutdown(wait=False,cancel_futures=False)
        self.health_worker.shutdown(wait=False,cancel_futures=True)

    def _root_destroyed(self,event):
        if event.widget is not self.root or self.stopped:return
        self.stopped=True
        self.health_worker.shutdown(wait=False,cancel_futures=True)
        def close():
            try:self.controller.close()
            finally:self.bridge.close()
        self.controls.submit(close);self.controls.shutdown(wait=False,cancel_futures=False)
