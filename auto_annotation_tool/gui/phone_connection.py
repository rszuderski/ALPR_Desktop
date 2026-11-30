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


class PhoneConnection:
    def __init__(self,root):
        self.root=root;self.dialog=None;self.queue=queue.SimpleQueue();self.stopped=False
        self.controls=ThreadPoolExecutor(max_workers=1,thread_name_prefix='usb-controls')
        self.controller=PreviewController(self._draw,self._close_tv)
        self.bridge=PreviewBridge(self.controller,lambda:self.post(self.connect_default),
            action=lambda name:self.post(lambda:self.action(name)),station_selected=lambda value:self.post(lambda:self.station_selected(value)))
        self.station_binding=None;self.station_serial=None;self.icon_images={}
        self.icons=[];self.experiment=None;self.experiment_future=None
        self.status=tk.StringVar(value=self.controller.snapshot()['message']);self.device=tk.StringVar();self.rows=[]
        store=prefs.session();self.adb_path=store.get('usb_preview','adb_path','') if store else ''
        self.serial=store.get('usb_preview','serial','') if store else ''
        self.busy=False;self.last_probe=0;self.probe_pending=False;self._poll_id=self.root.after(50,self._poll)
        self.root.bind('<Destroy>',self._root_destroyed,add='+')
        from ..ranking import sorter_bridge
        sorter_bridge.set_preview_owner(self.bridge.environment)

    def post(self,call):
        future=Future();self.queue.put((call,future));return future

    def _draw(self,scene,current):
        def draw():
            if not current():raise PhoneError('Anulowano nieaktualny podgląd.')
            from .final180_tv import open_from_desktop
            app=getattr(self.root,'_alpr_final_presentation',None)
            if app is None or app.closed:app=open_from_desktop(self.root)
            if not current():raise PhoneError('Anulowano nieaktualny podgląd.')
            return app.show_usb_preview(scene)
        return self.post(draw).result(timeout=15)

    def _close_tv(self):
        if self.stopped:return
        def close():
            app=getattr(self.root,'_alpr_final_presentation',None)
            if app is not None and not app.closed:app.close_usb_preview()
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
        # Small protocol status only, never a camera/frame loop or folder scan.
        if state['connected'] and not state.get('controlled') and not self.busy and not self.probe_pending and time.monotonic()-self.last_probe>3:
            self.last_probe=time.monotonic();self.probe_pending=True;channel=self.controller.channel
            def probe():
                try:
                    value=channel.request_json('/v1/status')
                    if not value.get('active') or value.get('connection_id')!=channel.connection_id:raise PhoneError('Podgląd na telefonie został wyłączony.')
                except Exception as exc:
                    message=str(exc)
                    if self.controller.channel is channel:
                        try:self.controller.disconnect()
                        except Exception:pass
                        with self.controller.condition:self.controller.state.update(connected=False,phase='OFFLINE',message=message+' Połącz ponownie; wybór jest zachowany.')
                finally:self.probe_pending=False
            self.controls.submit(probe)
        self._poll_id=self.root.after(50,self._poll)

    def _background(self,work,done=None):
        if self.busy:return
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
        size=max(22,round(button.winfo_fpixels('1i')/96*22));key=(state['icon_state'],size)
        if key not in self.icon_images:
            with Image.open(io.BytesIO(base64.b64decode(state['icon_png']))) as image:
                self.icon_images[key]=ImageTk.PhotoImage(image.resize((size,size),Image.Resampling.LANCZOS),master=self.root)
        button.configure(text='',image=self.icon_images[key]);button.icon_state=state['icon_state']

    def station_selected(self,value):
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
                app=open_from_desktop(self.root);app.window.withdraw()
            app.bind_station(value)
            if app.usb_preview is None:app.show_station_preview(profile)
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
        enabled=not self.controller.snapshot().get('controlled')
        menu.add_command(label='Ponów podgląd',command=lambda:self.action('retry'),state='normal' if enabled else 'disabled')
        menu.add_command(label='Rozłącz',command=lambda:self.action('disconnect'),state='normal' if enabled else 'disabled')
        menu.add_separator();menu.add_command(label='Ustawienia zaawansowane konektora…',command=self.show)
        try:menu.tk_popup(button.winfo_rootx(),button.winfo_rooty()+button.winfo_height())
        finally:menu.grab_release()

    def action(self,name):
        if name=='advanced':return self.show()
        if name=='connect':return self.connect_default()
        if self.controller.snapshot().get('controlled'):
            self._error('Trwa sterowanie eksperymentem. Użyj STOP w Wyświetlarce.');return
        if name=='disconnect':self._background(self.controller.disconnect)
        elif name=='retry':
            def retry():
                if self.controller.photometry_verified is False:self.restore_station_camera()
                self.controller.retry()
            self._background(retry)

    def restore_station_camera(self):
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
            result=station_photometry.restore_camera(self.controller.channel,profile)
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
        def work():
            path=find_adb(self.adb_path);rows=Adb(path).devices()
            ready=[r for r in rows if r['state']=='device']
            expected=self.station_serial or self.serial
            chosen=next((r for r in ready if r['serial']==expected),None)
            if chosen is None and not self.station_serial and len(ready)==1:chosen=ready[0]
            if chosen is None:raise PhoneError('Brak jednego gotowego telefonu. Sprawdź kabel i zgodę USB albo wybierz urządzenie w ustawieniach zaawansowanych konektora.')
            self.controller.connect(path,chosen['serial'])
            self.restore_station_camera()
            return path,chosen['serial']
        def done(value):
            self.adb_path,self.serial=value;self._remember()
            if self.station_binding:
                app=getattr(self.root,'_alpr_final_presentation',None)
                try:
                    if app is not None and not app.closed:app.bind_station(self.station_binding)
                except (OSError,ValueError) as exc:self._error(str(exc),'STATION_NOT_READY')
        self.controller.state.update(phase='CONNECTING',message='Łączę z zapamiętanym lub jedynym dostępnym telefonem…')
        self._background(work,done)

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
        if self.controller.snapshot()['connected']:self._background(self.controller.disconnect);return
        index=self.combo.current()
        if not 0<=index<len(self.rows):self._error('Wybierz dostępny telefon USB.');return
        if self.station_serial and self.rows[index]['serial']!=self.station_serial:
            self._error('Wybrany telefon nie odpowiada profilowi stanowiska.','STATION_NOT_READY');return
        self.serial=self.rows[index]['serial']
        try:self.adb_path=find_adb(self.adb_path);self._remember()
        except Exception as exc:self._error(str(exc));return
        self.status.set('Łączę z aplikacją telefonu…')
        self._background(lambda:self.controller.connect(self.adb_path,self.serial))

    def before_experiment(self,continue_start,on_error):
        if self.controller.snapshot().get('controlled'):
            on_error('Kanał telefonu jest zajęty. Zakończ pomiar stanowiska lub bieżącą sesję.');return True
        if self.controller.station_verified is False:
            on_error('START wstrzymany. '+self.controller.station_reason+' Otwórz „Ustaw stanowisko → Geometria” i sprawdź aktualny pomiar.');return True
        if not self.controller.must_drain:return False
        if self.busy:on_error('Trwa zmiana połączenia telefonu. Poczekaj i ponów START.');return True
        def work():
            try:self.controller.stop_for_experiment()
            except Exception as exc:
                message=str(exc);self.post(lambda:on_error(message));return False
            return True
        self._background(work,lambda ok:continue_start() if ok else None)
        return True

    def start_experiment(self,pc_run_id,minimum_seconds,on_ready,on_end,record,on_fault=lambda _:None,expected_camera=None):
        from ..ranking.usb_experiment import ExperimentControl
        if self.experiment_future and not self.experiment_future.done():raise PhoneError('START już trwa.')
        if self.busy:raise PhoneError('Poczekaj na zakończenie zmiany połączenia USB.')
        if self.controller.snapshot().get('controlled'):raise PhoneError('Kanał telefonu jest już zajęty; zakończ pomiar stanowiska.')
        if not self.controller.snapshot()['connected']:raise PhoneError('Połącz telefon ikoną USB przed START.')
        control=ExperimentControl(self.controller,pc_run_id,record=record,expected_camera=expected_camera);self.experiment=control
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
        if self.experiment_future and not self.experiment_future.done():
            self.experiment.request_stop(failure=True);return False
        if getattr(self,'closing_future',None):return self.closing_future.done()
        # Tk continues dispatching while the worker drains transport and TV.
        self.closing_future=self.controls.submit(self.controller.close)
        return False

    def finish_shutdown(self):
        self.stopped=True;self.root.after_cancel(self._poll_id)
        self.controls.submit(self.bridge.close);self.controls.shutdown(wait=False,cancel_futures=False)

    def _root_destroyed(self,event):
        if event.widget is not self.root or self.stopped:return
        self.stopped=True
        def close():
            try:self.controller.close()
            finally:self.bridge.close()
        self.controls.submit(close);self.controls.shutdown(wait=False,cancel_futures=False)
