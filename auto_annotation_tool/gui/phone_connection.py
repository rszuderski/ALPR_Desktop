"""Shared native Desktop phone connection dialog and Tk dispatch adapter."""
from concurrent.futures import Future, ThreadPoolExecutor
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog

from ..ranking.usb_phone import Adb, find_adb, PhoneError
from ..ranking.usb_preview import PreviewController
from ..ranking.usb_preview_ipc import PreviewBridge
from . import mobile_import_preferences as prefs


def owner_for(widget):
    root=widget._root()
    owner=getattr(root,'_alpr_phone_connection',None)
    if owner is None:
        owner=PhoneConnection(root);root._alpr_phone_connection=owner
    return owner


def open_from_desktop(widget):return owner_for(widget).show()


class PhoneConnection:
    def __init__(self,root):
        self.root=root;self.dialog=None;self.queue=queue.SimpleQueue();self.stopped=False
        self.controls=ThreadPoolExecutor(max_workers=1,thread_name_prefix='usb-controls')
        self.controller=PreviewController(self._draw,self._close_tv)
        self.bridge=PreviewBridge(self.controller,lambda:self.post(self.show))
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
        if not self.busy:self.status.set(state['message'])
        if self.dialog and self.dialog.winfo_exists():
            self.connect_btn.configure(text='Rozłącz' if state['connected'] else 'Połącz',state='disabled' if self.busy else 'normal')
        # Small protocol status only, never a camera/frame loop or folder scan.
        if state['connected'] and not self.busy and not self.probe_pending and time.monotonic()-self.last_probe>3:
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
                self.post(lambda:self._error(message))
            finally:self.post(lambda:setattr(self,'busy',False))
        self.controls.submit(run)

    def _error(self,message):
        with self.controller.condition:self.controller.state['message']=message
        self.status.set(message)

    def show(self):
        if self.dialog and self.dialog.winfo_exists():self.dialog.deiconify();self.dialog.lift();return self.dialog
        self.dialog=tk.Toplevel(self.root);self.dialog.title('Połączenie z telefonem');self.dialog.geometry('650x310');self.dialog.minsize(520,280)
        body=ttk.Frame(self.dialog,padding=18);body.pack(fill='both',expand=True);body.columnconfigure(0,weight=1)
        ttk.Label(body,text='Rzeczywisty obraz CameraX przez USB',font=('Segoe UI',12,'bold')).grid(row=0,column=0,columnspan=2,sticky='w',pady=(0,12))
        ttk.Label(body,text='Na A12: otwórz ALPR i wybierz menu → Podgląd USB.\nTelefon pozostaje w zweryfikowanym ustawieniu stanowiska.').grid(row=1,column=0,columnspan=2,sticky='w',pady=(0,12))
        self.combo=ttk.Combobox(body,textvariable=self.device,state='readonly',width=48);self.combo.grid(row=2,column=0,sticky='ew')
        ttk.Button(body,text='Odśwież',command=self.refresh).grid(row=2,column=1,padx=(8,0))
        self.connect_btn=ttk.Button(body,text='Połącz',command=self.toggle);self.connect_btn.grid(row=3,column=0,sticky='w',pady=12)
        ttk.Button(body,text='Wskaż adb.exe…',command=self.choose_adb).grid(row=3,column=1)
        label=ttk.Label(body,textvariable=self.status,wraplength=590);label.grid(row=4,column=0,columnspan=2,sticky='ew')
        label.bind('<Configure>',lambda e:label.configure(wraplength=max(150,e.width)))
        self.refresh();return self.dialog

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
        if self.controller.snapshot()['connected']:self._background(self.controller.disconnect);return
        index=self.combo.current()
        if not 0<=index<len(self.rows):self._error('Wybierz dostępny telefon USB.');return
        self.serial=self.rows[index]['serial']
        try:self.adb_path=find_adb(self.adb_path);self._remember()
        except Exception as exc:self._error(str(exc));return
        self.status.set('Łączę z aplikacją telefonu…')
        self._background(lambda:self.controller.connect(self.adb_path,self.serial))

    def before_experiment(self,continue_start,on_error):
        if not self.controller.must_drain:return False
        if self.busy:on_error('Trwa zmiana połączenia telefonu. Poczekaj i ponów START.');return True
        def work():
            try:self.controller.stop_for_experiment()
            except Exception as exc:
                message=str(exc);self.post(lambda:on_error(message));return False
            return True
        self._background(work,lambda ok:continue_start() if ok else None)
        return True

    def shutdown(self):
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
