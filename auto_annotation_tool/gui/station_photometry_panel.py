"""Inline controls inside the existing StationWindow and shared USB owner."""
from pathlib import Path
from copy import deepcopy
import datetime
import hashlib
import json
import time
import uuid
import tkinter as tk
from tkinter import ttk
from ..ranking import station_photometry as phot, station_geometry as geometry
from ..ranking.usb_phone import find_adb
from . import station_messages as wording
from . import mobile_import_preferences as prefs

AWB={1:'Auto',2:'Żarowe',3:'Świetlówka',4:'Ciepła świetlówka',5:'Dzienne',6:'Pochmurno',7:'Zmierzch',8:'Cień'}


class PhotometryPanel:
    def __init__(self,station,parent):
        from .phone_connection import owner_for
        from .station_window_layout import Fold,tool,zoom,PreviewView
        from .photo_presentation_layout import ScrollPanel,ellipsis_label,detail_tooltip
        from .zoomable_canvas import ZoomableCanvas
        self.station=station;self.owner=owner_for(station.window);self.frame=ttk.Frame(parent,style='PhotoShow.Card.TFrame')
        self.frame.columnconfigure(0,weight=1);self.frame.rowconfigure(1,weight=1)
        self.active=False;self.busy=False;self.scene=None;self.baseline=None;self.results=[];self.capabilities={}
        self.accepted=False;self.closed=False;self.last=None;self.meter_request=None;self.entered=False;self.preview_ready=False
        self.preview_job=None;self.age_job=None;self.preview_count=0;self.preview_metadata=None;self.preview_received=None;self.view_generation=0
        store=prefs.session()
        self.auto_refresh=getattr(station,'preview_auto',None) or tk.BooleanVar(value=store.get('station_window','preview_auto',True) if store else True)
        self.menu_epoch=0;self.pending_close=None;self.sidebar_open=False;self.tv_problem=''
        self.pending_manual_frame=False
        self.operation=None;self.preparation_problem='';self.acceptance_summary='';self.pending_acceptance=None
        self.connection_problem='';self.reconnect_preview=False;self.frame_stale=False
        self.directory=station.path.parent/'photometry'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.state=station.message
        bar=ttk.Frame(self.frame,padding=(6,5),style='PhotoShow.Content.TFrame');bar.grid(row=0,column=0,sticky='ew')
        self.auto_button=ttk.Checkbutton(bar,text='Auto',variable=self.auto_refresh,command=self.auto_changed,style='PhotoShow.TCheckbutton');self.auto_button.pack(side='left',padx=(0,8))
        self.refresh_button=tool(bar,'↻',self.refresh_preview,'Odśwież pełną klatkę z telefonu lub ponów połączenie')
        tool(bar,'Dopasuj',lambda:self.canvas_view.fit(),'Pokaż cały obraz w oknie')
        tool(bar,'1:1',self.pixel_one,'Jeden piksel obrazu na jeden piksel ekranu')
        tool(bar,'−',lambda:zoom(self.preview,factor=.8),'Pomniejsz');tool(bar,'+',lambda:zoom(self.preview,factor=1.25),'Powiększ')
        tool(bar,'Pełny widok',station.toggle_full_view,'Więcej miejsca na obraz; Esc przywraca kontrolki')
        self.age_text=tk.StringVar(value='Kamera · nie odebrano obrazu')
        ellipsis_label(bar,self.age_text).pack(side='left',fill='x',expand=True,padx=8)
        ttk.Button(bar,text='Ustawienia ▾',style='Tool.PhotoShow.TButton',command=self.toggle_settings).pack(side='right')
        self.work=ttk.Panedwindow(self.frame,orient='horizontal',style='PhotoShow.TPanedwindow');self.work.grid(row=1,column=0,sticky='nsew')
        self.preview=ZoomableCanvas(self.work,bg='#e7ede9',height=500,highlightthickness=0);self.work.add(self.preview,weight=4)
        self.canvas_view=PreviewView(self.preview)
        self.canvas_view.empty('Nie odebrano jeszcze obrazu z kamery telefonu.\nŁączę z telefonem; możesz ponowić połączenie przyciskiem „Odśwież” (↻).')
        self.sidebar=ScrollPanel(self.work);self.sidebar.frame.configure(width=370)
        settings=self.sidebar.content
        camera=Fold(settings,'Aparat',opened=True);controls=camera.body;controls.columnconfigure(1,weight=1)
        self.camera_controls_button=camera.button;self.camera_fold=camera
        self.resolution=tk.StringVar();self.awb=tk.StringVar();self.ev=tk.StringVar(value='0')
        ttk.Label(controls,text='Rozdzielczość',style='PhotoShow.TLabel').grid(row=0,column=0,sticky='w')
        self.res_combo=ttk.Combobox(controls,textvariable=self.resolution,width=14,state='readonly',style='PhotoShow.TCombobox');self.res_combo.grid(row=0,column=1,sticky='ew',padx=5)
        self.res_button=ttk.Button(controls,text='Zmień rozdzielczość',command=self.set_resolution,state='disabled',style='PhotoShow.TButton');self.res_button.grid(row=1,column=0,columnspan=2,sticky='ew',pady=(4,8))
        ttk.Label(controls,text='Balans bieli',style='PhotoShow.TLabel').grid(row=2,column=0,sticky='w')
        self.wb_combo=ttk.Combobox(controls,textvariable=self.awb,width=18,state='readonly',style='PhotoShow.TCombobox');self.wb_combo.grid(row=2,column=1,sticky='ew',padx=5)
        ttk.Label(controls,text='Korekta ekspozycji [EV]',style='PhotoShow.TLabel').grid(row=3,column=0,sticky='w',pady=5)
        self.ev_box=ttk.Spinbox(controls,textvariable=self.ev,from_=0,to=0,width=6,style='PhotoShow.TSpinbox');self.ev_box.grid(row=3,column=1,sticky='ew',padx=5)
        self.ae_lock=tk.BooleanVar();self.wb_lock=tk.BooleanVar();self.manual=tk.BooleanVar()
        self.ae_check=ttk.Checkbutton(controls,text='Stała ekspozycja',variable=self.ae_lock,style='PhotoShow.TCheckbutton');self.ae_check.grid(row=4,column=0,sticky='w')
        self.wb_check=ttk.Checkbutton(controls,text='Stała barwa',variable=self.wb_lock,style='PhotoShow.TCheckbutton');self.wb_check.grid(row=4,column=1,sticky='w')
        self.antibanding=tk.StringVar();ttk.Label(controls,text='Ogranicz migotanie',style='PhotoShow.TLabel').grid(row=5,column=0,sticky='w',pady=7)
        self.band_combo=ttk.Combobox(controls,textvariable=self.antibanding,width=16,state='readonly',style='PhotoShow.TCombobox');self.band_combo.grid(row=5,column=1,sticky='ew',padx=5)
        self.apply_button=ttk.Button(controls,text='Zastosuj ustawienia',command=self.apply,state='disabled',style='PhotoShow.TButton');self.apply_button.grid(row=6,column=0,columnspan=2,sticky='ew')
        self.focus_button=ttk.Button(controls,text='Ustaw ostrość na planszy',command=self.meter,state='disabled',style='PhotoShow.TButton');self.focus_button.grid(row=7,column=0,columnspan=2,sticky='ew',pady=5)
        detail_tooltip(self.focus_button,tk.StringVar(self.frame,value='Ustaw ostrość i pomiar światła na polu fotografii wyświetlanym na TV.'))
        self.camera_info=tk.StringVar()
        ttk.Label(controls,textvariable=self.camera_info,wraplength=310,style='PhotoShow.Muted.TLabel').grid(row=8,column=0,columnspan=2,sticky='ew')
        manual=Fold(settings,'Ręczne ISO i czas');advanced=manual.body
        self.manual_check=ttk.Checkbutton(advanced,text='Ręczne ISO / czas',variable=self.manual,state='disabled',style='PhotoShow.TCheckbutton');self.manual_check.grid(row=0,column=0,columnspan=2,sticky='w')
        self.iso=tk.StringVar(value='');self.exposure=tk.StringVar(value='')
        ttk.Label(advanced,text='ISO',style='PhotoShow.TLabel').grid(row=1,column=0,sticky='w');self.iso_entry=ttk.Entry(advanced,textvariable=self.iso,width=10,state='disabled',style='PhotoShow.TEntry');self.iso_entry.grid(row=1,column=1,sticky='ew',pady=5)
        ttk.Label(advanced,text='Czas [ms]',style='PhotoShow.TLabel').grid(row=2,column=0,sticky='w');self.exposure_entry=ttk.Entry(advanced,textvariable=self.exposure,width=10,state='disabled',style='PhotoShow.TEntry');self.exposure_entry.grid(row=2,column=1,sticky='ew')
        ttk.Button(advanced,text='Przywróć automatykę',command=lambda:self.command('reset'),style='PhotoShow.TButton').grid(row=3,column=0,columnspan=2,sticky='ew',pady=(8,0))
        television=Fold(settings,'Ustawienia TV')
        ttk.Label(television.body,text='Zachowane nastawy — edytuj tylko zmienione wartości:',style='PhotoShow.Muted.TLabel',wraplength=310).pack(anchor='w')
        self.tv_original_note=(station.doc.get('photometry') or {}).get('tv_operator_note','')
        self.tv_initial_display=wording.television_note(station.doc.get('photometry') or {})
        self.tv=tk.StringVar(value=self.tv_initial_display)
        self.tv_entry=ttk.Entry(television.body,textvariable=self.tv,style='PhotoShow.TEntry');self.tv_entry.pack(fill='x',pady=5)
        detail_tooltip(self.tv_entry,self.tv)
        self.tv.trace_add('write',lambda *_:self.invalidate_confirmation(changed=True))
        measurements=Fold(settings,'Pomiary i dowody');self.measurements_fold=measurements
        self.transfer_details=tk.StringVar(value='Brak pomiaru czasu pobierania.')
        ttk.Label(measurements.body,textvariable=self.transfer_details,wraplength=310,style='PhotoShow.Muted.TLabel').pack(fill='x',pady=(0,8))
        self.start_button=ttk.Button(measurements.body,text='Połącz / pokaż planszę',command=self.start,style='PhotoShow.TButton');self.start_button.pack(fill='x')
        self.measure_button=ttk.Button(measurements.body,text='Pomiar diagnostyczny · 3 klatki',command=self.capture,state='disabled',style='PhotoShow.TButton');self.measure_button.pack(fill='x',pady=5)
        tablebox=ttk.Frame(measurements.body,style='PhotoShow.Content.TFrame');tablebox.pack(fill='x')
        self.table=ttk.Treeview(tablebox,columns=('raster','neutral','clip','edge','time'),show='headings',height=5,style='Station.Treeview')
        for key,text,width in [('raster','Rozdzielczość',130),('neutral','RGB 128',120),('clip','Biel 255 · R/G/B',150),('edge','Krawędź [px]',110),('time','RGB / PNG [ms]',120)]:
            self.table.heading(key,text=text);self.table.column(key,width=width,minwidth=width,stretch=False)
        self.table.pack(fill='x');scroll=ttk.Scrollbar(tablebox,orient='horizontal',command=self.table.xview,style='PhotoShow.Horizontal.TScrollbar');scroll.pack(fill='x');self.table.configure(xscrollcommand=scroll.set)
        self.table.bind('<<TreeviewSelect>>',self.show_result)
        ttk.Button(measurements.body,text='Otwórz dowody pomiaru',command=self.open_evidence,style='PhotoShow.TButton').pack(fill='x',pady=(8,0))
        self.sidebar.install()
        from .photo_presentation_layout import local_control_surfaces
        local_control_surfaces(station.window)
        self.save_button=station.accept_button
        self._tick_age()

    def enter(self):
        if self.entered and not self.closed:return
        self.entered=True;self.closed=False;self.invalidate_confirmation()
        self.start()

    def toggle_settings(self):
        if self.sidebar_open:self.work.forget(self.sidebar.frame)
        else:self.work.add(self.sidebar.frame,weight=0)
        self.sidebar_open=not self.sidebar_open

    def toggle_camera_controls(self):
        if not self.sidebar_open:self.toggle_settings()
        self.camera_fold.toggle()

    def _sync_accept(self):
        station=getattr(self,'station',None)
        if station is not None:station.update_accept()

    def _show_problem(self,message):
        text=wording.problem(message)
        self.state.set('Nie wykonano operacji. '+text)
        view=getattr(self,'canvas_view',None)
        if view and self.preview.original_image is None:view.empty('Nie odebrano obrazu z kamery telefonu.\n\n'+text)
        age=getattr(self,'age_text',None)
        if age is not None:age.set('Kamera · brak nowego obrazu — odśwież lub sprawdź połączenie')

    def _measurement_status(self,result):
        station=getattr(self,'station',None)
        controller=getattr(getattr(self,'owner',None),'controller',None)
        if station is not None and hasattr(controller,'condition'):
            verified=bool(station.doc.get('status')=='VERIFIED' and result.get('status')=='MEASURED'
                and result.get('qr',{}).get('pair_verified') and result.get('profile_geometry_verified') is True
                and result.get('camera_matches_frozen_profile') is not False)
            with controller.condition:
                controller.station_verified=verified
                controller.station_reason='' if verified else wording.calibration_summary(station.doc,result)
        if station is not None and hasattr(station,'update_warnings'):station.update_warnings(result)
        self._sync_accept()

    def invalidate_confirmation(self,*_,changed=False):
        # Revoke an in-flight button acceptance after settings change/close.
        # No standing declaration of physical observations is inferred.
        self.menu_epoch=getattr(self,'menu_epoch',0)+1;self.view_generation+=1;self.last=None;self._sync_accept()
        if changed:self.accepted=False;self.acceptance_summary=''

    def pixel_one(self):
        from .station_window_layout import zoom
        zoom(self.preview,value=1)

    def run(self,work,done=None,on_error=None,*,closing=False,operation='measurement'):
        if self.busy or self.owner.busy or self.closed or (getattr(getattr(self,'station',None),'_closing',False) and not closing):return False
        self._cancel_preview()
        self.busy=True;self.owner.busy=True;self.operation=operation;self._sync_accept()
        transport=self.owner.controller;epoch=getattr(transport,'connection_epoch',None)
        watch=operation!='preparing_camera' and not closing and getattr(transport,'channel',None) is not None
        def worker():
            try:
                result=work()
                def deliver():
                    if watch and not transport.connection_valid(epoch):
                        reason=self.connection_problem or 'Telefon odłączony. Podłącz przewód USB.'
                        if on_error:on_error(reason)
                        else:self.state.set(reason)
                        return
                    if done:done(result)
                if watch:transport.require_connection(epoch)
                if done:self.owner.post(deliver)
            except Exception as exc:
                message=str(exc)
                directory=getattr(self,'directory',None)
                if directory is not None:
                    try:
                        directory.mkdir(parents=True,exist_ok=True)
                        (directory/('error_'+str(time.time_ns())+'.json')).write_text(json.dumps(dict(error=message),ensure_ascii=False),encoding='utf-8')
                    except OSError:pass
                def failed():
                    if not self.closed:
                        reason=self.connection_problem or message
                        if on_error:on_error(reason)
                        elif self.connection_problem:self.state.set(reason)
                        else:self._show_problem(reason)
                self.owner.post(failed)
            finally:self.owner.post(self.idle)
        self.owner.controls.submit(worker)
        return True

    def idle(self):
        self.busy=False;self.owner.busy=False;self.operation=None;self._sync_accept()
        if self.pending_close is not None:
            callback=self.pending_close[0];self.pending_close=None;self.close(callback=callback);return
        station=getattr(self,'station',None)
        if getattr(self,'pending_acceptance',None):station.approve_pending();return
        if getattr(self,'next_view',None):
            view=self.next_view;self.next_view=None;station.show_view(view)
        if station is not None and hasattr(station,'preview_idle') and station.preview_idle():return
        if getattr(self,'pending_manual_frame',False) and self.preview_ready:
            self.pending_manual_frame=False;self.frame.after_idle(self.refresh_preview);return
        self._schedule_preview()

    def _cancel_preview(self):
        if self.preview_job is not None:
            self.frame.after_cancel(self.preview_job);self.preview_job=None

    def _schedule_preview(self):
        self._cancel_preview()
        station=getattr(self,'station',None)
        visible=station.window.winfo_ismapped() if station is not None and hasattr(station,'window') else self.frame.winfo_ismapped()
        if station is not None and getattr(station,'embedded',False):visible=visible and station.notebook.select()!=str(station.app.presentation_page)
        if not self.closed and self.active and not getattr(self,'connection_problem','') and getattr(self,'preview_ready',True) and self.auto_refresh.get() and visible:
            self.preview_job=self.frame.after(300,self._auto_frame)

    def _auto_frame(self):
        self.preview_job=None
        if not self.active or not self.auto_refresh.get() or self.closed:return
        if self.busy or self.owner.busy:self._schedule_preview();return
        self.refresh_preview()

    def auto_changed(self):
        self._cancel_preview()
        store=prefs.session()
        if store:
            store.set('station_window','preview_auto',bool(self.auto_refresh.get()));store.save_session()
        if self.auto_refresh.get():self._schedule_preview()

    def _tick_age(self):
        self.age_job=None
        if self.closed or not self.frame.winfo_exists():return
        if self.preview.original_image is not None:
            w,h=self.preview.original_image.size;scale=self.preview.get_zoom_level()
            if self.preview_received is not None:
                age=phot.frame_age(self.preview_metadata,self.preview_received)
                trip=age['request_duration_seconds'];seconds=round(age['since_received_seconds'])
                text='bieżący obraz' if seconds<2 else f'obraz sprzed {seconds} s'
                if hasattr(self,'transfer_details'):
                    self.transfer_details.set('Czas pobierania: '+('brak pomiaru' if trip is None else f'{trip:.3f} s')+
                        f". Wiek od odebrania: {age['since_received_seconds']:.1f} s. Czas akwizycji pozostaje zegarem telefonu.")
            else:text='obraz archiwalny'
            self.age_text.set(f'Kamera {w} × {h} px · {scale:.0%} · {text}')
            if getattr(self,'frame_stale',False):self.age_text.set('Ostatni obraz — nieaktualny. '+(self.connection_problem or 'Czekam na nową klatkę.'))
            if (getattr(self.station,'geometry_live',False) and getattr(self.station,'live_frame_received',None) is not None
                    and self.station.geometry_preview.original_image is not None):
                canvas=self.station.geometry_preview;image=canvas.original_image
                geometry_age=phot.frame_age(self.station.live_frame_metadata or {},self.station.live_frame_received)
                seconds=round(geometry_age['since_received_seconds']);geometry_text='bieżący obraz' if seconds<2 else f'obraz sprzed {seconds} s'
                note=' · odświeżam…' if self.busy and self.operation=='preview' else ' · trwa pomiar' if self.busy else ''
                self.station.geometry_info.set(f'Kamera · {image.width} × {image.height} px · {canvas.get_zoom_level():.0%} · {geometry_text}'+note)
                if getattr(self,'frame_stale',False):self.station.geometry_info.set('Ostatni obraz — nieaktualny. '+(self.connection_problem or 'Czekam na nową klatkę.'))
        self.age_job=self.frame.after(500,self._tick_age)

    def _display_frame(self,image,metadata,*,live):
        same=self.preview.original_image is not None and self.preview.original_image.size==image.size
        if same:self.preview.set_image_preserve_view(image)
        else:
            self.preview.set_image_fit_to_view(image)
            if hasattr(self,'canvas_view'):self.canvas_view.fit()
        self.preview_metadata=metadata
        if live:self.frame_stale=False
        if live and hasattr(self.owner.controller,'observe_frame'):self.owner.controller.observe_frame(metadata)
        self.preview_received=metadata.get('host_received_monotonic_ns',time.monotonic_ns()) if live else None
        if live and hasattr(self.station,'show_camera_frame'):self.station.show_camera_frame(image)

    def refresh_preview(self):
        if getattr(self,'connection_problem',''):
            self.state.set(self.connection_problem);return
        if hasattr(getattr(self,'station',None),'prepare_live_view'):self.station.prepare_live_view()
        elif hasattr(getattr(self,'station',None),'geometry_live'):self.station.geometry_live=True
        if not self.active or not getattr(self,'preview_ready',True):self.pending_manual_frame=True;self.start();return
        generation=self.view_generation;reference=self.assessment_scene()
        def work():
            meta,png,image=phot.request_frame(self.owner.controller.channel,self.scene)
            # Integrity belongs to request_frame. A decoded, verified PNG is
            # still useful when chart recognition or calibration comparison fails.
            try:result=phot.measure(image,meta,reference)
            except (ValueError,KeyError,TypeError) as exc:result=dict(status='N/A',reason=str(exc),profile_geometry_verified=False)
            result['capture_purpose']='LIVE_PREVIEW_ONLY'
            return meta,image,result
        def done(value):
            if generation!=self.view_generation or not self.active or self.closed:return
            meta,image,result=value
            self.preview_count+=1;self.last=result;self._display_frame(image,meta,live=True)
            self._measurement_status(result)
            self.state.set('' if result.get('qr',{}).get('pair_verified') else
                'Nie rozpoznano bieżącej planszy. Odsłoń ekran TV i odśwież obraz.')
            if getattr(self,'tv_problem',''):self.state.set('Podgląd kamery działa. Plansza na TV nie została pokazana: '+self.tv_problem)
            issues=phot.frame_camera_issues(meta.get('photometry') or {},meta.get('source_timestamp_nanos'))
            if issues:self.state.set('Podgląd kamery działa. '+phot.camera_issue_message(issues[0]))
            elif getattr(self,'acceptance_summary',''):self.state.set(self.acceptance_summary)
        return self.run(work,done,operation='preview')

    def assessment_scene(self):
        # The displayed board/request keeps its acquisition identity. Only the
        # assessment reference follows a newly saved station revision.
        profile=deepcopy(self.station.doc)
        capture=self.station.capture() if hasattr(self.station,'capture') else None
        if profile.get('status')=='AWAITING_VERIFICATION' and capture and capture.get('status')=='PASS':
            representative=capture['representative']
            profile['actual_measurement']=dict(kind='UNAPPROVED_NATIVE_CAPTURE_REFERENCE',
                H_TV_to_camera=deepcopy(representative['H_TV_to_camera']),camera=deepcopy(representative['camera']))
            profile['assessment_capture_id']=capture['capture_id'];profile=geometry.seal(profile)
        return dict(self.scene,profile=profile)

    def tv_note(self):
        text=self.tv.get().strip()
        return self.tv_original_note if text==getattr(self,'tv_initial_display',None) else text

    def reference_changed(self):
        self.view_generation+=1;self.last=None
        self.pending_manual_frame=True

    def connection_changed(self,state):
        if self.closed or self.station._closing:return
        if state.get('connected'):
            return  # Restore/validate camera before accepting another image.
        self.reconnect_preview=self.reconnect_preview or self.active or self.busy
        self.connection_problem=state.get('message') or 'Telefon odłączony. Podłącz przewód USB.'
        self.frame_stale=True
        self.active=False;self.preview_ready=False;self.pending_acceptance=None;self.pending_manual_frame=False
        self._cancel_preview();self.invalidate_confirmation()
        self.station.geometry_pending=False;self.station.geometry_cancel.set()
        self.state.set(self.connection_problem)
        self.age_text.set('Ostatni obraz — nieaktualny. '+self.connection_problem)
        self.station.geometry_info.set('Ostatni obraz — nieaktualny. '+self.connection_problem)
        self.station.update_accept()

    def resume_connection(self):
        if self.station.embedded and not getattr(self.station.app,'calibration_active',False):return
        if self.closed or self.station._closing or not self.reconnect_preview:return
        if self.busy or self.owner.busy:
            self.frame.after(100,self.resume_connection);return
        if not self.owner.controller.snapshot().get('connected'):return
        self.connection_problem='';self.reconnect_preview=False;self.pending_manual_frame=True
        self.start()  # Existing preparation, QR/SHA, camera and geometry checks.

    def start(self):
        if (self.active and getattr(self,'preview_ready',False)) or self.busy:return
        self.pending_manual_frame=True  # One fresh image also with Auto disabled.
        self.closed=False
        if self.age_job is None:self._tick_age()
        self.directory=self.station.path.parent/'photometry'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        try:binding=geometry.binding(self.station.path) if self.station.path.exists() else None
        except (OSError,ValueError) as exc:self._show_problem(exc);return
        if binding:self.owner.station_binding=binding
        serial=(self.station.doc.get('device_identity') or {}).get('adb_serial')
        if serial:self.owner.station_serial=serial;self.owner.auto_reconnect=True
        self.tv_problem=''
        self.state.set('Odczyt możliwości aparatu i przygotowanie neutralnej planszy…')
        def work():
            c=self.owner.controller
            if c.channel is None:
                serial=(self.station.doc.get('device_identity') or {}).get('adb_serial') or self.owner.serial
                if not serial:raise ValueError('Wskaż telefon w ustawieniach konektora.')
                c.connect(find_adb(self.owner.adb_path),serial)
            # Entry may be automatic now. Observe the existing native session
            # before reserving its channel or replacing anything on the TV.
            from ..ranking.usb_experiment import ExperimentControl,native_idle
            native=ExperimentControl(c,'STATION_PREVIEW_READINESS').command('preflight').get('native',{})
            if any(native.get(key) for key in ('running','pending_start','finalizing')):
                raise ValueError('Telefon prowadzi analizę lub zapisuje sesję. Kalibracja czeka; obraz TV nie został zmieniony.')
            if not native_idle(native):
                raise ValueError('Telefon nie potwierdził, czy analiza i zapis są zakończone. Sprawdź stan aplikacji i ponów połączenie; plansza nie została zmieniona.')
            if not self.active:c.pause_for_station_measurement();self.active=True
            if hasattr(c.channel,'acquire_camera'):c.channel.acquire_camera(self.station.doc)
            baseline=phot.camera_command(c.channel,'status')
            if self.baseline is None:self.baseline=baseline
            value=phot.scene(binding,profile=self.station.doc if binding is None else None);self.directory.mkdir(parents=True,exist_ok=False)
            value['board'].save(self.directory/'chart_tv.png')
            (self.directory/'chart.json').write_text(json.dumps(value['chart'],indent=2),encoding='utf-8')
            self.scene=value
            try:observed=self.owner.post(lambda:self.station.app.show_usb_preview(value)).result(timeout=15)
            except (OSError,ValueError,TimeoutError) as exc:
                # A missing/mismatched TV must not masquerade as a USB failure.
                # No fallback screen is drawn, and QR/content checks still reject
                # these images for final calibration.
                self.tv_problem=wording.problem(exc)
                observed=dict(displayed=False,error=str(exc))
            self.display_observed=observed
            (self.directory/'display.json').write_text(json.dumps(observed,indent=2),encoding='utf-8')
            # Android restarts clear volatile camera requests. Restore the
            # existing station profile once on connection, after its real board
            # is visible; tab changes never reapply or reset these settings.
            self.preparation_problem=''
            if not self.tv_problem and self.station.doc.get('photometry'):
                try:
                    focus=baseline.get('camera_observation',{}).get('focus') or {}
                    observed=baseline.get('photometry',{}).get('observed') or {}
                    config=self.station.doc['photometry']
                    stream=baseline.get('camera_observation',{}).get('analysis') or {}
                    if (focus.get('status')=='HELD' and observed.get('af_mode')==1 and observed.get('af_state')==4
                            and [stream.get('buffer_width_px'),stream.get('buffer_height_px')]==config['analysis_resolution']
                            and baseline.get('photometry',{}).get('requested')==config['camera_settings']):
                        # Observe and retain a real held focus; don't reacquire
                        # at a historical point just because the panel reopened.
                        baseline['host_metering_request']=dict(config['metering_request'],x=focus['point_source_xy'][0],y=focus['point_source_xy'][1])
                        baseline['host_focus_basis']='NATIVE_HELD_FOCUS_OBSERVATION_NO_NEW_METER_COMMAND'
                    else:baseline=phot.restore_camera(c.channel,self.station.doc,scene=value,evidence_directory=self.directory/'camera_preparation')
                    self.baseline=baseline
                except (OSError,ValueError,phot.PhoneError) as exc:
                    self.preparation_problem=str(exc)
                    (self.directory/'camera_preparation_error.json').write_text(json.dumps(dict(error=str(exc),observations=getattr(exc,'observations',[])),ensure_ascii=False,indent=2),encoding='utf-8')
                    baseline=phot.camera_command(c.channel,'status')
            (self.directory/'baseline_camera.json').write_text(json.dumps(self.baseline,indent=2),encoding='utf-8')
            c.channel.resume_images();return baseline
        def failed(message):
            self.preview_ready=False;self._cancel_preview()
            if hasattr(self.station,'geometry_pending'):self.station.geometry_pending=False
            self._show_problem(message)
        self.run(work,self.ready,on_error=failed,operation='preparing_camera')

    def ready(self,value):
        self.preview_ready=True
        caps=value['photometry']['capabilities'];self.capabilities=caps
        sizes=[f'{w}x{h}' for w,h in caps.get('analysis_yuv_sizes',[]) if w*h<=4*1024*1024]
        self.res_combo.configure(values=sizes)
        actual=value.get('camera_observation',{});self.resolution.set(actual.get('analysis_requested_resolution',''))
        self.wb_values={AWB[i]:i for i in caps.get('awb_modes',[]) if i in AWB}
        self.wb_combo.configure(values=list(self.wb_values))
        observed=value['photometry'].get('observed') or {};mode=observed.get('awb_mode');self.awb.set(AWB.get(mode,''))
        labels={0:'Wył.',1:'50 Hz',2:'60 Hz',3:'Auto'}
        self.band_values={labels[i]:i for i in caps.get('ae_antibanding_modes',[]) if i in labels}
        self.band_combo.configure(values=list(self.band_values))
        band=observed.get('ae_antibanding_mode');self.antibanding.set(labels.get(band,''))
        step=caps.get('ae_compensation_step_ev');r=caps.get('ae_compensation_range') or [0,0]
        if isinstance(step,(int,float)) and step>0:
            from decimal import Decimal
            compensation=observed.get('ae_compensation')
            self.ev.set(str(Decimal(str(step))*compensation) if compensation is not None else '')
            self.ev_box.configure(from_=r[0]*step,to=r[1]*step,increment=step)
        else:self.ev.set('');self.ev_box.configure(state='disabled')
        self.ae_check.configure(state='normal' if caps.get('ae_lock_available') else 'disabled')
        self.wb_check.configure(state='normal' if caps.get('awb_lock_available') else 'disabled')
        self.manual_check.configure(state='normal' if caps.get('manual_sensor') else 'disabled')
        for entry in (self.iso_entry,self.exposure_entry):entry.configure(state='normal' if caps.get('manual_sensor') else 'disabled')
        if observed.get('iso'):self.iso.set(str(observed['iso']))
        if observed.get('exposure_time_ns'):self.exposure.set(str(observed['exposure_time_ns']/1e6))
        self.ae_lock.set(bool(observed.get('ae_lock',False)));self.wb_lock.set(bool(observed.get('awb_lock',False)))
        if value.get('host_metering_request'):self.meter_request=deepcopy(value['host_metering_request'])
        elif self.meter_request is None:self.meter_request=(self.station.doc.get('photometry') or {}).get('metering_request')
        for button in (self.measure_button,self.res_button,self.apply_button,self.focus_button,self.refresh_button):button.configure(state='normal')
        step=caps.get('ae_compensation_step_ev')
        compensation=observed.get('ae_compensation')
        ev=compensation*step if compensation is not None and isinstance(step,(int,float)) else None
        self.camera_info.set(('Odczytana korekta: '+f'{ev:+.1f} EV. ' if ev is not None else 'Brak potwierdzonej wartości korekty ekspozycji. ')+
            ('Ręczne ISO i czas są dostępne.' if caps.get('manual_sensor') else 'Telefon nie udostępnia ręcznego ISO i czasu.'))
        self.state.set('Telefon połączony. Czekam na pierwszy pełny obraz kamery; ustawienia aparatu są dostępne.'
            if not self.tv_problem else 'Telefon połączony. Nie pokazano planszy na TV: '+self.tv_problem)
        self.age_text.set('Kamera · połączono; oczekiwanie na obraz')

    def command(self,action,**fields):
        if self.busy or self.owner.busy or getattr(self.station,'_closing',False):return
        self.invalidate_confirmation(changed=True)
        if not self.active:self.state.set('Najpierw pokaż planszę i odczytaj aparat.');return
        self.state.set('Wysłano ustawienia. Czekam na ich potwierdzenie w kolejnych klatkach kamery.')
        def work():
            result=phot.camera_command(self.owner.controller.channel,action,**fields)
            if action in ('apply','resolution','reset'):
                # Reuse measured markers and the native focus command, before
                # displaying the image which the operator will later accept.
                meta,png,image=phot.request_frame(self.owner.controller.channel,self.scene)
                measured=phot.measure(image,meta,self.assessment_scene())
                if measured.get('status')!='MEASURED':raise ValueError(wording.problem(measured.get('reason')))
                self.meter_request=phot.metering_request(self.scene,measured,self.capabilities)
                self.owner.post(lambda:self.state.set('Przywracam ostrość na polu fotografii i czekam na stabilny obraz…'))
                phot.camera_command(self.owner.controller.channel,'meter',**self.meter_request)
            result=phot.camera_command(self.owner.controller.channel,'status',confirm=True,require_calibration_ready=True)
            path=self.directory/('command_'+str(time.time_ns())+'.json');path.write_text(json.dumps(dict(action=action,fields=fields,response=result),indent=2),encoding='utf-8')
            return result
        def done(result):
            self.preparation_problem='';self.ready(result);self.pending_manual_frame=True
            self.state.set('Aparat potwierdził ustawienia i utrzymanie ostrości. Sprawdź nowy obraz przed zatwierdzeniem.')
        self.run(work,done,operation='camera_settings')

    def apply(self):
        try:
            from decimal import Decimal,InvalidOperation
            steps=Decimal(self.ev.get().replace(',','.'))/Decimal(str(self.capabilities['ae_compensation_step_ev']))
            if steps!=steps.to_integral_value():raise ValueError('Wartość nie odpowiada krokowi aparatu.')
            settings=dict(ae_compensation=int(steps),awb_mode=self.wb_values[self.awb.get()])
            if self.antibanding.get():settings['ae_antibanding_mode']=self.band_values[self.antibanding.get()]
            if self.capabilities.get('ae_lock_available'):settings['ae_lock']=self.ae_lock.get()
            if self.capabilities.get('awb_lock_available'):settings['awb_lock']=self.wb_lock.get()
            if self.capabilities.get('manual_sensor'):
                settings['manual_exposure']=self.manual.get()
                if self.manual.get():settings.update(iso=int(self.iso.get()),exposure_time_ns=round(float(self.exposure.get().replace(',','.'))*1e6))
            self.command('apply',settings=settings)
        except (ValueError,KeyError,InvalidOperation):self.state.set('Wybierz balans bieli z listy i korektę ekspozycji zgodną z krokiem aparatu. Sprawdź również ISO i czas naświetlania, jeśli są włączone.')

    def set_resolution(self):
        try:w,h=map(int,self.resolution.get().split('x'));self.command('resolution',width=w,height=h)
        except ValueError:self.state.set('Wybierz rozdzielczość z listy obsługiwanej przez aparat.')

    def meter(self):
        if not self.last or self.last['status']!='MEASURED':self.state.set('Najpierw zmierz klatkę, aby wskazać środek rzeczywistego pola fotografii.');return
        self.meter_request=phot.metering_request(self.scene,self.last,self.capabilities)
        self.command('meter',**self.meter_request)

    def _measure_three(self,note,acceptance,epoch,*,scene=None):
        # A new geometry reference is used only for assessment. Requests retain
        # the existing displayed scene/USB identity, recorded in frame.json.
        scene=self.assessment_scene() if scene is None else scene
        rows=[];transport=self.owner.controller;connection_epoch=getattr(transport,'connection_epoch',None)
        for index in range(3):
            if hasattr(transport,'require_connection'):transport.require_connection(connection_epoch)
            self.owner.post(lambda i=index:self.state.set(f'Pobieranie klatki {i+1}/3 do kontroli…'))
            meta,png,image=phot.request_frame(self.owner.controller.channel,self.scene)
            measured=phot.measure(image,meta,scene);measured['tv_operator_note']=note
            phot.qualify_final_frame(measured,operator_acceptance=acceptance if epoch==self.menu_epoch else None)
            measured['menu_epoch']=epoch
            folder=self.directory/('frame_'+str(time.time_ns()));phot.save_measurement(folder,image,png,meta,measured)
            rows.append((folder,measured))
            def show(row=(folder,measured),pixels=image,metadata=meta,i=index):
                if epoch!=self.menu_epoch:return
                self.add_results([row]);self._display_frame(pixels,metadata,live=True)
                self.state.set(f'Sprawdzono i zapisano klatki: {i+1}/3.')
            self.owner.post(show)
        return rows

    def capture(self):
        if not self.active or self.busy:return
        epoch=self.menu_epoch;note=self.tv_note()
        self.state.set('Pomiar diagnostyczny trzech pełnych klatek kamery…')
        self.run(lambda:self._measure_three(note,None,epoch))

    def accept_calibration(self,*,acceptance_context=None):
        if not self.active or self.busy or self.owner.busy or self.closed:return
        if getattr(self,'connection_problem',''):self.state.set(self.connection_problem);return
        if getattr(self,'tv_problem',''):
            self.state.set('Nie potwierdzono pokazania planszy na właściwym TV. '+self.tv_problem);return
        context=acceptance_context or {};frame=context.get('displayed_frame',self.preview_metadata) or {}
        if self.preview_received is None or not all(frame.get(k) for k in ('frame_id','png_sha256','rgb_sha256','source_timestamp_nanos')):
            self.state.set('Brak bieżącej klatki do zaakceptowania. Kliknij „Odśwież”, sprawdź obraz i naciśnij „Zatwierdź kalibrację”.');return
        self._cancel_preview();epoch=self.menu_epoch;note=self.tv_note()
        acceptance=dict(action='ACCEPT_DISPLAYED_IMAGE',source='CALIBRATION_ACCEPT_BUTTON',
            action_id=context.get('action_id') or uuid.uuid4().hex,clicked_at=context.get('clicked_at') or geometry.utc(),station_sha256=self.station.doc['sha256'],
            displayed_frame={k:deepcopy(frame[k]) for k in ('frame_id','png_sha256','rgb_sha256','source_timestamp_nanos')},
            scope='VISUAL_ACCEPTANCE_ONLY_NO_NEW_PHYSICAL_MEASUREMENTS')
        self.state.set('Zatwierdzanie: trzy nowe klatki, kontrola planszy, integralności obrazu, obszaru analizy i ustawień aparatu…')
        def work():
            from .final_station import save_context
            transport=self.owner.controller;connection_epoch=transport.connection_epoch
            transport.require_connection(connection_epoch)
            phot.camera_command(self.owner.controller.channel,'status',confirm=True,require_calibration_ready=True)
            rows=self._measure_three(note,acceptance,epoch)
            if epoch!=self.menu_epoch or self.pending_close is not None:raise ValueError('Potwierdzenie zostało cofnięte lub okno jest zamykane; nie zatwierdzono kalibracji.')
            current=phot.camera_command(self.owner.controller.channel,'status',confirm=True)
            candidate=phot.accepted_revision(self.station.doc,[folder/'measurement.json' for folder,_ in rows],current,
                tv_note=note,meter_request=self.meter_request or {},operator_source='OPERATOR_GUI_ACCEPT',operator_acceptance=acceptance)
            if epoch!=self.menu_epoch or self.pending_close is not None:raise ValueError('Potwierdzenie zmieniło się podczas kontroli; nie zatwierdzono kalibracji.')
            self._accepted_camera_status=current
            transport.require_connection(connection_epoch)
            return save_context(self.station.path,candidate)
        self.run(work,self.accepted_result)

    def accepted_result(self,saved):
        self.station.doc=saved;self.accepted=True
        if getattr(self,'_accepted_camera_status',None):self.baseline=deepcopy(self._accepted_camera_status)
        self.reference_changed()
        self.owner.controller.photometry_verified=True
        binding=geometry.binding(self.station.path);self.station.app.bind_station(binding);self.owner.station_binding=binding
        self.station.describe()
        self.acceptance_summary=f"Zapisano kalibrację (rewizja {saved['revision']})."
        self.state.set(self.acceptance_summary)
        if self.station.embedded and getattr(self.station.app,'calibration_active',False):
            self.frame.after_idle(self.station.app.leave_calibration)

    def add_results(self,rows):
        for folder,r in rows:
            index=str(len(self.results));self.results.append((folder,r));self.last=r
            if r['status']=='MEASURED':
                p={a['name']:a for a in r['patches']};rgb='/'.join(f'{n:.0f}' for n in p['gray_128']['mean_rgb'])
                clip='/'.join(f'{100*n:.0f}%' for n in p['gray_255']['clipped_255_channel_fraction']);edge=p['slanted_edge'].get('edge',{}).get('width_10_90_camera_px')
                edge='brak pomiaru' if edge is None else f'{edge:.2f}';t=r['timing'];timing=f"{t['conversion_ms']:.1f} / {t['encode_ms']:.0f}"
            else:rgb=wording.problem(r.get('reason','Nie rozpoznano planszy; odśwież klatkę.'));clip=edge=timing='brak danych'
            g=r['source_geometry'];self.table.insert('','end',iid=index,values=(f"{g['source_image_width']}×{g['source_image_height']}",rgb,clip,edge,timing))
        self._measurement_status(self.last)
        self.state.set(f'Zapisano pomiar {len(self.results)}. Szczegóły są w sekcji „Pomiary i dowody”.')

    def show_result(self,_=None):
        ids=self.table.selection()
        if not ids:return
        path,r=self.results[int(ids[0])];self.last=r
        self.view_generation+=1
        from PIL import Image
        self.auto_refresh.set(False);self._cancel_preview()
        png=(path/'camera.png').read_bytes()
        if hashlib.sha256(png).hexdigest()!=r['png_sha256']:self._show_problem('Niezgodny SHA zapisanej klatki.');return
        import io
        with Image.open(io.BytesIO(png)) as image:self._display_frame(image.convert('RGB'),{},live=False)
        actual=(r.get('photometry') or {}).get('observed') or {}
        self._measurement_status(r)
        self.state.set('Otworzono zapisaną klatkę; to nie jest bieżący podgląd. Ustawienia aparatu są w szczegółach pomiaru. Aby wrócić do kamery, kliknij „Odśwież”.')

    def open_evidence(self):
        import os
        ids=self.table.selection();path=self.results[int(ids[0])][0] if ids else self.directory
        if path.exists():os.startfile(str(path))

    def save_candidate(self):
        # Compatibility entrypoint: acceptance always takes three new frames.
        self.accept_calibration()

    def close(self,callback=None):
        self.preview_ready=False
        self.view_generation+=1
        self.invalidate_confirmation()
        self.auto_refresh.set(False);self._cancel_preview()
        if self.busy:
            self.pending_close=(callback,)
            self.state.set('Kończę bieżącą klatkę; potem zwolnię podgląd i zamknę panel.');return False
        if self.active:
            def work():
                channel=self.owner.controller.channel
                errors=[];unchanged=False;no_baseline=self.baseline is None
                try:
                    if channel and not self.accepted and not no_baseline:
                        current=phot.camera_command(channel,'status',confirm=True)
                        unchanged=phot.baseline_camera_matches(self.baseline or {},current)
                    if channel and not self.accepted and not unchanged and not no_baseline:
                        previous=(self.baseline or {}).get('analysis_override')
                        fields=dict(zip(('width','height'),map(int,previous.split('x')))) if previous else dict(restore=True)
                        phot.camera_command(channel,'resolution',**fields)
                        phot.camera_command(channel,'reset')
                        requested=(self.baseline or {}).get('photometry',{}).get('requested') or {}
                        if requested:phot.camera_command(channel,'apply',settings=requested)
                        focus=(self.baseline or {}).get('camera_observation',{}).get('focus') or {}
                        meter=(self.station.doc.get('photometry') or {}).get('metering_request') or {}
                        if focus.get('status')=='HELD':
                            if focus.get('point_source_xy')!=[meter.get('x'),meter.get('y')]:
                                raise ValueError('Nieznany wcześniejszy punkt AF; przywrócenie ostrości niepotwierdzone.')
                            phot.camera_command(channel,'meter',**meter)
                except Exception as exc:errors.append(str(exc))
                try:self.owner.controller.finish_station_measurement()
                except Exception as exc:errors.append(str(exc))
                if errors:self.owner.controller.photometry_verified=False
                if self.directory.exists():
                    (self.directory/'close_status.json').write_text(json.dumps(dict(status='N/A_RESTORE_FAILED' if errors else 'ACCEPTED_SETTINGS_RETAINED' if self.accepted else 'NO_CAMERA_COMMANDS_BASELINE_UNAVAILABLE' if no_baseline else 'BASELINE_SETTINGS_UNCHANGED' if unchanged else 'REQUESTED_SETTINGS_RESTORED',errors=errors),indent=2),encoding='utf-8')
                return errors
            def done(errors):
                self.active=False;self._hide()
                if errors:self.station.describe('Nie potwierdzono przywrócenia ustawień kamery: '+'; '.join(wording.problem(e) for e in errors))
                if callback:callback()
            self.run(work,done,closing=True);return False
        self._hide()
        if callback:callback()
        return True

    def _hide(self):
        self.closed=True;self.entered=False;self.auto_refresh.set(False);self._cancel_preview()
        if self.age_job is not None:self.frame.after_cancel(self.age_job);self.age_job=None
        self.frame.grid_remove();self.station.app.close_usb_preview();self.station.photometry_closed()

    def dispose(self):
        self.closed=True;self._cancel_preview()
        if self.age_job is not None:self.frame.after_cancel(self.age_job);self.age_job=None
