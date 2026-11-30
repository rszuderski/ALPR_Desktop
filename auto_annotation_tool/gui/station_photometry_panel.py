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
        self.directory=station.path.parent/'photometry'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.state=station.message
        bar=ttk.Frame(self.frame,padding=(6,5),style='PhotoShow.Content.TFrame');bar.grid(row=0,column=0,sticky='ew')
        ttk.Checkbutton(bar,text='Auto',variable=self.auto_refresh,command=self.auto_changed,style='PhotoShow.TCheckbutton').pack(side='left',padx=(0,8))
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
        ttk.Label(controls,text='Jasność · kroki korekty',style='PhotoShow.TLabel').grid(row=3,column=0,sticky='w',pady=5)
        self.ev_box=ttk.Spinbox(controls,textvariable=self.ev,from_=0,to=0,width=6,style='PhotoShow.TSpinbox');self.ev_box.grid(row=3,column=1,sticky='ew',padx=5)
        self.ae_lock=tk.BooleanVar();self.wb_lock=tk.BooleanVar();self.manual=tk.BooleanVar()
        self.ae_check=ttk.Checkbutton(controls,text='Stała ekspozycja',variable=self.ae_lock,style='PhotoShow.TCheckbutton');self.ae_check.grid(row=4,column=0,sticky='w')
        self.wb_check=ttk.Checkbutton(controls,text='Stała barwa',variable=self.wb_lock,style='PhotoShow.TCheckbutton');self.wb_check.grid(row=4,column=1,sticky='w')
        self.antibanding=tk.StringVar();ttk.Label(controls,text='Ogranicz migotanie',style='PhotoShow.TLabel').grid(row=5,column=0,sticky='w',pady=7)
        self.band_combo=ttk.Combobox(controls,textvariable=self.antibanding,width=16,state='readonly',style='PhotoShow.TCombobox');self.band_combo.grid(row=5,column=1,sticky='ew',padx=5)
        self.apply_button=ttk.Button(controls,text='Zastosuj ustawienia',command=self.apply,state='disabled',style='PhotoShow.TButton');self.apply_button.grid(row=6,column=0,columnspan=2,sticky='ew')
        self.focus_button=ttk.Button(controls,text='Ostrość i pomiar światła',command=self.meter,state='disabled',style='PhotoShow.TButton');self.focus_button.grid(row=7,column=0,columnspan=2,sticky='ew',pady=5)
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
        ttk.Label(television.body,text='Odczytane z menu telewizora:',style='PhotoShow.Muted.TLabel').pack(anchor='w')
        self.tv=tk.StringVar(value=(station.doc.get('photometry') or {}).get('tv_operator_note',''))
        ttk.Entry(television.body,textvariable=self.tv,style='PhotoShow.TEntry').pack(fill='x',pady=5)
        self.tv.trace_add('write',self.invalidate_confirmation)
        measurements=Fold(settings,'Pomiary i dowody');self.measurements_fold=measurements
        self.start_button=ttk.Button(measurements.body,text='Połącz / pokaż planszę',command=self.start,style='PhotoShow.TButton');self.start_button.pack(fill='x')
        self.measure_button=ttk.Button(measurements.body,text='Pomiar diagnostyczny · 3 klatki',command=self.capture,state='disabled',style='PhotoShow.TButton');self.measure_button.pack(fill='x',pady=5)
        tablebox=ttk.Frame(measurements.body,style='PhotoShow.Content.TFrame');tablebox.pack(fill='x')
        self.table=ttk.Treeview(tablebox,columns=('raster','neutral','clip','edge','time'),show='headings',height=5,style='Station.Treeview')
        for key,text,width in [('raster','CameraX',105),('neutral','RGB 128',120),('clip','Biel 255 · R/G/B',150),('edge','Krawędź [px]',110),('time','RGB / PNG [ms]',120)]:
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
        if station is not None and hasattr(station,'update_warnings'):station.update_warnings(result)
        self._sync_accept()

    def invalidate_confirmation(self,*_):
        # Revoke an in-flight button acceptance after settings change/close.
        # No standing declaration of physical observations is inferred.
        self.menu_epoch=getattr(self,'menu_epoch',0)+1;self.view_generation+=1;self.last=None;self._sync_accept()

    def pixel_one(self):
        from .station_window_layout import zoom
        zoom(self.preview,value=1)

    def run(self,work,done=None,on_error=None):
        if self.busy or self.owner.busy or self.closed:return False
        self._cancel_preview()
        self.busy=True;self.owner.busy=True;self._sync_accept()
        def worker():
            try:
                result=work()
                if done:self.owner.post(lambda:done(result))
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
                        if on_error:on_error(message)
                        else:self._show_problem(message)
                self.owner.post(failed)
            finally:self.owner.post(self.idle)
        self.owner.controls.submit(worker)
        return True

    def idle(self):
        self.busy=False;self.owner.busy=False;self._sync_accept()
        if self.pending_close is not None:
            callback=self.pending_close[0];self.pending_close=None;self.close(callback=callback);return
        station=getattr(self,'station',None)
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
        if not self.closed and self.active and getattr(self,'preview_ready',True) and self.auto_refresh.get() and visible:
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
                trip=age['request_duration_seconds'];text=f"odebrano {age['since_received_seconds']:.1f} s temu"
                text+=' · pobranie '+('N/A' if trip is None else f'{trip:.1f} s')
            else:text='zapisana klatka — bez bieżącego odświeżania'
            self.age_text.set(f'Kamera {w} × {h} px · {scale:.0%} · {text}')
            if (getattr(self.station,'geometry_live',False) and getattr(self.station,'live_frame_received',None) is not None
                    and self.station.geometry_preview.original_image is not None):
                canvas=self.station.geometry_preview;image=canvas.original_image
                geometry_age=phot.frame_age(self.station.live_frame_metadata or {},self.station.live_frame_received)
                geometry_text=f"odebrano {geometry_age['since_received_seconds']:.1f} s temu"
                note=' · trwa analiza — odświeżanie wstrzymane' if getattr(self.station,'geometry_measuring',False) else ''
                self.station.geometry_info.set(f'Bieżący podgląd · {image.width} × {image.height} px · {canvas.get_zoom_level():.0%} · {geometry_text}'+note)
        self.age_job=self.frame.after(500,self._tick_age)

    def _display_frame(self,image,metadata,*,live):
        same=self.preview.original_image is not None and self.preview.original_image.size==image.size
        if same:self.preview.set_image_preserve_view(image)
        else:
            self.preview.set_image_fit_to_view(image)
            if hasattr(self,'canvas_view'):self.canvas_view.fit()
        self.preview_metadata=metadata
        self.preview_received=metadata.get('host_received_monotonic_ns',time.monotonic_ns()) if live else None
        if live and hasattr(self.station,'show_camera_frame'):self.station.show_camera_frame(image)

    def refresh_preview(self):
        if hasattr(getattr(self,'station',None),'prepare_live_view'):self.station.prepare_live_view()
        elif hasattr(getattr(self,'station',None),'geometry_live'):self.station.geometry_live=True
        if not self.active or not getattr(self,'preview_ready',True):self.pending_manual_frame=True;self.start();return
        generation=self.view_generation
        def work():
            meta,png,image=phot.request_frame(self.owner.controller.channel,self.scene)
            # Integrity belongs to request_frame. A decoded, verified PNG is
            # still useful when chart recognition or calibration comparison fails.
            try:result=phot.measure(image,meta,self.scene)
            except (ValueError,KeyError,TypeError) as exc:result=dict(status='N/A',reason=str(exc),profile_geometry_verified=False)
            result['capture_purpose']='LIVE_PREVIEW_ONLY'
            return meta,image,result
        def done(value):
            if generation!=self.view_generation or not self.active or self.closed:return
            meta,image,result=value
            self.preview_count+=1;self.last=result;self._display_frame(image,meta,live=True)
            self._measurement_status(result)
            self.state.set('Podgląd kamery: odebrano pełną klatkę; potwierdzono jej integralność. '+
                ('Oba QR potwierdzają bieżącą planszę. Możesz regulować obraz.' if result.get('qr',{}).get('pair_verified')
                 else 'Nie potwierdzono bieżącej planszy; klatka służy tylko podglądowi. '+wording.problem(result.get('reason','CURRENT_TECHNICAL_CHART_QR_NOT_CONFIRMED'))))
            if getattr(self,'tv_problem',''):self.state.set('Podgląd kamery działa. Plansza na TV nie została pokazana: '+self.tv_problem)
        return self.run(work,done)

    def start(self):
        if (self.active and getattr(self,'preview_ready',False)) or self.busy:return
        self.closed=False
        if self.age_job is None:self._tick_age()
        self.directory=self.station.path.parent/'photometry'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        try:binding=geometry.binding(self.station.path) if self.station.path.exists() else None
        except (OSError,ValueError) as exc:self._show_problem(exc);return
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
            from ..ranking.usb_experiment import ExperimentControl
            native=ExperimentControl(c,'STATION_PREVIEW_READINESS').command('preflight').get('native',{})
            if any(native.get(key) for key in ('running','pending_start','finalizing')):
                raise ValueError('Telefon prowadzi analizę lub zapisuje sesję. Kalibracja czeka; obraz TV nie został zmieniony.')
            if not self.active:c.pause_for_station_measurement();self.active=True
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
            if not self.tv_problem and not (baseline.get('photometry') or {}).get('requested') and self.station.doc.get('photometry'):
                baseline=phot.restore_camera(c.channel,self.station.doc)
                self.baseline=baseline
            (self.directory/'baseline_camera.json').write_text(json.dumps(self.baseline,indent=2),encoding='utf-8')
            c.channel.resume_images();return baseline
        def failed(message):
            self.preview_ready=False;self.auto_refresh.set(False);self._cancel_preview()
            if hasattr(self.station,'geometry_pending'):self.station.geometry_pending=False
            self._show_problem(message)
        self.run(work,self.ready,on_error=failed)

    def ready(self,value):
        self.preview_ready=True
        caps=value['photometry']['capabilities'];self.capabilities=caps
        sizes=[f'{w}x{h}' for w,h in caps.get('analysis_yuv_sizes',[]) if w*h<=4*1024*1024]
        self.res_combo.configure(values=sizes)
        actual=value.get('camera_observation',{});self.resolution.set(actual.get('analysis_requested_resolution',''))
        self.wb_combo.configure(values=[f'{i}: {AWB.get(i,str(i))}' for i in caps.get('awb_modes',[]) if i!=0])
        observed=value['photometry'].get('observed') or {};mode=observed.get('awb_mode',1);self.awb.set(f'{mode}: {AWB.get(mode,str(mode))}')
        labels={0:'Wył.',1:'50 Hz',2:'60 Hz',3:'Auto'}
        self.band_combo.configure(values=[f'{i}: {labels.get(i,i)}' for i in caps.get('ae_antibanding_modes',[])])
        band=observed.get('ae_antibanding_mode');self.antibanding.set('' if band is None else f'{band}: {labels.get(band,band)}')
        self.ev.set(str(observed.get('ae_compensation',0)))
        r=caps.get('ae_compensation_range') or [0,0];self.ev_box.configure(from_=r[0],to=r[1])
        self.ae_check.configure(state='normal' if caps.get('ae_lock_available') else 'disabled')
        self.wb_check.configure(state='normal' if caps.get('awb_lock_available') else 'disabled')
        self.manual_check.configure(state='normal' if caps.get('manual_sensor') else 'disabled')
        for entry in (self.iso_entry,self.exposure_entry):entry.configure(state='normal' if caps.get('manual_sensor') else 'disabled')
        if observed.get('iso'):self.iso.set(str(observed['iso']))
        if observed.get('exposure_time_ns'):self.exposure.set(str(observed['exposure_time_ns']/1e6))
        self.ae_lock.set(bool(observed.get('ae_lock',False)));self.wb_lock.set(bool(observed.get('awb_lock',False)))
        self.meter_request=(self.station.doc.get('photometry') or {}).get('metering_request')
        for button in (self.measure_button,self.res_button,self.apply_button,self.focus_button,self.refresh_button):button.configure(state='normal')
        self.camera_info.set(f"Krok EV: {caps.get('ae_compensation_step_ev','N/A')}; obszary AE/AWB/AF: {caps.get('max_regions_ae','N/A')}/{caps.get('max_regions_awb','N/A')}/{caps.get('max_regions_af','N/A')}. Ręczne ISO/czas: {'tak' if caps.get('manual_sensor') else 'nie'}. Zmiana rastra wymaga kontroli H i ROI.")
        self.state.set('Telefon połączony. Czekam na pierwszy pełny obraz kamery; ustawienia aparatu są dostępne.'
            if not self.tv_problem else 'Telefon połączony. Nie pokazano planszy na TV: '+self.tv_problem)
        self.age_text.set('Kamera · połączono; oczekiwanie na obraz')

    def command(self,action,**fields):
        self.invalidate_confirmation()
        if not self.active:self.state.set('Najpierw pokaż planszę i odczytaj aparat.');return
        self.state.set('Wysłano ustawienia. Czekam na ich potwierdzenie w kolejnych klatkach kamery.')
        def work():
            result=phot.camera_command(self.owner.controller.channel,action,**fields)
            path=self.directory/('command_'+str(time.time_ns())+'.json');path.write_text(json.dumps(dict(action=action,fields=fields,response=result),indent=2),encoding='utf-8')
            return result
        self.run(work,lambda r:self.state.set('Telefon potwierdził ustawienia aparatu na trzech świeżych klatkach. Sprawdź efekt w podglądzie i wykonaj nowe pomiary przed zatwierdzeniem.'))

    def apply(self):
        try:
            settings=dict(ae_compensation=int(self.ev.get()),awb_mode=int(self.awb.get().split(':')[0]))
            if self.antibanding.get():settings['ae_antibanding_mode']=int(self.antibanding.get().split(':')[0])
            if self.capabilities.get('ae_lock_available'):settings['ae_lock']=self.ae_lock.get()
            if self.capabilities.get('awb_lock_available'):settings['awb_lock']=self.wb_lock.get()
            if self.capabilities.get('manual_sensor'):
                settings['manual_exposure']=self.manual.get()
                if self.manual.get():settings.update(iso=int(self.iso.get()),exposure_time_ns=round(float(self.exposure.get().replace(',','.'))*1e6))
            self.command('apply',settings=settings)
        except ValueError:self.state.set('Wybierz balans bieli z listy, całkowitą liczbę kroków korekty jasności oraz poprawne ISO i czas naświetlania.')

    def set_resolution(self):
        try:w,h=map(int,self.resolution.get().split('x'));self.command('resolution',width=w,height=h)
        except ValueError:self.state.set('Wybierz rozdzielczość z listy obsługiwanej przez aparat.')

    def meter(self):
        if not self.last or self.last['status']!='MEASURED':self.state.set('Najpierw zmierz klatkę, aby wskazać środek rzeczywistego pola fotografii.');return
        import numpy as np
        r=self.scene['manifest']['layout']['photo_rect'];center=[(r[0]+r[2])/2,(r[1]+r[3])/2]
        point=geometry.project([center],self.last['geometry']['matrix_tv_to_camera'])[0]
        flags=1
        if self.capabilities.get('max_regions_ae',0)>0:flags|=2
        if self.capabilities.get('max_regions_awb',0)>0:flags|=4
        self.meter_request=dict(x=float(point[0]),y=float(point[1]),flags=flags,size=.30)
        self.command('meter',**self.meter_request)

    def _measure_three(self,note,acceptance,epoch,*,scene=None):
        # A new geometry reference is used only for assessment. Requests retain
        # the existing displayed scene/USB identity, recorded in frame.json.
        scene=self.scene if scene is None else scene
        rows=[]
        for _ in range(3):
            meta,png,image=phot.request_frame(self.owner.controller.channel,self.scene)
            measured=phot.measure(image,meta,scene);measured['tv_operator_note']=note
            phot.qualify_final_frame(measured,operator_acceptance=acceptance if epoch==self.menu_epoch else None)
            measured['menu_epoch']=epoch
            folder=self.directory/('frame_'+str(time.time_ns()));phot.save_measurement(folder,image,png,meta,measured)
            rows.append((folder,measured))
            self.owner.post(lambda row=(folder,measured):self.add_results([row]))
        return rows

    def capture(self):
        if not self.active or self.busy:return
        epoch=self.menu_epoch;note=self.tv.get().strip()
        self.state.set('Pomiar diagnostyczny trzech pełnych klatek kamery…')
        self.run(lambda:self._measure_three(note,None,epoch))

    def accept_calibration(self):
        if not self.active or self.busy or self.owner.busy or self.closed:return
        if getattr(self,'tv_problem',''):
            self.state.set('Nie potwierdzono pokazania planszy na właściwym TV. '+self.tv_problem);return
        frame=self.preview_metadata or {}
        if self.preview_received is None or not all(frame.get(k) for k in ('frame_id','png_sha256','rgb_sha256','source_timestamp_nanos')):
            self.state.set('Brak bieżącej klatki do zaakceptowania. Kliknij „Odśwież”, sprawdź obraz i naciśnij „Zatwierdź kalibrację”.');return
        self.auto_refresh.set(False);self._cancel_preview();epoch=self.menu_epoch;note=self.tv.get().strip()
        acceptance=dict(action='ACCEPT_DISPLAYED_IMAGE',source='CALIBRATION_ACCEPT_BUTTON',
            action_id=uuid.uuid4().hex,clicked_at=geometry.utc(),station_sha256=self.station.doc['sha256'],
            displayed_frame={k:deepcopy(frame[k]) for k in ('frame_id','png_sha256','rgb_sha256','source_timestamp_nanos')},
            scope='VISUAL_ACCEPTANCE_ONLY_NO_NEW_PHYSICAL_MEASUREMENTS')
        self.state.set('Zatwierdzanie: trzy nowe klatki, kontrola planszy, integralności obrazu, obszaru analizy i ustawień aparatu…')
        def work():
            from .final_station import save_context
            rows=self._measure_three(note,acceptance,epoch)
            if epoch!=self.menu_epoch or self.pending_close is not None:raise ValueError('Potwierdzenie zostało cofnięte lub okno jest zamykane; nie zatwierdzono kalibracji.')
            current=phot.camera_command(self.owner.controller.channel,'status',confirm=True)
            candidate=phot.accepted_revision(self.station.doc,[folder/'measurement.json' for folder,_ in rows],current,
                tv_note=note,meter_request=self.meter_request or {},operator_source='OPERATOR_GUI_ACCEPT',operator_acceptance=acceptance)
            if epoch!=self.menu_epoch or self.pending_close is not None:raise ValueError('Potwierdzenie zmieniło się podczas kontroli; nie zatwierdzono kalibracji.')
            return save_context(self.station.path,candidate)
        self.run(work,self.accepted_result)

    def accepted_result(self,saved):
        self.station.doc=saved;self.accepted=True
        self.owner.controller.photometry_verified=True
        binding=geometry.binding(self.station.path);self.station.app.bind_station(binding);self.owner.station_binding=binding
        self.station.describe()
        self.state.set(f"Zapisano rewizję {saved['revision']}. Geometria i ustawienia obrazu zostały potwierdzone. Gotowość zapisu eksperymentu jest oceniana osobno poniżej.")

    def add_results(self,rows):
        for folder,r in rows:
            index=str(len(self.results));self.results.append((folder,r));self.last=r
            if r['status']=='MEASURED':
                p={a['name']:a for a in r['patches']};rgb='/'.join(f'{n:.0f}' for n in p['gray_128']['mean_rgb'])
                clip='/'.join(f'{100*n:.0f}%' for n in p['gray_255']['clipped_255_channel_fraction']);edge=p['slanted_edge'].get('edge',{}).get('width_10_90_camera_px')
                edge='N/A' if edge is None else f'{edge:.2f}';t=r['timing'];timing=f"{t['conversion_ms']:.1f} / {t['encode_ms']:.0f}"
            else:rgb=wording.problem(r.get('reason','Nie rozpoznano planszy; odśwież klatkę.'));clip=edge=timing='N/A'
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
            self.run(work,done);return False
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
