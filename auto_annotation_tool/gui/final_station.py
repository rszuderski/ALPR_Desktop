"""Small station panel inside the existing FINAL window, plus Sortownia handoff."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import threading
import time
import uuid
import tkinter as tk
from tkinter import ttk,filedialog,messagebox

from PIL import ImageDraw
from ..ranking import station_geometry as geometry, sorter_bridge, final180_markers as markers
from ..gt_pack import _atomic_write_json
from . import station_messages as wording


def read_context(project_path):
    meta=sorter_bridge.inspect_project(project_path)
    directory=sorter_bridge.station_directory(meta['project_id']);path=directory/'station_geometry.json'
    doc=geometry.load(path) if path.exists() else geometry.new_profile(project_path,meta['project_id'])
    return meta,path,doc


def save_context(path,doc):
    """One native F3 background reused by Sortownia's existing photo renderer."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    board=markers.layout_f3(1920,1080)
    manifest=dict(layout=board,exposures=[]);sha=geometry.fingerprint(manifest)
    token=markers.payload(manifest,sha,hashlib.sha256(doc['station_id'].encode()).hexdigest()[:32],'TEST_ONLY','T',test_only=True)
    image,_=markers.render(None,board,token)
    ImageDraw.Draw(image).text((400,22),'PODGLAD F3 - nie jest plansza synchronizacji',fill='white')
    background=path.parent/'f3_preview.png'
    if not background.exists():image.save(background)
    preview_sha=hashlib.sha256(background.read_bytes()).hexdigest()
    if doc.get('preview') and doc['preview']['sha256']!=preview_sha:
        raise ValueError('Zapisany podgląd F3 zmienił się poza programem.')
    value=deepcopy(doc);value['preview']=dict(path=str(background),sha256=hashlib.sha256(background.read_bytes()).hexdigest(),
        purpose='PREVIEW_ONLY_NOT_ACQUISITION_IDENTITY',size=[1920,1080],renderer='final180_markers.render + presentation_profile.paste_photo')
    previous=geometry.load(path) if path.exists() else None
    if previous:
        if (previous['station_id'],previous['revision'])!=(doc['station_id'],doc['revision']):
            raise ValueError('Profil zmienił się w innym oknie. Wczytaj go ponownie.')
        semantic=lambda d:{k:v for k,v in d.items() if k not in ('sha256','revision','updated_at')}
        if semantic(previous)==semantic(value):return previous
    return geometry.save(path,value,expected_sha=previous['sha256'] if previous else None)


class StationActions:
    def release_station_preview(self,callback):
        """Release only our calibration lease for an explicit material/show action."""
        station=getattr(self,'station_window',None)
        panel=getattr(station,'photometry_panel',None)
        if station is None:return False
        if station.geometry_measuring:
            self.status.set('Trwa pomiar MT. Poczekaj na pobranie i zapis sesji przed zmianą materiału.');return True
        if panel is None or not (panel.active or panel.busy):return False
        if getattr(self,'_releasing_station_preview',False):return True
        self._releasing_station_preview=True
        def released():
            self._releasing_station_preview=False
            if not self.closed:callback()
        panel.close(callback=released)
        return True

    def open_station(self,view='geometry'):
        if self.closed or self.mode in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION') or self._post_roll_hold:return
        tabs=getattr(self,'workspace_tabs',None)
        if tabs is not None:
            page=self.optics_page if view=='photo' else self.geometry_page
            if tabs.select()!=str(page):tabs.select(page)
        old=getattr(self,'station_window',None)
        if old is not None and old.window.winfo_exists():old.show_view(view);return
        if getattr(self,'_station_loading',False):return
        path=getattr(self,'sorter_project_path',None) or sorter_bridge.latest_project()
        if path is None:
            path=filedialog.askopenfilename(parent=self.window,title='Projekt Sortowni',filetypes=[('Projekt Sortowni','*.sortownia.json')])
        if not path:return
        self._station_loading=True
        def ready(context):
            self.sorter_project_path=str(path);self.station_window=StationWindow(self,*context)
            self._station_loading=False
            self.status.set('Profil stanowiska otwarty. Plansza techniczna służy geometrii; barwę i ostrość sprawdzisz w „Obraz i optyka”.')
            self.station_window._view_changed()
        def failed(exc):
            self._station_loading=False;self.status.set('Nie odczytano projektu stanowiska: '+wording.problem(exc))
        self.background(lambda:read_context(path),ready,failed)

    def launch_sorter(self):
        if not self.material_actions_available():return
        panel=getattr(self,'station_window',None)
        if panel is None or not panel.window.winfo_exists():
            self.open_station();self.status.set('W panelu stanowiska wybierz „Otwórz Sortownię”. Projekt jest już wskazany.');return
        panel.launch_sorter()

    def station_display_observed(self,manifest,identity,monitor,window_geometry):
        panel=getattr(self,'station_window',None)
        if panel is None or not panel.window.winfo_exists():return
        panel.ticket=geometry.technical_record(manifest,identity,monitor,window_geometry)
        path=panel.path.parent/('technical_'+identity['technical_id']+'.json')
        _atomic_write_json(path,panel.ticket)
        panel.doc['technical_display_path']=str(path)
        panel.doc['technical_display_sha256']=panel.ticket['sha256']
        panel.doc['status']='AWAITING_VERIFICATION'
        panel.doc=save_context(panel.path,geometry.seal(panel.doc))
        panel.describe('Plansza techniczna jest widoczna. Zapisz kilka klatek i wyeksportuj nową sesję telefonu.')

    def station_start_gate(self,manifest,monitor):
        binding=(manifest.get('configuration') or {}).get('station_geometry')
        if not binding:return  # old preparations retain their established gates
        current=geometry.load(binding['path'])
        if current['sha256']!=binding['sha256']:raise ValueError('Profil stanowiska zmienił się. Przygotuj nową wersję pokazu z aktualnym profilem.')
        status=geometry.current_status(current,monitor=monitor)
        if not status['ok']:raise ValueError('Stanowisko: '+' '.join(status['reasons'])+' Użyj „Ustaw stanowisko”.')
        if current.get('recording_readiness',{}).get('status')=='NO_GO':
            raise ValueError(wording.recording(current,details=True))


class StationWindow:
    def __init__(self,app,meta,path,doc):
        from .station_window_layout import styles,WindowPlacement,Fold,tool,zoom,PreviewView
        from .photo_presentation_layout import ScrollPanel,ellipsis_label
        from .zoomable_canvas import ZoomableCanvas
        self.app=app;self.meta=meta;self.path=Path(path);self.doc=doc;self.ticket=None;self.process=None
        self.job=None;self.loading=True;self.full_view=False;self._closing=False;self.image_generation=0
        self.geometry_live=True;self.geometry_pending=False;self.geometry_measuring=False;self.geometry_control=None;self.geometry_cancel=threading.Event()
        self.archive_capture_id=None;self.geometry_accepting=False
        self.live_frame_metadata=None;self.live_frame_received=None
        from . import mobile_import_preferences as prefs
        store=prefs.session();self.preview_auto=tk.BooleanVar(value=store.get('station_window','preview_auto',True) if store else True)
        self.embedded=hasattr(app,'workspace_tabs')
        self.window=app.window if self.embedded else tk.Toplevel(app.window)
        if not self.embedded:self.window.title('Ustaw stanowisko — ALPR Desktop')
        # No transient/grab: Windows keeps native minimize, maximize and taskbar behavior.
        self.window._aat_skip_window_recovery=True
        if not self.embedded:self.window.minsize(1000,680)
        if not self.embedded:self.window.protocol('WM_DELETE_WINDOW',self.close)
        styles(self.window)
        self.shell=app.workspace if self.embedded else ttk.Frame(self.window,padding=(12,8),style='PhotoShow.TFrame')
        if not self.embedded:self.shell.pack(fill='both',expand=True)
        self.shell.columnconfigure(0,weight=1);self.shell.rowconfigure(0 if self.embedded else 1,weight=1)
        # One header, managed inside the selected Notebook page. The Notebook
        # itself never moves or changes parent when a page is selected.
        self.header=ttk.Frame(app.workspace_tabs if self.embedded else self.shell,style='PhotoShow.TFrame')
        self.header.grid(in_=app.geometry_page if self.embedded else self.shell,row=0,column=0,sticky='ew',pady=(0,8));self.header.columnconfigure(1,weight=1)
        ttk.Label(self.header,text='Ustaw stanowisko',style='Station.Title.TLabel').grid(row=0,column=0,padx=(0,18))
        self.project_caption=tk.StringVar(value=Path(meta['project_path']).stem.replace('.sortownia',''))
        ellipsis_label(self.header,self.project_caption).grid(row=0,column=1,sticky='ew')
        self.actions_button=ttk.Menubutton(self.header,text='Działania',style='PhotoShow.TMenubutton');self.actions_button.grid(row=0,column=2,padx=(8,0))
        menu=tk.Menu(self.actions_button,tearoff=False);self.actions_button.configure(menu=menu)
        for label,command in [('Inny projekt…',self.choose_project),('Otwórz Sortownię',self.launch_sorter),('Odbierz zapisany zbiór',self.receive_material),('Zmieniono położenie stanowiska',self.invalidate),('Otwórz katalog dowodów',self.open_evidence)]:menu.add_command(label=label,command=command)
        if self.embedded:
            self.notebook=app.workspace_tabs;self.geometry_view=app.geometry_page;self.photo_view=app.optics_page
        else:
            self.notebook=ttk.Notebook(self.shell,style='Station.TNotebook');self.notebook.grid(row=1,column=0,sticky='nsew')
            self.geometry_view=ttk.Frame(self.notebook,style='PhotoShow.Card.TFrame');self.photo_view=ttk.Frame(self.notebook,style='PhotoShow.Card.TFrame')
            self.notebook.add(self.geometry_view,text='Geometria');self.notebook.add(self.photo_view,text='Obraz i optyka')
        self.geometry_view.columnconfigure(0,weight=1);self.geometry_view.rowconfigure(2 if self.embedded else 1,weight=1)
        bar=ttk.Frame(self.geometry_view,padding=(6,5),style='PhotoShow.Content.TFrame');bar.grid(row=1 if self.embedded else 0,column=0,sticky='ew')
        ttk.Checkbutton(bar,text='Auto',variable=self.preview_auto,command=self.geometry_auto_changed,style='PhotoShow.TCheckbutton').pack(side='left',padx=(0,8))
        tool(bar,'↻',self.refresh_camera,'Odśwież pełną klatkę z kamery telefonu')
        tool(bar,'Dopasuj',lambda:self.geometry_canvas_view.fit(),'Dopasuj pełną zapisaną klatkę')
        tool(bar,'1:1',lambda:zoom(self.geometry_preview,value=1),'Jeden piksel obrazu na jeden piksel ekranu')
        tool(bar,'−',lambda:zoom(self.geometry_preview,factor=.8),'Pomniejsz');tool(bar,'+',lambda:zoom(self.geometry_preview,factor=1.25),'Powiększ')
        tool(bar,'Pełny widok',self.toggle_full_view,'Powiększ obszar obrazu; Esc przywraca kontrolki')
        self.geometry_info=tk.StringVar(value='Bieżący podgląd · nie odebrano klatki')
        ellipsis_label(bar,self.geometry_info).pack(side='left',fill='x',expand=True,padx=8)
        ttk.Button(bar,text='Ustawienia ▾',style='Tool.PhotoShow.TButton',command=self.toggle_geometry_settings).pack(side='right')
        self.geometry_work=ttk.Panedwindow(self.geometry_view,orient='horizontal',style='PhotoShow.TPanedwindow');self.geometry_work.grid(row=2 if self.embedded else 1,column=0,sticky='nsew')
        self.geometry_preview=ZoomableCanvas(self.geometry_work,bg='#e7ede9',highlightthickness=0,width=600,height=500);self.geometry_work.add(self.geometry_preview,weight=4)
        self.geometry_canvas_view=PreviewView(self.geometry_preview,self._geometry_caption)
        self.geometry_side=ScrollPanel(self.geometry_work);self.geometry_side.frame.configure(width=340);self.geometry_work.add(self.geometry_side.frame,weight=0);self.geometry_settings_open=True
        parent=self.geometry_side.content
        self.basic_panel=ttk.Frame(parent,padding=8,style='PhotoShow.Content.TFrame');self.basic_panel.pack(fill='x',pady=(0,8))
        self.basic_panel.columnconfigure(0,weight=1)
        self.device_info=tk.StringVar();self.control_result=tk.StringVar();self.distance_note=tk.StringVar()
        from .photo_presentation_layout import wrapping
        for row,var in enumerate((self.device_info,self.control_result,self.distance_note)):
            wrapping(ttk.Label(self.basic_panel,textvariable=var,width=1,style='PhotoShow.TLabel')).grid(row=row,column=0,sticky='ew',pady=(0,8))
        self.final_distance=tk.StringVar(value='')
        distance_row=ttk.Frame(self.basic_panel,style='PhotoShow.Content.TFrame');distance_row.grid(row=3,column=0,sticky='ew');distance_row.columnconfigure(1,weight=1)
        ttk.Label(distance_row,text='Nowy pomiar [cm]',style='PhotoShow.TLabel').grid(row=0,column=0,sticky='w')
        ttk.Entry(distance_row,textvariable=self.final_distance,width=8,style='PhotoShow.TEntry').grid(row=0,column=1,sticky='ew',padx=(8,0))
        wrapping(ttk.Label(self.basic_panel,text='Wpisz tylko po zmierzeniu odległości. Puste pole nie oznacza nowego pomiaru.',width=1,style='PhotoShow.Muted.TLabel')).grid(row=4,column=0,sticky='ew',pady=6)
        self.board_button=ttk.Button(self.basic_panel,text='Wykonaj pomiar geometrii',style='Primary.PhotoShow.TButton',command=self.measure_geometry);self.board_button.grid(row=5,column=0,sticky='ew',pady=(4,8))
        self.live_button=ttk.Button(self.basic_panel,text='Bieżący podgląd kamery',style='PhotoShow.TButton',command=self.refresh_camera);self.live_button.grid(row=6,column=0,sticky='ew')
        menu.add_command(label='Pokaż samą planszę',command=self.show_board)
        dimensions=Fold(parent,'Wymiary i obliczenia');settings=dimensions.body;settings.columnconfigure(1,weight=1)
        self.width=tk.StringVar(value=str(doc['tv']['active_size_mm'][0]));self.height=tk.StringVar(value=str(doc['tv']['active_size_mm'][1]))
        self.margin=tk.StringVar(value=str(doc['optimization']['margin_fraction'][0]*100));self.distance=tk.StringVar(value='' if doc['reference_distance']['value_mm'] is None else str(doc['reference_distance']['value_mm']/10))
        for row,label,var in ((0,'Szerokość TV [mm]',self.width),(1,'Wysokość TV [mm]',self.height),(2,'Margines [%]',self.margin),(3,'Odniesienie [cm]',self.distance)):
            ttk.Label(settings,text=label,style='PhotoShow.TLabel').grid(row=row,column=0,sticky='w',pady=4)
            ttk.Entry(settings,textvariable=var,width=10,style='PhotoShow.TEntry').grid(row=row,column=1,sticky='ew',padx=(8,0))
        self.measured_tv=tk.BooleanVar(value=doc['tv']['dimensions_source']=='OPERATOR_MEASURED_ACTIVE_AREA_MM')
        ttk.Checkbutton(settings,text='Zmierzono pole czynne TV',variable=self.measured_tv,style='PhotoShow.TCheckbutton').grid(row=5,column=0,columnspan=2,sticky='w',pady=6)
        ttk.Label(settings,text='Od matrycy TV do przedniej powierzchni obiektywu.',wraplength=290,style='PhotoShow.Muted.TLabel').grid(row=6,column=0,columnspan=2,sticky='w')
        ttk.Button(settings,text='Oblicz odległość',style='PhotoShow.TButton',command=self.calculate).grid(row=7,column=0,columnspan=2,sticky='ew',pady=(8,0))
        detail=Fold(parent,'Szczegóły pomiaru i archiwum');self.measurement_details=detail
        self.capture_choice=tk.StringVar();self.capture_combo=ttk.Combobox(detail.body,textvariable=self.capture_choice,state='readonly',width=1,style='PhotoShow.TCombobox')
        self.capture_combo.pack(fill='x');self.capture_combo.bind('<<ComboboxSelected>>',self.select_capture)
        self.archive_description=tk.StringVar()
        self.archive_label=wrapping(ttk.Label(detail.body,textvariable=self.archive_description,width=1,style='PhotoShow.TLabel'))
        self.archive_label.pack(fill='x',pady=8)
        self.import_button=ttk.Button(detail.body,text='Wczytaj archiwalną sesję…',style='PhotoShow.TButton',command=self.import_capture);self.import_button.pack(fill='x',pady=(0,8))
        self.details=tk.Text(detail.body,height=12,width=1,wrap='word',relief='flat',font=('Segoe UI',9),background='white',foreground='#182b25')
        self.details.pack(fill='both',expand=True)
        self.geometry_side.install()
        self.photo_view.columnconfigure(0,weight=1);self.photo_view.rowconfigure(1 if self.embedded else 0,weight=1)
        self.footer=ttk.Frame(self.shell,padding=(0,8,0,0),style='PhotoShow.TFrame');self.footer.grid(row=2,column=0,sticky='ew');self.footer.columnconfigure(0,weight=1)
        self.message=tk.StringVar();self.warning=tk.StringVar()
        self.message_label=ttk.Label(self.footer,textvariable=self.message,style='Station.Status.TLabel',wraplength=1100);self.message_label.grid(row=0,column=0,columnspan=2,sticky='ew')
        self.warning_label=ttk.Label(self.footer,textvariable=self.warning,style='Station.Warning.TLabel',wraplength=1100);self.warning_label.grid(row=1,column=0,columnspan=2,sticky='ew',pady=(4,0))
        self.approval_row=ttk.Frame(self.footer,style='PhotoShow.TFrame');self.approval_row.grid(row=2,column=0,columnspan=2,sticky='ew',pady=(7,0));self.approval_row.columnconfigure(0,weight=1)
        self.operator_area=ttk.Frame(self.approval_row,style='PhotoShow.TFrame');self.operator_area.grid(row=0,column=0,sticky='ew')
        self.geometry_hint=ttk.Label(self.operator_area,text='„Zatwierdź kalibrację” akceptuje bieżący obraz i uruchamia kontrole automatyczne.',style='Station.Status.TLabel');self.geometry_hint.pack(anchor='w')
        self.accept_button=ttk.Button(self.approval_row,text='Zatwierdź kalibrację',style='Primary.PhotoShow.TButton',command=self.approve_current);self.accept_button.grid(row=0,column=1,padx=(12,0))
        self._escape_binding=self.window.bind('<Escape>',lambda e:self.toggle_full_view() if self.full_view else None,add='+')
        self._configure_binding=self.window.bind('<Configure>',self._wrap_status,add='+');self._tab_binding=self.notebook.bind('<<NotebookTabChanged>>',self._view_changed,add='+')
        for variable in (self.width,self.height,self.margin,self.distance,self.measured_tv):variable.trace_add('write',self.changed)
        self.placement=app.workspace_placement if self.embedded else WindowPlacement(self.window)
        self.refresh_captures();self.loading=False;self.describe()
        self.geometry_canvas_view.empty('Podgląd kamery telefonu.\n\nKliknij „Odśwież” lub „Wykonaj pomiar geometrii”.\nZapisane pomiary otworzysz w sekcji „Szczegóły pomiaru i archiwum”.')
        from .photo_presentation_layout import local_control_surfaces
        local_control_surfaces(self.window)
        if self.embedded:self._view_changed()

    def _wrap_status(self,event):
        if event.widget is self.window:
            for label in (self.message_label,self.warning_label):label.configure(wraplength=max(300,self.window.winfo_width()-40))

    def error(self,exc):self.describe('Nie wykonano operacji: '+wording.problem(exc))

    def open_evidence(self):
        import os
        if self.path.parent.exists():os.startfile(self.path.parent)

    def toggle_geometry_settings(self):
        if self.geometry_settings_open:self.geometry_work.forget(self.geometry_side.frame)
        else:self.geometry_work.add(self.geometry_side.frame,weight=0)
        self.geometry_settings_open=not self.geometry_settings_open

    def open_photometry(self):
        self.notebook.select(self.photo_view);self._view_changed()

    def show_view(self,view='geometry'):
        page=self.photo_view if view=='photo' else self.geometry_view
        if self.notebook.select()!=str(page):self.notebook.select(page)
        self._view_changed()

    def _view_changed(self,_event=None):
        if self.loading or self._closing:return
        if self.embedded and not self.full_view:
            self.header.grid(in_=self.notebook.select(),row=0,column=0,sticky='ew',pady=(0,8))
        if self.embedded and self.notebook.select()==str(self.app.presentation_page):
            panel=getattr(self,'photometry_panel',None)
            if panel is not None:panel._cancel_preview()
            self.footer.grid_remove();return
        if not self.embedded:self.header.grid()
        self.footer.grid()
        if getattr(self.app,'mode','IDLE') in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION'):
            self.message.set('Trwa pokaz lub analiza telefonu. Podgląd kalibracji jest wstrzymany do zakończenia.');return
        photo=self.notebook.select()==str(self.photo_view)
        panel=getattr(self,'photometry_panel',None)
        if photo:
            if panel is None:
                from .station_photometry_panel import PhotometryPanel
                panel=self.photometry_panel=PhotometryPanel(self,self.photo_view)
            panel.frame.grid(row=1 if self.embedded else 0,column=0,sticky='nsew');self.geometry_hint.pack_forget()
            panel.enter()
        else:
            if panel is None and self.preview_auto.get():panel=self.ensure_preview()
            self.geometry_hint.pack(anchor='w');self.describe()
            if panel is not None and not panel.closed:
                if self.geometry_live and panel.preview_received is not None and panel.preview.original_image is not None:self.show_camera_frame(panel.preview.original_image)
                panel._schedule_preview()
        self.update_accept()

    def ensure_preview(self):
        if getattr(self.app,'mode','IDLE') in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION'):
            self.message.set('Trwa pokaz. Zakończ go przed uruchomieniem podglądu kalibracji.');return None
        panel=getattr(self,'photometry_panel',None)
        if panel is None:
            from .station_photometry_panel import PhotometryPanel
            panel=self.photometry_panel=PhotometryPanel(self,self.photo_view)
        panel.enter();return panel

    def prepare_live_view(self):
        if not self.geometry_live:
            self.image_generation+=1;self.live_frame_metadata=None;self.live_frame_received=None
            self.measurement_details.set(False);self.geometry_side.canvas.yview_moveto(0)
            self.geometry_canvas_view.empty('Bieżący podgląd — czekam na nową klatkę kamery.\nArchiwalny obraz nie jest używany do zatwierdzenia.')
            self.geometry_info.set('Bieżący podgląd · oczekiwanie na nową klatkę')
            self.message.set('Bieżący podgląd: czekam na nową klatkę kamery. Archiwum pozostaje w szczegółach pomiaru.')
        self.geometry_live=True;self.archive_capture_id=None
        self.control_summary();self.update_accept()

    def refresh_camera(self):
        self.prepare_live_view();panel=self.ensure_preview()
        if panel is not None:
            if panel.busy:panel.pending_manual_frame=True
            else:panel.refresh_preview()

    def geometry_auto_changed(self):
        if self.preview_auto.get():self.prepare_live_view()
        panel=self.ensure_preview()
        if panel is None:return
        panel.auto_changed()
        if self.preview_auto.get():self.geometry_live=True

    def show_camera_frame(self,image):
        if not self.geometry_live or self._closing:return
        self.image_generation+=1;canvas=self.geometry_preview
        if canvas.original_image is not None and canvas.original_image.size==image.size:canvas.set_image_preserve_view(image)
        else:canvas.set_image_fit_to_view(image);self.geometry_canvas_view.fit()
        panel=getattr(self,'photometry_panel',None)
        self.live_frame_metadata=deepcopy(panel.preview_metadata) if panel is not None else None
        self.live_frame_received=panel.preview_received if panel is not None else None
        self.control_summary();self.update_accept()

    def preview_idle(self):
        panel=getattr(self,'photometry_panel',None)
        if self.geometry_pending and panel and panel.preview_ready and not self._closing:
            self.window.after_idle(self.measure_geometry);return True
        return False

    def measure_geometry(self):
        if self._closing or self.geometry_measuring or self.geometry_accepting:return
        self.prepare_live_view()
        self.geometry_pending=True;panel=self.ensure_preview()
        if panel is None:self.geometry_pending=False;return
        if panel.busy or panel.owner.busy:return
        if not panel.active or not panel.preview_ready:panel.start();return
        self.geometry_pending=False;self.geometry_measuring=True;self.geometry_cancel.clear();self.geometry_live=True
        self.board_button.configure(state='disabled');panel._cancel_preview()
        self.control_summary()
        from ..ranking import station_usb,station_photometry as phot
        folder=self.path.parent/'geometry_usb';folder.mkdir(parents=True,exist_ok=True)
        pending=folder/'pending.json'
        try:
            self.doc=save_context(self.path,self.inputs());profile=deepcopy(self.doc)
            old=json.loads(pending.read_bytes()) if pending.exists() else None
        except (OSError,ValueError) as exc:
            self.geometry_measuring=False;self.board_button.configure(state='normal');self.error(exc);return
        progress=lambda message:panel.owner.post(lambda:self.message.set(wording.operator_text(message)))
        def work():
            if old and old.get('start_sent'):
                return station_usb.recover_trial(panel.owner.controller,old['directory'],progress=progress)
            directory=folder/('trial_'+str(time.time_ns()))
            # New QR pair prevents an old preview from becoming this trial.
            value=phot.scene(geometry.binding(self.path))
            observed=panel.owner.post(lambda:self.app.show_usb_preview(value)).result(timeout=15)
            monitor=panel.owner.post(lambda:self.app._select_monitor()).result(timeout=15)
            ticket=geometry.technical_record(value['manifest'],dict(technical_id=value['run_id'],manifest_sha256=value['manifest_sha'],token=value['tokens']),monitor,observed)
            panel.scene=value;panel.display_observed=observed;panel.tv_problem=''
            station_usb.write(pending,dict(directory=str(directory),start_sent=False,purpose='EXPLICIT_GEOMETRY_BUTTON'))
            return station_usb.run_trial(panel.owner.controller,value,ticket,directory,profile,progress=progress,cancel=self.geometry_cancel,
                control_ready=lambda control:setattr(self,'geometry_control',control),meter_request=panel.meter_request,
                on_start_intent=lambda:station_usb.write(pending,dict(directory=str(directory),start_sent=True,purpose='EXPLICIT_GEOMETRY_BUTTON')))
        def done(result):
            self.geometry_measuring=False;self.board_button.configure(state='normal')
            capture=result['capture'];ticket=result['ticket'];directory=Path(result['directory'])
            if self._closing:return
            if self.doc['sha256']!=profile['sha256']:
                self.error('Ustawienia stanowiska zmieniły się podczas pomiaru. Zachowano sesję; ponów jej pobranie przyciskiem pomiaru, bez nowego START.');return
            self.ticket=ticket;self.doc['technical_display_path']=str(directory/'technical_display.json');self.doc['technical_display_sha256']=ticket['sha256']
            if not any(c.get('archive_sha256')==capture['archive_sha256'] and c.get('ticket_sha256')==capture['ticket_sha256'] for c in self.doc['captures']):self.doc['captures'].append(capture)
            self.doc['selected_capture']=next(c['capture_id'] for c in self.doc['captures'] if c['archive_sha256']==capture['archive_sha256'] and c['ticket_sha256']==capture['ticket_sha256'])
            self.doc['status']='AWAITING_VERIFICATION';self.doc['recording_readiness']=deepcopy(capture['recording_readiness'])
            self.doc=save_context(self.path,geometry.seal(self.doc))
            station_usb.write(pending,dict(directory=str(directory),start_sent=False,imported=True,session_id=capture['session_id']))
            self.refresh_captures();self.update_accept()
            detail=f"Kalibracja geometryczna: {capture['qualified_frames']}/{capture['examined_frames']} klatek spełnia kryteria ekranu i obszaru analizy. "
            detail+=wording.capture_problems(capture) if capture['status']!='PASS' else 'Wynik zapisano do przeglądu i zatwierdzenia. '
            detail+=wording.recording(dict(captures=[capture],selected_capture=capture['capture_id']))
            if result.get('preview_resume_error'):panel.preview_ready=False;detail+=' Podgląd: '+wording.problem(result['preview_resume_error'])
            self.describe(detail)
        def failed(message):
            self.geometry_measuring=False;self.board_button.configure(state='normal');self.error(message)
            panel.preview_ready=False
        panel.run(work,done,on_error=failed)

    def update_accept(self):
        if not self.window.winfo_exists():return
        panel=getattr(self,'photometry_panel',None)
        photo=self.notebook.select()==str(self.photo_view)
        enabled=not self._closing
        if photo:
            latest=(panel.last or {}) if panel else {}
            enabled=bool(panel and panel.active and panel.preview_ready and not panel.busy and panel.preview_received is not None
                and not panel.tv_problem and self.doc.get('status')=='VERIFIED' and latest.get('profile_geometry_verified') is True
                and latest.get('chart_content',{}).get('status')=='PASS')
        else:enabled=bool(enabled and self.can_accept_geometry())
        self.accept_button.configure(state='normal' if enabled else 'disabled')

    def can_accept_geometry(self):
        panel=getattr(self,'photometry_panel',None);frame=self.live_frame_metadata or {}
        latest=(panel.last or {}) if panel is not None else {}
        return bool(self.geometry_live and not self.geometry_measuring and not self.geometry_accepting
            and (self.capture() or {}).get('status')=='PASS' and panel and panel.active and panel.preview_ready
            and not panel.busy and not panel.owner.busy and not panel.tv_problem and panel.preview_received is not None
            and self.geometry_preview.original_image is not None and frame==panel.preview_metadata
            and latest.get('status')=='MEASURED' and latest.get('qr',{}).get('pair_verified') is True
            and latest.get('chart_content',{}).get('status')=='PASS'
            and all(frame.get(k) for k in ('frame_id','png_sha256','rgb_sha256','source_timestamp_nanos')))

    def approve_current(self):
        if self.notebook.select()==str(self.photo_view):self.photometry_panel.accept_calibration()
        else:self.confirm()

    def photometry_closed(self):
        if self._closing:return
        if not self.embedded and self.notebook.select()==str(self.photo_view):self.notebook.select(self.geometry_view)
        self.describe()

    def toggle_full_view(self):
        self.full_view=not self.full_view;self.placement.suspended=self.full_view
        if self.full_view:
            panel=getattr(self,'photometry_panel',None)
            self._sides_before_full=(self.geometry_settings_open,bool(panel and panel.sidebar_open))
            if self.geometry_settings_open:self.toggle_geometry_settings()
            if panel and panel.sidebar_open:panel.toggle_settings()
            self._view_state_before_full=self.window.state();self.window.attributes('-fullscreen',True)
            self.header.grid_remove();self.approval_row.grid_remove();self.notebook.configure(style='Focus.Station.TNotebook')
        else:
            self.window.attributes('-fullscreen',False)
            if self._view_state_before_full=='zoomed':self.window.state('zoomed')
            self.header.grid();self.approval_row.grid();self.notebook.configure(style='Station.TNotebook')
            panel=getattr(self,'photometry_panel',None)
            if self._sides_before_full[0] and not self.geometry_settings_open:self.toggle_geometry_settings()
            if panel and self._sides_before_full[1] and not panel.sidebar_open:panel.toggle_settings()

    def load_capture_image(self):
        capture=self.archive_capture() if not self.geometry_live else self.capture();self.image_generation+=1;generation=self.image_generation
        if not capture or not capture.get('representative'):
            self.geometry_info.set('Zapis kalibracji · brak pełnej klatki')
            self.geometry_canvas_view.empty('Brak zapisanej pełnej klatki kamery dla wybranego pomiaru.\n\nW „Szczegóły pomiaru i archiwum” wczytaj sesję techniczną telefonu.\nBieżący podgląd uruchomisz przyciskiem „Odśwież” w „Geometria” lub „Obraz i optyka”.');return
        self.geometry_canvas_view.empty('Wczytuję pełną klatkę kamery z zapisanej sesji i sprawdzam jej integralność…')
        def work():
            import io,zipfile
            from PIL import Image
            source=capture['representative']['source_image']
            with zipfile.ZipFile(capture['archive_path']) as archive:raw=archive.read(source['entry'])
            if hashlib.sha256(raw).hexdigest()!=source['sha256']:raise ValueError('Niezgodny SHA zapisanej klatki CameraX.')
            with Image.open(io.BytesIO(raw)) as image:return image.convert('RGB')
        def done(image):
            if generation!=self.image_generation or not self.window.winfo_exists():return
            self.geometry_preview.set_image_fit_to_view(image);self.geometry_canvas_view.fit();self.update_accept()
        def failed(exc):
            if generation!=self.image_generation or not self.window.winfo_exists():return
            self.geometry_info.set('Zapis kalibracji · nie odczytano klatki')
            self.geometry_canvas_view.empty('Nie można otworzyć zapisanej klatki.\n'+wording.problem(exc)+'\n\nW „Szczegóły pomiaru i archiwum” wskaż oryginalną sesję telefonu. Bieżący podgląd jest w „Obraz i optyka”.')
        self.app.background(work,done,failed)

    def _geometry_caption(self):
        image=self.geometry_preview.original_image
        if image and not self.geometry_live:self.geometry_info.set(f'Archiwum · {image.width} × {image.height} px · {self.geometry_preview.get_zoom_level():.0%} · podgląd zapisanego pomiaru, nie bieżąca kamera')

    def changed(self,*_):
        if self.loading:return
        if self.job:self.window.after_cancel(self.job)
        self.job=self.window.after(350,self.autosave)

    def inputs(self):
        value=deepcopy(self.doc)
        size=[geometry.positive(v.get().replace(',','.'),'wymiary TV') for v in (self.width,self.height)]
        margin=float(self.margin.get().replace(',','.'))/100;geometry.safe_rectangle([1920,1080],[margin,margin])
        distance=geometry.positive(self.distance.get().replace(',','.'),'odległość [cm]')*10 if self.distance.get().strip() else None
        source='OPERATOR_MEASURED_ACTIVE_AREA_MM' if self.measured_tv.get() else 'NOMINAL_32_IN_16_9_HANDOFF_NOT_PHYSICAL_MEASUREMENT'
        changed=(size!=value['tv']['active_size_mm'] or value['optimization']['margin_fraction']!=[margin,margin]
            or distance!=value['reference_distance']['value_mm'] or source!=value['tv']['dimensions_source'])
        value['tv'].update(active_size_mm=size,dimensions_source=source)
        value['optimization']['margin_fraction']=[margin,margin]
        if distance!=value['reference_distance']['value_mm']:
            value['reference_distance']['source']='OPERATOR_MEASURED_REFERENCE' if distance else 'NOT_MEASURED'
        value['reference_distance']['value_mm']=distance
        if changed:value['status']='STALE' if value.get('actual_measurement') else 'AWAITING_VERIFICATION'
        return geometry.seal(value)

    def autosave(self):
        self.job=None
        try:self.doc=save_context(self.path,self.inputs());self.describe()
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def refresh_captures(self):
        self.capture_labels={f"Archiwum {i+1} · {str(c.get('imported_at','bez daty'))[:19].replace('T',' ')}":c['capture_id'] for i,c in enumerate(self.doc['captures'])}
        self.capture_combo.configure(values=list(self.capture_labels))
        chosen=next((k for k,v in self.capture_labels.items() if v==(self.archive_capture_id or (self.capture() or {}).get('capture_id'))),None)
        self.capture_choice.set(chosen or next(reversed(self.capture_labels),'Brak zapisanych pomiarów'))
        self.describe_archive();self.control_summary()

    def capture(self):
        # Latest result for the current technical ticket, including a failure.
        # Archive browsing must never select a more favourable predecessor.
        ticket=self.doc.get('technical_display_sha256')
        return next((c for c in reversed(self.doc['captures']) if ticket and c.get('ticket_sha256')==ticket
            and c.get('purpose')!='ARCHIVE_IMPORT_ONLY'),None)

    def archive_capture(self):
        key=self.capture_labels.get(self.capture_choice.get())
        return next((c for c in self.doc['captures'] if c['capture_id']==key),None)

    def describe_archive(self):
        c=self.archive_capture()
        if not c:self.archive_description.set('Nie ma zapisanych pomiarów.');return
        self.archive_description.set('Pomiar archiwalny — tylko do przeglądania.\n'
            f"Wczytano: {c.get('imported_at','brak daty')}\n"
            f"Pełna klatka: {c['frame_size'][0]} × {c['frame_size'][1]} px; obrót ekranu {c['camera'].get('display_rotation_degrees','nie zapisano')}°\n"
            f"Kwalifikacja automatyczna: {c.get('qualified_frames','brak danych')}/{c.get('examined_frames','brak danych')} klatek; {wording.capture_label(c['status'])}.\n"
            f"Sesja: {c.get('session_id','nie zapisano')}\nPomiar: {c['capture_id']}")

    def control_summary(self):
        c=self.capture();device=(c or {}).get('device') or self.doc.get('device_identity') or {}
        self.device_info.set(f"TV: {self.doc['tv'].get('name','nie zapisano')}\nTelefon z profilu: {device.get('model') or device.get('device_model') or 'model nie zapisany'}")
        saved=(self.doc.get('actual_measurement') or {}).get('measured_distance_mm')
        if saved is None:saved=self.doc.get('reference_distance',{}).get('value_mm')
        self.distance_note.set('Odległość: nie podano.' if saved is None else f'Zapisana odległość: {saved/10:g} cm. To wcześniejsza wartość, nie nowy pomiar.')
        prefix='Archiwum — zatwierdzanie wyłączone.\n' if not self.geometry_live else 'Ostatni pomiar stanowiska\n'
        if self.geometry_accepting:result='Trwa automatyczna kontrola nowych klatek.'
        elif self.geometry_measuring:result='Trwa pomiar geometrii. Poczekaj na zapis sesji i wynik kontroli.'
        elif not c:result='Brak aktualnego pomiaru. Wykonaj pomiar geometrii.'
        else:
            result=f"Automatycznie zakwalifikowano {c.get('qualified_frames','brak danych')}/{c.get('examined_frames','brak danych')} klatek. "
            result+=('Pomiar spełnia kryteria.' if c['status']=='PASS' else 'Pomiar nie spełnia kryteriów. '+wording.capture_problems(c))
        self.control_result.set(prefix+result)

    def select_capture(self,_event=None):
        capture=self.archive_capture()
        if capture:
            self.geometry_live=False;self.live_frame_metadata=None;self.live_frame_received=None;self.archive_capture_id=capture['capture_id'];self.preview_auto.set(False)
            panel=getattr(self,'photometry_panel',None)
            if panel is not None:panel.view_generation+=1;panel.pending_manual_frame=False;panel.invalidate_confirmation();panel.auto_changed()
            self.describe_archive();self.describe('Archiwum: przeglądasz zapisany pomiar. Nie zmienia on kwalifikacji bieżącego stanowiska.');self.load_capture_image()
            self.window.after_idle(self.reveal_archive_description)

    def reveal_archive_description(self):
        if self._closing or self.geometry_live:return
        self.window.update_idletasks()
        if not self.archive_label.winfo_ismapped():return
        canvas=self.geometry_side.canvas;canvas.configure(scrollregion=canvas.bbox('all'))
        # Reuse ScrollPanel's existing focus-to-visible handler. Keyboard focus
        # stays in the selector; the wrapped full description becomes visible.
        self.archive_label.event_generate('<FocusIn>')

    def describe(self,message=''):
        lines=[message or 'Ustawienia zapisują się automatycznie. Badanie nie jest uruchomione.',
            wording.calibration(self.doc),
            'TV: pole czynne '+('zmierzone przez operatora' if self.measured_tv.get() else 'nominalne — nie jest pomiarem obudowy'),
            'Bez d₀ lub skalibrowanego K wynik w centymetrach pozostaje N/A.']
        c=self.archive_capture() if not self.geometry_live else self.capture()
        lines.append(wording.recording(self.doc,details=True))
        if c:
            lines += [f"Klatka CameraX: {c['frame_size']} · kamera {c['camera']['camera_id']} · zoom {c['camera']['zoom_ratio']}",
                f"Zgodne klatki: {c['qualified_frames']}/{c['examined_frames']} · stabilność: {c.get('stability_max_corner_displacement_px')} px"]
            estimate=c.get('recommendation') or {}
            if estimate.get('status')=='CALCULATED':
                d=estimate['distance_cm'];ratio=estimate['distance_ratio']
                lines += [('Propozycja geometryczna: '+f'{d:.1f} cm') if d is not None else 'Odległość [cm]: N/A',
                    f"Zmiana odległości: × {ratio:.3f} — "+('zbliż telefon' if ratio<1 else 'odsuń telefon'),
                    f"Ograniczenie: {estimate['limiting_constraint']} · prognozowane pole fotografii: {estimate['photo_area_px2']:.0f} px² ({estimate['photo_frame_fraction']:.1%} klatki)",
                    'Ostrość i niepewność optyczna: wymagają kontroli na rzeczywistym ustawieniu.']
            elif c.get('measured_distance_mm') is not None:
                lines.append(f"Pomiar końcowy operatora: {c['measured_distance_mm']/10:.1f} cm. Geometria pochodzi z aktualnych klatek; propozycja odległości pozostaje przy pomiarze odniesienia.")
            else:lines.append('Obliczenie: N/A — '+wording.problem(estimate.get('reason','potrzebny pomiar odniesienia / aktualne klatki')))
            reasons=wording.capture_problems(c)
            if reasons:lines.append(reasons)
        try:best=geometry.choose_configuration(self.doc['captures'])
        except ValueError as exc:best=None;lines.append('Porównanie konfiguracji: '+str(exc))
        if best:lines.append('Największe pole wśród zarejestrowanych konfiguracji: '+str(best['frame_size'])+' · obrót ekranu '+str(best['camera'].get('display_rotation_degrees'))+'°.')
        lines += ['Prognoza nie zastępuje kalibracji konkretnej klatki w ocenie Z4.',str(self.path)]
        self.details.configure(state='normal');self.details.delete('1.0','end');self.details.insert('1.0','\n\n'.join(lines));self.details.configure(state='disabled')
        self.message.set(message or '„Wykonaj pomiar geometrii” pokaże planszę, uruchomi krótką próbę wykrywania tablic i pobierze wynik.')
        self.update_warnings()
        self.control_summary()
        self.update_accept()

    def update_warnings(self,measurement=None):
        calibration=wording.calibration(self.doc,measurement);current=self.capture() or {};old=self.doc.get('actual_measurement') or {}
        if (self.doc.get('status')=='AWAITING_VERIFICATION' and current.get('status')=='PASS'
                and current.get('archive_sha256')!=old.get('archive_sha256') and measurement
                and measurement.get('status')=='MEASURED' and measurement.get('qr',{}).get('pair_verified')
                and measurement.get('chart_content',{}).get('status')=='PASS'):
            calibration='Kalibracja: nowy pomiar oczekuje zatwierdzenia. W widoku „Geometria” zaakceptuj bieżący obraz; program porówna z nowym pomiarem trzy kolejne klatki.'
        self.warning.set(calibration+'\n'+wording.recording(self.doc))
        if self.warning.get():self.warning_label.grid()
        else:self.warning_label.grid_remove()

    def show_board(self):
        try:
            self.autosave();self.app.close_calibration();self.app.show_calibration(station=True)
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def import_capture(self):
        path=filedialog.askopenfilename(parent=self.window,title='Nowa techniczna sesja A12',filetypes=[('Sesja ALPR','*.alprsession *.zip')])
        if not path:return
        try:
            self.doc=self.inputs()
            if self.ticket is None:
                saved=self.doc.get('technical_display_path')
                if not saved:raise ValueError('Najpierw pokaż planszę techniczną tego stanowiska.')
                self.ticket=json.loads(Path(saved).read_bytes());geometry.check_seal(self.ticket)
            ticket=deepcopy(self.ticket)
            def done(capture):
                capture['reference_distance_mm']=self.doc['reference_distance']['value_mm']
                capture['purpose']='ARCHIVE_IMPORT_ONLY';self.doc['captures'].append(capture)
                self.doc=save_context(self.path,geometry.seal(self.doc));self.archive_capture_id=capture['capture_id'];self.refresh_captures();self.select_capture()
            self.app.background(lambda:geometry.read_android_capture(path,ticket),done,self.error)
            self.describe('Sprawdzam zapisaną sesję, pełne klatki i znaczniki. Nie uruchamiam ponownie modeli.')
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def calculate(self):
        try:
            if not self.geometry_live:raise ValueError('Archiwum służy przeglądaniu. Wróć do bieżącego podglądu przed obliczeniami stanowiska.')
            self.doc=self.inputs();c=self.capture()
            if not c or c['status']!='PASS':raise ValueError('Wczytaj kilka zgodnych klatek aktualnej planszy technicznej.')
            if 'measured_distance_mm' not in c:c['reference_distance_mm']=self.doc['reference_distance']['value_mm']
            try:c['recommendation']=geometry.recommend_capture(c,
                distance_mm=c.get('measured_distance_mm',c.get('reference_distance_mm')),margins=self.doc['optimization']['margin_fraction'],focus_mm=self.doc['optimization']['focus_min_mm'])
            except ValueError as exc:c['recommendation']=dict(status='N/A',reason=str(exc))
            self.doc=save_context(self.path,geometry.seal(self.doc));self.describe()
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def confirm(self):
        if not self.can_accept_geometry():
            self.describe('Zatwierdzenie wymaga poprawnego bieżącego pomiaru i obrazu kamery. Wróć do bieżącego podglądu, odśwież klatkę i sprawdź wynik kontroli.');return
        try:
            from ..ranking import station_photometry as phot
            profile=self.inputs();capture=deepcopy(self.capture());panel=self.photometry_panel
            monitor=self.app._select_monitor()
            final_distance=geometry.positive(self.final_distance.get().replace(',','.'),'odległość końcowa [cm]')*10 if self.final_distance.get().strip() else None
        except (OSError,ValueError,TypeError) as exc:self.error(exc)
        else:
            before_sha=self.doc['sha256'];epoch=panel.menu_epoch;note=panel.tv.get().strip();preview_scene=dict(panel.scene)
            acceptance=dict(action='ACCEPT_DISPLAYED_IMAGE',source='CALIBRATION_ACCEPT_BUTTON',action_id=uuid.uuid4().hex,
                clicked_at=geometry.utc(),station_sha256=profile['sha256'],capture_id=capture['capture_id'],
                displayed_frame={k:self.live_frame_metadata[k] for k in ('frame_id','png_sha256','rgb_sha256','source_timestamp_nanos')},
                scope='VISUAL_ACCEPTANCE_ONLY_NO_NEW_PHYSICAL_MEASUREMENTS')
            self.geometry_accepting=True;panel._cancel_preview();self.board_button.configure(state='disabled');self.update_accept();self.control_summary()
            self.describe('Sprawdzam zapis pomiaru oraz trzy nowe klatki kamery. Akceptacja obrazu nie oznacza wykonania nowego pomiaru odległości.')
            def work():
                # Reuse the native archive qualifier and its representative;
                # never promote the frame chosen in the archive browser.
                verified=geometry.read_android_capture(Path(capture['archive_path']),capture['technical_display'])
                if verified['archive_sha256']!=capture['archive_sha256']:raise ValueError('Zmieniono źródłową sesję pomiaru. Nie zatwierdzono kalibracji.')
                verified['capture_id']=capture['capture_id']
                if capture.get('native_roi_configuration'):verified['native_roi_configuration']=deepcopy(capture['native_roi_configuration'])
                # Build a spatial reference with the existing constructor, then
                # explicitly keep it unapproved while current pixels are tested.
                reference=geometry.confirm_measurement(profile,verified,monitor,overscan_checked=True,focus_checked=True,position_unchanged=True)
                reference.update(status='AWAITING_VERIFICATION',operator_checks={})
                reference['tv']['overscan']='NOT_VERIFIED'
                reference=geometry.seal(reference)
                folder=panel.directory/('geometry_accept_'+acceptance['action_id']);folder.mkdir(parents=True,exist_ok=False)
                reference_path=folder/'unapproved_reference.json';_atomic_write_json(reference_path,reference)
                _atomic_write_json(folder/'operator_acceptance.json',acceptance)
                scene=dict(preview_scene);scene['profile']=reference
                current_before=phot.camera_command(panel.owner.controller.channel,'status')
                rows=panel._measure_three(note,acceptance,epoch,scene=scene)
                if panel.menu_epoch!=epoch or panel.pending_close is not None:raise ValueError('Podgląd lub ustawienia zmieniły się podczas kontroli; zatwierdzenie zostało cofnięte.')
                measurements=[r for _,r in rows]
                if len({r.get('source_frame_id') for r in measurements})!=len(measurements):raise ValueError('Powtórzona klatka pomiarowa. Odśwież podgląd i ponów zatwierdzenie.')
                if any(r.get('chart_content',{}).get('status')!='PASS' for r in measurements):raise ValueError('CHART_OBSCURED_OR_CONTENT_UNPROVEN')
                current=phot.camera_command(panel.owner.controller.channel,'status')
                if current.get('photometry',{}).get('requested')!=current_before.get('photometry',{}).get('requested'):
                    raise ValueError('Ustawienia kamery zmieniły się podczas kontroli. Ponów zatwierdzenie po ustabilizowaniu obrazu.')
                recheck=phot.revalidate_geometry(reference,measurements,current)
                candidate=geometry.confirm_measurement(profile,verified,monitor,overscan_checked=True,focus_checked=True,position_unchanged=True,measured_distance_mm=final_distance)
                # Recording acceptance may have a newer, independent receipt.
                # Accepting an image must never replace it with an older run.
                if 'recording_readiness' in profile:candidate['recording_readiness']=deepcopy(profile['recording_readiness'])
                candidate['operator_checks'].update(source='CALIBRATION_ACCEPT_BUTTON',confirmed_at=acceptance['clicked_at'],
                    operator_acceptance=acceptance,
                    basis=dict(overscan_absent='DISPLAYED_IMAGE_ACCEPTANCE_AND_AUTOMATIC_F3_MARGINS',
                        technical_target_sharp='DISPLAYED_IMAGE_ACCEPTANCE',position_unchanged='AUTOMATIC_CURRENT_GEOMETRY_REVALIDATION'),
                    distance_source='EXPLICIT_OPERATOR_ENTRY' if final_distance is not None else 'NO_NEW_DISTANCE_REPORTED',
                    physical_measurements_performed_by_program=False)
                pins=[dict(path=str(p/'measurement.json'),sha256=hashlib.sha256((p/'measurement.json').read_bytes()).hexdigest()) for p,_ in rows]
                candidate['geometry_current_view_verification']=dict(operator_acceptance=acceptance,spatial_revalidation=recheck,
                    reference_path=str(reference_path),reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),measurements=pins)
                return geometry.seal(candidate)
            def failed(exc):
                self.geometry_accepting=False;self.board_button.configure(state='normal');self.error(exc)
            def done(candidate):
                try:
                    if self._closing or not self.geometry_live or panel.menu_epoch!=epoch or self.doc['sha256']!=before_sha:
                        raise ValueError('Widok lub profil zmienił się podczas kontroli. Nie zapisano zatwierdzenia.')
                    self.doc=save_context(self.path,candidate);self.final_distance.set('')
                    self.geometry_accepting=False;self.board_button.configure(state='normal')
                    self.describe('Kalibracja geometryczna zatwierdzona na podstawie bieżącego obrazu i kontroli automatycznych. Gotowość zapisu eksperymentu pozostaje oceniana osobno.')
                except (OSError,ValueError,TypeError) as exc:failed(exc)
            if not panel.run(work,done,on_error=failed):failed('Trwa inna operacja. Poczekaj na jej zakończenie i ponów zatwierdzenie.')

    def invalidate(self):
        self.doc['status']='STALE';self.doc=save_context(self.path,geometry.seal(self.doc));self.describe('Zachowano poprzedni pomiar. Przed pokazem wykonaj nową próbę stanowiska.')

    def choose_project(self):
        path=filedialog.askopenfilename(parent=self.window,title='Projekt Sortowni',filetypes=[('Projekt Sortowni','*.sortownia.json')])
        if path:
            def reopen():self.app.sorter_project_path=path;self.app.open_station()
            self.close(callback=reopen)

    def launch_sorter(self):
        try:
            self.doc=save_context(self.path,self.inputs())
            if self.app.source_material is not None:
                sorter_bridge.write_gt_preview(self.app.source_material,self.path)
            if self.process and self.process.poll() is None:self.describe('Sortownia jest już otwarta. Kontynuuj w jej oknie.');return
            from .phone_connection import owner_for
            sorter_bridge.set_preview_owner(owner_for(self.window).bridge.environment)
            self.process=sorter_bridge.launch(self.meta['project_path'],self.path)
            self.describe('Otwieram istniejący projekt Sortowni. Przycisk „Kontynuuj wybór” nie skanuje kandydatów ponownie.')
            self.window.after(1000,self.check_process)
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def check_process(self):
        if not self.window.winfo_exists() or not self.process:return
        if self.process.poll() is None:self.window.after(1000,self.check_process);return
        self.receive_material(automatic=True)

    def receive_material(self,automatic=False):
        def ready(material):
            self.app.use_material(material);self.describe('Odebrano zatwierdzone fotografie. Oznacz je w istniejącym widoku GT, następnie przygotuj pokaz.')
        self.app.background(lambda:sorter_bridge.approved_material(self.meta['project_path'],self.path),ready,self.error)

    def close(self,callback=None):
        if not self.window.winfo_exists():return
        self._closing=True
        self.geometry_pending=False;self.geometry_cancel.set()
        if self.geometry_control is not None:self.geometry_control.request_stop(failure=True)
        panel=getattr(self,'photometry_panel',None)
        if panel is not None and (panel.active or panel.busy):
            panel.close(callback=lambda:self.close(callback=callback));return False
        if self.job:self.window.after_cancel(self.job);self.job=None
        try:self.doc=save_context(self.path,self.inputs())
        except (OSError,ValueError,TypeError) as exc:self._closing=False;self.error(exc);return
        if panel is not None:panel.dispose()
        self.image_generation+=1
        self.window.unbind('<Escape>',self._escape_binding);self.window.unbind('<Configure>',self._configure_binding)
        self.notebook.unbind('<<NotebookTabChanged>>',self._tab_binding)
        self.app.station_window=None
        if self.embedded:
            for page in (self.geometry_view,self.photo_view):
                for child in page.winfo_children():child.destroy()
            self.header.destroy();self.footer.destroy()
        else:self.placement.close();self.window.destroy()
        if callback:callback()
        return True
