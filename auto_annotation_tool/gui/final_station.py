"""Small station panel inside the existing FINAL window, plus Sortownia handoff."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import tkinter as tk
from tkinter import ttk,filedialog,messagebox

from PIL import ImageDraw
from ..ranking import station_geometry as geometry, sorter_bridge, final180_markers as markers
from ..gt_pack import _atomic_write_json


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
    def open_station(self):
        if not self.material_actions_available():return
        old=getattr(self,'station_window',None)
        if old is not None and old.window.winfo_exists():old.window.lift();return
        path=getattr(self,'sorter_project_path',None) or sorter_bridge.latest_project()
        if path is None:
            path=filedialog.askopenfilename(parent=self.window,title='Projekt Sortowni',filetypes=[('Projekt Sortowni','*.sortownia.json')])
        if not path:return
        def ready(context):
            self.sorter_project_path=str(path);self.station_window=StationWindow(self,*context)
            self.status.set('Profil stanowiska otwarty. Wybierz TV i użyj neutralnej planszy technicznej.')
        self.background(lambda:read_context(path),ready)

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
            raise ValueError('Zapis telefonu jest niekompletny. Geometria stanowiska nie usuwa braków dowodów. Usuń przyczynę strat i wykonaj nową próbę techniczną przed pokazem.')


class StationWindow:
    def __init__(self,app,meta,path,doc):
        self.app=app;self.meta=meta;self.path=Path(path);self.doc=doc;self.ticket=None;self.process=None
        self.window=tk.Toplevel(app.window);self.window.title('Ustaw stanowisko — FINAL500');self.window.geometry('900x720');self.window.minsize(780,620)
        self.window.transient(app.window);self.window.protocol('WM_DELETE_WINDOW',self.close)
        frame=ttk.Frame(self.window,padding=16);frame.pack(fill='both',expand=True);frame.columnconfigure(1,weight=1);frame.rowconfigure(7,weight=1)
        ttk.Label(frame,text='Stanowisko TV i telefonu',font=('Segoe UI',14,'bold')).grid(row=0,column=0,columnspan=3,sticky='w')
        self.project_caption=tk.StringVar(value=Path(meta['project_path']).name+f" · wybór {meta['selected']} / {meta.get('target') or '—'}")
        ttk.Label(frame,textvariable=self.project_caption,wraplength=690).grid(row=1,column=0,columnspan=2,sticky='w',pady=(6,12))
        ttk.Button(frame,text='Inny projekt…',command=self.choose_project).grid(row=1,column=2,sticky='e')
        settings=ttk.Frame(frame);settings.grid(row=2,column=0,columnspan=3,sticky='ew');settings.columnconfigure(5,weight=1)
        self.width=tk.StringVar(value=str(doc['tv']['active_size_mm'][0]));self.height=tk.StringVar(value=str(doc['tv']['active_size_mm'][1]))
        self.margin=tk.StringVar(value=str(doc['optimization']['margin_fraction'][0]*100))
        self.distance=tk.StringVar(value='' if doc['reference_distance']['value_mm'] is None else str(doc['reference_distance']['value_mm']/10))
        self.final_distance=tk.StringVar(value='')
        for column,label,var in ((0,'Szerokość TV [mm]',self.width),(2,'Wysokość TV [mm]',self.height),(4,'Margines [%]',self.margin)):
            ttk.Label(settings,text=label).grid(row=0,column=column,sticky='w',padx=(0,5))
            ttk.Entry(settings,textvariable=var,width=9).grid(row=0,column=column+1,sticky='w',padx=(0,14))
        ttk.Label(settings,text='Odległość odniesienia d₀ [cm]').grid(row=1,column=0,columnspan=2,sticky='w',pady=(10,0))
        ttk.Entry(settings,textvariable=self.distance,width=10).grid(row=1,column=2,sticky='w',pady=(10,0))
        ttk.Label(settings,text='od matrycy TV do przedniej powierzchni obiektywu',wraplength=320).grid(row=1,column=3,columnspan=3,sticky='w',pady=(10,0))
        self.measured_tv=tk.BooleanVar(value=doc['tv']['dimensions_source']=='OPERATOR_MEASURED_ACTIVE_AREA_MM')
        ttk.Checkbutton(settings,text='Wymiary dotyczą zmierzonego pola czynnego TV',variable=self.measured_tv).grid(row=2,column=0,columnspan=6,sticky='w',pady=(6,0))
        ttk.Label(settings,text='Odległość końcowa [cm], jeśli zmierzona').grid(row=3,column=0,columnspan=3,sticky='w',pady=(6,0))
        ttk.Entry(settings,textvariable=self.final_distance,width=10).grid(row=3,column=3,sticky='w',pady=(6,0))
        controls=ttk.Frame(frame);controls.grid(row=3,column=0,columnspan=3,sticky='ew',pady=(14,8))
        self.board_button=ttk.Button(controls,text='Pokaż planszę techniczną',command=self.show_board);self.board_button.pack(side='left')
        self.import_button=ttk.Button(controls,text='Wczytaj sesję telefonu…',command=self.import_capture);self.import_button.pack(side='left',padx=8)
        ttk.Button(controls,text='Oblicz odległość',command=self.calculate).pack(side='left')
        self.capture_choice=tk.StringVar();self.capture_combo=ttk.Combobox(frame,textvariable=self.capture_choice,state='readonly')
        self.capture_combo.grid(row=4,column=0,columnspan=3,sticky='ew');self.capture_combo.bind('<<ComboboxSelected>>',self.select_capture)
        checks=ttk.Frame(frame);checks.grid(row=5,column=0,columnspan=3,sticky='ew',pady=10)
        self.overscan=tk.BooleanVar(value=False);self.focus=tk.BooleanVar(value=False);self.position=tk.BooleanVar(value=False)
        for label,var in (('Brak overscanu',self.overscan),('Plansza ostra',self.focus),('Telefon po zapisie klatek nie był przesuwany',self.position)):
            ttk.Checkbutton(checks,text=label,variable=var).pack(side='left',padx=(0,10))
        ttk.Button(frame,text='Potwierdź zmierzone ustawienie',command=self.confirm).grid(row=6,column=0,columnspan=3,sticky='w')
        self.details=tk.Text(frame,height=12,wrap='word',relief='flat',padx=10,pady=10)
        self.details.grid(row=7,column=0,columnspan=3,sticky='nsew',pady=(12,8))
        actions=ttk.Frame(frame);actions.grid(row=8,column=0,columnspan=3,sticky='ew')
        ttk.Button(actions,text='Otwórz Sortownię',command=self.launch_sorter).pack(side='left')
        ttk.Button(actions,text='Odbierz zapisany zbiór',command=self.receive_material).pack(side='left',padx=8)
        ttk.Button(actions,text='Zmieniono położenie stanowiska',command=self.invalidate).pack(side='left')
        ttk.Button(actions,text='Zamknij',command=self.close).pack(side='right')
        self.job=None;self.loading=True
        for variable in (self.width,self.height,self.margin,self.distance,self.measured_tv):variable.trace_add('write',self.changed)
        self.refresh_captures();self.loading=False;self.describe()

    def error(self,exc):self.describe('Nie wykonano operacji: '+str(exc))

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
        value['reference_distance']['value_mm']=distance
        value['reference_distance']['source']='OPERATOR_MEASURED_REFERENCE' if distance else 'NOT_MEASURED'
        if changed:value['status']='STALE' if value.get('actual_measurement') else 'AWAITING_VERIFICATION'
        return geometry.seal(value)

    def autosave(self):
        self.job=None
        try:self.doc=save_context(self.path,self.inputs());self.describe()
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def refresh_captures(self):
        self.capture_labels={f"{i+1}. {c['frame_size'][0]} × {c['frame_size'][1]} · obrót ekranu {c['camera'].get('display_rotation_degrees')}° · {c['status']}":c['capture_id'] for i,c in enumerate(self.doc['captures'])}
        self.capture_combo.configure(values=list(self.capture_labels))
        chosen=next((k for k,v in self.capture_labels.items() if v==self.doc.get('selected_capture')),None)
        self.capture_choice.set(chosen or next(iter(self.capture_labels),'Brak aktualnych klatek telefonu'))

    def capture(self):
        key=self.capture_labels.get(self.capture_choice.get())
        return next((c for c in self.doc['captures'] if c['capture_id']==key),None)

    def select_capture(self,_event=None):
        capture=self.capture()
        if capture:
            self.doc['selected_capture']=capture['capture_id'];self.loading=True
            if 'reference_distance_mm' in capture:
                d=capture['reference_distance_mm'];self.distance.set('' if d is None else str(d/10))
            self.loading=False
            self.doc=geometry.seal(self.doc);self.describe()

    def describe(self,message=''):
        lines=[message or 'Ustawienia zapisują się automatycznie. Badanie nie jest uruchomione.',
            'Geometria stanowiska: '+self.doc['status'],
            'TV: pole czynne '+('zmierzone przez operatora' if self.measured_tv.get() else 'nominalne — nie jest pomiarem obudowy'),
            'Bez d₀ lub skalibrowanego K wynik w centymetrach pozostaje N/A.']
        c=self.capture()
        recording=self.doc.get('recording_readiness') or (c or {}).get('recording_readiness',{})
        if recording.get('status')=='NO_GO':
            lines.append('Zapis telefonu: NO-GO — sesja niekompletna. Możesz przygotowywać materiał; uruchomienie pokazu jest zablokowane do usunięcia strat i nowej próby.')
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
            else:lines.append('Obliczenie: N/A — '+estimate.get('reason','potrzebny pomiar odniesienia / aktualne klatki'))
            reasons=sorted({f['reason'] for f in c['frames'] if f.get('reason')})
            if reasons:lines.append('Brakujące dowody: '+', '.join(reasons))
        try:best=geometry.choose_configuration(self.doc['captures'])
        except ValueError as exc:best=None;lines.append('Porównanie konfiguracji: '+str(exc))
        if best:lines.append('Największe pole wśród zarejestrowanych konfiguracji: '+str(best['frame_size'])+' · obrót ekranu '+str(best['camera'].get('display_rotation_degrees'))+'°.')
        lines += ['Prognoza nie zastępuje kalibracji konkretnej klatki w ocenie Z4.',str(self.path)]
        self.details.configure(state='normal');self.details.delete('1.0','end');self.details.insert('1.0','\n\n'.join(lines));self.details.configure(state='disabled')

    def show_board(self):
        try:
            self.autosave();self.app.close_calibration();self.app.show_calibration(station=True)
            for var in (self.overscan,self.focus,self.position):var.set(False)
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
                self.doc['captures'].append(capture);self.doc['selected_capture']=capture['capture_id'];self.doc['status']='AWAITING_VERIFICATION'
                self.doc=save_context(self.path,geometry.seal(self.doc));self.refresh_captures();self.calculate()
            self.app.background(lambda:geometry.read_android_capture(path,ticket),done,self.error)
            self.describe('Sprawdzam sesję, pełne klatki i markery. Bez inferencji MT/MZ.')
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def calculate(self):
        try:
            self.doc=self.inputs();c=self.capture()
            if not c or c['status']!='PASS':raise ValueError('Wczytaj kilka zgodnych klatek aktualnej planszy technicznej.')
            if 'measured_distance_mm' not in c:c['reference_distance_mm']=self.doc['reference_distance']['value_mm']
            try:c['recommendation']=geometry.recommend_capture(c,
                distance_mm=c.get('measured_distance_mm',c.get('reference_distance_mm')),margins=self.doc['optimization']['margin_fraction'],focus_mm=self.doc['optimization']['focus_min_mm'])
            except ValueError as exc:c['recommendation']=dict(status='N/A',reason=str(exc))
            self.doc=save_context(self.path,geometry.seal(self.doc));self.describe()
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def confirm(self):
        try:
            self.doc=self.inputs();capture=self.capture()
            if not capture:raise ValueError('Brak aktualnych klatek technicznych.')
            monitor=self.app._select_monitor()
            final_distance=geometry.positive(self.final_distance.get().replace(',','.'),'odległość końcowa [cm]')*10 if self.final_distance.get().strip() else None
            self.doc=geometry.confirm_measurement(self.doc,capture,monitor,overscan_checked=self.overscan.get(),focus_checked=self.focus.get(),position_unchanged=self.position.get(),measured_distance_mm=final_distance)
            self.doc=save_context(self.path,self.doc);self.describe('Zapisano zmierzone ustawienie. Zmiana położenia wymaga nowej próby.')
        except (OSError,ValueError,TypeError) as exc:self.error(exc)

    def invalidate(self):
        self.doc['status']='STALE';self.doc=save_context(self.path,geometry.seal(self.doc));self.describe('Zachowano poprzedni pomiar. Przed pokazem wykonaj nową próbę stanowiska.')

    def choose_project(self):
        path=filedialog.askopenfilename(parent=self.window,title='Projekt Sortowni',filetypes=[('Projekt Sortowni','*.sortownia.json')])
        if path:self.close();self.app.sorter_project_path=path;self.app.open_station()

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

    def close(self):
        if self.job:self.window.after_cancel(self.job);self.job=None
        try:self.doc=save_context(self.path,self.inputs())
        except (OSError,ValueError,TypeError) as exc:self.error(exc);return
        self.app.station_window=None;self.window.destroy()
