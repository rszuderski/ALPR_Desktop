"""Shared material/GT actions for the existing browser, viewer and Canvas host."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from ..ranking import photo_material as model
from . import mobile_import_preferences as prefs

PHONE_REFRESH_CHOICES = {'Po zmianie': 0.0, 'Co 0,5 s': 0.5, 'Co 1 s': 1.0, 'Co 2 s': 2.0, 'Co 5 s': 5.0}


def choose_material(parent, *, recursive=None):
    try:
        recent = prefs.last_material()
    except (OSError, ValueError, KeyError):
        recent = None
    source = filedialog.askdirectory(parent=parent, title='Wybierz katalog fotografii',
        initialdir=str(recent.root if recent else prefs.initial_directory(kind='material_folder')), mustexist=True)
    if not source:
        return None
    if (Path(source)/'material.json').is_file() and (Path(source)/'location.json').is_file():
        material=model.DirectoryMaterial(source)
        prefs.remember_material(material)
        return material
    if recursive is None:
        recursive = messagebox.askyesnocancel('Podkatalogi',
            'Uwzględnić także fotografie w podkatalogach?\nTak — cały wybrany katalog. Nie — tylko jego pierwszy poziom.', parent=parent)
        if recursive is None:
            return None
    material = model.DirectoryMaterial.select(source, recursive=recursive, remember_recent=prefs.remember_enabled())
    prefs.remember_material(material)
    return material


def open_material_editor(parent, material=None, *, on_close=None, choose=False, labels_only=False):
    from .z4_photo_reference import PhotoReferenceWindow
    try:
        if material is None and not choose:
            try:
                material = prefs.last_material()
            except (OSError, ValueError, KeyError) as exc:
                messagebox.showwarning('Ostatni materiał jest niedostępny', str(exc)+'\nWybierz katalog fotografii.', parent=parent)
        material = material or choose_material(parent)
        if material is None:
            return None
        root = parent._root()
        windows = getattr(root, '_material_gt_windows', {})
        root._material_gt_windows = windows
        key = str(material.default_output.resolve())+(':labels' if labels_only else '')
        previous = windows.get(key)
        if previous is not None and not previous._closed and previous.window.winfo_exists():
            if on_close is not None and on_close not in previous._material_close_callbacks:
                previous._material_close_callbacks.append(on_close)
            previous.window.deiconify(); previous.window.lift()
            return previous
        reference = material.reference()
        if reference is None:
            reference = model.photo.PhotoReference(material)
            reference.data['material_binding'] = material.binding()
        editor = PhotoReferenceWindow(parent, reference.material, reference=reference,labels_only=labels_only)
        editor._material_close_callbacks = [on_close] if on_close is not None else []
        editor.window.title('Oznaczanie fotografii — ' + material.root.name)
        editor.header_title.configure(text='Oznaczanie fotografii · ' + material.root.name)
        assisted = material.annotation_context().get('predictions_exposed') or reference.predictions_exposed
        editor.status_var.set('Zmieniasz wyłącznie cechy fotografii. GT pozostaje tylko do odczytu.' if labels_only else 'Zaznacz tablice i wpisz numery. ' +
            ('Korekty po obejrzeniu wyników pozostają asystowane.' if assisted else 'Zmiany są zapisywane w sesji GT.'))
        windows[key] = editor
        def closed(event):
            if event.widget is not editor.window:
                return
            windows.pop(key, None)
            prefs.remember_reference(material)
            for callback in editor._material_close_callbacks:
                callback()
        editor.window.bind('<Destroy>', closed, add='+')
        return editor
    except (OSError, ValueError, KeyError, TypeError) as exc:
        messagebox.showerror('Nie można otworzyć oznaczania', str(exc), parent=parent)
        return None


def open_recent_editor(parent, *, on_close=None):
    try:
        material = prefs.last_material()
        return open_material_editor(parent, material, on_close=on_close)
    except (OSError, ValueError, KeyError) as exc:
        messagebox.showerror('Nie można wznowić sesji GT', str(exc), parent=parent)
        return None


def import_material_reference(parent, material):
    from tkinter.scrolledtext import ScrolledText
    path = filedialog.askopenfilename(parent=parent, title='Wczytaj dane referencyjne dla wybranego materiału',
        initialdir=str(prefs.initial_directory(kind='gt_folder')), filetypes=[('Dane referencyjne', '*.json')])
    if not path:
        return None
    try:
        report = model.reference_compatibility(material, path)
        accepted = {'value': False}
        dialog = tk.Toplevel(parent); dialog.title('Powiązanie danych referencyjnych')
        dialog.geometry('760x440'); dialog.minsize(540, 320)
        text = ScrolledText(dialog, wrap='word', padx=12, pady=10)
        text.pack(fill='both', expand=True)
        lines = [f'Materiał: {material.root.name}', f'Zgodne fotografie: {len(report["mapping"])}/{len(material.order)}',
            'Zgodność obejmuje SHA-256, orientację i geometrię obrazu.',
            'Oryginalny plik GT pozostanie niezmieniony. Poprzednia lokalna wersja zostanie zachowana.', '']
        labels={'NEW_OR_AMBIGUOUS_IMAGE':'Nowa fotografia lub niejednoznaczne powiązanie',
            'IMAGE_IDENTITY_OR_GEOMETRY_CONFLICT':'Inna zawartość lub geometria',
            'REFERENCE_IMAGE_NOT_MATCHED':'Fotografia z GT bez zgodnego odpowiednika'}
        fields={'source_file_sha256':'SHA-256', 'width':'szerokość', 'height':'wysokość',
            'exif_orientation':'orientacja EXIF', 'coordinate_space':'układ współrzędnych'}
        lines += [f'{labels[row["kind"]]}: {row["path"]}' +
            (' · ' + ', '.join(fields.get(f,f) for f in row['fields']) if row.get('fields') else '') for row in report['differences']]
        if not report['differences']:
            lines.append('Wszystkie fotografie są zgodne. Można podłączyć także nieukończone oznaczenia.')
        elif report['mapping']:
            lines.append('\nPo potwierdzeniu zostaną wczytane wyłącznie zgodne fotografie. Pozostałe będą bez oznaczeń.')
        text.insert('1.0', '\n'.join(lines)); text.configure(state='disabled')
        actions = tk.Frame(dialog); actions.pack(fill='x', padx=12, pady=10)
        def confirm():
            accepted['value'] = True; dialog.destroy()
        tk.Button(actions, text='Podłącz zgodne fotografie' if report['differences'] else 'Podłącz GT',
            command=confirm, state='normal' if report['mapping'] else 'disabled').pack(side='left')
        tk.Button(actions, text='Anuluj', command=dialog.destroy).pack(side='right')
        dialog.transient(parent); dialog.grab_set(); parent.wait_window(dialog)
        if not accepted['value']:
            return None
        result = model.import_reference(material, path, accept_partial=bool(report['differences']), expected_sha=report['source_sha256'])
        prefs.remember_reference(material)
        prefs.remember_context(gt_folder=str(Path(path).parent))
        return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        messagebox.showerror('Nie podłączono danych referencyjnych', str(exc), parent=parent)
        return None


def export_material_reference(parent, material):
    path = filedialog.asksaveasfilename(parent=parent, title='Eksport danych referencyjnych',
        initialdir=str(prefs.initial_directory(kind='export_folder')),
        initialfile=material.root.name+'_GT.json', defaultextension='.json', filetypes=[('Dane referencyjne', '*.json')])
    if not path:
        return
    try:
        model.export_reference(material, path)
        prefs.remember_context(export_folder=str(Path(path).parent))
    except (OSError, ValueError, KeyError) as exc:
        messagebox.showerror('Nie wyeksportowano GT', str(exc), parent=parent)


class MaterialPresentationActions:
    """Adds material actions to FinalApp; renderer/run/scoring stay in their owners."""
    def invalidate_selected_photo(self,generation):
        self._photo_generation=generation;self._photo_scene=None;self._phone_frame_id=None;self._phone_metadata=None
        self._phone_refresh_due=None
        pending=getattr(self,'_photo_work',None)
        if pending:pending.cancel()
        if hasattr(self,'phone_canvas_view'):self.phone_canvas_view.empty('Czekam na obraz wybranej fotografii z telefonu.')
        if getattr(self,'_photo_client',None):
            from .phone_connection import owner_for
            phone=owner_for(self.window);self._photo_client_generation+=1
            phone.controller.clear(self._photo_client,self._photo_client_generation)

    def presented_photo(self,index,placement):
        """Called after PresentationRun records the real PHOTO_VIEW_UPDATED."""
        from .phone_connection import owner_for
        from ..ranking.usb_preview import presented_scene
        key=self.manifest['exposures'][index]['image_id'];preview=self.material_preview
        if key in preview.order:preview.select(preview.order.index(key),persist=False,presented=True)
        else:self.invalidate_selected_photo(preview.generation)
        row=self.material.images[key]
        preview.caption.set(f"Fotografia {index+1} / {len(self.manifest['exposures'])}  ·  {row.get('source_relative_path',row.get('relative_path',key))}")
        if self.research_mode or self.sync_phone.get():
            self.phone_info.set('Podgląd wstrzymany na czas analizy i zapisu telefonu.');return
        phone=owner_for(self.window)
        if getattr(self,'_photo_client',None) is None:self._photo_client=phone.controller.register_client();self._photo_client_generation=0
        try:self._photo_scene=presented_scene(self.manifest,self.run.manifest_sha,self.run.state['run_id'],index,placement,binding=self._station_binding)
        except (ValueError,OSError) as exc:self.phone_info.set(str(exc));return
        self.request_photo_camera()

    def presentation_gap(self):
        self.invalidate_selected_photo(self.material_preview.generation)
        self.phone_info.set('Czekam na następną fotografię na TV.' if not self.research_mode and not self.sync_phone.get()
            else 'Podgląd wstrzymany na czas analizy i zapisu telefonu.')

    def photo_selected(self,material,key,generation):
        """Invalidate the old phone image immediately; render on the existing worker."""
        from .phone_connection import owner_for
        from ..ranking import usb_preview,final180_markers as markers
        self._photo_generation=generation;self._photo_scene=None;self._phone_frame_id=None;self._phone_refresh_due=None
        if hasattr(self,'phone_canvas_view'):self.phone_canvas_view.empty('Czekam na obraz wybranej fotografii z telefonu.')
        phone=owner_for(self.window)
        if getattr(self,'_photo_client',None) is None:self._photo_client=phone.controller.register_client()
        self._photo_client_generation=getattr(self,'_photo_client_generation',0)+1
        phone.controller.clear(self._photo_client,self._photo_client_generation)
        try:
            screen=self._current_monitor()
            layout=markers.versioned_layout(screen['w'],screen['h'],version=self.layout_version)
        except (ValueError,OSError) as exc:
            self.status.set('Nie pokazano fotografii na TV. '+str(exc));return
        binding=self._station_binding
        def work():
            raw=material.verify(key).read_bytes()
            scene=usb_preview.presentation_scene(raw,layout,binding=binding)
            return raw,scene
        def ready(value):
            if self.closed or generation!=self._photo_generation:return
            self._photo_raw,self._photo_scene=value
            if self.calibration_active or self.mode in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION'):return
            try:self.show_usb_preview(self._photo_scene)
            except (ValueError,OSError) as exc:self.status.set('Nie pokazano fotografii na TV. '+str(exc));return
            self.request_photo_camera()
        def run():
            if generation!=self._photo_generation:return
            try:value=work()
            except Exception as exc:
                message=str(exc)
                self.queue.put((lambda _:self.status.set('Nie pokazano fotografii na TV. '+message) if generation==self._photo_generation else None,None,None));return
            self.queue.put((ready,value,None))
        self._photo_work=self.submit_work(run)

    def request_photo_camera(self):
        from .phone_connection import owner_for
        if self.closed or self.calibration_active or not self.phone_preview_enabled.get() or not self._photo_scene:return
        phone=owner_for(self.window);state=phone.controller.snapshot()
        if self.mode in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION') and (self.research_mode or self.sync_phone.get()):
            self.phone_info.set('Podgląd wstrzymany na czas analizy i zapisu telefonu.');return
        if not state['connected']:
            self.phone_info.set('Telefon odłączony. Fotografie na TV pozostają dostępne.');phone.connect_default();return
        if phone.busy or state.get('controlled'):return
        if any((state.get('native') or {}).get(k) for k in ('running','pending_start','finalizing')):
            self.phone_info.set('Telefon analizuje lub zapisuje wyniki. Podgląd jest wstrzymany.');return
        if state.get('blocked'):
            from ..ranking.usb_experiment import native_idle
            if not state.get('native_current') or not native_idle(state.get('native') or {}):
                self.phone_info.set('Telefon nie potwierdził zakończenia analizy. Podgląd czeka na zakończenie zapisu.');return
            phone._background(phone.controller.retry,lambda _:self.request_photo_camera());return
        self._phone_refresh_due=None
        self._photo_connection_epoch=(state['connection_epoch'],state['retry_epoch'])
        self._photo_client_generation+=1
        phone.controller.clear(self._photo_client,self._photo_client_generation)
        scene=self._photo_scene
        if scene.get('scope') in ('ORDINARY_SHOW_PREVIEW','UNQUALIFIED_PHOTOGRAPH_PREVIEW'):
            # Both paths have already acknowledged the actual TV drawing. A
            # refresh must not decode/render the same photograph a second time.
            phone.controller.submit_presented(self._photo_client,self._photo_client_generation,scene)
            self.phone_info.set('Czekam na obraz aktualnej fotografii…');return
        binding=dict(scope='UNQUALIFIED_PHOTOGRAPH_PREVIEW',layout=scene['manifest']['layout'],nonce=scene['run_id'],station=self._station_binding)
        try:
            phone.controller.submit(self._photo_client,self._photo_client_generation,self._photo_raw,binding,scene['source_sha256'])
            self.phone_info.set('Czekam na obraz aktualnej fotografii…')
        except (ValueError,OSError) as exc:self.phone_info.set(str(exc))

    def phone_refresh_changed(self):
        """Schedule after a completed response, never queue periodic requests."""
        import time
        interval=PHONE_REFRESH_CHOICES.get(self.phone_refresh_choice.get(),0.0)
        self._phone_refresh_due=time.monotonic()+interval if interval and getattr(self,'_phone_metadata',None) else None
        store=prefs.session()
        if store:store.set('tv_viewer','phone_refresh_seconds',interval);store.save_session()

    def _refresh_photo_if_due(self,state,phone):
        import time
        due=getattr(self,'_phone_refresh_due',None)
        if due is None or time.monotonic()<due:return
        if phone.busy or state.get('controlled') or state.get('blocked') or state.get('request_active'):return
        if any((state.get('native') or {}).get(k) for k in ('running','pending_start','finalizing')):return
        if self.mode=='RUNNING' and self.run and self.run.deadline:
            measured_ms=(getattr(self,'_phone_metadata',None) or {}).get('source_to_qualified_ms')
            # Do not start a repeat that is already expected to outlive this
            # exposure and delay the next photograph while being cancelled.
            # The first request for each new exposure is always immediate.
            if measured_ms and time.perf_counter_ns()+int(measured_ms*1_000_000)>=self.run.deadline:return
        self.request_photo_camera()

    def toggle_phone_preview(self):
        visible=self.phone_preview_enabled.get()
        panes=self.material_preview.panes
        if visible and str(self.phone_panel) not in panes.panes():panes.add(self.phone_panel,weight=1)
        elif not visible and str(self.phone_panel) in panes.panes():panes.forget(self.phone_panel)
        store=prefs.session()
        if store:store.set('tv_viewer','phone_preview',visible);store.save_session()
        self._photo_connection_epoch=None
        if visible:self.request_photo_camera()
        else:
            self._phone_refresh_due=None
            from .phone_connection import owner_for
            phone=owner_for(self.window)
            if getattr(self,'_photo_client',None):
                self._photo_client_generation+=1;phone.controller.clear(self._photo_client,self._photo_client_generation)

    def poll_photo_camera(self):
        if not hasattr(self,'phone_info') or not self.phone_preview_enabled.get() or self.calibration_active or self.closed:return
        if self.mode not in ('IDLE','USB_PREVIEW','STOPPED','COMPLETED','RUNNING'):return
        if self.mode=='RUNNING' and (self.research_mode or self.sync_phone.get()):return
        from .phone_connection import owner_for
        phone=owner_for(self.window);state=phone.controller.snapshot()
        if not state['connected']:
            self.phone_info.set('Telefon odłączony · ostatni obraz nieaktualny.');self._photo_connection_epoch=None;return
        epoch=(state['connection_epoch'],state['retry_epoch'])
        if epoch!=getattr(self,'_photo_connection_epoch',None) and not phone.busy and not state.get('controlled'):
            self._photo_connection_epoch=epoch;self.request_photo_camera()
        result=phone.controller.frame(getattr(self,'_photo_client',None),getattr(self,'_photo_client_generation',0))
        if not result:
            if state.get('frame_error'):self.phone_info.set('Nie odebrano poprawnego obrazu bieżącej fotografii. Ponów przyciskiem ↻; szczegóły są przy ikonie telefonu.')
            elif state.get('request_active'):
                if self.phone_canvas.original_image is not None:self.describe_phone_canvas(refreshing=True)
                else:self.phone_info.set('Czekam na obraz aktualnej fotografii…')
            return
        meta,png=result
        if meta.get('frame_id')==getattr(self,'_phone_frame_id',None):
            self.describe_phone_canvas();self._refresh_photo_if_due(state,phone);return
        scene=self._photo_scene
        if (not scene or meta.get('source_sha256')!=scene['source_sha256'] or meta.get('scene_verified') is not True
                or meta.get('request_scene_id')!=scene.get('scene_id',scene['run_id'])):return
        import io
        from PIL import Image
        with Image.open(io.BytesIO(png)) as image:pixels=image.convert('RGB')
        self._phone_frame_id=meta['frame_id'];self._phone_metadata=meta
        if self.phone_canvas.original_image is not None:self.phone_canvas.set_image_preserve_view(pixels)
        else:self.phone_canvas.set_image_fit_to_view(pixels);self.phone_canvas_view.fit()
        import time
        self._phone_received=time.monotonic();self.describe_phone_canvas()
        interval=PHONE_REFRESH_CHOICES.get(self.phone_refresh_choice.get(),0.0)
        self._phone_refresh_due=self._phone_received+interval if interval else None

    def describe_phone_canvas(self,*,refreshing=False):
        image=self.phone_canvas.original_image
        if image is None:return
        import time
        age=max(0,round(time.monotonic()-getattr(self,'_phone_received',time.monotonic())))
        self.phone_info.set(f'Obraz z telefonu · {image.width} × {image.height} px · {self.phone_canvas.get_zoom_level():.0%} · odebrany {age} s temu'+(' · odświeżam…' if refreshing else ''))

    def leave_calibration(self):
        if not self.calibration_active:return
        station=getattr(self,'station_window',None)
        def restored():
            self.calibration_active=False;self.workspace_tabs.select(self.presentation_page)
            saved=self._presentation_before_calibration;self._presentation_before_calibration=None
            if saved is not None:
                self.show_usb_preview(saved)
                self._photo_scene=saved;self.request_photo_camera()
            else:self.close_usb_preview();self._dispose_viewer();self.display_state='NONE'
            self.refresh_plan()
        if station is not None:station.close(callback=restored)
        else:restored()

    def begin_research(self):
        material=self.source_material
        if not ((self.manifest or {}).get('study_freeze') or material and material.data.get('presentation',{}).get('study')=='FINAL500'):
            self.status.set('Wybierz przygotowanie konkretnego badania. Zwykły pokaz jest dostępny przyciskiem „Rozpocznij pokaz”.');return
        self.research_mode=True;self._explicit_research_start=True
        if material:self.prepared=None;self.manifest=None
        self.primary_action()

    def material_actions_available(self):
        station=getattr(self,'station_window',None);panel=getattr(station,'photometry_panel',None)
        own_preview=bool(station and panel and panel.active and not station.geometry_measuring)
        return (not self.closed and not getattr(self,'_close_requested',False) and self.mode not in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION')
            and (self.mode!='USB_PREVIEW' or own_preview or getattr(self,'display_state',None)=='PHOTO_PREVIEW')
            and not (station and hasattr(station,'operation_in_progress') and station.operation_in_progress())
            and not self._post_roll_hold and not self._selection_loading)

    def sync_presentation_ui(self, *, geometry_ok=True, selection_ok=True):
        if not hasattr(self,'material_preview') or self.closed:return
        idle=self.material_actions_available()
        material=self.source_material or self.material
        self.material_preview.set_material(material)
        self.material_preview.controls()
        self.preview_title.set(self.source_material.root.name if self.source_material is not None else
            self.saved_show_name() if self.material is not None else 'Twoje fotografie')
        self.advanced_btn.configure(state='normal' if idle else 'disabled')
        self.recursive_checkbox.configure(state='normal' if idle else 'disabled')
        self.monitor_combo.configure(state='readonly' if idle else 'disabled')
        enabled=idle and self.source_material is not None and self.calibration_preview is None
        self.reference_menu_btn.configure(state='normal' if enabled else 'disabled')
        state=getattr(self,'_material_reference_state',{}).get('state','none')
        frozen = self.source_material is None and self.prepared is not None
        has_frozen = frozen and self.gt_preflight and self.gt_preflight['mode'] in ('complete','partial')
        self.edit_reference_btn.configure(state='normal' if idle and (has_frozen or enabled and state!='invalid') else 'disabled',
            text='Przejrzyj (zamrożone)' if frozen else {'none':'Utwórz oznaczenia','partial':'Kontynuuj oznaczanie'}.get(state,'Otwórz oznaczenia'))
        reason = ('Trwa próba ekranu. Zamknij ją przed edycją GT.' if self.calibration_preview is not None else
            'Zatrzymaj pokaz przed edycją oznaczeń.' if not idle else
            'GT niezgodne. Wczytaj poprawną referencję.' if state=='invalid' and not frozen else
            'Zapisany pokaz jest zamrożony. Oznaczenia otworzysz tylko do odczytu.' if has_frozen else
            'Zapisany pokaz nie ma zgodnych oznaczeń.' if frozen else
            'Wybierz katalog fotografii.' if self.source_material is None else '')
        self.reference_reason.set(reason)
        if hasattr(self,'reference_menu'):
            self.reference_menu.entryconfigure(2,state='normal' if enabled and state in ('partial','complete') else 'disabled')
        running=self.mode in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION') or self._post_roll_hold or self._phone_wait
        stopping=self._phone_wait and self._phone_control is not None and self._phone_control.stop_requested.is_set()
        self.start_btn.configure(text='Kończę zapis na telefonie…' if stopping else 'Zatrzymaj pokaz' if running else 'Rozpocznij pokaz')
        self.show_state.set('Próba ekranu' if self.calibration_preview is not None else
            'Zakończony · plansza końcowa' if self._post_roll_hold else
            'Trwa pokaz' if running else 'Przerwany' if self.mode=='STOPPED' and self.run else
            'Zakończony' if self.mode=='COMPLETED' else 'Materiał wybrany' if material and geometry_ok and selection_ok else 'Wybierz materiał i ekran')
        if getattr(self,'display_state',None)=='PHOTO_PREVIEW':self.show_state.set('TV: podgląd fotografii')
        elif getattr(self,'display_state',None)=='NONE' and not running:self.show_state.set('TV: brak prezentacji')
        self.new_show_btn.grid_remove();self.stop_btn.grid_remove();self.start_btn.grid()
        if running:self.start_btn.configure(state='disabled' if stopping else 'normal')
        if self.calibration_preview is not None:self.start_btn.configure(state='disabled')
        if self.source_material is not None and self.prepared is None:
            self.calibration_btn.configure(state='normal' if idle and geometry_ok and selection_ok else 'disabled')

    def preview_calibration(self):
        if self.calibration_preview is not None:return self.toggle_calibration()
        if not self.material_actions_available():return
        return self.toggle_calibration()

    def primary_action(self):
        if self.mode in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION') or self._post_roll_hold or self._phone_wait:
            return self.abort()
        if getattr(self,'_explicit_research_start',False):self._explicit_research_start=False
        elif not getattr(self,'_releasing_station_preview',False):self.research_mode=False
        if self.release_station_preview(self.primary_action):return
        return self.begin_countdown()

    def escape_show(self,event=None):
        active=self.mode in ('PREPARING','COUNTDOWN','RUNNING','TRANSITION') or self._post_roll_hold or self._phone_wait
        if active:self.abort();return 'break'
        if self.window.attributes('-fullscreen'):
            self.window.attributes('-fullscreen',False);return 'break'

    def saved_show_name(self):
        if not self.manifest:return 'Zapisany pokaz'
        source = getattr(self.material,'data',{})
        name = self.source_material.root.name if self.source_material else Path(str(source.get('source_directory',''))).name
        return f'{name or "Pokaz"} · {len(self.manifest["exposures"])} fotografii'

    def restore_material(self):
        if not prefs.has_material_context():return
        try:
            material=prefs.last_material()
            if material is not None:self.use_material(material,remember=False)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self._selection_error='Ostatni materiał jest niedostępny lub zmieniony: '+str(exc)
            self.status.set(self._selection_error);self.refresh_plan()
            self.window.after_idle(self.choose_photographs)

    def choose_photographs(self):
        if not self.material_actions_available():
            return
        if self.release_station_preview(self.choose_photographs):return
        source = filedialog.askdirectory(parent=self.window, title='Wybierz katalog fotografii', mustexist=True,
            initialdir=str(prefs.initial_directory(kind='material_folder')))
        if not source:
            return
        recursive = self.recursive_photographs.get()
        self._selection_generation += 1
        generation = self._selection_generation
        self._selection_loading = True
        self.refresh_plan()
        def failed(error):
            if self.closed or generation != self._selection_generation:
                return
            self._selection_loading = False
            self.status.set('Nie wczytano materiału: ' + str(error))
            self.refresh_plan()
        def selected(material):
            if not self.closed and generation == self._selection_generation:
                self.use_material(material)
        remember=prefs.remember_enabled()
        self.background(lambda:model.DirectoryMaterial(source) if (Path(source)/'material.json').is_file() and (Path(source)/'location.json').is_file()
            else model.DirectoryMaterial.select(source, recursive=recursive,remember_recent=remember), selected, failed)

    def use_material(self, material, *, remember=True):
        self.close_calibration(); self._dispose_viewer()
        if self.cache:
            self.cache.close(); self.cache = None
        self._loading = True
        try:
            self.paths['positives'].set(str(material.root)); self.paths['xml'].set(''); self.paths['negatives'].set('')
            self.paths['output'].set(str(material.directory/'presentations'))
        finally:
            self._loading = False
        self.source_material = material
        self.mode='IDLE'
        self.recursive_photographs.set(material.data['recursive'])
        self.prepared = None; self.manifest = None; self.material = None; self.run = None
        self.gt_preflight=None;self.clock.set('');self.saved_show_info.set('')
        self.analysis_reference = None; self.current_index = 0
        self._selection_loading = False; self._selection_error = ''
        self.audit_result = dict(no_reference=True, images=list(material.order))
        self.set_info.set(material.root.name)
        self.selected_folder.set(str(material.root))
        self.status.set('Fotografie wczytane. Oznaczenia możesz uzupełnić w sekcji „Oznaczenia fotografii”.')
        if remember:prefs.remember_material(material)
        self.refresh_material_reference(); self.refresh_plan()

    def refresh_material_reference(self):
        if self.closed or not self.source_material:
            return
        status = self.source_material.reference_status()
        remembered=prefs.get_context('references',{}).get(self.source_material.material_id)
        if status['state']=='none' and remembered:
            status=dict(status,state='invalid',label='sesja niedostępna',
                error='Nie znaleziono zapamiętanej sesji GT: '+remembered+'. Wczytaj zgodny plik GT')
        self._material_reference_state=status
        self.reference_info.set(f'Materiał: {status["total"]} fotografii | GT: {status["label"]} ({status["complete"]}/{status["total"]})')
        if self.source_material.data.get('presentation',{}).get('study')=='FINAL500':
            from ..ranking.scene_classification import Store
            labels=Store(self.source_material).data
            reviewed=sum(s=='REVIEWED' for s in labels['classification_by_sha256'].values())
            self.reference_info.set(self.reference_info.get()+f' | Cechy: {reviewed}/{status["total"]}')
            if getattr(self,'research_mode',False):self.status.set('FINAL500: wymagane 132 + 368 unikalnych fotografii, kompletne GT, cechy i zweryfikowane stanowisko.')
        if status['state'] == 'invalid':
            self.analysis_reference = None
            self.status.set('GT niezgodne: '+status.get('error','')+'. Pokaz fotografii nie zmienia oryginalnego GT.')
        self.sync_presentation_ui()

    def edit_material_reference(self):
        if not self.material_actions_available():
            return
        if self.source_material is None:
            if not self.prepared:return
            from ..ranking import final180_reference as presentation
            from .z4_photo_reference import PhotoReferenceWindow
            try:
                _,material,reference=presentation.load(self.prepared,strict_reference=True)
                if reference is not None:
                    windows=getattr(self.window._root(),'_frozen_gt_windows',{})
                    self.window._root()._frozen_gt_windows=windows
                    key=str(reference.path)
                    previous=windows.get(key)
                    if previous is not None and not previous._closed and previous.window.winfo_exists():
                        previous.window.deiconify();previous.window.lift();return previous
                    editor=PhotoReferenceWindow(self.window,material,reference=reference)
                    windows[key]=editor
                    editor.window.bind('<Destroy>',lambda event:windows.pop(key,None) if event.widget is editor.window else None,add='+')
                    editor.window.title('Oznaczenia zamrożone — '+self.saved_show_name())
                    return editor
            except (OSError,ValueError,KeyError) as exc:
                messagebox.showerror('Nie można odczytać GT',str(exc),parent=self.window)
            return
        return open_material_editor(self.window, self.source_material, on_close=self.refresh_material_reference)

    def edit_scene_labels(self):
        if self.source_material is not None and self.material_actions_available():
            return open_material_editor(self.window,self.source_material,labels_only=True,on_close=self.refresh_material_reference)

    def combine_scene_material(self):
        if self.source_material is None or not self.material_actions_available():return
        path=filedialog.askopenfilename(parent=self.window,title='Połącz 132 zdjęcia z zatwierdzonymi 368 — manifest Sortowni',filetypes=[('Manifest Sortowni','*.json')])
        if not path:return
        try:
            material=model.combine_final500(self.source_material,path)
            self.use_material(material)
            self.status.set('Połączono 132 + 368 zdjęć według SHA. Uzupełnij GT i cechy przed zamrożeniem pokazu.')
        except (OSError,ValueError,KeyError) as exc:messagebox.showerror('Nie połączono zbiorów',str(exc),parent=self.window)

    def import_material_reference(self):
        if self.source_material is not None and self.material_actions_available():
            result = import_material_reference(self.window, self.source_material)
            if result:
                self.refresh_material_reference()

    def export_material_reference(self):
        if self.source_material is not None and self.material_actions_available():
            export_material_reference(self.window, self.source_material)

    def show_material_binding(self):
        if self.source_material is None:
            return
        status = self.source_material.reference_status()
        origin = ('GT nieutworzone' if status['state']=='none' else
            'oznaczenia asystowane' if status.get('predictions_exposed') else 'oznaczanie bez podglądu predykcji')
        messagebox.showinfo('Powiązanie i zgodność',
            f'Materiał: {self.source_material.root.name}\nFotografie: {len(self.source_material.order)}\n'
            f'GT: {status["label"]}\nTożsamość: SHA-256, ścieżka względna i geometria EXIF.\n'
            f'Źródło: {origin}\n'
            f'{status.get("error", "")}\nSesja GT: {self.source_material.default_output}', parent=self.window)

    def prepare_material(self, *, start_after=False, after_prepare=None):
        from ..ranking import final180_reference as presentation
        self.close_calibration()
        try:
            screen = self._select_monitor()
            seconds = presentation.parse_dwell(self.dwell.get())
        except (ValueError, TypeError) as exc:
            self.status.set(str(exc)); return
        material = self.source_material
        ordinary=not self.research_mode
        direct=ordinary and not self.sync_phone.get()
        self._generation += 1
        generation = self._generation
        self.mode = 'PREPARING'; self.dwell_entry.configure(state='disabled');self.stop_btn.configure(state='normal');self.refresh_plan()
        def done(result):
            if self.closed or generation != self._generation:
                return
            self.mode = 'IDLE'
            self.dwell_entry.configure(state='normal'); self.stop_btn.configure(state='disabled')
            self.loaded(result[0])
            self.source_material = material; self.analysis_reference = result[1]
            from .final180_tv import remember_selection
            remember_selection(seconds, result[0])
            self.refresh_material_reference()
            if start_after:
                self.begin_countdown()
            elif after_prepare is not None:after_prepare()
        def failed(error):
            if generation != self._generation or self.closed:
                return
            self.mode = 'IDLE'; self.dwell_entry.configure(state='normal'); self.stop_btn.configure(state='disabled')
            self.status.set('Nie przygotowano pokazu: '+str(error)); self.refresh_plan()
        self.status.set('Przygotowuję pokaz z zapisanego materiału. GT pozostaje opcjonalne.')
        def work():
            try:
                result=model.prepare_presentation(material, screen=(screen['w'],screen['h']), dwell_seconds=seconds,layout_version=self.layout_version,ordinary=ordinary,skip_countdown=direct)
                self.queue.put((done,result,None))
            except Exception as exc:
                self.queue.put((failed,str(exc),None))
        # The general background helper intentionally rejects active modes.
        # PREPARING owns this worker, just like the historical prepare() path.
        self.submit_work(work)
