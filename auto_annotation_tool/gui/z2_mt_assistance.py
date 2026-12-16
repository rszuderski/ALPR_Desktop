"""Interactive controls for Z2's existing MT runtime and proposal/history path."""
import copy,json,queue,threading,time
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox
from ..config import SESSION
from ..icons import IconManager

MODES={'Cała fotografia':'full','BBOX → Pose':'bbox','BBOX + brakujące':'mixed'}


def settings(host):
    value=SESSION.get('annotation','mt_operations',{}) or {}
    return dict(mode=value.get('mode','full'),margin=float(value.get('margin',.2)),imgsz=int(value.get('imgsz',640)),automatic=bool(value.get('automatic',False)))


def operation_settings_widgets(host,parent):
    values=settings(host);frame=ttk.Frame(parent);frame.pack(fill='x',pady=6)
    mode=tk.StringVar(value=next(k for k,v in MODES.items() if v==values['mode']))
    margin=tk.DoubleVar(value=values['margin']);size=tk.IntVar(value=values['imgsz']);automatic=tk.BooleanVar(value=values['automatic'])
    for row,(label,widget) in enumerate([
        ('Operacja',ttk.Combobox(frame,textvariable=mode,values=list(MODES),state='readonly',width=22)),
        ('Margines BBOX / bok',ttk.Spinbox(frame,textvariable=margin,from_=0,to=1,increment=.05,width=8)),
        ('Wejście modelu [px]',ttk.Combobox(frame,textvariable=size,values=(512,640,960,1280,1536),width=10)),
        ('Urządzenie',ttk.Combobox(frame,textvariable=host.device_var,values=('auto','cpu','cuda:0'),width=12))]):
        ttk.Label(frame,text=label).grid(row=row,column=0,sticky='w',padx=(0,8),pady=2);widget.grid(row=row,column=1,sticky='w')
    ttk.Checkbutton(frame,text='Analizuj po otwarciu fotografii (opcjonalnie)',variable=automatic).grid(row=4,column=0,columnspan=2,sticky='w')
    def commit():
        value=dict(mode=MODES[mode.get()],margin=max(0,min(1,float(margin.get()))),imgsz=max(320,min(2048,int(size.get()))),automatic=automatic.get())
        SESSION.set('annotation','mt_operations',value)
        SESSION.save_session()
    commit.frame=frame
    return commit


def configure_runtime_operations(host,annotator,seed=None):
    value=settings(host);annotator.inference_mode=value['mode'];annotator.roi_margin=value['margin'];annotator.input_size=value['imgsz']
    annotator.bbox_seeds={a.filename.lower():a for a in ([seed] if seed else getattr(host,'current_annotations',[]))}
    if seed is None:
        from .resource_list_presentation import photo_index
        rows=photo_index(host)
        annotator.protected_inference_names={a.filename.lower() for a in host.current_annotations
            if any(s.get('kind')=='native_reference' for s in rows.get(a.filename,{}).get('external_sources',[]))}


def tool_button(host,parent,icon,command,tooltip,text=''):
    dpi=max(1.0,parent.winfo_fpixels('1i')/96)
    button=ttk.Button(parent,text=text,command=command,compound='left',width=0,
                      style='Tool.PhotoShow.TButton',padding=(round(5*dpi),round(5*dpi)),takefocus=True,cursor='hand2')
    def theme():
        p=host.app.palette
        button.configure(image=(IconManager.get_image(icon,20,master=button,color=p['fg']),
                                'disabled',IconManager.get_image(icon,20,master=button,color=p['muted'])))
        if icon=='scan':button.state(['pressed' if getattr(getattr(host,'_mt_assist',None),'enabled',False) else '!pressed'])
    button._panel_surface_theme_handler=theme;button.apply_theme=theme;theme()
    button._mt_role=icon
    if not hasattr(host,'_mt_tool_buttons'):host._mt_tool_buttons=[]
    host._mt_tool_buttons.append(button)
    from .app_tooltips import schedule_simple_tooltip,hide_simple_tooltip
    button.bind('<Enter>',lambda e:schedule_simple_tooltip(host.app,button,tooltip),add='+');button.bind('<Leave>',lambda e:hide_simple_tooltip(host.app),add='+')
    return button


def install_toolbar(host,parent):
    frame=ttk.Frame(parent);frame.columnconfigure(0,weight=1)
    gap=max(4,round(4*frame.winfo_fpixels('1i')/96));separator_width=2*gap+1
    tools=ttk.Frame(frame);tools.grid(row=0,column=0,sticky='ew')
    status=tk.StringVar(value='MT · OFF');caption=ttk.Label(frame,textvariable=status,font=('Segoe UI',8),width=1)
    caption.grid(row=1,column=0,sticky='ew',pady=(4,0))
    frame.bind('<Configure>',lambda e:caption.configure(wraplength=max(180,e.width-4)),add='+')
    assist=Assistant(host,status);host._mt_assist=assist
    groups=[];separators=[]
    def group():
        value=ttk.Frame(tools);groups.append(value);return value
    def separator():separators.append(ttk.Separator(tools,orient='vertical'))
    tools_group=group()
    toggle=tool_button(host,tools_group,'scan',assist.toggle,'Asysta na żądanie: przytrzymaj X, ustaw ROI, zwolnij X.','MT OFF');toggle.pack(side='left')
    assist.toggle_button=toggle
    tool_button(host,tools_group,'settings',assist.configure,'Wspólna konfiguracja modelu, urządzenia, ROI i autoanotacji.').pack(side='left',padx=(gap,0))
    separator();tools_group=group()
    play=tool_button(host,tools_group,'play',assist.scope_menu,'Autoanotacja: wybierz zakres i potwierdź liczbę fotografii.','Auto');play.pack(side='left');assist.play_button=play
    tool_button(host,tools_group,'square',assist.stop,'Zatrzymaj bieżącą operację; zachowaj ukończone propozycje.').pack(side='left',padx=(gap,0))
    separator();tools_group=group()
    tool_button(host,tools_group,'sliders-horizontal',host._open_preview_metric_filter_modal,'DET/FIT — zaawansowane filtry widoku listy.','DET/FIT').pack(side='left')
    last_layout=[None]
    def layout(event=None):
        available=max(1,frame.winfo_width());widths=[g.winfo_reqwidth() for g in groups]
        signature=(available,tuple(widths))
        if signature==last_layout[0]:return
        last_layout[0]=signature
        for separator_widget in separators:separator_widget.grid_forget()
        row=column=used=0
        for i,(group_widget,width) in enumerate(zip(groups,widths)):
            if used and used+separator_width+width>available:row+=1;column=used=0
            if used:
                separators[i-1].grid(row=row,column=column,sticky='ns',padx=gap,pady=gap);column+=1;used+=separator_width
            group_widget.grid(row=row,column=column,sticky='w',pady=(0,2));column+=1;used+=width
    frame.bind('<Configure>',layout,add='+');frame.after_idle(layout)
    host.frame.bind('<Unmap>',lambda e:assist.leave() if e.widget is host.frame and not getattr(host,'_preview_fullscreen_active',False) else None,add='+')
    host.frame.after(250,assist.poll)
    return frame


class Assistant:
    def __init__(self,host,status):
        self.host=host;self.status=status;self.enabled=False;self.busy=False;self.generation=0;self.roi=None
        self.size=float(SESSION.get('annotation','mt_roi_size',480));self.results=queue.Queue();self.seen=set();self.release_job=None
        self.toggle_button=None;self.play_button=None;self._automatic_job=None
        self._display_config=None

    def ready(self):
        h=self.host
        return not (getattr(h,'_campaign_deferred_run_restore_in_progress',False)
            or getattr(h,'_plate_auto_scope_modal_open',False)
            or getattr(h,'_preview_list_population_active',False)
            or (getattr(h,'_view_loading_state',None) or {}).get('active'))

    def config(self):
        h=self.host;path=h._get_model_path('plate')
        if not path or not Path(path).is_file():raise ValueError('Wybierz model MT w konfiguracji asysty.')
        return (str(Path(path).resolve()),float(h.conf_var.get()),h._device_to_ultralytics(h._get_effective_yolo_device_choice()),json.dumps(settings(h),sort_keys=True))

    def caption(self):
        try:
            path,_,device,_=self.config()
            device='CUDA:0' if str(device) in ('0','cuda:0') else str(device).upper()
            meta=self.host._get_effective_plate_model_runtime_meta() or {}
            from .model_display import build_model_display_ref
            return f"{build_model_display_ref(path,target_hint='plate').id} · {meta.get('identity') or 'MT'} · {device}"
        except ValueError:return 'MT · brak modelu'

    def toggle(self):
        self.enabled=not self.enabled
        if not self.enabled:self.leave(disable=False)
        self.toggle_button.configure(text='MT ON' if self.enabled else 'MT OFF')
        self.toggle_button.apply_theme()
        self.status.set(self.caption()+(' · ON (X)' if self.enabled else ' · OFF'))

    def configure(self):
        if self.busy or self.host.is_processing or not self.ready():return
        from .z2_auto_scope_modal import prompt_plate_auto_scope_choice
        previous=None
        try:previous=self.config()
        except ValueError:pass
        prompt_plate_auto_scope_choice(self.host,configure_only=True)
        self.host._save_campaign_project_snapshot()
        try:
            if previous!=self.config():self.release_runtime()
            self.status.set(self.caption()+' · GOTOWY')
        except ValueError:self.status.set('MT · brak modelu')

    def stop(self):
        self.cancel_roi();self.generation+=1
        if self.host.is_processing:self.host.stop_btn.invoke()
        elif self.busy and self.host.annotator:self.host.annotator.stop()

    def release_runtime(self):
        runtime=getattr(self.host,'annotator',None)
        if runtime is not None and not self.host.is_processing:
            self.host.annotator=None
            threading.Thread(target=runtime.unload_models,daemon=True,name='MT-release').start()

    def leave(self,disable=True):
        self.cancel_roi();self.generation+=1
        if self._automatic_job:self.host.frame.after_cancel(self._automatic_job);self._automatic_job=None
        if disable:self.enabled=False
        self.release_runtime()
        if self.toggle_button:
            self.toggle_button.configure(text='MT OFF' if not self.enabled else 'MT ON');self.toggle_button.apply_theme()

    def scope_menu(self):
        menu=tk.Menu(self.host.frame,tearoff=0)
        for value,label in [('active','Aktywna fotografia'),('selected','Zaznaczone fotografie'),('filtered','Aktualne filtry'),('queue','Cała kolejka Z2')]:
            menu.add_command(label=label,command=lambda value=value:self.quick_run(value))
        menu.add_separator();menu.add_command(label='Konfiguracja i pełny dialog…',command=lambda:self.host.start_btn.invoke())
        self._menu=menu
        try:menu.tk_popup(self.play_button.winfo_rootx(),self.play_button.winfo_rooty()+self.play_button.winfo_height())
        finally:menu.grab_release()

    def quick_run(self,scope):
        h=self.host
        if self.busy or h.is_processing or not self.ready():return
        try:self.config()
        except ValueError as exc:messagebox.showinfo('Model MT',str(exc),parent=h.frame);self.configure();return
        indices=list(h._preview_list_display_indices)
        if scope=='active':indices=[h.current_preview_index] if h.current_preview_index is not None else []
        elif scope=='selected':indices=[indices[int(i)] for i in h.preview_listbox.curselection()]
        elif scope=='queue':
            from .z2_list_filters import facts
            indices=[i for i,a in enumerate(h.current_annotations) if not facts(h,a)['approved']]
        paths=[]
        for i in indices:
            a=h.current_annotations[i];path=h._resolve_preview_image_path(a)
            if path and Path(path).is_file():paths.append(Path(path))
        label={'active':'Aktywna fotografia','selected':'Zaznaczone fotografie','filtered':'Aktualne filtry','queue':'Kolejka Z2'}[scope]
        mode=next(k for k,v in MODES.items() if v==settings(h)['mode'])
        if not paths:return
        if not messagebox.askokcancel('Zakres autoanotacji',f'{label}: {len(paths)} fotografii\nOperacja: {mode}\nWyniki pozostają propozycjami.',parent=h.frame):return
        h._plate_auto_quick_scope=dict(mode=scope,label=label,image_paths=paths,protect_existing=False,use_vehicle=False)
        h._set_auto_vehicle_choice_state('skip',campaign_context=not h._is_free_mode_session_context())
        try:h.start_btn.invoke()
        finally:h._plate_auto_quick_scope=None

    def allowed(self,event):
        h=self.host
        if not self.enabled or self.busy or h.is_processing:return False
        if not self.ready():return False
        if getattr(h,'_plate_auto_scope_modal_open',False) or not (h.frame.winfo_ismapped() or getattr(h,'_preview_fullscreen_active',False)):return False
        if h._preview_drag_state is not None or h._preview_delete_mode:return False
        if int(getattr(event,'state',0))&(4|8|0x20000):return False
        focus=h.frame.focus_get()
        if focus and focus.winfo_toplevel() is not h.preview_canvas.winfo_toplevel():return False
        if focus and focus.winfo_class() in {'Entry','TEntry','Text','TCombobox','Spinbox','TSpinbox'}:return False
        if h._preview_corner_drag_modifier_down or h._preview_focus_zoom_modifier_down or h._preview_draw_mode:return False
        return h._preview_shortcuts_enabled(event,allow_when_fullscreen=True)

    def key_press(self,event):
        if self.roi:
            if self.release_job:self.host.frame.after_cancel(self.release_job);self.release_job=None
            return 'break'
        if not self.allowed(event):return None
        canvas=self.host.preview_canvas
        if canvas.original_image is None:return None
        x=canvas.winfo_pointerx()-canvas.winfo_rootx();y=canvas.winfo_pointery()-canvas.winfo_rooty()
        if not (0<=x<canvas.winfo_width() and 0<=y<canvas.winfo_height()):return None
        self.roi=dict(annotation=self.host._get_preview_annotation(),center=canvas.canvas_to_image_coords(x,y,clamp=True))
        self.draw_roi();return 'break'

    def motion(self,event):
        if not self.roi:return
        self.roi['center']=self.host.preview_canvas.canvas_to_image_coords(event.x,event.y,clamp=True);self.draw_roi()

    def bounds(self):
        from ..annotators.plate_roi import roi_bounds
        x,y=self.roi['center'];a=self.roi['annotation'];r=self.size/2
        return roi_bounds((x-r,y-r,x+r,y+r),a.width,a.height,0)

    def draw_roi(self):
        c=self.host.preview_canvas;c.delete('mt_assist_roi')
        if not self.roi:return
        x,y,r,b=self.bounds();p=c.image_to_canvas_coords(x,y);q=c.image_to_canvas_coords(r,b)
        c.create_rectangle(*p,*q,outline='#b58cff',width=3,dash=(3,5),tags=('mt_assist_roi',))
        c.create_text(p[0]+5,p[1]+5,anchor='nw',text='MT ROI · X: inferencja · Esc: anuluj',fill='#b58cff',font=('Segoe UI',9,'bold'),tags=('mt_assist_roi',))

    def wheel(self,event):
        if not self.roi:return False
        self.size=max(64,min(4096,self.size*(1.12 if event.delta>0 else 1/1.12)));self.draw_roi();return True

    def key_release(self,event):
        if not self.roi:return None
        if int(getattr(event,'state',0))&(4|8|0x20000):self.cancel_roi();return None
        if self.release_job:self.host.frame.after_cancel(self.release_job)
        self.release_job=self.host.frame.after(35,self.release);return 'break'

    def cancel_roi(self):
        active=self.roi is not None
        if self.release_job:self.host.frame.after_cancel(self.release_job);self.release_job=None
        self.roi=None;self.host.preview_canvas.delete('mt_assist_roi');return active

    def release(self):
        self.release_job=None
        if not self.roi:return
        annotation=self.roi['annotation'];bounds=self.bounds();self.cancel_roi()
        SESSION.set('annotation','mt_roi_size',self.size)
        SESSION.save_session()
        if annotation is self.host._get_preview_annotation():self.submit(annotation,bounds)

    def image_opened(self):
        self.cancel_roi()
        if self._automatic_job:self.host.frame.after_cancel(self._automatic_job)
        if self.enabled and settings(self.host)['automatic']:
            self._automatic_job=self.host.frame.after(250,self.automatic)

    def automatic(self):
        self._automatic_job=None
        a=self.host._get_preview_annotation()
        if a is None or self.busy:return
        from .z2_list_filters import facts
        if facts(self.host,a)['approved']:return
        self.submit(a,None)

    def submit(self,annotation,bounds):
        h=self.host
        if self.busy or h.is_processing:return False
        try:config=self.config()
        except ValueError as exc:self.status.set(str(exc));return False
        from .resource_list_presentation import photo_index
        from ..campaign_image_identity import photograph_sha256
        from ..campaign_manager import CAMPAIGN
        sha=photograph_sha256(photo_index(h).get(annotation.filename,{}))
        if any(s.get('kind')=='native_reference' for s in photo_index(h).get(annotation.filename,{}).get('external_sources',[])):
            self.status.set('Chroniona referencja — asysta MT niedostępna');return False
        if not sha:self.status.set('Brak tożsamości SHA fotografii — asysta niedostępna');return False
        path=h._resolve_preview_image_path(annotation)
        if path is None:return False
        revision=repr(annotation);run=str(h.current_annotation_run_dir);project=CAMPAIGN.get_active_project_name();generation=self.generation
        key=(sha,config,revision,tuple(bounds) if bounds else None)
        if key in self.seen:return False
        seed=copy.deepcopy(annotation)
        gate = getattr(h.app, "try_begin_exclusive_operation", None)
        if callable(gate):
            ok, reason = gate("z2.assist", "Z2: przygotowanie anotacji")
            if not ok:
                self.status.set(reason)
                return False
        self.busy=True;self.status.set(self.caption()+(' · ROI' if bounds else ' · ANALIZA'))
        def worker():
            started=time.perf_counter()
            runtime = None
            try:
                from ..annotators.runtime_factory import reuse_plate_annotator
                from ..annotators.runtime_lock import PLATE_RUNTIME_LOCK
                from ..image_orientation import read_oriented_bgr
                from ..annotators.plate_roi import translate_detection
                with PLATE_RUNTIME_LOCK:
                    runtime=reuse_plate_annotator(h.annotator,*config[:3]);h.annotator=runtime
                    configure_runtime_operations(h,runtime,seed)
                    ok,message=runtime.load_models()
                    if not ok:raise RuntimeError(message)
                    loaded=time.perf_counter()-started
                    if bounds:
                        image=read_oriented_bgr(Path(path));x,y,r,b=bounds
                        if image is None or r<=x or b<=y:raise ValueError('Puste ROI')
                        predicted=runtime.process_image(Path(path),raster=image[y:b,x:r])
                        predicted.detections=[translate_detection(d,x,y,seed.width,seed.height) for d in predicted.detections]
                        for d in predicted.detections:
                            d.attributes=dict(d.attributes or {},auto_pose_context=json.dumps(dict(model=config[0],source_sha256=sha,run=run,roi=list(bounds),coordinate_frame='source_photo',transform='translation',origin=[x,y])))
                    else:predicted=runtime.process_image(Path(path))
                memory={}
                try:
                    import torch
                    if torch.cuda.is_initialized():memory=dict(vram_allocated_mib=round(torch.cuda.memory_allocated()/2**20,1),vram_reserved_mib=round(torch.cuda.memory_reserved()/2**20,1))
                except Exception:pass
                packet = dict(annotation=annotation,predicted=predicted,revision=revision,project=project,run=run,generation=generation,config=config,key=key,load=loaded,seconds=time.perf_counter()-started,memory=memory)
            except Exception as exc:
                packet = dict(error=str(exc))
            finally:
                try:
                    if runtime is not None:
                        if h.annotator is runtime:
                            h.annotator = None
                        runtime.unload_models()
                except Exception as exc:
                    packet = dict(error=str(exc))
                self.results.put(packet)
        try:
            threading.Thread(target=worker,daemon=True,name='Z2-MT-assist').start()
        except Exception:
            self.busy = False
            if callable(gate):
                h.app.end_exclusive_operation("z2.assist")
            raise
        return True

    def poll(self):
        h=self.host
        try:
            while True:
                result=self.results.get_nowait();self.busy=False
                end = getattr(h.app, "end_exclusive_operation", None)
                if callable(end):
                    end("z2.assist")
                if 'error' in result:self.status.set('MT · '+result['error']);continue
                from ..campaign_manager import CAMPAIGN
                old=result['annotation']
                valid=result['generation']==self.generation and result['project']==CAMPAIGN.get_active_project_name() and result['run']==str(h.current_annotation_run_dir) and repr(old)==result['revision']
                try:valid=valid and self.config()==result['config']
                except ValueError:valid=False
                index=next((i for i,a in enumerate(h.current_annotations) if a is old),None)
                if not valid or index is None:self.status.set('MT · odrzucono nieaktualny wynik');continue
                from .z2_auto_run_result import merge_plate_proposals
                merged=merge_plate_proposals(old,result['predicted'])
                if repr(merged)!=repr(old):
                    h._push_preview_history_snapshot(old,lightweight_plate_edit=True)
                    h.current_annotations[index]=merged
                    h._mark_preview_image_dirty(merged,refresh_list=False,refresh_row=False)
                    h._refresh_preview_list_row_for_actual_index(index,refresh_summary=False)
                    if h.current_preview_index==index:h._refresh_preview_canvas(refresh_chrome=False)
                    h._schedule_preview_autosave(status_message='Zapisano propozycje asysty MT.')
                self.seen.add(result['key'])
                self.seen.add((result['key'][0],result['config'],repr(h.current_annotations[index]),result['key'][3]))
                if len(self.seen)>128:self.seen={result['key']}
                self.last_measurement={k:result[k] for k in ('load','seconds')}
                self.last_measurement.update(result.get('memory') or {})
                self.status.set(self.caption()+f" · {len(result['predicted'].detections)} det. · {result['seconds']:.2f} s")
        except queue.Empty:pass
        if not h.frame.winfo_ismapped() and not getattr(h,'_preview_fullscreen_active',False) and not h.is_processing and not self.busy:
            self.release_runtime()
        if h.frame.winfo_ismapped():
            available=self.ready()
            for button in getattr(h,'_mt_tool_buttons',[]):
                role=button._mt_role
                enabled=(self.busy or h.is_processing) if role=='square' else available if role=='scan' else available and not self.busy and not h.is_processing
                value='normal' if enabled else 'disabled'
                if str(button.cget('state'))!=value:button.configure(state=value)
        if not self.busy and h.frame.winfo_ismapped():
            try:current=self.config()
            except ValueError:current=None
            if current!=getattr(self,'_display_config',None):
                self._display_config=current
                self.status.set(self.caption()+(' · ON (X)' if self.enabled else ' · OFF'))
        try:h.frame.after(150,self.poll)
        except tk.TclError:pass
