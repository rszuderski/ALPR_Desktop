"""Transactional selection of named procedural profiles on the current plate."""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from ..desktop_device import submit_preview
from ..training.dataset_augmentation import iter_augmentation_preset_files, read_augmentation_preset
from ..training.pz1_protocol import EXPERIMENT_FILE
from . import z4_effects_ui as ui, z4_plate_scene_ui as scene
from .form_scroll import FormScroll
from .z4_pz1_copy import EFFECTS as E, EFFECT_MODES
from .z4_pz1_help import ICONS, px, status
from .z4_preset_deviation import DeviationStrip, active_parameters, deviation_parameters
from .z4_preset_preview import PlateComparison, fit


@dataclass
class Entry:
    name: str
    path: Path | None
    profile: object
    review: list
    stamp: tuple | None
    marked: bool = False
    result: dict | None = None
    preview: Image.Image | None = None
    muted: bool = False


def stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def plate_image(path, raster):
    if raster is not None:
        # Display the generator's existing BGR working raster when available.
        return Image.fromarray(raster[:, :, ::-1])
    with Image.open(path) as source:
        return source.convert('RGB')


def _procedural_entry(name, profile, raw, path, signature):
    from ..training.plate_scene_profile import NEW_SCENE_DEFAULTS, is_current
    review = scene.migration_rows(profile, raw)
    proposed = scene.proposed_profile(profile, review)
    # Pre-v10 profiles had no seal switch. Apply the default only to the
    # editable dataset draft, never to the archived recipe or its replay.
    if not is_current(profile):
        proposed = replace(proposed, plate_seal=NEW_SCENE_DEFAULTS['plate_seal'])
    return Entry(name, path, proposed, review, signature)


def _saved_entry(item, path=None, signature=None):
    profile, raw, _ = scene.preset_source(item['effects'])
    return _procedural_entry(item['name'], profile, raw, path, signature)


def read_entries(path, role, *, crops=False, library=False, frames=False):
    signature = stamp(path)
    record = read_augmentation_preset(path)
    if frames:
        from ..training.dataset_augmentation import augmentation_profile_from_mapping
        from ..training.mt_scene_profile import frame
        raw=record.get('profile',record)
        if (not isinstance(raw,dict) or raw.get('task_target')!='plate' or 'scene_version' in raw
                or signature!=stamp(path) or not any(k in raw for k in ('frame_version','brightness_limit','randomness_mode'))):
            raise ValueError(E['preset_bad_file'])
        profile=frame(augmentation_profile_from_mapping(record,target='plate'))
        return [Entry(record.get('name') or path.stem,path,profile,[],signature)]
    if crops:
        from .z4_crop_presets import entries
        if signature!=stamp(path):raise ValueError(E['file_changed'])
        return entries(record,path,signature)
    source, raw, nested = scene.preset_source(record, role)
    if signature != stamp(path):
        raise ValueError(E['file_changed'])
    if nested:
        title = path.parent.name if path.name in (EXPERIMENT_FILE, 'execution_plan.json') else path.stem
    else:
        title = record.get('name') or path.stem
    if library and not nested and not hasattr(source,'scene_version'):
        return []
    if nested:
        from ..training.pz1_material_recipe import saved_presets
        presets = saved_presets(record,role)
        if presets:
            return [_saved_entry(item,path,signature) for item in presets]
    return [_procedural_entry(str(title), source, raw, path, signature)]


def sources(directory, extra, target='char'):
    """The preset folder, explicitly opened files and completed local MZ datasets."""
    paths = list(iter_augmentation_preset_files(target)) + list(extra)
    if directory:
        paths.extend(p for p in Path(directory).glob('*/'+EXPERIMENT_FILE)
                     if not p.parent.name.startswith(('_','.')))
    files = {}
    for path in paths:
        try:
            files[path.resolve()] = path.stat().st_mtime_ns
        except OSError:
            continue
    return sorted(files, key=files.get, reverse=True)


def thumbnail(renderer, sample, profile, size, cancel, results):
    """Keep the MZ raster for comparison, never enlarge a table thumbnail."""
    try:
        options = {'procedural_cancel':cancel} if getattr(renderer, 'supports_cancellation', False) else {}
        if profile.randomness_mode=='manual':
            options['sample_seed']=profile.seed
        ok, message, data = renderer(sample, profile, **options)
        if cancel.is_set():
            return
        if not ok or data.get('augmented_rgb') is None:
            raise ValueError(message or E['missing_quality'])
        preview = Image.fromarray(data['augmented_rgb'])
        image = preview.resize(fit(preview.size, size), Image.Resampling.LANCZOS)
        payload = {key:data.get(key) for key in ('train_qualified','procedural_quality')}
        payload['preview'] = preview
        results.put((image, payload, ''))
    except Exception as exc:
        results.put((None, None, str(exc) or E['missing_quality']))


class EffectPicker:
    """One current plate, a scrolling matrix of presets, a pinned image budget."""
    def __init__(self, owner):
        self.owner = owner
        self.window, self.app = owner.window, owner.ui
        self.sample = self.initial_sample = owner._current_sample
        self.plate_text = getattr(owner._preview_renderer, 'plate_text', '')
        self.drawing = self.alternate = None
        self.gallery = None
        self.lease = ExitStack()
        self.source_size = None
        self.source_layout=scene.source_layout(owner)
        plate = None
        if self.sample and Path(self.sample).is_file():
            with Image.open(self.sample) as source:
                self.source_size = source.size
            plate = plate_image(self.sample,getattr(owner._preview_renderer,'plate_raster',None))
        draft = owner._procedural_settings
        self.direct = bool(draft.get('open_picker'))
        self.frames = owner.target=='plate'
        self.crops = draft.get('crop_mode',False)
        self.renderer=owner._preview_renderer
        if self.crops:
            from ..training.dataset_augmentation import preview_augmentation_image
            from functools import partial
            self.renderer=partial(preview_augmentation_image,annotation_source=owner.annotation_source) if self.frames else preview_augmentation_image
        self.role = draft.get('role','train')
        self.initial_fields = {key:var.get() for key,var in owner._material_fields.items()}
        self.original = {key:int(value or 0) for key,value in draft['counts'].items()}
        self.initial_allocation = None
        if not draft.get('effect_presets') and 0 < draft['clean_percent'] < 100:
            try:
                breakdown = ui.plan_rows(draft,draft['clean_percent'],draft['variants'])
                self.initial_allocation = {r.lower():n for r,_,n,_ in breakdown}
            except ValueError:
                pass  # The matrix replaces incompatible counts with explicit requests.
        self.roles = tuple(self.original)
        self.total = dict(self.original)
        self.limit = None
        self.over = False
        self.fade = None
        self.files = draft['files'] if self.crops else getattr(owner._preview_renderer,'effect_files',set())
        self.rows = {}
        self.all_var = tk.BooleanVar(self.window)
        self.cancel = threading.Event()
        self.results = queue.Queue()
        self.poll = self.busy = None
        self.delayed = {}
        self.pending = []
        self.updating = True
        self.backup = [owner.profile_bar, owner.editor_body, owner.preview_status_frame]
        if not self.crops:
            self.backup.append(owner.effect_scope_control.master)
        self.backup.extend(w for w in owner.footer_frame.grid_slaves(row=2)
                           if w not in (owner.apply_button,owner.cancel_button))
        for w in self.backup:
            w.grid_remove()
        self.frame = ttk.Frame(owner.footer_frame.master)
        self.frame.grid(row=2,column=0,rowspan=3,sticky='nsew')
        self.frame.columnconfigure(0,weight=1)
        self.frame.rowconfigure(3,weight=1)
        gap = self.gap = px(self.frame,8)
        style = self.app.style
        accent=style.lookup('PanelStatusSuccess.TLabel','foreground') or self.app.palette['fg']
        base_rgb=self.frame.winfo_rgb(self.app.palette['bg'])
        accent_rgb=self.frame.winfo_rgb(accent)
        fill='#'+''.join(f'{round((b*.9+a*.1)/257):02x}' for b,a in zip(base_rgb,accent_rgb))
        for kind in ('TFrame','TLabel','Effect.TCheckbutton'):
            style.configure('Picked.'+kind,background=fill)
        muted = style.lookup('TLabel','foreground',('disabled',)) or self.app.palette['muted']
        style.configure('PresetMuted.TLabel',foreground=muted,background=self.app.palette['bg'])
        actions = ttk.Frame(self.frame)
        actions.grid(row=0,column=0,columnspan=2,sticky='ew',pady=(0,gap//2))
        actions.columnconfigure(0,weight=1)
        self.check_all = ui.switch(actions,text=E['all_presets'],variable=self.all_var,
                                   command=self.select_all,takefocus=True)
        self.check_all.grid(row=0,column=0,sticky='w')
        self._keys(self.check_all)
        for col,(caption,command,icon) in enumerate((
                ('browse_effects',self.browse,'pick'), ('E07.save',self.save,'save'),
                ('edit_effects',self.edit,'effects'), ('return_editor',self.back,None)),1):
            if caption=='return_editor' and self.direct:
                continue
            btn = ui.button(actions,self.app,E[caption],command,icon)
            btn.grid(row=0,column=col,padx=(gap,0),sticky='ew')
            actions.columnconfigure(col,uniform='actions')
            if col==1:
                self.browse_button = btn
            if col==2:
                self.save_button = btn
            if col==3:
                self.edit_button = btn
        self.comparison = PlateComparison(self,plate)
        self.comparison.grid(row=1,column=0,sticky='ew')
        self.header = ttk.Frame(self.frame)
        self.header.grid(row=2,column=0,sticky='ew',pady=(gap//2,gap//2))
        self.size = px(self.frame,206), px(self.frame,65)
        self._columns(self.header)
        headers = [E['select'],E['effect_preview'],E['preset_name'],E['effect_name'] if self.frames else E['effect_preview' if self.crops else 'sample_quality'],
                   *(role.upper() for role in self.roles), E['preset_total']]
        for i,text in enumerate(headers):
            label = ttk.Label(self.header,text=text,font=self.app.bold,padding=0,width=1,
                              anchor='center' if i<2 else 'w' if i<4 else 'e',justify='left')
            if i==3:
                label.configure(wraplength=px(self.frame,136))
            label.grid(row=0,column=i,sticky='ew',padx=gap//2)
        canvas = self.canvas = tk.Canvas(self.frame,highlightthickness=0,bd=0,width=1,height=1,
                                          background=self.app.palette['bg'],takefocus=False)
        canvas.grid(row=3,column=0,sticky='nsew')
        self.bar = ttk.Scrollbar(self.frame,orient='vertical',command=canvas.yview)
        self.bar.grid(row=3,column=1,sticky='ns')
        self.frame.columnconfigure(1,minsize=self.bar.winfo_reqwidth())
        canvas.configure(yscrollcommand=self.bar.set)
        self.body = ttk.Frame(canvas)
        self.slot = canvas.create_window(0,0,anchor='nw',window=self.body)
        self.body.columnconfigure(0,weight=1)
        canvas.bind('<Configure>', self._resize)
        self.body.bind('<Configure>', self._resize)
        self.scroller = FormScroll(self.frame,canvas)
        self.deviation = DeviationStrip(self)
        self._footer()
        if not draft.get('open_picker') and owner._scene_controls:
            current = owner._profile_from_vars()
            if any(active_parameters(current,self.source_size)) or current.randomness_mode=='manual':
                self._row('current',Entry(E['current_effects'],None,current,[],None))
                self.pending.append('current')
        for idx,item in enumerate(draft.get('effect_presets',())):
            if self.crops:
                from ..training.dataset_augmentation import augmentation_profile_from_mapping
                entry=Entry(item['name'],None,augmentation_profile_from_mapping(item['effects'],target=owner.target),[],None)
            else:
                entry = _saved_entry(item)
            self._row('saved-'+str(idx), entry)
            initial = {role:item['counts'].get(role,0) for role in self.roles}
            if sum(initial.values()):
                entry.enabled.set(True)
                self._set(entry,initial)
            self.pending.append('saved-'+str(idx))
        self.add(sources(draft.get('dataset_dir'),self.files,owner.target))
        self.updating = False
        if self.direct and self.rows and not self.frames:
            # Opening the controls never assigns any image or accepts a migration.
            key=next((k for k,row in self.rows.items() if row.enabled.get()),next(iter(self.rows)))
            self.deviation.toggle(key)
        else:
            self.refresh()
            self.browse_button.focus_set()
        self.poll = self.frame.after(25,self._pump)

    @staticmethod
    def _keys(button):
        for event in ('<Return>', '<space>'):
            button.bind(event,lambda e:(button.invoke(),'break')[1])

    def _columns(self, host):
        gap = self.gap
        host.columnconfigure(0,minsize=self.app.bold.measure(E['select'])+2*gap)
        host.columnconfigure(1,minsize=self.size[0]+gap)
        host.columnconfigure(2,weight=1)
        host.columnconfigure(3,minsize=px(host,144))
        for i in range(len(self.roles)):
            host.columnconfigure(4+i,minsize=px(host,82))
        host.columnconfigure(4+len(self.roles),minsize=px(host,70))

    def _footer(self):
        pinned = self.pinned = ttk.Frame(self.frame)
        pinned.grid(row=5,column=0,sticky='ew')
        self._columns(pinned)
        ttk.Separator(pinned).grid(row=0,column=0,columnspan=len(self.roles)+5,sticky='ew')
        self.lock = ui.button(pinned,self.app,'',self.toggle_limit,width=-17)
        self.lock.grid(row=1,column=0,columnspan=2,rowspan=2,sticky='w',pady=(self.gap,0))
        self.limit_value=ttk.Label(pinned,font=self.app.bold,anchor='e',padding=0)
        self.limit_value.grid(row=1,column=0,columnspan=2,rowspan=2,sticky='e',
                              padx=(0,self.gap),pady=(self.gap,0))
        self.summary = ttk.Label(pinned,font=self.app.bold,width=1,anchor='w',padding=0)
        self.summary.grid(row=1,column=2,rowspan=2,sticky='ew',padx=self.gap//2,pady=(self.gap,0))
        ui.wrap(self.summary)
        self.lines = {}
        for j,key in enumerate(('plain_plates','preset_total'),1):
            font = self.app.bold if j==2 else 'TkDefaultFont'
            text=E['current_crop'] if self.crops and key=='plain_plates' else E[key]
            ttk.Label(pinned,text=text,font=font,padding=0).grid(
                row=j,column=3,sticky='w',padx=self.gap//2,pady=(self.gap if j==1 else 2,0))
            for i,role in enumerate((*self.roles,'total')):
                label = self.lines[key,role] = ttk.Label(pinned,width=1,anchor='e',font=font,padding=0)
                label.grid(row=j,column=4+i,sticky='ew',padx=self.gap//2,pady=(self.gap if j==1 else 2,0))
        self.info = ttk.Label(self.owner.footer_frame,width=1,anchor='w')
        self.info.grid(row=2,column=0,columnspan=3,sticky='ew')
        ui.wrap(self.info)
        self._lock_image()

    def _lock_image(self,step=0):
        from ..icons import IconManager
        if self.fade:
            self.frame.after_cancel(self.fade)
            self.fade = None
        locked = self.limit is not None
        normal = self.app.palette['fg']
        if step:
            red = self.app.style.lookup("PanelStatusError.TLabel","foreground") or "#C62828"
            if self.lock.winfo_rgb(red) == self.lock.winfo_rgb(normal):
                red = "#C62828"
            a,b = (self.lock.winfo_rgb(col) for col in (normal,red))
            normal = '#' + ''.join(f'{round((x+(y-x)*step/12)/257):02x}' for x,y in zip(a,b))
            self.fade = self.frame.after(55,lambda:self._lock_image(step-1))
        icon = IconManager.get_image('lock' if locked else 'lock-open',20,master=self.lock,color=normal)
        self.lock.configure(image=icon,compound='left',text=E['preset_locked' if locked else 'preset_open'])
        self.lock.image = icon

    def toggle_limit(self):
        self.limit = None if self.limit is not None else dict(self.total)
        self._lock_image()
        self.refresh()

    def _resize(self, event):
        w,h = self.canvas.winfo_width(),self.canvas.winfo_height()
        if event.widget is self.canvas:
            self.canvas.itemconfigure(self.slot,width=w)
        content = self.body.winfo_reqheight()
        self.canvas.configure(scrollregion=(0,0,w,max(content,h)))
        panel = getattr(self,'deviation',None)
        if panel and (panel.current is not None or self.comparison.progress):
            panel.position()
            return
        if content<=h:
            self.canvas.yview_moveto(0)
            self.bar.grid_remove()
        elif not self.bar.winfo_manager():
            self.bar.grid()

    def add(self, paths, *, manual=False):
        for path in paths:
            try:
                candidates = read_entries(path,self.role,crops=self.crops,frames=self.frames,library=not manual and path not in self.files)
            except (ValueError,OSError,KeyError,TypeError,AttributeError) as exc:
                if manual:
                    messagebox.showerror(E['effect_name'],f"{path.name}\n{exc}",parent=self.window)
                continue
            if manual:
                self.files.add(path)
            for i,entry in enumerate(candidates):
                key = str(path)+'#'+str(i)
                if key not in self.rows:
                    if any(item.name==entry.name and item.profile==entry.profile for item in self.rows.values()):
                        continue
                    self._row(key,entry)
                    self.pending.append(key)
                if manual:
                    self.rows[key].check.focus_set()

    def _row(self,key,entry):
        gap = self.gap
        index = 2*len(self.rows)
        self.rows[key] = entry
        ttk.Separator(self.body).grid(row=index,column=0,sticky='ew')
        row = entry.row = ttk.Frame(self.body,padding=(0,gap))
        row.grid(row=index+1,column=0,sticky='ew')
        row.bind('<Configure>',lambda e:self.deviation.position() if self.deviation.current==key else None)
        self._columns(row)
        entry.manual = False
        entry.revision = 0
        entry.enabled = tk.BooleanVar(row)
        entry.check = ui.switch(row,variable=entry.enabled,takefocus=True,command=lambda:self.choose(key))
        entry.check.grid(row=0,column=0)
        self._keys(entry.check)
        holder = ttk.Frame(row,width=self.size[0],height=self.size[1])
        holder.grid(row=0,column=1,padx=gap//2)
        holder.grid_propagate(False)
        holder.rowconfigure(0,weight=1)
        holder.columnconfigure(0,weight=1)
        entry.picture = ttk.Label(holder,anchor='center',justify='center',wraplength=self.size[0],padding=0)
        entry.picture.grid(row=0,column=0,sticky='nsew')
        entry.picture.configure(text=E['preview_wait'])
        labels = ttk.Frame(row)
        labels.grid(row=0,column=2,padx=gap//2,sticky='ew')
        labels.columnconfigure(0,weight=1)
        entry.caption = tk.StringVar(labels,entry.name)
        entry.title = ttk.Entry(labels,textvariable=entry.caption,width=1)
        entry.title.grid(row=0,column=0,sticky='ew')
        entry.specs = list(deviation_parameters(entry.profile,self.source_size,source_layout=self.source_layout))
        entry.tool = ui.EffectTool(labels,self.owner,ICONS['preset'],E['E03'],
                                   lambda:self.deviation.toggle(key))
        entry.tool.grid(row=0,column=1,padx=(gap//2,0),ipadx=gap//2,ipady=gap//2)
        ui.watch_value(row,entry.caption,lambda *_:self.refresh())
        sub = entry.sub = ttk.Label(labels,text=E['review'] if entry.review else
                                      EFFECT_MODES.get(entry.profile.randomness_mode,''),width=1,padding=0)
        sub.grid(row=1,column=0,columnspan=2,sticky='ew',pady=(gap//2,0))
        ui.wrap(sub)
        entry.verdict = ttk.Label(row,width=1,anchor="w",wraplength=px(row,111),padding=0)
        entry.verdict.grid(row=0,column=3,padx=gap//2,sticky='ew')
        entry.verdict.configure(text=E['missing_quality'])
        entry.counts, entry.fields = {}, {}
        for i,role in enumerate(self.roles):
            var = entry.counts[role] = tk.StringVar(row,'0')
            field = entry.fields[role] = ttk.Spinbox(row,from_=0,to=100000,width=1,justify='right',textvariable=var)
            field.grid(row=0,column=4+i,sticky='ew',padx=gap//2)
            ui.watch_value(row,var,lambda *_, k=key:self.changed(k))
        entry.total = ttk.Label(row,width=1,font=self.app.bold,anchor='e',padding=0)
        entry.total.grid(row=0,column=4+len(self.roles),sticky='ew',padx=gap//2)
        def click(event):
            if not entry.muted:
                entry.check.focus_set()
                entry.check.invoke()
        for widget in (row,entry.picture,sub,entry.verdict,entry.total):
            widget.bind('<Button-1>',click)
        entry.styles = [(w,w.cget('style') or w.winfo_class()) for w in
                        (row,entry.check,labels,sub,entry.picture,entry.verdict,entry.total)]
        self.scroller.attach(row)

    def _row_state(self, row, active):
        marked = row.enabled.get()
        muted = active is not None and row is not active
        highlight = row is active or (active is None and marked)
        if muted != row.muted:
            row.muted = muted
            row.tool.configure(takefocus=not muted)
            for widget in (row.check,row.title,*row.fields.values()):
                widget.state(['disabled' if muted else '!disabled'])
            if row.preview is not None:
                row.picture.configure(image=row.dim_image if muted else row.image)
        if (highlight,muted) != getattr(row,'display',None):
            row.display = highlight,muted
            for widget,style in row.styles:
                if muted and style=='TLabel':
                    widget.configure(style='PresetMuted.TLabel')
                else:
                    widget.configure(style='Picked.'+str(style) if highlight else style)
        row.marked = marked

    def draw_plate(self):
        if self.drawing is not None or self.cancel.is_set():
            return
        if self.crops:
            images=self.owner.sample_images
            if len(images)>1:
                path=self.owner._ui_random.choice([p for p in images if p!=self.sample])
                self._swap(path,plate_image(path,None))
            return
        self.drawing = self.owner._preview_renderer.draw_plate(self.plate_text)
        self.comparison.shuffle.update_state(disabled=True)
        self.refresh()
        if not self.poll:
            self.poll = self.frame.after(15,self._pump)

    def _change_plate(self):
        """Swap only between jobs. Never pair a new number with the previous verdict."""
        from ..training.procedural_preview_snapshot import editor_input
        future, self.drawing = self.drawing, None
        try:
            base = future.result()
            policy = self.owner._preview_renderer.plate_policy
            with ExitStack() as stack:
                path,descriptor = stack.enter_context(editor_input(base,policy))
                plate = plate_image(path,base.working_image)
                self.lease.close()
                self.lease = stack.pop_all()
        except Exception as exc:
            self.refresh()
            status(self.info,'warning',str(exc) or E['preset_bad_file'],self.app)
            return
        finally:
            self.comparison.shuffle.update_state()
        self.alternate = descriptor,base.image
        self.plate_text = base.reference['text']
        self.source_layout=base.reference.get('plate_layout_gt')
        self._swap(path,plate,base.image.shape[1::-1])

    def _swap(self,path,plate,size=None):
        self.sample=path
        self.source_size=size or plate.size
        for task in self.delayed.values():
            self.frame.after_cancel(task)
        self.delayed.clear()
        self.pending = list(self.rows)
        self._prioritize()
        for row in self.rows.values():
            row.revision += 1
            row.picture.configure(image='',text=E['preview_wait'])
            row.preview = row.image = row.dim_image = row.result = None
            status(row.verdict,'info',E['missing_quality'],self.app)
        self.comparison.replace_source(plate)
        self.refresh()
        if self.crops and self.pending and not self.poll and not self.busy:
            self.poll=self.frame.after(20,self._pump)

    def browse(self):
        names = filedialog.askopenfilenames(parent=self.window,title=E['choose_effects'],
            initialdir=str(self.owner._augmentation_preset_initial_dir()),filetypes=(("JSON","*.json"),))
        was_empty = not self.rows
        self.add([Path(name).resolve() for name in names],manual=True)
        if self.direct and was_empty and self.rows:
            self.deviation.toggle(next(iter(self.rows)))
        elif names and self.deviation.current is not None:
            self.deviation.hide()
        self.refresh()
        if self.pending and not self.poll:
            self.poll = self.frame.after(20,self._pump)

    def requeue(self,key):
        """Invalidate only this row. Do not display a late result for an older deviation."""
        entry=self.rows[key]
        changed = key not in self.delayed
        entry.revision += 1
        entry.result=None
        status(entry.verdict,'info',E['updating'],self.app)
        if key in self.pending:
            self.pending.remove(key)
        if key in self.delayed:
            self.frame.after_cancel(self.delayed.pop(key))
        def enqueue():
            self.delayed.pop(key,None)
            self.pending.insert(0,key)
            if not self.poll:
                self.poll=self.frame.after(1,self._pump)
        self.delayed[key]=self.frame.after(180,enqueue)
        if changed:
            self.refresh()

    def _pump(self):
        self.poll = None
        if self.cancel.is_set():
            return
        if self.owner._editing_crop is self or (self.gallery is not None and not self.gallery.closed):
            self.poll=self.frame.after(100,self._pump)
            return
        if self.busy is not None and not self.results.empty():
            image,payload,message = self.results.get_nowait()
            entry = self.rows[self.busy]
            self.busy = None
            if entry.revision!=self.busy_revision:
                pass
            elif image is not None:
                entry.preview = payload.pop('preview')
                entry.image = ImageTk.PhotoImage(image,master=self.frame)
                bg = tuple(v//257 for v in self.frame.winfo_rgb(self.app.palette['bg']))
                dim = Image.blend(image, Image.new('RGB',image.size,bg), .64)
                entry.dim_image = ImageTk.PhotoImage(dim,master=self.frame)
                entry.picture.configure(image=entry.dim_image if entry.muted else entry.image,text='')
                entry.result = payload
                passed = payload['train_qualified']
                label = ui.verdict_text(payload['procedural_quality'],passed) if payload['procedural_quality'] else E['missing_quality']
                if self.crops:
                    status(entry.verdict,'info',E['crop_ready'],self.app)
                else:
                    status(entry.verdict,'accepted' if passed else 'warning',label,self.app)
            else:
                entry.preview = None
                entry.picture.configure(image='',text=message)
                status(entry.verdict,'warning',E['missing_quality'],self.app)
            self.refresh()
        if self.drawing is not None:
            if self.busy is not None or not self.drawing.done():
                self.poll = self.frame.after(25,self._pump)
                return
            self._change_plate()
        if self.pending and self.busy is None:
            name = self.busy = self.pending.pop(0)
            self.busy_revision = self.rows[name].revision
            args = (self.renderer,self.sample,self.rows[name].profile,
                    self.size,self.cancel,self.results)
            issue = submit_preview(self.owner,lambda:thumbnail(*args),name='z4-effect-picker')
            if issue:
                self.results.put((None,None,issue))
        if self.busy is not None or self.pending:
            self.poll = self.frame.after(35,self._pump)

    def _values(self,entry):
        values = {}
        for role,var in entry.counts.items():
            raw = var.get().strip()
            if not raw.isascii() or not raw.isdecimal() or len(raw)>6 or int(raw)>100000:
                raise ValueError(E['preset_invalid'])
            values[role] = int(raw)
        return values

    def _set(self,entry,counts):
        for role,var in entry.counts.items():
            var.set(str(counts.get(role,0)))

    def checked(self):
        return [row for row in self.rows.values() if row.enabled.get()]

    def _review(self,entries):
        review = [(item,change) for item in entries for change in item.review]
        if review and not scene.confirm_migration(self.window,[
                (item.caption.get()+" · "+a,b,c) for item,(a,b,c) in review]):
            return False
        for item in entries:
            if item.review:
                item.review = []
                item.sub.configure(text=EFFECT_MODES.get(item.profile.randomness_mode,''))
        return True

    def changed(self,key):
        if self.updating:
            return
        entry = self.rows[key]
        entry.manual = True
        if not entry.enabled.get() and any(v.get().strip('0 ') for v in entry.counts.values()):
            if not self._review([entry]):
                self.updating=True
                self._set(entry,{})
                self.updating=False
                return
            entry.enabled.set(True)
            self._prioritize()
        self.refresh()

    def _prioritize(self):
        self.pending.sort(key=lambda key:(key!=self.deviation.current,not self.rows[key].enabled.get()))

    def _divide(self):
        from ..training.pz1_effect_presets import allocate_free
        chosen = self.checked()
        manual = [self._values(entry) for entry in chosen if entry.manual]
        free = [entry for entry in chosen if not entry.manual]
        available = self.limit or self.total
        if self.initial_allocation and not manual and sum(self.initial_allocation.values())>=len(free):
            available=self.initial_allocation
        shares = allocate_free(available,manual,len(free))
        self.updating = True
        try:
            for entry,counts in zip(free,shares):
                self._set(entry,counts)
            for entry in self.rows.values():
                if not entry.enabled.get():
                    self._set(entry,{})
                    entry.manual=False
        finally:
            self.updating = False
        self._prioritize()

    def _change_selection(self,entries,select):
        old = [row for row in self.rows.values() if row.marked]
        if select and not self._review(entries):
            for entry in entries:
                entry.enabled.set(entry in old)
            self.refresh()
            return
        try:
            self._divide()
        except ValueError as exc:
            for entry in entries:
                entry.enabled.set(entry in old)
            self.refresh()
            status(self.info,'warning',str(exc),self.app)
            if self.limit is not None:
                self._lock_image(12)
            return
        self.refresh()

    def choose(self,key):
        entry = self.rows[key]
        self._change_selection([entry],entry.enabled.get())

    def select_all(self):
        select = self.all_var.get()
        entries = [row for row in self.rows.values() if row.enabled.get()!=select]
        for entry in entries:
            entry.enabled.set(select)
        self._change_selection(entries,select)

    def refresh(self):
        if self.updating or self.cancel.is_set():
            return
        from ..training.pz1_image_count import fit_image_count
        selected = self.checked()
        active = self.rows.get(self.deviation.current)
        self.comparison.show(active)
        self.comparison.refresh()
        self.all_var.set(bool(selected) and len(selected)==len(self.rows))
        self.check_all.state(['!disabled' if self.rows and active is None else 'disabled'])
        editable = len(selected)==1 and (active is None or selected[0] is active)
        for action in (self.save_button,self.edit_button):
            action.state(['!disabled' if editable and self.drawing is None else 'disabled'])
        used = dict.fromkeys(self.roles,0)
        error = ''
        names = set()
        for row in self.rows.values():
            self._row_state(row,active)
            if not row.marked:
                row.total.configure(text='—')
                continue
            name = row.caption.get().strip()
            if not name or not name.isprintable():
                error = E['preset_missing']
            elif name.casefold() in names:
                error = E['preset_repeat']
            names.add(name.casefold())
            try:
                values = self._values(row)
            except ValueError as exc:
                error = str(exc)
                row.total.configure(text='—')
                continue
            row.total.configure(text=str(sum(values.values())))
            if not sum(values.values()):
                error = E['preset_limit']
            for role,n in values.items():
                used[role] += n
        total = self.limit or {r:max(self.original[r],n) for r,n in used.items()}
        overflow = any(used[r]>total[r] for r in used)
        if overflow:
            error=E['preset_over']
            if not self.over:
                self._lock_image(12)
        self.over = overflow
        self.total = total
        free = {r:max(0,n-used[r]) for r,n in total.items()}
        for key,nums in (('plain_plates',free),('preset_total',total)):
            for role,n in dict(nums,total=sum(nums.values())).items():
                self.lines[key,role].configure(text=str(n))
        growth = [E['preset_growth'].format(role=r.upper(),old=self.original[r],new=n)
                  for r,n in total.items() if n>self.original[r]]
        self.limit_value.configure(text=f"{sum(used.values())} / {sum(total.values())}")
        self.summary.configure(text="  ·  ".join(growth) or E['before_quality'])
        if self.crops and max(total.values())>100000:
            error=E['preset_invalid']
        if selected and not error and not self.crops:
            template = self.owner._procedural_settings['entries']
            for role,n in total.items():
                if n:
                    try:
                        fit_image_count(dict(entries=template,variants=1,clean_percent=0),n)
                    except ValueError as exc:
                        error = role.upper()+' — '+str(exc)
                        break
        if self.drawing is not None and not error:
            error = E['preset_loading']
        if not error and any(not row.result for row in selected):
            error = E['preset_loading'] if self.busy or self.pending or self.delayed else E['preset_bad_file']
        self.valid = bool((selected or (self.crops and self.owner._procedural_settings.get('effect_presets'))) and not error)
        self.owner.apply_button.configure(text=E['apply_effects'])
        self.owner.apply_button.state(['!disabled' if self.valid else 'disabled'])
        label = '' if self.rows else E['empty_presets']
        if error or label:
            status(self.info,'warning' if error and not error==E['preset_loading'] else 'info',error or label,self.app)
        else:
            self.info.configure(text='',image='')
        text = '    ·    '.join(f"{r.upper()} {used[r]}/{total[r]}" for r in self.roles)
        status(self.owner.clean_notice,'warning' if overflow else 'info',text,self.app)

    def _verified(self,entry):
        try:
            if (entry.path and stamp(entry.path)!=entry.stamp) or self.owner._current_sample!=self.initial_sample:
                raise ValueError(E['file_changed'])
        except (ValueError,OSError) as exc:
            messagebox.showerror(E['effect_name'],str(exc),parent=self.window)
            return False
        if entry.path:
            self.owner._protected_presets.add(entry.path)
        return True

    def apply(self):
        self.refresh()
        if not self.valid:
            return
        from ..training.plate_scene_profile import scene_record
        chosen = self.checked()
        if not all(self._verified(row) for row in chosen) or not self._review(chosen):
            return
        validate = getattr(self.owner._preview_renderer,'validate_series',None)
        try:
            if validate:
                validate(self.initial_sample)
            if self.alternate:
                from ..training.procedural_preview_snapshot import checked_snapshot
                with checked_snapshot(*self.alternate,self.sample):
                    pass
        except (ValueError,OSError,RuntimeError) as exc:
            messagebox.showerror(E['effect_name'],str(exc),parent=self.window)
            return
        presets = [dict(name=row.caption.get().strip(),effects=scene_record(row.profile),
                        counts=self._values(row)) for row in chosen]
        if self.crops:
            self.owner._commit_effects(self.owner.initial_profile,{},presets=presets,counts=self.total)
            return
        verdict = next((row.result for row in chosen if not row.result['train_qualified']),chosen[0].result)
        self.owner._commit_effects(chosen[0].profile,verdict,presets=presets,counts=self.total)

    def save(self):
        from ..training.dataset_augmentation import save_augmentation_preset
        row, = self.checked()
        if not self._review([row]):
            return
        name = row.caption.get().strip()
        if not name:
            row.title.focus_set()
            return
        path = filedialog.asksaveasfilename(parent=self.window,title=E['E07.save'],
             initialdir=str(self.owner._augmentation_preset_initial_dir()),initialfile=name+'.json',
             defaultextension='.json',filetypes=(('JSON','*.json'),),confirmoverwrite=True)
        if not path:
            return
        try:
            path=Path(path).resolve()
            if any(item.path and (item.path==path or
                   path.exists() and item.path.exists() and path.samefile(item.path)) for item in self.rows.values()):
                raise ValueError('Oryginalny profil pozostanie bez zmian.')
            save_augmentation_preset(row.profile,name,target=self.owner.target,destination=path)
            self.files.add(path)
            status(self.info,'accepted','Profil zapisany',self.app)
        except (OSError,ValueError) as exc:
            messagebox.showerror(E['E07.save'],str(exc),parent=self.window)

    def edit(self):
        entry, = self.checked()
        if self._verified(entry) and self._review([entry]):
            if self.crops:
                self.editing=entry
                self.owner._protected_presets.update(x.path for x in self.rows.values() if x.path)
                self.frame.grid_remove()
                self.info.grid_remove()
                for w in self.backup:w.grid()
                self.owner._effect_picker=None
                self.owner._editing_crop=self
                self.owner._current_sample=self.sample
                self.owner._augmentation_preset_path=None
                self.owner._apply_profile_to_vars(entry.profile)
                self.owner.apply_button.configure(text='Zastosuj')
                self.owner.apply_button.state(['!disabled'])
                return
            self.back()
            self.owner.effect_scope_control.propose()
            self.owner._augmentation_preset_path = None
            self.owner._apply_profile_to_vars(entry.profile)

    def finish_edit(self,profile):
        self.owner._cancel_pending_preview()
        self.owner._current_sample=self.initial_sample
        for w in self.backup:w.grid_remove()
        self.owner._editing_crop=None
        self.owner._effect_picker=self
        self.frame.grid()
        self.info.grid()
        if profile is not None:
            entry=self.editing
            entry.profile=profile
            entry.specs=list(deviation_parameters(profile,self.source_size,source_layout=self.source_layout))
            if hasattr(entry,'draft'):del entry.draft
            key=next(k for k,v in self.rows.items() if v is entry)
            if self.deviation.current==key:
                self.deviation.hide()
                self.deviation.toggle(key)
            self.requeue(key)
        self.refresh()
        self.editing.tool.focus_set()

    def back(self):
        self.owner._close_picker()
        for key,value in self.initial_fields.items():
            if self.owner._material_fields[key].get()!=value:
                self.owner._material_fields[key].set(value)
        for w in self.backup:
            w.grid()
        self.owner.refresh_material()
        self.owner.profile_bar.winfo_children()[0].focus_set()

    def gallery_entry(self):
        if self.deviation.current is not None:return self.deviation.row
        selected=self.checked()
        if len(selected)==1:return selected[0]
        if len(self.rows)==1:return next(iter(self.rows.values()))
        return None

    def open_gallery(self,entry=None):
        if self.cancel.is_set() or self.drawing is not None:return 'break'
        self.owner._hide_inspector_tooltip()
        if self.gallery and not self.gallery.closed:
            self.gallery.window.lift()
            return 'break'
        if entry is None:
            entry=self.gallery_entry()
        if entry is None:return 'break'
        focus=self.window.focus_get()
        for line in self.deviation.pool:
            if line.enabled:
                for key,control in line.inputs.items():
                    if control is focus:line.commit(key)
        from .z4_preset_gallery import PresetGallery
        self.gallery=PresetGallery(self,entry)
        return 'break'

    def close(self):
        if self.gallery:self.gallery.close()
        self.cancel.set()
        if self.drawing is not None:
            self.drawing.cancel()
        self.lease.close()
        for task in (self.poll,self.fade,*self.delayed.values()):
            if task:
                self.frame.after_cancel(task)
        if self.info.winfo_exists():
            self.info.destroy()
        if self.frame.winfo_exists():
            self.frame.destroy()
