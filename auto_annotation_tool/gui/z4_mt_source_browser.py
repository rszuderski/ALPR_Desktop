"""Native MT chooser: one read-only inventory and image viewport for both sources."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk, filedialog, font

from PIL import Image, ImageTk

from ..config import CONFIG
from . import z4_mt_source_catalog as catalog
from .z4_pz1_copy import MT_BROWSER as COPY
from .z4_pz1_composition_view import metrics
from .z4_pz1_help import decorate, status
from .z4_dialog_geometry import fit_dialog
from .zoomable_canvas import ZoomableCanvas


def open_browser(host, *, mode='xml', browse_only=False):
    old=getattr(host,'_mt_source_browser',None)
    if old is not None and not old.closed.is_set():
        if old.browse_only==browse_only:
            old.switch(mode);old.window.deiconify();old.window.lift();old.window.focus_force()
            return old.window
        old.close()
    browser=SourceBrowser(host,mode=mode,browse_only=browse_only)
    host._mt_source_browser=browser
    return browser.window


def apply_selection(host, package):
    """Apply the verified pair together; invalidate any older auto-binding job."""
    if package.kind=='xml':
        host.cvat_xml_var.set(str(package.path))
        host.cvat_images_var.set(str(package.images_dir))
        host._cvat_source_binding_generation=getattr(host,'_cvat_source_binding_generation',0)+1
        pending=getattr(host,'_cvat_source_binding_after_id',None)
        if pending:host.frame.after_cancel(pending)
        host._cvat_source_binding_after_id=None
    else:
        host.creator_ready_dataset_var.set(str(package.path))
    host._set_creator_source_mode(package.kind)
    host._refresh_step4_dataset_mode_ui()
    host._refresh_dataset_creator_cta_state()


def _read_picture(picture):
    # Keep the annotated pixel grid. EXIF transforms would also need to transform labels.
    with Image.open(picture.image) as source:
        image=source.convert('RGB')
    if picture.source_size and tuple(picture.source_size)!=image.size:
        raise ValueError('Wymiary obrazu nie odpowiadają wymiarom zapisanym w XML.')
    polygons=list(picture.polygons)
    if picture.label is not None:
        from .z4_dataset_preview import _read_yolo_label
        w,h=image.size
        for row in _read_yolo_label(picture.label):
            if len(row)>=17:
                points=tuple((row[i]*w,row[i+1]*h) for i in range(5,17,3) if row[i+2]>0)
                if len(points)==4:polygons.append(points)
            elif len(row)>=5:
                _,cx,cy,bw,bh=row[:5]
                polygons.append((((cx-bw/2)*w,(cy-bh/2)*h),((cx+bw/2)*w,(cy-bh/2)*h),
                                 ((cx+bw/2)*w,(cy+bh/2)*h),((cx-bw/2)*w,(cy+bh/2)*h)))
    return image,polygons


def _sample_indices(pictures):
    if not pictures:return []
    indices=[0]
    for role in catalog.ROLES:
        index=next((i for i,p in enumerate(pictures) if p.split==role),None)
        if index is not None and index not in indices:indices.append(index)
    for index in (len(pictures)//3,2*len(pictures)//3,len(pictures)-1):
        if index not in indices:indices.append(index)
    return indices[:4]


class SourceCanvas(ZoomableCanvas):
    """Use the shared viewport/animation, retaining fractional touchpad deltas."""
    def _on_mousewheel(self,event):
        if self.original_image is None:return 'break'
        delta=float(getattr(event,'delta',0) or 0)
        if not delta:delta={4:120,5:-120}.get(getattr(event,'num',None),0)
        if not delta:return 'break'
        self.focus_set();self._view_fitted=False
        base=self._zoom_animation_target_zoom or self.zoom_level
        target=base*self.zoom_step**max(-4,min(4,delta/120))
        self._animate_zoom_to(event.x,event.y,target,duration_ms=86)
        return 'break'


class SourceBrowser:
    def __init__(self,host,*,mode='xml',browse_only=False,roots=None):
        self.host=host;self.app=host.app;self.browse_only=browse_only
        self.closed=Event();self.results=Queue();self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mt-browser')
        self.future=None;self.generation=0;self.image_generation=0;self.busy=False
        self.packages={};self.started=set();self.finished=set();self.selected=None;self.detail=None
        self.picture_index=0;self.polygons=[];self.thumb_images=[];self.thumb_indices=[];self.overrides={}
        self.explicit=set();self.problem_indices=[];self.problem_cursor=-1
        self.initial={kind:str(getattr(host,var).get() or '') for kind,var in
                      (('xml','cvat_xml_var'),('ready','creator_ready_dataset_var'))}
        self.roots=roots or {'xml':[CONFIG.get_auto_annotations_dir('plate')],
                            'ready':[CONFIG.get_datasets_dir('plate')]}
        self.projects=None if roots is not None else CONFIG.DIR_9_PROJECTS
        active=getattr(host,'_campaign_datasets_dir',None)
        if roots is None and active:self.roots['ready'].append(Path(active))
        picker=getattr(host,'_get_plate_xml_picker_dir',None)
        if roots is None and picker:
            active_xml=picker()
            if active_xml:self.roots['xml'].insert(0,Path(active_xml))
        self.window=window=tk.Toplevel(host.frame)
        window.withdraw();window.title(COPY['title']);window.resizable(True,True)
        self.metric=metrics(window);self.pad=self.metric['pad'];self.gap=self.metric['gap']
        self.unit=self.metric['unit'];self.scale=self.metric['scale']
        window.minsize(round(900*self.scale),round(620*self.scale))
        window.protocol('WM_DELETE_WINDOW',self.close)
        window.bind('<Escape>',lambda e:(self.close(),'break')[1])
        # Child list/canvas handlers own wheel events. Unhandled gestures stop at
        # this dialog instead of reaching the application's background bind_all.
        for event in ('<MouseWheel>','<Button-4>','<Button-5>'):
            window.bind(event,lambda e:'break')
        window.bind('<Destroy>',self._destroyed,add='+')
        self.mode=tk.StringVar(window,value=mode)
        self.query=tk.StringVar(window)
        self.show_annotations=tk.BooleanVar(window,value=True)
        self.show_unavailable=tk.BooleanVar(window,value=False)
        self.location_open=False
        self._build()
        fit_dialog(window,host.frame.winfo_toplevel(),width=1280,height=760,scale=True)
        window.deiconify();window.lift();window.grab_set()
        self.query.trace_add('write',lambda *_:self._populate())
        self._poll_id=window.after(30,self._poll)
        self.switch(mode)
        self.search.focus_set()

    def _build(self):
        w=self.window;pad=self.pad;gap=self.gap
        shell=ttk.Frame(w,padding=pad);shell.grid(sticky='nsew')
        w.rowconfigure(0,weight=1);w.columnconfigure(0,weight=1)
        shell.columnconfigure(0,weight=1);shell.rowconfigure(3,weight=1)
        modes=ttk.Frame(shell);modes.grid(row=0,column=0,sticky='ew',pady=(0,gap))
        for kind in ('xml','ready'):
            ttk.Radiobutton(modes,text=COPY[kind],value=kind,variable=self.mode,
                            command=lambda k=kind:self.switch(k),style='Toolbutton',width=18).pack(side='left',padx=(0,gap))
        self.external=decorate(ttk.Button(modes,text=COPY['external'],command=self._external),'pick',self.app)
        self.external.pack(side='right')
        self.body=ttk.Frame(shell);self.body.grid(row=3,column=0,sticky='nsew')
        self.body.rowconfigure(0,weight=1);self.body.columnconfigure(0,weight=34,uniform='browser')
        self.body.columnconfigure(1,weight=66,uniform='browser')
        library=self.library=ttk.Frame(self.body);library.grid(row=0,column=0,sticky='nsew',padx=(0,pad))
        library.rowconfigure(1,weight=1);library.columnconfigure(0,weight=1)
        find=ttk.Frame(library);find.grid(row=0,column=0,columnspan=2,sticky='ew',pady=(0,gap));find.columnconfigure(1,weight=1)
        ttk.Label(find,text=COPY['filter']).grid(row=0,column=0,padx=(0,gap))
        self.search=ttk.Entry(find,textvariable=self.query,width=1)
        self.search.grid(row=0,column=1,sticky='ew')
        self.count=ttk.Label(find,anchor='e');self.count.grid(row=0,column=2,padx=(gap,0))
        self.search.bind('<Down>',lambda e:self.tree.focus_set())
        self.search.bind('<Return>',lambda e:self.tree.focus_set())
        w.bind('<Control-f>',lambda e:(self.search.focus_set(),'break')[1])
        style=ttk.Style(w);self.tree_style=f'MTBrowser{w.winfo_id()}.Treeview'
        row_font=font.nametofont('TkDefaultFont')
        style.configure(self.tree_style,rowheight=max(round(30*self.scale),row_font.metrics('linespace')+2*self.unit))
        self.tree=ttk.Treeview(library,columns=('name','images','split'),show='headings',selectmode='browse',style=self.tree_style)
        self.tree.grid(row=1,column=0,sticky='nsew')
        for key,title,width,anchor in zip(('name','images','split'),COPY['columns'],(250,72,90),('w','e','w')):
            self.tree.heading(key,text=title,anchor=anchor)
            self.tree.column(key,width=round(width*self.scale),minwidth=20,anchor=anchor,stretch=key=='name')
        bar=ttk.Scrollbar(library,orient='vertical',command=self.tree.yview)
        bar.grid(row=1,column=1,sticky='ns');self.tree.configure(yscrollcommand=bar.set)
        list_footer=ttk.Frame(library);list_footer.grid(row=2,column=0,columnspan=2,sticky='ew',pady=(self.unit,0));list_footer.columnconfigure(0,weight=1)
        self.library_status=ttk.Label(list_footer,text=COPY['scanning'],wraplength=280,justify='left')
        self.library_status.grid(row=0,column=0,sticky='w')
        self.unavailable_toggle=ttk.Checkbutton(list_footer,text=COPY['unavailable'],variable=self.show_unavailable,command=self._populate)
        self.unavailable_toggle.grid(row=1,column=0,sticky='w')
        self.tree.bind('<<TreeviewSelect>>',self._select)
        self.tree.bind('<Return>',lambda e:self.canvas.focus_set())
        self.tree.bind('<Double-Button-1>',self._double_click)
        self.tree.bind('<Configure>',self._tree_resize,add='+')
        # Fractional wheel deltas accumulate rather than being rounded away.
        self.wheel_remainder=0.
        self.tree.bind('<MouseWheel>',self._wheel)
        detail=self.detail_panel=ttk.Frame(self.body);detail.grid(row=0,column=1,sticky='nsew')
        detail.columnconfigure(0,weight=1);detail.rowconfigure(3,weight=1)
        self.name=ttk.Label(detail,text=COPY['select'],font=('Segoe UI Semibold',11),wraplength=620,justify='left')
        self.name.grid(row=0,column=0,sticky='ew')
        self.summary=ttk.Label(detail,wraplength=620,justify='left');self.summary.grid(row=1,column=0,sticky='ew',pady=(self.unit,self.unit))
        self.review_bar=ttk.Frame(detail);self.review_bar.columnconfigure(0,weight=1)
        self.review_bar.grid(row=2,column=0,columnspan=2,sticky='ew',pady=(0,gap));self.review_bar.grid_remove()
        self.problem_info=ttk.Label(self.review_bar,wraplength=400,justify='left');self.problem_info.grid(row=0,column=0,sticky='ew',padx=(0,gap))
        self.review=ttk.Button(self.review_bar,text=COPY['review'],command=self._show_problem)
        self.review.grid(row=0,column=1,sticky='ew')
        self.review_bar.columnconfigure(1,minsize=max(font.nametofont('TkDefaultFont').measure(COPY[k]) for k in ('review','review_next'))+2*pad)
        self.canvas=SourceCanvas(detail,width=1,height=1,highlightthickness=0,borderwidth=0)
        self.canvas.show_info=False;self.canvas.max_zoom=8.;self.canvas.min_zoom=.02
        self.canvas.grid(row=3,column=0,sticky='nsew')
        self.canvas.set_overlay_renderer(self._overlay)
        self.canvas.bind('<Configure>',self.canvas.refresh_view_after_resize,add='+')
        for key in ('<Home>','<r>','<R>'):self.canvas.bind(key,lambda e:self.canvas.fit_to_view())
        self.canvas.bind('<Left>',lambda e:self._step(-1));self.canvas.bind('<Right>',lambda e:self._step(1))
        self.canvas.bind('<Map>',self._theme,add='+');self.canvas.bind('<<ThemeChanged>>',self._theme,add='+')
        tools=ttk.Frame(detail);tools.grid(row=4,column=0,sticky='ew',pady=(gap,0))
        self.previous=ttk.Button(tools,text=COPY['previous'],command=lambda:self._step(-1),width=10)
        self.next=ttk.Button(tools,text=COPY['next'],command=lambda:self._step(1),width=10)
        self.previous.pack(side='left');self.next.pack(side='left',padx=(self.unit,gap))
        ttk.Button(tools,text=COPY['fit'],command=self.canvas.fit_to_view,width=8).pack(side='left')
        ttk.Button(tools,text='1:1',command=self._actual_size,width=4).pack(side='left',padx=(self.unit,gap))
        ttk.Checkbutton(tools,text=COPY['annotations'],variable=self.show_annotations,
                        command=self.canvas.refresh_overlay_only).pack(side='right')
        self.caption=ttk.Label(detail,wraplength=620,justify='left')
        self.caption.grid(row=5,column=0,sticky='ew',pady=(self.unit,self.unit))
        self.strip=ttk.Frame(detail);self.strip.grid(row=6,column=0,sticky='w')
        self.thumbs=[]
        for i in range(4):
            self.strip.columnconfigure(i,weight=0,uniform='thumbs',minsize=round(132*self.scale))
            button=ttk.Button(self.strip,text='',command=lambda i=i:self._thumb(i),compound='top')
            button.grid(row=0,column=i,sticky='ew',padx=(0,gap if i<3 else 0))
            button.grid_remove();self.thumbs.append(button)
        self.location_button=ttk.Button(detail,text=COPY['location'],command=self._toggle_location,style='Toolbutton')
        status(self.location_button,'expand',COPY['location'],self.app)
        self.location_button.grid(row=0,column=1,sticky='ne',padx=(gap,0))
        for child in detail.winfo_children():
            if child not in (self.name,self.location_button):child.grid_configure(columnspan=2)
        self.location=ttk.Frame(library);self.location.columnconfigure(1,weight=1)
        self.path_vars=[tk.StringVar(w),tk.StringVar(w),tk.StringVar(w)]
        self.path_labels=[];self.path_entries=[]
        for i,title in enumerate(('XML / dataset',COPY['images'],'Obraz')):
            label=ttk.Label(self.location,text=title);label.grid(row=i,column=0,sticky='w',padx=(0,gap),pady=self.unit)
            entry=ttk.Entry(self.location,textvariable=self.path_vars[i],state='readonly',width=1)
            entry.grid(row=i,column=1,sticky='ew',pady=self.unit)
            self.path_labels.append(label);self.path_entries.append(entry)
        self.repair=decorate(ttk.Button(self.location,text=COPY['repair'],command=self._repair),'pick',self.app)
        self.repair.grid(row=3,column=0,columnspan=2,sticky='w',pady=(self.unit,0))
        detail.bind('<Configure>',self._detail_resize,add='+')
        footer=ttk.Frame(shell);footer.grid(row=4,column=0,sticky='ew',pady=(pad,0));footer.columnconfigure(0,weight=1)
        self.notice=ttk.Label(footer,text='',wraplength=700,justify='left')
        self.notice.grid(row=0,column=0,sticky='w',padx=(0,pad))
        self.actions=ttk.Frame(footer);self.actions.grid(row=0,column=1,sticky='e')
        self.cancel=ttk.Button(self.actions,text=COPY['close' if self.browse_only else 'cancel'],command=self.close)
        self.cancel.grid(row=0,column=0,sticky='ew')
        self.choose=ttk.Button(self.actions,text=COPY['choose_xml'],command=self._choose,style='Accent.TButton')
        if not self.browse_only:self.choose.grid(row=0,column=2,sticky='ew');self.actions.columnconfigure(1,minsize=gap)
        for column in (0,2):self.actions.columnconfigure(column,uniform='actions')
        footer.bind('<Configure>',lambda e:self.notice.configure(wraplength=max(160,e.width-self.actions.winfo_reqwidth()-pad)),add='+')
        self._theme()

    def _theme(self,event=None):
        palette=self.app.palette
        self.canvas.configure(bg=palette.get('preview_bg',palette.get('panel',palette['bg'])))
        if self.canvas.original_image is not None:self.canvas._update_display()

    def _detail_resize(self,event):
        width=max(100,event.width)
        self.name.configure(wraplength=max(100,width-self.location_button.winfo_reqwidth()-self.gap))
        for label in (self.summary,self.caption):label.configure(wraplength=width)
        self.problem_info.configure(wraplength=max(140,width-self.review.winfo_reqwidth()-self.gap))
        # Keep the actual image usable on short displays and larger system fonts.
        if event.height<round(480*self.scale):self.strip.grid_remove()
        else:self.strip.grid()

    def _tree_resize(self,event):
        # Do not feed requested widths back into geometry before fit_dialog fixes
        # the initial window size. Afterwards only the name column absorbs space.
        if self.window.state()!='withdrawn':
            fixed=sum(self.tree.column(k,'width') for k in ('images','split'))
            available=max(20,event.width-fixed-4)
            if self.tree.column('name','width')!=available:self.tree.column('name',width=available)
        self.library_status.configure(wraplength=max(100,event.width-4))
        self._populate()

    @staticmethod
    def _ellipsis(text,width,measure):
        if measure(text)<=width:return text
        while text and measure(text+'…')>width:text=text[:-1]
        return text+'…'

    @staticmethod
    def _image_count(package):
        if package.count is None:return '—'
        if package.available_images!=package.count:return f'{package.available_images} / {package.count}'
        return str(package.count)

    def _wheel(self,event):
        self.wheel_remainder-=float(event.delta)/120*3
        steps=int(self.wheel_remainder)
        if steps:self.tree.yview_scroll(steps,'units');self.wheel_remainder-=steps
        return 'break'

    def _double_click(self,event):
        if self.tree.identify_region(event.x,event.y)=='cell' and self.tree.identify_row(event.y)==self.selected:
            self._choose()
        return 'break'

    def switch(self,kind):
        self.wheel_remainder=0.
        self.mode.set(kind);self.selected=None;self.detail=None;self.generation+=1;self.busy=False
        self.choose.configure(text=COPY['choose_'+kind],state='disabled')
        self._clear_preview();self.name.configure(text=COPY['select']);self.summary.configure(text='')
        self.notice.configure(text='');self.path_vars[0].set('');self.path_vars[1].set('')
        self.path_vars[2].set('');self.review_bar.grid_remove()
        self._populate()
        if kind not in self.started:
            self.started.add(kind)
            Thread(target=self._scan,args=(kind,),daemon=True,name='MT package inventory').start()

    def _scan(self,kind):
        roots=list(self.roots[kind]);current=self.initial[kind]
        if current:
            path=Path(current);roots.insert(0,path.parent if kind=='xml' else path)
        try:
            if self.projects and Path(self.projects).is_dir():
                for project in Path(self.projects).iterdir():
                    if project.is_dir():roots.append(project/('2_auto_annotations' if kind=='xml' else '4_training_datasets'))
            for package in catalog.discover(roots,kind,self.closed.is_set):
                if self.closed.is_set():return
                self.results.put(('catalog',kind,catalog.inspect(package,cancelled=self.closed.is_set)))
        except Exception as exc:
            self.results.put(('scan_error',kind,str(exc)))
        finally:self.results.put(('scan_done',kind,None))

    def _populate(self):
        kind=self.mode.get();query=self.query.get().strip().casefold()
        rows=sorted((p for p in self.packages.values() if p.kind==kind and
                     (p.available or self.show_unavailable.get() or p.key in self.explicit or str(p.path)==self.initial[kind]) and
                     (not query or query in (p.name+' '+str(p.path)).casefold())),key=lambda p:(-p.stamp,p.name.casefold()))
        wanted={p.key for p in rows};children=set(self.tree.get_children())
        for key in children-wanted:self.tree.delete(key)
        measure=font.nametofont('TkDefaultFont').measure;heading=font.nametofont('TkHeadingFont').measure
        for key,title,values in (('images',COPY['columns'][1],[self._image_count(p) for p in rows]),('split',COPY['columns'][2],[COPY['split'][p.split] for p in rows])):
            required=max([heading(title),*[measure(value) for value in values]])+2*self.gap
            if self.tree.column(key,'width')!=required:self.tree.column(key,width=required)
        if self.window.state()!='withdrawn':
            available=max(round(100*self.scale),self.tree.winfo_width()-sum(self.tree.column(k,'width') for k in ('images','split'))-4)
            if self.tree.column('name','width')!=available:self.tree.column('name',width=available)
        width=max(10,self.tree.column('name','width')-2*self.unit)
        for i,p in enumerate(rows):
            name=self._ellipsis(p.name,width,measure)
            values=(name,self._image_count(p),COPY['split'][p.split])
            if p.key in children:
                if tuple(self.tree.item(p.key,'values'))!=tuple(map(str,values)):self.tree.item(p.key,values=values)
                self.tree.move(p.key,'',i)
            else:self.tree.insert('','end',iid=p.key,values=values)
        self.count.configure(text=f'{len(rows)} paczek')
        unavailable=sum(p.kind==kind and not p.available for p in self.packages.values())
        self.unavailable_toggle.configure(text=COPY['unavailable']+(f' ({unavailable})' if unavailable else ''))
        complete=kind in self.finished
        message=('' if rows else COPY['no_match' if query else 'empty']) if complete else COPY['scanning']
        self.library_status.configure(text=message)
        self.library_status.grid() if message else self.library_status.grid_remove()
        if not rows:
            if self.selected:
                self.selected=None;self.detail=None;self.generation+=1;self._clear_preview();self.choose.configure(state='disabled')
                self.name.configure(text=COPY['select']);self.summary.configure(text='')
                self.notice.configure(text='');self.path_vars[0].set('');self.path_vars[1].set('')
                self.path_vars[2].set('');self.review_bar.grid_remove()
            return
        if self.selected not in wanted:
            initial=self.initial[kind]
            key=next((p.key for p in rows if initial and p.path.resolve()==Path(initial).resolve()),rows[0].key)
            self.tree.selection_set(key);self.tree.focus(key);self.tree.see(key)
            self._select()

    def _select(self,event=None,*,force=False):
        selection=self.tree.selection()
        if not selection:return
        key=selection[0]
        if key==self.selected and not force:return
        self.selected=key;self.generation+=1;self.busy=False;self.detail=None
        self._clear_preview();self.choose.configure(state='disabled')
        package=self.packages[key];self.name.configure(text=package.name)
        self.summary.configure(text=COPY['loading']);self.notice.configure(text='')
        self.review_bar.grid_remove();self.problem_indices=[];self.problem_cursor=-1
        token=self.generation;images=self.overrides.get(key)
        if images is None and package.kind=='xml' and str(package.path)==self.initial['xml']:
            raw=str(self.host.cvat_images_var.get() or '')
            if raw:images=Path(raw)
        def work():
            detail=catalog.inspect(package,details=True,images_dir=images,cancelled=lambda:self.closed.is_set() or token!=self.generation)
            thumbs=[]
            for index in _sample_indices(detail.pictures):
                if self.closed.is_set():break
                try:
                    with Image.open(detail.pictures[index].image) as original:
                        original.draft('RGB',(180,120))
                        thumb=original.convert('RGB');thumb.thumbnail((round(126*self.scale),round(52*self.scale)),Image.Resampling.LANCZOS)
                    thumbs.append((index,thumb))
                except (OSError,ValueError):thumbs.append((index,None))
            return detail,thumbs
        self._submit('details',token,work)

    def _submit(self,kind,token,work):
        if self.future:self.future.cancel()
        def run():
            if self.closed.is_set():return
            try:result=work();error=None
            except Exception as exc:result=None;error=str(exc)
            if not self.closed.is_set():self.results.put(('job',kind,(token,result,error)))
        self.future=self.executor.submit(run)

    def _poll(self):
        changed=False
        try:
            for _ in range(80):
                kind,key,payload=self.results.get_nowait()
                if kind=='catalog':
                    if payload.key not in self.overrides:self.packages[payload.key]=payload
                    changed=True
                elif kind=='scan_done':self.finished.add(key);changed=True
                elif kind=='scan_error':self.notice.configure(text=payload)
                else:
                    token,result,error=payload
                    expected=(self.generation,self.image_generation) if key=='image' else self.generation
                    if token!=expected:continue
                    if error:
                        self.busy=False;status(self.notice,'warning',error,self.app)
                        if key=='image':
                            self.caption.configure(text=error)
                            if self.detail:self.detail.selectable=False;self.detail.message=error
                        self.choose.configure(state='normal' if self.detail and self.detail.selectable else 'disabled')
                    elif key=='details':self._present(*result)
                    elif key=='image':
                        image,self.polygons=result;self.canvas.set_image_fit_to_view(image)
                        p=self.detail.pictures[self.picture_index]
                        self.caption.configure(text=f'{self.picture_index+1} / {len(self.detail.pictures)} · {image.width} × {image.height} px'+(f' · {p.split.upper()}' if p.split in catalog.ROLES else '')+
                            (' · '+COPY['review_image'] if self.picture_index in self.problem_indices else ''))
                        self.path_vars[2].set(str(p.image))
                    elif key=='validate':
                        try:apply_selection(self.host,result)
                        except Exception as exc:self.busy=False;status(self.notice,'warning',str(exc),self.app)
                        else:self.close();return
        except Empty:pass
        if changed:self._populate()
        if not self.closed.is_set():self._poll_id=self.window.after(35,self._poll)

    def _present(self,package,thumbs):
        from .app_project_history import _plural_pl
        self.detail=package;self.packages[package.key]=package
        self.name.configure(text=package.name)
        self.summary.configure(text=(COPY['xml'] if package.kind=='xml' else 'Dataset tablic · YOLO Pose')+
                               (f" · {package.count} {_plural_pl(package.count,'obraz','obrazy','obrazów')}" if package.count is not None else ' · — obrazów')+
                               (f" · {package.objects} {_plural_pl(package.objects,'oznaczona tablica','oznaczone tablice','oznaczonych tablic')}" if package.objects is not None else '')+
                               ' · Podział: '+COPY['split'][package.split])
        if any(package.counts.values()):self.summary.configure(text=self.summary.cget('text')+' · '+' / '.join(f'{r.upper()} {package.counts.get(r,0)}' for r in catalog.ROLES))
        self.problem_indices=[i for i,p in enumerate(package.pictures) if any(issue['name']==p.name for issue in package.issues)]
        self.problem_cursor=-1;self.review.configure(text=COPY['review'])
        if package.issues:
            status(self.problem_info,'warning',package.message,self.app);self.review_bar.grid()
            self.review.configure(state='normal' if self.problem_indices else 'disabled');self.notice.grid_remove()
        else:
            self.review_bar.grid_remove();self.notice.grid()
            status(self.notice,'info' if package.selectable else 'warning',package.message or COPY['gesture'],self.app)
        self.path_vars[0].set(str(package.path));self.path_vars[1].set(str(package.images_dir or ''))
        self.path_labels[0].configure(text='XML' if package.kind=='xml' else 'Dataset')
        for widget in (self.path_labels[1],self.path_entries[1],self.repair):
            if package.kind=='xml':widget.grid()
            else:widget.grid_remove()
        if package.kind=='xml' and package.message.startswith('Brakuje') and not self.location_open:self._toggle_location()
        self.choose.configure(state='normal' if package.selectable else 'disabled')
        self.thumb_images=[];self.thumb_indices=[]
        for i,(index,thumb) in enumerate(thumbs):
            photo=ImageTk.PhotoImage(thumb,master=self.window) if thumb else None
            self.thumb_images.append(photo);self.thumb_indices.append(index)
            item=package.pictures[index]
            self.thumbs[i].configure(image=photo or '',text=f'{index+1}'+(f' · {item.split.upper()}' if item.split in catalog.ROLES else ''))
            self.thumbs[i].grid()
        if package.pictures:self._show_image(0)
        else:self.caption.configure(text=COPY['no_preview'])
        self._populate()

    def _clear_preview(self):
        self.image_generation+=1;self.polygons=[];self.canvas.clear_image()
        self.path_vars[2].set('')
        self.canvas._cancel_final_quality_display()
        self.thumb_images=[];self.thumb_indices=[]
        for button in self.thumbs:button.configure(image='');button.grid_remove()
        self.previous.configure(state='disabled');self.next.configure(state='disabled');self.caption.configure(text='')

    def _show_image(self,index):
        if not self.detail or not self.detail.pictures:return
        self.picture_index=max(0,min(index,len(self.detail.pictures)-1));self.image_generation+=1
        self.polygons=[];self.canvas.clear_image();self.caption.configure(text=COPY['loading'])
        self.previous.configure(state='normal' if self.picture_index>0 else 'disabled')
        self.next.configure(state='normal' if self.picture_index<len(self.detail.pictures)-1 else 'disabled')
        for button,i in zip(self.thumbs,self.thumb_indices):button.state(['pressed' if i==self.picture_index else '!pressed'])
        picture=self.detail.pictures[self.picture_index]
        self._submit('image',(self.generation,self.image_generation),lambda:_read_picture(picture))

    def _step(self,delta):
        if not self.busy:self._show_image(self.picture_index+delta)

    def _thumb(self,index):
        if not self.busy and index<len(self.thumb_indices):self._show_image(self.thumb_indices[index])

    def _show_problem(self):
        if not self.problem_indices or self.busy:return
        self.problem_cursor=(self.problem_cursor+1)%len(self.problem_indices)
        self.review.configure(text=COPY['review_next'] if len(self.problem_indices)>1 else COPY['review'])
        self.show_annotations.set(True);self._show_image(self.problem_indices[self.problem_cursor])

    def _overlay(self,canvas):
        if not self.show_annotations.get():return
        color=self.app.palette.get('accent',self.app.palette['fg'])
        for polygon in self.polygons:
            points=[canvas.image_to_canvas_coords(x,y) for x,y in polygon]
            coords=[c for p in points+[points[0]] for c in p]
            canvas.create_line(*coords,fill=color,width=2,tags='preview_overlay')
            for index,(x,y) in enumerate(points,1):
                canvas.create_oval(x-3,y-3,x+3,y+3,outline=color,width=2,tags='preview_overlay')
                if self.picture_index in self.problem_indices:
                    canvas.create_text(x+7,y-7,text=str(index),anchor='sw',fill=color,font=('Segoe UI Semibold',10),tags='preview_overlay')

    def _actual_size(self):
        if self.canvas.original_image is not None:
            self.canvas._view_fitted=False
            self.canvas._animate_zoom_to(self.canvas.winfo_width()/2,self.canvas.winfo_height()/2,1.)

    def _toggle_location(self):
        self.location_open=not self.location_open
        status(self.location_button,'collapse' if self.location_open else 'expand',COPY['location'],self.app)
        if self.location_open:
            self.location.grid(row=3,column=0,columnspan=2,sticky='ew',pady=(self.gap,0))
        else:self.location.grid_remove()

    def _external(self):
        kind=self.mode.get()
        path=(filedialog.askopenfilename(parent=self.window,title=COPY['xml'],filetypes=[('XML','*.xml')]) if kind=='xml'
              else filedialog.askdirectory(parent=self.window,title=COPY['ready']))
        if not path:return
        path=Path(path);name=path.parent.name if kind=='xml' and path.name.lower()=='annotations.xml' else path.name
        p=catalog.Package(kind,path,name,stamp=path.stat().st_mtime)
        self.packages[p.key]=p;self.explicit.add(p.key);self.initial[kind]=str(path);self.query.set('');self._populate()
        self.tree.selection_set(p.key);self.tree.see(p.key);self._select(force=True)

    def _repair(self):
        if not self.detail or self.detail.kind!='xml':return
        path=filedialog.askdirectory(parent=self.window,title=COPY['images'],initialdir=str(self.detail.images_dir or self.detail.path.parent))
        if path:self.overrides[self.selected]=Path(path);self._select(force=True)

    def _choose(self):
        if self.browse_only or self.busy or not self.detail or not self.detail.selectable:return
        self.busy=True;self.choose.configure(state='disabled');self.notice.configure(text=COPY['checking'])
        package=self.detail
        self._submit('validate',self.generation,lambda:catalog.validate(package))

    def _destroyed(self,event):
        if event.widget is self.window:self.close(destroy=False)

    def close(self,*,destroy=True):
        if self.closed.is_set():return
        self.closed.set();self.generation+=1
        if getattr(self,'_poll_id',None):self.window.after_cancel(self._poll_id)
        self.canvas.clear_image();self.canvas._cancel_final_quality_display()
        self.executor.shutdown(wait=False,cancel_futures=True)
        try:
            if self.window.grab_current() is self.window:self.window.grab_release()
        except tk.TclError:pass
        self.detail=None;self.packages.clear();self.thumb_images=[]
        if getattr(self.host,'_mt_source_browser',None) is self:self.host._mt_source_browser=None
        if destroy:self.window.destroy()
