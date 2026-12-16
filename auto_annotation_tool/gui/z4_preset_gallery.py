"""Read-only samples from the picker's existing renderer and range sampler."""
from copy import deepcopy
import queue
import random
import threading
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from ..desktop_device import submit_preview
from . import z4_effects_ui as ui
from .z4_dialog_geometry import fit_dialog
from .z4_preset_preview import fit
from .z4_pz1_copy import EFFECTS as E


def render_variants(render, path, profile, seeds, cancel, results, revision):
    """No Tk objects in this worker; deliver each real sample as it completes."""
    options={'procedural_cancel':cancel} if getattr(render,'supports_cancellation',False) else {}
    try:
        for index,seed in enumerate(seeds):
            if cancel.is_set():
                break
            try:
                ok,message,payload=render(path,profile,sample_seed=seed,max_pixels=650_000,**options)
                keep={'augmented_rgb','train_qualified','sample_profile','full_output_size','full_raster_size',
                      'source','sampling','procedural_quality','procedural_base_quality','geometry_failure'}
                result={key:value for key,value in payload.items() if key in keep}
                result.update(ok=ok,message=message,seed=seed)
            except Exception as exc:
                result=dict(ok=False,message=str(exc),seed=seed)
            if not cancel.is_set():
                results.put((revision,index,result))
    finally:
        results.put((revision,None,None))


class PresetGallery:
    """Six independently sampled views; closing never modifies the recipe."""
    count=6

    def __init__(self,picker,entry):
        self.picker=picker
        self.ui=picker.app
        self.profile=deepcopy(entry.profile)
        self.source=picker.sample
        size=picker.source_size or (4,1)
        self.wide_source=size[0]/max(1,size[1])>=2.8
        self.closed=False
        self.inspection=None
        self.previous_grab=picker.window.grab_current()
        self.previous_focus=picker.window.focus_get()
        self.window=win=tk.Toplevel(picker.window)
        win.withdraw()
        win.title(E['E11']+' · '+entry.caption.get())
        win.transient(picker.window)
        win.columnconfigure(0,weight=1)
        win.rowconfigure(0,weight=1)
        win.minsize(ui.px(win,680),ui.px(win,440))
        self.gap=gap=picker.gap
        self.shell=ttk.Frame(win,padding=gap)
        self.shell.grid(row=0,column=0,sticky='nsew')
        self.shell.columnconfigure(0,weight=1)
        self.shell.rowconfigure(1,weight=1)
        bar=ttk.Frame(self.shell)
        bar.grid(row=0,column=0,sticky='ew',pady=(0,gap))
        bar.columnconfigure(0,weight=1)
        title=ttk.Label(bar,text=entry.caption.get(),font=self.ui.bold,width=1,anchor='w')
        title.grid(row=0,column=0,sticky='ew',padx=(0,gap))
        ui.wrap(title)
        self.shuffle=ui.button(bar,self.ui,E['E10'],self.reroll)
        self.shuffle.grid(row=0,column=1,sticky='ew',padx=(0,gap))
        self.done=ui.button(bar,self.ui,'Zamknij',self.close)
        self.done.grid(row=0,column=2,sticky='ew')
        bar.columnconfigure(1,uniform='actions')
        bar.columnconfigure(2,uniform='actions')
        self.grid=ttk.Frame(self.shell)
        self.grid.grid(row=1,column=0,sticky='nsew')
        self.grid.bind('<Configure>',self._preview_resized)
        self.preview_cells=[]
        self.preview_labels=[]
        self.preview_values=[]
        self._preview_titles=tuple(f"{E['effect_preview']} {i+1}" for i in range(self.count))
        self._preview_sources=[None]*self.count
        self._preview_payloads=[{} for _ in range(self.count)]
        self.photos=[None]*self.count
        self.sizes=[None]*self.count
        for i in range(self.count):
            cell=ttk.Frame(self.grid,padding=gap//2)
            cell.columnconfigure(0,weight=1)
            cell.rowconfigure(0,weight=1)
            image=tk.Label(cell,bd=0,highlightthickness=1,highlightbackground=self.ui.palette['muted'],
                           bg=self.ui.palette['bg'],fg=self.ui.palette['fg'],width=1,height=1,
                           text=E['preview_wait'],cursor='hand2',takefocus=True)
            image.grid(row=0,column=0,sticky='nsew')
            for event in ('<Button-1>','<Return>','<KP_Enter>','<space>'):
                image.bind(event,lambda _,index=i:self.inspect(index))
            text=ttk.Label(cell,width=1,anchor='w',padding=0)
            text.grid(row=1,column=0,sticky='ew',pady=(gap//2,0))
            ui.wrap(text)
            self.preview_cells.append(cell)
            self.preview_labels.append(image)
            self.preview_values.append(text)
        self.rng=random.Random(self.profile.seed)
        self.results=queue.Queue()
        self.cancel=threading.Event()
        self.revision=0
        self.busy=False
        self.pending=None
        self.poll=self.resize_job=None
        self.columns=None
        win.bind('<Escape>',self.close)
        win.protocol('WM_DELETE_WINDOW',self.close)
        win.bind('<Destroy>',self._destroyed)
        fit_dialog(win,picker.window,width=1100,height=610 if self.wide_source else 690,scale=True)
        win.deiconify()
        win.grab_set()
        self.shuffle.focus_set()
        self.reroll()

    def reroll(self):
        if self.closed:return
        self.revision+=1
        self.cancel.set()
        self.seeds=tuple(self.rng.sample(range(1,2_147_483_647),self.count))
        self.pending=(self.revision,self.seeds)
        self._preview_sources=[None]*self.count
        self._preview_payloads=[{} for _ in range(self.count)]
        self.photos=[None]*self.count
        self.sizes=[None]*self.count
        for label,text in zip(self.preview_labels,self.preview_values):
            label.configure(image='',text=E['preview_wait'])
            text.configure(text='')
        self._start()

    def _start(self):
        if self.closed or self.busy or self.pending is None:return
        revision,seeds=self.pending
        self.pending=None
        self.busy=True
        self.cancel=threading.Event()
        args=(self.picker.renderer,self.source,self.profile,seeds,self.cancel,self.results,revision)
        reason=submit_preview(self.picker.owner,lambda:render_variants(*args),name='z4-preset-gallery')
        if reason:
            for i,seed in enumerate(seeds):
                self.results.put((revision,i,dict(ok=False,message=reason,seed=seed)))
            self.results.put((revision,None,None))
        if self.poll is None:self.poll=self.window.after(25,self._poll)

    def _poll(self):
        self.poll=None
        if self.closed:return
        while not self.results.empty():
            revision,index,payload=self.results.get_nowait()
            if index is None:
                self.busy=False
                self._start()
            elif revision==self.revision:
                self._preview_payloads[index]=payload
                raster=payload.get('augmented_rgb')
                self._preview_sources[index]=Image.fromarray(raster) if payload['ok'] and raster is not None else None
                verdict=ui.verdict_text(payload['procedural_quality'],payload.get('train_qualified')) if payload.get('procedural_quality') else ''
                self.preview_values[index].configure(text=f"{index+1} · {E['seed'].format(n=payload['seed'])}"+(' · '+verdict if verdict else ''))
                self.preview_labels[index].configure(text='' if self._preview_sources[index] else payload.get('message') or E['preset_bad_file'])
        self._preview_resized()
        if self.busy and self.poll is None:self.poll=self.window.after(30,self._poll)

    def _preview_resized(self,event=None):
        if self.closed or self.inspection:return
        if self.resize_job is None:self.resize_job=self.window.after(40,self._paint)

    def _paint(self):
        self.resize_job=None
        if self.closed or self.inspection:return
        columns=3 if not self.wide_source and self.grid.winfo_width()>=ui.px(self.grid,940) else 2
        if columns!=self.columns:
            for i in range(3):
                self.grid.columnconfigure(i,weight=1 if i<columns else 0,uniform='gallery' if i<columns else '')
                rows=(self.count+columns-1)//columns
                self.grid.rowconfigure(i,weight=1 if i<rows else 0,uniform='gallery' if i<rows else '')
            for i,cell in enumerate(self.preview_cells):cell.grid(row=i//columns,column=i%columns,sticky='nsew')
            self.columns=columns
            self._preview_resized()
        for i,(label,image) in enumerate(zip(self.preview_labels,self._preview_sources)):
            if image is None:continue
            size=fit(image.size,(max(1,label.winfo_width()-4),max(1,label.winfo_height()-4)))
            if size==self.sizes[i]:continue
            self.photos[i]=ImageTk.PhotoImage(image.resize(size,Image.Resampling.LANCZOS),master=self.window)
            label.configure(image=self.photos[i],text='')
            self.sizes[i]=size

    def inspect(self,index):
        if self.inspection or self._preview_sources[index] is None:return 'break'
        from .z4_sample_inspection import SampleView
        self.inspection=SampleView(self,index)
        return 'break'

    def _destroyed(self,event):
        if event.widget is self.window:self.close(destroy=False)

    def close(self,event=None,*,destroy=True):
        if self.closed:return 'break'
        if self.inspection and event is not None:
            self.inspection.close()
            return 'break'
        if self.inspection and destroy:self.inspection.close()
        self.inspection=None
        self.closed=True
        self.cancel.set()
        self.pending=None
        for job in (self.poll,self.resize_job):
            if job is not None:self.window.after_cancel(job)
        self.photos=[]
        self._preview_sources=[]
        self._preview_payloads=[]
        if destroy:self.window.destroy()
        for control,action in ((self.previous_grab,'grab_set'),(self.previous_focus,'focus_set')):
            if control is not None and control.winfo_exists():getattr(control,action)()
        if self.picker.gallery is self:self.picker.gallery=None
        return 'break'
