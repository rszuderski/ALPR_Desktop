"""Compact procedural source panel in Z4; existing effects and result viewer."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import math
import queue
import random
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import ttk,filedialog,messagebox

import cv2
from PIL import Image,ImageTk

from ..synthetic_plates.grammar import CATEGORIES,NAMES,generate_number,validate,catalog,plan_numbers
from ..synthetic_plates.render import render_clean,with_effects,qualify,render_quality
from ..synthetic_plates.profiles import DEFAULT_GEOMETRY,geometry_catalog,geometry_spec,combinations
from ..synthetic_plates.batch import generate_batch,compose_train,train_histogram,read,verify_dataset,_write_sample
from ..training.dataset_augmentation import AugmentationProfile,augmentation_profile_from_mapping,load_augmentation_preset
from ..workflow_context import resolve_work_context,require_same_context
from ..icons import IconManager
from .plate_generator_preview import VIEWS,hq_quality,prepare_view,short_device,screen_transform


class PlateGeneratorWindow(tk.Toplevel):
    def __init__(self,host):
        super().__init__(host.frame.winfo_toplevel())
        self.host=host;self.app=host.app;self.context=resolve_work_context(host)
        self.title("Generator tablic — materiał syntetyczny MZ")
        self.geometry("1320x780");self.minsize(1200,650)
        self.palette=getattr(self.app,"palette",{})
        self.configure(background=self.palette.get("bg","#f1f3ef"))
        self.base=Path(host._get_datasets_base_dir())
        self.messages=queue.Queue();self.cancel_event=threading.Event()
        self.busy=False;self.closed=False;self.serial=0;self.sample=None;self.clean=None;self.batch=None
        self.hq_clean=None;self.hq_effect=None;self.effect_warning='';self.hq_warning='';self.preview_error='';self.return_to_vector=False
        self.profile=AugmentationProfile(task_target="char").normalized()
        self.zoom=0.;self.pan=(0,0);self.sample_index=0;self.preview_cache={}
        self.preview_running=False;self.preview_pending=None
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='plate-render')
        self.view_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='plate-viewport')
        self.render_backend=None;self.view_backend=None
        self.view_running=False;self.view_pending=None;self.view_serial=0
        self.view_metrics={};self.backend_label=''
        self.restored_config=None
        self.resume_parent=None
        self.variables={};self.icons=[]
        self.name=tk.StringVar(value="Tablice_PL")
        self.seed=tk.StringVar(value="20261210")
        self.mode=tk.StringVar(value="Losowy")
        self.target=tk.StringVar();self.clean_percent=tk.IntVar(value=50);self.variants=tk.IntVar(value=1)
        self.supersampling=tk.StringVar(value="4×")
        self.downsample_method="area"
        self.preview_style=tk.StringVar(value="Wzorzec wektorowy")
        self.device=tk.StringVar(value='Automatycznie')
        self.category=tk.StringVar(value=NAMES["ordinary"]);self.manual=tk.StringVar()
        self.geometry_name=tk.StringVar(value=geometry_spec()['name'])
        self.show_effect=tk.BooleanVar(value=False);self.show_boxes=tk.BooleanVar(value=True)
        self.show_plate=tk.BooleanVar(value=True);self.show_text=tk.BooleanVar(value=True)
        self.status=tk.StringVar(value="Wybierz liczbę tablic. Podgląd nie zapisuje materiału treningowego.")
        self.info=tk.StringVar(value='\n');self.plan=tk.StringVar()
        self._build()
        self.app._apply_theme_to_widget_tree(self)
        self.bind("<Tab>",self._tab)
        self.protocol("WM_DELETE_WINDOW",self._close)
        self._drain_job=self.after(60,self._drain)
        self.after_idle(self.preview)

    def _button(self,parent,text,command,icon=None):
        button=ttk.Button(parent,text=text,command=command)
        if icon:
            im=IconManager.get_image(icon,size=(20,20),master=self,color=self.palette.get("fg","#24352a"))
            if im:self.icons.append(im);button.configure(image=im,compound="left")
        return button

    def _build(self):
        top=ttk.Frame(self,padding=(12,8));top.pack(fill="x")
        ttk.Label(top,text="Polskie tablice · 5 geometrii · profil 10.12.2026",font=("Segoe UI",12,"bold")).pack(side="left")
        self._button(top,"Otwórz partię…",self.open_batch,"folder-open").pack(side="right")
        self._button(top,"Wzorce i ograniczenia",self.details).pack(side="right",padx=6)
        panes=ttk.Panedwindow(self,orient="horizontal");panes.pack(fill="both",expand=True,padx=12)
        self.panes=panes
        left=ttk.Frame(panes,width=1);left.pack_propagate(False)
        right=ttk.Frame(panes,width=490);panes.add(left,weight=1);panes.add(right,weight=0)
        panes.bind("<Configure>",lambda e:panes.sashpos(0,max(620,e.width-500)))
        source_bar=ttk.Frame(left);source_bar.pack(fill='x',pady=(0,5))
        geometry=ttk.Combobox(source_bar,textvariable=self.geometry_name,
            values=[s['name'] for s in geometry_catalog()['geometries'].values()],state='readonly',width=36)
        geometry.pack(side='left');geometry.bind('<<ComboboxSelected>>',self._geometry_changed)
        category=ttk.Combobox(source_bar,textvariable=self.category,values=list(NAMES.values()),state="readonly",width=15)
        category.pack(side="left");category.bind("<<ComboboxSelected>>",lambda e:self.preview())
        self.category_combo=category
        device=ttk.Combobox(source_bar,textvariable=self.device,values=['Automatycznie','GPU','CPU'],state='readonly',width=15)
        device.pack(side='right');device.bind('<<ComboboxSelected>>',lambda e:self.preview())
        toolbar=ttk.Frame(left);toolbar.pack(fill="x",pady=(0,6))
        self._button(toolbar,"Losuj",self.next_preview,"refresh-cw").pack(side="left",padx=3)
        ttk.Checkbutton(toolbar,text="Efekt",variable=self.show_effect,command=self._effect_view_changed).pack(side="left")
        ttk.Checkbutton(toolbar,text="AT",variable=self.show_plate,command=self.draw).pack(side="left")
        ttk.Checkbutton(toolbar,text="AZ",variable=self.show_boxes,command=self.draw).pack(side="left")
        ttk.Checkbutton(toolbar,text="GT",variable=self.show_text,command=self.draw).pack(side="left")
        self._button(toolbar,"Dopasuj",lambda:self.set_zoom(0),'maximize').pack(side="right")
        zoom=ttk.Menubutton(toolbar,text='1:1 / %',width=9);zoom.pack(side='right',padx=2)
        menu=tk.Menu(zoom,tearoff=False)
        for factor in (1,2,4,8):menu.add_command(label=f'{factor*100}%'+(' (1:1)' if factor==1 else ''),command=lambda v=factor:self.set_zoom(v))
        menu.add_separator();menu.add_command(label='Przywróć zalecany widok',command=self.recommended_view)
        zoom.configure(menu=menu);self.zoom_menu=menu
        self.canvas=tk.Canvas(left,background=self.palette.get("canvas_bg","#222723"),highlightthickness=0)
        self.canvas.pack(fill="both",expand=True)
        self.canvas.bind("<Configure>",lambda e:self.draw())
        self.canvas.bind("<MouseWheel>",self.wheel)
        self.canvas.bind("<ButtonPress-1>",lambda e:setattr(self,"drag",(e.x,e.y,self.pan)))
        self.canvas.bind("<B1-Motion>",self.drag_image)
        ttk.Label(left,textvariable=self.info).pack(fill="x",pady=4)
        manual=ttk.Frame(left);manual.pack(fill="x",pady=4)
        ttk.Label(manual,text="Numer do podglądu:").pack(side="left")
        ttk.Entry(manual,textvariable=self.manual,width=18).pack(side="left",padx=6)
        self._button(manual,"Pokaż",self.preview).pack(side="left")
        style=ttk.Combobox(manual,textvariable=self.preview_style,values=list(VIEWS),state="readonly",width=21)
        style.pack(side="right");style.bind("<<ComboboxSelected>>",self._view_mode_changed)
        ttk.Label(left,text="Tab: czysty obraz / efekt · kółko: powiększenie · przeciąganie: przesunięcie.",wraplength=600).pack(anchor="w",pady=(2,6))

        # Scroll only the compact settings, preserving the whole preview surface.
        scroll=tk.Canvas(right,highlightthickness=0,background=self.palette.get("bg","#f1f3ef"))
        bar=ttk.Scrollbar(right,orient="vertical",command=scroll.yview);bar.pack(side="right",fill="y")
        scroll.pack(side="left",fill="both",expand=True);scroll.configure(yscrollcommand=bar.set)
        body=ttk.Frame(scroll,padding=(10,0,6,6));item=scroll.create_window(0,0,window=body,anchor="nw")
        body.bind("<Configure>",lambda e:scroll.configure(scrollregion=scroll.bbox("all")))
        scroll.bind("<Configure>",lambda e:scroll.itemconfigure(item,width=e.width))
        body.columnconfigure(1,weight=1)
        ttk.Label(body,text="Nowe tablice bazowe",font=("Segoe UI",10,"bold")).grid(row=0,column=0,columnspan=3,sticky="w",pady=(0,8))
        table_host=ttk.Frame(body);table_host.grid(row=1,column=0,columnspan=3,sticky='ew')
        self.batch_table=ttk.Treeview(table_host,columns=('geometry','category','count','prefixes'),show='headings',height=6,selectmode='browse')
        for key,title,width in [('geometry','Geometria',155),('category','Rodzaj',120),('count','Baz',46),('prefixes','Wyróżniki',100)]:
            self.batch_table.heading(key,text=title);self.batch_table.column(key,width=width,minwidth=width,stretch=key=='geometry',anchor='w' if key!='count' else 'center')
        self.batch_table.pack(side='left',fill='both',expand=True)
        table_scroll=ttk.Scrollbar(table_host,orient='vertical',command=self.batch_table.yview);table_scroll.pack(side='right',fill='y')
        self.batch_table.configure(yscrollcommand=table_scroll.set)
        for g,c in combinations():
            count=tk.IntVar(value=5 if g==DEFAULT_GEOMETRY else 0);prefix=tk.StringVar();self.variables[g,c]=(count,prefix)
            self.batch_table.insert('', 'end',iid=g+'/'+c,values=(geometry_spec(g)['short_name'],NAMES[c],count.get(),''))
            count.trace_add('write',lambda *a:self.update_plan());prefix.trace_add('write',lambda *a:self.update_plan())
        self.batch_table.bind('<Double-1>',self._edit_batch_cell)
        self.batch_table.bind('<<TreeviewSelect>>',self._preview_selected_row)
        ttk.Label(body,text="Dwuklik: zmień liczbę baz lub wyróżniki. Puste wyróżniki = podstawowe serie.",wraplength=425).grid(row=5,column=0,columnspan=3,sticky="w",pady=(2,10))
        fields=[("Nazwa zbioru",self.name),("Seed",self.seed),("Cele klas, np. B:20 I:2",self.target)]
        for row,(label,var) in enumerate(fields,6):
            ttk.Label(body,text=label).grid(row=row,column=0,sticky="w",pady=3)
            ttk.Entry(body,textvariable=var,width=20).grid(row=row,column=1,columnspan=2,sticky="ew",pady=3)
        ttk.Label(body,text="Dobór numerów").grid(row=9,column=0,sticky="w",pady=4)
        ttk.Combobox(body,textvariable=self.mode,values=["Losowy","Zrównoważony","Ukierunkowany"],state="readonly",width=18).grid(row=9,column=1,columnspan=2,sticky="w")
        ttk.Label(body,text="Efekty",font=("Segoe UI",10,"bold")).grid(row=10,column=0,columnspan=3,sticky="w",pady=(14,4))
        self._button(body,"Edytuj istniejące efekty…",self.edit_effects,"sliders-horizontal").grid(row=11,column=0,columnspan=2,sticky="w")
        self._button(body,"Preset…",self.load_preset).grid(row=11,column=2,sticky="e")
        ttk.Label(body,text="Czyste tablice [%]").grid(row=12,column=0,sticky="w",pady=5)
        ttk.Spinbox(body,from_=0,to=100,width=6,textvariable=self.clean_percent,command=self.update_plan).grid(row=12,column=1,sticky="w")
        ttk.Label(body,text="Warianty pozostałych").grid(row=13,column=0,sticky="w",pady=5)
        ttk.Spinbox(body,from_=1,to=20,width=6,textvariable=self.variants,command=self.update_plan).grid(row=13,column=1,sticky="w")
        quality_row=ttk.Frame(body)
        quality_row.grid(row=14,column=0,columnspan=3,sticky="ew",pady=(8,0))
        ttk.Label(quality_row,text="Jakość").pack(side="left")
        quality=ttk.Combobox(quality_row,textvariable=self.supersampling,values=["1×","2×","4×","8×"],
                            state="readonly",width=4)
        quality.pack(side="left",padx=8)
        quality.bind("<<ComboboxSelected>>",lambda e:self.preview())
        self.quality_info=ttk.Label(quality_row,text="1024×256 → 256×64 px")
        self.quality_info.pack(side="left")
        ttk.Label(body,textvariable=self.plan,wraplength=340,justify="left").grid(row=15,column=0,columnspan=3,sticky="ew",pady=(12,8))
        self.generate_button=self._button(body,"Generuj / wznów partię",self.generate,"plus")
        self.generate_button.grid(row=16,column=0,columnspan=3,sticky="ew",pady=4)
        self.progress=ttk.Progressbar(body,mode="determinate");self.progress.grid(row=17,column=0,columnspan=3,sticky="ew",pady=4)
        self.partial=tk.BooleanVar(value=False)
        ttk.Checkbutton(body,text="Przy anulowaniu opublikuj poprawną część",variable=self.partial).grid(row=18,column=0,columnspan=3,sticky="w",pady=4)
        self.result_label=ttk.Label(body,text="Wynik: wyłącznie TRAIN.",wraplength=340)
        self.result_label.grid(row=19,column=0,columnspan=3,sticky="ew",pady=8)
        self.result_button=self._button(body,"Podgląd zapisanej partii",self.browse_result,"image")
        self.result_button.grid(row=20,column=0,columnspan=3,sticky="ew",pady=3);self.result_button.configure(state="disabled")
        self.merge_button=self._button(body,"Dołącz do rzeczywistego TRAIN…",self.merge,"plus")
        self.merge_button.grid(row=21,column=0,columnspan=3,sticky="ew",pady=3);self.merge_button.configure(state="disabled")
        self.use_button=self._button(body,"Wskaż partię jako źródło PZ1",self.use_source)
        self.use_button.grid(row=22,column=0,columnspan=3,sticky="ew",pady=3);self.use_button.configure(state="disabled")
        ttk.Label(self,textvariable=self.status,wraplength=1180,anchor="w",padding=(12,7)).pack(fill="x")
        self.update_plan()

    def update_plan(self):
        try:
            for (g,c),(count,prefix) in self.variables.items():
                self.batch_table.set(g+'/'+c,'count',count.get());self.batch_table.set(g+'/'+c,'prefixes',prefix.get())
            n=sum(v[0].get() for v in self.variables.values());clean=sum(round(v[0].get()*self.clean_percent.get()/100) for v in self.variables.values())
            total=clean+(n-clean)*self.variants.get()
            ancestor=self.base
            while not ancestor.exists():ancestor=ancestor.parent
            free=shutil.disk_usage(ancestor).free/2**30
            self.plan.set(f"Plan: {n} baz · {total} obrazów TRAIN.\nRozmiar szacunkowy: {total*.012:.1f} MB; wolne {free:.1f} GB.\nVAL i TEST pozostają bez zmian.")
        except (ValueError,tk.TclError,OSError):pass

    def _geometry_id(self):
        return next(g for g,s in geometry_catalog()['geometries'].items() if s['name']==self.geometry_name.get())

    def _geometry_changed(self,event=None):
        allowed=[NAMES[c] for c in geometry_spec(self._geometry_id())['allowed_categories']]
        self.category_combo.configure(values=allowed)
        if self.category.get() not in allowed:self.category.set(allowed[0])
        self.manual.set('');self.preview()

    def _preview_selected_row(self,event=None):
        selection=self.batch_table.selection()
        if not selection:return
        g,c=selection[0].split('/')
        self.geometry_name.set(geometry_spec(g)['name']);self.category.set(NAMES[c]);self._geometry_changed()

    def _edit_batch_cell(self,event):
        if self.busy:return
        item=self.batch_table.identify_row(event.y);column=self.batch_table.identify_column(event.x)
        if not item or column not in ('#3','#4'):return
        if getattr(self,'_table_editor',None) is not None:self._table_editor.destroy()
        bounds=self.batch_table.bbox(item,column)
        if not bounds:return
        g,c=item.split('/');var=self.variables[g,c][0 if column=='#3' else 1]
        editor=ttk.Entry(self.batch_table,width=8);editor.insert(0,str(var.get()))
        editor.place(x=bounds[0],y=bounds[1],width=bounds[2],height=bounds[3]);editor.focus_set();editor.selection_range(0,'end')
        self._table_editor=editor
        def finish(event=None,save=True):
            if not editor.winfo_exists():return
            if save:
                try:
                    value=editor.get()
                    if column=='#3':
                        value=int(value)
                        if not 0<=value<=100000:raise ValueError()
                    var.set(value)
                except ValueError:self.status.set('Liczba baz musi mieścić się w zakresie 0–100000.')
            editor.destroy();self._table_editor=None
        editor.bind('<Return>',finish);editor.bind('<FocusOut>',finish);editor.bind('<Escape>',lambda e:finish(e,False))

    def config(self):
        entries=[dict(geometry=g,category=c,count=v[0].get(),prefixes=[x.strip() for x in v[1].get().split(',') if x.strip()])
            for (g,c),v in self.variables.items() if v[0].get()]
        targets={}
        for pair in self.target.get().replace(" ",",").split(","):
            if pair:
                ch,n=pair.split(":");targets[ch]=int(n)
        mode={"Losowy":"random","Zrównoważony":"balanced","Ukierunkowany":"targeted"}[self.mode.get()]
        value=dict(entries=entries,seed=int(self.seed.get()),mode=mode,targets=targets,
            clean_percent=self.clean_percent.get(),variants=self.variants.get(),effects=asdict(self.profile),
            render_quality=render_quality({"supersampling":int(self.supersampling.get()[0]),"downsample":self.downsample_method}),
            context=asdict(self.context),backend=self._device_selection())
        if mode=="balanced":value["histogram_source"]=self.host.split_src_var.get()
        if self.restored_config:
            # Resume the saved histogram; reopening must not silently resample
            # targets from a changed real TRAIN.
            if mode=="balanced":
                value.pop("histogram_source",None)
                value["train_histogram"]=self.restored_config.get("train_histogram")
            value["environment"]=self.restored_config["environment"]
            value["context"]=self.restored_config.get("context",asdict(self.context))
            if self.restored_config.get('execution_backend'):value['execution_backend']=self.restored_config['execution_backend']
        return value

    def _device_selection(self):
        return {'Automatycznie':'auto','GPU':'gpu','CPU':'cpu'}[self.device.get()]

    def _training_active(self):
        return bool(getattr(getattr(self.host,'trainer',None),'is_training',False) or getattr(self.host,'_training_start_in_progress',False))

    def _backend(self,selection,*,view=False):
        # Called only by the owning executor. No context or Tk work per frame.
        from ..synthetic_plates.backend import create_backend
        attr='view_backend' if view else 'render_backend';current=getattr(self,attr)
        training=self._training_active()
        change_for_training=(selection=='auto' and current is not None and
            ((current.kind=='gpu' and training) or (current.kind=='cpu' and getattr(current,'reason','')=='Trwa trening — generator używa CPU.' and not training)))
        if current is None or getattr(current,'selection',None)!=selection or change_for_training:
            if current:current.close()
            current=create_backend(selection,training_active=self._training_active());current.selection=selection
            current.training_active=self._training_active;setattr(self,attr,current)
        return current

    def _view_mode_changed(self,event=None):
        self.return_to_vector=False
        if self.preview_style.get()=='Wzorzec wektorowy':self.show_effect.set(False)
        self.zoom=0.;self.pan=(0,0);self.draw()

    def recommended_view(self):
        # Presentation preference only, never touch a saved sampling recipe.
        self.preview_style.set('Wzorzec wektorowy');self._view_mode_changed()

    def _effect_view_changed(self):
        if self.show_effect.get() and self.preview_style.get()=='Wzorzec wektorowy':
            self.return_to_vector=True;self.preview_style.set('Render HQ');self.zoom=0.;self.pan=(0,0)
        elif not self.show_effect.get() and self.return_to_vector and self.preview_style.get()=='Render HQ':
            self.preview_style.set('Wzorzec wektorowy');self.return_to_vector=False;self.zoom=0.;self.pan=(0,0)
        self.draw()

    def _run(self,work,done,*,exclusive=False):
        if exclusive:
            if self.busy:return
            self.busy=True;self.cancel_event.clear();self.generate_button.configure(text="Anuluj — zachowaj postęp")
        def thread():
            try:result=work();self.messages.put(("done",done,result,exclusive))
            except Exception as exc:self.messages.put(("error",str(exc),exclusive))
        self.worker.submit(thread)

    def _drain(self):
        self._drain_job=None
        if self.closed:return
        try:
            while True:
                item=self.messages.get_nowait()
                if item[0]=="done":
                    _,callback,value,exclusive=item
                    if exclusive:self.busy=False;self.generate_button.configure(text="Generuj / wznów partię")
                    try:callback(value)
                    except Exception as exc:self.status.set(str(exc))
                elif item[0]=="error":
                    self.status.set(item[1])
                    if item[2]:self.busy=False;self.generate_button.configure(text="Generuj / wznów partię")
                elif item[0]=="progress":
                    v=item[1];self.progress.configure(maximum=max(1,v["total"]),value=v["completed"])
                    self.status.set(f"Zapisano/rozliczono: {v['completed']}. {NAMES[v['category']]} · "+("przyjęto" if v["status"]=="accepted" else "odrzucono: "+v["reason"]))
                elif item[0]=='viewport':
                    _,request,image,description,metrics,error=item
                    self.view_running=False
                    if request['serial']==self.view_serial:
                        if error:self.status.set(error)
                        else:self._present_view(request,image,description,metrics)
                    pending=self.view_pending;self.view_pending=None
                    if pending:self._start_view(pending)
                elif item[0]=='preview_base':
                    _,serial,clean,hq=item
                    if serial==self.serial:
                        if hq:self.hq_clean=clean
                        else:
                            self.clean=clean
                            if clean.reference['rasterization']['supersampling']>=4:self.hq_clean=clean
                        self.draw()
                elif item[0]=='preview_effect':
                    _,serial,effect,warning=item
                    if serial==self.serial:
                        self.sample=effect;self.effect_warning=warning
                        if effect is not None and effect.reference['rasterization']['supersampling']>=4:self.hq_effect=effect
                        self.draw()
        except queue.Empty:pass
        if self._drain_job is None:self._drain_job=self.after(8 if self.view_running else 60,self._drain)

    def preview(self):
        if self.busy:return
        self.cancel_event.clear();self.view_serial+=1;self.view_pending=None
        try:
            category=next(c for c,n in NAMES.items() if n==self.category.get())
            geometry=self._geometry_id()
            seed=int(self.seed.get())+self.sample_index
            allowed=[s.strip() for s in self.variables[geometry,category][1].get().split(",") if s.strip()]
            text=self.manual.get() or generate_number(category,random.Random(seed),allowed_prefixes=allowed,geometry=geometry).text
            validate(text,category,allowed_prefixes=allowed,geometry=geometry)
        except (ValueError,tk.TclError) as exc:self.status.set(str(exc));return
        self.serial+=1;serial=self.serial;profile=self.profile
        selection=self._device_selection()
        quality=render_quality({"supersampling":int(self.supersampling.get()[0]),"downsample":self.downsample_method})
        self.clean=self.sample=self.hq_clean=self.hq_effect=None;self.effect_warning=self.hq_warning=self.preview_error=''
        self.status.set("Przygotowuję jedną tablicę i jej wariant…")
        self.draw()
        def work():
            backend=self._backend(selection)
            clean=qualify(render_clean(text,category,seed=seed,quality=quality,geometry=geometry,backend=backend))
            self.messages.put(('preview_base',serial,clean,False))
            try:effect=qualify(with_effects(clean,profile,seed,cancel=self.cancel_event,backend=backend));warning=getattr(backend,'reason','')
            except (ValueError,MemoryError) as exc:effect=None;warning=str(exc)
            self.messages.put(('preview_effect',serial,effect,warning))
            hqc,hqe=clean,effect;hq_warning=''
            if quality['supersampling']<4:
                hqc=hqe=None
                try:
                    hqc=render_clean(text,category,seed=seed,quality=hq_quality(quality),geometry=geometry,backend=backend)
                    self.messages.put(('preview_base',serial,hqc,True))
                    hqe=with_effects(hqc,profile,seed,cancel=self.cancel_event,backend=backend)
                except (ValueError,MemoryError) as exc:hqe=None;hq_warning=str(exc)
            return clean,effect,hqc,hqe,warning,hq_warning
        def done(value):
            if serial!=self.serial:return
            self.clean,self.sample,self.hq_clean,self.hq_effect,warning,self.hq_warning=value
            self.effect_warning=warning
            self.status.set(warning or "Podgląd gotowy. Referencje wynikają z geometrii znaków; wygląd wymaga oceny operatora.")
            self.draw()
        self._start_preview(work,done,serial)

    def _start_preview(self,work,done,request_serial=None):
        if self.preview_running:
            self.preview_pending=(work,done,request_serial);return
        self.preview_running=True
        def guarded():
            try:return work(),None
            except Exception as exc:return None,str(exc)
        def completed(result):
            self.preview_running=False
            value,error=result
            if request_serial is None or request_serial==self.serial:
                if error:self.preview_error=error;self.status.set(error);self.draw()
                else:done(value)
            pending=self.preview_pending;self.preview_pending=None
            if pending and not self.busy:self._start_preview(*pending)
        self._run(guarded,completed)

    def next_preview(self):
        self.manual.set("");self.sample_index+=1;self.preview()

    def draw(self):
        if self.closed:return
        self.view_serial+=1
        mode=VIEWS[self.preview_style.get()];effect=self.show_effect.get()
        if mode=='vector' and effect:
            self.return_to_vector=True;self.preview_style.set('Render HQ');mode='hq'
        sample=(self.hq_effect if effect else self.hq_clean) if mode=='hq' else self.sample if effect else self.clean
        if sample is None:
            self.view_pending=None
            self.canvas.delete('all')
            message=self.preview_error or (self.hq_warning if mode=='hq' else '') or (self.effect_warning if effect else '')
            message=message or ('Przygotowuję Render HQ z wektorów i efektów…' if mode=='hq' else 'Przygotowuję podgląd…')
            self.canvas.create_text(20,25,anchor="nw",fill="#dddddd",text=message,width=max(200,self.canvas.winfo_width()-40))
            self.info.set(self.preview_style.get()+'\n'+('Obliczanie w tle' if not (self.preview_error or self.hq_warning or self.effect_warning) else 'Podgląd niedostępny — przyczyna powyżej'))
            return
        view=prepare_view(sample,mode)
        w,h=view.dimensions;cw,ch=self.canvas.winfo_width(),self.canvas.winfo_height()
        if cw<2 or ch<2:return
        scale,(ox,oy)=screen_transform((w,h),(cw,ch),self.zoom,self.pan)
        self.last_view_scale=scale
        request=dict(serial=self.view_serial,sample=view.source,view=view,mode=mode,size=(cw,ch),origin=(ox,oy),zoom=scale,
            selection=self._device_selection(),dimensions=(w,h),effect=effect,quality=int(self.supersampling.get()[0]),
            mz_size=(self.sample if effect and self.sample is not None else self.clean).image.shape[1::-1],
            background=tuple(v//256 for v in self.winfo_rgb(self.canvas.cget('background')))[::-1])
        if self.view_running:self.view_pending=request
        else:self._start_view(request)

    def _start_view(self,request):
        self.view_running=True
        if self._drain_job is not None:self.after_cancel(self._drain_job)
        self._drain_job=self.after(8,self._drain)
        def work():
            try:
                from ..synthetic_plates.viewport import viewport
                if request['selection']=='auto' and request['mode']!='vector':
                    from ..synthetic_plates.backend import CPUBackend
                    backend=CPUBackend()  # keep the cached GL context for the next vector view
                else:backend=self._backend(request['selection'],view=True)
                start=time.perf_counter()
                image=viewport(request['sample'],request['size'],request['origin'],request['zoom'],request['view'].raster_mode,backend,request['background'])
                metrics=dict(getattr(backend,'timings',{}),total_view_ms=(time.perf_counter()-start)*1000)
                self.messages.put(('viewport',request,image,backend.description,metrics,''))
            except Exception as exc:self.messages.put(('viewport',request,None,{}, {},str(exc)))
        self.view_worker.submit(work)

    def _present_view(self,request,image,description,metrics):
        start=time.perf_counter();sample=request['sample'];cw,ch=request['size'];ox,oy=request['origin'];scale=request['zoom']
        w,h=request['dimensions'];mode=request['mode']
        self.tk_image=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),master=self.canvas)
        self.canvas.delete('all');self.canvas.create_image(0,0,anchor='nw',image=self.tk_image)
        quad,boxes=request['view'].quad,request['view'].boxes
        if self.show_boxes.get():
            for x1,y1,x2,y2 in boxes:
                self.canvas.create_rectangle(ox+x1*scale,oy+y1*scale,ox+x2*scale,oy+y2*scale,outline="#28dddd",width=1)
        if self.show_plate.get():
            q=quad;coords=[coord for x,y in q+[q[0]] for coord in (ox+(x+.5)*scale,oy+(y+.5)*scale)]
            self.canvas.create_line(*coords,fill="#f1ca48",width=2)
        if self.show_text.get():
            self.canvas.create_text(cw/2,max(18,oy-18),text=sample.reference["text"],fill="#eeeeee",font=("Segoe UI",13,"bold"))
        kind=('Render HQ · '+('efekt' if request['effect'] else 'czysty')) if mode=='hq' else "Efekt MZ" if request['effect'] else "Wzorzec wektorowy" if mode=='vector' else "Czysta baza MZ"
        raster=sample.reference.get("rasterization",{})
        rw,rh=raster.get("working_size",[w,h])
        mw,mh=request['mz_size'];production=request['quality']
        self.quality_info.configure(text=f"{mw*production}×{mh*production} → {mw}×{mh} px MZ")
        source_backend=sample.reference.get('backend',{})
        dimensions=f"{sample.reference['physical_size_mm'][0]}×{sample.reference['physical_size_mm'][1]} mm" if mode=='vector' else f'{w}×{h} px'
        if mode=='hq':
            dimensions+=' · geometria MZ'
            detail='Przed redukcją/degradacją MZ · '+('CPU+' if request['effect'] and source_backend.get('kind')=='gpu' else '')+('GPU '+short_device(source_backend) if source_backend.get('kind')=='gpu' else 'CPU')
            detail+=f" · widok {description['kind'].upper()}"
            if production<4:
                render_kind=('CPU+GPU' if request['effect'] else 'GPU') if source_backend.get('kind')=='gpu' else 'CPU'
                detail=f'HQ 4×; zapis {production}× · przed redukcją/degradacją · {render_kind} · widok '+description['kind'].upper()
        elif mode=='vector':detail='Geometria fizyczna · podgląd '+('GPU '+short_device(description) if description['kind']=='gpu' else 'CPU')
        else:detail=f"Zapis {production}× · generator "+('GPU '+short_device(source_backend) if source_backend.get('kind')=='gpu' else 'CPU')+f" · widok {description['kind'].upper()}"
        self.info.set(f"{kind} · {dimensions} · {round(scale*100)}%\n{detail}")
        metrics['tk_copy_ms']=(time.perf_counter()-start)*1000;self.view_metrics=metrics

    def set_zoom(self,value):self.zoom=value;self.pan=(0,0);self.draw()
    def wheel(self,e):
        base=self.zoom or getattr(self,'last_view_scale',1.)
        self.zoom=min(16,max(.05,base*(1.15 if e.delta>0 else 1/1.15)));self.draw()
    def drag_image(self,e):
        if hasattr(self,"drag"):
            x,y,p=self.drag;self.pan=(p[0]+e.x-x,p[1]+e.y-y);self.draw()
    def _tab(self,e):
        if isinstance(e.widget,(ttk.Entry,ttk.Spinbox,ttk.Combobox)):return
        self.show_effect.set(not self.show_effect.get());self._effect_view_changed();return "break"

    def edit_effects(self):
        if self.busy:return
        if self.clean is None:
            self.status.set('Baza tablicy jest jeszcze przygotowywana. Poczekaj na obraz przed otwarciem edytora.');return
        from .z4_augmentation_modal import ask_step4_augmentation_profile
        from ..training.procedural_preview_snapshot import sample_snapshot
        base=self.clean
        try:
            with tempfile.TemporaryDirectory(prefix="alpr-procedural-preview-") as temp:
                root=Path(temp);row=_write_sample(root,"preview",base)
                (root/"data.yaml").write_text("names: "+json.dumps(list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"))+"\n","utf-8")
                with sample_snapshot(base,root,row) as preview:
                    (root/"metadata_manifest.json").write_text(json.dumps(dict(items=[
                        dict(row,plate_layout_gt=base.reference['plate_layout_gt'],procedural_preview=preview)])),encoding="utf-8")
                    result=ask_step4_augmentation_profile(self,target="char",profile=self.profile,sample_images=[root/row["image_path"]])
        except (ValueError,OSError,MemoryError) as exc:
            self.status.set(f'Nie przygotowano edytora: {exc}');return
        if result:self.profile=result;self.preview()

    def load_preset(self):
        if self.busy:return
        path=filedialog.askopenfilename(parent=self,title="Preset istniejących efektów",filetypes=[("Preset JSON","*.json")])
        if path:
            try:self.profile=load_augmentation_preset(Path(path),target="char");self.preview()
            except Exception as exc:self.status.set(str(exc))

    def generate(self):
        if self.busy:self.cancel_event.set();self.status.set("Zatrzymuję po bieżącej próbce. Zapisany postęp pozostanie dostępny.");return
        try:
            require_same_context(self.host,self.context)
            config=self.config();name=self.name.get();partial=self.partial.get()
            # Validate the request on the worker, including histogram and finite
            # planner. Only the controls are read on Tk's thread.
        except Exception as exc:self.status.set(str(exc));return
        self.serial+=1
        selection=self._device_selection()
        def work():
            if config.get("histogram_source"):config["train_histogram"]=train_histogram(config.pop("histogram_source"))
            return generate_batch(self.resume_parent or self.base,name,config,cancel=self.cancel_event,publish_partial=partial,
                progress=lambda r:self.messages.put(("progress",r)),backend=self._backend(selection))
        self._run(work,self.generated,exclusive=True)

    def generated(self,result):
        stats=result["summary"];state=result["state"]
        self.status.set(f"{'Wstrzymano; użyj tej samej receptury, aby wznowić.' if state=='paused' else 'Partia zapisana.'} {stats['images']} obrazów, {stats['rejected']} odrzuconych.")
        if state=="paused":return
        self.batch=Path(result["path"])
        self.result_label.configure(text=f"{stats['base_plates']} baz · {stats['images']} obrazów · {sum(stats['characters'].values())} znaków.\n"+
            " / ".join(f"{NAMES[c]}: {stats['categories'].get(c,0)}" for c in CATEGORIES)+
            (f"\nNieosiągnięte cele: {stats['unmet_targets']}" if stats["unmet_targets"] else ""))
        for button in (self.result_button,self.merge_button,self.use_button):button.configure(state="normal")
        self.host._schedule_step4_dataset_summary_refresh()

    def _restore_controls(self,cfg,path):
        rows=cfg.get('entries') or [dict(geometry=DEFAULT_GEOMETRY,category=c,count=n,prefixes=cfg.get('allowed_prefixes',{}).get(c,[])) for c,n in cfg['counts'].items()]
        indexed={(r['geometry'],r['category']):r for r in rows}
        for key,(count,prefix) in self.variables.items():
            row=indexed.get(key,{})
            count.set(row.get('count',0));prefix.set(','.join(row.get('prefixes',[])))
        self.name.set(Path(path).name.lstrip('.').removesuffix('.pending').rsplit('_',1)[0])
        self.seed.set(str(cfg['seed']));self.clean_percent.set(cfg['clean_percent']);self.variants.set(cfg['variants'])
        self.supersampling.set(str(cfg.get('render_quality',{}).get('supersampling',1))+'×')
        self.downsample_method=cfg.get('render_quality',{}).get('downsample','area')
        self.device.set({'auto':'Automatycznie','gpu':'GPU','cpu':'CPU'}[cfg.get('backend','cpu')])
        self.mode.set({'random':'Losowy','balanced':'Zrównoważony','targeted':'Ukierunkowany'}[cfg['mode']])
        self.target.set(' '.join(f'{c}:{n}' for c,n in cfg.get('targets',{}).items()))
        self.profile=augmentation_profile_from_mapping(cfg['effects'],target='char')

    def open_batch(self):
        if self.busy:return
        path=filedialog.askdirectory(parent=self,title="Gotowa partia proceduralna",initialdir=str(self.base))
        if path:
            if (Path(path)/"generation_config.json").is_file() and not (Path(path)/"data.yaml").exists():
                try:
                    cfg=read(Path(path)/"generation_config.json")
                    if cfg.get("context",asdict(self.context))!=asdict(self.context):
                        raise ValueError("Ta przerwana partia należy do innego kontekstu. Otwórz jej projekt przed wznowieniem.")
                    self.restored_config=cfg
                    self.resume_parent=Path(path).resolve().parent
                    self._restore_controls(cfg,path)
                    self.status.set("Wczytano przerwaną partię. „Generuj / wznów” sprawdzi i zachowa zapisane próbki.")
                    self.preview()
                except Exception as exc:self.status.set(str(exc))
                return
            def work():
                verify_dataset(path);data=read(Path(path)/"procedural_manifest.json")
                return dict(path=path,state=data["state"],summary=data["summary"],config=data['config'])
            def done(result):
                self.restored_config=None;self.resume_parent=None
                self._restore_controls(result['config'],result['path'])
                self.generated(result)
                self.preview()
            self._run(work,done,exclusive=True)

    def use_source(self):
        if self.batch:
            require_same_context(self.host,self.context)
            self.host.split_src_var.set(str(self.batch));self.host._schedule_step4_dataset_summary_refresh()
            self.status.set("Partia wskazana w PZ1. Ma wyłącznie TRAIN; do oceny modelu dołącz ją do rzeczywistego wariantu.")

    def browse_result(self):
        if self.batch:
            from .z4_dataset_preview import open_yolo_dataset_preview
            open_yolo_dataset_preview(self.host,self.batch)

    def merge(self):
        if self.busy or not self.batch:return
        initial=self.host.split_src_var.get()
        source=filedialog.askdirectory(parent=self,title="Rzeczywisty wariant MZ z zachowanym train/val/test",initialdir=initial or str(self.base))
        if not source:return
        try:require_same_context(self.host,self.context)
        except ValueError as exc:self.status.set(str(exc));return
        from datetime import datetime
        destination=self.base/(Path(source).name+"_PL_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
        batch=self.batch
        def done(result):
            if result["state"]!="complete":self.status.set("Przygotowanie przerwane; źródła pozostały bez zmian.");return
            require_same_context(self.host,self.context)
            self.host.split_src_var.set(result["path"])
            self.host._handle_step4_dataset_success_result(dataset_path=result["path"],
                message="Dodano proceduralne tablice wyłącznie do TRAIN.",target="char",counts=result["counts"])
            self.status.set("Wariant mieszany zapisany. VAL i TEST zachowane; dostępny w natywnym podglądzie i treningu.")
        self._run(lambda:compose_train(source,batch,destination,cancel=self.cancel_event),done,exclusive=True)

    def details(self):
        messagebox.showinfo("Profil tablic PL", "Wzorce: Dz.U. 2024/1709, zmiany 2025/939 i 2026/891.\n"
            "Pięć geometrii; 13 dopuszczalnych kombinacji rodzaju i geometrii.\n"
            "Zmniejszone i motorowerowe nie mają odmiany indywidualnej.\n"
            "Własna cyfrowa reprezentacja rysunków urzędowych; bez fontu systemowego i zabezpieczeń.\n"
            "Kontury są przybliżeniem rysunków technicznych. Nie stanowią wzorca produkcji fizycznych tablic.\n"
            "Indywidualne: zamknięty słownik neutralnych treści; bez zapewnienia oceny we wszystkich językach.\n"
            "Q pozostaje klasą modelu, lecz polski profil jej nie generuje.",parent=self)

    def _close(self):
        self.destroy()

    def destroy(self):
        if self.closed:return
        self.closed=True;self.cancel_event.set();self.preview_pending=None;self.view_pending=None
        def release(attr):
            backend=getattr(self,attr)
            if backend:backend.close();setattr(self,attr,None)
        self.worker.submit(release,'render_backend');self.view_worker.submit(release,'view_backend')
        self.worker.shutdown(wait=False);self.view_worker.shutdown(wait=False);super().destroy()


def open_plate_generator(host):
    current=getattr(host,"_procedural_plate_window",None)
    if current is not None and current.winfo_exists():
        current.deiconify();current.lift();return current
    window=PlateGeneratorWindow(host);host._procedural_plate_window=window
    return window
