"""Compact procedural source panel in Z4; existing effects and result viewer."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import math
import queue
import random
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import ttk,filedialog,messagebox

import cv2
from PIL import Image,ImageTk

from ..synthetic_plates.grammar import CATEGORIES,NAMES,generate_number,validate,catalog,plan_numbers
from ..synthetic_plates.render import (render_clean,with_effects,qualify,render_quality,inspect_quality,
    quality_status_text,DEFAULT_QUALIFICATION_POLICY,GEOMETRY_POLICY,
    qualification_policy_record,qualification_policy_from_record)
from ..synthetic_plates.profiles import DEFAULT_GEOMETRY,geometry_catalog,geometry_spec,combinations
from ..synthetic_plates.batch import generate_batch,compose_train,train_histogram,read,verify_dataset
from ..training.dataset_augmentation import AugmentationProfile,augmentation_profile_from_mapping
from ..training.procedural_preview_snapshot import procedural_preview_seed
from ..workflow_context import resolve_work_context,require_same_context
from ..icons import IconManager
from ..training.plate_scene_profile import current_scene, scene_record, is_current, has_v8_effects
from .z4_plate_scene_ui import MigrationCancelled, import_recipe, import_preset
from .plate_generator_preview import (VIEWS, hq_quality, prepare_view, short_device,
                                      screen_transform, view_region, region_covers)
from .z4_effects_ui import watch_value
from .z4_pz1_copy import EFFECTS as E
from .form_scroll import FormScroll


def _sample_message(text):
    """A preview measures one raster and does not qualify an entire population."""
    return (text.replace('Kwalifikacja TRAIN: PASS (heurystyka jakości).','Próbka spełnia progi widoczności.')
                .replace('Odrzucony do TRAIN — jakość obrazu.', 'Próbka nie spełnia progów widoczności.'))


def default_plan_config(host):
    return dict(entries=[dict(geometry=g,category=c,count=5,prefixes=[])
                         for g,c in combinations() if g==DEFAULT_GEOMETRY],
        seed=20261210,mode='random',targets={},clean_percent=50,variants=1,
        effects=scene_record(current_scene()),
        render_quality=render_quality({'supersampling':4,'downsample':'area'}),
        context=asdict(resolve_work_context(host)),backend='auto',
        qualification_policy=qualification_policy_record(GEOMETRY_POLICY))


class PlateGeneratorWindow(tk.Toplevel):
    def __init__(self,host,*,plan_callback=None,initial_config=None,population_role='train',requested_images=None,
                 direct_preset=False,recipe_counts=None):
        if population_role not in ('train','val','test') or (population_role!='train' and plan_callback is None):
            raise ValueError('Populacje oceny są konfigurowane wyłącznie w planie PZ1.')
        super().__init__(host.frame.winfo_toplevel())
        self._direct_preset=direct_preset
        self._number_counts=recipe_counts
        self.number_editor=None
        if direct_preset:
            self.withdraw()
        self._plan_callback=plan_callback
        self.image_count_var=tk.StringVar(master=self,value=str(requested_images)) if requested_images is not None else None
        self.population_role=population_role
        self.host=host;self.app=host.app;self.context=resolve_work_context(host)
        self.title("Konfiguracja nowych tablic do datasetu" if self._plan_callback else "Generator tablic — materiał syntetyczny MZ")
        self.geometry("1320x780");self.minsize(1200,650)
        self.palette=getattr(self.app,"palette",{})
        self.configure(background=self.palette.get("bg","#f1f3ef"))
        self.base=Path(host._get_datasets_base_dir())
        self.messages=queue.Queue();self.cancel_event=threading.Event()
        self.busy=False;self.closed=False;self.serial=0;self.sample=None;self.clean=None;self.batch=None
        self.hq_clean=None;self.hq_effect=None;self.effect_warning='';self.hq_warning='';self.preview_error='';self.return_to_vector=False
        self.profile=current_scene()
        self.qualification_policy=GEOMETRY_POLICY
        self.zoom=0.;self.pan=(0,0);self.sample_index=0;self.preview_cache={}
        self.preview_running=False;self.preview_pending=None
        self.ready_preview=None;self._editing_effects=False
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='plate-render')
        # Both views and renders run on the same thread and GL context.
        self._render_owner = f"z4.plates.{id(self)}"
        self._claimed = False
        self._closing_backend = None
        self.render_backend=None
        self.view_running=False;self.view_pending=None;self.view_serial=0
        self._displayed_view = None
        self._raster_item = None
        self._prepared_source = self._prepared_mode = None
        self._prepared_view = None
        self.drag = None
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
        self._saved_backend = None
        self._protected_presets = set()
        self.effect_presets = []
        self.preview_preset = ''
        self.effect_counts_override = None
        self.category=tk.StringVar(value=NAMES["ordinary"]);self.manual=tk.StringVar()
        self.geometry_name=tk.StringVar(value=geometry_spec()['name'])
        self.show_effect=tk.BooleanVar(value=False);self.show_boxes=tk.BooleanVar(value=True)
        self.show_plate=tk.BooleanVar(value=recipe_counts is None);self.show_text=tk.BooleanVar(value=True)
        self.status=tk.StringVar(value="Wybierz liczbę tablic. Podgląd nie zapisuje materiału treningowego.")
        self.info=tk.StringVar(value='\n');self.plan=tk.StringVar()
        self._build()
        if self._plan_callback:
            for value in (self.clean_percent,self.variants):
                watch_value(self, value, lambda *args: self.update_plan())
        if self._plan_callback:
            self.generate_button.configure(text='Zastosuj konfigurację',command=self._accept_plan)
            for widget in (self.progress,self.partial_button,self.result_label,self.result_button,self.merge_button,self.use_button):
                widget.grid_remove()
            if initial_config:
                self._restore_controls(initial_config,None)
                if initial_config.get('mode')=='targeted':
                    # Pre-3B2B draft, preserved as a shared goal in the UI adapter.
                    self.mode.set('Zrównoważony');self.target.set('')
            self.status.set('„Zastosuj konfigurację” zapisuje ustawienia. Obrazy powstaną po wybraniu „Utwórz dataset” w PZ1.')
        self.app._apply_theme_to_widget_tree(self)
        self.bind("<Tab>",self._tab)
        self.protocol("WM_DELETE_WINDOW",self._close)
        self._drain_job=self.after(60,self._drain)
        self.after_idle(self.preview)
        from .z4_dialog_geometry import fit_dialog
        fit_dialog(self,host.frame.winfo_toplevel(),width=1320,height=780,scale=True)

    def _button(self,parent,text,command,icon=None):
        button=ttk.Button(parent,text=text,command=command)
        if icon:
            im=IconManager.get_image(icon,size=(20,20),master=self,color=self.palette.get("fg","#24352a"))
            if im:self.icons.append(im);button.configure(image=im,compound="left")
        return button

    def _build(self):
        scale=self.winfo_fpixels('1i')/96
        top=ttk.Frame(self,padding=(12,8));top.pack(fill="x")
        ttk.Label(top,text="Polskie tablice · 5 geometrii · profil 10.12.2026",font=("Segoe UI",12,"bold")).pack(side="left")
        if not self._plan_callback:self._button(top,"Otwórz partię…",self.open_batch,"folder-open").pack(side="right")
        self._button(top,"Wzorce i ograniczenia",self.details).pack(side="right",padx=6)
        panes=ttk.Panedwindow(self,orient="horizontal");panes.pack(fill="both",expand=True,padx=12)
        self.panes=panes
        left=ttk.Frame(panes,width=1);left.pack_propagate(False)
        shares=self._number_counts is not None
        right_width=round(500*scale)
        right=ttk.Frame(panes,width=right_width);panes.add(left,weight=1);panes.add(right,weight=0)
        def place_sash(event):
            if shares:
                panes.sashpos(0,round(event.width*.373))
            else:
                panes.sashpos(0,max(min(round(620*scale),round(event.width*.5)),event.width-right_width))
        panes.bind("<Configure>",place_sash)
        source_bar=ttk.Frame(left);source_bar.pack(fill='x',pady=(0,5))
        geometry=ttk.Combobox(source_bar,textvariable=self.geometry_name,
            values=[s['name'] for s in geometry_catalog()['geometries'].values()],state='readonly',width=36)
        geometry.pack(side='left');geometry.bind('<<ComboboxSelected>>',self._geometry_changed)
        category=ttk.Combobox(source_bar,textvariable=self.category,values=list(NAMES.values()),state="readonly",width=15)
        category.pack(side="left");category.bind("<<ComboboxSelected>>",lambda e:self.preview())
        if shares:
            for combo in (geometry,category):
                combo.pack_forget()
                combo.configure(width=1)
            source_bar.columnconfigure(0,weight=2)
            source_bar.columnconfigure(1,weight=1)
            geometry.grid(row=0,column=0,sticky='ew',padx=(0,round(8*scale)))
            category.grid(row=0,column=1,sticky='ew')
        self.category_combo=category
        toolbar=ttk.Frame(left);toolbar.pack(fill="x",pady=(0,6))
        self._button(toolbar,"Losuj",self.next_preview,"refresh-cw").pack(side="left",padx=3)
        self.effects_toggle=ttk.Checkbutton(toolbar,text=E['preview_effects'] if shares else "Efekt",
                                           variable=self.show_effect,command=self._effect_view_changed)
        self.effects_toggle.pack(side="left")
        if not shares:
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
        if shares:
            self.canvas.configure(width=1,height=1)
        self.canvas.pack(fill="both",expand=True)
        self.canvas.bind("<Configure>",lambda e:self.draw())
        self.canvas.bind("<MouseWheel>",self.wheel)
        self.canvas.bind("<ButtonPress-1>",lambda e:setattr(self,"drag",(e.x,e.y,self.pan)))
        self.canvas.bind("<B1-Motion>",self.drag_image)
        self.canvas.bind("<ButtonRelease-1>",self._end_drag)
        if shares:
            # Reserve the three normal lines even while waiting for a frame.
            # The viewport must not grow when the temporary status is shorter.
            slot=ttk.Frame(left)
            slot.pack(fill="x",pady=4)
            slot.columnconfigure(0,weight=1)
            info=ttk.Label(slot,textvariable=self.info,padding=0,width=1,anchor="nw")
            info.grid(row=0,column=0,sticky='nsew')
            def reserve(event):
                font=info.cget('font') or ttk.Style(info).lookup('TLabel','font') or 'TkDefaultFont'
                line=int(info.tk.call('font','metrics',font,'-linespace'))
                slot.rowconfigure(0,minsize=3*line+2)
                info.configure(wraplength=max(80,event.width-4))
            slot.bind('<Configure>',reserve)
        else:
            info=ttk.Label(left,textvariable=self.info,padding=0)
            info.pack(fill="x",pady=4)
        manual=ttk.Frame(left);manual.pack(fill="x",pady=4)
        ttk.Label(manual,text="Numer do podglądu:").pack(side="left")
        ttk.Entry(manual,textvariable=self.manual,width=18).pack(side="left",padx=6)
        self._button(manual,"Pokaż",self.preview).pack(side="left")
        style=ttk.Combobox(manual,textvariable=self.preview_style,values=list(VIEWS),state="readonly",width=21)
        style.pack(side="right");style.bind("<<ComboboxSelected>>",self._view_mode_changed)
        if shares:
            # Keep the whole view selector reachable when the split chart needs more space.
            def fit_controls(parent,break_at):
                widgets=parent.winfo_children()
                for w in widgets:
                    w.pack_forget()
                parent.columnconfigure(break_at-1,weight=1)
                def layout(event):
                    stack=event.width<sum(w.winfo_reqwidth()+round(4*scale) for w in widgets)
                    if stack==getattr(parent,'_stack',None):
                        return
                    parent._stack=stack
                    for index,w in enumerate(widgets):
                        lower=stack and index>=break_at
                        w.grid(row=int(lower),column=index-break_at if lower else index,
                               columnspan=break_at-(index-break_at) if lower and index==len(widgets)-1 else 1,
                               sticky='w' if stack or index<break_at else 'e',
                               padx=(0,round(4*scale) if index+1<len(widgets) else 0),
                               pady=(round(4*scale) if lower else 0,0))
                for index,w in enumerate(widgets):
                    w.grid(row=0,column=index,sticky='w')
                parent.bind('<Configure>',layout)
            fit_controls(toolbar,4)
            fit_controls(manual,3)
        gesture="Kółko: powiększenie · przeciąganie: przesunięcie."
        ttk.Label(left,text=gesture if shares else "Tab: bez efektów / po efektach · "+gesture.lower(),wraplength=600).pack(anchor="w",pady=(2,6))

        # Scroll only the compact settings, preserving the whole preview surface.
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        scroll = self.settings_canvas = tk.Canvas(
            right, width=1, height=1, highlightthickness=0, bd=0, background=self.palette.get("bg","#f1f3ef"))
        bar = self.settings_bar = ttk.Scrollbar(right, orient="vertical", command=scroll.yview)
        right.columnconfigure(1, minsize=bar.winfo_reqwidth())
        bar.grid(row=0, column=1, sticky="ns")
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.configure(yscrollcommand=bar.set)
        body=ttk.Frame(scroll,padding=(10,0,6,6));item=scroll.create_window(0,0,window=body,anchor="nw")
        # A short scrollregion lets Tk move the entire form into empty space.
        # Keep the gutter width stable when the thumb is unnecessary.
        def resize_settings(event):
            width, height = scroll.winfo_width(), scroll.winfo_height()
            if event.widget is scroll:
                scroll.itemconfigure(item, width=width)
            content = body.winfo_reqheight()
            # Keep overflowing content at its natural requested height. A
            # fixed, stale item height would compress the wheel on DPI changes.
            target=height if content<=height else 0
            if shares and int(scroll.itemcget(item,'height') or 0)!=target:
                scroll.itemconfigure(item,height=target)
            scroll.configure(scrollregion=(0, 0, width, max(content, height)))
            if content <= height:
                scroll.yview_moveto(0)
                bar.grid_remove()
            elif not bar.winfo_manager():
                bar.grid()
        body.bind("<Configure>", resize_settings)
        scroll.bind("<Configure>", resize_settings)
        body.columnconfigure(1,weight=1)
        if shares:
            from .z4_plate_shares import NumberRecipe
            self.number_editor=NumberRecipe(self,body,self._number_counts)
            table_scroll=self.number_editor.bar
        else:
            table_scroll=self._build_legacy_form(body,scale)
        self._build_footer(body,right,scroll,table_scroll,scale)

    def _build_legacy_form(self,body,scale):
        heading=ttk.Frame(body);heading.grid(row=0,column=0,columnspan=3,sticky='ew',pady=(0,8))
        if self.image_count_var is not None:
            self.image_count_label=ttk.Label(heading,text='Nowe obrazy',font=('Segoe UI',10,'bold'))
            self.image_count_label.pack(side='left')
            self.image_count_entry=ttk.Spinbox(heading,from_=0,to=2000000,textvariable=self.image_count_var,width=10,justify='right')
            self.image_count_entry.pack(side='right')
            watch_value(self, self.image_count_var, lambda *a: self.update_plan())
        else:ttk.Label(heading,text='Nowe tablice bazowe',font=('Segoe UI',10,'bold')).pack(anchor='w')
        table_host=ttk.Frame(body);table_host.grid(row=1,column=0,columnspan=3,sticky='ew')
        self.batch_table=ttk.Treeview(table_host,columns=('geometry','category','count','prefixes'),show='headings',height=6,selectmode='browse')
        for key,title,width in [('geometry','Geometria',155),('category','Rodzaj',120),('count','Udział' if self.image_count_var is not None else 'Baz',60),('prefixes','Wyróżniki',100)]:
            self.batch_table.heading(key,text=title);self.batch_table.column(key,width=round(width*scale),minwidth=round(width*scale),stretch=key=='geometry',anchor='w' if key!='count' else 'center')
        self.batch_table.pack(side='left',fill='both',expand=True)
        table_scroll=ttk.Scrollbar(table_host,orient='vertical',command=self.batch_table.yview);table_scroll.pack(side='right',fill='y')
        self.batch_table.configure(yscrollcommand=table_scroll.set)
        for g,c in combinations():
            count=tk.IntVar(value=5 if g==DEFAULT_GEOMETRY else 0);prefix=tk.StringVar();self.variables[g,c]=(count,prefix)
            self.batch_table.insert('', 'end',iid=g+'/'+c,values=(geometry_spec(g)['short_name'],NAMES[c],count.get(),''))
            for variable in (count, prefix):
                watch_value(self, variable, lambda *a: self.update_plan())
        self.batch_table.bind('<Double-1>',self._edit_batch_cell)
        self.batch_table.bind('<<TreeviewSelect>>',self._preview_selected_row)
        ttk.Label(body,text=('Dwuklik: proporcje rodzajów (0 = wyłączony). Liczbę baz dopasujemy do żądanych obrazów.' if self.image_count_var is not None else
            'Dwuklik: zmień liczbę baz lub wyróżniki. Puste wyróżniki = podstawowe serie.'),wraplength=425).grid(row=5,column=0,columnspan=3,sticky='w',pady=(2,10))
        fields=[("Nazwa zbioru",self.name),("Seed",self.seed),("Cele klas, np. B:20 I:2",self.target)]
        for row,(label,var) in enumerate(fields,6):
            if self._plan_callback and (var is self.name or var is self.target):continue
            ttk.Label(body,text=label).grid(row=row,column=0,sticky="w",pady=3)
            ttk.Entry(body,textvariable=var,width=20).grid(row=row,column=1,columnspan=2,sticky="ew",pady=3)
        ttk.Label(body,text="Dobór numerów").grid(row=9,column=0,sticky="w",pady=4)
        ttk.Combobox(body,textvariable=self.mode,values=["Losowy"] if self.population_role!='train' else ["Losowy","Zrównoważony"] if self._plan_callback else ["Losowy","Zrównoważony","Ukierunkowany"],state="readonly",width=18).grid(row=9,column=1,columnspan=2,sticky="w")
        if self._plan_callback:
            from .z4_effects_ui import PresetActions
            effects_row=PresetActions(body,self.app,self.create_effects,self.choose_effects)
            effects_row.grid(row=11,column=0,columnspan=3,sticky='ew',pady=(round(8*scale),0))
            self._button(body,"Kryteria jakości…",self.show_quality,"shield-check").grid(
                row=10,column=0,columnspan=3,sticky='w',pady=(round(6*scale),0))
        else:
            effects_row=ttk.Frame(body)
            ttk.Label(body,text="Efekty",font=("Segoe UI",10,"bold")).grid(row=10,column=0,columnspan=3,sticky="w",pady=(14,4))
            effects_row.grid(row=11,column=0,columnspan=2,sticky="w")
            self._button(effects_row,"Edytuj efekty…",self.edit_effects,"sliders-horizontal").pack(side="left")
            self._button(effects_row,"Kryteria jakości…",self.show_quality).pack(side="left",padx=(4,0))
            self._button(body,"Preset…",self.load_preset).grid(row=11,column=2,sticky="e")
        if self._plan_callback:
            from .z4_effects_ui import DialogStyle
            from .z4_procedural_effects import EffectScope
            self.effect_scope_control = EffectScope(body, DialogStyle(self), self.clean_percent, self.variants, compact=True)
            self.effect_scope_control.grid(row=12, column=0, columnspan=3, sticky="ew", pady=(8,0))
        else:
            ttk.Label(body,text="Udział baz bez efektów [%]").grid(row=12,column=0,sticky="w",pady=5)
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
        return table_scroll

    def _build_footer(self,body,right,scroll,table_scroll,scale):
        footer = body
        if self._plan_callback:
            footer=ttk.Frame(right,padding=(10,0,6,0))
            footer.grid(row=1,column=0,sticky='ew')
            footer.columnconfigure(0,weight=1)
        summary=ttk.Label(footer,textvariable=self.plan,wraplength=round(425*scale),justify="left")
        summary.grid(row=15,column=0,columnspan=3,sticky="ew",pady=(8,4))
        if self._plan_callback:
            from .z4_effects_ui import wrap
            summary.configure(width=1)
            wrap(summary)
        generation_actions=ttk.Frame(footer);generation_actions.grid(row=16,column=0,columnspan=3,sticky='ew',pady=4)
        self.generate_button=self._button(generation_actions,"Generuj / wznów partię",self.generate,"plus")
        self.generate_button.pack(side='left',fill='x',expand=True)
        if self._plan_callback:
            self.cancel_config_button=ttk.Button(generation_actions,text='Anuluj',command=self._close,width=12)
            self.cancel_config_button.pack(side='right',padx=(8,0))
        self.progress=ttk.Progressbar(body,mode="determinate");self.progress.grid(row=17,column=0,columnspan=3,sticky="ew",pady=4)
        self.partial=tk.BooleanVar(value=False)
        self.partial_button=ttk.Checkbutton(body,text="Przy anulowaniu opublikuj poprawną część",variable=self.partial)
        self.partial_button.grid(row=18,column=0,columnspan=3,sticky="w",pady=4)
        self.result_label=ttk.Label(body,text="Wynik: wyłącznie TRAIN." if self.population_role=='train' else
            f"Obrazy trafią wyłącznie do {self.population_role.upper()}.",wraplength=340)
        self.result_label.grid(row=19,column=0,columnspan=3,sticky="ew",pady=8)
        self.result_button=self._button(body,"Podgląd zapisanej partii",self.browse_result,"image")
        self.result_button.grid(row=20,column=0,columnspan=3,sticky="ew",pady=3);self.result_button.configure(state="disabled")
        self.merge_button=self._button(body,"Dołącz do rzeczywistego TRAIN…",self.merge,"plus")
        self.merge_button.grid(row=21,column=0,columnspan=3,sticky="ew",pady=3);self.merge_button.configure(state="disabled")
        self.use_button=self._button(body,"Wskaż partię jako źródło PZ1",self.use_source)
        self.use_button.grid(row=22,column=0,columnspan=3,sticky="ew",pady=3);self.use_button.configure(state="disabled")
        ttk.Label(self,textvariable=self.status,wraplength=1180,anchor="w",padding=(12,7)).pack(fill="x")
        form = FormScroll(right, scroll)
        if self.number_editor:
            # All variants are visible at once. Scrolling over the table moves
            # the containing form, just like scrolling over the wheel.
            self.number_editor.attach_scroll(form)
            self.update_plan()
            return
        # The table has its own native scroll area. Its scrollbar must not
        # wheel the outer form, even when the table reaches its last row.
        table_scroll.bindtags(tuple(tag for tag in table_scroll.bindtags() if tag != form.tag))
        def wheel_table(event):
            self.batch_table.event_generate("<MouseWheel>", delta=event.delta)
            return "break"
        table_scroll.bind("<MouseWheel>", wheel_table)
        self.update_plan()

    def update_plan(self):
        if self.number_editor is not None:
            if any(var.get() for var,_ in self.variables.values()):
                self.number_editor.refresh()
            return
        try:
            for (g,c),(count,prefix) in self.variables.items():
                self.batch_table.set(g+'/'+c,'count',count.get());self.batch_table.set(g+'/'+c,'prefixes',prefix.get())
            n=sum(v[0].get() for v in self.variables.values());clean=sum(round(v[0].get()*self.clean_percent.get()/100) for v in self.variables.values())
            total=clean+(n-clean)*self.variants.get()
            if self.image_count_var is not None:
                from ..training.pz1_image_count import image_count,fit_image_count
                if getattr(self,'plan_counts',None):
                    from .z4_effects_ui import plan_rows
                    from .z4_procedural_effects import totals
                    from .z4_pz1_copy import EFFECTS
                    config = self.config()
                    if self.effect_presets:
                        from ..training.pz1_effect_presets import assigned, for_role
                        rows = []
                        for role, value in self.plan_counts.items():
                            n = image_count(value)
                            part = for_role(config,role,n)
                            if n:fit_image_count(part,n)
                            rows.append((role.upper(),n,assigned(self.effect_presets,role),n))
                    else:
                        rows = plan_rows(dict(entries=config['entries'], counts=self.plan_counts),
                                         config['clean_percent'], config['variants'])
                    self.plan.set(EFFECTS['before_quality'] + '\n' + totals(rows))
                    self.generate_button.configure(state='normal')
                    return
                requested=image_count(self.image_count_var.get())
                if requested:
                    fitted=fit_image_count(self.config(),requested)
                    n=sum(row['count'] for row in fitted['entries']);total=requested
                else:
                    self.plan.set('0 nowych obrazów — metoda wyłączona. Parametry zostaną zachowane.')
                    if hasattr(self,'generate_button'):self.generate_button.configure(state='normal')
                    return
            ancestor=self.base
            while not ancestor.exists():ancestor=ancestor.parent
            free=shutil.disk_usage(ancestor).free/2**30
            role=getattr(self,'population_role','train')
            scope='VAL i TEST pozostają bez zmian.' if role=='train' else 'Równoważenie TRAIN nie zmienia tego zbioru. Wymagana jest pełna liczba poprawnych obrazów.'
            if self._plan_callback:
                self.plan.set(f"Żądane nowe obrazy: {total}\nUzgodniono {n} tablic bazowych, maks. {total} prób.\nOdrzucenia mogą obniżyć wynik. {scope}")
                if hasattr(self,'generate_button'):self.generate_button.configure(state='normal')
            else:
                self.plan.set(f"Plan: {n} baz · maks. {total} prób {role.upper()}.\nRozmiar szacunkowy: {total*.012:.1f} MB; wolne {free:.1f} GB.\n{scope}")
        except (ValueError,tk.TclError,OSError,KeyError) as exc:
            if self.image_count_var is not None:
                self.plan.set(str(exc))
                if hasattr(self,'generate_button'):self.generate_button.configure(state='disabled')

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
            clean_percent=self.clean_percent.get(),variants=self.variants.get(),effects=scene_record(self.profile),
            render_quality=render_quality({"supersampling":int(self.supersampling.get()[0]),"downsample":self.downsample_method}),
            context=asdict(self.context),backend=self._device_selection(),
            qualification_policy=qualification_policy_record(self.qualification_policy))
        if self.number_editor and self.number_editor.modified:
            from copy import deepcopy
            value['plate_shares']=deepcopy(self.number_editor.groups)
        if mode=="balanced":value["histogram_source"]=self.host.split_src_var.get()
        if self.effect_presets:
            value.update(effect_presets=self.effect_presets,clean_percent=0,variants=1)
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
        from ..desktop_device import selection
        if self._saved_backend is not None:
            return self._saved_backend
        getter = getattr(self.app, "get_global_yolo_device_choice", None)
        return selection(getter() if callable(getter) and hasattr(self.app, "global_yolo_device_var") else "auto")

    def _claim(self, selection):
        if self._closing_backend is not None:
            return False
        if self._claimed:
            return True
        begin = getattr(self.app, "try_begin_exclusive_operation", None)
        if selection == "cpu" or not callable(begin) or not hasattr(self.app, "global_yolo_device_var"):
            return True
        ok, why = begin(self._render_owner, "Efekty obrazu")
        if not ok:
            self.preview_error = why
            self.status.set(why)
            return False
        self._claimed = True
        return True

    def _release_backend(self):
        if self._closing_backend is not None:
            return
        def close():
            backend = self.render_backend
            if backend is not None:
                try:
                    backend.close()
                finally:
                    self.render_backend = None
        self._closing_backend = self.worker.submit(close)
        root = getattr(self.app, "root", None) or self.master
        def returned():
            if not self._closing_backend.done():
                root.after(15, returned)
                return
            failure = self._closing_backend.exception()
            self._closing_backend = None
            if self._claimed:
                self.app.end_exclusive_operation(self._render_owner)
                self._claimed = False
            if failure and not self.closed:
                self.status.set(str(failure))
        returned()

    def _backend(self, selection):
        from ..synthetic_plates.backend import create_backend
        current = self.render_backend
        if current is None or getattr(current, "selection", None) != selection:
            if current:
                current.close()
                self.render_backend = None
            # The central guard was acquired on Tk before scheduling this job.
            current = create_backend(selection)
            current.selection = selection
            self.render_backend = current
        return current

    def _view_mode_changed(self,event=None):
        self.return_to_vector=False
        if self.preview_style.get()=='Wzorzec wektorowy':self.show_effect.set(False)
        self.zoom=0.;self.pan=(0,0);self.draw()

    def recommended_view(self):
        # Presentation preference only, never touch a saved sampling recipe.
        self.preview_style.set('Wzorzec wektorowy');self._view_mode_changed()

    def _effect_view_changed(self):
        recipe=getattr(self,'number_editor',None)
        automatic='MZ wygładzony' if recipe else 'Render HQ'
        if self.show_effect.get() and self.preview_style.get()=='Wzorzec wektorowy':
            self.return_to_vector=True;self.preview_style.set(automatic);self.zoom=0.;self.pan=(0,0)
        elif not self.show_effect.get() and self.return_to_vector and self.preview_style.get()==automatic:
            self.preview_style.set('Wzorzec wektorowy');self.return_to_vector=False;self.zoom=0.;self.pan=(0,0)
        if recipe and self.show_effect.get() and self.sample is None:
            self.preview(reuse_base=True)
            return
        if recipe and self.ready_preview:
            self._show_preview_status()
        self.draw()

    def _show_preview_status(self):
        message=self.effect_warning
        if self.number_editor:
            if not self.show_effect.get():
                message=''
            elif self.sample is not None:
                if self.preview_preset:
                    message=E['preview_effects']+' · '+self.preview_preset
                elif self.clean_percent.get()==100:
                    message=E['uncorrected']
        self.status.set(message or "Podgląd gotowy. Referencje wynikają z geometrii znaków; wygląd wymaga oceny operatora.")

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
                    pending=self.view_pending;self.view_pending=None
                    if request['serial']==self.view_serial:
                        if error:self.status.set(error)
                        else:self._present_view(request,image,description,metrics)
                    elif (not error and pending and pending['serial'] == self.view_serial
                          and pending['key'] == request['key']):
                        # Continuous motion must not starve the display. Never
                        # present an older sample, effect, size or device.
                        self._present_view(request,image,description,metrics)
                        if request['zoom'] == pending['zoom'] and self._translate_view(pending['origin']):
                            pending = None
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
        if self._drain_job is None and not self.closed:
            self._drain_job=self.after(2 if self.view_running else 60,self._drain)

    def _preview_spec(self):
        category=next(c for c,n in NAMES.items() if n==self.category.get())
        geometry=self._geometry_id()
        seed=int(self.seed.get())+self.sample_index
        allowed=[s.strip() for s in self.variables[geometry,category][1].get().split(",") if s.strip()]
        text=self.manual.get() or generate_number(category,random.Random(seed),allowed_prefixes=allowed,geometry=geometry).text
        validate(text,category,allowed_prefixes=allowed,geometry=geometry)
        selection=self._device_selection()
        quality=render_quality({"supersampling":int(self.supersampling.get()[0]),"downsample":self.downsample_method})
        return text,category,seed,geometry,selection,quality

    def preview(self,*,reuse_base=False):
        if self.busy or self.closed:return
        if self._closing_backend is not None:
            self.after(30, self.preview)
            return
        cached=self.ready_preview if reuse_base else None
        previous=(self.clean,self.hq_clean)
        self.cancel_event.clear();self.view_serial+=1;self.view_pending=None
        # Invalidate even a failed request, including an invalid typed number.
        self.serial+=1;serial=self.serial;self.ready_preview=None
        self.preview_pending=None
        self.clean=self.sample=self.hq_clean=self.hq_effect=None;self.effect_warning=self.hq_warning=self.preview_error=''
        try:
            spec=self._preview_spec()
            text,category,seed,geometry,selection,quality=spec
        except (ValueError,tk.TclError,StopIteration,KeyError) as exc:
            self.preview_error=str(exc) or 'Nieprawidłowe ustawienia próbki.'
            self.status.set(self.preview_error);self.draw();return
        profile=self.profile;policy=self.qualification_policy
        self.preview_preset=''
        render_effect=self.number_editor is None or self.show_effect.get()
        if self.number_editor and render_effect and self.effect_presets:
            # Match the first allocated preset in the current role, falling
            # back to the other linked roles in a shared TRAIN/VAL/TEST recipe.
            row=next((r for role in self._number_counts for r in self.effect_presets
                      if r['counts'].get(role)),None)
            if row:
                profile=augmentation_profile_from_mapping(row['effects'],target='char')
                self.preview_preset=row['name']
        if cached and cached[1]==spec:
            self.clean,self.hq_clean=previous
        base,high=self.clean,self.hq_clean
        if not self._claim(selection):
            self.draw()
            return
        self.status.set("Przygotowuję jedną tablicę i jej wariant…")
        self.draw()
        def work():
            backend=self._backend(selection)
            clean=base if base is not None else render_clean(text,category,seed=seed,quality=quality,geometry=geometry,backend=backend)
            base_quality=inspect_quality(clean,policy)
            if self._direct_preset:
                # The hidden generator supplies a base only. The visible editor
                # or table owns the effect renders, including the first one.
                return clean,None,None,None,'',''
            self.messages.put(('preview_base',serial,clean,False))
            if not render_effect:
                hqc=clean if quality['supersampling']>=4 else render_clean(text,category,seed=seed,
                    quality=hq_quality(quality),geometry=geometry,backend=backend)
                return clean,None,hqc,None,'',''
            effect_seed=procedural_preview_seed(clean,profile)
            try:
                effect=with_effects(clean,profile,effect_seed,cancel=self.cancel_event,backend=backend)
                report=inspect_quality(effect,policy)
                warning=' '.join(x for x in (getattr(backend,'reason',''),_sample_message(quality_status_text(report))) if x)
                if base_quality['status']!='qualified':warning+=' Baza odrzucona — jej warianty nie wejdą do datasetu.'
            except (ValueError,MemoryError) as exc:effect=None;warning=str(exc)
            self.messages.put(('preview_effect',serial,effect,warning))
            hqc,hqe=clean,effect;hq_warning=''
            if quality['supersampling']<4:
                hqc=hqe=None
                try:
                    hqc=high if high is not None else render_clean(text,category,seed=seed,quality=hq_quality(quality),geometry=geometry,backend=backend)
                    self.messages.put(('preview_base',serial,hqc,True))
                    hqe=with_effects(hqc,profile,effect_seed,cancel=self.cancel_event,backend=backend)
                except (ValueError,MemoryError) as exc:hqe=None;hq_warning=str(exc)
            return clean,effect,hqc,hqe,warning,hq_warning
        def done(value):
            if serial!=self.serial:return
            self.clean,self.sample,self.hq_clean,self.hq_effect,warning,self.hq_warning=value
            self.ready_preview=(serial,spec)
            if self.number_editor:
                self.number_editor.wheel.examples()
            self.effect_warning=warning
            self._show_preview_status()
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
                if error:
                    self.preview_error=error;self.status.set(error);self.draw()
                    if not self.preview_pending:self._release_backend()
                else:done(value)
            pending=self.preview_pending;self.preview_pending=None
            if pending and not self.busy:self._start_preview(*pending)
        self._run(guarded,completed)

    def next_preview(self):
        self.manual.set("");self.sample_index+=1;self.preview()

    def draw(self):
        if self.closed or self._direct_preset:return
        self.view_serial+=1
        mode=VIEWS[self.preview_style.get()];effect=self.show_effect.get()
        if mode=='vector' and effect:
            self.return_to_vector=True;self.preview_style.set('Render HQ');mode='hq'
        sample=(self.hq_effect if effect else self.hq_clean) if mode=='hq' else self.sample if effect else self.clean
        if sample is None:
            self.view_pending=None
            if (self.number_editor and self._displayed_view is not None
                    and self.ready_preview is None and not self.preview_error):
                # Swap image, AZ/GT overlays and caption together in _present_view.
                return
            self.canvas.delete('all')
            self._displayed_view = self._raster_item = self.tk_image = None
            self._prepared_source = self._prepared_view = None
            message=self.preview_error or (self.hq_warning if mode=='hq' else '') or (self.effect_warning if effect else '')
            message=message or ('Przygotowuję Render HQ z wektorów i efektów…' if mode=='hq' else 'Przygotowuję podgląd…')
            self.canvas.create_text(20,25,anchor="nw",fill="#dddddd",text=message,width=max(200,self.canvas.winfo_width()-40))
            self.info.set(self.preview_style.get()+'\n'+('Obliczanie w tle' if not (self.preview_error or self.hq_warning or self.effect_warning) else 'Podgląd niedostępny — przyczyna powyżej'))
            return
        if self._prepared_source is not sample or self._prepared_mode != mode:
            self._prepared_view = prepare_view(sample, mode)
            self._prepared_source, self._prepared_mode = sample, mode
        view = self._prepared_view
        w,h=view.dimensions;cw,ch=self.canvas.winfo_width(),self.canvas.winfo_height()
        if cw<2 or ch<2:return
        scale,(ox,oy)=screen_transform((w,h),(cw,ch),self.zoom,self.pan)
        self.last_view_scale=scale
        selection = self._device_selection()
        background = tuple(v//256 for v in self.winfo_rgb(self.canvas.cget('background')))[::-1]
        key = (self.serial, id(view), mode, effect, cw, ch, selection, background)
        if self._displayed_view and self._displayed_view['key'] == key and self._displayed_view['zoom'] == scale:
            if self._translate_view((ox, oy)):
                self.view_pending = None
                self._draw_marks(view, (ox, oy), scale, cw)
                return
        gpu_view = selection == 'gpu' or (selection == 'auto' and mode == 'vector')
        region = view_region((w,h), (cw,ch), (ox,oy), scale, fixed_target=gpu_view)
        request=dict(serial=self.view_serial,sample=view.source,view=view,mode=mode,size=(cw,ch),origin=(ox,oy),zoom=scale,
            selection=selection,dimensions=(w,h),effect=effect,quality=int(self.supersampling.get()[0]),
            mz_size=(self.sample if effect and self.sample is not None else self.clean).image.shape[1::-1],
            background=background,key=key,region=region)
        if self.view_running:self.view_pending=request
        else:self._start_view(request)

    def _start_view(self,request):
        # Auto uses the CPU for a plain raster view. A vector view or a
        # requested GPU can also be the first job after a completed batch.
        gpu_view = request["selection"] == "gpu" or (
            request["selection"] == "auto" and request["mode"] == "vector")
        if gpu_view and not self._claim(request["selection"]):
            return
        self.view_running=True
        if self._drain_job is not None:self.after_cancel(self._drain_job)
        self._drain_job=self.after(2,self._drain)
        def work():
            try:
                from ..synthetic_plates.viewport import viewport
                if request['selection']=='auto' and request['mode']!='vector':
                    from ..synthetic_plates.backend import CPUBackend
                    backend=CPUBackend()  # keep the cached GL context for the next vector view
                else:backend=self._backend(request['selection'])
                start=time.perf_counter()
                x, y, width, height = request['region']
                ox, oy = request['origin']
                pixels = viewport(request['sample'], (width,height), (ox-x,oy-y), request['zoom'],
                                  request['view'].raster_mode, backend, request['background'])
                image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
                metrics=dict(getattr(backend,'timings',{}),total_view_ms=(time.perf_counter()-start)*1000)
                self.messages.put(('viewport',request,image,backend.description,metrics,''))
            except Exception as exc:self.messages.put(('viewport',request,None,{}, {},str(exc)))
        self.worker.submit(work)

    def _translate_view(self, origin):
        """Move the existing image and both annotation layers in a single Tk call."""
        current = self._displayed_view
        dx = origin[0] - self._paint_origin[0]
        dy = origin[1] - self._paint_origin[1]
        if abs(dx-round(dx)) > 1e-7 or abs(dy-round(dy)) > 1e-7:
            return False
        if dx or dy:
            self.canvas.move('plate', round(dx), round(dy))
            self.canvas.coords('plate_text', current['size'][0]/2, max(18, origin[1]-18))
            self._paint_origin = origin
        x,y,w,h = current['region']
        x += round(origin[0]-current['origin'][0])
        y += round(origin[1]-current['origin'][1])
        return region_covers((x,y,w,h),current['size'],current['dimensions'],origin,current['zoom'])

    def _draw_marks(self, view, origin, scale, cw):
        self.canvas.delete('marks')
        ox, oy = origin
        quad,boxes = view.quad, view.boxes
        if self.show_boxes.get():
            for x1,y1,x2,y2 in boxes:
                self.canvas.create_rectangle(ox+x1*scale,oy+y1*scale,ox+x2*scale,oy+y2*scale,
                                             outline="#28dddd",width=1,tags=('plate','marks'))
        if self.show_plate.get():
            q=quad;coords=[coord for x,y in q+[q[0]] for coord in (ox+(x+.5)*scale,oy+(y+.5)*scale)]
            self.canvas.create_line(*coords,fill="#f1ca48",width=2,tags=('plate','marks'))
        if self.show_text.get():
            self.canvas.create_text(cw/2,max(18,oy-18),text=view.source.reference["text"],
                                    fill="#eeeeee",font=("Segoe UI",13,"bold"),tags=('plate_text','marks'))

    def _present_view(self,request,image,description,metrics):
        start=time.perf_counter();sample=request['sample'];cw,ch=request['size'];scale=request['zoom']
        w,h=request['dimensions'];mode=request['mode']
        current = getattr(self, "tk_image", None)
        if current is not None and (current.width(), current.height()) == image.size:
            current.paste(image)
            photo = current
        else:
            photo = ImageTk.PhotoImage(image,master=self.canvas)
        x,y=request['region'][:2]
        if self._raster_item is None:
            self.canvas.delete('all')
            self._raster_item=self.canvas.create_image(x,y,anchor='nw',image=photo,tags=('plate',))
        else:
            if photo is not current:
                self.canvas.itemconfigure(self._raster_item,image=photo)
            self.canvas.coords(self._raster_item,x,y)
        self.tk_image = photo
        self._displayed_view = request
        self._paint_origin = request['origin']
        self._draw_marks(request['view'], self._paint_origin, scale, cw)
        kind=('Render HQ · '+('po efektach' if request['effect'] else 'bez efektów')) if mode=='hq' else "Efekt MZ" if request['effect'] else "Wzorzec wektorowy" if mode=='vector' else "Tablica bez efektów"
        raster=sample.reference.get("rasterization",{})
        rw,rh=raster.get("working_size",[w,h])
        mw,mh=request['mz_size'];production=request['quality']
        quality_text = f"{mw*production}×{mh*production} → {mw}×{mh} px MZ"
        if not self.number_editor and self.quality_info.cget("text") != quality_text:
            self.quality_info.configure(text=quality_text)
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
        actual=self.sample if request['effect'] else self.clean
        report=actual.reference.get('quality') if actual is not None else None
        qc=_sample_message(quality_status_text(report)) if report else ''
        base_report=self.clean.reference.get('quality') if self.clean is not None else None
        if request['effect'] and base_report and base_report['status']!='qualified':
            qc+=' Baza odrzucona — wariant niedopuszczony.'
        self.info.set(f"{kind} · {dimensions} · {round(scale*100)}%\n{detail}"+('\n'+qc if qc else ''))
        metrics['tk_copy_ms']=(time.perf_counter()-start)*1000;self.view_metrics=metrics

    def set_zoom(self,value):self.zoom=value;self.pan=(0,0);self.draw()
    def wheel(self,e):
        if not e.delta:return "break"
        base=self.zoom or getattr(self,'last_view_scale',1.)
        zoom=min(16,max(.05,base*1.15**max(-64,min(64,e.delta/120))))
        if zoom != base:
            self.zoom=zoom
            self.draw()
        return "break"
    def drag_image(self,e):
        if not self.drag:return
        x,y,p=self.drag
        pan = (p[0]+e.x-x,p[1]+e.y-y)
        if self.pan == pan:return
        self.pan = pan
        view = self._displayed_view
        if view and view['zoom'] == self.last_view_scale and not self.view_running:
            _, origin = screen_transform(view['dimensions'],view['size'],self.zoom,pan)
            if self._translate_view(origin):
                return
        self.draw()

    def _end_drag(self, event):
        self.drag_image(event)
        self.drag = None
    def _tab(self,e):
        if self.number_editor:return
        if e.widget is not self and not isinstance(e.widget,tk.Canvas):return
        self.show_effect.set(not self.show_effect.get());self._effect_view_changed();return "break"

    def show_quality(self):
        if self.busy or self.closed or self._editing_effects:return
        from .z4_procedural_quality_view import edit
        try:spec=self._preview_spec()
        except (ValueError,tk.TclError,StopIteration,KeyError):spec=None
        current=self.ready_preview==(self.serial,spec) and not self.preview_running
        parent=getattr(self,'_direct_editor_parent',self)
        changed=edit(self,parent,self.clean if current else None,self.sample if current else None)
        if changed is None or self.busy or self.closed:return False
        if changed!=self.qualification_policy:
            self.restored_config=None;self.resume_parent=None
            self.qualification_policy=changed
            self.batch=None
            for button in (self.result_button,self.merge_button,self.use_button):button.configure(state='disabled')
            self.result_label.configure(text='Zmiana progów — wygeneruj nową partię.')
            if current:
                for sample in (self.clean,self.sample):
                    if sample is not None:inspect_quality(sample,changed)
                self.draw()
        return True

    def choose_effects(self):
        self._open_effect_picker = True
        try:
            return self.edit_effects()
        finally:
            self._open_effect_picker = False

    def create_effects(self):
        self.edit_effects(create=True)

    def edit_effects(self, *, create=False):
        if self.busy or self.closed or self._editing_effects:return
        if self.preview_running or self.clean is None:
            self.status.set('Próbka nie jest gotowa. Otwórz edytor po zakończeniu bieżącego podglądu.');return
        try:
            spec=self._preview_spec()
        except (ValueError,tk.TclError,StopIteration,KeyError) as exc:
            self.status.set(f'Popraw ustawienia próbki: {exc}');return
        serial=self.serial
        if self.ready_preview!=(serial,spec):
            self.preview();self.status.set('Ustawienia zmienione — przygotowuję aktualną próbkę. Otwórz edytor ponownie.');return
        from .z4_augmentation_modal import ask_step4_augmentation_profile
        from ..training.dataset_augmentation import preview_augmentation_image
        from ..training.procedural_preview_snapshot import editor_input
        base=self.clean;backend=self.render_backend
        policy=getattr(self,'qualification_policy',DEFAULT_QUALIFICATION_POLICY)
        if backend is None or dict(backend.description)!=base.reference.get('backend'):
            self.preview();self.status.set('Backend próbki zmienił się. Przygotowuję aktualny podgląd.');return

        if not hasattr(self, "_preview_slot"):
            self._preview_slot = threading.Lock()

        from ..synthetic_plates.scene_view import ViewSession
        observer = ViewSession(base, backend, self.worker, lambda: (
            not self.closed and self.serial == serial and self.render_backend is backend))
        self._active_observer = observer

        def preview_renderer(image_path,profile,**kwargs):
            # Historic profiles retain the original renderer and thread.
            # The interactive contract dispatches just GL operations to its
            # owner so CPU preparation cannot starve the observer camera.
            def on_owner():
                if self.closed or self.serial!=serial or self.render_backend is not backend:
                    return False,'Próbka lub backend zmieniły się. Otwórz edytor ponownie.',{}
                return preview_augmentation_image(image_path,profile,procedural_backend=backend,procedural_quality_policy=policy,**kwargs)
            # One submission at a time for both open editors. A superseded
            # request never enters the GL executor while waiting for the slot.
            stop = kwargs.get("procedural_cancel")
            while not self._preview_slot.acquire(timeout=.025):
                if self.closed or (stop and stop.is_set()):
                    return False, "", {}
            try:
                if self.closed or self.serial != serial or (stop and stop.is_set()):
                    return False, "", {}
                if has_v8_effects(profile) and backend.kind == "gpu":
                    observer._check()
                    ok,message,payload=preview_augmentation_image(image_path,profile,
                        procedural_backend=observer,procedural_quality_policy=policy,**kwargs)
                else:
                    ok,message,payload=self.worker.submit(on_owner).result()
            finally:
                self._preview_slot.release()
            return ok,_sample_message(message),payload

        def validate_series(path):
            # A reused 2x2 view must satisfy the same live lease, file hashes,
            # source buffers, policy and device checks as a fresh preview.
            from ..training.procedural_preview_snapshot import checked_snapshot
            if (self.closed or self.serial != serial or self.render_backend is not backend
                    or getattr(self, "qualification_policy", DEFAULT_QUALIFICATION_POLICY) != policy
                    or dict(backend.description) != base.reference.get("backend")):
                raise ValueError("Próbka lub backend zmieniły się. Otwórz edytor ponownie.")
            with checked_snapshot(preview, base.image, path):
                pass

        preview_renderer.observer = observer
        preview_renderer.validate_series = validate_series
        preview_renderer.protected_presets = getattr(self, "_protected_presets", set())
        file_owner = getattr(self, 'host', self)
        if not hasattr(file_owner, "_pz1_effect_files"):
            file_owner._pz1_effect_files = set()
        preview_renderer.effect_files = file_owner._pz1_effect_files
        preview_renderer.on_preset_saved=getattr(self,'_preset_saved_callback',None)
        preview_renderer.supports_cancellation = True
        preview_renderer.plate_layout=base.reference['plate_layout_gt']
        preview_renderer.device_reason = getattr(backend, "reason", "")
        preview_renderer.operation = (getattr(getattr(self, "app", None), "_exclusive_operation", None) or {}).get("label", "Efekty obrazu")
        self._editing_effects=True
        draft=None
        if getattr(self,'_plan_callback',None):
            # Capture Tk values once. The picker shares our renderer, but never changes
            # the generator's chosen number, sample_index, seed or current 3D scene.
            text,category,_,geometry,_,quality=spec
            prefixes=tuple(s.strip() for s in self.variables[geometry,category][1].get().split(',') if s.strip())
            def draw_plate(previous):
                def render():
                    observer._check()
                    rng=random.Random()
                    for _ in range(32):
                        number=generate_number(category,rng,geometry=geometry,allowed_prefixes=prefixes).text
                        if number!=previous:
                            break
                    else:
                        from .z4_pz1_copy import EFFECTS
                        raise ValueError(EFFECTS['preset_bad_file'])
                    return render_clean(number,category,seed=rng.randrange(1,2**31),
                                        geometry=geometry,quality=quality,backend=backend)
                return self.worker.submit(render)
            preview_renderer.draw_plate=draw_plate
            preview_renderer.plate_policy=policy
            preview_renderer.plate_text=text
            preview_renderer.plate_raster=base.working_image
            draft=dict(clean_percent=self.clean_percent.get(),variants=self.variants.get(),
                       role=self.population_role, dataset_dir=self.base,
                       open_picker=getattr(self,'_open_effect_picker',False) or bool(self.effect_presets),
                       effect_presets=self.effect_presets,
                       scope=getattr(self,'recipe_scope',self.population_role.upper()),
                       entries=[dict(count=count.get()) for count,_ in self.variables.values() if count.get()],
                       counts=dict(getattr(self,'plan_counts',None) or {
                           self.population_role:self.image_count_var.get() if self.image_count_var is not None else None}))
        profile=self.profile
        if create:
            profile=current_scene(randomness_mode='fixed')
            draft=dict(create_preset=True,scope=getattr(self,'recipe_scope',''))
        try:
            with editor_input(base,policy) as (source_path,preview):
                result=ask_step4_augmentation_profile(getattr(self,'_direct_editor_parent',self),target="char",profile=profile,
                    sample_images=[source_path],preview_renderer=preview_renderer,procedural_settings=draft)
        except MigrationCancelled:
            return False
        except (ValueError,OSError,MemoryError,RuntimeError,tk.TclError) as exc:
            if not self.closed:self.status.set(f'Nie przygotowano edytora: {exc}')
            return
        finally:
            observer.close()
            self._active_observer = None
            preview_renderer.last_series = None
            self._editing_effects=False
        if not create and result is not None and not self.closed:
            try:current_spec=self._preview_spec()
            except (ValueError,tk.TclError,StopIteration,KeyError):current_spec=None
            if (self.serial!=serial or self.clean is not base or current_spec!=spec or self.render_backend is not backend
                    or getattr(self,'qualification_policy',DEFAULT_QUALIFICATION_POLICY)!=policy):
                self.status.set('Próbka zmieniła się podczas edycji. Nie zastosowano ustawień do innej tablicy.');return
            self.profile=result
            if draft:
                self._set_effect_presets(draft.get('effect_presets',[]))
                if draft.get('requested_counts'):
                    self.effect_counts_override=dict(draft['requested_counts'])
                    if getattr(self,'plan_counts',None):
                        self.plan_counts.update(self.effect_counts_override)
                    if self.image_count_var is not None:
                        self.image_count_var.set(str(self.effect_counts_override[self.population_role]))
                self.clean_percent.set(draft['clean_percent']);self.variants.set(draft['variants'])
            if draft:self.update_plan()
            if not getattr(self,'_direct_preset',False):
                self.preview()
            return True
        return False

    def _set_effect_presets(self,items):
        self.effect_presets=items
        if getattr(self,"effect_scope_control",None):
            if items:
                self.effect_scope_control.grid_remove()
            else:
                self.effect_scope_control.grid()

    def load_preset(self):
        if self.busy:return
        path=filedialog.askopenfilename(parent=self,title="Preset istniejących efektów",filetypes=[("Preset JSON","*.json")])
        if path:
            try:
                self.profile, legacy = import_preset(Path(path), self)
                if legacy:
                    self._protected_presets.add(Path(path).resolve())
                self.preview()
            except MigrationCancelled:
                return
            except Exception as exc:self.status.set(str(exc))

    def _accept_plan(self):
        if not self._plan_callback or self.busy or self.closed or self._editing_effects:return
        if self.number_editor and not self.number_editor.finish():
            return
        try:
            require_same_context(self.host,self.context)
            config=self.config()
            if self.image_count_var is not None:
                from ..training.pz1_image_count import image_count,fit_image_count
                n=image_count(self.image_count_var.get())
                if n:fit_image_count(config,n)  # Validate; the PZ1 adapter commits the fitted recipe and preserves these proportions.
            self._plan_callback(config)
        except (ValueError,OSError,RuntimeError,tk.TclError) as exc:
            self.status.set(str(exc));return
        self.destroy()

    def generate(self):
        if self._plan_callback:return self._accept_plan()
        if self.busy:self.cancel_event.set();self.status.set("Zatrzymuję po bieżącej próbce. Zapisany postęp pozostanie dostępny.");return
        try:
            require_same_context(self.host,self.context)
            config=self.config();name=self.name.get();partial=self.partial.get()
            # Validate the request on the worker, including histogram and finite
            # planner. Only the controls are read on Tk's thread.
        except Exception as exc:self.status.set(str(exc));return
        self.serial+=1
        selection=self._device_selection()
        if not self._claim(selection):return
        def work():
            if config.get("histogram_source"):config["train_histogram"]=train_histogram(config.pop("histogram_source"))
            return generate_batch(self.resume_parent or self.base,name,config,cancel=self.cancel_event,publish_partial=partial,
                progress=lambda r:self.messages.put(("progress",r)),backend=self._backend(selection))
        # On success, pause or failure, put disposal behind the batch on
        # its owner thread. The already displayed raster remains available.
        self._run(work,self.generated,exclusive=True)
        self._release_backend()

    def generated(self,result):
        stats=result["summary"];state=result["state"]
        accounting=stats.get('qualification_accounting',{})
        progress=(f" · rozliczono {accounting['processed_requests']}/{accounting['planned_requests']} prób" if accounting else '')
        self.status.set(f"{'Wstrzymano; użyj tej samej receptury, aby wznowić.' if state=='paused' else 'Partia zapisana.'} {stats['images']} obrazów, {stats['rejected']} odrzuconych."+progress)
        if state=="paused":return
        self.batch=Path(result["path"])
        self.result_label.configure(text=f"{stats['base_plates']} baz · {stats['images']} obrazów · {sum(stats['characters'].values())} znaków.\n"+
            " / ".join(f"{NAMES[c]}: {stats['categories'].get(c,0)}" for c in CATEGORIES)+
            (f"\nNieosiągnięte cele: {stats['unmet_targets']}" if stats["unmet_targets"] else ""))
        for button in (self.result_button,self.merge_button,self.use_button):button.configure(state="normal")
        self.host._schedule_step4_dataset_summary_refresh()

    def _restore_controls(self,cfg,path):
        if self.number_editor:
            self.number_editor.updating=True
        self._set_effect_presets(cfg.get('effect_presets',[]))
        self.effect_counts_override=None
        rows=cfg.get('entries') or [dict(geometry=DEFAULT_GEOMETRY,category=c,count=n,prefixes=cfg.get('allowed_prefixes',{}).get(c,[])) for c,n in cfg['counts'].items()]
        indexed={(r['geometry'],r['category']):r for r in rows}
        for key,(count,prefix) in self.variables.items():
            row=indexed.get(key,{})
            count.set(row.get('count',0));prefix.set(','.join(row.get('prefixes',[])))
        if path is not None:self.name.set(Path(path).name.lstrip('.').removesuffix('.pending').rsplit('_',1)[0])
        self.seed.set(str(cfg['seed']));self.clean_percent.set(cfg['clean_percent']);self.variants.set(cfg['variants'])
        self.supersampling.set(str(cfg.get('render_quality',{}).get('supersampling',1))+'×')
        self.downsample_method=cfg.get('render_quality',{}).get('downsample','area')
        self._saved_backend = cfg.get('backend', 'cpu') if path is not None and self.restored_config else None
        self.mode.set({'random':'Losowy','balanced':'Zrównoważony','targeted':'Ukierunkowany'}[cfg['mode']])
        self.target.set(' '.join(f'{c}:{n}' for c,n in cfg.get('targets',{}).items()))
        loaded = augmentation_profile_from_mapping(cfg['effects'],target='char')
        if path is None and not is_current(loaded):
            loaded = import_recipe(loaded, self)
        self.profile = loaded
        self.qualification_policy=qualification_policy_from_record(cfg.get('qualification_policy'))
        if self._plan_callback and rows:
            selected=next((r for r in rows if r.get('count')),None)
            if selected:
                self.geometry_name.set(geometry_spec(selected['geometry'])['name'])
                self.category.set(NAMES[selected['category']])
                self.category_combo.configure(values=[NAMES[c] for c in geometry_spec(selected['geometry'])['allowed_categories']])
            if self.number_editor:
                self.number_editor.restored(cfg)
            else:
                self.update_plan()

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
                config = result["config"]
                prior = augmentation_profile_from_mapping(config["effects"],target="char")
                if not is_current(prior):
                    try:
                        config = dict(config,effects=scene_record(import_recipe(prior, self, config["effects"])))
                    except MigrationCancelled:
                        return
                self._restore_controls(config, result["path"])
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
        if self._drain_job is not None:
            self.after_cancel(self._drain_job)
            self._drain_job = None
        # A parent close can destroy a nested editor before wait_window
        # unwinds. Queue its resources before the GL context and executor.
        observer = getattr(self, "_active_observer", None)
        if observer is not None:
            observer.close()
        self._release_backend()
        self.worker.shutdown(wait=False)
        if getattr(self.host, "_procedural_plate_window", None) is self:
            self.host._procedural_plate_window = None
        self.sample = self.clean = self.hq_clean = self.hq_effect = None
        self._prepared_source = self._prepared_view = self._displayed_view = None
        self.tk_image = None
        super().destroy()
        # A render can outlive its window. Drop the form's Tcl variables on
        # the Tk thread, after the Destroy handlers have detached their traces.
        # Otherwise a later collection in the renderer can block on Tcl.
        self.variables.clear()
        self.icons.clear()
        for name, value in tuple(vars(self).items()):
            if isinstance(value, tk.Variable):
                setattr(self, name, None)


def open_plate_generator(host,*,plan_callback=None,initial_config=None,population_role='train',requested_images=None,
                         direct_preset=False,recipe_counts=None):
    current=getattr(host,"_procedural_plate_window",None)
    if current is not None and current.winfo_exists():
        if bool(getattr(current,'_plan_callback',None))!=bool(plan_callback):
            raise ValueError('Zamknij poprzednie okno generatora przed zmianą trybu.')
        if getattr(current,'population_role','train')!=population_role:
            raise ValueError('Zamknij konfigurację poprzedniej populacji przed zmianą roli.')
        current.deiconify();current.lift();return current
    if initial_config is not None and plan_callback:
        saved = augmentation_profile_from_mapping(initial_config["effects"], target="char")
        if not is_current(saved):
            candidate = import_recipe(saved, host.frame, initial_config["effects"])
            initial_config = dict(initial_config, effects=scene_record(candidate))
    window=PlateGeneratorWindow(host,plan_callback=plan_callback,initial_config=initial_config,
                                population_role=population_role,requested_images=requested_images,
                                direct_preset=direct_preset,recipe_counts=recipe_counts)
    host._procedural_plate_window=window
    return window
