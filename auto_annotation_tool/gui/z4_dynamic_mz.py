"""Compact optional PZ2 controls and a persistent decision-history view."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from queue import Queue,Empty
from threading import Thread
import json
import tkinter as tk
from tkinter import ttk,messagebox,font

from . import z4_dynamic_mz_copy as words
from .z4_pz1_composition_view import metrics
from .z4_pz1_help import Hint,decorate
from .z4_dialog_geometry import fit_dialog
from .form_scroll import FormScroll
from ..training.dynamic_mz_policy import DEFAULTS,normalize,floor_percent,boundaries,selection,METRICS


def install(host,parent):
    panel=DynamicPanel(host,parent)
    host._dynamic_mz_panel=panel
    panel.refresh()
    return panel


def refresh(host):
    panel=getattr(host,'_dynamic_mz_panel',None)
    if panel is not None:panel.refresh()


def collect(host):
    panel=getattr(host,'_dynamic_mz_panel',None)
    if panel is None or not panel.enabled.get() or host._get_selected_training_target()!='char':return None
    from . import z4_mz_experiment
    if z4_mz_experiment.is_active(host):
        raise ValueError('Wczytany protokół nie obejmuje dynamicznych dodatków. Wyłącz je albo wybierz zwykły trening MZ.')
    policy=panel.policy()
    if panel.mode=='continuous' and not boundaries(int(host.epochs_var.get()),policy):raise ValueError(words.schedule([]))
    if panel.info is None:raise ValueError(panel.error or 'Poczekaj na odczyt VAL i receptury PZ1.')
    recipe=panel.override or panel.info.get('recipe')
    if not recipe:raise ValueError('Brak receptury nowych tablic. Użyj przycisku „Konfiguruj w PZ1…”.')
    from ..training.dynamic_mz import REQUEST_SCHEMA_V2,REQUEST_SCHEMA_V3,request
    result=dict(schema=REQUEST_SCHEMA_V2,policy=policy,recipe=recipe,effect_set=panel.effect_set)
    if panel.mode=='staged':
        from ..training.mz_staged_policy import horizon
        plan=panel.staged_policy()
        if int(host.epochs_var.get())!=horizon(plan):raise ValueError('Liczba epok nie odpowiada planowi porównania.')
        result.update(schema=REQUEST_SCHEMA_V3,experiment=dict(plan=plan,
            purpose='technical' if panel.info.get('domain')=='synthetic' or panel.info.get('evaluation_domain')=='synthetic' else 'research'))
    return request(result)


class DynamicPanel:
    def __init__(self,host,parent):
        self.host=host;self.app=host.app;self.info=None;self.error='';self.override=None
        self.queue=Queue();self.serial=0;self.closed=False;self.pending=None;self.current_source=''
        self._loading=False;self._restored_policy=None;self._frozen_run_id=None;self.profile_error=''
        self.effect_set=None;self._effects_initialized=False
        self.frame=ttk.LabelFrame(parent,padding=metrics(parent)['pad'])
        self.m=metrics(self.frame);gap=self.m['gap']
        header=ttk.Frame(self.frame)
        self.title=ttk.Label(header,text=words.TITLE,font=('Segoe UI Semibold',10),wraplength=390,justify='left')
        self.title.pack(side='left')
        Hint(header,host,'dynamic_mz',general=True,command=self.help,tip_text=words.INTRO).pack(side='left',padx=(gap,0))
        self.frame.configure(labelwidget=header)
        self.enabled=tk.BooleanVar(self.frame,value=False)
        self.toggle=ttk.Checkbutton(self.frame,text='Dodawaj tablice ze słabiej\nrozpoznawanymi znakami',variable=self.enabled,command=self._toggled)
        self.toggle.pack(fill='x')
        self.body=ttk.Frame(self.frame)
        self.body.columnconfigure(0,weight=1);self.body.columnconfigure(1,weight=0);self.body.columnconfigure(2,weight=0)
        self.labels=[];self.controls=[];self.vars={};self.errors={};self.unit_labels={}
        intro=ttk.Label(self.body,text=words.INTRO,wraplength=430,justify='left');intro.grid(row=0,column=0,columnspan=3,sticky='ew',pady=(gap,gap));self.labels.append((intro,True))
        self._label(1,'metric',help_text=words.METRIC_HELP)
        self.metric_var=tk.StringVar(self.frame,value=METRICS[DEFAULTS['metric']])
        self.metric_combo=ttk.Combobox(self.body,textvariable=self.metric_var,values=list(METRICS.values()),state='readonly',width=16)
        self.metric_combo.grid(row=1,column=1,columnspan=2,sticky='ew',pady=self.m['unit']);self.controls.append(self.metric_combo)
        for row,key in enumerate(('interval_epochs','threshold','min_val_instances'),2):
            self._field(row,key,('epok' if key=='interval_epochs' else ''))
        self.unit_var=tk.StringVar(self.frame,value='p.p.')
        self.unit_labels['threshold'].grid_remove()
        self.unit_combo=ttk.Combobox(self.body,textvariable=self.unit_var,values=('p.p.','%'),state='readonly',width=8)
        self.unit_combo.grid(row=3,column=2,sticky='ew',padx=(gap,0));self.controls.append(self.unit_combo)
        limits=ttk.Frame(self.body);limits.grid(row=5,column=0,rowspan=2,sticky='nw',pady=(gap,0),padx=(0,gap))
        label=ttk.Label(limits,text=words.FIELDS['block_images'],wraplength=260,justify='left')
        label.grid(row=0,column=0,sticky='w');self.labels.append((label,False))
        for index,key in enumerate(('block_images','block_percent'),1):
            error=ttk.Label(limits,wraplength=230,justify='left',foreground=self.app.palette.get('error',self.app.palette['fg']))
            error.grid(row=index,column=0,sticky='w');error.grid_remove();self.errors[key]=error;self.labels.append((error,False))
        self._number(5,'block_images','obrazów')
        self._number(6,'block_percent','% TRAIN')
        self._field(7,'total_percent','% TRAIN₀')
        self.total=ttk.Label(self.body,justify='left',wraplength=430)
        self.total.grid(row=8,column=0,columnspan=3,sticky='ew',pady=(gap,0));self.labels.append((self.total,True))
        self.schedule=ttk.Label(self.body,justify='left',wraplength=430)
        self.schedule.grid(row=9,column=0,columnspan=3,sticky='ew',pady=(gap,0));self.labels.append((self.schedule,True))
        self.coverage=ttk.Label(self.body,justify='left',wraplength=330)
        self.coverage.grid(row=10,column=0,columnspan=2,sticky='ew',pady=(gap,0));self.labels.append((self.coverage,True))
        self.coverage_button=ttk.Button(self.body,text='VAL…',command=self.show_coverage,width=8)
        self.coverage_button.grid(row=10,column=2,sticky='e',pady=(gap,0))
        from .z4_effect_set_dialog import TITLE,HELP
        appearance=ttk.Frame(self.body);appearance.grid(row=11,column=0,columnspan=3,sticky='ew',pady=(gap,0));appearance.columnconfigure(2,weight=1)
        self.appearance=appearance
        self.effects_title=ttk.Label(appearance,text=TITLE,wraplength=120,justify='left');self.effects_title.grid(row=0,column=0,sticky='w',padx=(0,4))
        self.effects_help=Hint(appearance,host,'dynamic_mz_effect_set',command=lambda:messagebox.showinfo(TITLE,HELP,parent=self.frame),tip_text=HELP)
        self.effects_help.grid(row=0,column=1,padx=(0,gap))
        self.recipe_label=ttk.Label(appearance,justify='left',width=1,wraplength=130)
        self.recipe_label.grid(row=0,column=2,sticky='ew',padx=(0,gap))
        self.effects_choose=ttk.Button(appearance,text='Wybierz…',command=self.choose_effects)
        self.effects_preview=ttk.Button(appearance,text='Podgląd…',command=lambda:self.choose_effects(preview=True))
        for column,widget in ((3,self.effects_choose),(5,self.effects_preview)):
            widget.grid(row=0,column=column,sticky='ew');appearance.columnconfigure(column,uniform='appearance_actions')
        appearance.columnconfigure(4,minsize=gap)
        appearance.bind('<Configure>',self._fit_effect_name,add='+')
        self.configure_button=decorate(ttk.Button(self.body,text='Konfiguruj w PZ1…',command=self.configure_recipe),'settings',self.app)
        self.configure_button.grid(row=12,column=0,columnspan=3,sticky='w',pady=(gap,0))
        self.notice=ttk.Label(self.body,justify='left',wraplength=430)
        self.notice.grid(row=13,column=0,columnspan=3,sticky='ew',pady=(gap,0));self.labels.append((self.notice,True))
        self._install_staged_controls(intro)
        self.frame.bind('<Configure>',self._fit,add='+')
        self.frame.bind('<Destroy>',self._destroy,add='+')
        self.scrolling=FormScroll(self.frame,getattr(host,'train_left_canvas',None))
        host.dataset_var.trace_add('write',lambda *_:self.source_changed())
        host.epochs_var.trace_add('write',lambda *_:self.refresh())
        self._poll_id=None;self.reading=False
        from ..config import SESSION
        stored=SESSION.data.get('ui',{}).get('dynamic_mz_policy')
        saved_effects=SESSION.data.get('ui',{}).get('dynamic_mz_effect_set')
        if saved_effects:
            try:
                from ..training.pz1_effect_sets import validate
                self.effect_set=validate(saved_effects);self._effects_initialized=True
            except ValueError as exc:self.error=str(exc)
        if stored:
            try:self.restore_policy(stored)
            except ValueError as exc:self.profile_error=str(exc)
        self._mode_values['continuous']=self._capture_values()
        saved_stage=SESSION.data.get('ui',{}).get('dynamic_mz_stage_plan')
        if saved_stage:
            for key,var in self.stage_vars.items():var.set(str(saved_stage.get(key,var.get())))
        stage_common=SESSION.data.get('ui',{}).get('dynamic_mz_stage_policy')
        if stage_common:
            self._mode_values['staged']={k:str(stage_common.get(k,DEFAULTS[k])) for k in self.vars}
            self._mode_values['staged'].update(metric=METRICS[stage_common.get('metric','ap50')],unit='p.p.' if stage_common.get('threshold_unit','pp')=='pp' else '%')
        if SESSION.data.get('ui',{}).get('dynamic_mz_mode')=='staged':
            self.mode_var.set(words.MODES['staged']);self._mode_changed()
            if stage_common:self.enabled.set(stage_common.get('enabled',False))
        for value in [*self.vars.values(),self.metric_var,self.unit_var]:value.trace_add('write',self._edited)
        for value in self.stage_vars.values():value.trace_add('write',self._edited)

    @property
    def mode(self):return next((k for k,v in words.MODES.items() if v==self.mode_var.get()),'continuous')

    def _capture_values(self):
        return {**{k:v.get() for k,v in self.vars.items()},'metric':self.metric_var.get(),'unit':self.unit_var.get()}

    def _install_staged_controls(self,intro):
        from ..training.mz_staged_policy import DEFAULTS as stage_defaults
        self.mode_var=tk.StringVar(self.frame,value=words.MODES['continuous'])
        self._shown_mode='continuous';self._ordinary_epochs=self.host.epochs_var.get()
        self._mode_values={'continuous':self._capture_values(),'staged':self._capture_values()}
        self.continuous_widgets=[w for w in self.body.grid_slaves() if int(w.grid_info().get('row',-1)) in (2,3)]
        for widget in self.body.grid_slaves():
            row=int(widget.grid_info()['row'])
            if row>=4:widget.grid_configure(row=row+6)
        intro.grid_remove()
        self.mode_combo=ttk.Combobox(self.body,textvariable=self.mode_var,values=list(words.MODES.values()),state='readonly',width=1)
        self.mode_combo.grid(row=0,column=0,columnspan=3,sticky='ew',pady=(self.m['gap'],self.m['gap']))
        self.mode_combo.bind('<<ComboboxSelected>>',lambda _:self._mode_changed());self.controls.append(self.mode_combo)
        self.stage_vars={};self.stage_widgets=[]
        for row,key in enumerate(('first_epoch','checkpoint_every','comparison_epochs','stage_count','top_classes','stage_images'),4):
            self._label(row,key,words.TOP_CLASSES_HELP if key=='top_classes' else None)
            var=self.stage_vars[key]=tk.StringVar(self.frame,value=str(stage_defaults[key]))
            field=ttk.Spinbox(self.body,from_=0 if key=='stage_images' else 1,to=36 if key=='top_classes' else 100000,
                              textvariable=var,width=9,justify='right')
            field.grid(row=row,column=1,sticky='e',pady=self.m['unit']);self.controls.append(field)
            unit='epok' if key in ('first_epoch','checkpoint_every','comparison_epochs') else 'obrazów' if key=='stage_images' else ''
            if unit:ttk.Label(self.body,text=unit).grid(row=row,column=2,sticky='w',padx=(self.m['gap'],0))
            self.stage_widgets.extend(self.body.grid_slaves(row=row))
        for widget in self.stage_widgets:widget.grid_remove()

    def _mode_changed(self):
        self._mode_values[self._shown_mode]=self._capture_values()
        if self._shown_mode=='continuous':self._ordinary_epochs=self.host.epochs_var.get()
        self._loading=True
        try:
            values=self._mode_values[self.mode]
            for key,var in self.vars.items():var.set(values[key])
            self.metric_var.set(values['metric']);self.unit_var.set(values['unit'])
            if self.mode=='continuous':self.host.epochs_var.set(self._ordinary_epochs)
            self._shown_mode=self.mode
            for widget in self.continuous_widgets:widget.grid() if self.mode=='continuous' else widget.grid_remove()
            for widget in self.stage_widgets:widget.grid() if self.mode=='staged' else widget.grid_remove()
        finally:self._loading=False
        self.refresh()

    def staged_policy(self):
        from ..training.mz_staged_policy import normalize
        values={}
        for key,var in self.stage_vars.items():
            try:values[key]=int(var.get())
            except ValueError:raise ValueError(words.FIELDS[key]+': wpisz liczbę całkowitą.') from None
        values['metric']=next(k for k,v in METRICS.items() if v==self.metric_var.get())
        return normalize(values)

    def _edited(self,*_):
        if self._loading:return
        self.profile_error='';self.refresh()

    def _toggled(self):
        if self.mode=='staged':
            self._loading=True
            try:
                if self.enabled.get():self._ordinary_epochs=self.host.epochs_var.get()
                else:self.host.epochs_var.set(self._ordinary_epochs)
            finally:self._loading=False
        if self.enabled.get():self.source_changed()
        self.refresh()

    def _label(self,row,key,help_text=None):
        box=ttk.Frame(self.body);box.grid(row=row,column=0,sticky='ew',padx=(0,self.m['gap']),pady=self.m['unit'])
        box.columnconfigure(0,weight=1)
        label=ttk.Label(box,text=words.FIELDS[key],wraplength=230,justify='left');label.grid(row=0,column=0,sticky='w')
        self.labels.append((label,False))
        if help_text:
            Hint(box,self.host,key,command=lambda:self.field_help(key),tip_text=help_text).grid(row=0,column=1,sticky='e')
        error=ttk.Label(box,text='',wraplength=230,justify='left',foreground=self.app.palette.get('error',self.app.palette['fg']))
        error.grid(row=1,column=0,columnspan=2,sticky='ew');error.grid_remove();self.errors[key]=error
        self.labels.append((error,False))

    def _field(self,row,key,unit):
        self._label(row,key,words.THRESHOLD_HELP if key=='threshold' else None);self._number(row,key,unit)

    def _number(self,row,key,unit):
        var=self.vars[key]=tk.StringVar(self.frame,value=str(DEFAULTS[key]))
        limit=1000000 if key=='min_val_instances' else 100000 if key in ('interval_epochs','block_images') else 1000 if key=='total_percent' else 100
        field=ttk.Spinbox(self.body,from_=1 if key in ('interval_epochs','min_val_instances') else 0,to=limit,
                          textvariable=var,width=9,justify='right')
        field.grid(row=row,column=1,sticky='e',pady=self.m['unit'])
        label=self.unit_labels[key]=ttk.Label(self.body,text=unit)
        label.grid(row=row,column=2,sticky='w',padx=(self.m['gap'],0))
        self.controls.append(field)

    def _fit(self,event):
        if event.widget is not self.frame:return
        width=max(160,event.width-2*self.m['pad']-6)
        fields=[w for w in self.controls if isinstance(w,(ttk.Combobox,ttk.Spinbox)) and w.winfo_manager()]
        target_height=max(w.winfo_reqheight() for w in fields)
        for field in fields:
            # Use native field geometry at the current theme/Tk scale. Odd
            # border differences can leave at most one physical pixel.
            extra=max(0,(target_height-field.winfo_reqheight()+1)//2)
            if int(field.grid_info().get('ipady',0))!=extra:
                field.grid_configure(ipady=extra,pady=self.m['unit'])
        unit_width=max(w.winfo_reqwidth() for w in self.body.grid_slaves(column=2) if int(w.grid_info().get('columnspan',1))==1)
        field_width=max(w.winfo_reqwidth() for w in self.controls if isinstance(w,ttk.Spinbox))+unit_width+3*self.m['gap']
        self.title.configure(wraplength=max(150,width-round(32*self.m['scale'])))
        for label,full in self.labels:
            span=int(label.grid_info().get('columnspan',1)) if label.master is self.body else 1
            available=width-unit_width-self.m['gap'] if span==2 else width if full else width-field_width
            if not full:available-=sum(w.winfo_reqwidth()+self.m['gap'] for w in label.master.winfo_children() if isinstance(w,Hint))
            label.configure(wraplength=max(100,available))
        available=max(120,width-30)
        f=font.nametofont('TkDefaultFont');lines=[];current=''
        for word in words.ENABLED.split():
            candidate=(current+' '+word).strip()
            if current and f.measure(candidate)>available:lines.append(current);current=word
            else:current=candidate
        lines.append(current);self.toggle.configure(text='\n'.join(lines))

    def policy(self):
        if self.profile_error:raise ValueError(self.profile_error)
        value=dict(enabled=self.enabled.get(),metric=next((k for k,v in METRICS.items() if v==self.metric_var.get()),self.metric_var.get()),
                   threshold_unit={'p.p.':'pp','%':'percent'}.get(self.unit_var.get(),self.unit_var.get()))
        for error in self.errors.values():error.grid_remove()
        for key,var in self.vars.items():
            try:
                value[key]=int(var.get()) if key in ('interval_epochs','min_val_instances','block_images') else float(var.get().replace(',','.'))
                legacy_zero=(key=='threshold' and value[key]==0 and self._restored_policy and self._restored_policy.get('deficit_pp')==0)
                if not legacy_zero:normalize({**DEFAULTS,key:value[key]})
            except ValueError:
                message=words.FIELDS.get(key,'Limit nowych obrazów na blok')+': wpisz poprawną liczbę.'
                if key in self.errors:self.errors[key].configure(text=message);self.errors[key].grid()
                raise ValueError(message) from None
        if self._restored_policy:
            old=self._restored_policy;metric,threshold,unit=selection(old)
            comparable={**{k:v for k,v in old.items() if k not in ('schema','deficit_pp')},'metric':metric,'threshold':threshold,'threshold_unit':unit}
            if comparable==value:return normalize(old)
        return normalize(value)

    def restore_policy(self,policy):
        policy=normalize(policy);metric,threshold,unit=selection(policy)
        self._loading=True
        try:
            self.enabled.set(policy['enabled']);self.metric_var.set(METRICS[metric]);self.unit_var.set('p.p.' if unit=='pp' else '%')
            for key,var in self.vars.items():var.set(str(threshold if key=='threshold' else policy[key]))
            self._restored_policy=policy
        finally:self._loading=False

    def source_changed(self):
        if self.closed:return
        source=str(self.host.dataset_var.get() or '')
        if source!=self.current_source:self.override=None
        self.serial+=1;self.info=None;self.error='';self.reading=False
        self.current_source=source
        if self.pending:self.frame.after_cancel(self.pending)
        self.pending=None
        if self.enabled.get() and self.host._get_selected_training_target()=='char':self.pending=self.frame.after(150,self._read_source)
        self.refresh()

    def _read_source(self):
        self.pending=None
        raw=self.current_source;token=self.serial
        if not raw:return
        self.reading=True
        if self._poll_id is None:self._poll_id=self.frame.after(60,self._poll)
        def read():
            try:
                from ..training.dynamic_mz_data import val_coverage,recipe_from_source
                from ..utils import get_image_files
                path=Path(raw);path=path.parent if path.suffix.lower() in ('.yaml','.yml') else path
                from ..training.pz1_protocol import EXPERIMENT_FILE
                info=dict(coverage=val_coverage(path),train_images=len(get_image_files(path/'images/train')),name=path.name,
                          evaluation_domain='synthetic' if (path/EXPERIMENT_FILE).is_file() else 'real')
                try:info['recipe']=recipe_from_source(path)
                except ValueError:info['recipe']=None
                result=(token,info,'')
            except Exception as exc:result=(token,None,str(exc))
            if not self.closed:self.queue.put(result)
        Thread(target=read,daemon=True,name='PZ2 VAL coverage').start()

    def _poll(self):
        self._poll_id=None
        try:
            while True:
                token,info,error=self.queue.get_nowait()
                if token==self.serial:self.info=info;self.error=error;self.reading=False;self.refresh()
        except Empty:pass
        if not self.closed and self.reading:self._poll_id=self.frame.after(80,self._poll)

    def refresh(self):
        if self.closed or self._loading:return
        visible=self.host._get_selected_training_target()=='char'
        if visible:
            if not self.frame.winfo_manager():self.frame.pack(fill='x',before=self.host.ft_protocol_frame,pady=(self.m['gap'],self.m['gap']))
        else:self.frame.pack_forget()
        training=bool(getattr(getattr(self.host,'trainer',None),'is_training',False))
        busy=bool(getattr(self.host,'_training_start_in_progress',False) or training)
        run=getattr(getattr(self.host,'trainer',None),'current_run',None)
        frozen=((getattr(run,'training_protocol_requested',None) or {}).get('dynamic_mz') or {}).get('policy')
        if training and frozen and self._frozen_run_id!=run.id:
            self.restore_policy(frozen);self._frozen_run_id=run.id
            experiment=((run.training_protocol_requested or {}).get('dynamic_mz') or {}).get('experiment')
            self._loading=True
            try:
                self.mode_var.set(words.MODES['staged' if experiment else 'continuous']);self._shown_mode=self.mode
                if experiment:
                    for key,var in self.stage_vars.items():var.set(str(experiment['plan'][key]))
                for widget in self.continuous_widgets:widget.grid() if not experiment else widget.grid_remove()
                for widget in self.stage_widgets:widget.grid() if experiment else widget.grid_remove()
            finally:self._loading=False
        if not busy:self._frozen_run_id=None
        on=self.enabled.get()
        for cell in getattr(self.host,'_train_recommendation_cells',()):
            if cell.get('param_key')=='epochs':
                cell['editor'].configure(state='disabled' if busy else 'readonly' if on and self.mode=='staged' else 'normal')
        if on:self.body.pack(fill='x')
        else:self.body.pack_forget()
        if visible and str(self.host.dataset_var.get() or '')!=self.current_source:self.source_changed();return
        for widget in [self.toggle,self.configure_button,self.effects_choose,self.effects_preview,*self.controls]:
            widget.configure(state='disabled' if busy else 'readonly' if isinstance(widget,ttk.Combobox) else 'normal',takefocus=True)
        self.coverage_button.configure(takefocus=True)
        self.coverage_button.configure(state='normal' if self.info else 'disabled')
        if not on:
            if not busy:
                try:
                    from ..config import SESSION
                    SESSION.data.setdefault('ui',{})['dynamic_mz_stage_policy' if self.mode=='staged' else 'dynamic_mz_policy']=self.policy()
                except ValueError:
                    # Disabling remains effective even while a numeric edit is
                    # incomplete. Keep the last valid values, never re-enable it.
                    from ..config import SESSION
                    key='dynamic_mz_stage_policy' if self.mode=='staged' else 'dynamic_mz_policy'
                    previous=SESSION.data.setdefault('ui',{}).get(key)
                    if previous:SESSION.data['ui'][key]=dict(previous,enabled=False)
            return
        try:
            policy=self.policy();epochs=int(self.host.epochs_var.get())
            terms=boundaries(epochs,policy)
            if self.mode=='staged':
                from ..training.mz_staged_policy import horizon
                plan=self.staged_policy()
                if not busy and epochs!=horizon(plan):
                    self._loading=True
                    try:self.host.epochs_var.set(horizon(plan))
                    finally:self._loading=False
                count=self.info['train_images'] if self.info else 0
                limit=min(plan['stage_images'],policy['block_images'],floor_percent(count,policy['block_percent']),floor_percent(count,policy['total_percent']))
                self.schedule.configure(text=words.staged_schedule(plan,limit) if count else words.STAGED_HELP)
                if (self.info or {}).get('evaluation_domain')=='synthetic':self.schedule.configure(text='Próba techniczna · syntetyczne tablice. '+self.schedule.cget('text'))
            else:self.schedule.configure(text=words.schedule(terms))
            self.unit_labels['interval_epochs'].configure(text=words.epoch_unit(policy['interval_epochs']))
            if not busy:
                from ..config import SESSION
                ui=SESSION.data.setdefault('ui',{})
                ui['dynamic_mz_stage_policy' if self.mode=='staged' else 'dynamic_mz_policy']=policy
                ui['dynamic_mz_mode']=self.mode
                if self.mode=='staged':ui['dynamic_mz_stage_plan']=plan
            count=self.info['train_images'] if self.info else None
            self.total.configure(text=f'Łączny limit: {floor_percent(count,policy["total_percent"])} nowych obrazów (TRAIN₀: {count}).' if count is not None else 'Łączny limit obrazów: —')
            eligible=sum(n>=policy['min_val_instances'] for n in self.info['coverage'].values()) if self.info else None
            if self.info:
                counts=self.info['coverage'].values();low=sum(0<n<policy['min_val_instances'] for n in counts);absent=sum(n==0 for n in counts)
                covered=sum(n for n in counts if n>=policy['min_val_instances'])
                mode='do wyboru' if self.mode=='staged' else 'w medianie'
                coverage=f'VAL: {sum(counts)} znaków · {mode} {eligible}/36 klas ({covered} oznaczeń).\nZa mało przykładów: {low} klas · brak oznaczeń: {absent}.'
            else:coverage='VAL: odczytywanie danych…' if self.current_source else 'Wybierz wariant PZ1.'
            self.coverage.configure(text=coverage)
            recipe=self.override or (self.info or {}).get('recipe')
            if recipe and not self._effects_initialized:
                from ..training.pz1_effect_sets import from_recipe
                self.effect_set=from_recipe(recipe);self._effects_initialized=True
            if training:
                frozen_effects=((getattr(run,'training_protocol_requested',None) or {}).get('dynamic_mz') or {}).get('effect_set')
                if frozen_effects:self.effect_set=frozen_effects
            self._fit_effect_name()
            self.effects_preview.configure(state='normal' if self.effect_set and not busy else 'disabled')
            blocked=('Brak klas spełniających minimum w VAL.' if self.mode=='staged' else 'Mniej niż dwie klasy spełniają minimum w VAL.') if eligible is not None and eligible<(1 if self.mode=='staged' else 2) else ''
            if count is not None and min(policy['block_images'],floor_percent(count,policy['block_percent']),floor_percent(count,policy['total_percent']))<1:
                blocked='Limit po zaokrągleniu wynosi 0 obrazów. Zwiększ limit, aby umożliwić dodatki.'
            self.notice.configure(text=self.error or blocked)
        except (ValueError,tk.TclError) as exc:self.notice.configure(text=str(exc))
        self.scrolling.attach()

    def _fit_effect_name(self,event=None):
        narrow=self.appearance.winfo_width()<self.effects_choose.winfo_reqwidth()+self.effects_preview.winfo_reqwidth()+300
        self.effects_title.configure(wraplength=200 if narrow else 120)
        self.recipe_label.grid_configure(row=1 if narrow else 0,column=0 if narrow else 2,columnspan=3 if narrow else 1,pady=(4,0) if narrow else 0)
        for widget in (self.effects_choose,self.effects_preview):widget.grid_configure(row=1 if narrow else 0,pady=(4,0) if narrow else 0)
        items=(self.effect_set or {}).get('items',[])
        count=len(items);noun='profile' if count%10 in (2,3,4) and count%100 not in (12,13,14) else 'profili'
        label=items[0]['profile']['name'] if count==1 else ((self.effect_set or {}).get('name') or 'Zestaw')+f' · {count} {noun}' if items else 'Wybierz profil'
        measure=font.nametofont('TkDefaultFont').measure
        width=max(12,self.recipe_label.winfo_width())
        full=label
        while label and measure(label)>width:label=label[:-1]
        if label!=full:label=label[:-1]+'…'
        self.recipe_label.configure(text=label)

    def choose_effects(self,*,preview=False):
        from .z4_effect_set_dialog import choose
        result=choose(self,preview=preview)
        if result is not None:
            self.effect_set=result;self._effects_initialized=True
            from ..config import SESSION
            SESSION.data.setdefault('ui',{})['dynamic_mz_effect_set']=result
            self.refresh()

    def configure_recipe(self):
        from .synthetic_plate_generator import open_plate_generator,default_plan_config
        current=getattr(self.host,'_procedural_plate_window',None)
        if current is not None and current.winfo_exists():
            if getattr(current,'_dynamic_recipe_owner',None) is self:current.lift();return
            return messagebox.showinfo(words.TITLE,'Zamknij bieżącą konfigurację nowych tablic przed otwarciem receptury treningu.',parent=self.frame)
        initial=self.override or (self.info or {}).get('recipe') or default_plan_config(self.host)
        source=self.current_source
        def accepted(config):
            if source!=self.current_source:raise ValueError('Zmieniono wariant PZ1. Otwórz konfigurację ponownie.')
            self.override=config;self.refresh()
        window=open_plate_generator(self.host,plan_callback=accepted,initial_config=initial,population_role='train')
        window._dynamic_recipe_owner=self
        window.status.set('Receptura zostanie zapisana z przebiegiem. Liczbę dodatków określają limity PZ2; rodzaje tablic i efekty pochodzą z tej konfiguracji.')

    def show_coverage(self):
        if not self.info:return
        window=tk.Toplevel(self.frame);window.title('Liczba znaków w VAL')
        table=ttk.Treeview(window,columns=('char','count','status'),show='headings',height=12)
        for key,title,width,anchor in (('char','Znak',65,'w'),('count','Ile razy w walidacji',170,'e'),('status','Udział w medianie',200,'w')):
            table.heading(key,text=title,anchor=anchor);table.column(key,width=width,anchor=anchor)
        table.pack(side='left',fill='both',expand=True)
        bar=ttk.Scrollbar(window,command=table.yview);bar.pack(side='right',fill='y');table.configure(yscrollcommand=bar.set)
        minimum=self.policy()['min_val_instances']
        for char,n in self.info['coverage'].items():
            table.insert('','end',values=(char,n,'Brak oznaczeń' if not n else 'Za mało przykładów' if n<minimum else 'Uwzględniona'))
        window.bind('<Escape>',lambda e:window.destroy());fit_dialog(window,self.frame.winfo_toplevel(),width=520,height=440,scale=True)

    def field_help(self,key):
        from .z4_dynamic_mz_help import show
        return show(self,key)

    def help(self):
        from PIL import Image,ImageTk
        window=tk.Toplevel(self.frame);window.title(words.TITLE)
        window.columnconfigure(0,weight=1);window.rowconfigure(0,weight=1)
        shell=ttk.Frame(window,padding=self.m['pad']);shell.grid(row=0,column=0,sticky='nsew')
        shell.columnconfigure(0,weight=1);shell.rowconfigure(0,weight=1)
        canvas=tk.Canvas(shell,highlightthickness=0,bg=self.app.palette['bg']);canvas.grid(row=0,column=0,sticky='nsew')
        bar=ttk.Scrollbar(shell,command=canvas.yview);bar.grid(row=0,column=1,sticky='ns');canvas.configure(yscrollcommand=bar.set)
        body=ttk.Frame(canvas);item=canvas.create_window(0,0,window=body,anchor='nw')
        title=ttk.Label(body,text=words.TITLE,font=('Segoe UI Semibold',11),wraplength=620)
        title.pack(anchor='w',pady=(0,self.m['gap']))
        description=ttk.Label(body,text=words.HELP,wraplength=620,justify='left');description.pack(fill='x')
        picture=Path(__file__).parents[1]/'assets/pz2_examples/dynamic_plate.png'
        if picture.is_file():
            with Image.open(picture) as original:image=original.convert('RGB')
            image.thumbnail((520,150));window._example=ImageTk.PhotoImage(image,master=window)
            ttk.Label(body,image=window._example).pack(pady=self.m['gap'])
            ttk.Label(body,text='Przykład: znak B na dodawanej tablicy.\nW TRAIN przed: 20 · dodano: 1 · po dodaniu: 21.',justify='center').pack()
        def resize(event):
            canvas.itemconfigure(item,width=event.width)
            title.configure(wraplength=max(180,event.width-12));description.configure(wraplength=max(180,event.width-12))
        canvas.bind('<Configure>',resize)
        body.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        FormScroll(body,canvas)
        ttk.Button(window,text='Zamknij',command=window.destroy,width=16).grid(row=1,column=0,sticky='e',padx=self.m['pad'],pady=self.m['gap'])
        window.bind('<Escape>',lambda e:window.destroy());fit_dialog(window,self.frame.winfo_toplevel(),width=680,height=610,scale=True)

    def _destroy(self,event):
        if event.widget is self.frame:
            self.closed=True
            if self.pending:self.frame.after_cancel(self.pending)
            if self._poll_id:self.frame.after_cancel(self._poll_id)
