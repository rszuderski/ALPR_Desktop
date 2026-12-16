"""MZ presentation in the shared PZ1 source → preparation → composition funnel."""
import tkinter as tk
from tkinter import ttk
from .z4_pz1_composition_view import CompositionView,section,metrics,layout_columns
from . import z4_procedural_plan as controller
from . import z4_image_counts as image_counts
from .z4_pz1_help import Hint,decorate
from . import z4_pz1_copy as copy
from ..training import pz1_protocol as protocols


def build(host,parent):
    host._pz1_compact_ui=True;parent.configure(padding=0)
    host._pz1_protocol_state=dict(protocol=protocols.REAL_MIXED,evaluation={},result=None,notice='',phase='prepare')
    host._pz1_protocol_var=tk.StringVar(master=host.frame,value=protocols.REAL_MIXED)
    host._pz1_plan_widgets=[];host._pz1_mode_buttons={}
    host._ensure_step4_augmentation_profile('char')
    for name in ('split_src','split_out','split_mz_representation_status','split_procedural_summary'):
        setattr(host,name+'_var',tk.StringVar(master=host.frame,))
    host.split_progress_var=tk.DoubleVar(master=host.frame,value=0)
    host.split_aug_extra_var=tk.StringVar(master=host.frame,value='0');host.split_aug_enabled_var=tk.BooleanVar(master=host.frame,value=False)
    host.split_aug_composition_var=tk.StringVar(master=host.frame,value='mixed');host.split_aug_sample_var=tk.IntVar(master=host.frame,value=1)
    for name in ('originals','real_reason','final_shares','domain','notice','eval_identity','balance_note','source_hint','new_total'):
        setattr(host,'_pz1_'+name+('_var' if name in ('originals','domain','notice','new_total') else ''),tk.StringVar(master=host.frame,))
    host._pz1_proc_enabled=tk.BooleanVar(master=host.frame,);host._pz1_goal_mode=tk.StringVar(master=host.frame,value=controller.TRAIN_SELECTIONS[0])
    image_counts.initialize(host)
    from .z4_dataset_panels import _ensure_step4_pz1_section_styles
    _ensure_step4_pz1_section_styles(host)
    gap=metrics(parent)['gap']
    def button(parent,text,command,*,width=11,plan=True,**grid):
        widget=ttk.Button(parent,text=text,command=command,width=width,takefocus=True)
        widget.grid(**grid)
        if plan:host._pz1_plan_widgets.append(widget)
        return widget

    source=section(parent,1,host,'source');source.pack(fill='x',pady=(0,metrics(parent)['pad']))
    host._pz1_source_section=source
    source.columnconfigure(0,weight=1)
    modes=ttk.Frame(source);modes.grid(row=0,column=0,sticky='ew')
    groups=[]
    for col,kind in enumerate(protocols.PROTOCOLS):
        group=ttk.Frame(modes);groups.append(group)
        radio=ttk.Radiobutton(group,text=controller.DATASET_LABELS[kind],value=kind,variable=host._pz1_protocol_var,command=lambda:controller.switch_protocol(host))
        radio.pack(side='left');host._pz1_mode_buttons[kind]=radio
        Hint(group,host,kind).pack(side='left',padx=(metrics(parent)['icon_gap'],0))
        group.grid(row=0,column=col,sticky='w',padx=(0,gap))
    def wrap_modes(e):
        x=row=col=0
        for group in groups:
            width=group.winfo_reqwidth()+gap
            if x and x+width>e.width:x=col=0;row+=1
            group.grid_configure(row=row,column=col);x+=width;col+=1
    modes.bind('<Configure>',wrap_modes,add='+')
    domain=ttk.Label(source,textvariable=host._pz1_domain_var,padding=0,wraplength=1050)
    domain.grid(row=1,column=0,sticky='w',pady=(4,0))
    source.bind('<Configure>',lambda e:domain.configure(wraplength=max(200,e.width-24)),add='+')
    real=ttk.Frame(source);real.grid(row=2,column=0,sticky='ew',pady=(gap,0));real.columnconfigure(0,weight=1)
    host._pz1_real_source_frame=real
    entry=ttk.Entry(real,textvariable=host.split_src_var);entry.grid(row=0,column=0,sticky='ew',padx=(0,gap))
    host.split_src_entry=entry;host._pz1_plan_widgets.append(entry)
    from .path_entry import bind_path_entry
    bind_path_entry(entry,host.split_src_var)
    for column in (1,2,3):real.columnconfigure(column,uniform='source_actions')
    host._pz1_pick_source=button(real,'Wybierz…',host._pick_char_split_source_dir,row=0,column=1,padx=(0,gap),width=16,sticky='nsew')
    from .z4_dataset_preview import open_yolo_dataset_preview
    host._pz1_preview_button=button(real,'Podgląd',lambda:open_yolo_dataset_preview(host,host.split_src_var.get()),row=0,column=2,padx=(0,gap),width=16,plan=False,sticky='nsew')
    host._pz1_split_button=button(real,copy.LABELS['split']+'…',lambda:controller.open_split_details(host),row=0,column=3,width=16,padx=(0,gap),sticky='nsew')
    decorate(host._pz1_pick_source,'pick',host.app);decorate(host._pz1_preview_button,'preview',host.app)
    host._pz1_split_hint=Hint(real,host,'split');host._pz1_split_hint.grid(row=0,column=4)

    body=ttk.Frame(parent);body.pack(fill='x');host._pz1_funnel_body=body
    prep=section(body,2,host,'preparation');prep.grid(row=0,column=0,sticky='new')
    prep.columnconfigure(0,weight=1)
    host._pz1_evaluation_section=prep;host.split_augmentation_frame=prep
    from . import z4_pz1_recipe_view
    z4_pz1_recipe_view.build(host,prep,button)

    train=ttk.Frame(prep);train.grid(row=0,column=0,sticky='ew');host._pz1_train_methods=train
    train.columnconfigure(2,weight=1)
    host._pz1_pool=tk.StringVar(master=host.frame,value='plates')
    header=ttk.Frame(train)
    header.grid(row=0,column=0,columnspan=5,sticky='ew',pady=(0,5))
    header.columnconfigure(1,weight=1)
    host._pz1_ab_stage=ttk.Label(header,font=('Segoe UI Semibold',10),padding=0)
    host._pz1_ab_stage.grid(row=0,column=0,sticky='w')
    originals=ttk.Label(header,textvariable=host._pz1_originals_var,padding=0,justify='right')
    originals.grid(row=0,column=1,sticky='e',padx=gap)
    host._pz1_train_more=ttk.Menubutton(header,text='Ustawienia zaawansowane…',takefocus=True)
    host._pz1_train_more.grid(row=0,column=2,sticky='e')
    menu=tk.Menu(host._pz1_train_more,tearoff=False)
    host._pz1_train_more.configure(menu=menu)
    menu.add_cascade(label=copy.EFFECTS['render_quality'],menu=host._pz1_render_menus[None][0])
    host._pz1_plan_widgets.append(host._pz1_train_more)
    for col,title in enumerate(('Metoda','Nowe obrazy',copy.LABELS['effects'],'Materiał')):
        ttk.Label(train,text=title,font=('Segoe UI Semibold',9),padding=0).grid(row=1,column=col,sticky='w',padx=(0,gap),pady=(0,4))
    def real_toggle():
        host._pz1_pool.set('crops' if host.split_aug_enabled_var.get() else 'plates')
        host.split_aug_extra_var.set(str(getattr(host,'_pz1_real_last_count',1)) if host.split_aug_enabled_var.get() else '0')
    host._pz1_real_toggle=ttk.Checkbutton(train,text='Augmentacja wycinków',variable=host.split_aug_enabled_var,command=real_toggle)
    host._pz1_real_toggle.grid(row=2,column=0,sticky='w',padx=(0,gap),pady=3)
    host._pz1_real_budget=ttk.Spinbox(train,from_=0,to=100000,textvariable=host.split_aug_extra_var,width=9,justify='right')
    host._pz1_real_budget.grid(row=2,column=1,sticky='w',padx=(0,gap),pady=3)
    host._pz1_real_effects=button(train,copy.EFFECTS['current_crop'],lambda:host._open_step4_augmentation_modal('char'),row=2,column=3,padx=(0,gap),pady=3,width=18)
    host._pz1_proc_toggle=ttk.Checkbutton(train,text=copy.LABELS['procedural'],variable=host._pz1_proc_enabled,command=lambda:image_counts.toggle_train(host))
    host._pz1_proc_toggle.grid(row=3,column=0,sticky='w',padx=(0,gap),pady=3);host._pz1_plan_widgets.append(host._pz1_proc_toggle)
    host._pz1_proc_budget=ttk.Spinbox(train,from_=0,to=2000000,textvariable=host._pz1_image_counts['train'],width=9,justify='right')
    host._pz1_proc_budget.grid(row=3,column=1,sticky='w',padx=(0,gap),pady=3);host._pz1_plan_widgets.append(host._pz1_proc_budget)
    host._pz1_proc_config_button=button(train,'Konfiguruj…',lambda:controller.open_config(host),row=3,column=3,padx=(0,gap),pady=3,width=18)
    for w,kind in ((host._pz1_proc_config_button,'settings'),(host._pz1_real_effects,'effects')):
        decorate(w,kind,host.app)
    host._pz1_pool_select={}
    for number,kind,amount in ((2,'crops',host._pz1_real_budget),(3,'plates',host._pz1_proc_budget)):
        radio=ttk.Radiobutton(train,text='',variable=host._pz1_pool,value=kind,takefocus=True)
        radio.grid(row=number,column=2,sticky='w',padx=(0,gap))
        host._pz1_pool_select[kind]=radio
        amount.bind('<FocusIn>',lambda e,k=kind:host._pz1_pool.set(k),add='+')
    from .z4_effects_ui import PresetActions
    from .z4_crop_presets import open_effects
    def presets(create):
        if host._pz1_pool.get()=='crops':
            return open_effects(host,create)
        controller.open_config(host,action='create_effects' if create else 'pick_effects')
    host._pz1_train_presets=PresetActions(train,host.app,lambda:presets(True),lambda:presets(False))
    host._pz1_train_presets.grid(row=5,column=0,columnspan=5,sticky='ew',pady=(gap,0))
    for number,key in ((2,'augment'),(3,'procedural')):
        Hint(train,host,key).grid(row=number,column=4)
    host._pz1_real_only_widgets=(originals,host._pz1_real_toggle,host._pz1_real_budget,host._pz1_real_effects)
    host._pz1_real_reason_label=ttk.Label(train,textvariable=host._pz1_real_reason,padding=0,wraplength=520)
    host._pz1_real_reason_label.grid(row=4,column=0,columnspan=5,sticky='w',pady=(4,0))
    host._pz1_parent_hint=Hint(train,host,'parents')
    host._pz1_parent_hint.grid(row=4,column=4)
    host._pz1_effects_note=ttk.Label(train,padding=0,wraplength=520)
    host._pz1_effects_note.grid(row=6,column=0,columnspan=5,sticky='w',pady=(4,0))

    goals=ttk.Frame(prep);goals.grid(row=1,column=0,sticky='ew',pady=(gap,0))
    goals.columnconfigure(1,weight=1)
    ttk.Label(goals,text=copy.EFFECTS['plate_numbers'],padding=0).grid(row=0,column=0,sticky='w',padx=(0,gap))
    choice=ttk.Combobox(goals,textvariable=host._pz1_goal_mode,values=controller.TRAIN_SELECTIONS,state='readonly',width=22)
    choice.grid(row=0,column=1,sticky='w',padx=(0,gap));host._pz1_c_goal_choice=choice
    host._pz1_number_summary=ttk.Label(goals,textvariable=host._pz1_goal_mode,padding=0)
    host._pz1_number_summary.grid(row=0,column=1,sticky='w')
    host._pz1_number_summary.grid_remove()
    def goal_changed(event=None):
        if host._pz1_goal_mode.get()==controller.TRAIN_SELECTIONS[0]:controller.clear_class_goals(host)
        else:controller.open_histogram(host)
        host._refresh_dataset_split_cta_state()
    choice.bind('<<ComboboxSelected>>',goal_changed)
    host._pz1_histogram_button=button(goals,copy.LABELS['balance']+'…',lambda:controller.open_histogram(host),row=0,column=2,width=18,plan=False)
    decorate(host._pz1_histogram_button,'histogram',host.app)
    host._pz1_balance_hint=Hint(goals,host,'balance')
    host._pz1_balance_hint.grid(row=0,column=3,padx=(gap,0))
    host._pz1_goal_status_label=ttk.Label(prep,textvariable=host.split_mz_representation_status_var,wraplength=600,padding=0)
    host._pz1_goal_status_label.grid(row=2,column=0,sticky='w',pady=(3,0));host._pz1_synthetic_goals_label=host._pz1_goal_status_label
    quality=ttk.Frame(prep);quality.grid(row=3,column=0,sticky='ew',pady=(gap,0))
    quality.columnconfigure(0,weight=1);host._pz1_ab_quality=quality
    host._pz1_ab_criteria=ttk.Label(quality,padding=0)
    host._pz1_ab_criteria.grid(row=0,column=0,sticky='w')
    host._pz1_proc_quality=button(quality,'Kryteria jakości…',lambda:controller.open_config(host,action='quality'),row=0,column=1,width=18)
    decorate(host._pz1_proc_quality,'quality',host.app)
    Hint(quality,host,'quality').grid(row=0,column=2,padx=(gap,0))
    # Keep one action column across the methods, histogram and quality rows.
    method_buttons=(host._pz1_proc_config_button,host._pz1_real_effects,
                    host._pz1_histogram_button,host._pz1_proc_quality)
    widest=host._pz1_proc_quality
    widths={}
    for chars in range(13,19):
        widest.configure(width=chars)
        widths[chars]=widest.winfo_reqwidth()
    def align_methods(event):
        if not train.winfo_ismapped():return
        method=max(host._pz1_real_toggle.winfo_reqwidth(),host._pz1_proc_toggle.winfo_reqwidth())
        reserved=method+host._pz1_proc_budget.winfo_reqwidth()+host._pz1_parent_hint.winfo_reqwidth()+4*gap
        available=min((train.winfo_width()-reserved)//2,train.winfo_width()-reserved-round(143*metrics(train)['scale']))
        chars=max((n for n,width in widths.items() if width<=available),default=13)
        for action in method_buttons:
            if int(action.cget('width'))!=chars:action.configure(width=chars)
        # Header shares space with the stage title. Stop wrapping by truncation.
        remaining=train.winfo_width()-host._pz1_train_more.winfo_reqwidth()-host._pz1_ab_stage.winfo_reqwidth()-3*gap
        if str(originals.cget('wraplength'))!=str(max(150,remaining)):
            originals.configure(wraplength=max(150,remaining))
    train.bind('<Configure>',align_methods,add='+')
    train.bind('<Map>',align_methods,add='+')
    host._pz1_synthetic_eval_frame.bind('<Map>',lambda e:host._pz1_histogram_button.configure(width=18),add='+')
    host._pz1_qc_note=ttk.Label(prep,padding=0,wraplength=500,justify='left')
    host._pz1_qc_note.grid(row=4,column=0,sticky='w',pady=(max(4,gap//2),0))
    def wrap_notes(event):
        for label in (host._pz1_effects_note,host._pz1_goal_status_label,host._pz1_qc_note):
            label.configure(wraplength=max(200,event.width-2*metrics(prep)['pad']))
    prep.bind('<Configure>',wrap_notes,add='+')

    balance=section(body,3,host,'composition');balance.grid(row=0,column=1,sticky='new',padx=(gap,0))
    balance.columnconfigure(0,weight=1);host._pz1_balance_table=balance
    host._pz1_composition=CompositionView(balance,host);host._pz1_composition.grid(row=0,column=0,sticky='ew')
    host._pz1_real_lock=ttk.Label(balance,padding=0)
    host._pz1_real_lock.grid(row=1,column=0,sticky='w',pady=(gap,0))
    host._pz1_population_rows={role:[tk.StringVar(master=host.frame,value='—') for _ in range(3)] for role in (*protocols.ROLES,'total')}
    host._pz1_requested_rows={role:tk.StringVar(master=host.frame,value='0') for role in (*protocols.ROLES,'total')}
    host._pz1_source_column_widgets=[]
    def fit_columns(event=None):
        layout_columns(body,prep,balance,preparation_width=590)
    body.bind('<Configure>',fit_columns,add='+');host._pz1_fit_columns=fit_columns

    from .z4_pz1_lifecycle import primary_action,preview_result
    actions=ttk.Frame(host.step4_mode_body,padding=(0,6));host.btn_step4_split_frame=actions
    host.btn_step4_split=ttk.Button(actions,text='Utwórz dataset',command=lambda:primary_action(host),style='Accent.TButton',width=22)
    host.btn_step4_split.pack(side='right')
    host._pz1_result_preview=ttk.Button(actions,text='Przeglądaj dataset',command=lambda:preview_result(host),width=22)
    host._pz1_details_button=ttk.Button(actions,text='Szczegóły datasetu…',command=lambda:controller.show_details(host),width=22)
    host._pz1_result_action_gap=gap
    host._pz1_details_button.pack(side='right',padx=host._pz1_result_action_gap)
    host.split_feedback_frame=ttk.Frame(actions);host.split_feedback_frame.pack(side='left',fill='x',expand=True,padx=(0,gap))
    host.split_progress=ttk.Progressbar(host.split_feedback_frame,variable=host.split_progress_var,maximum=100)
    host.split_status=ttk.Label(host.split_feedback_frame,text='',wraplength=600,padding=0);host.split_status.pack(anchor='w')
    host.split_feedback_frame.bind('<Configure>',lambda e:host.split_status.configure(wraplength=max(100,e.width)),add='+')
    def changed(*args):
        state=host._pz1_protocol_state
        if (args and args[0]==str(host.split_src_var) and state.get('phase')=='extend'
                and state.get('extension_base') and host.split_src_var.get()!=state['extension_base']['path']):
            state['phase']='prepare';state.pop('extension_base',None);state.pop('submitted_counts',None)
        if args and args[0]==str(host.split_aug_extra_var):
            value=host.split_aug_extra_var.get()
            if value.isascii() and value.isdecimal() and int(value)>0:host._pz1_real_last_count=int(value)
        controller.invalidate_result(host)
        pending=getattr(host,'_pz1_refresh_after',None)
        if pending:host.frame.after_cancel(pending)
        host._pz1_refresh_after=host.frame.after(140,host._refresh_dataset_split_cta_state)
    for var in (host.split_src_var,host.split_aug_extra_var,host.train_pct,host.val_pct):var.trace_add('write',changed)
    controller.refresh_cta(host)
