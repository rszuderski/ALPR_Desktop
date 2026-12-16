"""One advanced form for the existing runtime protocol (legacy schema retained)."""
from __future__ import annotations
import tkinter as tk
from tkinter import ttk
from ..training import online_augmentation as online

POLICY_FIXED = "Stałe parametry"
POLICY_ADAPTIVE = "Automatyczny RAM-safe"
DEFAULTS = dict(memory_policy=POLICY_ADAPTIVE, amp=True, mosaic=0.0, cache=False,
                workers=0, plots=True, seed=0, optimizer='auto')


def ensure_vars(host):
    for key,value in DEFAULTS.items():
        name=f'ft_{key}_var'
        if getattr(host,name,None) is None:
            kind=tk.BooleanVar if isinstance(value,bool) else tk.IntVar if isinstance(value,int) else tk.DoubleVar if isinstance(value,float) else tk.StringVar
            setattr(host,name,kind(master=host.frame,value=value))


def disclosure(host,parent,title):
    from .mobile_canvas_ui import Disclosure
    palette=getattr(host.app,'palette',{})
    p=dict(surface=palette.get('panel','#252526'),border=palette.get('panel_border','#3c3c3c'),
           blue_bg=palette.get('panel_alt','#2d2d30'),blue=palette.get('fg','#eeeeee'))
    def settled(_opened):
        # A collapsed embedded window can leave the viewport below its new
        # height, suppressing the child's Configure event while it is offscreen.
        # Recompute once after this action, without polling or effect rendering.
        callback=getattr(host,'_sync_train_left_scrollregion',None)
        if callable(callback):host.frame.after_idle(callback)
    fold=Disclosure(parent,title,p=p,command=settled)
    fold.pack(fill='x',pady=(4,8))
    return fold


def build_panel(host,parent):
    ensure_vars(host)
    fold=disclosure(host,parent,'Ustawienia zaawansowane')
    host.ft_protocol_frame=fold
    frame=ttk.Frame(fold.body)
    frame.pack(fill='x')
    frame.columnconfigure(0,weight=1)
    host._ft_protocol_controls=[]
    host.ft_protocol_status_lbl=ttk.Label(frame,justify='left',wraplength=470,style='PanelMuted.TLabel')
    host.ft_protocol_status_lbl.grid(row=0,column=0,columnspan=4,sticky='ew',pady=(0,8))
    def control(widget,row,col,span=1,state='normal'):
        widget.grid(row=row,column=col,columnspan=span,sticky='w',padx=(0,8),pady=3)
        host._ft_protocol_controls.append((widget,state));return widget
    ttk.Label(frame,text='Polityka pamięci').grid(row=1,column=0,sticky='w')
    control(ttk.Combobox(frame,textvariable=host.ft_memory_policy_var,values=(POLICY_ADAPTIVE,POLICY_FIXED),width=23,state='readonly'),1,1,3,'readonly')
    control(ttk.Checkbutton(frame,text='AMP',variable=host.ft_amp_var),2,0)
    control(ttk.Checkbutton(frame,text='Cache',variable=host.ft_cache_var),2,3)
    ttk.Label(frame,text='Workers').grid(row=3,column=0,sticky='w')
    control(ttk.Spinbox(frame,from_=0,to=32,width=6,textvariable=host.ft_workers_var),3,1)
    control(ttk.Checkbutton(frame,text='Wykresy',variable=host.ft_plots_var),3,2,2)
    ttk.Label(frame,text='Seed').grid(row=4,column=0,sticky='w')
    control(ttk.Spinbox(frame,from_=0,to=2147483647,width=9,textvariable=host.ft_seed_var),4,1)
    ttk.Label(frame,text='Optimizer').grid(row=4,column=2,sticky='e',padx=4)
    control(ttk.Combobox(frame,textvariable=host.ft_optimizer_var,values=('auto','SGD','AdamW','Adam'),width=8,state='readonly'),4,3,state='readonly')
    ttk.Label(frame,textvariable=host.train_recommendation_note_var,wraplength=470,justify='left',style='PanelMuted.TLabel').grid(row=5,column=0,columnspan=4,sticky='ew',pady=(8,0))
    normal_grid=[(w,int(w.grid_info()['row']),int(w.grid_info()['column']),int(w.grid_info().get('columnspan',1))) for w in frame.winfo_children()]
    last_width=[None]
    def fit_options(event):
        if event.width<120 or last_width[0]==event.width:return
        last_width[0]=event.width
        small=event.width<500
        for w,row,col,span in normal_grid:
            new_row,new_col,new_span=row,col,span
            if small:
                if row==0:new_span=2
                elif row==1 and col==1:new_span=1
                elif row==2 and col==3:new_col=1
                elif row==3 and col==2:new_row,new_col,new_span=4,0,2
                elif row==4:
                    new_row=5 if col<2 else 6;new_col=col%2
                elif row==5:new_row,new_span=7,2
            w.grid_configure(row=new_row,column=new_col,columnspan=new_span)
            if isinstance(w,ttk.Label) and span==4:w.configure(wraplength=event.width-12)
            if isinstance(w,ttk.Combobox) and row==1:w.configure(width=18 if small else 23)
    frame.bind('<Configure>',fit_options,add='+')
    augmentation_host=ttk.Frame(fold.body)
    augmentation_host.pack(fill='x')
    build_augmentation_panel(host,augmentation_host)
    for key in DEFAULTS:
        getattr(host,f'ft_{key}_var').trace_add('write',lambda *_:refresh_visibility(host))
    refresh_visibility(host)
    return fold


def refresh_visibility(host):
    from . import z4_mz_experiment
    active=z4_mz_experiment.is_active(host)
    busy=bool(getattr(host,'_training_start_in_progress',False) or getattr(host,'_mz_validation_in_progress',False)
              or getattr(getattr(host,'trainer',None),'is_training',False))
    pinned=bool(getattr(host,'_get_pinned_step4_result_state',lambda:{})())
    for widget,state in getattr(host,'_ft_protocol_controls',[]):
        widget.configure(state='disabled' if active or busy or pinned else state)
    label=getattr(host,'ft_protocol_status_lbl',None)
    if label is not None:
        label.configure(text=('Wartości wynikają z wczytanego protokołu; edycja jest zablokowana.' if active else
            'Stałe: program nie zmienia nastaw. Automatyczny: może ograniczyć batch, rozdzielczość i kosztowne opcje. Zastosowane wartości będą widoczne w monitorowaniu i zapisane w historii.'))
    palette=getattr(getattr(host,'app',None),'palette',{})
    for fold in (getattr(host,'ft_protocol_frame',None),getattr(host,'training_monitor',None),getattr(host,'augmentation_fold',None)):
        if fold is None:continue
        fold.configure(bg=palette.get('panel','#252526'),highlightbackground=palette.get('panel_border','#3c3c3c'))
        fold.header.configure(bg=palette.get('panel_alt','#2d2d30'),fg=palette.get('fg','#eeeeee'),highlightbackground=palette.get('panel_alt','#2d2d30'))
        fold.body.configure(bg=palette.get('panel','#252526'))
    refresh_augmentation_summary(host)
    from .z4_dynamic_mz import refresh as refresh_dynamic_mz
    refresh_dynamic_mz(host)
    from .z4_training_design import refresh
    refresh(host)


def refresh_monitor(host):
    fold=getattr(host,'training_monitor',None)
    if fold is None:return
    trainer=getattr(host,'trainer',None)
    running=bool(getattr(trainer,'is_training',False))
    preparing=bool(getattr(host,'_training_start_in_progress',False))
    visible=bool(preparing or running or getattr(host,'current_run_id',None))
    if visible:
        if not fold.winfo_manager():fold.pack(fill='x',pady=(4,8))
        if not getattr(host,'_training_monitor_was_visible',False):fold.opened=True;fold._sync()
    else:fold.pack_forget()
    host._training_monitor_was_visible=visible
    from .z4_training_design import refresh
    refresh(host)
    for name in ('btn_pause_train','btn_stop_train'):
        button=getattr(host,name,None)
        if button is not None:
            if running:button.grid()
            else:button.grid_remove()
    label=getattr(host,'training_effective_label',None)
    run=getattr(trainer,'current_run',None)
    actual=dict((getattr(run,'training_protocol_snapshot',None) or {}).get('actual') or {})
    if label is not None:
        snapshot=getattr(run,'training_protocol_snapshot',None) or {}
        prefix='Argumenty rozstrzygnięte, przed inicjalizacją: ' if snapshot.get('capture_source')=='model_train_arguments' else 'Argumenty odczytane z trenera: '
        text=(prefix+', '.join(f'{key}={actual[key]}' for key in ('batch','imgsz','lr0','optimizer','amp','mosaic','cache','workers','seed') if key in actual)
            if actual else 'Zastosowane parametry: oczekiwanie na potwierdzenie przez proces treningu.')
        evidence=snapshot.get('augmentation_runtime') or {}
        if evidence:
            text+='\nAugmentacja potwierdzona: '+evidence['profile']
            optimizer=evidence.get('optimizer') or {}
            if optimizer:
                text+='\nOptymalizator runtime: '+optimizer['type']+'; LR grup: '+', '.join(str(g.get('lr','N/D')) for g in optimizer.get('groups',[]))
        if snapshot.get('deviation_reason'):
            text+='\n'+snapshot['deviation_reason']
        dynamic=snapshot.get('dynamic_mz') or {}
        if dynamic:
            text+=f'\nTRAIN: {dynamic.get("current_images","—")} obrazów · w tym dodane podczas treningu: {dynamic.get("added_images","—")}.'
            if dynamic.get('evaluation_domain')=='synthetic':text+=' VAL syntetyczny (protokół C).'
            last=dynamic.get('last_decision') or {}
            if last and not last.get('added_images'):
                from .z4_dynamic_mz_copy import REASONS
                text+=f'\nPo {last["epoch"]}. epoce: '+REASONS.get(last.get('reason'),'Brak zapisu przyczyny.')
        label.configure(text=text)


def collect(host) -> dict:
    ensure_vars(host)
    mosaic=float(host.ft_mosaic_var.get())
    if not 0 <= mosaic <= 1:raise ValueError('Mosaic: wpisz prawdopodobieństwo od 0 do 1.')
    workers=max(0,int(host.ft_workers_var.get()));seed=max(0,int(host.ft_seed_var.get()))
    adaptive=host.ft_memory_policy_var.get()!=POLICY_FIXED
    return dict(schema='alpr.fine_tune_runtime_protocol.v1',ui_fine_tune_protocol=True,
        memory_policy='adaptive' if adaptive else 'fixed',ram_safe_enabled=adaptive,
        amp=bool(host.ft_amp_var.get()),mosaic=mosaic,close_mosaic=0 if mosaic<=0 else None,
        cache=bool(host.ft_cache_var.get()),workers=workers,plots=bool(host.ft_plots_var.get()),
        seed=seed,optimizer=str(host.ft_optimizer_var.get() or 'auto'))


def request_protocol(host, *, fine_tune=False):
    recipe=collect_augmentation(host)
    if not hasattr(host,'ft_memory_policy_var'):return recipe
    values=collect(host)
    changed=any(getattr(host,f'ft_{key}_var').get()!=value for key,value in DEFAULTS.items())
    # Keep ordinary memory/optimizer defaults, but never omit online augmentation.
    result={**(values if fine_tune or changed else {}), **recipe}
    from .z4_dynamic_mz import collect as collect_dynamic_mz
    dynamic=collect_dynamic_mz(host)
    if dynamic:result.update(dynamic_mz=dynamic,ui_fine_tune_protocol=True,memory_policy='fixed',ram_safe_enabled=False)
    return result


def augmentation_variable_name(key):
    return 'ft_mosaic_var' if key=='mosaic' else f'ft_aug_{key}_var'


def collect_augmentation(host):
    target=getattr(host,'_get_selected_training_target',lambda:'plate')()
    if not hasattr(host,'ft_aug_profile_var'):
        mosaic=float(host.ft_mosaic_var.get()) if hasattr(host,'ft_mosaic_var') else 0.
        return online.make_recipe(online.CUSTOM if mosaic else online.NEUTRAL,target=target,values={'mosaic':mosaic})
    values={}
    for key in online.FIELDS:
        try:values[key]=float(getattr(host,augmentation_variable_name(key)).get())
        except (ValueError,tk.TclError):raise ValueError(f'{key}: wpisz liczbę.') from None
    values['augmentations']=None if host.ft_aug_albu_var.get()=='Domyślne biblioteki' else []
    recipe=online.make_recipe(host.ft_aug_profile_var.get(),target=target,values=values)
    recipe['close_mosaic']=int(recipe['close_mosaic'])
    return recipe


def apply_augmentation_profile(host):
    profile=host.ft_aug_profile_var.get()
    if profile==online.CUSTOM:
        refresh_augmentation_summary(host)
        return
    recipe=online.make_recipe(profile,target=host._get_selected_training_target())
    host._setting_augmentation_profile=True
    try:
        for key in online.FIELDS:getattr(host,augmentation_variable_name(key)).set(recipe[key])
        host.ft_aug_albu_var.set('Wyłączone' if recipe['augmentations']==[] else 'Domyślne biblioteki')
    finally:host._setting_augmentation_profile=False
    refresh_augmentation_summary(host)


def sync_augmentation_protocol(host, protocol):
    if not hasattr(host,'ft_aug_profile_var'):return
    for key in online.FIELDS:
        getattr(host,augmentation_variable_name(key)).set(protocol.get(key,''))
    recipe=protocol.get('online_augmentation') or {}
    host.ft_aug_profile_var.set(recipe.get('profile','Historyczny — brak pełnej receptury'))
    host.ft_aug_albu_var.set('Wyłączone' if protocol.get('augmentations')==[] else 'Domyślne biblioteki')
    refresh_augmentation_summary(host)


def refresh_augmentation_summary(host):
    label=getattr(host,'augmentation_summary',None)
    if label is None:return
    profile=host.ft_aug_profile_var.get()
    label.configure(text=f'Plan: {profile}. Potwierdzenie po uruchomieniu trenera.')
    # Update only the recipe line already shown at Start. Editing augmentation
    # must not rerun dataset/model qualification or replace a readiness warning.
    start_hint=getattr(host,'train_start_gate_hint_lbl',None)
    if start_hint is not None:
        prefix,separator,_=str(start_hint.cget('text')).rpartition('\nPlan augmentacji: ')
        if separator:start_hint.configure(text=f'{prefix}{separator}{profile}.')
    legacy=bool(getattr(host,'mz_mode_var',None) is not None and host.mz_mode_var.get() and getattr(host,'_mz_protocol',None)
                and not host._mz_protocol.get('training',{}).get('online_augmentation'))
    if legacy:label.configure(text='Odczyt archiwalny. Brakujące wartości pozostają nieustalone; start jest zablokowany.')
    elif not getattr(host,'_mz_applying_protocol',False):
        try:collect_augmentation(host)
        except (ValueError,TypeError,tk.TclError) as exc:label.configure(text=str(exc))
    target=getattr(host,'_get_selected_training_target',lambda:'plate')()
    host.augmentation_guard_label.configure(text=(
        'Odbicia MZ zablokowane: lustrzane znaki zachowują błędne klasy.' if target=='char' else
        'Odbicia MT zablokowane: wspólna permutacja narożników obu osi nie gwarantuje ich poprawnej kolejności.'))
    if legacy:host.augmentation_guard_label.configure(text='To zapis historyczny. Nowe treningi nie przejmują dawnych odbić ani nieznanej augmentacji.')
    details=getattr(host,'augmentation_additional_label',None)
    if details is not None:
        if legacy:text='Dodatkowe transformacje historyczne: N/D — brak pełnego zapisu.'
        elif host.ft_aug_albu_var.get()=='Wyłączone':text='Plan: bez dodatkowych losowych transformacji Albumentations.'
        else:
            items=online.library_contract().get('additional_plan')
            text=('Plan biblioteki: '+', '.join(f"{x['name']} p={x['p']}" for x in items if x['p'])+'. Pozostałe wyłączone.') if items else 'N/D — nie można odczytać listy dodatkowych transformacji.'
        details.configure(text=text)


def build_augmentation_panel(host,parent):
    host.ft_aug_profile_var=tk.StringVar(master=host.frame,value=online.NEUTRAL)
    host.ft_aug_albu_var=tk.StringVar(master=host.frame,value='Wyłączone')
    host.augmentation_summary=ttk.Label(parent,wraplength=470,justify='left',style='PanelMuted.TLabel')
    host.augmentation_summary.pack(fill='x',pady=(8,0))
    fold=disclosure(host,parent,'Augmentacja podczas treningu (Ultralytics)')
    host.augmentation_fold=fold;body=fold.body
    body.columnconfigure(0,weight=1)
    combo=ttk.Combobox(body,textvariable=host.ft_aug_profile_var,values=(online.NEUTRAL,online.LIBRARY,online.CUSTOM),state='readonly',width=37)
    combo.grid(row=0,column=0,columnspan=2,sticky='w',pady=(0,8))
    combo.bind('<<ComboboxSelected>>',lambda _:apply_augmentation_profile(host))
    host._ft_protocol_controls.append((combo,'readonly'))
    groups=[('Geometria',('fliplr','flipud','degrees','translate','scale','shear','perspective')),
            ('Kolor',('hsv_h','hsv_s','hsv_v','bgr')),
            ('Łączenie obrazów',('mosaic','mixup','cutmix')),
            ('Przebieg augmentacji',('multi_scale','close_mosaic'))]
    def edited(*_):
        if getattr(host,'_setting_augmentation_profile',False) or getattr(host,'_mz_applying_protocol',False):return
        host.ft_aug_profile_var.set(online.CUSTOM)
        refresh_augmentation_summary(host)
    row=1
    for title,keys in groups:
        ttk.Label(body,text=title,style='PanelMuted.TLabel').grid(row=row,column=0,columnspan=2,sticky='w',pady=(8,3));row+=1
        for key in keys:
            text,low,high,step=online.FIELDS[key]
            name=augmentation_variable_name(key)
            if not hasattr(host,name):setattr(host,name,tk.StringVar(master=host.frame,value='0'))
            var=getattr(host,name)
            ttk.Label(body,text=f'{text} ({key})',wraplength=320,justify='left').grid(row=row,column=0,sticky='w',pady=2)
            state='disabled' if key in ('fliplr','flipud') else 'normal'
            widget=ttk.Spinbox(body,textvariable=var,from_=low,to=high if high is not None else 100000,
                               increment=step,width=8,state=state)
            widget.grid(row=row,column=1,sticky='e',padx=(6,0),pady=2)
            host._ft_protocol_controls.append((widget,state))
            var.trace_add('write',edited);row+=1
    ttk.Label(body,text='Dodatkowe transformacje Albumentations',wraplength=300).grid(row=row,column=0,columnspan=2,sticky='w',pady=(8,3));row+=1
    combo=ttk.Combobox(body,textvariable=host.ft_aug_albu_var,values=('Wyłączone','Domyślne biblioteki'),state='readonly',width=19)
    combo.grid(row=row,column=0,columnspan=2,sticky='w',pady=(0,3));row+=1
    host._ft_protocol_controls.append((combo,'readonly'));host.ft_aug_albu_var.trace_add('write',edited)
    host.augmentation_additional_label=ttk.Label(body,wraplength=470,justify='left',style='PanelMuted.TLabel')
    host.augmentation_additional_label.grid(row=row,column=0,columnspan=2,sticky='ew',pady=(4,3));row+=1
    host.augmentation_guard_label=ttk.Label(body,wraplength=470,justify='left',style='PanelMuted.TLabel')
    host.augmentation_guard_label.grid(row=row,column=0,columnspan=2,sticky='ew',pady=(7,3));row+=1
    ttk.Label(body,text='Copy-Paste: N/D — wymaga masek segmentacji. auto_augment i erasing: N/D — tylko klasyfikacja.\nProfil neutralny zachowuje wymagane dopasowanie rozmiaru i normalizację wejścia.',
              wraplength=470,justify='left',style='PanelMuted.TLabel').grid(row=row,column=0,columnspan=2,sticky='ew')
    refresh_augmentation_summary(host)
    def wrap(event):
        width=max(160,event.width-12)
        if getattr(host,'_augmentation_wrap_width',None)==width:return
        host._augmentation_wrap_width=width
        fold.header.configure(wraplength=width,justify='left')
        host.augmentation_summary.configure(wraplength=width)
        for child in body.winfo_children():
            if isinstance(child,ttk.Label):
                span=int(child.grid_info().get('columnspan',1))
                child.configure(wraplength=width if span==2 else max(80,width-110))
    body.bind('<Configure>',wrap,add='+')
