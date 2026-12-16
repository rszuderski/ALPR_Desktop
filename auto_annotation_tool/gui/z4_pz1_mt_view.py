"""MT uses the native creator and profiles inside the shared PZ1 funnel."""
from dataclasses import asdict
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox
from .z4_pz1_composition_view import CompositionView,section,metrics,layout_columns,preparation_text,show_new_count
from .z4_pz1_help import Hint,decorate
from . import z4_pz1_copy as copy
from ..workflow_context import resolve_work_context
from ..training.pz1_composition import project_counts
from ..training.pz1_procedural_plan import fingerprint
from ..training.train_composition import read_json


def signature(host):
    return fingerprint(dict(context=asdict(resolve_work_context(host)),mode=host._get_creator_source_mode(),
        xml=host.cvat_xml_var.get(),images=host.cvat_images_var.get(),ready=host.creator_ready_dataset_var.get(),
        ratios=[host.train_pct.get(),host.val_pct.get()],profile=asdict(host._get_step4_augmentation_profile('plate'))))


def source_info(host):
    from .z4_dataset_builder import _resolve_ready_plate_dataset_source
    return _resolve_ready_plate_dataset_source(host) if host._get_creator_source_mode()=='ready' else host._resolve_dataset_creator_inputs()


def remember(host,path,counts,meta):
    if not getattr(host,'_pz1_mt_funnel',False):return
    info=source_info(host)
    before=dict(info.get('counts') or {})
    requested=int(host._get_step4_augmentation_profile('plate').extra_count)
    if not before:
        augmentation=read_json(Path(path)/'augmentation_manifest.json')
        stats=augmentation.get('stats',{})
        before=dict(counts)
        if requested:before['train']=stats.get('train_before')
    if host._get_step4_augmentation_profile('plate').train_composition=='synthetic_only':before['train']=0
    reused=bool((meta or {}).get('reused_existing')) or (
        info.get('dataset_path') and Path(info['dataset_path']).resolve()==Path(path).resolve())
    host._pz1_mt_result=dict(path=str(path),counts=dict(counts),before={} if reused else before,
        requested={} if reused else dict(train=requested,val=0,test=0),signature=signature(host))
    refresh(host)


def ready_result(host):
    result=getattr(host,'_pz1_mt_result',None)
    return result if result and result['signature']==signature(host) else None


def primary_action(host):
    if ready_result(host):
        host._pz1_mt_result=None
        profile=host._get_step4_augmentation_profile('plate')
        if getattr(profile,'mt_presets',None):
            from dataclasses import replace
            host._set_step4_augmentation_profile('plate',replace(profile,mt_presets=[],extra_count=0,enabled=False))
        host.creator_aug_extra_var.set('0')
        host._refresh_dataset_creator_cta_state()
    else:
        from ..training.pz1_image_count import image_count
        try:
            if image_count(host.creator_aug_extra_var.get())>100000:raise ValueError('Maksymalnie 100000 nowych obrazów.')
        except ValueError as exc:
            host.ds_status.configure(text=str(exc));return
        host._create_dataset_thread()


def split_dialog(host):
    if host._step4_has_active_operation():return
    if host._get_creator_source_mode()=='ready':
        info=source_info(host);counts=info.get('counts',{})
        messagebox.showinfo('Zapisany podział',' · '.join(f'{r.upper()}: {counts.get(r,"—")}' for r in ('train','val','test'))+'\nPrzydziały i VAL/TEST pozostają bez zmian.',parent=host.frame);return
    window=tk.Toplevel(host.frame);window.title(copy.LABELS['split']);window.transient(host.frame.winfo_toplevel())
    frame=ttk.Frame(window,padding=16);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='Podział grup fotografii przed augmentacją.\nPrzyrost TRAIN zmienia udziały końcowe, bez ponownego dzielenia danych.').grid(row=0,column=0,columnspan=3,pady=(0,12))
    a=tk.DoubleVar(value=host.train_pct.get());b=tk.DoubleVar(value=host.val_pct.get())
    for row,(label,var) in enumerate((('TRAIN (%)',a),('VAL (%)',b)),1):
        ttk.Label(frame,text=label).grid(row=row,column=0,sticky='w')
        ttk.Scale(frame,from_=5,to=90,variable=var,length=260).grid(row=row,column=1,padx=10)
        ttk.Spinbox(frame,from_=5,to=90,textvariable=var,width=7).grid(row=row,column=2)
    def apply():
        if a.get()<=0 or b.get()<=0 or a.get()+b.get()>=100:
            messagebox.showwarning('Podział','Każda rola musi mieć dodatni udział.',parent=window);return
        host.train_pct.set(a.get());host.val_pct.set(b.get());host._update_ratio_labels();window.destroy();refresh(host)
    actions=ttk.Frame(frame)
    actions.grid(row=3,column=0,columnspan=3,sticky='e',pady=(metrics(frame)['pad'],0))
    actions.columnconfigure((0,2),uniform='actions')
    actions.columnconfigure(1,minsize=metrics(frame)['gap'])
    cancel=ttk.Button(actions,text='Anuluj',command=window.destroy,width=16)
    cancel.grid(row=0,column=0,sticky='ew')
    ttk.Button(actions,text='Zastosuj',command=apply,width=16).grid(row=0,column=2,sticky='ew')
    from .z4_dialog_geometry import fit_dialog
    window.bind('<Escape>',lambda event:cancel.invoke())
    fit_dialog(window,host.frame.winfo_toplevel());window.grab_set();cancel.focus_set()


def install(host):
    f=host.ds_creator_frame;gap=metrics(f)['gap'];host._pz1_mt_legacy_children=tuple(f.winfo_children())
    source=section(f,1,host,'mt_split');host._pz1_mt_source=source;source.columnconfigure(1,weight=1)
    modes=ttk.Frame(source);modes.grid(row=0,column=0,columnspan=3,sticky='w',pady=(0,gap));host._pz1_mt_modes=modes
    for col,(text,value) in enumerate(((copy.MT_XML_MODE,'xml'),('Zapisany dataset','ready'))):
        ttk.Radiobutton(modes,text=text,value=value,variable=host.creator_source_mode_var,command=host._on_creator_source_mode_change).grid(row=0,column=col,padx=(0,gap))
    host._pz1_mt_rows={};host._pz1_mt_inputs=[]
    specs=(('xml','Anotacje XML',host.cvat_xml_var,lambda:host.btn_pick_cvat_xml.invoke()),
           ('images',copy.MT_IMAGES,host.cvat_images_var,lambda:host.btn_pick_cvat_images.invoke()),
           ('ready','Dataset',host.creator_ready_dataset_var,lambda:host.btn_pick_creator_ready_dataset.invoke()))
    for key,text,var,command in specs:
        row=ttk.Frame(source);row.columnconfigure(1,weight=1)
        ttk.Label(row,text=text,padding=0,width=14).grid(row=0,column=0,sticky='w',padx=(0,gap))
        entry=ttk.Entry(row,textvariable=var);entry.grid(row=0,column=1,sticky='ew',padx=(0,gap))
        from .path_entry import bind_path_entry
        bind_path_entry(entry,var)
        button=ttk.Button(row,text='Wybierz…',command=command,width=12);button.grid(row=0,column=2)
        decorate(button,'pick',host.app)
        host._pz1_mt_inputs.append((key,entry,button));host._pz1_mt_rows[key]=row
    split=ttk.Frame(source);split.grid(row=3,column=0,columnspan=3,sticky='ew',pady=(gap,0));split.columnconfigure(0,weight=1)
    host._pz1_mt_split_text=ttk.Label(split,padding=0);host._pz1_mt_split_text.grid(row=0,column=0,sticky='w')
    host._pz1_mt_split_button=ttk.Button(split,text=copy.LABELS['split']+'…',command=lambda:split_dialog(host),width=18)
    host._pz1_mt_split_button.grid(row=0,column=1,sticky='nsew')
    source_buttons=[w for _,_,w in host._pz1_mt_inputs]+[host._pz1_mt_split_button]
    source_width=max(w.winfo_reqwidth() for w in source_buttons)
    source_height=max(w.winfo_reqheight() for w in source_buttons)
    for action in source_buttons:
        action.master.columnconfigure(action.grid_info()['column'],minsize=source_width)
        action.master.rowconfigure(0,minsize=source_height)
        action.grid_configure(sticky='nsew')
    body=ttk.Frame(f);host._pz1_mt_body=body
    prep=section(body,2,host,'mt_prep');prep.grid(row=0,column=0,sticky='new')
    host._pz1_mt_stage=ttk.Label(prep,font=('Segoe UI Semibold',10),padding=0)
    prep.columnconfigure(0,weight=1)
    host._pz1_mt_stage.grid(row=0,column=0,sticky='w',pady=(0,gap))
    # Only the settings determine column widths. A longer status must not move any field.
    settings=ttk.Frame(prep)
    settings.grid(row=1,column=0,sticky='w')
    for col,text in enumerate(('Metoda','Nowe obrazy',copy.LABELS['mt_effects'])):
        ttk.Label(settings,text=text,font=('Segoe UI Semibold',9),padding=0).grid(
            row=0,column=col,sticky='e' if col==1 else 'w',padx=(0,gap if col<2 else 0),pady=(0,4))
    method=ttk.Label(settings,text='Augmentacje TRAIN',padding=0)
    method.grid(row=1,column=0,sticky='w',padx=(0,gap))
    host._pz1_mt_count=ttk.Spinbox(settings,from_=0,to=100000,textvariable=host.creator_aug_extra_var,width=9,justify='right')
    host._pz1_mt_count.grid(row=1,column=1,sticky='e',padx=(0,gap))
    host._pz1_mt_effects=ttk.Button(settings,text=copy.EFFECTS['current_crop'],command=lambda:host._open_step4_augmentation_modal('plate'),width=18)
    host._pz1_mt_effects.grid(row=1,column=2,sticky='ew')
    decorate(host._pz1_mt_effects,'effects',host.app)
    Hint(settings,host,'mt_effects').grid(row=1,column=3,padx=(gap,0))
    ttk.Label(settings,text=copy.MT_COMPOSITION,padding=0).grid(row=2,column=0,sticky='nw',pady=(gap,0))
    options=ttk.Frame(settings)
    options.grid(row=2,column=1,columnspan=3,sticky='w',pady=(gap,0))
    for row,(text,value) in enumerate(copy.MT_OPTIONS):
        ttk.Radiobutton(options,text=text,value=value,variable=host.creator_aug_composition_var).grid(row=row,column=0,sticky='w')
    host._pz1_mt_options=options
    host._pz1_mt_effect_text=ttk.Label(prep,padding=0,wraplength=430,justify='left')
    from .z4_effects_ui import PresetActions
    from .z4_mt_scene_ui import open_effects
    host._pz1_mt_presets=PresetActions(prep,host.app,lambda:open_effects(host,True),lambda:open_effects(host,False))
    host._pz1_mt_presets.grid(row=2,column=0,sticky='ew',pady=(gap,0))
    host._pz1_mt_effect_text.grid(row=3,column=0,sticky='w',pady=(gap,0))
    quality=ttk.Frame(prep)
    quality.grid(row=4,column=0,sticky='ew',pady=(gap,0))
    quality.columnconfigure(1,weight=1)
    heading=ttk.Frame(quality)
    heading.grid(row=0,column=0,sticky='w')
    title=ttk.Label(heading,text=copy.LABELS['mt_quality'],padding=0)
    title.pack(side='left')
    info=Hint(heading,host,'mt_quality')
    icon_gap=metrics(prep)['icon_gap']
    info.pack(side='left',padx=(icon_gap,0))
    label_width=max(method.winfo_reqwidth(),title.winfo_reqwidth()+icon_gap+info.winfo_reqwidth())+gap
    settings.columnconfigure(0,minsize=label_width)
    quality.columnconfigure(0,minsize=label_width)
    note=ttk.Label(quality,text=copy.MT_QUALITY_NOTE,wraplength=300,padding=0,justify='left')
    note.grid(row=0,column=1,sticky='w')
    def wrap_notes(event):
        width=event.width-2*metrics(prep)['pad']
        host._pz1_mt_effect_text.configure(wraplength=max(180,width))
        note.configure(wraplength=max(140,width-label_width))
    prep.bind('<Configure>',wrap_notes,add='+')
    balance=section(body,3,host,'composition');balance.grid(row=0,column=1,sticky='new',padx=(gap,0));balance.columnconfigure(0,weight=1)
    host._pz1_mt_composition=CompositionView(balance,host);host._pz1_mt_composition.grid(row=0,column=0,sticky='ew')
    def fit(event=None):
        layout_columns(body,prep,balance,preparation_width=500)
    body.bind('<Configure>',fit,add='+')
    actions=ttk.Frame(host.step4_mode_body,padding=(0,6));host._pz1_mt_actions=actions
    host.btn_step4_create=ttk.Button(actions,text='Utwórz dataset',command=lambda:primary_action(host),style='Accent.TButton',width=23)
    host.btn_step4_create.pack(side='right')
    def preview():
        result=ready_result(host)
        if result:
            from .z4_dataset_preview import open_yolo_dataset_preview
            open_yolo_dataset_preview(host,result['path'])
    host._pz1_mt_preview=ttk.Button(actions,text='Przeglądaj dataset',command=preview,width=23)
    feedback=ttk.Frame(actions);feedback.pack(side='left',fill='x',expand=True,padx=(0,gap))
    host.ds_progress=ttk.Progressbar(feedback,variable=host.ds_progress_var,maximum=100)
    host.ds_status=ttk.Label(feedback,text='',padding=0,wraplength=600,justify='left')
    host.ds_status.pack(anchor='w')
    feedback.bind('<Configure>',lambda e:host.ds_status.configure(wraplength=max(100,e.width-gap)),add='+')
    host._pz1_mt_funnel=True
    for var in (host.cvat_xml_var,host.cvat_images_var,host.creator_ready_dataset_var,host.creator_aug_extra_var,host.creator_aug_composition_var,host.creator_source_mode_var,host.train_pct,host.val_pct):
        var.trace_add('write',lambda *a:host.frame.after_idle(lambda:refresh(host)))
    apply_layout(host)


def apply_layout(host):
    if not getattr(host,'_pz1_mt_funnel',False):return
    host.ds_creator_frame.configure(padding=0,style='TFrame')
    for widget in host._pz1_mt_legacy_children:widget.pack_forget()
    host._pz1_mt_source.pack(fill='x',pady=(0,metrics(host.frame)['pad']));host._pz1_mt_body.pack(fill='x')
    if getattr(host,'_step4_dataset_mode','plate')=='plate':
        host._pz1_mt_actions.pack(side='bottom',fill='x',before=host.ds_mode_scroll_host)
        host.ds_mode_description.pack_forget();host.step4_dataset_summary_frame.pack_forget()
        refresh(host)
    else:host._pz1_mt_actions.pack_forget()


def refresh(host):
    if not getattr(host,'_pz1_mt_funnel',False) or getattr(host,'_pz1_mt_refreshing',False):return
    host._pz1_mt_refreshing=True
    try:
        info=source_info(host);busy=host._step4_has_active_operation();campaign=bool(resolve_work_context(host).project)
        from ..training.pz1_image_count import image_count
        count_error=None
        try:
            if image_count(host.creator_aug_extra_var.get())>100000:raise ValueError('Maksymalnie 100000 nowych obrazów.')
        except ValueError as exc:count_error=str(exc)
        mode=host._get_creator_source_mode();profile=host._get_step4_augmentation_profile('plate');extra=int(profile.extra_count)
        for key,row in host._pz1_mt_rows.items():
            row.grid_remove()
            if (mode=='ready' and key=='ready') or (mode!='ready' and key!='ready'):
                row.grid(row=1 if key in ('xml','ready') else 2,column=0,columnspan=3,sticky='ew',pady=3)
        host._pz1_mt_modes.grid_remove() if campaign else host._pz1_mt_modes.grid()
        for key,entry,button in host._pz1_mt_inputs:
            entry.configure(state='disabled' if busy else 'readonly' if campaign or key=='ready' else 'normal')
            button.configure(state='disabled' if busy or campaign else 'normal')
        host._pz1_mt_split_button.configure(state='disabled' if busy or not info.get('ok') else 'normal')
        host._pz1_mt_split_text.configure(text='Zapisany podział · przydziały zachowane' if mode=='ready' else
            f'Podział źródła: {host.train_pct.get():g}% / {host.val_pct.get():g}% / {100-host.train_pct.get()-host.val_pct.get():g}% · grupy obrazów')
        result=ready_result(host);locked=busy or bool(result)
        host._pz1_mt_count.configure(state='disabled' if locked else 'normal')
        show_new_count(host._pz1_mt_count, bool(result))
        host._pz1_mt_stage.configure(text=preparation_text('ready',result['counts']) if result else preparation_text('prepare'))
        host._pz1_mt_effects.configure(state='disabled' if locked or not info.get('ok') or extra<=0 else 'normal')
        host._pz1_mt_presets.create.configure(state='disabled' if locked or not info.get('ok') else 'normal')
        host._pz1_mt_presets.select.configure(state='disabled' if locked or not info.get('ok') else 'normal')
        for w in host._pz1_mt_options.winfo_children():w.configure(state='disabled' if locked else 'normal')
        host._pz1_mt_effect_text.configure(text=copy.MT_NO_EXTRA if not extra else 'Zapisany profil efektów · tylko TRAIN. Wynik może być mniejszy po odrzuceniach.')
        presets=getattr(profile,'mt_presets',())
        if presets:
            used=sum(row['counts']['train'] for row in presets)
            if extra<used:
                count_error=copy.EFFECTS['preset_over']
            host._pz1_mt_effect_text.configure(text=f"{copy.EFFECTS['preset_summary']} · TRAIN {used} / {extra}     {copy.EFFECTS['current_crop']} · {max(0,extra-used)}")
        before=dict(info.get('counts') or {})
        if profile.train_composition=='synthetic_only':before['train']=0
        requested=dict(train=extra,val=0,test=0)
        if result:before=result['before'];requested=result['requested']
        planned=project_counts(before,requested) if requested else {}
        note='Podział grup zostanie ustalony przy zapisie.' if not before and not result else ''
        if result and requested.get('train') and before.get('train') is not None:
            accepted=result['counts']['train']-before['train']
            note=f'Przyjęto {accepted} z {requested["train"]} żądanych nowych obrazów.'
        host._pz1_mt_composition.update_counts(before,requested,planned,result['counts'] if result else None,
            reference=Path(result['path']).name if result else '',note=note)
        if result:
            host.btn_step4_create.configure(text='Nowy wariant ze źródła',state='disabled' if busy else 'normal')
            host.ds_status.configure(text='Zapisany dataset. Przeglądaj wynik lub wybierz „Dalej do treningu”.')
            host._pz1_mt_preview.pack(side='right',padx=(8,8),before=host.btn_step4_create)
        else:
            host._pz1_mt_preview.pack_forget()
            host.btn_step4_create.configure(text='Użyj gotowego datasetu' if mode=='ready' and not extra else 'Utwórz dataset')
        if count_error:
            host.btn_step4_create.configure(state='disabled');host.ds_status.configure(text=count_error)
        elif not result and profile.train_composition=='synthetic_only' and extra<=0:
            host.btn_step4_create.configure(state='disabled')
            host.ds_status.configure(text='Dla TRAIN tylko z augmentacji wpisz dodatnią liczbę obrazów.')
        if busy:host.ds_progress.pack(fill='x',pady=2,before=host.ds_status)
        else:host.ds_progress.pack_forget()
        if getattr(host,'_step4_dataset_mode','plate')=='plate' and hasattr(host,'btn_step4_next'):
            host.btn_step4_next.configure(state='normal' if result and not busy else 'disabled')
    finally:host._pz1_mt_refreshing=False
