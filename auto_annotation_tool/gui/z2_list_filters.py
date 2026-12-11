"""One read-only view of AT geometry, GT completeness, origin and acceptance."""
import tkinter as tk
from tkinter import ttk
from ..config import CONFIG
from ..plate_ground_truth import plate_text_reference,get_plate_ground_truth
from .z2_gt_readiness import plate_geometry_valid

TITLES=('Lp.','Fotografia','Zbiór','Stan AT','Stan GT','Przeznaczenie')
WEIGHTS=(7,29,18,19,14,13)
AT_ORDER=('Brak AT','BBOX','Propozycja Pose','Poprawne Pose','Pose do poprawy','Negatywne OK')


def facts(host,ann):
    cache=getattr(host,'_z2_list_facts',None)
    key=(id(getattr(host,'current_annotations',None)),getattr(host,'_preview_counter_version',0),
         getattr(host,'_preview_approval_version',0),id(getattr(host,'_preview_approved_filenames',None)),
         len(getattr(host,'_preview_approved_filenames',()) or ()))
    if not cache or cache[0]!=key:
        approved=getattr(host,'_get_preview_approved_filenames_base',lambda:set())()
        host._z2_list_facts=(key,{},approved)
        from ..campaign_manager import CAMPAIGN
        from ..campaign_image_identity import photograph_sha256
        host._z2_accepted_by_sha={photograph_sha256(e):e for e in CAMPAIGN.list_plate_approved_entries()} if CAMPAIGN.get_active_project_name() else {}
    store=host._z2_list_facts[1]
    if id(ann) in store:return store[id(ann)]
    plates=[d for d in getattr(ann,'detections',[]) if str(d.label).lower() in CONFIG.PLATE_LABELS]
    approved=bool(getattr(ann,'_approved_for_training',False) or str(ann.filename).lower() in host._z2_list_facts[2])
    from .resource_list_presentation import photo_index
    from ..campaign_image_identity import photograph_sha256
    snapshot=host._z2_accepted_by_sha.get(photograph_sha256(photo_index(host).get(ann.filename,{})))
    if snapshot:
        from .z2_manifest_runtime import _annotation_covered_by_approved_snapshot
        approved=(not snapshot.get('plates')) if not plates else approved or _annotation_covered_by_approved_snapshot(ann,snapshot)
    # Negative acceptance is a valid native decision; text does not apply.
    if plates and approved:
        checker=getattr(host,'_preview_annotation_can_be_approved_for_export',None)
        if callable(checker):approved=bool(checker(ann))
    geometry=set();origins=set();gt=set();texts=[]
    for plate in plates:
        attrs=plate.attributes or {};shape=getattr(plate,'geometry',None) or {}
        if attrs.get('source_pose_proposal') or attrs.get('auto_pose_proposal') or attrs.get('auto_proposal')=='true':kind='Propozycja Pose'
        elif not getattr(plate,'polygon',None) or shape.get('bbox_fallback') or (attrs.get('source_provider')=='wasilewski' and not shape.get('manual_edit') and attrs.get('manually_edited')!='true' and attrs.get('pose_corner_identity')!='confirmed'):kind='BBOX'
        elif plate_geometry_valid(plate):kind='Poprawne Pose'
        else:kind='Pose do poprawy'
        geometry.add(kind)
        origin=str(attrs.get('annotation_origin') or '').lower()
        if attrs.get('manually_edited')=='true' or attrs.get('manual_source') or origin=='manual':origins.add('Manual')
        elif origin=='auto':origins.add('Auto')
        elif origin=='external_reference' or attrs.get('source_provider') or attrs.get('character_reference_provider'):origins.add('Referencje zewnętrzne')
        elif getattr(plate,'_cvat_source','')=='manual':origins.add('Manual')
        elif attrs.get('auto_source') or attrs.get('auto_proposal')=='true' or getattr(plate,'_cvat_source','')=='auto' or attrs.get('cvat_source')=='auto':origins.add('Auto')
        else:origins.add('Nieustalone')
        completeness,_=plate_text_reference(attrs)
        gt.add({'full':'Pełne GT','partial':'Częściowe GT','missing':'Brak GT','ambiguous':'GT do kontroli'}[completeness])
        texts.append(get_plate_ground_truth(attrs))
    if not plates:
        geometry.add('Negatywne OK' if approved else 'Brak AT')
        gt.add('Nie dotyczy' if approved else 'Brak GT')
    at=' + '.join(k for k in AT_ORDER if k in geometry)
    gt_label=next(iter(gt)) if len(gt)==1 else 'Mieszane GT'
    nok=bool(geometry & {'Brak AT','BBOX','Propozycja Pose','Pose do poprawy'})
    result=dict(at=at,at_states=geometry,gt=gt_label,gt_states=gt,origins=origins,
                origin=' + '.join(sorted(origins)) or 'Nieustalone',approved=approved,nok=nok,
                review='OK' if approved else 'Nie zatwierdzone',texts=texts)
    store[id(ann)]=result
    return result


def matches(host,ann):
    variables=getattr(host,'_resource_list_filters',None)
    if not variables:return True
    query,collection,at,purpose,gt,origin,review=(v.get().strip() for v in variables)
    from .resource_list_presentation import photo_index,describe
    row=photo_index(host).get(ann.filename,{})
    query=query.casefold()
    f=facts(host,ann)
    if query and query not in ' '.join([row.get('name_display') or ann.filename,*f['texts']]).casefold():return False
    if collection!='Wszystkie':
        ident=collection if collection.startswith('collection-') else getattr(host,'_collection_filter_ids',{}).get(collection)
        if ident not in row.get('collection_ids',[]):return False
    if at=='NOK':
        if not f['nok']:return False
    elif at!='Wszystkie' and at!=f['at'] and at not in f['at_states']:return False
    if gt!='Wszystkie' and gt!=f['gt']:return False
    if origin!='Wszystkie' and origin!=f['origin'] and origin not in f['origins']:return False
    if review!='Wszystkie' and review!=f['review']:return False
    if purpose=='Chronione' and not row.get('protected_train'):return False
    if purpose in ('train','val','test') and row.get('assigned_split')!=purpose:return False
    if purpose in ('Sortownia','Odłożone','Odrzucone') and purpose not in describe(host,ann)[0][-1]:return False
    return True


def sort_entries(host,entries):
    from .resource_list_presentation import describe
    choice=getattr(host,'_resource_sort_column',None)
    group=getattr(host,'_resource_group_var',None)
    group=group.get() if group else 'Bez grupowania'
    def key(pair):
        i,ann=pair;f=facts(host,ann);c=describe(host,ann)[0]
        groups={'Pochodzenie AT':f['origin'],'Zatwierdzenie':f['review'],'NOK / geometria':f['nok'],'Stan AT':f['at'],
                'Stan GT':f['gt'],'Zbiór':c[2],'Przeznaczenie':c[3]}
        values=(i,c[1],c[2],f['at'],f['gt'],c[3])
        return (groups.get(group,''),values[choice[0]] if choice else i)
    if not choice and group=='Bez grupowania':return entries
    return sorted(entries,key=key,reverse=bool(choice and choice[1]))


def refresh_summary(host):
    if len(getattr(host,'_resource_list_filters',()))!=7:return
    totals=dict(auto=0,manual=0,nok=0,ok=0)
    for index in getattr(host,'_preview_list_display_indices',[]):
        f=facts(host,host.current_annotations[index])
        totals['auto']+='Auto' in f['origins'];totals['manual']+='Manual' in f['origins']
        totals['nok']+=f['nok'];totals['ok']+=f['approved']
    for key,name in [('auto','ok'),('manual','corrected'),('nok','problem'),('ok','dirty')]:
        widget=getattr(host,f'preview_list_legend_{name}_count_lbl',None)
        if widget:widget.configure(text=str(totals[key]))
    host._z2_filter_summary=totals
    refresh_scope_counts(host)


def refresh_scope_counts(host):
    cache=getattr(host,'_z2_list_facts',None)
    if not cache:return
    pooled=getattr(host,'_z2_scope_counts',None)
    if not pooled or pooled[0]!=cache[0]:
        from ..input_collections import context
        manifest,_=context()
        queue=sum(not facts(host,a)['approved'] for a in host.current_annotations)
        host._z2_scope_counts=(cache[0],len(manifest.get('selected_images',[])),len(host.current_annotations),queue)
    _,project,pool,queue=host._z2_scope_counts
    selected=len(host.preview_listbox.curselection())
    visible=len(getattr(host,'_preview_list_display_indices',[]))
    host.preview_list_summary_var.set(f'Pula {pool} · Kolejka {queue}')
    if hasattr(host,'_resource_filter_status'):
        active=sum(v.get()!="Wszystkie" for v in host._resource_list_filters[1:])+bool(host._resource_list_filters[0].get().strip())
        host._resource_filter_status.set(f'Widoczne {visible} · Zaznaczone {selected} · Filtry {active}')


def install(host,parent):
    shell=ttk.Frame(parent);shell.columnconfigure(0,weight=1)
    variables=[tk.StringVar(value=v) for v in ('','Wszystkie','Wszystkie','Wszystkie','Wszystkie','Wszystkie','Wszystkie')]
    host._resource_list_filters=variables
    search=ttk.Frame(shell,style='ResourceSearch.TFrame',padding=2)
    search.grid(row=0,column=0,sticky='ew');search.columnconfigure(1,weight=1)
    from ..icons import IconManager
    search_icon=ttk.Label(search,style='ResourceSearch.TLabel')
    search_icon.grid(row=0,column=0,padx=(4,2))
    entry=ttk.Entry(search,textvariable=variables[0],style='ResourceSearch.TEntry')
    entry.grid(row=0,column=1,sticky='ew')
    hint=ttk.Label(search,text='Szukaj fotografii lub GT',font=entry.cget('font'),padding=0,style='ResourceSearch.TLabel')
    def placeholder(*args):
        if variables[0].get() or entry.focus_get() is entry:hint.place_forget()
        else:hint.place(in_=entry,x=4,y=2,relwidth=.97,height=max(1,entry.winfo_height()-4))
    hint.bind('<Button-1>',lambda e:entry.focus_set())
    for seq in ('<Configure>','<FocusIn>','<FocusOut>'):entry.bind(seq,placeholder,add='+')
    variables[0].trace_add('write',placeholder);shell.after_idle(placeholder)
    def clear(event=None):variables[0].set('');entry.focus_set();return 'break'
    clear_button=ttk.Button(search,command=clear,style='ResourceSearch.TButton')
    clear_button.grid(row=0,column=2,padx=2)
    def theme():
        palette=host.app.palette;style=ttk.Style(search)
        style.configure('ResourceSearch.TFrame',background=palette['field'],bordercolor=palette['border'],borderwidth=1,relief='solid')
        style.configure('ResourceSearch.TEntry',borderwidth=0,relief='flat',fieldbackground=palette['field'],padding=2)
        style.configure('ResourceSearch.TLabel',background=palette['field'],foreground=palette['muted'])
        style.configure('ResourceSearch.TButton',background=palette['field'],foreground=palette['fg'],borderwidth=0,padding=2)
        search_icon.configure(image=IconManager.get_image('search',16,master=search,color=palette['muted']))
        clear_button.configure(image=IconManager.get_image('x',16,master=search,color=palette['fg']))
    search._panel_surface_theme_handler=theme;search.apply_theme=theme;theme()
    entry.bind('<Escape>',clear);host._resource_search_entry=entry
    options=ttk.Frame(shell);options.grid(row=2,column=0,sticky='ew',pady=(3,2));options.columnconfigure(0,weight=1)
    active=tk.StringVar(value='Filtry: brak')
    host._resource_filter_status=active
    ttk.Label(options,textvariable=active,font=('Segoe UI',8),width=1).grid(row=0,column=0,sticky='ew')
    def advanced():
        host._open_preview_metric_filter_modal()
    from .z2_mt_assistance import install_toolbar
    install_toolbar(host,shell).grid(row=1,column=0,sticky='ew',pady=(4,2))
    host._resource_group_var=tk.StringVar(value='Bez grupowania')
    pending=[None]
    def apply():
        if pending[0]:shell.after_cancel(pending[0])
        pending[0]=None
        chosen=[v.get() for v in variables[1:] if v.get()!='Wszystkie']
        pool=variables[6].get()!='Wszystkie' or variables[4].get()!='Wszystkie' or host._resource_group_var.get()=='Zatwierdzenie'
        active.set(('Pula Z2' if pool else 'Kolejka')+f' · filtry: {len(chosen)}')
        host._refresh_preview_list(preserve_selection=True,render_current=True,invalidate_runtime=False,rebuild_state_cache=False)
    def changed(*args):
        if pending[0]:shell.after_cancel(pending[0])
        pending[0]=shell.after(250,apply)
    for variable in variables:variable.trace_add('write',changed)
    host._resource_group_var.trace_add('write',changed)
    host._apply_resource_filters=apply
    host.preview_listbox.bind('<<ListboxSelect>>',lambda e:refresh_scope_counts(host),add='+')
    return shell


def headings(host,parent,minimums=None):
    from .resource_list_presentation import headings as draw,photo_index
    def menu(column):
        old=getattr(host,'_resource_header_menu',None)
        if old is not None:old.destroy()
        popup=tk.Menu(parent,tearoff=0)
        def sort(reverse=False):
            host._resource_sort_column=(column,reverse)
            host._apply_resource_filters()
            header.refresh_heading()
        popup.add_command(label='Sortuj rosnąco',command=lambda:sort(False))
        popup.add_command(label='Sortuj malejąco',command=lambda:sort(True))
        popup.add_separator()
        variables=host._resource_list_filters
        f=[facts(host,a) for a in host.current_annotations]
        if column in (2,3,4,5):
            if column==2:
                from ..input_collections import context
                manifest,_=context();catalog=manifest.get('input_collections',{})
                names=[v['name'] for v in catalog.values()]
                labels={v['name']+(' · '+ident[-6:] if names.count(v['name'])>1 else ''):ident for ident,v in catalog.items()}
                host._collection_filter_ids=labels
                values=['Wszystkie',*sorted(labels)];variable=variables[1]
            elif column==3:values=['Wszystkie','NOK',*sorted({v['at'] for v in f}|set(AT_ORDER))];variable=variables[2]
            elif column==4:values=['Wszystkie','Pełne GT','Częściowe GT','Brak GT','Mieszane GT','GT do kontroli','Nie dotyczy'];variable=variables[4]
            else:values=['Wszystkie','train','val','test','Chronione','Sortownia','Odłożone','Odrzucone'];variable=variables[3]
            for value in values:
                ident=host._collection_filter_ids.get(value,value) if column==2 else value
                popup.add_radiobutton(label=value,variable=variable,value=ident)
        if column==3:
            for title,variable,values in [('Pochodzenie AT',variables[5],['Wszystkie','Auto','Manual','Referencje zewnętrzne','Nieustalone',*sorted({v['origin'] for v in f})]),('Zatwierdzenie',variables[6],['Wszystkie','OK','Nie zatwierdzone'])]:
                sub=tk.Menu(popup,tearoff=0)
                for value in dict.fromkeys(values):sub.add_radiobutton(label=value,variable=variable,value=value)
                popup.add_cascade(label=title,menu=sub)
        groups=tk.Menu(popup,tearoff=0)
        for value in ('Bez grupowania','Pochodzenie AT','Zatwierdzenie','NOK / geometria','Stan AT','Stan GT','Zbiór','Przeznaczenie'):
            groups.add_radiobutton(label=value,variable=host._resource_group_var,value=value)
        popup.add_cascade(label='Grupuj według',menu=groups)
        popup.add_separator()
        def reset():
            for v in variables[1:]:v.set('Wszystkie')
            host._resource_group_var.set('Bez grupowania');host._reset_preview_metric_filters()
        popup.add_command(label='Wyczyść wszystkie filtry',command=reset)
        popup.add_command(label='Przywróć proporcje kolumn',command=host.preview_listbox.reset_column_widths)
        host._resource_header_menu=popup
        try:popup.tk_popup(parent.winfo_pointerx(),parent.winfo_pointery())
        finally:popup.grab_release()
    header=draw(parent,TITLES,WEIGHTS,command=menu,minimums=minimums,sort_state_provider=lambda:getattr(host,'_resource_sort_column',None),column_list=host.preview_listbox)
    host._open_resource_header_menu=menu
    return header
