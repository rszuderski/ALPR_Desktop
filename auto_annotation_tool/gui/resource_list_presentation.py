"""Read-only presentation of native photo identities; no raster/hash I/O."""
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk

SOURCE_NAMES={'photographs':'SAMPLE','wasilewski':'Wasilewski','uc3m':'UC3M','recovered':'Historia','native_reference':'FINAL500'}


def photo_index(host):
    from ..campaign_manager import CAMPAIGN
    key=CAMPAIGN.get_active_project_name()
    cached=getattr(host,'_resource_photo_index',None)
    # Native importer invalidates the campaign manifest cache on append. The
    # presentation index is rebuilt on project/iteration changes, not selection.
    token=(key,CAMPAIGN.get_current_iteration_num() if key else 0,getattr(CAMPAIGN,'_input_collection_revision',0))
    if cached and cached[0]==token:return cached[1]
    manifest=CAMPAIGN.load_ingest_manifest() if key else {}
    from ..input_collections import memberships
    result={}
    for row in manifest.get('selected_images',[]):
        aliases=row.get('external_sources',[])
        names=[Path(a.get('path','')).name for a in aliases if a.get('path')]
        name=next((n for n in names if not re.fullmatch(r'[0-9a-f]{64}',Path(n).stem)),row.get('name',''))
        item=dict(row,name_display=name,source_display=', '.join(dict.fromkeys(SOURCE_NAMES.get(a.get('kind'),a.get('kind','')) for a in aliases)))
        available_sources=item['source_display'].split(', ')
        item['source_display']=', '.join(dict.fromkeys(v['name'] for v in memberships(manifest,row))) or ', '.join(available_sources)
        for value in (row.get('source_identity_sha256'),row.get('content_sha256'),row.get('name')):
            if value:result[value]=item
    host._resource_photo_index=(token,result)
    return result


def headings(parent, titles, weights, command=None, minimums=None,sort_state_provider=None,column_list=None):
    import tkinter.font as tkfont
    from .z2_inline_hud import fit_text
    from .z2_image_listbox import column_widths
    style=ttk.Style(parent)
    shell=tk.Canvas(parent,width=1,height=26,highlightthickness=0,bd=0,
                    bg=style.lookup('Panel.TFrame','background') or '#18241d')
    font=tkfont.Font(root=parent,family='Segoe UI',size=9)
    sort_state=[None,False]
    def paint(event):
        shell.delete('all');x=-column_list._column_offset if column_list else 0
        current=sort_state_provider() if sort_state_provider else sort_state
        widths=column_list.get_column_widths() if column_list and column_list._column_width_values else column_widths(event.width,weights,minimums)
        for column,(title,width) in enumerate(zip(titles,widths)):
            if current and current[0]==column and column_list is None:title+=(' ↓' if current[1] else ' ↑')
            shell.create_text(x+5,13,anchor='w',text=fit_text(title,font,max(1,width-(24 if column_list and column else 10))),font=font,
                              fill=style.lookup('TLabel','foreground') or '#c9d6bd')
            if column_list and column:
                from ..icons import IconManager
                rotation=180 if current and current[0]==column and not current[1] else 0
                shell.create_image(x+width-15,13,image=IconManager.get_image('chevron-down',16,master=shell,color=style.lookup('TLabel','foreground') or '#c9d6bd',rotation=rotation))
            x+=width
    shell.bind('<Configure>',paint)
    shell.refresh_heading=lambda:paint(type('Size',(),{'width':shell.winfo_width()})())
    shell.bind('<<ThemeChanged>>',lambda event:paint(type('Size',(),{'width':shell.winfo_width()})()))
    if command:
        def clicked(event):
            if column_list and boundary(event.x) is not None:
                i=boundary(event.x);drag[:]=[i,event.x,column_list.get_column_widths()[i]];return 'break'
            x=-column_list._column_offset if column_list else 0
            widths=column_list.get_column_widths() if column_list and column_list._column_width_values else column_widths(shell.winfo_width(),weights,minimums)
            for i,width in enumerate(widths):
                x+=width
                if event.x<x:
                    if not sort_state_provider:sort_state[:]=[i,not sort_state[1] if sort_state[0]==i else False]
                    command(i)
                    paint(type('Size',(),{'width':shell.winfo_width()})())
                    break
        shell.bind('<Button-1>',clicked);shell.configure(cursor='hand2')
    if column_list:
        drag=[]
        def boundary(x):
            edge=-column_list._column_offset
            for i,width in enumerate(column_list.get_column_widths()):
                edge+=width
                if i and abs(x-edge)<=5:return i
            return None
        def motion(event):
            if drag:column_list.resize_column(drag[0],drag[2]+event.x-drag[1])
            else:shell.configure(cursor='sb_h_double_arrow' if boundary(event.x) is not None else 'hand2')
        def released(event):
            if drag:column_list.resize_column(drag[0],drag[2]+event.x-drag[1],persist=True);drag.clear()
        def double(event):
            i=boundary(event.x)
            if i is not None:drag.clear();column_list.fit_column(i);return 'break'
        shell.bind('<Motion>',motion);shell.bind('<B1-Motion>',motion);shell.bind('<ButtonRelease-1>',released)
        shell.bind('<Double-Button-1>',double)
    return shell


def describe(host, record, *, z3=False, label=''):
    index=photo_index(host)
    if z3:
        sha=record.get('source_file_sha256') or str(record.get('source_image_id','')).removeprefix('img-sha256-')
        row=index.get(sha,{})
        source_id=record.get('source_annotation_id','')
        token=id(host.preview_metadata)
        cached=getattr(host,'_resource_plate_numbers',None)
        if not cached or cached[0]!=token:
            groups={}
            for value in host.preview_metadata.values():
                groups.setdefault(value.get('source_file_sha256'),set()).add(value.get('source_annotation_id',''))
            def order(value):
                tail=value.rsplit(':',1)[-1]
                return (0,int(tail)) if tail.isdigit() else (1,value)
            numbers={(s,a):i+1 for s,ids in groups.items() for i,a in enumerate(sorted(ids,key=order))}
            host._resource_plate_numbers=(token,numbers)
        number=host._resource_plate_numbers[1].get((sha,source_id),1)
        provider_id,_,source_index=source_id.partition(':')
        if source_index.isdigit():
            for scene in [row.get('external_annotation')]+row.get('annotation_alternatives',[]):
                if scene and scene.get('provider')==provider_id:
                    indices=sorted({p['source_index'] for p in scene.get('plates',[])})
                    if int(source_index) in indices:
                        number=indices.index(int(source_index))+1;break
        review=record.get('review_state') or {}
        selection=record.get('annotation_selection') or {}
        status=('Wybór wersji' if record.get('az_version_conflict') or selection.get('requires_version_selection') else 'Wersja zastąpiona' if selection.get('active') is False else 'Wykluczone' if (record.get('gold_state') or {}).get('excluded') else
                'Ref. zewn.' if record.get('status')=='perfect' and review.get('source')=='accepted_external_reference' else
                'Własne OK' if record.get('status')=='perfect' else 'Do korekty')
        provider=(review.get('character_reference') or {}).get('provider') or source_id.split(':')[0]
        if provider.startswith('plate-ann-'):provider='Historyczne'
        provider=SOURCE_NAMES.get(provider,provider)
        layout=record.get('plate_layout','?').replace('single_row','1R').replace('two_row_candidate','2R?').replace('two_row','2R')
        name=row.get('name_display') or record.get('source_image_name') or Path(record.get('source_image','')).name
        return (status,name,str(number),row.get('source_display',''),layout),row
    filename=str(getattr(record,'filename',''))
    row=index.get(filename,{})
    status=label[:-len(filename)].strip() if filename and label.endswith(filename) else str(getattr(record,'status',''))
    status=re.sub(r'^\d+[.)]?\s*','',status).strip()[:60]
    destination=getattr(host,'_resource_destinations',{}).get(row.get('source_identity_sha256'))
    destination={'sorter':'Sortownia','defer':'Odłożone','reject':'Odrzucone'}.get(destination,'')
    purpose=('CHR/' if row.get('protected_train') else '')+(destination or str(row.get('assigned_split','')))
    from .z2_list_filters import facts
    status=facts(host,record)['at']
    return (status,row.get('name_display') or filename,row.get('source_display',''),purpose),row


def matches(host, record, *, z3=False):
    if not z3 and len(getattr(host,'_resource_list_filters',()))==7:
        from .z2_list_filters import matches as filter_record
        return filter_record(host,record)
    variables=getattr(host,'_resource_list_filters',None)
    if not variables:return True
    query,source,status,purpose=(v.get().strip().casefold() for v in variables)
    if not query and source==status==purpose=='wszystkie':return True
    if query and not z3:
        from ..plate_ground_truth import get_plate_ground_truth
        filename=str(getattr(record,"filename",""))
        row=photo_index(host).get(filename,{})
        text=" ".join([row.get("name_display") or filename, *[get_plate_ground_truth(d.attributes or {}) for d in getattr(record,"detections",[])]])
        if query not in text.casefold():return False
    columns,row=describe(host,record,z3=z3)
    if query and z3:
        from ..plate_ground_truth import get_plate_ground_truth
        attrs=(record.get('plate_attributes') or record) if z3 else None
        texts=[get_plate_ground_truth(attrs)] if z3 else [get_plate_ground_truth(d.attributes or {}) for d in getattr(record,'detections',[])]
        if query not in ' '.join([*columns,*texts]).casefold():return False
    if source!='wszystkie' and source not in (columns[3] if z3 else columns[2]).casefold():return False
    if status!='wszystkie':
        value=columns[0].casefold() if z3 else row.get('annotation_quality','missing')
        wanted={'brak at':'missing','geometria at':'needs_fix','gotowe at':'ready'}.get(status,status)
        if wanted not in value:return False
    if purpose=='chronione' and not row.get('protected_train'):return False
    if purpose in ('train','val','test') and row.get('assigned_split')!=purpose:return False
    if purpose in ('sortownia','odłożone','odrzucone') and purpose not in columns[-1].casefold():return False
    return True


def install_filters(host,parent,*,z3=False):
    if not z3:
        from .z2_list_filters import install
        return install(host,parent)
    shell=ttk.Frame(parent);shell.columnconfigure(0,weight=1)
    variables=[tk.StringVar(value=v) for v in ('','Wszystkie','Wszystkie','Wszystkie')]
    host._resource_list_filters=variables
    search=ttk.Frame(shell);search.grid(row=0,column=0,columnspan=3,sticky='ew',pady=(0,4));search.columnconfigure(0,weight=1)
    entry=ttk.Entry(search,textvariable=variables[0]);entry.grid(row=0,column=0,sticky='ew')
    hint=ttk.Label(search,text='Szukaj: fotografia lub GT',cursor='xterm',font=entry.cget('font'),padding=0)
    def placeholder(*_):
        if variables[0].get() or entry.focus_get() is entry:hint.place_forget()
        else:hint.place(in_=entry,x=7,y=2,anchor='nw',width=max(1,entry.winfo_width()-14),height=max(1,entry.winfo_height()-4))
    hint.bind('<Button-1>',lambda e:entry.focus_set())
    entry.bind('<FocusIn>',placeholder);entry.bind('<FocusOut>',placeholder);entry.bind('<Configure>',placeholder)
    variables[0].trace_add('write',placeholder);shell.after_idle(placeholder)
    def clear(event=None):variables[0].set('');entry.focus_set();return 'break'
    ttk.Button(search,text='×',width=3,command=clear).grid(row=0,column=1,padx=(3,0))
    entry.bind('<Escape>',clear)
    host._resource_search_entry=entry
    from ..input_collections import context
    manifest,_=context()
    options=(('Wszystkie',*sorted({v['name'] for v in manifest.get('input_collections',{}).values()})),
             ('Wszystkie','Ref. zewn.','Własne OK','Do korekty','Wybór wersji','Wersja zastąpiona','Wykluczone') if z3 else ('Wszystkie','Brak AT','Geometria AT','Gotowe AT'),
             ('Wszystkie','train','val','test','Chronione','Sortownia','Odłożone','Odrzucone'))
    for i,values in enumerate(options):
        shell.columnconfigure(i,weight=1)
        ttk.Label(shell,text=('Źródło','Stan AT' if not z3 else 'Stan AZ','Przeznaczenie')[i],font=('Segoe UI',8)).grid(row=1,column=i,sticky='w')
        ttk.Combobox(shell,textvariable=variables[i+1],values=values,state='readonly',width=12).grid(row=2,column=i,sticky='ew',padx=(0,3))
    pending=[None]
    def apply():
        pending[0]=None
        if z3:host._rebuild_preview_listbox(preserve_selection=True)
        else:host._refresh_preview_list(preserve_selection=True,render_current=True,invalidate_runtime=False,rebuild_state_cache=False)
    def changed(*_):
        if pending[0]:shell.after_cancel(pending[0])
        pending[0]=shell.after(250,apply)
    for variable in variables:variable.trace_add('write',changed)
    return shell


def show_identity_details(host,*,z3=False):
    from tkinter import messagebox
    if z3:
        selected=host.plates_listbox.curselection()
        if not selected:return
        record=host.preview_metadata[host._listbox_pid_by_index[int(selected[0])]]
        columns,row=describe(host,record,z3=True)
        sha=record.get('source_file_sha256','');crop=record.get('crop_identity_sha256','')
    else:
        selected=host._get_selected_preview_actual_indices()
        if not selected:return
        record=host.current_annotations[int(selected[0])]
        columns,row=describe(host,record);sha=row.get('source_identity_sha256','');crop=''
    text='Fotografia: '+columns[1]+'\nSHA-256 fotografii: '+sha
    text+='\nZbiory fotografii: '+str(row.get('source_display',''))
    if crop:text+='\nSHA-256 wycinka: '+crop+'\nAT: '+str(record.get('source_annotation_id',''))
    text+='\nPodział: '+str(row.get('assigned_split',''))+'\nChronione przed train: '+str(row.get('protected_train',False))
    text+='\nŹródła: '+', '.join(dict.fromkeys(SOURCE_NAMES.get(a.get('kind'),a.get('kind','')) for a in row.get('external_sources',[])))
    if not z3:
        import json
        for i,plate in enumerate(getattr(record,'detections',[]),1):
            attrs=plate.attributes or {}
            if not attrs.get('external_character_boxes'):continue
            chars=json.loads(attrs['external_character_boxes'])
            partial=attrs.get('external_text_reference','')
            text+=f'\n\nTablica {i} · {attrs.get("source_annotation_id","")} · referencja tylko do odczytu'
            text+='\nPełne GT: '+(attrs.get('ground_truth_text') or 'brak')
            text+='\nTekst dostawcy (maski zachowane): '+(partial or 'nie podano')
            text+='\nOryginalny wielokąt: '+attrs.get('external_source_polygon','nie podano')
            text+='\nRamki i klasy AZ: '+json.dumps([dict(klasa=c.get('char') or '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'[c['class_id']],bbox=c['bbox']) for c in chars],ensure_ascii=False)
    messagebox.showinfo('Tożsamość zasobu',text,parent=host.frame)


def sort_z2_entries(host,entries):
    if len(getattr(host,'_resource_list_filters',()))==7:
        from .z2_list_filters import sort_entries
        return sort_entries(host,entries)
    choice=getattr(host,'_resource_sort_column',None)
    if choice is None:return entries
    column,reverse=choice
    if column==0:return sorted(entries,key=lambda pair:pair[0],reverse=reverse)
    return sorted(entries,key=lambda pair:describe(host,pair[1])[0][column-1].casefold(),reverse=reverse)


def sort_z2_column(host,column):
    old=getattr(host,'_resource_sort_column',None)
    host._resource_sort_column=(column, not old[1] if old and old[0]==column else False)
    host._refresh_preview_list(preserve_selection=True,render_current=False,invalidate_runtime=False,rebuild_state_cache=False)
