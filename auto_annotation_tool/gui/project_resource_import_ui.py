"""Project resource operations used by Z1 gate windows and the Tools menu."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .. import input_collections
from .. import project_resource_import as service
from ..campaign_manager import CAMPAIGN
from ..icons import IconManager
from . import input_collections_ui
from .app_tooltips import schedule_simple_tooltip,hide_simple_tooltip


def _dialog(host, parent, title, *, width=None, height=None):
    owner=parent.winfo_toplevel()
    win=tk.Toplevel(owner)
    win.withdraw()
    win.title(title)
    win.transient(owner)
    win._previous_grab=owner.grab_current()

    def restore(event):
        if event.widget is not win:return
        previous=win._previous_grab
        if previous is not None and previous.winfo_exists() and not owner.grab_current():
            previous.grab_set()
        if owner.winfo_exists():owner.focus_set()

    win.bind('<Destroy>',restore,add='+')
    win.bind('<Escape>',lambda _:win.destroy())
    def show():
        if not win.winfo_exists():return
        win.update_idletasks()
        w=min(width or win.winfo_reqwidth(), max(320,owner.winfo_width()-24),win.winfo_screenwidth()-40)
        h=min(height or win.winfo_reqheight(),win.winfo_screenheight()-90)
        host.app._center_dialog_window(win,parent=owner,width=w,height=h)
        win.deiconify()
        win.grab_set()
        win.focus_set()
    win.after_idle(show)
    return win


def _run(host,parent,title,operation,on_complete=None):
    win=_dialog(host,parent,title,width=550)
    win.unbind('<Escape>')
    win.protocol('WM_DELETE_WINDOW',lambda:None)
    frame=ttk.Frame(win,padding=16);frame.pack(fill='both',expand=True)
    status=tk.StringVar(win,value='Przygotowanie…')
    ttk.Label(frame,textvariable=status,wraplength=500).pack(fill='x')
    bar=ttk.Progressbar(frame,maximum=100,mode='indeterminate');bar.pack(fill='x',pady=(10,0));bar.start()
    results=queue.Queue()
    key=CAMPAIGN.get_active_project_name()
    iteration=CAMPAIGN.get_current_iteration_num()
    def work():
        try:
            if (key,iteration)!=(CAMPAIGN.get_active_project_name(),CAMPAIGN.get_current_iteration_num()):
                raise ValueError('Projekt lub iteracja uległy zmianie.')
            result=operation(lambda percent,msg:results.put(('progress',percent,msg)))
            results.put(('done',result))
        except Exception as exc:
            from ..config import logger
            logger.exception('Operacja na zasobach: %s',title)
            results.put(('error',str(exc)))
    def poll():
        while True:
            try:event=results.get_nowait()
            except queue.Empty:break
            if event[0]=='progress':
                bar.stop();bar.configure(mode='determinate',value=event[1]);status.set(event[2])
                continue
            win.destroy()
            if event[0]=='error':
                host._resource_import_error=event[1]
                messagebox.showerror(title,event[1],parent=parent.winfo_toplevel())
            else:
                try:
                    if on_complete:on_complete(event[1])
                    if isinstance(event[1],dict) and event[1].get('message'):
                        host.app.update_status(event[1]['message'],'success')
                except Exception as exc:messagebox.showerror(title,str(exc),parent=parent.winfo_toplevel())
            return
        win.after(60,poll)
    host._resource_import_window=win;host._resource_import_error=None
    threading.Thread(target=work,daemon=True,name='project-resource-operation').start()
    win.after(60,poll)
    return win


def _ask(parent,title,body):
    return messagebox.askokcancel(title,body,parent=parent.winfo_toplevel())


def _import_dialog(host,parent,source=None,*,photographs=False,on_complete=None):
    win=_dialog(host,parent,'Dodaj fotografie' if photographs else 'Importuj anotowany zbiór danych',width=680)
    frame=ttk.Frame(win,padding=14);frame.pack(fill='both',expand=True);frame.columnconfigure(1,weight=1)
    path=tk.StringVar(win,value=str(source or ''));name=tk.StringVar(win,value=Path(source).name if source else '')
    note=tk.StringVar(win);default_name=[name.get()]
    def choose():
        selected=filedialog.askdirectory(parent=win,title='Folder zbioru',mustexist=True)
        if not selected:return
        path.set(selected)
        if not name.get().strip() or name.get()==default_name[0]:name.set(Path(selected).name)
        default_name[0]=Path(selected).name
        if not photographs:
            types=service.discover_sources(selected)
            if len(types)==1 and types[0][0] in formats:fmt.set(formats[types[0][0]])
    ttk.Label(frame,text='Folder').grid(row=0,column=0,sticky='w')
    ttk.Entry(frame,textvariable=path,state='readonly').grid(row=0,column=1,sticky='ew',padx=8)
    ttk.Button(frame,text='Wybierz…',command=choose).grid(row=0,column=2)
    ttk.Label(frame,text='Nazwa zbioru').grid(row=1,column=0,sticky='w',pady=7)
    ttk.Entry(frame,textvariable=name).grid(row=1,column=1,columnspan=2,sticky='ew',padx=(8,0))
    ttk.Label(frame,text='Opis').grid(row=2,column=0,sticky='w')
    ttk.Entry(frame,textvariable=note).grid(row=2,column=1,columnspan=2,sticky='ew',padx=(8,0))
    formats={k:v for k,v in service.IMPORT_FORMATS.items() if k!='photographs'}
    fmt=tk.StringVar(win,value=next(iter(formats.values())))
    if source and not photographs:
        found=service.discover_sources(source)
        if len(found)==1 and found[0][0] in formats:fmt.set(formats[found[0][0]])
    if not photographs:
        ttk.Label(frame,text='Format anotacji').grid(row=3,column=0,sticky='w',pady=8)
        ttk.Combobox(frame,values=list(formats.values()),textvariable=fmt,state='readonly').grid(row=3,column=1,columnspan=2,sticky='ew',padx=(8,0))
    def submit():
        try:
            if not path.get():raise ValueError('Wybierz folder zbioru.')
            key='photographs' if photographs else next(k for k,v in formats.items() if v==fmt.get())
            folder=service.import_sources(path.get(),key)[0][1]
            collection=input_collections.new_collection(name.get(),note.get(),format_adapter=key,import_locator=str(folder))
        except (ValueError,OSError) as exc:messagebox.showerror(win.title(),str(exc),parent=win);return
        def count_records(progress):
            count=sum(1 for _ in service._descriptors(key,folder))
            if not count:raise ValueError('W wybranym folderze nie znaleziono fotografii w tym formacie.')
            return count
        def confirm(count):
            if not _ask(win,'Dołącz zbiór',f"{collection['name']} · {count} pozycji źródłowych\n{folder}\n\nFotografie zostaną scalone według SHA. "+('Anotacje zostaną dołączone do zasobów AT, GT i AZ.' if not photographs else 'Nowe fotografie trafią do puli projektu.')):return
            win.destroy()
            _run(host,parent,'Dołączanie zbioru',lambda progress:service.append_project_resources(CAMPAIGN,folder,progress=progress,input_collection=collection,format_key=key),on_complete)
        _run(host,win,'Sprawdzenie liczby pozycji źródłowych',count_records,confirm)
    ttk.Button(frame,text='Sprawdź zakres…',command=submit).grid(row=4,column=1,columnspan=2,sticky='e',pady=(12,0))
    return win


def open_import(host,*,parent=None,source=None,on_complete=None,refresh_only=False,operation=None):
    """Compatibility entry point for existing Z1/Z2 callers."""
    parent=parent or host.frame
    if operation:return _run(host,parent,'Zasoby projektu',operation,on_complete)
    if refresh_only:
        if (CAMPAIGN.load_ingest_manifest() or {}).get('resource_import_in_progress'):
            if not _ask(parent,'Wznów import','Dokończyć zapis zasobów z punktu kontrolnego bieżącej iteracji?'):return
            return _run(host,parent,'Wznawianie importu',lambda p:service.append_project_resources(CAMPAIGN,None,progress=p),on_complete)
        return _run(host,parent,'Odczyt zasobów',lambda _:service.project_resource_overview(CAMPAIGN),on_complete)
    return _import_dialog(host,parent,source,on_complete=on_complete)


def launch_sorter(host,parent,**scope):
    from ..ranking import sorter_bridge
    from .phone_connection import owner_for
    def prepared(result):
        owner=owner_for(host.app.root)
        owner.bridge.material_received=lambda data:owner.post(lambda:host.app._receive_sorter_training_material(data))
        owner.bridge.presentation_received=lambda data:owner.post(lambda:host.app._receive_sorter_presentation(data))
        sorter_bridge.set_preview_owner(owner.bridge.environment)
        sorter_bridge.launch(project_path=result['project'])
        host.app.update_status('Otwarto projekt klasyfikacji w Sortowni.','success')
    def reopen():
        if not sorter_bridge.request_close():parent.after(150,reopen);return
        sorter_bridge.cancel_shutdown()
        return _run(host,parent,'Przygotowanie Sortowni',lambda p:service.prepare_project_sorter(CAMPAIGN,progress=p,**scope),prepared)
    return reopen()


def _scope_dialog(host,parent,scope,context):
    win=_dialog(host,parent,'Zakres fotografii dla Sortowni',width=570)
    frame=ttk.Frame(win,padding=14);frame.pack(fill='both',expand=True)
    choices=scope.scopes(context);current=tk.StringVar(win,value=next(iter(choices)));summary=tk.StringVar(win)
    ttk.Label(frame,text='Zakres fotografii').pack(anchor='w')
    chooser=ttk.Combobox(frame,textvariable=current,values=list(choices),state='readonly')
    chooser.pack(fill='x',pady=(3,8))
    groups=ttk.Frame(frame)
    collection_vars={}
    for ident,row in context['catalog'].items():
        var=tk.BooleanVar(win);collection_vars[ident]=var
        ttk.Checkbutton(groups,text=row['name'],variable=var,command=lambda:refresh()).pack(anchor='w')
    label=ttk.Label(frame,textvariable=summary);label.pack(fill='x',pady=(4,8))
    def selected():
        return [k for k,v in collection_vars.items() if v.get()]
    def refresh(*_):
        key=choices[current.get()]
        if key=='collections':groups.pack(fill='x',before=label)
        else:groups.pack_forget()
        count=len(scope.members(context,key,selected()))
        summary.set(f'{count:,} z {len(context["rows"]):,} fotografii'.replace(',',' ')+(' · kolejność zamrożonego materiału' if key=='final' else ''))
        button.configure(state='normal' if count else 'disabled')
    def send():
        key=choices[current.get()];ids=selected();hashes=list(scope.members(context,key,ids))
        win.destroy()
        launch_sorter(host,parent,scope_key=key,collection_ids=ids,expected_members=hashes)
    button=ttk.Button(frame,text='Otwórz zakres w Sortowni',command=send);button.pack(anchor='e')
    current.trace_add('write',refresh);refresh()
    return win


def _ref_dialog(host,parent,kind,on_complete):
    manifest=CAMPAIGN.load_ingest_manifest() or {};rows=manifest.get('selected_images',[])
    catalog=manifest.get('input_collections',{})
    names={'source':'Uzupełnij referencje źródłowe','merge':'Uzgodnij referencje AT / GT / AZ','gt':'Odtwórz GT z referencji'}
    win=_dialog(host,parent,names[kind],width=625)
    frame=ttk.Frame(win,padding=14);frame.pack(fill='both',expand=True)
    from collections import Counter
    names_in_catalog=Counter(v['name'] for v in catalog.values())
    ids=[None,*catalog]
    labels=['Wszystkie zbiory',*[v['name'] if names_in_catalog[v['name']]==1 else f"{v['name']} · {key[-8:]}" for key,v in catalog.items()]]
    collection=ttk.Combobox(frame,values=labels,state='readonly');ttk.Label(frame,text='Zbiór wejściowy').pack(anchor='w')
    collection.pack(fill='x',pady=(3,8));collection.current(0)
    fmt=ttk.Combobox(frame,state='readonly')
    if kind=='source':
        ttk.Label(frame,text='Format referencji źródłowych').pack(anchor='w');fmt.pack(fill='x',pady=4)
    note=tk.StringVar(win);ttk.Label(frame,textvariable=note,wraplength=565).pack(fill='x',pady=8)
    texts={'source':'Uzupełni brakujące obiekty i referencje znakowe z plików źródłowych.',
           'merge':'Uzgodni aktywne wersje AT, GT i AZ według pierwszeństwa referencji. Zapisze historię wyboru.',
           'gt':'Zapisze dostępny tekst w natywnych polach GT tablic i GT Pack. Zachowa maski i ręczne GT.'}
    def eligible():
        ident=ids[collection.current()]
        return ident,[r for r in rows if ident is None or ident in r.get('collection_ids',[])]
    def refresh(event=None):
        ident,subset=eligible()
        if kind=='source':
            eligible_kinds={a['kind'] for r in subset for a in r.get('external_sources',[]) if ident is None or a.get('collection_id')==ident}
            values=[v for k,v in service.IMPORT_FORMATS.items() if k in ('uc3m','wasilewski') and k in eligible_kinds]
            fmt.configure(values=values)
            if fmt.get() not in values:fmt.set(values[0] if values else '')
            subset=[r for r in subset if any(service.IMPORT_FORMATS.get(a['kind'])==fmt.get() and (ident is None or a.get('collection_id')==ident) for a in r.get('external_sources',[]))]
        note.set(f'Zakres: {len(subset)} fotografii. '+texts[kind])
        button.configure(state='normal' if subset else 'disabled')
    def commit():
        ident,_=eligible()
        key=next((k for k,v in service.IMPORT_FORMATS.items() if v==fmt.get()),None)
        operations={'source':lambda p:service.complete_source_references(CAMPAIGN,format_key=key,collection_id=ident,progress=p),
                    'merge':lambda p:service.reconcile_reference_selection(CAMPAIGN,collection_id=ident,progress=p),
                    'gt':lambda p:service.materialize_project_text_references(CAMPAIGN,collection_id=ident,progress=p)}
        if not _ask(win,names[kind],collection.get()+'\n'+note.get()):return
        win.destroy();_run(host,parent,names[kind],operations[kind],on_complete)
    button=ttk.Button(frame,text='Zastosuj…',command=commit);button.pack(anchor='e')
    collection.bind('<<ComboboxSelected>>',refresh);fmt.bind('<<ComboboxSelected>>',refresh);refresh()
    return win


def overview_values(s):
    a=s['AZ'];gt=s.get('gt')
    return [
        ('Fotografie',f"{s['photographs']:,}" .replace(',',' ')+f" · {s['collections']} zbiorów"),
        ('AT · fotografie',f"{s['AT_ready_photographs']} kompletnych · {s['AT_partial_photographs']} częściowych"),
        ('AT · tablice',f"{s['AT_ready_plates']} zaakceptowanych"),
        ('GT · tablice w AT',('Brak zapisanej bazy AT' if gt is None else
            f"{gt.get('full',0)} pełne · {gt.get('partial',0)} częściowe\n{gt.get('missing',0)} bez GT · {gt.get('ambiguous',0)} niejednozn.")),
        ('AZ · wycinki',f"{a['ready_count']} gotowych · {a['pending_review_count']} do kontroli\n{a['missing_count']} bez AZ z {a['crop_count']} wycinków"),
        ('Klasyfikacja cech',f"{s['scene_classification_reviewed']} / {s['scene_classification_total']} fotografii"),
        ('Ochrona · fotografie',f"{s['protected_train']} poza train · {s['protected_val']} poza val"+
            (f"\n{s.get('frozen_name') or 'Materiał zamrożony'} · {s['frozen_photos']} fotografii" if s.get('frozen_photos') else '\nWymaga sprawdzenia rezerwacji' if s.get('frozen_error') else '')),
        ('Import · diagnostyka',f"{s['issues']} zgłoszeń · {s['unavailable_source_files']} nieczytelnych plików"),
    ]


def project_count(key,summary):
    if not summary:return '…'
    if key=='images':return f"{summary['photographs']} fotografii"
    if key in ('plate_run','approved_plates'):return f"{summary['AT_ready_plates']} zaakcept. tablic"
    if key=='char_run':return f"{summary['AZ']['ready_count']} gotowych AZ"
    if key in ('plate_model','char_model'):
        return summary.get('project_models',{}).get(key.split('_')[0]) or 'Brak modelu projektu'
    return '—'


class ResourceTools:
    def __init__(self,host,parent,owner,*,on_changed=None):
        self.host=host;self.parent=parent;self.owner=owner;self.on_changed=on_changed
        self.summary=None;self.cards=[];self.on_summary=None;self.job_number=0
        self.bar=bar=ttk.Frame(parent);bar.pack(fill='x',padx=14,pady=(2,7))
        self.menus={}
        commands=[
            ('Import','folder-plus',[
                ('Dodaj fotografie…',lambda:_import_dialog(host,owner,photographs=True,on_complete=self.changed)),
                ('Importuj anotowany zbiór danych…',lambda:_import_dialog(host,owner,on_complete=self.changed)),
                ('Importuj pakiet modelu…',self.import_model)]),
            ('Zbiory','layers',[('Zarządzaj zbiorami wejściowymi…',lambda:input_collections_ui.manage(host,owner,on_changed=self.refresh_all))]),
            ('Referencje','git-merge',[(label,lambda k=key:_ref_dialog(host,owner,k,self.changed)) for key,label in
                [('source','Uzupełnij referencje źródłowe…'),('merge','Uzgodnij referencje AT / GT / AZ…'),('gt','Odtwórz GT z referencji…')]]),
            ('Sortownia','tags',[('Klasyfikuj cechy fotografii…',lambda:launch_sorter(host,owner)),
                ('Przygotuj podzbiór…',self.choose_scope),('Odbierz klasyfikację…',self.receive)])]
        for title,icon,items in commands:
            button=self.control(bar,title,icon,menu=True)
            menu=tk.Menu(button,tearoff=False);button.configure(menu=menu);self.menus[title]=menu
            for label,cmd in items:menu.add_command(label=label,command=cmd)
        ttk.Separator(bar,orient='vertical').pack(side='left',fill='y',padx=(4,8))
        self.control(bar,'Odśwież','refresh-cw',command=self.refresh_all)
        # Older native callers share the same controller. Global menu callers
        # construct a fresh panel, independent of the last gate window.
        host._open_project_sorter=lambda:launch_sorter(host,owner)
        host._open_project_resource_import=lambda source=None:open_import(host,parent=owner,source=source,on_complete=self.changed)
        host._refresh_project_resource_import=lambda:open_import(host,parent=owner,refresh_only=True,on_complete=self.changed)
        host._manage_input_collections=lambda:input_collections_ui.manage(host,owner)
        owner._resource_tools=self

    def control(self,bar,title,icon,*,menu=False,command=None,tip=None):
        color=self.host.app.palette['fg']
        image=IconManager.get_image(icon,18,master=bar,color=color)
        style=ttk.Style(bar)
        style.configure('ResourceTool.TMenubutton',padding=(6,3),font=('Segoe UI',9))
        style.configure('ResourceTool.TButton',padding=(6,3),font=('Segoe UI',9))
        options=dict(text=title,image=image,compound='left')
        button=(ttk.Menubutton(bar,style='ResourceTool.TMenubutton',**options) if menu else
                ttk.Button(bar,style='ResourceTool.TButton',command=command,**options))
        button.pack(side='left',padx=(0,5))
        button.bind('<Enter>',lambda _:schedule_simple_tooltip(self.host.app,button,tip or title),add='+')
        for event in ('<Leave>','<ButtonPress-1>','<Destroy>'):
            button.bind(event,lambda _:hide_simple_tooltip(self.host.app),add='+')
        return button

    def add_summary(self,*,before=None):
        panel=ttk.LabelFrame(self.parent,text='Opracowanie całego projektu',padding=(8,3))
        options=dict(fill='x',padx=14,pady=(0,6))
        if before is not None:options['before']=before
        panel.pack(**options)
        for col in range(4):panel.columnconfigure(col,weight=1,uniform='stat')
        for i in range(8):
            cell=ttk.Frame(panel);cell.grid(row=i//4,column=i%4,sticky='nsew',padx=4,pady=2)
            name=ttk.Label(cell,font=('Segoe UI',8,'bold'))
            value=ttk.Label(cell,text='…',font=('Segoe UI',8),justify='left')
            name.pack(anchor='w');value.pack(fill='x')
            value.bind('<Configure>',lambda e,w=value:w.configure(wraplength=max(80,e.width-4)),add='+')
            self.cards.append((name,value))
        self.refresh()

    def refresh(self):
        self.job_number+=1;number=self.job_number
        results=queue.Queue()
        def work():
            try:results.put((service.project_resource_overview(CAMPAIGN),None))
            except Exception as exc:results.put((None,str(exc)))
        def receive():
            if number!=self.job_number:return
            try:summary,error=results.get_nowait()
            except queue.Empty:self.owner.after(80,receive);return
            if error:
                for _,label in self.cards:label.configure(text='Odczyt niedostępny')
                self.host.app.update_status(error,'warning');return
            self.summary=summary
            for (heading,value),(name,text) in zip(self.cards,overview_values(summary)):
                heading.configure(text=name);value.configure(text=text)
            if self.on_summary:self.on_summary(summary)
            if number==1 and self.cards:self.owner.after_idle(self.fit_summary)
        threading.Thread(target=work,daemon=True,name='resource-overview').start()
        self.owner.after(80,receive)

    def fit_summary(self):
        win=self.owner
        if not win.winfo_exists():return
        win.update_idletasks()
        height=min(win.winfo_reqheight(),win.winfo_screenheight()-90)
        if height>win.winfo_height():
            self.host.app._center_dialog_window(win,parent=self.host.frame,width=win.winfo_width(),height=height)

    def refresh_all(self):
        if self.on_changed:self.on_changed()
        if self.owner.winfo_exists():self.refresh()

    def changed(self,result):
        self.host._resource_import_result=result
        self.refresh_all()
        self.host.app.update_status('Zapisano wynik operacji na zasobach projektu.','success')
        refresh=getattr(self.host,'_refresh_active_project_wizard_only',None)
        if refresh:self.host.frame.after_idle(refresh)

    def choose_scope(self):
        return _run(self.host,self.owner,'Zakresy projektu',lambda _:service.sorter_scope_context(CAMPAIGN),
                    lambda result:_scope_dialog(self.host,self.owner,*result))

    def receive(self):
        path=filedialog.askopenfilename(parent=self.owner,title='Wynik klasyfikacji fotografii',filetypes=[('Manifest Sortowni','sorting_manifest.json')])
        if not path:return
        def count_described(_):
            from ..ranking.scene_classification import from_sorter,REVIEWED
            source=service._read(path)
            classification=source.get('material_purpose')=='classification'
            shas=source.get('classification_population_sha256',source.get('selected_image_sha256',[])) if classification else source.get('selected_image_sha256',[])
            incoming=from_sorter(path,set(shas),require_completed=not classification)
            return sum(s==REVIEWED for s in incoming['classification_by_sha256'].values())
        def confirm(n):
            if _ask(self.owner,'Odbierz klasyfikację',f'Projekt {CAMPAIGN.get_active_project_name()} · {n} opisanych fotografii. Zapisane cechy tych SHA zostaną uaktualnione.'):
                _run(self.host,self.owner,'Odbiór klasyfikacji',lambda _:service.receive_project_classification(CAMPAIGN,path),self.changed)
        _run(self.host,self.owner,'Sprawdzanie zakresu klasyfikacji',count_described,confirm)

    def import_model(self):
        path=filedialog.askopenfilename(parent=self.owner,title='Pakiet modelu',filetypes=[('Pakiet ALPR','*.alprmodel *.zip')])
        if not path:return
        try:role=service.mobile_package_descriptor(path)
        except Exception as exc:messagebox.showerror('Pakiet modelu',str(exc),parent=self.owner);return
        role_name={'plate':'tablice','character':'znaki','vehicle':'pojazdy','alpr':'pełny pakiet ALPR'}[role]
        if _ask(self.owner,'Importuj pakiet modelu',f'{Path(path).name}\nBiblioteka modeli · {role_name}. Zweryfikowany plik zostanie dodany do biblioteki. Przypisanie modelu do bramki jest osobną decyzją.'):
            _run(self.host,self.owner,'Import pakietu modelu',lambda progress:service.import_mobile_package(path,progress=progress))


def install(host,parent,*,dialog=None,on_changed=None):
    return ResourceTools(host,parent,dialog or parent.winfo_toplevel(),on_changed=on_changed)


def open_project_panel(host):
    if not CAMPAIGN.get_active_project_name():
        host.app.update_status('Otwórz zapisany projekt w Z1.','info');return
    win=_dialog(host,host.frame,'Zasoby projektu',width=1020,height=560)
    frame=ttk.Frame(win,padding=6);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='Zasoby projektu  ·  '+CAMPAIGN.get_active_project_name(),font=('Segoe UI',13,'bold')).pack(anchor='w',padx=14,pady=(5,4))
    tools=install(host,frame,dialog=win)
    table=ttk.Treeview(frame,columns=('name','size','description'),show='headings',height=5)
    for key,label,width in [('name','Zbiór wejściowy',230),('size','Unikalne fotografie',165),('description','Opis zbioru',350)]:
        table.heading(key,text=label);table.column(key,width=width,minwidth=70)
    table.pack(fill='both',expand=True,padx=14,pady=6)
    def catalog():
        manifest=CAMPAIGN.load_ingest_manifest() or {};counts=input_collections.counts(manifest)
        table.delete(*table.get_children())
        for key,row in manifest.get('input_collections',{}).items():
            table.insert('','end',iid=key,values=(row['name'],counts[key],row.get('description','')))
    tools.on_changed=catalog;catalog()
    tools.add_summary()
    ttk.Button(frame,text='Zamknij',command=win.destroy).pack(anchor='e',padx=14,pady=3)
    return win
