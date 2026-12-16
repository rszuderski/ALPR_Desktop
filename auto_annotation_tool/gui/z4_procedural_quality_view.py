"""Interactive quality controls. All decisions use the production evaluator."""
import tkinter as tk
from tkinter import ttk,messagebox
from types import SimpleNamespace
import threading
from PIL import Image,ImageTk
from ..synthetic_plates.render import GeometryPolicy
from .z4_dialog_geometry import fit_dialog
from . import z4_pz1_copy as copy
from .z4_pz1_help import Hint,px,status
from .z4_quality_measurements import measure,display,display_pair,result,failure_text,trial
from .z4_quality_graphics import explain_field

FIELDS=copy.QUALITY_FIELDS


def edit(owner,parent,clean,effect):
    geometry = isinstance(owner.qualification_policy,GeometryPolicy)
    title = copy.EFFECTS['geometry_policy'] if geometry else copy.QUALITY_TITLE
    dialog=tk.Toplevel(parent);dialog.withdraw();dialog.title(title)
    dialog.transient(parent);dialog.minsize(890,510)
    s=SimpleNamespace(current=None,selected=0,refresh_card=None)
    dialog.measurement_session=s
    outer=ttk.Frame(dialog,padding=px(dialog,12));outer.pack(fill='both',expand=True)
    outer.columnconfigure(0,weight=1);outer.rowconfigure(3,weight=1)
    ttk.Label(outer,text=title,font=('Segoe UI Semibold',13),padding=0).grid(row=0,column=0,sticky='w')
    ttk.Label(outer,text=copy.QC_PLATES if geometry else copy.QUALITY_INTRO,padding=0,wraplength=px(dialog,960)).grid(row=1,column=0,sticky='w',pady=(4,6))
    scope=getattr(owner,'recipe_scope',owner.population_role.upper())
    ttk.Label(outer,text=scope+'    ·    Obowiązkowo sprawdzamy obraz, oznaczenia, geometrię i maski znaków.',
              padding=0,wraplength=px(dialog,960)).grid(row=2,column=0,sticky='w',pady=(0,8))
    main=ttk.Frame(outer);main.grid(row=3,column=0,sticky='nsew')
    main.rowconfigure(0,weight=1);main.columnconfigure(1,weight=1)
    left=ttk.LabelFrame(main,text=copy.EFFECTS['advisory'] if geometry else copy.QUALITY_PARTS[0],padding=px(dialog,10))
    left.grid(row=0,column=0,sticky='nsew',padx=(0,px(dialog,12)))
    left.columnconfigure(0,weight=1)
    right=ttk.LabelFrame(main,text=copy.QUALITY_PARTS[1],padding=px(dialog,10))
    right.grid(row=0,column=1,sticky='nsew')
    right.columnconfigure(0,weight=1);right.rowconfigure(3,weight=1)
    values={};saved=owner.qualification_policy
    dialog.quality_values=values;dialog.quality_hints={}
    def value(policy,k):
        v=getattr(policy,k)
        return str(round(v*100,10) if k==FIELDS[-1] else v).replace('.',',')
    def read():
        data={}
        for i,k in enumerate(FIELDS):
            try:data[k]=(int if i<4 else float)(values[k].get().strip().replace(',','.'))
            except ValueError:raise ValueError('Sprawdź pole „'+copy.LABELS[k]+'”.') from None
        data[FIELDS[-1]]/=100
        try:return type(saved)(**data)
        except ValueError as exc:
            k=next((k for k in FIELDS if k in str(exc)),None)
            raise ValueError('Sprawdź zakres pola „'+copy.LABELS[k]+'”.' if k else 'Nieprawidłowe progi.') from None
    def load(policy):
        for k in FIELDS:values[k].set(value(policy,k))
    for col,name in ((0,'Wymaganie'),(2,'Zapisano'),(3,'Nowy próg')):
        ttk.Label(left,text=name,font=('Segoe UI Semibold',9),padding=0).grid(row=0,column=col,sticky='w' if not col else 'e',padx=4,pady=(0,6))
    for i,k in enumerate(FIELDS,1):
        ttk.Label(left,text=copy.LABELS[k],padding=0,wraplength=px(dialog,233),justify='left').grid(row=i,column=0,sticky='w',padx=4,pady=4)
        hint=Hint(left,owner.host,k,command=lambda anchor,key=k:explain_field(anchor,owner.host,key,s))
        hint.grid(row=i,column=1,padx=(2,6));dialog.quality_hints[k]=hint
        ttk.Label(left,text=value(saved,k),padding=0,width=7,anchor='e').grid(row=i,column=2,sticky='e',padx=4)
        values[k]=tk.StringVar(master=dialog,value=value(saved,k))
        ttk.Entry(left,textvariable=values[k],width=9,justify='right').grid(row=i,column=3,sticky='e',padx=4,pady=3)
    diff=ttk.Label(left,padding=0,wraplength=px(dialog,387),justify='left')
    diff.grid(row=8,column=0,columnspan=4,sticky='w',pady=(8,4))
    ttk.Separator(left).grid(row=9,column=0,columnspan=4,sticky='ew',pady=(4,6))
    trial_info=ttk.Label(left,padding=0,wraplength=px(dialog,395),justify='left',
        text='Porównanie progów na tych samych obrazach. Wynik orientacyjny, bez zapisu datasetu.')
    trial_info.grid(row=11,column=0,columnspan=4,sticky='nw',pady=(6,0))
    controls=ttk.Frame(right);controls.grid(row=0,column=0,sticky='ew')
    with_effect=owner.clean_percent.get()<100
    available=with_effect and effect is not None
    s.choice=tk.StringVar(master=dialog,value=copy.EFFECTS['model_view'] if available else 'Bez efektów')
    for title,enabled in (('Bez efektów',clean is not None),(copy.EFFECTS['model_view'],available)):
        ttk.Radiobutton(controls,text=title,value=title,variable=s.choice,state='normal' if enabled else 'disabled',
                         command=lambda:refresh()).pack(side='left',padx=(0,10))
    if not available:
        ttk.Label(controls,text='Profil bez efektów' if not with_effect else 'Brak wariantu',padding=0).pack(side='left')
    raster=ttk.Label(right,padding=0,anchor='center');raster.grid(row=1,column=0,pady=(6,4))
    verdict=ttk.Label(right,padding=0,font=('Segoe UI Semibold',10),wraplength=px(dialog,445))
    verdict.grid(row=2,column=0,sticky='w',pady=(0,6))
    tableframe=ttk.Frame(right);tableframe.grid(row=3,column=0,sticky='nsew')
    scroll=ttk.Scrollbar(tableframe);scroll.pack(side='right',fill='y')
    table=ttk.Treeview(tableframe,columns=('symbol','criterion','measured','limit','state'),height=6,
                       show='headings',selectmode='browse',yscrollcommand=scroll.set)
    s.table=table;scroll.configure(command=table.yview);table.pack(fill='both',expand=True)
    for i,(name,width) in enumerate(zip(('Znak','Wymaganie','Pomiar','Minimum','Ocena'),(48,121,76,76,161))):
        align='e' if i in (2,3) else 'w'
        table.column(i,width=px(dialog,width),minwidth=px(dialog,46),anchor=align,stretch=i in (1,4))
        table.heading(i,text=name,anchor=align)
    reasons=ttk.Frame(right)
    reasons.grid(row=4,column=0,sticky='ew',pady=(5,0))
    log=tk.Text(reasons,height=3,width=40,wrap='word',font=('Segoe UI',9),relief='flat',bd=0,padx=5,pady=3,
                bg=owner.app.palette['panel'],fg=owner.app.palette['fg'])
    log_scroll=ttk.Scrollbar(reasons,command=log.yview)
    log_scroll.pack(side='right',fill='y')
    log.configure(yscrollcommand=log_scroll.set)
    log.pack(side='left',fill='x',expand=True);dialog.quality_log=log
    def log_text(text):
        log.configure(state='normal');log.delete('1.0','end');log.insert('end',text);log.configure(state='disabled')
    def select(event=None):
        selection=table.selection()
        if selection:
            s.selected=int(selection[0].split('_')[0])
            if selection[0]!=getattr(s,'programmatic',None):s.preferred=selection[0]
    table.bind('<<TreeviewSelect>>',select)
    def open_row(event=None):
        if table.selection():
            select();dialog.quality_hints[FIELDS[int(table.selection()[0].split('_')[1])]].invoke()
    table.bind('<Double-1>',open_row);table.bind('<Return>',open_row)
    footer=ttk.Frame(outer);footer.grid(row=4,column=0,sticky='ew',pady=(px(dialog,12),0))
    answer=[];stop=threading.Event()
    def close(event=None):
        stop.set();dialog.destroy()
    def apply():
        try:policy=read()
        except ValueError as exc:messagebox.showwarning('Nieprawidłowe progi',str(exc),parent=dialog);return
        if owner.busy or owner.closed:return
        if policy!=saved and owner.restored_config is not None:
            if not messagebox.askyesno('Nowa receptura','Zmiana progów rozpocznie nową partię. Zachować poprzednią partię i kontynuować?',parent=dialog):return
        answer.append(policy);close()
    buttons=[ttk.Button(footer,text=name,width=17,command=action) for name,action in zip(
             copy.QUALITY_ACTIONS,(lambda:load(type(saved)()),apply,close))]
    buttons[0].pack(side='left');buttons[2].pack(side='right');buttons[1].pack(side='right',padx=px(dialog,8))
    dialog.bind('<Escape>',close);dialog.protocol('WM_DELETE_WINDOW',close)
    def compare():
        try:
            edited=read();cfg=owner.config()
        except (ValueError,TypeError,tk.TclError) as exc:trial_info.configure(text=str(exc));return
        trial_button.configure(state='disabled');trial_info.configure(text='Sprawdzanie tych samych obrazów dla obu zestawów progów…')
        s.busy=True
        future=owner.worker.submit(trial,cfg,owner.profile,owner.render_backend,saved,edited,stop)
        def done():
            if stop.is_set():return
            if not future.done():dialog.after(90,done);return
            s.busy=False;trial_button.configure(state='normal')
            try:
                output=future.result()
                if read()!=edited:
                    trial_info.configure(text='Zmieniono progi. Uruchom porównanie ponownie.');return
                s.trial_result=output
                lines=[f"Wynik orientacyjny dla {output['count']} obrazów"]
                for key,title in (('saved','Zapisane'),('edited','Edytowane')):
                    item=output[key];top=item['reasons'].most_common(1)
                    lines.append(f"{title} · przyjęto {item['accepted']}, odrzucono {item['rejected']}"+
                                 (f" · {top[0][0]} ({top[0][1]})" if top else ''))
                trial_info.configure(text='\n'.join(lines))
            except Exception as exc:trial_info.configure(text='Nie ukończono próby. '+str(exc)[:155])
        dialog.after(100,done)
    trial_button=ttk.Button(left,text='Porównaj progi na maks. 20 obrazach',command=compare)
    trial_button.grid(row=10,column=0,columnspan=4,sticky='w');s.trial_button=trial_button
    s.busy=False;s.trial_result=None
    def refresh(*args):
        if s.trial_result is not None and args:
            s.trial_result=None;trial_info.configure(text='Zmieniono progi. Uruchom porównanie ponownie.')
        sample=effect if s.choice.get()==copy.EFFECTS['model_view'] and available else clean
        table.delete(*table.get_children());s.current=None
        try:
            policy=read()
            if sample is None:raise ValueError(owner.preview_error or 'Brak bieżącej próbki. Wróć do generatora.')
        except ValueError as exc:
            diff.configure(text=str(exc));log_text('');status(verdict,'warning','Brak aktualnego pomiaru',owner.app)
            buttons[1].configure(state='disabled');trial_button.configure(state='disabled')
            if s.refresh_card:s.refresh_card()
            return
        buttons[1].configure(state='normal')
        if not s.busy:trial_button.configure(state='normal')
        changes=sum(getattr(saved,k)!=getattr(policy,k) for k in FIELDS)
        diff.configure(text=f'Niezapisane zmiany progów · {changes}' if changes else 'Progi zgodne z zapisaną recepturą')
        if getattr(s,'image',None) is not sample:
            picture=Image.fromarray(sample.image[:,:,::-1].copy())
            factor=min(2,px(dialog,420)/picture.width,px(dialog,116)/picture.height)
            raster.image=ImageTk.PhotoImage(picture.resize((round(picture.width*factor),round(picture.height*factor)),Image.Resampling.NEAREST),master=dialog)
            raster.configure(image=raster.image);s.image=sample
        report,pixels=measure(sample,policy);s.current=(sample,policy,report,pixels)
        base=measure(clean,policy)[0] if sample is not clean else report
        rejected=base['status']!='qualified' or report['status']!='qualified'
        state='Próbka odrzucona' if rejected else 'Próbka spełnia wymagania'
        if geometry and not rejected:state=copy.EFFECTS['geometry_ok']
        if base['status']!='qualified' and sample is not clean:state='Odrzucono tablicę bez efektów i jej wariant'
        status(verdict,'rejected' if rejected else 'accepted',state,owner.app)
        messages=[failure_text(f) for f in report['failures']]
        if geometry:messages.append(copy.QC_SCOPE)
        for row in report["checks"]:
            if "mean_transmission" in row and row["mean_transmission"] < 1:
                fraction = f"{100 * row['mean_transmission']:.1f}".replace(".", ",")
                messages.append(f"Znak {row['index']+1} ({row['character']}) · widoczne piksele "
                                f"{row['visible_pixels']} z {row['physical_pixels']} · "
                                f"średnia przepuszczalność światła {fraction}%.")
        if base is not report and base['failures']:messages+=['Bez efektów · '+failure_text(f) for f in base['failures']]
        log_text('\n'.join(messages) or 'Wybierz wiersz i naciśnij Enter, aby zobaczyć pomiar wybranego znaku.')
        rows=[]
        names=('Szerokość','Wysokość','Piksele wnętrza','Piksele tła','Typowy kontrast','Kontrast piksela','Udział wyraźnych')
        for row in report['checks']:
            idx=row['index']
            for j,k in enumerate(FIELDS):
                if k=='pixel_contrast':
                    rows.append((True,idx,j,(row['character'],names[j],'—',display(policy.pixel_contrast,k),copy.PIXEL_RULE)))
                    continue
                measured,minimum,passed=result(row,policy,pixels.get(idx),k)
                label='Brak pomiaru' if passed is None else 'Spełnia' if passed else 'Nie spełnia'
                if geometry and passed is not None:label=copy.EFFECTS['advisory']
                actual_text, minimum_text, _=display_pair(measured,minimum,k)
                rows.append((passed is not False,idx,j,(row['character'],names[j],actual_text,minimum_text,label)))
        for _,idx,j,row in sorted(rows):
            table.insert('','end',iid=f'{idx}_{j}',values=row)
        if rows:
            failed=next((item for item in rows if not item[0]),None)
            prefer=next((row['index'] for row in report['checks'] if row['character']=='I'),0)
            if report["failures"]:
                prefer = next((row["index"] for row in report["checks"] if row["failures"]), prefer)
            s.selected=failed[1] if failed else prefer
            item=f"{s.selected}_{failed[2] if failed else 0}"
            if getattr(s,'preferred',None) and table.exists(s.preferred):
                item=s.preferred
                s.selected=int(item.split('_')[0])
            s.programmatic=item
            table.selection_set(item);table.focus(item);table.see(item)
        if s.refresh_card:s.refresh_card()
    from .z4_effects_ui import watch_value
    for var in values.values():
        watch_value(dialog, var, refresh)
    owner.app._apply_theme_to_widget_tree(dialog)
    refresh();dialog.deiconify();dialog.update_idletasks()
    fit_dialog(dialog,parent,width=max(px(dialog,992),dialog.winfo_reqwidth()+10),height=max(px(dialog,585),dialog.winfo_reqheight()+24))
    dialog.grab_set();dialog.focus_set();dialog.wait_window()
    return answer[0] if answer else None
