"""Original/synthetic inspection inside the existing Z4 evidence workflow."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from .zoomable_canvas import ZoomableCanvas
from ..training import augmentation_evidence as evidence


def open_saved_e2e(parent, comparison, *, campaign=None, verified_mz=None, pair=None, domain="ALL", scene_sha=None, plate_id=None, category=None, prediction_index=None, review_index=None, review_output=None, review_case_id=None):
    from .z4_e2e_results import E2EMeasurementPanel, runner_api
    class SavedPanel(E2EMeasurementPanel):
        def refresh_results(self):
            if getattr(self,'q8_store',None):return
            super().refresh_results()
            if self.campaign and review_index and not getattr(self,'_q8_initializing',False):
                self._q8_initializing=True
                self.after_idle(lambda:self.start_q8_review(review_index,review_output,case_id=review_case_id))
                return
            if self.campaign and pair and not getattr(self,'_graph_context_applied',False):
                self._graph_context_applied=True
                self.domain.set(domain)
                self.refresh_cases(pair,readable_only=plate_id is None and category not in {'FP','UNREADABLE_GT'})
                if category:
                    from ..ranking.e2e_case_evidence import observed_category,CATEGORY_LABELS
                    self.error_rows=[r for r in self.error_rows if observed_category(r)==category]
                    self.errors.delete(*self.errors.get_children())
                    for i,r in enumerate(self.error_rows):self.errors.insert('','end',iid=str(i),values=(r['pair'],r['plate_id'],CATEGORY_LABELS.get(category,category),r.get('prediction','')))
                    self.after_idle(lambda:self.preview_note.set(f"{len(self.error_rows)} rekordów: {CATEGORY_LABELS.get(category,category)}. To obserwacja, nie ustalona przyczyna."))
                self.after_idle(lambda:self.views.select(2))
                self.preview_note.set(f"{len(self.error_rows)} czytelnych GT w mianowniku wybranego agregatu." if plate_id is None else 'Wskazany przypadek źródłowy.')
                if plate_id is not None:
                    found=next((i for i,r in enumerate(self.error_rows) if r['plate_id']==plate_id and r['scene_sha256']==scene_sha and (prediction_index is None or r.get('prediction_index')==prediction_index)),None)
                    if found is None:self.preview_note.set('N/A — nie ma dokładnie wskazanego rekordu w tej parze/scenie.')
                    else:self.errors.selection_set(str(found));self.errors.see(str(found));self.after_idle(self.select_error)
        @property
        def can_start(self): return False
        @property
        def can_resume(self): return False
        def prepare(self): return None
        def approve(self): return None
        def launch(self): return None
        def resume(self): return None
        def update_controls(self):
            super().update_controls()
            for widget in (self.prepare_button,self.start_button,self.resume_button,self.approve_button):
                widget.configure(state='disabled')
            self.signature_frame.grid_remove()
    window=tk.Toplevel(parent);window.title('Z4 — zapisane wyniki EVAL396');window.geometry('1260x850')
    window.verified_report=verified_mz
    try:
        panel=SavedPanel(window,comparison['selection_dir']);panel.pack(fill='both',expand=True)
    except Exception as exc:
        for child in window.winfo_children():child.destroy()
        ttk.Label(window,text='Nie można otworzyć podglądu Z4: '+str(exc),wraplength=900,padding=20).pack(fill='both',expand=True)
        window.initialization_error=str(exc)
        return window
    if review_index:
        window.title('Z4 — Q8: ocena przykładów')
        panel.status.set('Otwieram fotografie Q8…')
    panel.errors.heading('status',text='Zaobserwowany wynik')
    panel.cache_entry.master.grid_remove()
    panel.work('loaded',lambda:campaign if campaign is not None else runner_api().load_campaign(comparison['source_run']),'Sprawdzam zapisane wyniki EVAL396…')
    window._saved_e2e_panel=panel
    return window


class AugmentationWindow(tk.Toplevel):
    def __init__(self,parent,audit,*,initial_key=None,on_run=None,verified_data=None):
        super().__init__(parent)
        self.title('Oryginał ↔ syntetyk — Dowody treningów Z4')
        self.geometry(f'{min(1380,self.winfo_screenwidth()-60)}x{min(900,self.winfo_screenheight()-90)}');self.minsize(940,650)
        self.audit=audit;self.on_run=on_run;self.initial_key=initial_key
        self.alive=True;self.generation=0;self.data=None;self.dataset=None;self.current_pair=None;self.exported_path=None
        self.pool=ThreadPoolExecutor(max_workers=1);self.messages=queue.Queue();self.cancel=threading.Event();self.busy=False
        self.status=tk.StringVar(value='Sprawdzam manifesty i istniejące wyniki…');self.selection=tk.StringVar();self.search=tk.StringVar();self.overlay=tk.BooleanVar(value=True)
        self.columnconfigure(0,weight=1);self.rowconfigure(3,weight=1)
        toolbar=ttk.Frame(self,padding=8);toolbar.grid(row=0,column=0,sticky='ew');toolbar.columnconfigure(1,weight=1)
        ttk.Label(toolbar,text='Wariant / dataset:').grid(row=0,column=0,sticky='w')
        self.dataset_combo=ttk.Combobox(toolbar,textvariable=self.selection,state='disabled');self.dataset_combo.grid(row=0,column=1,sticky='ew',padx=6)
        self.dataset_combo.bind('<<ComboboxSelected>>',lambda e:self.select_dataset())
        ttk.Button(toolbar,text='Podłącz zapis EVAL396…',command=self.choose_campaign).grid(row=0,column=2,padx=4)
        self.export_button=ttk.Button(toolbar,text='Eksportuj dowody augmentacji',command=self.export,state='disabled');self.export_button.grid(row=0,column=3,padx=4)
        self.cancel_button=ttk.Button(toolbar,text='Anuluj eksport',command=self.cancel.set,state='disabled');self.cancel_button.grid(row=0,column=4)
        self.summary=tk.StringVar();ttk.Label(self,textvariable=self.summary,wraplength=1260).grid(row=1,column=0,sticky='ew',padx=10)
        ttk.Label(self,text=evidence.LIMIT,wraplength=1260).grid(row=2,column=0,sticky='ew',padx=10,pady=5)
        area=ttk.Panedwindow(self,orient='horizontal');area.grid(row=3,column=0,sticky='nsew',padx=8)
        left=ttk.Frame(area);right=ttk.Frame(area);area.add(left,weight=1);area.add(right,weight=3)
        left.columnconfigure(0,weight=1);left.rowconfigure(1,weight=1)
        ttk.Entry(left,textvariable=self.search).grid(row=0,column=0,sticky='ew',pady=4)
        self.list=ttk.Treeview(left,columns=('file','status'),show='headings',selectmode='browse',height=9)
        self.list.heading('file',text='Syntetyk z manifestu');self.list.heading('status',text='Para')
        self.list.column('file',width=240,minwidth=100);self.list.column('status',width=95,minwidth=70,stretch=False)
        self.list.grid(row=1,column=0,sticky='nsew');v=ttk.Scrollbar(left,command=self.list.yview);v.grid(row=1,column=1,sticky='ns');self.list.configure(yscrollcommand=v.set)
        h=ttk.Scrollbar(left,orient='horizontal',command=self.list.xview);h.grid(row=2,column=0,sticky='ew');self.list.configure(xscrollcommand=h.set)
        nav=ttk.Frame(left);nav.grid(row=3,column=0,sticky='ew');ttk.Button(nav,text='Poprzedni',command=lambda:self.move(-1)).pack(side='left');ttk.Button(nav,text='Następny',command=lambda:self.move(1)).pack(side='left')
        self.count=tk.StringVar();ttk.Label(left,textvariable=self.count).grid(row=4,column=0,sticky='w')
        right.columnconfigure(0,weight=1);right.columnconfigure(1,weight=1);right.rowconfigure(1,weight=1)
        ttk.Label(right,text='Oryginał / konkretny crop').grid(row=0,column=0);ttk.Label(right,text='Fizyczny syntetyk').grid(row=0,column=1)
        self.canvases=[ZoomableCanvas(right,bg='#182322',highlightthickness=0) for _ in range(2)]
        for i,canvas in enumerate(self.canvases):canvas.grid(row=1,column=i,sticky='nsew',padx=3)
        controls=ttk.Frame(right);controls.grid(row=2,column=0,columnspan=2,sticky='ew')
        ttk.Button(controls,text='Dopasuj oba',command=self.fit).pack(side='left')
        ttk.Checkbutton(controls,text='Etykiety, jeśli współrzędne są potwierdzone',variable=self.overlay,command=self.select_pair).pack(side='left')
        ttk.Button(controls,text='Profil i zapis jednostkowy',command=self.profile).pack(side='right')
        ttk.Label(right,text='Każdy panel ma własne współrzędne i zoom.').grid(row=3,column=0,columnspan=2,sticky='w')
        book=ttk.Notebook(self);book.grid(row=4,column=0,sticky='ew',padx=8,pady=5)
        detail=ttk.Frame(book);result=ttk.Frame(book);book.add(detail,text='Źródła, SHA i trening');book.add(result,text='Istniejące wyniki EVAL396')
        self.details=tk.Text(detail,height=8,wrap='word');self.details.pack(side='left',fill='both',expand=True)
        scroll=ttk.Scrollbar(detail,command=self.details.yview);scroll.pack(side='right',fill='y');self.details.configure(yscrollcommand=scroll.set)
        self.comparison_status=tk.StringVar()
        ttk.Label(result,textvariable=self.comparison_status,wraplength=1200).pack(fill='x')
        self.results=ttk.Treeview(result,columns=('pair','domain','exact','n','status'),show='headings',height=7)
        for k,label in [('pair','Para modeli'),('domain','Domena'),('exact','Poprawne'),('n','GT tekst'),('status','Dowód')]:self.results.heading(k,text=label)
        self.results.pack(fill='both',expand=True)
        footer=ttk.Frame(self,padding=8);footer.grid(row=5,column=0,sticky='ew');footer.columnconfigure(0,weight=1)
        ttk.Label(footer,textvariable=self.status,wraplength=850).grid(row=0,column=0,sticky='w')
        self.run_button=ttk.Button(footer,text='Karta runu / krzywe',command=self.open_run,state='disabled');self.run_button.grid(row=0,column=1,padx=4)
        self.e2e_button=ttk.Button(footer,text='Otwórz raport EVAL396',command=self.open_e2e,state='disabled');self.e2e_button.grid(row=0,column=2)
        self.search.trace_add('write',lambda *_:self.filter_pairs());self.list.bind('<<TreeviewSelect>>',self.select_pair)
        self.bind('<Destroy>',self.destroyed,add='+');self.protocol('WM_DELETE_WINDOW',self.destroy)
        self.job=self.after(60,self.poll)
        if verified_data is not None:self.messages.put(('ready',verified_data))
        else:self.submit('ready',lambda:evidence.build_pairs(audit,cancel=self.cancel,progress=lambda s:self.messages.put(('progress',s))))

    def submit(self,kind,work):
        def task():
            try:
                value=work()
                if not self.alive:
                    if kind=='images' and value:
                        for im in value[1]:im.close()
                    return
                self.messages.put((kind,value))
            except Exception as exc:
                if self.alive:self.messages.put(('error',str(exc)))
        self.pool.submit(task)

    def choose_campaign(self):
        path=filedialog.askdirectory(parent=self,title='Istniejący katalog EVAL396_E2E_run — bez inferencji')
        if path:
            self.export_button.configure(state='disabled');self.status.set('Weryfikuję wskazany zapis EVAL396…')
            self.submit('ready',lambda:evidence.build_pairs(self.audit,campaign_path=path,cancel=self.cancel))

    def select_dataset(self):
        if not self.data:return
        self.dataset=self.data['datasets'][self.dataset_combo.current()]
        lines=[]
        for split in ('train','val','test'):
            rows={r['kind']:r['files'] for r in self.dataset['summary'] if r['split']==split}
            lines.append(f"{split}: oryginały {rows.get('original','UNKNOWN')} / syntetyki {rows.get('synthetic','UNKNOWN')}")
        self.summary.set(' | '.join(lines)+f" | snapshot: {self.dataset['training_snapshot_status']} | cross-split SHA: {len(self.dataset['cross_split'])}")
        self.filter_pairs();self.run_button.configure(state='normal' if self.on_run and self.dataset['runs'] else 'disabled')

    def filter_pairs(self):
        if not self.dataset:return
        query=self.search.get().casefold();self.list.delete(*self.list.get_children())
        selected=[(i,r) for i,r in enumerate(self.data['pairs']) if r['dataset_key']==self.dataset['key'] and query in json.dumps(r['record'],ensure_ascii=False).casefold()]
        for i,r in selected:self.list.insert('','end',iid=str(i),values=(r['record'].get('image','UNKNOWN'),r['status']))
        self.count.set(f'{len(selected)} / {self.dataset["manifest_synthetic_records"]} rekordów')
        if selected:self.list.selection_set(str(selected[0][0]));self.list.focus(str(selected[0][0]));self.select_pair()
        else:self.current_pair=None;self.clear_images()

    def move(self,step):
        ids=self.list.get_children();current=self.list.selection()
        if ids:
            i=ids.index(current[0]) if current else 0;i=max(0,min(len(ids)-1,i+step));self.list.selection_set(ids[i]);self.list.see(ids[i])

    def clear_images(self):
        for canvas in self.canvases:
            previous=canvas.original_image;canvas.clear_image()
            if previous is not None:previous.close()

    def select_pair(self,_event=None):
        ids=self.list.selection()
        if not ids or not self.dataset:return
        row=self.data['pairs'][int(ids[0])];self.current_pair=row;self.generation+=1;generation=self.generation;self.clear_images()
        self.details.delete('1.0','end');self.details.insert('1.0',json.dumps(dict(status=row['status'],reasons=row['reasons'],split=row['split'],files=row['files'],source_key=row['source_key'],crop_metadata=row['source_metadata'],seed=row['seed'],sampled_parameters=row['per_image_parameters'] or 'NOT_RECORDED',runs=self.dataset['runs']),ensure_ascii=False,indent=2))
        if row['status']!='VERIFIED_PAIR':self.status.set('UNKNOWN — '+', '.join(row['reasons']));return
        dataset=self.dataset;overlays=self.overlay.get()
        def load():
            if generation!=self.generation:return None
            images,statuses=evidence.load_pair_images(row,dataset,overlays=overlays)
            return generation,images,statuses
        self.submit('images',load)

    def fit(self):
        for canvas in self.canvases:canvas.fit_to_view()

    def profile(self):
        if not self.dataset:return
        window=tk.Toplevel(self);window.title('Zapisany profil / zapis jednostkowy');window.geometry('900x650')
        text=tk.Text(window,wrap='word');text.pack(fill='both',expand=True)
        text.insert('1.0',json.dumps(dict(scope=self.dataset['parameter_scope'],profile=self.dataset['profile'],record=(self.current_pair or {}).get('record'),applied_sampled_parameters=(self.current_pair or {}).get('per_image_parameters') or 'NOT_RECORDED'),ensure_ascii=False,indent=2));text.configure(state='disabled')

    def open_run(self):
        if self.on_run and self.dataset and self.dataset['runs']:self.on_run(self.dataset['runs'][0]['run_id'])

    def open_e2e(self):
        if self.data and self.data['comparison']['status']=='VERIFIED_NATIVE_RESULT':return open_saved_e2e(self,self.data['comparison'])

    def export(self):
        if not self.data or self.busy:return
        folder=filedialog.askdirectory(parent=self,title='Nowy katalog dowodów augmentacji')
        if not folder:return
        self.busy=True;self.cancel.clear();self.export_button.configure(state='disabled');self.cancel_button.configure(state='normal')
        self.submit('exported',lambda:evidence.export_evidence(self.data,folder,cancel=self.cancel,progress=lambda s:self.messages.put(('progress',s))))

    def poll(self):
        if not self.alive:return
        try:
            while True:
                kind,value=self.messages.get_nowait()
                if kind=='progress':self.status.set(value)
                elif kind=='ready':
                    self.data=value;self.dataset_combo.configure(values=[d['label']+' | '+str(d['dataset_id']) for d in value['datasets']],state='readonly')
                    if value['datasets']:
                        index=next((i for i,d in enumerate(value['datasets']) if d['key']==self.initial_key),0);self.dataset_combo.current(index);self.select_dataset()
                    self.comparison_status.set(value['comparison']['status']+' — '+value['comparison'].get('reason',value['comparison'].get('source_run','')))
                    self.results.delete(*self.results.get_children())
                    for r in value['comparison']['rows']:self.results.insert('','end',values=(r['pair'],r['domain'],r['exact_matches'],r['plates'],r['binding_status']))
                    self.e2e_button.configure(state='normal' if value['comparison']['status']=='VERIFIED_NATIVE_RESULT' else 'disabled')
                    self.export_button.configure(state='normal' if value['datasets'] else 'disabled')
                    self.status.set(f"{len(value['datasets'])} datasetów, {len(value['pairs'])} rekordów. EVAL396: {value['comparison']['status']}"+((' — '+value['comparison']['reason']) if value['comparison'].get('reason') else ''))
                elif kind=='images' and value:
                    generation,images,statuses=value
                    try:
                        if generation==self.generation:
                            for canvas,im in zip(self.canvases,images):canvas.set_image_fit_to_view(im)
                            self.status.set('Para zweryfikowana SHA. Etykiety: '+' / '.join(statuses))
                    finally:
                        if generation!=self.generation:
                            for im in images:im.close()
                elif kind=='exported':self.exported_path=str(value);self.status.set('Zapisano: '+str(value));self.busy=False;self.export_button.configure(state='normal');self.cancel_button.configure(state='disabled')
                elif kind=='error':
                    self.status.set('Nie ukończono: '+value);self.busy=False;self.export_button.configure(state='normal' if self.data else 'disabled');self.cancel_button.configure(state='disabled')
        except queue.Empty:pass
        self.job=self.after(60,self.poll)

    def destroyed(self,event):
        if event.widget is not self:return
        self.alive=False;self.cancel.set();self.generation+=1
        for canvas in self.canvases:
            if canvas.original_image is not None:canvas.original_image.close();canvas.original_image=None
        if self.job:
            try:self.after_cancel(self.job)
            except tk.TclError:pass
        self.pool.shutdown(wait=False,cancel_futures=True)
        while not self.messages.empty():
            kind,value=self.messages.get_nowait()
            if kind=='images' and value:
                for im in value[1]:im.close()
