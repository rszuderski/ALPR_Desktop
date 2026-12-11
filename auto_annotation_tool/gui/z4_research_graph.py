"""One small, read-only navigator linking existing Z4 evidence views."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk,filedialog,font as tkfont
from ..training import research_graph_sources as sources_api
from ..training.research_graph import build_graph
from ..training.research_answers import build_questions,export_answers,verify_export,STATUS_LABELS,TITLES,q8_operator_store
from ..training.run_evidence import file_sha,hash_session

RELATIONS={'input_of':'wejście procesu','produced_by':'wynik procesu','derived_from':'pochodzi z','evaluated_on':'ocena na kohorcie','uses_model':'używa modelu','included_in_report':'ujęte w zestawieniu'}
KINDS={'artifact':'Artefakt','process':'Proces'}


def checked_evidence(graph,ids):
    with hash_session():
        for eid in ids:
            ref=graph['evidence'][eid]
            if ref['status'] not in {'AVAILABLE','NOT_RECHECKED'}:raise ValueError(ref['reason'] or 'Niedostępny dowód')
            if file_sha(ref['source_path'])!=ref['sha256']:raise ValueError('Źródło zmieniło się od odczytu: '+str(ref['source_path']))
            ref.update(status='AVAILABLE',actual_sha256=ref['sha256'])


def record_at(value,pointer):
    if not pointer or not pointer.startswith('/') or '*' in pointer:return value
    try:
        for part in pointer[1:].split('/'):
            part=part.replace('~1','/').replace('~0','~');value=value[int(part)] if isinstance(value,list) else value[part]
    except (KeyError,IndexError,ValueError,TypeError):return {'record_not_resolved':pointer,'source_keys':list(value)[:40] if isinstance(value,dict) else 'see source file'}
    return value


def readonly_text(parent,title,value):
    window=tk.Toplevel(parent);window.title(title);window.geometry('1000x700')
    body=tk.Text(window,wrap='word',font=('Consolas',10));body.pack(side='left',fill='both',expand=True)
    bar=ttk.Scrollbar(window,command=body.yview);bar.pack(side='right',fill='y');body.configure(yscrollcommand=bar.set)
    body.insert('1.0',value);body.configure(state='disabled');window.body=body
    return window


class ResearchGraphWindow(tk.Toplevel):
    def __init__(self,parent,*,repo_root=None,on_run=None,sources=None):
        super().__init__(parent);self.title('Z4 — Przebieg badań i dowody')
        self.geometry(f'{min(1380,self.winfo_screenwidth()-70)}x{min(880,self.winfo_screenheight()-100)}');self.minsize(1050,680)
        self.repo_root=Path(repo_root or Path(__file__).resolve().parents[2]);self.on_run=on_run;self.sources=None;self.graph=None
        self.alive=True;self.busy=False;self.messages=queue.Queue();self.pool=ThreadPoolExecutor(max_workers=1);self.cancel=threading.Event()
        self.history=[];self.history_index=-1;self.current=None;self.highlighted=[];self.last_opened=None;self.exported_path=None
        self.status=tk.StringVar(value='Odczyt zapisanych dowodów…');self.heading=tk.StringVar();self.context=tk.StringVar();self.breadcrumb=tk.StringVar()
        toolbar=ttk.Frame(self,padding=8);toolbar.pack(fill='x')
        self.back=ttk.Button(toolbar,text='← Wstecz',command=lambda:self.move(-1),state='disabled');self.back.pack(side='left')
        self.forward=ttk.Button(toolbar,text='Dalej →',command=lambda:self.move(1),state='disabled');self.forward.pack(side='left',padx=4)
        ttk.Label(toolbar,text='Przebieg badań i dowody',font=('Segoe UI',15,'bold')).pack(side='left',padx=8)
        self.export_all=ttk.Button(toolbar,text='Eksportuj 12 odpowiedzi i dowody',command=self.export,state='disabled');self.export_all.pack(side='right')
        self.export_one=ttk.Button(toolbar,text='Eksportuj to pytanie',command=lambda:self.export(selected=True),state='disabled');self.export_one.pack(side='right',padx=4)
        ttk.Label(self,textvariable=self.breadcrumb,padding=(10,0)).pack(fill='x')
        self.notice=tk.StringVar()
        ttk.Label(self,textvariable=self.notice,padding=(10,0),wraplength=1250).pack(fill='x')
        area=ttk.Panedwindow(self,orient='horizontal');area.pack(fill='both',expand=True,padx=8,pady=5)
        left=ttk.Frame(area);right=ttk.Frame(area);area.add(left,weight=2);area.add(right,weight=4)
        self.navigation=ttk.Notebook(left);self.navigation.pack(fill='both',expand=True)
        studies=ttk.Frame(self.navigation);questions=ttk.Frame(self.navigation);self.navigation.add(studies,text='Badania');self.navigation.add(questions,text='Odpowiedzi promotora (12)')
        self.tree=ttk.Treeview(studies,show='tree',selectmode='browse');self.tree.pack(side='left',fill='both',expand=True)
        sb=ttk.Scrollbar(studies,command=self.tree.yview);sb.pack(side='right',fill='y');self.tree.configure(yscrollcommand=sb.set);self.tree.tag_configure('related',background='#dcecdf')
        self.question_tree=ttk.Treeview(questions,columns=('title','status'),show='headings',selectmode='browse');self.question_tree.heading('title',text='Pytanie');self.question_tree.heading('status',text='Dowód')
        self.question_tree.column('title',width=265,minwidth=170);self.question_tree.column('status',width=max(110,max(tkfont.nametofont('TkDefaultFont').measure(label) for label in STATUS_LABELS.values())+16),stretch=False);self.question_tree.pack(fill='both',expand=True)
        for number,title in enumerate(TITLES,1):self.question_tree.insert('','end',iid='q:'+str(number),values=(str(number)+'. '+title,'Odczyt raportu…'))
        ttk.Label(right,textvariable=self.heading,font=('Segoe UI',14,'bold'),wraplength=780).pack(fill='x',padx=8,pady=4)
        ttk.Label(right,textvariable=self.context,wraplength=780).pack(fill='x',padx=8)
        self.card=ttk.Notebook(right);self.card.pack(fill='both',expand=True,padx=6,pady=5)
        self.summary=self.text_tab('Podsumowanie');self.steps=self.text_tab('Przebieg')
        evidence=ttk.Frame(self.card);self.card.add(evidence,text='Dowody')
        self.evidence_tree=ttk.Treeview(evidence,columns=('file','method','status'),show='headings')
        for key,label,width in [('file','Zapis źródłowy',350),('method','Rodzaj dowodu',160),('status','Dostępność',100)]:self.evidence_tree.heading(key,text=label);self.evidence_tree.column(key,width=width)
        self.evidence_tree.pack(fill='both',expand=True);ttk.Button(evidence,text='Otwórz wskazany dowód',command=self.open_evidence).pack(anchor='w',pady=5)
        relations=ttk.Frame(self.card);self.card.add(relations,text='Powiązania')
        self.related_tree=ttk.Treeview(relations,columns=('title','basis'),show='headings');self.related_tree.heading('title',text='Węzeł');self.related_tree.heading('basis',text='Powiązanie');self.related_tree.column('title',width=360);self.related_tree.column('basis',width=210);self.related_tree.pack(fill='both',expand=True)
        ttk.Button(relations,text='Przejdź do węzła',command=self.open_relation).pack(anchor='w',pady=5)
        self.technical=self.text_tab('Szczegóły techniczne')
        self.actions=ttk.Frame(right);self.actions.pack(side='bottom',fill='x',padx=8,pady=6,before=self.card)
        footer=ttk.Frame(self,padding=8);footer.pack(side='bottom',fill='x',before=area);self.footer=footer;ttk.Label(footer,textvariable=self.status,wraplength=1100).pack(side='left',fill='x',expand=True)
        self.cancel_button=ttk.Button(footer,text='Anuluj eksport',command=self.cancel.set,state='disabled');self.cancel_button.pack(side='right')
        self.tree.bind('<<TreeviewSelect>>',lambda _:self.select_tree());self.question_tree.bind('<<TreeviewSelect>>',lambda _:self.select_question_tree())
        self.related_tree.bind('<Double-1>',lambda _:self.open_relation());self.evidence_tree.bind('<Double-1>',lambda _:self.open_evidence())
        self.bind('<Destroy>',self.destroyed,add='+');self.job=self.after(60,self.poll)
        def prepare():
            if sources is None:return sources_api.load_saved_graph(self.repo_root)
            value=sources
            graph=build_graph(value);graph['questions']=build_questions(graph,value)
            return value,graph
        self.submit('loaded',prepare)

    def text_tab(self,title):
        frame=ttk.Frame(self.card);self.card.add(frame,text=title);body=tk.Text(frame,wrap='word',font=('Segoe UI',11),padx=10,pady=10,state='disabled');body.pack(side='left',fill='both',expand=True)
        bar=ttk.Scrollbar(frame,command=body.yview);bar.pack(side='right',fill='y');body.configure(yscrollcommand=bar.set);return body
    @staticmethod
    def put(widget,text):widget.configure(state='normal');widget.delete('1.0','end');widget.insert('1.0',text);widget.configure(state='disabled')
    def submit(self,kind,operation):
        def work():
            try:value=operation();self.messages.put((kind,value)) if self.alive else None
            except Exception as exc:self.messages.put(('error',str(exc))) if self.alive else None
        self.pool.submit(work)
    def install(self,value):
        self.sources,self.graph=value
        self.tree.delete(*self.tree.get_children());self.question_tree.delete(*self.question_tree.get_children())
        if self.sources.get('_saved_view'):
            self.notice.set('Podgląd zapisanego raportu. Bieżące pliki są sprawdzane przy otwieraniu dowodu i przed eksportem.')
            self.question_tree.heading('status',text='Stan raportu')
        groups={}
        for node in self.graph['nodes'].values():
            group=node['group']
            if group not in groups:groups[group]=self.tree.insert('','end',text=group,open=group=='EVAL396')
            self.tree.insert(groups[group],'end',iid=node['id'],text=KINDS.get(node['kind'],node['kind'])+' · '+node['title'])
        for q in self.graph['questions']:self.question_tree.insert('','end',iid='q:'+str(q['number']),values=(str(q['number'])+'. '+q['title'],q['status_label']))
        self.export_all.configure(state='normal');self.status.set(f"{len(self.graph['nodes'])} węzłów · 12 odpowiedzi · braki i ograniczenia pozostają w kartach. Bez nowych pomiarów.")
        target=next(iter(self.graph['index'].get('pairs',{}).values()),next(iter(self.graph['nodes'])))
        self.navigate(target)
    def select_tree(self):
        items=self.tree.selection()
        if self.navigation.index(self.navigation.select())==0 and items and self.graph and items[0] in self.graph['nodes'] and items[0]!=self.current:self.navigate(items[0])
    def select_question_tree(self):
        items=self.question_tree.selection()
        if self.navigation.index(self.navigation.select())==1 and items and self.graph and items[0]!=self.current:self.navigate(items[0])
    def move(self,step):
        index=self.history_index+step
        if 0<=index<len(self.history):self.history_index=index;self.navigate(self.history[index],remember=False)
    def navigate(self,key,remember=True):
        if not self.graph:return
        is_question=key.startswith('q:')
        if not is_question and key not in self.graph['nodes']:return
        if remember and self.current!=key:
            self.history=self.history[:self.history_index+1]+[key];self.history_index=len(self.history)-1
        self.current=key
        for table in getattr(self,'answer_tables',[]):table['widget'].destroy()
        self.answer_tables=[]
        self.back.configure(state='normal' if self.history_index>0 else 'disabled');self.forward.configure(state='normal' if self.history_index<len(self.history)-1 else 'disabled')
        for item in self.actions.winfo_children():item.destroy()
        self.related_tree.delete(*self.related_tree.get_children());self.evidence_tree.delete(*self.evidence_tree.get_children());self.related_ids={}
        if is_question:
            q=next(q for q in self.graph['questions'] if q['number']==int(key[2:]));self.question_tree.selection_set(key);self.navigation.select(1)
            self.heading.set(f"{q['number']}. {q['title']}");self.context.set(q['status_label']+' · robocza odpowiedź wymagająca przeglądu autora')
            self.show_answer(dict(q,gaps=[s.replace('oceniane dwoma wyborami w Q8','oceniane jednym lub dwoma wyborami w Q8') for s in q['gaps']]) if q['number']==8 else q)
            for nid in q.get('mobile_image_node_ids',[]):
                for action in self.graph['nodes'][nid]['actions']:
                    if action['kind']=='mobile_images':ttk.Button(self.actions,text=action['label'],command=lambda a=action:self.activate(a),state='normal' if action['available'] else 'disabled').pack(anchor='w')
            if q['number']==8 and 'closure:q8' in self.graph['nodes']:
                action=next((a for a in self.graph['nodes']['closure:q8']['actions'] if a['kind']=='q8_review'),None)
                count=len(self.graph['nodes']['closure:q8']['details'].get('cases',[]))
                if action:ttk.Button(self.actions,text=f'Oceń {count} przykłady' if count else 'Oceń przykłady Q8',command=lambda:self.activate(action),state='normal' if action['available'] else 'disabled').pack(anchor='w')
                self.summary.configure(state='normal');self.summary.insert('end','\nQ8: poprawny tekst — jeden wybór czytelności; błąd/FP — czytelność i prawdopodobna przyczyna. Tekst poza kwalifikacją pozostaje N/A.\n')
                try:
                    store=q8_operator_store(self.graph,self.sources,self.repo_root)
                    if store is not None:
                        from ..ranking.e2e_case_evidence import q8_summary_text
                        self.summary.insert('end',q8_summary_text(store.export_snapshot())+'\n')
                except Exception as exc:self.summary.insert('end','Oceny operatora: N/A — '+str(exc)+'\n')
                self.summary.configure(state='disabled')
            self.put(self.steps,'Powiązane węzły podświetlono w zakładce Badania.\n\nMateriał do rozdziału '+str(q['chapter'])+':\n\n'+q['thesis_draft'])
            for nid in self.highlighted:self.tree.item(nid,tags=())
            self.highlighted=q['node_ids']
            for nid in self.highlighted:self.tree.item(nid,tags=('related',))
            for nid in q['node_ids']:
                item=self.related_tree.insert('','end',values=(self.graph['nodes'][nid]['title'],'Dowód do pytania'));self.related_ids[item]=nid
            refs=list(dict.fromkeys(e for nid in q['node_ids'] for e in self.graph['nodes'][nid]['evidence']));detail=q
            self.export_one.configure(state='normal' if not self.busy else 'disabled')
        else:
            n=self.graph['nodes'][key];self.navigation.select(0);self.tree.selection_set(key);self.tree.see(key)
            if key=='closure:q8' or key.startswith('review:'):
                from ..ranking.e2e_case_evidence import Q8_REVIEW_INSTRUCTIONS
                n=dict(n,summary=Q8_REVIEW_INSTRUCTIONS)
            self.heading.set(n['title']);self.context.set(KINDS[n['kind']]+' · '+n['group']+' · '+n['availability'])
            if n['details'].get('tables'):self.show_answer(dict(draft=n['summary'],tables=n['details']['tables'],gaps=n['details'].get('gaps',[])))
            else:self.put(self.summary,n['summary'])
            self.put(self.steps,'\n\n'.join(s['actor']+' · '+s['certainty']+'\n'+s['text'] for s in n['steps']) or 'Zachowany artefakt. Nie przypisano fikcyjnych kroków operatora. Wejścia i użycie wskazuje karta Powiązania.')
            for edge in self.graph['relations']:
                other=edge['target'] if edge['source']==key else edge['source'] if edge['target']==key else None
                if other:
                    direction='→ ' if edge['source']==key else '← '
                    item=self.related_tree.insert('','end',values=(self.graph['nodes'][other]['title'],direction+RELATIONS.get(edge['relation'],edge['relation'])));self.related_ids[item]=other
            for i,a in enumerate(n['actions']):
                available=a['available'] and (a['kind']!='run' or self.on_run is not None)
                ttk.Button(self.actions,text=a['label'],state='normal' if available else 'disabled',command=lambda a=a:self.activate(a)).grid(row=i//2,column=i%2,sticky='w',padx=3,pady=3)
                if not available:ttk.Label(self.actions,text=a['reason'] or 'Kartę runu otwórz z nawigatora uruchomionego w Z4.',wraplength=600).grid(row=len(n['actions'])+i,column=0,columnspan=2,sticky='w')
            refs=n['evidence'];detail=n;self.export_one.configure(state='disabled')
        for eid in refs:
            e=self.graph['evidence'][eid];self.evidence_tree.insert('','end',iid=eid,values=(Path(e['source_path']).name if e['source_path'] else e['reason'],e['method'],e['status']))
        self.put(self.technical,json.dumps(dict(card=detail,evidence=[self.graph['evidence'][e] for e in refs]),ensure_ascii=False,indent=2))
        self.breadcrumb.set('Historia: '+' → '.join(self.graph['nodes'][k]['title'] if k in self.graph['nodes'] else 'Pytanie '+k[2:] for k in self.history[max(0,self.history_index-2):self.history_index+1]))
        self.card.select(0)
    def show_answer(self,q):
        import textwrap
        self.put(self.summary,q['draft']+'\n\nDwuklik w wierszu tabeli otwiera jego dowód.\n')
        self.summary.configure(state='normal')
        for number,tab in enumerate(q.get('tables',[])):
            self.summary.insert('end','\n'+tab['title']+'\n')
            columns=[str(i) for i in range(len(tab['columns']))]+['proof']
            style=f'AnswerTable{id(self)}_{number}.Treeview'
            tree=ttk.Treeview(self.summary,columns=columns,show='headings',selectmode='browse',height=max(1,len(tab['rows'])),style=style)
            for i,row in enumerate(tab['rows']):tree.insert('','end',iid=str(i),values=row['cells']+['Otwórz' if row['node_ids'] else 'N/A'])
            tree.bind('<Double-1>',lambda event,tree=tree,rows=tab['rows']:self.open_answer_row(rows[int(tree.selection()[0])]) if tree.selection() else None)
            tree.bind('<MouseWheel>',lambda e:self.summary.yview_scroll(-int(e.delta/120),'units') or 'break')
            self.summary.window_create('end',window=tree);self.summary.insert('end','\n')
            self.answer_tables.append(dict(widget=tree,table=tab,style=style))
        self.summary.insert('end','\nOgraniczenia:\n'+'\n'.join('• '+s for s in q['gaps']))
        self.summary.configure(state='disabled');self.summary.bind('<Configure>',lambda _e:self.layout_answer_tables())
        self.layout_answer_tables()

    def layout_answer_tables(self):
        if not self.alive:return
        import tkinter.font as tkfont
        if not getattr(self,'answer_font',None):self.answer_font=tkfont.Font(root=self,family='Segoe UI',size=9)
        font=self.answer_font
        def wrap(text,width):
            lines=[];line=''
            for word in str(text).split():
                candidate=(line+' '+word).strip()
                if font.measure(candidate)<=width:line=candidate;continue
                if line:lines.append(line);line=''
                while word and font.measure(word)>width:
                    cut=len(word)
                    while cut>1 and font.measure(word[:cut])>width:cut-=1
                    lines.append(word[:cut]);word=word[cut:]
                line=word
            if line:lines.append(line)
            return '\n'.join(lines) or ''
        for item in getattr(self,'answer_tables',[]):
            tree=item['widget'];tab=item['table'];width=max(300,self.summary.winfo_width()-32);proof_width=60
            weights=[max(len(title),min(48,max((len(row['cells'][i]) for row in tab['rows']),default=8)),10) for i,title in enumerate(tab['columns'])]
            minimums=[max(font.measure(title)+16,max((font.measure(row['cells'][i])+14 for row in tab['rows'] if len(row['cells'][i])<=22),default=45)) for i,title in enumerate(tab['columns'])]
            room=max(0,width-proof_width-sum(minimums))
            widths=[int(m+room*n/sum(weights)) for m,n in zip(minimums,weights)]
            if sum(widths)>width-proof_width:widths=[max(40,int(w*(width-proof_width)/sum(widths))) for w in widths]
            height=1
            for i,(title,w) in enumerate(zip(tab['columns'],widths)):
                tree.heading(str(i),text=title);tree.column(str(i),width=w,minwidth=35,stretch=False)
            tree.heading('proof',text='Dowód');tree.column('proof',width=proof_width,minwidth=45,stretch=False)
            for i,row in enumerate(tab['rows']):
                cells=[wrap(cell,w-12) for cell,w in zip(row['cells'],widths)]
                height=max(height,max(len(c.splitlines()) for c in cells));tree.item(str(i),values=cells+['Otwórz' if row['node_ids'] else 'N/A'])
            ttk.Style(self).configure(item['style'],rowheight=height*font.metrics('linespace')+8,font=font)
            ttk.Style(self).configure(item['style']+'.Heading',font=font)

    def open_answer_row(self,row):
        ids=[i for i in row['node_ids'] if i in self.graph['nodes']]
        if len(ids)==1:self.navigate(ids[0])
        elif ids:
            self.related_tree.delete(*self.related_tree.get_children());self.related_ids={}
            for nid in ids:
                item=self.related_tree.insert('','end',values=(self.graph['nodes'][nid]['title'],'Dowód wskazanego wiersza'));self.related_ids[item]=nid
            self.card.select(3)
        else:self.status.set('Brak zarejestrowanego dowodu tego wiersza.')

    def open_relation(self):
        items=self.related_tree.selection()
        if items:self.navigate(self.related_ids[items[0]])
    def open_evidence(self):
        items=self.evidence_tree.selection()
        if items:return self.activate(dict(kind='source',args={'ref':items[0]},evidence=[items[0]],available=True))
    def activate(self,action):
        try:
            if not action['available']:raise ValueError(action.get('reason') or 'Niedostępne źródło')
            if action['kind']=='mobile_images':
                if self.busy:return
                self.busy=True;return_key=self.current;self.status.set('Sprawdzam zapisaną sesję telefonu i powiązania obrazów…')
                def prepare_mobile():
                    from ..ranking.mobile_tv_bbox_evidence import open_image_path_source
                    checked_evidence(self.graph,action['evidence'])
                    return open_image_path_source(action['args']),return_key
                self.submit('mobile_images',prepare_mobile);return
            if self.sources.get('_saved_view') and action['kind'] in {'augmentation','case','cases','q8_review','training_gt','package','run'} and not action.get('_prepared'):
                if not self.busy:self.cancel.clear()
                self.status.set('Otwieram wskazany dowód i sprawdzam jego źródła…')
                def prepare_action():
                    with hash_session():
                        state=sources_api.hydrate_saved_sources(self.sources)
                        if action['kind']=='augmentation':sources_api.verify_records(state['augmentation'].get('proof',[]),progress=lambda s:self.messages.put(('progress',s)),cancel=self.cancel)
                        if action['kind'] in {'case','cases','q8_review'}:sources_api.verify_records(sources_api.saved_case_proofs(state,action['args'].get('pair')),progress=lambda s:self.messages.put(('progress',s)),cancel=self.cancel)
                        return dict(action,_prepared=True),state
                self.submit('action_prepared',prepare_action);return None
            checked_evidence(self.graph,action['evidence']);args=action['args'];kind=action['kind'];result=None
            if kind=='augmentation':
                from .z4_augmentation_evidence import AugmentationWindow
                result=AugmentationWindow(self,self.sources['audit'],initial_key=args['dataset_key'],on_run=self.open_run,verified_data=self.sources['augmentation'])
            elif kind in {'cases','case','q8_review'}:
                from .z4_augmentation_evidence import open_saved_e2e
                campaign=self.sources['campaign'];proofs=[p for p in self.sources['proof'].values() if Path(p['source_path']).parent==Path(campaign['run_dir'])]
                for p in proofs:
                    if file_sha(p['source_path'])!=p['file_sha256']:raise ValueError('Zmieniony natywny zapis EVAL396: '+p['source_path'])
                if kind=='q8_review':
                    old=getattr(self,'q8_review_window',None)
                    if old is not None and old.winfo_exists():
                        old.deiconify();old.lift();return old
                    args=dict(args,review_output=str(self.repo_root/'Workspace'/'research_reviews'/'Q8'/file_sha(args['review_index'])))
                result=open_saved_e2e(self,dict(selection_dir=campaign['protocol']['selection_dir'],source_run=campaign['run_dir']),campaign=campaign,verified_mz=self.sources['verified_mz'],**args)
                if kind=='q8_review':
                    self.q8_review_window=result;return_key=self.current
                    def return_to_question(event):
                        if event.widget is result and self.alive:
                            try:self.navigate(return_key,remember=False);self.lift();self.focus_set()
                            except tk.TclError:pass  # Parent may be closing together with its child.
                    result.bind('<Destroy>',return_to_question,add='+')
            elif kind=='training_gt':
                from .z4_training_gt import show_training_gt
                dataset=self.sources['audit']['datasets'][args['dataset_key']]
                if args.get('record_images'):
                    wanted={str(Path(p).resolve()) for p in args['record_images']};selected=[r for r in dataset['records'] if str(Path(r['image']).resolve()) in wanted]
                    if len(selected)!=len(wanted):raise ValueError('Nie odnaleziono dokładnie wskazanych obrazów w tym zbiorze.')
                    dataset=dict(dataset,records=selected)
                result=show_training_gt(self,dataset)
            elif kind=='package':
                from .z4_research_dataset import open_package_dialog
                result=open_package_dialog(self,self.sources['package']['path'])
            elif kind=='run':result=self.open_run(args['run_id'])
            elif kind=='f6':
                from .final180_tv import FinalResultsWindow
                result=FinalResultsWindow(self,args['path'])
            else:
                ref=self.graph['evidence'][args['ref']];path=Path(ref['source_path'])
                if kind=='image':
                    from PIL import Image
                    from .zoomable_canvas import ZoomableCanvas
                    result=tk.Toplevel(self);result.title(path.name);result.geometry('1050x650');canvas=ZoomableCanvas(result);canvas.pack(fill='both',expand=True)
                    with Image.open(path) as source:picture=source.convert('RGB')
                    result.update_idletasks();canvas.set_image_fit_to_view(picture);result.canvas=canvas
                    result.bind('<Destroy>',lambda e:picture.close() if e.widget is result else None,add='+')
                else:
                    if path.suffix.lower()=='.json':body=json.dumps(record_at(sources_api.read(path),ref['record']),ensure_ascii=False,indent=2)
                    elif path.suffix.lower() in {'.txt','.log','.csv','.yaml','.yml','.md'}:
                        with path.open(encoding='utf-8-sig',errors='replace') as stream:body=stream.read(250000)
                    else:body='Plik binarny — zachowany artefakt.\nRozmiar: '+str(path.stat().st_size)+' bajtów.'
                    prefix=str(path)+'\nSHA256: '+str(ref['sha256'])+'\nRekord: '+str(ref['record'])+'\n\n'
                    result=readonly_text(self,'Zapisany dowód — '+path.name,prefix+body[:250000]+('\n[Podgląd ograniczony. Pełny zapis we wskazanym pliku.]' if len(body)>=250000 else ''))
            self.last_opened=result;self.status.set('Otwarto zapisany dowód.');return result
        except Exception as exc:self.status.set('Nie otwarto: '+str(exc));return None
    def open_run(self,run_id):
        if self.on_run is None:raise ValueError('Brak połączenia z kartą runu Z4.')
        from ..training.training_history import TrainingRun
        run=next(r for r in self.sources['audit']['runs'] if r['run_id']==run_id)
        return self.on_run(TrainingRun.from_dict(run['source_run']))
    def export(self,selected=False,output=None):
        if not self.graph or self.busy:return
        numbers=[int(self.current[2:])] if selected and self.current and self.current.startswith('q:') else None
        path=output or filedialog.askdirectory(parent=self,title='Nowy katalog odpowiedzi i dowodów')
        if not path:return
        self.busy=True;self.cancel.clear();self.export_all.configure(state='disabled');self.export_one.configure(state='disabled');self.cancel_button.configure(state='normal')
        def perform():
            with hash_session():
                graph,state=(sources_api.prepare_saved_export(self.graph,self.sources,progress=lambda s:self.messages.put(('progress',s)),cancel=self.cancel) if self.sources.get('_saved_view') else (self.graph,self.sources))
                return export_answers(graph,state,path,question_ids=numbers,cancel=self.cancel,progress=lambda s:self.messages.put(('progress',s)),q8_review_root=self.repo_root)
        self.submit('exported',perform)
    def poll(self):
        if not self.alive:return
        try:
            while True:
                kind,value=self.messages.get_nowait()
                if kind=='progress':self.status.set(value)
                elif kind=='loaded':self.install(value)
                elif kind=='action_prepared':
                    action,self.sources=value
                    self.activate(action)
                elif kind=='mobile_images':
                    from types import SimpleNamespace
                    from .z4_mobile_report_browser import MobileReportBrowser
                    source,return_key=value;self.busy=False
                    browser=MobileReportBrowser(SimpleNamespace(frame=self),parent=self,initial_image_path=source)
                    self.mobile_image_browser=browser;self.last_opened=browser.window
                    def returned(event,window=browser.window,key=return_key):
                        if event.widget is window and self.alive:
                            try:self.navigate(key,remember=False);self.lift()
                            except tk.TclError:pass
                    browser.window.bind('<Destroy>',returned,add='+');self.status.set('Otwarto ścieżkę obrazu w istniejącej przeglądarce sesji.')
                elif kind=='exported':self.exported_path=str(value);self.busy=False;self.export_all.configure(state='normal');self.export_one.configure(state='normal' if self.current and self.current.startswith('q:') else 'disabled');self.cancel_button.configure(state='disabled');self.status.set('Eksport zweryfikowany: '+str(value))
                elif kind=='error':self.busy=False;self.cancel_button.configure(state='disabled');self.export_all.configure(state='normal' if self.graph else 'disabled');self.status.set('Nie ukończono: '+value)
        except queue.Empty:pass
        self.job=self.after(60,self.poll)
    def destroyed(self,event):
        if event.widget is not self:return
        self.alive=False;self.cancel.set()
        if self.job:
            try:self.after_cancel(self.job)
            except tk.TclError:pass
        self.pool.shutdown(wait=False,cancel_futures=True)


def open_research_graph(parent,*,on_run=None):return ResearchGraphWindow(parent,on_run=on_run)
