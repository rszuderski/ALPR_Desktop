"""One read-only decision table inside the existing training details window."""
import tkinter as tk
from tkinter import ttk,font

from ..training import dynamic_mz_history as history
from . import z4_dynamic_mz_copy as words
from .form_scroll import FormScroll


class _DecisionHistory(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent,padding=12)
        self.columnconfigure(0,weight=1);self.rowconfigure(4,weight=1)
        self.context=ttk.Label(self,justify='left',wraplength=900)
        self.context.grid(row=0,column=0,sticky='ew',pady=(0,8))
        composition=ttk.LabelFrame(self,text='Skład zbioru treningowego',padding=8)
        composition.grid(row=1,column=0,sticky='ew',pady=(0,8));composition.columnconfigure(0,weight=1);composition.columnconfigure(2,weight=1)
        self.counts={}
        for i,(key,label) in enumerate(words.COMPOSITION.items()):
            row=i//2;col=(i%2)*2
            widget=ttk.Label(composition,text=label,wraplength=340,justify='left')
            widget.grid(row=row,column=col,sticky='w',padx=(0,12),pady=2)
            value=ttk.Label(composition,text='Brak zapisu',anchor='e')
            value.grid(row=row,column=col+1,sticky='e',padx=(0,12),pady=2);self.counts[key]=value
        self.total=ttk.Label(composition,justify='left',wraplength=900)
        self.total.grid(row=2,column=0,columnspan=4,sticky='ew',pady=(6,0))
        selector=ttk.Frame(self);selector.grid(row=2,column=0,sticky='ew',pady=(0,8));selector.columnconfigure(1,weight=1)
        ttk.Label(selector,text='Historia decyzji').grid(row=0,column=0,sticky='w',padx=(0,12))
        self.choice=ttk.Combobox(selector,state='readonly',width=46);self.choice.grid(row=0,column=1,sticky='ew')
        self.choice.bind('<<ComboboxSelected>>',lambda _:self.select())
        FormScroll(selector)
        readout=ttk.Frame(self);readout.grid(row=3,column=0,sticky='ew',pady=(0,8));readout.columnconfigure(0,weight=1)
        self.readout_label=ttk.Label(readout,wraplength=750,justify='left');self.readout_label.grid(row=0,column=0,sticky='ew',padx=(0,12))
        self.readout_button=ttk.Button(readout,text='Odczyt tablic…',command=self.readout);self.readout_button.grid(row=0,column=1)
        self.added_button=ttk.Button(readout,text='Dodane po tej epoce…',command=self.added);self.added_button.grid(row=0,column=2,padx=(8,0))
        table=ttk.Frame(self);table.grid(row=4,column=0,sticky='nsew');table.columnconfigure(0,weight=1);table.rowconfigure(0,weight=1)
        ids=[f'c{i}' for i in range(7)]
        self.tree=ttk.Treeview(table,columns=ids,show='headings',selectmode='browse',height=10)
        self.tree.grid(row=0,column=0,sticky='nsew')
        f=font.nametofont('TkHeadingFont')
        for key,label in zip(ids,words.HISTORY_COLUMNS):
            minimum=max(f.measure(label),f.measure('Brak pomiaru'))+24
            self.tree.heading(key,text=label,anchor='w' if key=='c0' else 'e')
            self.tree.column(key,width=minimum,minwidth=minimum,anchor='w' if key=='c0' else 'e',stretch=True)
        vertical=ttk.Scrollbar(table,orient='vertical',command=self.tree.yview);vertical.grid(row=0,column=1,sticky='ns')
        horizontal=ttk.Scrollbar(table,orient='horizontal',command=self.tree.xview);horizontal.grid(row=1,column=0,sticky='ew')
        self.tree.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
        self.tree.bind('<<TreeviewSelect>>',lambda _:self.note())
        self.reason=ttk.Label(self,justify='left',wraplength=900);self.reason.grid(row=5,column=0,sticky='ew',pady=(8,0))
        self.explanation=ttk.Label(self,justify='left',wraplength=900);self.explanation.grid(row=6,column=0,sticky='ew',pady=(4,0))
        self.usage_label=ttk.Label(self,justify='left',wraplength=900);self.usage_label.grid(row=7,column=0,sticky='ew',pady=(4,0))
        actions=ttk.Frame(self);actions.grid(row=8,column=0,sticky='e',pady=(8,0))
        self.usage_button=ttk.Button(actions,text='Użycie obrazów…',command=self.usage);self.usage_button.grid(row=0,column=0,padx=(0,8))
        self.profiles_button=ttk.Button(actions,text='Profile efektów…',command=self.profiles);self.profiles_button.grid(row=0,column=1)
        self.bind('<Configure>',self.fit,add='+');self.record=None

    def fit(self,event):
        if event.widget is self:
            for label in (self.context,self.total,self.reason,self.explanation,self.usage_label):label.configure(wraplength=max(200,event.width-28))
            self.readout_label.configure(wraplength=max(200,event.width-self.readout_button.winfo_reqwidth()-self.added_button.winfo_reqwidth()-60))

    def set_run(self,run):
        self.record=None;self.tree.delete(*self.tree.get_children());self.choice.set('');self.choice.configure(values=())
        self.reason.configure(text='');self.explanation.configure(text='')
        for label in self.counts.values():label.configure(text='Brak zapisu')
        self.total.configure(text='')
        try:self.record=history.load(run)
        except Exception as exc:self.context.configure(text='Nie można odczytać historii: '+str(exc));return
        if not self.record:self.context.configure(text='Brak zapisanej historii dynamicznego uzupełniania.');return
        record=self.record
        domain='VAL syntetyczny · protokół C' if record['frozen']['evaluation_domain']=='synthetic' else 'VAL rzeczywisty'
        text=f'{domain} · {record["val_images"]} obrazów'
        if record['controlled_metrics_test']:text+=' · Test integracji z kontrolowanymi metrykami wyboru'
        self.context.configure(text=text)
        for key,label in self.counts.items():label.configure(text=str(record['composition'].get(key,'Brak zapisu')))
        text=f'Razem TRAIN: {record["train_images"]} · W tym dodane podczas treningu: {record["added_images"]}'
        if record['composition'].get('unknown'):text+=f' · Pochodzenie nieznane: {record["composition"]["unknown"]}'
        self.total.configure(text=text)
        self.choice.configure(values=[f'Po {d["epoch"]}. epoce · dodano {d["added_images"]} obrazów' for d in record['decisions']])
        if record['decisions']:self.choice.current(0);self.select()
        else:self.reason.configure(text='Brak ukończonego pomiaru decyzyjnego.')

    def select(self):
        self.tree.delete(*self.tree.get_children());self.explanation.configure(text='')
        if not self.record or self.choice.current()<0:return
        decision=self.record['decisions'][self.choice.current()]
        measurement=decision.get('measurement_detail',{})
        self.readout_label.configure(text=history.readout_line(measurement))
        self.readout_button.configure(state='normal' if measurement.get('readout') else 'disabled')
        self.added_button.configure(state='normal' if decision.get('added_images') else 'disabled')
        lines=history.usage_lines(decision)
        self.usage_label.configure(text='\n'.join(lines[:3]))
        self.usage_button.configure(state='normal' if lines else 'disabled')
        self.profiles_button.configure(state='normal' if self.record.get('effect_profiles') else 'disabled')
        measure=font.nametofont('TkDefaultFont')
        for key,label in zip(self.tree['columns'],history.headers(decision)):
            minimum=max(measure.measure(label),measure.measure('Brak pomiaru'))+24
            self.tree.heading(key,text=label);self.tree.column(key,minwidth=minimum,width=max(minimum,self.tree.column(key,'width')))
        for row in history.rows(decision):self.tree.insert('',tk.END,iid=row[0],values=row)
        summary=history.policy_description(decision)+'\n'+history.coverage(decision)+'\n'+history.reason(decision)
        self.reason.configure(text=summary)

    def note(self):
        selected=self.tree.selection()
        if selected and self.record:self.explanation.configure(text=history.class_details(self.record['decisions'][self.choice.current()],selected[0]))

    def readout(self):
        if self.record and self.choice.current()>=0:
            from .z4_dynamic_mz_readout import show
            show(self,self.record['decisions'][self.choice.current()].get('measurement_detail',{}))

    def added(self):
        if not self.record or self.choice.current()<0:return
        from pathlib import Path
        from types import SimpleNamespace
        from .z4_dataset_preview import open_yolo_dataset_preview
        decision=self.record['decisions'][self.choice.current()]
        row=next((r for r in self.record['revision']['train'] if r.get('decision_key')==decision['key']),None)
        if row:
            batch=(Path(self.record['root'])/row['image_path']).parents[2]
            return open_yolo_dataset_preview(SimpleNamespace(frame=self),batch,filter_name=f'Dodane po tej epoce · {decision["epoch"]}')

    def usage(self):
        if not self.record or self.choice.current()<0:return
        from .z4_dynamic_mz_readout import show_usage
        return show_usage(self,self.record['decisions'][self.choice.current()])

    def profiles(self):
        if self.record:
            from .z4_dynamic_mz_readout import show_profiles
            return show_profiles(self,self.record['effect_profiles'])


class _SeriesHistory(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent,padding=12)
        from ..training.mz_series_report import SCOPES
        self.columnconfigure(0,weight=1);self.rowconfigure(1,weight=1)
        self.context=ttk.Label(self,justify='left',wraplength=900);self.context.grid(row=0,column=0,sticky='ew',pady=(0,8))
        self.tabs=ttk.Notebook(self);self.tabs.grid(row=1,column=0,sticky='nsew')
        comparison=ttk.Frame(self.tabs,padding=8);comparison.columnconfigure(0,weight=1);comparison.rowconfigure(1,weight=1)
        self.tabs.add(comparison,text='Porównaj dalszą naukę')
        self.scope=ttk.Combobox(comparison,values=[SCOPES[k] for k in ('batch_effect','whole_strategy')],state='readonly',width=32)
        self.scope.grid(row=0,column=0,sticky='w',pady=(0,8));self.scope.current(0);self.scope.bind('<<ComboboxSelected>>',lambda _:self.refresh())
        table=ttk.Frame(comparison);table.grid(row=1,column=0,sticky='nsew');table.columnconfigure(0,weight=1);table.rowconfigure(0,weight=1)
        self.tree=ttk.Treeview(table,columns=('variant','control','point','exact','cer'),show='headings',selectmode='browse',height=9)
        self.tree.grid(row=0,column=0,sticky='nsew')
        f=font.nametofont('TkDefaultFont')
        for key,title,width,anchor in (
            ('variant','Wariant',230,'w'),('control','Porównanie z',230,'w'),('point','Pomiar',130,'w'),
            ('exact','Pełny numer · różnica [p.p.]',170,'e'),('cer','CER · różnica',100,'e')):
            size=max(f.measure(title)+24,width)
            self.tree.heading(key,text=title,anchor=anchor);self.tree.column(key,width=size,minwidth=size,anchor=anchor,stretch=key in ('variant','control'))
        for orientation,column,row in (('vertical',1,0),('horizontal',0,1)):
            scroll=ttk.Scrollbar(table,orient=orientation,command=self.tree.yview if column else self.tree.xview)
            scroll.grid(column=column,row=row,sticky='ns' if column else 'ew')
            self.tree.configure(**{'yscrollcommand' if column else 'xscrollcommand':scroll.set})
        self.detail=ttk.Label(comparison,justify='left',wraplength=850);self.detail.grid(row=2,column=0,sticky='ew',pady=(8,0))
        self.tree.bind('<<TreeviewSelect>>',lambda _:self.show_pair())
        decisions=ttk.Frame(self.tabs,padding=(8,8,8,0));decisions.columnconfigure(0,weight=1);decisions.rowconfigure(1,weight=1)
        self.tabs.add(decisions,text='Historia decyzji')
        self.variant=ttk.Combobox(decisions,state='readonly',width=42);self.variant.grid(row=0,column=0,sticky='ew',pady=(0,8))
        self.variant.bind('<<ComboboxSelected>>',lambda _:self.show_variant())
        self.decisions=_DecisionHistory(decisions);self.decisions.grid(row=1,column=0,sticky='nsew')
        FormScroll(comparison);FormScroll(decisions)
        self.bind('<Configure>',lambda e:self.detail.configure(wraplength=max(240,e.width-48)) if e.widget is self else None,add='+')

    def set_run(self,run):
        from ..training import mz_series_report as report
        self.record=report.load(run);self.series=self.record['series']
        domain='Próba techniczna · VAL syntetyczny' if self.series['purpose']=='technical' else 'VAL rzeczywisty'
        self.context.configure(text=domain+' · '+self.series['series_id'])
        self.nodes=[n for n in self.series['plan'] if self.series['nodes'].get(n['id'],{}).get('dynamic_root')]
        self.variant.configure(values=[report.label(n) for n in self.nodes])
        if self.nodes:self.variant.current(0);self.show_variant()
        self.refresh()

    def refresh(self):
        from ..training import mz_series_report as report
        scope='whole_strategy' if self.scope.current()==1 else 'batch_effect'
        self.rows=[r for r in self.series['comparisons'] if r['scope']==scope]
        self.tree.delete(*self.tree.get_children());self.detail.configure(text='')
        for i,r in enumerate(self.rows):
            point='Epoka '+str(r['epoch']) if r['axis']=='epoch' else 'Aktualizacje '+str((r.get('baseline') or {}).get('optimizer_updates','—'))
            self.tree.insert('', 'end', iid=str(i),values=(report.label(r['node']),report.label(r['control']),point,
                report.number(r.get('exact_change_pp')),report.number(r.get('cer_change'))))
        if self.rows:self.tree.selection_set('0');self.show_pair()

    def show_pair(self):
        from ..training.mz_series_report import STATUS
        selection=self.tree.selection()
        if not selection:return
        r=self.rows[int(selection[0])];a=r.get('variant') or {};b=r.get('baseline') or {};pairs=r.get('paired') or {}
        text=STATUS[r['status']]
        if r['status']=='measured':
            text+=f' · Poprawione: {pairs.get("improved","—")} · Pogorszone: {pairs.get("worsened","—")}'
            text+=f'\nAktualizacje wag: {a.get("optimizer_updates","—")} / {b.get("optimizer_updates","—")} · Prezentacje obrazów: {a.get("presentations","—")} / {b.get("presentations","—")}'
        self.detail.configure(text=text)

    def show_variant(self):
        from pathlib import Path
        if self.variant.current()<0:return
        node=self.series['nodes'][self.nodes[self.variant.current()]['id']]
        self.decisions.set_run(dict(id=node['run_id'],output_dir=str((Path(self.record['root'])/node['dynamic_root']).parent)))


class DecisionHistory(ttk.Frame):
    """Reuse the existing history entry point for either a run or its series."""
    def __init__(self,parent):
        super().__init__(parent);self.columnconfigure(0,weight=1);self.rowconfigure(0,weight=1);self.content=None

    def set_run(self,run):
        from pathlib import Path
        value=run if isinstance(run,dict) else run.to_dict()
        cls=_SeriesHistory if (Path(value['output_dir'])/'mz_series.json').is_file() else _DecisionHistory
        if not isinstance(self.content,cls):
            if self.content is not None:self.content.destroy()
            self.content=cls(self);self.content.grid(row=0,column=0,sticky='nsew')
        self.content.set_run(run)
