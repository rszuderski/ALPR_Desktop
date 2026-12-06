"""Small evidence action in the existing Z4 history/compare workflow."""
from __future__ import annotations
import json
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from ..training.evidence_audit import build_audit, export_audit
from ..training.model_provenance import _run_like_dict
from ..training.run_evidence import hash_session, verified_run_parameters
from ..training import research_graph_sources as sources_api


def open_run_audit(parent, runs, *, on_run=None, repo_root=None, saved_report=None, saved_augmentation=None):
    window = tk.Toplevel(parent)
    window.title("Dowody treningów — Z4")
    window.geometry("1120x760")
    window.minsize(850, 550)
    state = {"report": None, "alive": True, "busy": False, "cohorts": [], "timer": None}
    repo_root=Path(repo_root or Path(__file__).resolve().parents[2])
    messages = queue.Queue()
    frozen_runs = [_run_like_dict(r) for r in runs]
    originals = {str(_run_like_dict(r).get("id")): r for r in runs}
    dataset_keys = {}
    status = tk.StringVar(value="Odczyt źródeł…")
    ttk.Label(window, textvariable=status, wraplength=1050).pack(fill="x", padx=12, pady=8)
    bar = ttk.Frame(window); bar.pack(fill="x", padx=12)
    book = ttk.Notebook(window); book.pack(fill="both", expand=True, padx=12, pady=8)
    model_tab = ttk.Frame(book); data_tab = ttk.Frame(book); detail_tab = ttk.Frame(book)
    book.add(model_tab, text="Modele i trening"); book.add(data_tab, text="Dane i splity"); book.add(detail_tab, text="Dowody i ograniczenia")
    def tree(parent, columns):
        widget = ttk.Treeview(parent, columns=columns, show="headings")
        for column in columns:
            widget.heading(column, text=column); widget.column(column, width=115, minwidth=75)
        scroll = ttk.Scrollbar(parent, orient="vertical", command=widget.yview)
        widget.configure(yscrollcommand=scroll.set); scroll.pack(side="right", fill="y"); widget.pack(fill="both", expand=True)
        return widget
    models = tree(model_tab, ("Run", "Epoki", "Best", "Snapshot", "Optimizer", "LR", "Status"))
    models.heading('Best',text='Best — raport');models.heading('LR',text='LR efektywny — raport')
    datasets = tree(data_tab, ("Zbiór", "Split", "Rodzaj", "Pliki", "Adnotacje", "Źródła"))
    window._models=models;window._datasets=datasets;window._audit_state=state;window._audit_status=status
    for i,r in enumerate(frozen_runs):
        snap=r.get('output_checkpoint_snapshot') or {}
        models.insert('', 'end', iid=str(i),values=(r.get('id'),str(r.get('current_epoch','N/A'))+'/'+str(r.get('epochs','N/A')),
            'N/A',snap.get('best_epoch','N/A'),'N/A','N/A','Historia — niezweryfikowane'))
    detail = tk.Text(detail_tab, wrap="word", font=("Consolas", 10)); detail.pack(fill="both", expand=True)
    def show(value):
        detail.configure(state="normal"); detail.delete("1.0", "end")
        detail.insert("1.0", json.dumps(value, ensure_ascii=False, indent=2)); detail.configure(state="disabled")
    def selected(_=None):
        ids = models.selection()
        if ids and state["report"]:
            i=int(ids[0]);r=state["report"]["runs"][i]
            show(dict(saved_report=r,current_integrity='NOT_RECHECKED'));book.select(detail_tab)
            status.set('Sprawdzam checkpoint, CSV, args i log wybranego runu…')
            def task():
                try:messages.put(('run_checked',(i,verified_run_parameters(frozen_runs[i]))))
                except Exception as exc:messages.put(('error',str(exc)))
            threading.Thread(target=task,daemon=True).start()
    models.bind("<Double-1>", selected)
    def work(*,explicit_population_audit=False):
        if state["busy"]: return
        state["busy"] = True; export_button.configure(state="disabled"); cohort_button.configure(state="disabled"); augmentation_button.configure(state="disabled")
        status.set("Podstawowe dane historii są widoczne. Odczyt zapisanego audytu; bez skanu datasetów.")
        def task():
            try:
                if explicit_population_audit:
                    with hash_session():report=build_audit(frozen_runs,cohorts=list(state['cohorts']),progress=lambda s:messages.put(('progress',s)))
                else:report=saved_report if saved_report is not None else sources_api.load_saved_run_audit(repo_root,frozen_runs)
                messages.put(("ready", report))
            except Exception as exc: messages.put(("error" if explicit_population_audit else "saved_missing", str(exc)))
        threading.Thread(target=task, daemon=True).start()
    def choose_cohorts():
        files = filedialog.askopenfilenames(parent=window, title="Manifesty populacji do porównania SHA", filetypes=[("Manifest JSON", "*.json")])
        if files: state["cohorts"] = list(files); work(explicit_population_audit=True)
    def export():
        folder = filedialog.askdirectory(parent=window, title="Katalog nowego eksportu dowodów")
        if not folder: return
        state["busy"] = True; export_button.configure(state="disabled")
        def task():
            try:
                with hash_session():messages.put(("exported",str(export_audit(state["report"],folder))))
            except Exception as exc: messages.put(("error", str(exc)))
        threading.Thread(target=task, daemon=True).start()
    def augmentation():
        if not state["report"]: return
        from .z4_augmentation_evidence import AugmentationWindow
        selected_data=datasets.selection(); selected_model=models.selection()
        key=dataset_keys.get(selected_data[0]) if selected_data and book.select()==str(data_tab) else state["report"]["runs"][int(selected_model[0])]["dataset_audit_key"] if selected_model else None
        callback=(lambda rid: on_run(originals[str(rid)])) if on_run else None
        if saved_augmentation is not None:
            window._augmentation_window=AugmentationWindow(window,state['report'],initial_key=key,on_run=callback,verified_data=saved_augmentation)
        else:
            status.set('Odczyt zapisanych par i kontrola ich źródeł…')
            def task():
                try:
                    snapshot=sources_api.saved_snapshot(repo_root);source=sources_api.hydrate_saved_sources(dict(_snapshot=snapshot,_deferred=True))
                    with hash_session():sources_api.verify_records(source['augmentation'].get('proof',[]),progress=lambda s:messages.put(('progress',s)))
                    messages.put(('augmentation_ready',(key,source['augmentation'])))
                except Exception as exc:messages.put(('error',str(exc)))
            threading.Thread(target=task,daemon=True).start()
    augmentation_button=ttk.Button(bar,text="Oryginał ↔ syntetyk",command=augmentation,state="disabled")
    augmentation_button.pack(side="left",padx=(0,8))
    window._augmentation_button=augmentation_button
    datasets.bind("<Double-1>",lambda _event:augmentation())
    cohort_button = ttk.Button(bar, text="Porównaj populacje…", command=choose_cohorts); cohort_button.pack(side="left")
    export_button = ttk.Button(bar, text="Eksportuj dowody…", command=export, state="disabled"); export_button.pack(side="left", padx=8)
    ttk.Label(bar, text="Dwuklik runu: źródła, SHA i parametry.").pack(side="left")
    def poll():
        if not state["alive"]: return
        try:
            while True:
                kind, value = messages.get_nowait()
                if kind == "progress": status.set(value); continue
                state["busy"] = False; cohort_button.configure(state="normal")
                if kind == "ready":
                    state["report"] = value
                    models.delete(*models.get_children()); datasets.delete(*datasets.get_children())
                    for i, r in enumerate(value["runs"]):
                        models.insert("", "end", iid=str(i), values=(r["run_id"], r["epochs_executed"],
                            r["best"]["best_epoch"] if r["best"]["best_epoch"] is not None else "UNKNOWN",
                            r["historical_best_epoch"], r["effective"]["optimizer"] or "UNKNOWN",
                            r["effective"]["lr0"] if r["effective"]["lr0"] is not None else "UNKNOWN",
                            "ZAPISANY AUDYT"+(" / konflikt historii" if r['best_epoch_conflict'] else '')))
                    dataset_keys.clear()
                    for key, data in value["datasets"].items():
                        for r in data["summary"]:
                            item=datasets.insert("", "end", values=(data["dataset_id"], r["split"], r["kind"],
                                r["files"], r["annotation_rows"], r.get("unique_source_scenes", "UNKNOWN")))
                            dataset_keys[item]=key
                    show({"overlaps": value["overlaps"], "comparisons": value["comparisons"],
                          "cross_split": {d["dataset_id"]: d["cross_split"] for d in value["datasets"].values()},
                          "limits": "Exact SHA nie dowodzi braku podobnych klatek. Upstream i nieudokumentowane domeny scen: UNKNOWN."})
                    status.set(f"Zapisany raport: {len(value['runs'])} runów. Bieżące SHA: przy otwieraniu runu i przed eksportem.")
                elif kind=='run_checked':
                    i,evidence=value
                    if models.selection() and models.selection()[0]==str(i):
                        show(evidence);status.set('Sprawdzono źródła wybranego runu; dataset nie był audytowany ponownie.')
                    models.set(str(i),'Status','CHECKPOINT/CSV OK' if evidence['best']['status']=='VERIFIED' else 'N/A — niepotwierdzony checkpoint')
                elif kind=='augmentation_ready':
                    from .z4_augmentation_evidence import AugmentationWindow
                    key,data=value;callback=(lambda rid:on_run(originals[str(rid)])) if on_run else None
                    window._augmentation_window=AugmentationWindow(window,state['report'],initial_key=key,on_run=callback,verified_data=data)
                elif kind=='saved_missing':status.set('Zapisany audyt niedostępny: '+value+' Nie uruchomiono nowego audytu.')
                elif kind == "exported": status.set("Zapisano: " + value)
                else: status.set("Nie ukończono: " + value); messagebox.showerror("Dowody treningów", value, parent=window)
                export_button.configure(state="normal" if state["report"] else "disabled")
                augmentation_button.configure(state="normal" if state["report"] else "disabled")
        except queue.Empty: pass
        state['timer']=window.after(100,poll)
    def close():
        state["alive"] = False; window.destroy()
    def destroyed(event):
        if event.widget is not window:return
        state['alive']=False
        if state['timer']:
            try:window.after_cancel(state['timer'])
            except tk.TclError:pass
    window.bind('<Destroy>',destroyed,add='+')
    window.protocol("WM_DELETE_WINDOW", close)
    work(); poll()
    return window
