"""E2E campaign panel in the existing native EVAL396 Notebook."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageDraw

from .zoomable_canvas import ZoomableCanvas
from ..image_orientation import read_oriented_bgr
from ..ranking.eval396 import contained
from ..rectification.plate_rectifier import PlateRectifier
from ..ranking.e2e_case_evidence import cases


def runner_api():
    from ..ranking import e2e_eval_runner
    return e2e_eval_runner


def report_api():
    from ..ranking import e2e_eval_report
    return e2e_eval_report


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%".replace(".", ",")


class E2EMeasurementPanel(ttk.Frame):
    def __init__(self, parent, selection_dir):
        super().__init__(parent, padding=10)
        self.selection_dir = Path(selection_dir).resolve()
        if self.selection_dir.name == "selection_manifest.json":
            self.selection_dir = self.selection_dir.parent
        self.output_root = self.selection_dir.parent.parent / "evaluation_runs"
        self.alive, self.busy, self.running = True, False, False
        self._scene_progress = None
        self.prepared = self.approval = self.campaign = None
        self.messages, self.cancelled = queue.Queue(), threading.Event()
        self.epoch, self.poll_job = 0, None
        self.history, self.error_rows = [], []
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        self.heading_label = ttk.Label(self, text="E2E — pełna scena → tekst", font=("Segoe UI", 16, "bold"))
        self.heading_label.grid(row=0, column=0, sticky="w")
        choices = ttk.LabelFrame(self, text="1. Wybierz zapis MT i pary modeli — propozycja bez podpisu", padding=7)
        choices.grid(row=1, column=0, sticky="ew", pady=6)
        choices.columnconfigure(1, weight=1)
        ttk.Label(choices, text="Cache MT:").grid(row=0, column=0, sticky="w")
        caches = sorted(self.output_root.glob("EVAL396_MT_run_*"), reverse=True)
        caches = [str(path) for path in caches if path.is_dir() and not path.name.endswith('.partial')]
        self.cache = tk.StringVar(value=caches[0] if caches else "")
        self.cache_entry = ttk.Combobox(choices, textvariable=self.cache, values=caches)
        self.cache_entry.grid(row=0, column=1, columnspan=3, sticky="ew", padx=5)
        self.browse_button = ttk.Button(choices, text="Wybierz katalog…", command=self.browse)
        self.browse_button.grid(row=0, column=4)
        self.device = tk.StringVar(value="0")
        ttk.Label(choices, text="Urządzenie:").grid(row=1, column=0, sticky="w")
        self.device_combo = ttk.Combobox(choices, textvariable=self.device, values=("0", "cpu"), state="readonly", width=8)
        self.device_combo.grid(row=1, column=1, sticky="w", padx=5)
        ttk.Label(choices, text="0 = CUDA:0 • FP32 • MT z cache • MZ na przewidzianych cropach").grid(row=1, column=2, columnspan=3, sticky="w")
        pair_frame = ttk.Frame(choices)
        pair_frame.grid(row=2, column=0, columnspan=5, sticky="ew", pady=(5, 0))
        self.pair_vars, self.pair_buttons = {}, []
        for i, plate in enumerate(("MT-n", "MT-DAY", "MT-NIGHT")):
            ttk.Label(pair_frame, text=plate + " →").grid(row=i, column=0, sticky="w", padx=(0, 8))
            for j, chars in enumerate(("MZ-s", "MZ-DAY", "MZ-NIGHT")):
                var = tk.BooleanVar(value=i == j)
                button = ttk.Checkbutton(pair_frame, text=chars, variable=var)
                button.grid(row=i, column=j+1, sticky="w", padx=16)
                self.pair_vars[(plate, chars)] = var
                self.pair_buttons.append(button)
        self.signature_frame = ttk.LabelFrame(self, text="2. Odbiór protokołu — nie uruchamia pomiaru", padding=7)
        self.signature_frame.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        self.signature_frame.columnconfigure(1, weight=1)
        self.operator = tk.StringVar()
        self.acknowledged = tk.BooleanVar(value=False)
        ttk.Label(self.signature_frame, text="Podpis operatora:").grid(row=0, column=0, sticky="w")
        self.operator_entry = ttk.Entry(self.signature_frame, textvariable=self.operator)
        self.operator_entry.grid(row=0, column=1, sticky="ew", padx=6)
        self.approve_button = ttk.Button(self.signature_frame, text="Zatwierdź protokół i pary", command=self.approve)
        self.approve_button.grid(row=0, column=2, rowspan=2, padx=5)
        self.ack_button = ttk.Checkbutton(self.signature_frame, text="Akceptuję widoczny protokół, pary, rektyfikację i metryki.",
                                          variable=self.acknowledged, command=self.signature_changed)
        self.ack_button.grid(row=1, column=0, columnspan=2, sticky="w")
        self.signature_frame.grid_remove()
        self.views = ttk.Notebook(self)
        self.views.grid(row=3, column=0, sticky="nsew")
        results, protocol_view, preview, history = (ttk.Frame(self.views, padding=6) for _ in range(4))
        for frame, title in ((results, "Wyniki i wykres"), (protocol_view, "Protokół i modele"), (preview, "Przypadki GT i predykcje"), (history, "Historia E2E")):
            self.views.add(frame, text=title)
        results.columnconfigure(0, weight=1)
        results.rowconfigure(2, weight=1)
        self.domain = tk.StringVar(value="ALL")
        domain_combo = ttk.Combobox(results, textvariable=self.domain, values=("ALL", "DAY", "NIGHT"), state="readonly", width=10)
        domain_combo.grid(row=0, column=0, sticky="w")
        domain_combo.bind("<<ComboboxSelected>>", lambda _: self.refresh_results())
        self.table = self._tree(results, ("pair", "exact", "cer", "no_read", "precision", "recall", "f1", "iou", "conditional", "fp"),
            ("Para", "Exact (licznik / GT)", "Micro-CER", "NO_READ", "bbox Precision", "bbox Recall", "bbox F1", "Śr. IoU (TP)", "Conditional Exact", "FP OCR"), height=4)
        self.table.master.grid(row=1, column=0, sticky="ew", pady=4)
        self.table.column("pair", width=210)
        self.table.bind("<<TreeviewSelect>>", self.select_aggregate)
        self.chart = tk.Canvas(results, background="#fafbf7", highlightthickness=0, height=170)
        self.chart.grid(row=2, column=0, sticky="nsew")
        self.chart.bind("<Configure>", lambda _: self.draw_chart())
        protocol_view.rowconfigure(0, weight=1)
        protocol_view.columnconfigure(0, weight=1)
        self.protocol_text = tk.Text(protocol_view, wrap="word", height=10, font=("Segoe UI", 10))
        self.protocol_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(protocol_view, command=self.protocol_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.protocol_text.configure(yscrollcommand=scrollbar.set, state="disabled")
        self.preview_frame = preview
        preview.rowconfigure(1, weight=1)
        preview.columnconfigure(0, weight=1)
        self.errors = self._tree(preview, ("pair", "plate", "status", "text"), ("Para", "GT / indeks FP", "Przyczyna", "Odczyt"), height=3)
        self.errors.master.grid(row=0, column=0, sticky="ew")
        self.errors.bind("<<TreeviewSelect>>", self.select_error)
        canvases = ttk.Panedwindow(preview, orient="horizontal")
        canvases.grid(row=1, column=0, sticky="nsew", pady=5)
        self.scene_canvas = ZoomableCanvas(canvases, bg="#101820", highlightthickness=0)
        self.crop_canvas = ZoomableCanvas(canvases, bg="#101820", highlightthickness=0)
        canvases.add(self.scene_canvas, weight=3)
        canvases.add(self.crop_canvas, weight=2)
        self.preview_note = tk.StringVar(value="Podgląd jest dostępny po odczycie wyników. Nie uruchamia modeli.")
        self.preview_note_label=ttk.Label(preview,textvariable=self.preview_note,wraplength=1000)
        self.preview_note_label.grid(row=2,column=0,sticky="ew")
        history.rowconfigure(1, weight=1)
        history.columnconfigure(0, weight=1)
        self.history_button = ttk.Button(history, text="Odśwież historię E2E", command=self.refresh_history)
        self.history_button.grid(row=0, column=0, sticky="w")
        self.history_tree = self._tree(history, ("date", "status", "pairs", "path"), ("Data UTC", "Stan zapisu", "Pary", "Katalog"), height=5)
        self.history_tree.master.grid(row=1, column=0, sticky="nsew", pady=5)
        self.history_tree.bind("<<TreeviewSelect>>", self.select_history)
        footer = ttk.Frame(self)
        footer.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        footer.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value="NOT_RUN — sprawdź źródła i protokół. F3-C wymaga osobnej dyspozycji operatora.")
        self.status_label = ttk.Label(footer, textvariable=self.status, wraplength=1050)
        self.status_label.grid(row=0, column=0, sticky="ew")
        self.progress = ttk.Progressbar(footer, mode="indeterminate")
        self.progress.grid(row=1, column=0, sticky="ew", pady=5)
        buttons = ttk.Frame(footer)
        buttons.grid(row=2, column=0, sticky="ew")
        self.prepare_button = ttk.Button(buttons, text="Sprawdź protokół E2E", command=self.prepare)
        self.start_button = ttk.Button(buttons, text="[ E2E ] Uruchom pomiar", command=self.launch)
        self.resume_button = ttk.Button(buttons, text="Wznów zapisany przebieg", command=self.resume)
        self.export_button = ttk.Button(buttons, text="Eksport CSV / SVG / PNG / MD", command=self.export)
        self.cancel_button = ttk.Button(buttons, text="Anuluj", command=self.cancel)
        self.case_export_button = ttk.Button(buttons, text="Dowody GT-crop / E2E", command=self.export_cases)
        for i, button in enumerate((self.prepare_button, self.start_button, self.resume_button, self.export_button, self.case_export_button, self.cancel_button)):
            button.grid(row=0, column=i, sticky="ew", padx=(0, 5))
            buttons.columnconfigure(i, weight=1)
        self.variable_traces = []
        for variable, callback in ((self.cache, self.invalidate), (self.device, self.invalidate), (self.operator, self.signature_changed)):
            self.variable_traces.append((variable, variable.trace_add("write", callback)))
        for variable in self.pair_vars.values():
            self.variable_traces.append((variable, variable.trace_add("write", self.invalidate)))
        self.bind("<Destroy>", self.destroyed, add="+")
        self.bind("<Configure>", self.resized, add="+")
        self.update_controls()
        self.draw_chart()
        self.poll_job = self.after(80, self.poll)

    @staticmethod
    def _tree(parent, columns, headings, height):
        frame = ttk.Frame(parent)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=height, selectmode="browse")
        for col, heading in zip(columns, headings):
            tree.heading(col, text=heading)
            tree.column(col, width=130, minwidth=75, stretch=True)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        return tree

    def chosen_pairs(self):
        return [pair for pair, var in self.pair_vars.items() if var.get()]

    @property
    def can_start(self):
        return bool(not self.busy and self.prepared and self.approval and self.campaign is None)

    @property
    def can_resume(self):
        return bool(not self.busy and self.campaign and self.campaign['status'] in {'PARTIAL', 'RUNNING'} and self.prepared and self.approval)

    def update_controls(self):
        def state(widget, yes):
            widget.configure(state="normal" if yes else "disabled")
        state(self.prepare_button, not self.busy and bool(self.cache.get()) and bool(self.chosen_pairs()))
        state(self.approve_button, not self.busy and self.prepared is not None and self.acknowledged.get() and bool(self.operator.get().strip()) and self.approval is None)
        state(self.start_button, self.can_start)
        state(self.resume_button, self.can_resume)
        state(self.export_button, not self.busy and self.campaign is not None and self.campaign['status'] != 'RUNNING')
        state(self.cancel_button, self.busy)
        for widget in (self.cache_entry, self.browse_button, self.operator_entry, self.ack_button, self.history_button, *self.pair_buttons):
            state(widget, not self.busy)
        self.device_combo.configure(state="disabled" if self.busy else "readonly")

    def resized(self, event):
        if event.widget is self:
            self.status_label.configure(wraplength=max(400, event.width-30))

    def browse(self):
        value = filedialog.askdirectory(parent=self, title="Ukończony przebieg MT EVAL396", initialdir=str(self.output_root))
        if value:
            self.cache.set(value)

    def invalidate(self, *_):
        self.epoch += 1
        self.prepared = self.approval = self.campaign = None
        self.acknowledged.set(False)
        self.signature_frame.grid_remove()
        self.clear_protocol()
        self.status.set("NOT_RUN — wybór zmieniony. Sprawdź aktualny protokół przed podpisem.")
        self.refresh_results()
        self.update_controls()

    def signature_changed(self, *_):
        was_signed = self.approval is not None
        self.approval = None
        self.epoch += 1
        if was_signed:
            self.status.set('Podpis zmieniony — zatwierdź ponownie protokół przed uruchomieniem.')
            if self.prepared:
                self.show_protocol()
        self.update_controls()

    def work(self, kind, operation, text):
        if self.busy:
            return
        self.busy, self.running = True, kind == "run"
        self._scene_progress = None
        self.cancelled.clear()
        self.status.set(text)
        self._show_busy_progress(reset=True)
        self.update_controls()
        epoch = self.epoch
        messages = self.messages
        def worker():
            try:
                messages.put((kind, epoch, operation()))
            except Exception as exc:
                messages.put(("error", epoch, (type(exc).__name__, str(exc), kind)))
        threading.Thread(target=worker, name="z4-e2e-" + kind, daemon=True).start()

    def _show_busy_progress(self, *, reset=False):
        # Repeated stage messages must not reset the moving marker. A previous
        # maximum=1 cannot be reused either: it makes the marker jump end to end.
        if reset or str(self.progress['mode']) != 'indeterminate':
            self.progress.stop()
            self.progress.configure(mode='indeterminate', maximum=200, value=0)
            self.progress.start(20)

    def _show_progress(self, value):
        if 'total' in value:
            completed, total = value.get('completed', 0), value['total']
            if self.running:
                self._scene_progress = (completed, total)
            if completed < total:
                self.progress.stop()
                self.progress.configure(mode='determinate', maximum=max(1, total), value=completed)
            else:
                # The last raw scene is not the end of source verification,
                # scoring and loading the verified report. No invented percent.
                self._show_busy_progress()
        elif 'detections' not in value:
            self._show_busy_progress()
        # Detection-only messages retain the current scene count. Uncounted
        # phases animate, using the native runner's events without text matching.
        message = value['message']
        if self._scene_progress:
            completed, total = self._scene_progress
            if total > 0 and completed >= total:
                message = f'Predykcje: {completed}/{total} scen-par. ' + message
        self.status.set(message)

    def progress_callback(self, *, checking=False):
        messages, epoch, cancelled = self.messages, self.epoch, self.cancelled
        def callback(value):
            if checking and cancelled.is_set():
                raise InterruptedError("Sprawdzanie anulowane")
            messages.put(("progress", epoch, value))
        return callback

    def prepare(self):
        if self.busy:
            return
        selection, cache, pairs, device = self.selection_dir, self.cache.get(), self.chosen_pairs(), self.device.get()
        self.prepared = self.approval = self.campaign = None
        self.signature_frame.grid_remove()
        self.clear_protocol()
        self.refresh_results()
        progress = self.progress_callback(checking=True)
        self.work("prepared", lambda: runner_api().prepare_campaign(selection, cache, pairs=pairs, device=device, progress=progress),
                  "Sprawdzam źródła, EXIF, raw MT i kontrakty MZ. Inferencja nie jest uruchamiana.")

    def approve(self):
        if self.busy or not self.prepared or not self.acknowledged.get() or not self.operator.get().strip():
            return
        prepared, operator = self.prepared, self.operator.get()
        self.work("approved", lambda: runner_api().save_approval(prepared, operator=operator, acknowledged=True), "Weryfikuję aktualność i zapisuję podpis protokołu…")

    def launch(self):
        if self.can_start:
            prepared, approval = self.prepared, self.approval
            progress, cancelled = self.progress_callback(), self.cancelled.is_set
            self.work("run", lambda: runner_api().run_campaign(prepared, approval, progress=progress, cancelled=cancelled),
                      "Uruchomiono E2E na jawne polecenie operatora…")

    def resume(self):
        if self.can_resume:
            prepared, approval, directory = self.prepared, self.approval, self.campaign['run_dir']
            progress, cancelled = self.progress_callback(), self.cancelled.is_set
            self.work("run", lambda: runner_api().run_campaign(prepared, approval, resume_dir=directory,
                      progress=progress, cancelled=cancelled), "Weryfikuję zapisane detekcje przed wznowieniem…")

    def cancel(self):
        self.cancelled.set()
        self.status.set("Zgłoszono anulowanie. Ukończona detekcja zostanie zapisana; przebieg pozostanie PARTIAL.")

    def refresh_history(self):
        output_root = self.output_root
        self.work("history", lambda: runner_api().list_campaigns(output_root), "Odczytuję historię E2E bez uruchamiania modeli…")

    def select_history(self, _event=None):
        selected = self.history_tree.selection()
        if self.busy or not selected:
            return
        path = self.history[int(selected[0])]['run_dir']
        self.work("loaded", lambda: runner_api().load_campaign(path), "Weryfikuję zapis E2E i jego źródła…")

    def export(self):
        if self.busy or self.campaign is None:
            return
        output = filedialog.askdirectory(parent=self, title="Katalog nowego raportu E2E", initialdir=str(self.output_root.parent))
        if output:
            directory = self.campaign['run_dir']
            progress = self.progress_callback(checking=True)
            self.work("exported", lambda: report_api().export_report(directory, output, progress=lambda text: progress({"message": text})), "Eksportuję zapisane wyniki…")

    def show_protocol(self):
        p = self.prepared['protocol']
        text = ("PROPOZYCJA / ODBIÓR — podpis nie uruchamia pomiaru. F3-C wymaga osobnej dyspozycji.\n"
            f"Dane: {p['evidence_kind']}\nProtokół SHA: {p['protocol_sha256']}\n"
            f"Podpis: {(self.approval or {}).get('operator_signature', 'BRAK — propozycja')}\n"
            "Kolejność: pełna scena EXIF → wszystkie raw MT → quad z kotwicą k0 → crop → MZ → tekst.\n"
            "Bez GT assist, bbox fallback, ROI, AutoZoom, EasyOCR i przełączania według domeny.\n"
            "Matching: bbox IoU ≥ 0,50, confidence/index → IoU/plate_id. Micro-CER zawiera NO_READ.\n\n" +
            json.dumps({k:p[k] for k in ('pairs','counts','rectification','inference','runtime','mt_models','mz_models')}, ensure_ascii=False, indent=2))
        self.protocol_text.configure(state='normal')
        self.protocol_text.delete('1.0','end')
        self.protocol_text.insert('1.0',text)
        self.protocol_text.configure(state='disabled')

    def clear_protocol(self):
        self.protocol_text.configure(state='normal')
        self.protocol_text.delete('1.0','end')
        self.protocol_text.insert('1.0','Brak aktualnego, zweryfikowanego protokołu E2E.')
        self.protocol_text.configure(state='disabled')

    def refresh_results(self):
        self.table.delete(*self.table.get_children())
        if self.campaign:
            for row in report_api().summary_rows(self.campaign, self.domain.get()):
                self.table.insert('', 'end', values=(row['pair'].replace('__',' + '),
                    f"{row['exact_matches']}/{row['plates']} ({pct(row['exact_match_rate'])})", pct(row['cer']), row['no_read'], pct(row['box_precision']), pct(row['box_recall']), pct(row['box_f1']), pct(row['box_iou_mean']),
                    f"{row['conditional_exact_matches']}/{row['conditional_plates']}", row['fp_ocr']))
        self.refresh_cases()
        self.scene_canvas.clear_image()
        self.crop_canvas.clear_image()
        self.draw_chart()

    def refresh_cases(self, pair=None, *, readable_only=False):
        self.errors.delete(*self.errors.get_children())
        self.error_rows = cases(self.campaign or {}, pair=pair, domain=self.domain.get(),
                                readable_only=readable_only, include_fp=not readable_only)
        for index, row in enumerate(self.error_rows):
            status = row.get('failure') or ('FP' if row['record_kind']=='FP' else 'CORRECT' if row.get('readable') else 'UNREADABLE_GT')
            self.errors.insert('', 'end', iid=str(index), values=(row['pair'],row['plate_id'],status,row.get('prediction','')))

    def select_aggregate(self, _event=None):
        if self.busy or not self.campaign or not self.table.selection():
            return
        index = list(self.table.get_children()).index(self.table.selection()[0])
        rows = report_api().summary_rows(self.campaign,self.domain.get())
        if index >= len(rows):
            return
        self.refresh_cases(rows[index]['pair'],readable_only=True)
        self.views.select(2)
        self.preview_note.set(f"{len(self.error_rows)} czytelnych GT w mianowniku wybranego agregatu.")

    def export_cases(self):
        if self.busy or not self.campaign:
            return
        verified = getattr(self.winfo_toplevel(),'verified_report',None)
        if not verified:
            self.status.set("Najpierw odczytaj zapisane wyniki MZ na wycinkach GT.")
            return
        output = filedialog.askdirectory(parent=self,title="Katalog nowego eksportu przypadków")
        if output:
            from ..ranking.e2e_case_evidence import export_case_evidence
            self.work('case_exported',lambda:export_case_evidence(self.campaign['run_dir'],verified,output),
                      "Łączę zapisane GT-crop i E2E po źródłowym SHA i identyfikatorze tablicy…")

    def draw_chart(self):
        canvas = self.chart
        canvas.delete('all')
        width, height = max(canvas.winfo_width(), 300), max(canvas.winfo_height(), 80)
        rows = report_api().summary_rows(self.campaign, self.domain.get()) if self.campaign else []
        if not rows:
            canvas.create_text(width/2, height/2, text="Brak wyników E2E. Metryki pojawią się po rzeczywistym pomiarze i scoringu.", width=width-40, fill='#425646')
            return
        left, right, top, bottom = 190, width-65, 34, height-32
        for value in (0,25,50,75,100):
            x = left+(right-left)*value/100
            canvas.create_line(x,top,x,bottom,fill='#d6ded3')
            canvas.create_text(x,bottom+15,text=f'{value}%',fill='#425646')
        canvas.create_text(12,12,anchor='w',text=f"Exact Match — {self.domain.get()} • {self.campaign['protocol']['evidence_kind']}",fill='#214535')
        step = (bottom-top)/max(1,len(rows))
        for index,row in enumerate(rows):
            y = top+step*(index+.5)
            canvas.create_text(left-12,y,anchor='e',text=row['pair'].replace('__',' + '),fill='#214535')
            x = left+(right-left)*(row['exact_match_rate'] or 0)
            canvas.create_rectangle(left,y-9,x,y+9,fill='#36886b',outline='')
            canvas.create_text(x+7,y,anchor='w',text=pct(row['exact_match_rate']),fill='#214535')

    def select_error(self, _event=None):
        selected = self.errors.selection()
        if not selected or not self.campaign or self.busy:
            return
        row = self.error_rows[int(selected[0])]
        try:
            from ..ranking.e2e_case_images import render_case
            verified = getattr(self.winfo_toplevel(), 'verified_report', None)
            image, crop, note, proof = render_case(self.campaign, row, verified)
            self.scene_canvas.set_image_fit_to_view(image)
            self.crop_canvas.clear_image()
            if crop is not None:
                self.crop_canvas.set_image_fit_to_view(crop)
            self.preview_note.set(note)
        except Exception as exc:
            self.preview_note.set('Błąd podglądu: '+str(exc))

    def start_q8_review(self, index_path, output_dir, *, case_id=None):
        """Reuse the case canvases and the existing atomic review store."""
        from ..ranking.e2e_case_evidence import Q8ReviewStore, Q8_READABILITY, Q8_CAUSES
        if not self.alive:return
        try:
            self.q8_store = Q8ReviewStore(index_path, output_dir, self.campaign)
            self.q8_state = self.q8_store.snapshot()
        except Exception as exc:
            self.preview_note.set('Nie można otworzyć Q8: '+str(exc))
            self.status.set(self.preview_note.get());self.views.select(self.preview_frame)
            self.scene_canvas.clear_image();self.scene_canvas.create_text(20,30,anchor='nw',text=self.preview_note.get(),fill='white',width=550)
            return
        self.heading_label.configure(text="Q8 — ocena przykładów")
        self.q8_readability = None;self.q8_current = None;self.q8_rendered = False;self.q8_inspecting=False
        self.errors.master.grid_remove();self.cache_entry.master.grid_remove();self.signature_frame.grid_remove();self.status_label.master.grid_remove()
        for tab in self.views.tabs():
            if str(tab) != str(self.preview_frame):self.views.hide(tab)
        self.views.tab(self.preview_frame, text='Ocena Q8')
        self.q8_text = tk.StringVar();self.q8_detail = tk.StringVar();self.q8_notice = tk.StringVar()
        top = ttk.Frame(self.preview_frame);top.grid(row=0,column=0,sticky='ew',pady=(0,5))
        ttk.Label(top,textvariable=self.q8_text,font=('Segoe UI',14,'bold'),wraplength=1150).pack(anchor='w')
        ttk.Label(top,textvariable=self.q8_detail,wraplength=1150).pack(anchor='w',pady=(3,0))
        self.q8_overlay_details=tk.BooleanVar(value=False)
        ttk.Checkbutton(top,text='Dodatkowe bbox i szczegóły geometrii',variable=self.q8_overlay_details,
                        command=lambda:self.q8_render_current(preserve_view=True)).pack(anchor='w')
        self.preview_frame.bind('<Configure>',lambda event:self.preview_note_label.configure(wraplength=max(400,event.width-24)),add='+')
        self.q8_controls = ttk.Frame(self.preview_frame);self.q8_controls.grid(row=3,column=0,sticky='ew',pady=(5,0))
        self.q8_readability_label=ttk.Label(self.q8_controls,text='1. Czy tablica jest czytelna na oryginalnej fotografii?',font=('Segoe UI',11,'bold'),wraplength=450)
        self.q8_readability_label.grid(row=0,column=0,sticky='w',padx=(0,12))
        self.q8_cause_label=ttk.Label(self.q8_controls,text='2. Co zawiodło?',font=('Segoe UI',11,'bold'))
        self.q8_cause_label.grid(row=1,column=0,sticky='w',padx=(0,12))
        self.q8_readability_var = tk.StringVar();self.q8_readability_buttons = {};self.q8_cause_buttons = {}
        for i,(key,label) in enumerate(Q8_READABILITY.items(),1):
            button = ttk.Radiobutton(self.q8_controls,text=label,value=key,variable=self.q8_readability_var,command=lambda k=key:self.q8_choose_readability(k))
            button.grid(row=0,column=i,sticky='ew',padx=5,pady=5);self.q8_readability_buttons[key]=button
            button.bind('<Double-Button-1>',lambda _e:'break')
            button.bind('<Double-ButtonRelease-1>',lambda _e:'break')
        for i,(key,label) in enumerate(Q8_CAUSES.items(),1):
            button=ttk.Button(self.q8_controls,text=label,command=lambda k=key:self.q8_choose_cause(k),state='disabled')
            button.grid(row=1,column=i,sticky='ew',padx=5,pady=5);self.q8_cause_buttons[key]=button
        for i in range(1,5):self.q8_controls.columnconfigure(i,weight=1)
        self.q8_save_hint=tk.StringVar()
        ttk.Label(self.q8_controls,textvariable=self.q8_save_hint,wraplength=1100).grid(row=2,column=0,columnspan=5,sticky='w',pady=(2,0))
        bar=ttk.Frame(self);bar.grid(row=4,column=0,sticky='ew',pady=6);bar.columnconfigure(0,weight=1)
        ttk.Label(bar,textvariable=self.q8_notice,wraplength=750).grid(row=0,column=0,sticky='w')
        self.q8_undo_button=ttk.Button(bar,text='Cofnij ostatnią ocenę',command=self.q8_undo);self.q8_undo_button.grid(row=0,column=1,padx=5)
        self.q8_resume_button=ttk.Button(bar,text='Wróć do oceny',command=self.q8_resume);self.q8_resume_button.grid(row=0,column=2,padx=5)
        self.q8_summary_frame=summary=ttk.Frame(self.views,padding=8);self.views.add(summary,text='Zestawienie')
        summary.columnconfigure(1,weight=1);summary.rowconfigure(2,weight=1)
        self.q8_summary_text=tk.StringVar();ttk.Label(summary,textvariable=self.q8_summary_text,font=('Segoe UI',14,'bold')).grid(row=0,column=0,columnspan=2,sticky='w',pady=5)
        ttk.Label(summary,text=f'Automatyczny wynik tekstu i FP są oddzielone od opinii operatora. To {len(self.q8_store.entries)} wybrane przykłady, nie reprezentatywny pomiar częstości przyczyn w całym EVAL396.',wraplength=1100).grid(row=1,column=0,columnspan=2,sticky='w',pady=5)
        self.q8_counts=self._tree(summary,('label','count'),('Ocena','Liczba'),height=10);self.q8_counts.master.grid(row=2,column=0,sticky='nsw',padx=(0,10))
        self.q8_counts.column('label',width=325);self.q8_counts.column('count',width=105,stretch=False)
        self.q8_examples=self._tree(summary,('case','gt','prediction','readability','cause'),('Przypadek','GT','Odczyt modelu','Czytelność','Wskazana przyczyna'),height=10);self.q8_examples.master.grid(row=2,column=1,sticky='nsew')
        self.q8_examples.column('case',width=75,stretch=False)
        self.q8_examples.column('readability',width=160,minwidth=155)
        self.q8_examples.column('cause',width=180,minwidth=180)
        self.q8_counts.bind('<<TreeviewSelect>>',lambda _:self.q8_filter_examples())
        self.q8_examples.bind('<Double-1>',lambda _:self.q8_open_example())
        ttk.Button(summary,text='Otwórz przykład',command=self.q8_open_example).grid(row=3,column=1,sticky='w',pady=8)
        self.views.bind("<<NotebookTabChanged>>",lambda _:self.q8_update_navigation(),add="+")
        self.q8_refresh_summary();self.q8_resume(case_id)

    def q8_resume(self, case_id=None, *, after_case_id=None):
        self.q8_state=self.q8_store.snapshot();answers=self.q8_state['answers']
        ids=[x['case_id'] for x in self.q8_store.entries]
        if case_id in answers:self.q8_show_case(case_id,inspect=True);return
        if after_case_id in ids:
            position=ids.index(after_case_id)+1;ids=ids[position:]+ids[:position]
        pending=[cid for cid in ids if cid not in answers]
        target=case_id if case_id in pending else pending[0] if pending else None
        if target:self.q8_show_case(target)
        else:self.q8_current=None;self.q8_refresh_summary();self.views.select(self.q8_summary_frame)

    def q8_show_case(self, case_id, *, inspect=False):
        from ..ranking.e2e_case_evidence import q8_outcome,q8_needs_cause,Q8_OUTCOMES
        self.q8_inspecting=inspect
        self.q8_current=case_id;self.q8_readability=None;self.q8_readability_var.set('');self.q8_rendered=False
        for button in [*self.q8_readability_buttons.values(),*self.q8_cause_buttons.values()]:button.configure(state='disabled')
        self.q8_controls.grid_remove() if inspect else self.q8_controls.grid()
        self.views.select(self.preview_frame);self.q8_undo_button.configure(state='normal' if self.q8_state['order'] else 'disabled')
        self.q8_update_navigation()
        row=self.q8_store.display_rows[case_id];score=row.get('scoring') or {};gt=score.get('ground_truth');prediction=row.get('prediction')
        index=next(i for i,x in enumerate(self.q8_store.entries,1) if x['case_id']==case_id)
        gt_label=row['_gt_text_source']['label']
        self.q8_text.set(f"Przypadek {index}/{len(self.q8_store.entries)}   ·   GT: {gt_label}   ·   Model: {prediction or 'brak odczytu'}")
        self.q8_outcome=q8_outcome(row);needs_cause=q8_needs_cause(row)
        for widget in [self.q8_cause_label,*self.q8_cause_buttons.values()]:widget.grid() if needs_cause else widget.grid_remove()
        self.q8_save_hint.set('Wybór przyczyny zapisuje ocenę i otwiera następny przypadek.' if needs_cause else
                             'Jeden wybór czytelności zapisuje ocenę. Przyczyna nie dotyczy poprawnego odczytu.' if self.q8_outcome=='CORRECT' else
                             'Tekst pozostaje N/A. Jeden wybór zapisuje wyłącznie ocenę czytelności; kwalifikacja GT nie zmienia się.')
        self.q8_save_hint.set('Oceń fotografię po lewej, nie jakość powiększenia po prawej. '+self.q8_save_hint.get())
        edit=score.get('edit_distance');auto=Q8_OUTCOMES[self.q8_outcome]
        self.q8_detail.set(row['pair'].replace('__',' + ')+'   ·   Automatycznie: '+auto+'   ·   Błędy znakowe: '+(str(edit) if edit is not None else 'N/A'))
        self.preview_note.set('Odczyt fotografii i wycinka…');self.q8_notice.set(f"Oceniono {len(self.q8_state['answers'])}/{len(self.q8_store.entries)}")
        self.scene_canvas.clear_image();self.crop_canvas.clear_image();self.update_idletasks()
        self.q8_render_current()

    def q8_render_current(self, *, preserve_view=False):
        if not self.q8_current:return
        row=self.q8_store.display_rows[self.q8_current];inspect=self.q8_inspecting;self.q8_rendered=False
        try:
            for canvas in (self.scene_canvas,self.crop_canvas):
                canvas.show_info=self.q8_overlay_details.get()
                if not canvas.show_info:canvas.delete('info')
            from ..ranking.e2e_case_images import render_case
            photo,crop,note,proof=render_case(self.campaign,row,getattr(self.winfo_toplevel(),'verified_report',None),simple=True,details=self.q8_overlay_details.get())
            self.q8_image_proof=proof
            (self.scene_canvas.set_image_preserve_view if preserve_view else self.scene_canvas.set_image_fit_to_view)(photo)
            if crop is not None:(self.crop_canvas.set_image_preserve_view if preserve_view and self.crop_canvas.original_image is not None else self.crop_canvas.set_image_fit_to_view)(crop)
            else:self.crop_canvas.create_text(20,30,anchor='nw',text='Brak zapisanego wycinka tablicy.',fill='white',width=450)
            self.preview_note.set(note+'   ·   '+proof.get('geometry',{}).get('legend','Turkus — GT; pomarańczowy — model MT.'))
            self.q8_rendered=True
            if not inspect:
                for button in self.q8_readability_buttons.values():button.configure(state='normal')
            else:
                from ..ranking.e2e_case_evidence import Q8_READABILITY,q8_cause_label
                answer=self.q8_state['answers'][self.q8_current];self.q8_notice.set(Q8_READABILITY[answer['readability']]+' · '+q8_cause_label(row,answer))
        except Exception as exc:
            for button in [*self.q8_readability_buttons.values(),*self.q8_cause_buttons.values()]:button.configure(state='disabled')
            self.scene_canvas.clear_image();self.crop_canvas.clear_image()
            self.preview_note.set('Nie można wyświetlić przypadku. Ocena nie zostanie zapisana. '+str(exc))
            self.scene_canvas.create_text(20,30,anchor='nw',text=self.preview_note.get(),fill='white',width=550)

    def q8_choose_readability(self, choice):
        from ..ranking.e2e_case_evidence import Q8_READABILITY,q8_needs_cause
        if not self.q8_rendered or not self.q8_current or self.q8_current in self.q8_state['answers'] or choice not in Q8_READABILITY:return
        self.q8_readability=choice;self.q8_readability_var.set(choice)
        if not q8_needs_cause(self.q8_store.display_rows[self.q8_current]):self.q8_commit();return
        for button in self.q8_cause_buttons.values():button.configure(state='normal')

    def q8_choose_cause(self, choice):
        from ..ranking.e2e_case_evidence import q8_needs_cause
        if not self.q8_current or not q8_needs_cause(self.q8_store.display_rows[self.q8_current]):return
        self.q8_commit(choice)

    def q8_commit(self, choice=None):
        if not self.q8_rendered or not self.q8_current or self.q8_readability is None:return
        try:
            self.q8_state=self.q8_store.rate(self.q8_current,self.q8_readability,choice,revision=self.q8_state['revision'])
        except Exception as exc:self.q8_notice.set('Nie zapisano oceny: '+str(exc));return
        completed=self.q8_current;self.q8_readability=None;self.q8_refresh_summary();self.q8_resume(after_case_id=completed)

    def q8_undo(self):
        try:
            case_id=self.q8_store.undo(revision=self.q8_state['revision']);self.q8_state=self.q8_store.snapshot()
        except Exception as exc:self.q8_notice.set('Nie cofnięto oceny: '+str(exc));return
        self.q8_refresh_summary()
        if case_id:self.q8_show_case(case_id)

    def q8_refresh_summary(self):
        from ..ranking.e2e_case_evidence import Q8_READABILITY,Q8_CAUSES,Q8_OUTCOMES
        summary=self.q8_store.summary();self.q8_summary_text.set(f"Oceniono {summary['rated']}/{summary['total']} przypadków")
        self.q8_undo_button.configure(state='normal' if summary['rated'] else 'disabled')
        self.q8_summary_groups={'all':list(summary['answers'])};self.q8_counts.delete(*self.q8_counts.get_children())
        self.q8_counts.insert('','end',iid='all',values=('Wszystkie oceny',summary['rated']))
        for key,label in Q8_OUTCOMES.items():
            iid='outcomes:'+key;self.q8_summary_groups[iid]=summary['outcomes'][key]
            denominator=summary['text_denominator'] if key in {'CORRECT','ERROR'} else summary['total']
            count=str(len(summary['outcomes'][key]))+'/'+str(denominator) if denominator else 'N/A — brak GT'
            self.q8_counts.insert('','end',iid=iid,values=('Automat: '+label,count))
        for category,labels,prefix in [('readability',Q8_READABILITY,'Czytelność: '),('causes',Q8_CAUSES,'Przyczyna: ')]:
            for key,label in labels.items():
                iid=category+':'+key;self.q8_summary_groups[iid]=summary[category][key]
                denominator=summary['rated'] if category=='readability' else summary['cause_denominator']
                count=str(len(summary[category][key]))+'/'+str(denominator) if denominator else '0 — brak ocen'
                self.q8_counts.insert('','end',iid=iid,values=(prefix+label,count))
        self.q8_counts.selection_set('all');self.q8_filter_examples()
        self.q8_update_navigation()
        self.q8_notice.set(f"Zapisano {summary['rated']}/{summary['total']} ocen")

    def q8_update_navigation(self):
        if not self.alive:return
        summary_visible=self.views.select()==str(self.q8_summary_frame)
        pending=len(self.q8_state['answers'])<len(self.q8_store.entries)
        if (summary_visible and pending) or self.q8_inspecting:
            self.q8_resume_button.configure(text='Wróć do oceny' if pending else 'Wróć do zestawienia',command=self.q8_resume)
            self.q8_resume_button.grid()
        else:self.q8_resume_button.grid_remove()

    def q8_filter_examples(self):
        from ..ranking.e2e_case_evidence import Q8_READABILITY,q8_cause_label
        self.q8_examples.delete(*self.q8_examples.get_children());selection=self.q8_counts.selection()
        if not selection:return
        answers=self.q8_store.snapshot()['answers']
        for cid in self.q8_summary_groups.get(selection[0],[]):
            row=self.q8_store.rows[cid];answer=answers.get(cid)
            self.q8_examples.insert('','end',iid=cid,values=(cid,(row.get('scoring') or {}).get('ground_truth') or 'N/A',row.get('prediction') or 'brak odczytu',Q8_READABILITY[answer['readability']] if answer else 'Nie oceniono',q8_cause_label(row,answer) if answer else 'Nie oceniono'))

    def q8_open_example(self):
        selection=self.q8_examples.selection()
        if selection:self.q8_state=self.q8_store.snapshot();self.q8_show_case(selection[0],inspect=selection[0] in self.q8_state['answers'])

    def poll(self):
        if not self.alive:
            return
        try:
            while True:
                kind, epoch, value = self.messages.get_nowait()
                if kind=='progress':
                    if epoch==self.epoch and self.busy:
                        self._show_progress(value)
                    continue
                self.busy = self.running = False
                self.progress.stop()
                self.progress.configure(mode='determinate', maximum=1, value=0)
                if epoch != self.epoch:
                    self.update_controls()
                    continue
                if kind=='prepared':
                    self.prepared, self.approval = value, None
                    self.acknowledged.set(False)
                    self.signature_frame.grid()
                    self.show_protocol()
                    self.views.select(1)
                    self.status.set('PASS preflight — zapoznaj się z protokołem i podpisz wybrane pary. Pomiar NOT_RUN.')
                    self.progress.configure(value=1)
                elif kind=='approved':
                    self.approval=value['approval']
                    self.show_protocol()
                    self.status.set('PROTOKÓŁ PODPISANY — pomiar NOT_RUN. Uruchomienie F3-C wymaga osobnej dyspozycji operatora.')
                elif kind in {'loaded','run'}:
                    self.campaign=value
                    self.prepared, self.approval=value['prepared'],value['approval']
                    self.show_protocol()
                    self.refresh_results()
                    self.views.select(0)
                    completed, total = value['completed_scenes'], value['total_scenes']
                    unfinished = value['status'] != 'COMPLETE' and total > 0 and completed >= total
                    self.progress.configure(maximum=max(1, total), value=0 if unfinished else completed)
                    message = f"{value['status']} — {completed}/{total} scen-par • {value['protocol']['evidence_kind']}"
                    if unfinished:
                        message += ' • Predykcje zapisane, ocena nieukończona.'
                    self.status.set(message)
                elif kind=='history':
                    self.history=value
                    self.history_tree.delete(*self.history_tree.get_children())
                    for i,row in enumerate(value):
                        self.history_tree.insert('','end',iid=str(i),values=(row['created_at'],row['status'],row['pairs'],row['run_dir']))
                    self.status.set(f'Historia E2E: {len(value)} zapisów. Otwarcie rekordu sprawdzi jego integralność.')
                elif kind in {'exported','case_exported'}:
                    self.status.set('Raport E2E zapisany: '+str(value))
                elif kind=='error':
                    self.prepared = self.approval = self.campaign = None
                    self.signature_frame.grid_remove()
                    self.clear_protocol()
                    self.refresh_results()
                    blocked = value[0] in {'PermissionError', 'FileNotFoundError'} or value[2] in {'prepared', 'approved'}
                    self.status.set('BLOCKED — '+value[0]+': '+value[1]+' • Start jest zablokowany; błąd źródeł nie jest NO_READ.' if blocked else 'BŁĄD / PARTIAL — '+value[1]+' • Zapisany przebieg można odszukać w historii.')
                self.update_controls()
        except queue.Empty:
            pass
        self.poll_job=self.after(80,self.poll)

    def destroyed(self,event):
        if event.widget is self:
            self.alive=False
            self.cancelled.set()
            for variable, trace in self.variable_traces:
                variable.trace_remove('write', trace)
            self.variable_traces.clear()
            if self.poll_job:
                self.after_cancel(self.poll_job)


def install_e2e_panel(dialog, notebook, selection_dir):
    if dialog.winfo_exists():
        panel = E2EMeasurementPanel(notebook, selection_dir)
        notebook.add(panel, text="E2E — pełna scena → tekst")
        dialog.e2e_panel = panel
