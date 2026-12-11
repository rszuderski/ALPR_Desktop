"""Category-based, transactional editor for synthetic-series deviations."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import queue
import random
import threading
import tkinter as tk
from tkinter import font as tkfont, ttk

from ..training.augmentation_ranges import (
    GROUP_LABELS, SPECS, RangeDraft, legacy_amount, range_bounds, unavailable_reason, public_specs, PROFILE_DESCRIPTIONS,
)
from ..training.dataset_augmentation import preview_augmentation_image
from .app_window_recovery import configure_minimizable_modal


def _fmt(value, spec):
    digits = 0 if spec.integer else 3 if spec.step < .01 else 2
    return f"{value:.{digits}f}".replace(".", ",") + spec.unit


class RandomnessModal:
    def __init__(self, owner, *, show=True):
        self.owner = owner
        self.base = owner._profile_from_vars().normalized()
        self.source_size=None
        source=getattr(owner,'_current_sample',None)
        if source:
            from PIL import Image
            try:
                with Image.open(source) as image:self.source_size=image.size
            except OSError:pass
        self.draft = RangeDraft(self.base,self.source_size)
        self.specs=public_specs(self.base.task_target,self.source_size)
        self._entry_base=self.base
        self._saved_manual=self.base.manual_randomness
        self._preview_payloads=[]
        self.closed = False
        self.rows = {}
        self._images = []
        self._preview_sources = []
        self._preview_render_keys = []
        self._resize_after = None
        self._sash_after = None
        self._preview_expanded = False
        self._saved_sash = None
        self._preview_after = None
        self._poll_after = None
        self._busy = False
        self._pending = None
        self._revision = 0
        self._cancel_event = threading.Event()
        self._results = queue.Queue()
        self._seed_rng = random.Random(self.base.seed)
        self.preview_seeds = tuple(self._seed_rng.randint(1, 2_147_483_647) for _ in range(3))
        self._previous_grab = owner.window.grab_current()
        self.window = tk.Toplevel(owner.window)
        self.window.withdraw()
        self.window.title("Odchyłki serii syntetyków")
        self.window.resizable(True, True)
        configure_minimizable_modal(self.window)
        sw, sh = self.window.winfo_screenwidth(), self.window.winfo_screenheight()
        width, height = min(1200, sw - 60), min(900, sh - 80)
        self.window.geometry(f"{width}x{height}+{max(0, (sw-width)//2)}+{max(0, (sh-height)//2)}")
        self.window.minsize(min(740, width), min(560, height))
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", self._on_escape, add="+")
        self.window.bind("<MouseWheel>", self._wheel, add="+")
        self.window.bind("<Button-4>", self._wheel, add="+")
        self.window.bind("<Button-5>", self._wheel, add="+")
        self.window.bind("<Destroy>", self._destroyed, add="+")
        self._title_font = tkfont.nametofont("TkDefaultFont").copy()
        self._title_font.configure(size=self._title_font.cget("size") + 3, weight="bold")
        self._bold_font = tkfont.nametofont("TkDefaultFont").copy()
        self._bold_font.configure(weight="bold")

        shell = ttk.Frame(self.window, padding=14)
        shell.grid(sticky="nsew")
        self.window.rowconfigure(0, weight=1)
        self.window.columnconfigure(0, weight=1)
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(2, weight=1)
        header = ttk.Frame(shell)
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Odchyłki serii", font=self._title_font).pack(side="left")
        context = "MT · pełna scena" if self.base.task_target == "plate" else "MZ · wycinek tablicy"
        ttk.Label(header, text=context).pack(side="right")
        from ..training.dataset_augmentation import AUGMENTATION_RANDOMNESS_LABELS
        self._mode_labels=AUGMENTATION_RANDOMNESS_LABELS
        self.mode_var=tk.StringVar(self.window,self._mode_labels[self.base.randomness_mode])
        mode_choice=ttk.Combobox(header,textvariable=self.mode_var,values=list(self._mode_labels.values()),state='readonly',width=19)
        mode_choice.pack(side='left',padx=12)
        mode_choice.bind('<<ComboboxSelected>>',self._change_profile)
        intro=PROFILE_DESCRIPTIONS[self.base.randomness_mode]+' Nawiasy: liczba losowanych pól.'
        self.intro = ttk.Label(shell, text=intro, wraplength=950, justify="left")
        self.intro.grid(row=1, column=0, sticky="ew", pady=(6, 12))
        shell.bind("<Configure>", lambda event: self.intro.configure(wraplength=max(300, event.width-28)), add="+")

        self.preview_split = ttk.Panedwindow(shell, orient="vertical")
        self.preview_split.grid(row=2, column=0, sticky="nsew")
        body = self.settings_frame = ttk.Frame(self.preview_split)
        self.preview_split.add(body, weight=2)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        style = ttk.Style(self.window)
        background = style.lookup("TFrame", "background") or self.window.cget("background")
        foreground = style.lookup("TLabel", "foreground") or "#202020"
        self.nav = tk.Listbox(body, width=24, exportselection=False, activestyle="none",
                              borderwidth=0, highlightthickness=0, background=background,
                              foreground=foreground, font="TkDefaultFont")
        self.nav.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        self.groups = [group for group in GROUP_LABELS if any(s.group == group and self.base.task_target in s.targets for s in self.specs)]
        self.nav.bind("<<ListboxSelect>>", self._select_group)
        editor = ttk.Frame(body)
        editor.grid(row=0, column=1, sticky="nsew")
        editor.columnconfigure(0, weight=1)
        editor.rowconfigure(1, weight=1, minsize=110)
        controls = ttk.Frame(editor)
        controls.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.group_title = ttk.Label(controls, font=self._bold_font)
        self.group_title.pack(side="left")
        self.advanced = tk.BooleanVar(self.window, value=False)
        ttk.Checkbutton(controls, text="Zaawansowane", variable=self.advanced, command=self._toggle_advanced).pack(side="right")
        self.canvas = tk.Canvas(editor, background=background, highlightthickness=0, width=300, height=160)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(editor, orient="vertical", command=self.canvas.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.fields = ttk.Frame(self.canvas)
        self._body_item = self.canvas.create_window(0, 0, window=self.fields, anchor="nw")
        self.fields.columnconfigure(0, weight=1)
        self.fields.bind("<Configure>", lambda event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", self._resize_fields)
        actions = ttk.Frame(editor)
        actions.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        ttk.Button(actions, text="Stałe w tej grupie", command=lambda: self._set_group(False)).pack(side="left")
        ttk.Button(actions, text="Losuj dostępne", command=lambda: self._set_group(True)).pack(side="left", padx=(6, 0))

        preview = ttk.Frame(self.preview_split, padding=(0, 8, 0, 0))
        self.preview_split.add(preview, weight=3)
        preview.columnconfigure(0, weight=1)
        preview.rowconfigure(2, weight=1)
        top = ttk.Frame(preview)
        top.grid(row=0, column=0, sticky="ew")
        ttk.Label(top, text="Podgląd próbek", font=self._bold_font).pack(side="left", padx=(0, 10))
        self._preview_titles = ("Baza", "Próbka 1", "Próbka 2", "Próbka 3")
        self.preview_view = tk.StringVar(self.window, value="Próbka 1")
        view_selector = ttk.Combobox(top, textvariable=self.preview_view, state="readonly", width=19,
                                    values=(*self._preview_titles, "Porównanie 2×2"))
        view_selector.pack(side="left")
        view_selector.bind("<<ComboboxSelected>>", lambda event: self._layout_preview_cells())
        ttk.Button(top, text="Losuj inne próbki", command=self.reroll).pack(side="right")
        self.expand_preview_button = ttk.Button(top, text="Powiększ podgląd", command=self._toggle_preview_expansion)
        self.expand_preview_button.pack(side="right", padx=(6, 8))
        status_host=ttk.Frame(preview,height=tkfont.nametofont('TkDefaultFont').metrics('linespace')*3)
        status_host.grid(row=1,column=0,sticky='ew',pady=(2,5));status_host.grid_propagate(False)
        self.preview_status = ttk.Label(status_host,text='',wraplength=920)
        self.preview_status.grid(row=0,column=0,sticky='ew')
        status_host.columnconfigure(0,weight=1)
        self.recovery_bar=ttk.Frame(status_host)
        self.recovery_bar.grid(row=1,column=0,sticky='w')
        self.fit_button=ttk.Button(self.recovery_bar,text='Dopasuj obszar',command=lambda:self._recover_area('fit'))
        self.auto_button=ttk.Button(self.recovery_bar,text='Użyj obszaru automatycznego',command=lambda:self._recover_area('auto'))
        self.preview_area = ttk.Frame(preview, height=300)
        self.preview_area.grid(row=2, column=0, sticky="nsew")
        self.preview_area.grid_propagate(False)
        self.preview_area.bind("<Configure>", self._preview_resized)
        self.preview_labels = []
        self.preview_values = []
        self.preview_cells = []
        for i, title in enumerate(self._preview_titles):
            cell = ttk.Frame(self.preview_area, padding=(4, 2))
            cell.columnconfigure(0, weight=1)
            cell.rowconfigure(1, weight=1)
            ttk.Label(cell, text=title, font=self._bold_font).grid(row=0, column=0, sticky="w")
            label = ttk.Label(cell, text="Brak obrazu", anchor="center")
            label.grid(row=1, column=0, sticky="nsew")
            label.bind("<Configure>", self._preview_resized)
            label.bind("<Double-Button-1>", lambda event, index=i: self._focus_preview(index))
            value = ttk.Label(cell, text="", anchor="w", wraplength=180)
            value.grid(row=2, column=0, sticky="ew")
            self.preview_cells.append(cell)
            self.preview_labels.append(label)
            self.preview_values.append(value)
        self._preview_profiles = []
        self._selected_field = None

        footer = ttk.Frame(shell)
        footer.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        footer.columnconfigure(0, weight=1)
        self.status = ttk.Label(footer, text="Zmiany są zapisywane dopiero po zastosowaniu.", wraplength=500)
        self.status.grid(row=0, column=0, sticky="w", padx=(0, 12))
        ttk.Button(footer, text="Anuluj", command=self.close).grid(row=0, column=1, padx=(0, 8))
        self.apply_button = ttk.Button(footer, text="Zastosuj odchyłki", command=self.apply)
        self.apply_button.grid(row=0, column=2)
        from ..training.resource_monitor import desktop_resource_sampler,format_desktop_resources
        self.resource_status=ttk.Label(footer,font=('Segoe UI',8))
        self.resource_status.grid(row=1,column=0,columnspan=3,sticky='w',pady=(4,0))
        self._resources=desktop_resource_sampler(self.window)
        self._resources.subscribe(self.resource_status,lambda snapshot:self.resource_status.configure(text=format_desktop_resources(snapshot,compact=True)))
        self.active_group = "weather" if "weather" in self.groups else self.groups[0]
        self._update_nav()
        self._render_group()
        self._layout_preview_cells()
        self._sash_after = self.window.after_idle(self._place_initial_sash)
        owner._manual_randomness_dialog = self
        if show:
            self.window.deiconify()
            self.window.update_idletasks()
            self.window.grab_set()
            self.window.focus_set()
        self._schedule_preview()

    def focus(self):
        self.window.deiconify()
        self.window.lift()
        self.window.grab_set()
        self.window.focus_set()

    def _place_initial_sash(self):
        self._sash_after = None
        if not self.closed and not self._preview_expanded and self.preview_split.winfo_height() > 200:
            self.preview_split.sashpos(0, min(230, max(150, int(self.preview_split.winfo_height() * .30))))

    def _layout_preview_cells(self):
        comparison = self.preview_view.get() == "Porównanie 2×2"
        selected = self._preview_titles.index(self.preview_view.get()) if not comparison else None
        for index in (0, 1):
            weight = 1 if comparison or index == 0 else 0
            self.preview_area.columnconfigure(index, weight=weight, uniform="samples" if comparison else "")
            self.preview_area.rowconfigure(index, weight=weight, uniform="samples" if comparison else "")
        for i, cell in enumerate(self.preview_cells):
            cell.grid_forget()
            if comparison:
                cell.grid(row=i//2, column=i%2, sticky="nsew")
            elif i == selected:
                cell.grid(row=0, column=0, sticky="nsew")
        self._preview_resized()
        self._show_recovery()

    def _toggle_preview_expansion(self):
        if self._preview_expanded:
            self.preview_split.insert(0, self.settings_frame, weight=2)
            self._preview_expanded = False
            self.expand_preview_button.configure(text="Powiększ podgląd")
            self.window.update_idletasks()
            if self._saved_sash is not None:
                self.preview_split.sashpos(0, self._saved_sash)
        else:
            if not self._commit_entries():
                return
            self._saved_sash = self.preview_split.sashpos(0)
            self.preview_split.forget(self.settings_frame)
            self._preview_expanded = True
            self.expand_preview_button.configure(text="Pokaż ustawienia")
        self._preview_resized()

    def _focus_preview(self, index):
        self.preview_view.set(self._preview_titles[index])
        self._layout_preview_cells()
        if not self._preview_expanded:
            self._toggle_preview_expansion()

    def _on_escape(self, event=None):
        if self._preview_expanded:
            self._toggle_preview_expansion()
        else:
            self.close()
        return "break"

    def _preview_resized(self, event=None):
        if self.closed:
            return
        if self._resize_after:
            self.window.after_cancel(self._resize_after)
        self._resize_after = self.window.after(60, self._redraw_preview_images)

    def _update_nav(self):
        actual_mode=self.draft.render_profile().randomness_mode
        self.mode_var.set(self._mode_labels[actual_mode])
        self.intro.configure(text=PROFILE_DESCRIPTIONS[actual_mode]+' Nawiasy: liczba losowanych pól.')
        self.nav.delete(0, "end")
        for group in self.groups:
            specs = [s for s in self.specs if s.group == group and self.base.task_target in s.targets]
            count = sum(self.draft.is_sampled(s) for s in specs)
            self.nav.insert("end", f"{GROUP_LABELS[group]} ({count})")
        index = self.groups.index(self.active_group)
        self.nav.selection_set(index)
        self.nav.activate(index)

    def _select_group(self, event=None):
        selection = self.nav.curselection()
        if not selection:
            return
        group = self.groups[selection[0]]
        if group == self.active_group:
            return
        if not self._commit_entries():
            self._update_nav()
            return
        self.active_group = group
        self._render_group()

    def _toggle_advanced(self):
        if self._commit_entries():
            self._render_group()
        else:
            self.advanced.set(not self.advanced.get())

    def _resize_fields(self, event):
        self.canvas.itemconfigure(self._body_item, width=max(1, event.width))
        for row in self.rows.values():
            row["summary"].configure(wraplength=max(150, event.width - 25))

    def _render_group(self):
        for widget in self.fields.winfo_children():
            widget.destroy()
        self.rows = {}
        self.group_title.configure(text=GROUP_LABELS[self.active_group])
        specs = [s for s in self.specs if s.group == self.active_group and self.base.task_target in s.targets]
        # Configured advanced fields remain visible, even before expanding the rest.
        specs = [s for s in specs if not s.advanced or self.advanced.get() or self.draft.state(s)[0] != "fixed"]
        for index, spec in enumerate(specs):
            frame = ttk.Frame(self.fields, padding=(0, 9, 10, 9))
            frame.grid(row=index*2, column=0, sticky="ew")
            frame.columnconfigure(0, weight=1)
            heading = ttk.Frame(frame)
            heading.grid(row=0, column=0, sticky="ew")
            heading.columnconfigure(0, weight=1)
            base_text=" – ".join(_fmt(float(getattr(self.base,key)),spec) for key in spec.fields) if spec.kind=='number' else ''
            ttk.Label(heading,text=spec.label+(f' · baza {base_text}' if base_text else ''),font=self._bold_font).grid(row=0,column=0,sticky='w')
            if spec.kind!='number':
                self._render_typed_row(spec,frame,heading)
                ttk.Separator(self.fields).grid(row=index*2+1,column=0,sticky='ew')
                continue
            mode, delta = self.draft.state(spec)
            enabled = tk.BooleanVar(self.window, value=mode != "fixed")
            toggle = ttk.Checkbutton(heading, text="Losuj", variable=enabled, command=lambda s=spec: self._toggle(s))
            toggle.grid(row=0, column=2, sticky="e")
            control = ttk.Frame(frame)
            control.grid(row=1, column=0, sticky="ew",pady=(4,0))
            control.columnconfigure(3, weight=1)
            amount = tk.DoubleVar(self.window, value=delta)
            text = tk.StringVar(self.window, value=f"{delta:.3f}".rstrip("0").rstrip(".").replace(".", ","))
            ceiling = 180 if spec.angle else spec.maximum-spec.minimum
            scale = ttk.Scale(control, length=230, from_=0, to=ceiling, variable=amount, command=lambda value, s=spec: self._slide(s, value))
            scale.grid(row=0, column=0, sticky="ew", padx=(0, 10))
            ttk.Label(control, text="±").grid(row=0, column=1, padx=(0, 5))
            entry = ttk.Entry(control, textvariable=text, width=9)
            entry.grid(row=0, column=2)
            if spec.unit:
                ttk.Label(control, text=spec.unit).grid(row=0, column=3, padx=(4, 0))
            summary = ttk.Label(frame, justify="left", wraplength=max(200, self.canvas.winfo_width()-25))
            summary.grid(row=3, column=0, sticky="ew", pady=(4, 0))
            legacy_button = ttk.Button(heading, text="Własny zakres", command=lambda s=spec: self._use_range(s))
            legacy_button.grid(row=0, column=1, padx=(8, 10))
            self.rows[spec.key] = dict(spec=spec, enabled=enabled, amount=amount, text=text, toggle=toggle,
                                       scale=scale, entry=entry, summary=summary, legacy_button=legacy_button,
                                       dirty=False, updating=False)
            text.trace_add("write", lambda *args, s=spec: self._typed(s))
            entry.bind("<Return>", lambda event, s=spec: self._commit_row(s))
            entry.bind("<FocusOut>", lambda event, s=spec: self._commit_row(s))
            if spec.activation:
                self._add_probability(spec,frame,2)
            self._refresh_row(spec)
            ttk.Separator(self.fields).grid(row=index*2+1, column=0, sticky="ew")
        self.canvas.yview_moveto(0)
        if self._selected_field not in {s.key for s in specs}:
            self._selected_field = specs[0].key if specs else None
        self._show_sample_values()

    def _typed(self, spec):
        row = self.rows.get(spec.key)
        if row and not row["updating"]:
            row["dirty"] = True

    def _refresh_row(self, spec):
        row = self.rows[spec.key]
        mode, delta = self.draft.state(spec)
        reason = spec.fixed_reason
        row["updating"] = True
        row["enabled"].set(mode != "fixed")
        row["amount"].set(delta)
        row["text"].set(f"{delta:.3f}".rstrip("0").rstrip(".").replace(".", ",") or "0")
        row["updating"] = False
        row["dirty"] = False
        row["toggle"].configure(state="disabled" if reason else "normal")
        state = "normal" if mode == "range" and not reason else "disabled"
        row["entry"].configure(state=state)
        row["scale"].configure(state=state)
        row["legacy_button"].grid() if mode == "legacy" and not reason else row["legacy_button"].grid_remove()
        description=self.draft.summary(spec)
        row["summary"].configure(text=description)

    def _toggle(self, spec):
        row = self.rows[spec.key]
        enabled = True if self.draft.state(spec)[0]=="legacy" else row["enabled"].get()
        delta = self.draft.state(spec)[1] or self.draft.default_delta(spec)
        self._set(spec, enabled, delta)

    def _use_range(self, spec):
        self._set(spec, True, self.draft.default_delta(spec))

    def _slide(self, spec, value):
        row = self.rows.get(spec.key)
        if row is None or row["updating"]:
            return
        step = spec.step
        self._set(spec, True, round(round(float(value)/step)*step, 6))

    def _set(self, spec, enabled, delta):
        try:
            self.draft.set(spec, enabled, delta)
        except (TypeError, ValueError) as exc:
            self.status.configure(text=f"{spec.label}: {exc}")
            return False
        self._selected_field = spec.key
        self._refresh_row(spec)
        self._update_nav()
        self.status.configure(text="Niezapisane zmiany · 0 oznacza stałą wartość.")
        self._schedule_preview()
        return True

    def _commit_row(self, spec):
        row = self.rows.get(spec.key)
        if row is None or not row["dirty"] or self.closed:
            return True
        return self._set(spec, row["enabled"].get(), row["text"].get())

    def _commit_entries(self):
        for row in list(self.rows.values()):
            if not self._commit_row(row['spec']):return False
            probability=row.get('probability_entry')
            if probability:
                try:
                    value=float(probability[0].get().replace(',','.'))
                    if not 0<=value<=100:raise ValueError()
                except ValueError:self.status.configure(text='Prawdopodobieństwo musi należeć do 0–100%.');return False
                spec=row['spec'];expected=self.draft.overrides.get(spec.key,{}).get('probability',100 if spec.kind!='bool' or bool(getattr(self.base,spec.key)) else 0)
                if value!=expected:self.draft.set_probability(spec,value)
            if row.get('enum_vars') and not any(v.get() for v in row['enum_vars'].values()):
                self.status.configure(text='Wskaż co najmniej jeden wariant.');return False
        return True

    def _set_group(self, enabled):
        if not self._commit_entries():
            return
        for spec in self.specs:
            if spec.group == self.active_group and not spec.fixed_reason:
                if spec.kind=='number':self.draft.set(spec,enabled,self.draft.state(spec)[1] or self.draft.default_delta(spec))
                elif spec.kind=='bool':self.draft.set_probability(spec,50 if enabled else (100 if getattr(self.base,spec.key) else 0))
                elif spec.kind=='enum':self.draft.set_choices(spec,spec.choices if enabled else [getattr(self.base,spec.key)])
        self._update_nav()
        self._render_group()
        self.status.configure(text="Niezapisane zmiany w wybranej grupie.")
        self._schedule_preview()

    def _wheel(self, event):
        if self._preview_expanded:
            return "break"
        if event.widget is not self.nav:
            delta = getattr(event, "delta", 0)
            direction = -1 if delta > 0 or getattr(event, "num", None) == 4 else 1
            self.canvas.yview_scroll(direction * max(1, abs(int(delta))//120), "units")
        return "break"

    def _schedule_preview(self):
        if self.closed:
            return
        self._revision += 1
        self._cancel_event.set()
        self._pending = None
        if self._preview_after:
            self.window.after_cancel(self._preview_after)
        self._preview_after = self.window.after(300, self._request_preview)

    def reroll(self):
        if not self._commit_entries():
            return
        self.preview_seeds = tuple(self._seed_rng.randint(1, 2_147_483_647) for _ in range(3))
        self._schedule_preview()

    def _request_preview(self):
        self._preview_after = None
        if self.closed:
            return
        sample = getattr(self.owner, "_current_sample", None)
        if not sample or not Path(sample).is_file():
            self.preview_status.configure(text="Wybierz obraz w podglądzie efektów, aby zobaczyć warianty serii.")
            return
        profile = self.draft.render_profile()
        self._pending = (self._revision, Path(sample), profile, self.preview_seeds)
        self.preview_status.configure(text="Przeliczam warianty…")
        self._start_preview()

    def _start_preview(self):
        if self._busy or self._pending is None or self.closed:
            return
        if self._pending[0] != self._revision:
            self._pending = None
            return
        revision, path, profile, seeds = self._pending
        self._pending = None
        self._busy = True
        cancelled = self._cancel_event = threading.Event()
        results_queue = self._results

        def worker():
            results, error = [], ""
            try:
                jobs = [(replace(profile, randomness_mode="fixed"), seeds[0])] + [(profile, seed) for seed in seeds]
                for job_profile, seed in jobs:
                    if cancelled.is_set():
                        break
                    ok, message, payload = preview_augmentation_image(path, job_profile, sample_seed=seed, max_pixels=650_000)
                    results.append({key:value for key,value in dict(payload,ok=ok,message=message,seed=seed).items()
                        if key in {'augmented_rgb','original_rgb','sample_profile','full_output_size','full_raster_size','geometry_failure','ok','message','seed','source','sampling'}})
            except Exception as exc:
                error = str(exc)
            results_queue.put((revision, results, error))

        threading.Thread(target=worker, name="z4-deviation-preview", daemon=True).start()
        self._poll_after = self.window.after(60, self._poll_preview)

    def _poll_preview(self):
        self._poll_after = None
        if self.closed:
            return
        try:
            revision, results, error = self._results.get_nowait()
        except queue.Empty:
            self._poll_after = self.window.after(60, self._poll_preview)
            return
        self._busy = False
        if revision == self._revision:
            if error:
                self._display_previews([dict(ok=False,message=error)]*4)
            elif len(results) == 4:
                try:
                    self._display_previews(results)
                except Exception as exc:
                    self.preview_status.configure(text=f"Nie udało się wyświetlić podglądu: {exc}")
        self._start_preview()

    def _display_previews(self, results):
        from PIL import Image
        self._preview_payloads=results
        self._preview_sources = [Image.fromarray(payload['augmented_rgb']) if payload.get('ok',True) and payload.get('augmented_rgb') is not None else None for payload in results]
        self._preview_render_keys = [None] * len(results)
        self._preview_profiles = [payload.get("sample_profile",{}) for payload in results]
        count=sum(source is not None for source in self._preview_sources)
        self.preview_status.configure(text=f"{Path(getattr(self.owner,'_current_sample','') or '').name} · gotowe {count}/4. Ziarna podglądu nie zmieniają ziarna serii.")
        self._show_recovery()
        self._show_sample_values()
        self._redraw_preview_images()

    def _redraw_preview_images(self):
        if self._resize_after:
            self.window.after_cancel(self._resize_after)
        self._resize_after = None
        if self.closed or not self._preview_sources:
            return
        from PIL import Image, ImageTk
        if len(self._images) != len(self._preview_sources):
            self._images = [None] * len(self._preview_sources)
        comparison = self.preview_view.get() == "Porównanie 2×2"
        fallback_width = max(200, (self.window.winfo_width()-64)//(2 if comparison else 1))
        for index, (label, value, source) in enumerate(zip(self.preview_labels, self.preview_values, self._preview_sources)):
            if source is None:
                label.configure(image='',text='Wariant odrzucony.\n'+self._preview_payloads[index].get('message','Brak obrazu.'),wraplength=max(180,label.winfo_width()-12))
                self._images[index]=None
                continue
            width = label.winfo_width() if label.winfo_width() > 8 else fallback_width
            height = label.winfo_height() if label.winfo_height() > 8 else 240
            scale = min(max(1, width-8)/source.width, max(1, height-8)/source.height)
            size = (max(1, int(source.width*scale)), max(1, int(source.height*scale)))
            if self._preview_render_keys[index] == size:
                continue
            photo = ImageTk.PhotoImage(source.resize(size, Image.Resampling.LANCZOS), master=self.window)
            self._images[index] = photo
            self._preview_render_keys[index] = size
            label.configure(image=photo, text="")
            value.configure(wraplength=max(150, width-8))
        self.preview_status.configure(wraplength=max(300, self.preview_area.winfo_width()-8))

    def _show_sample_values(self):
        from ..training.augmentation_ranges import SPEC_BY_KEY
        spec = SPEC_BY_KEY.get(self._selected_field)
        if not spec:
            return
        for index,(label,profile) in enumerate(zip(self.preview_values,self._preview_profiles)):
            payload=self._preview_payloads[index]
            values=' / '.join('brak danych' if field not in profile else str(profile[field]) if spec.kind!='number' else f"{float(profile[field]):.3g}" for field in spec.fields)
            trace=payload.get('sampling',{}).get('fields',{}).get(spec.key,{})
            drawn=trace.get('sampled',{});effective=trace.get('effective',{})
            if drawn and effective and drawn!=effective:
                def display(items):return ' / '.join(f'{v:.3g}' if isinstance(v,(float,int)) else str(v) for v in items.values())
                values=f'wylosowano {display(drawn)} → zastosowano {display(effective)}'
            size=payload.get('full_output_size',payload.get('full_raster_size',[]))
            label.configure(text=f"Ziarno {payload.get('seed','—')} · {'×'.join(map(str,size))} px\n{spec.label}: {values}")

    def _change_profile(self,event=None):
        if not self._commit_entries():return
        mode=next(k for k,v in self._mode_labels.items() if v==self.mode_var.get())
        if self.draft.changed or self.base.randomness_mode=='manual':self._saved_manual=self.draft.export()
        self.base=replace(self.base,randomness_mode=mode,manual_randomness=self._saved_manual)
        self.draft=RangeDraft(self.base,self.source_size)
        self.intro.configure(text=PROFILE_DESCRIPTIONS[mode]+' Nawiasy: liczba losowanych pól.')
        self._update_nav();self._render_group();self._schedule_preview()

    def _add_probability(self,spec,frame,row):
        current=self.draft.overrides.get(spec.key,{}).get('probability',100 if spec.kind!='bool' or bool(getattr(self.base,spec.key)) else 0)
        line=ttk.Frame(frame);line.grid(row=row,column=0,sticky='w',pady=(4,0))
        ttk.Label(line,text='Szansa efektu').pack(side='left')
        value=tk.StringVar(self.window,str(current))
        entry=ttk.Spinbox(line,textvariable=value,from_=0,to=100,increment=1,width=6)
        entry.pack(side='left',padx=4)
        ttk.Label(line,text='% obrazów · 0 = wyłączone, 100 = zawsze').pack(side='left')
        def save(event=None):
            try:self.draft.set_probability(spec,value.get())
            except ValueError as exc:self.status.configure(text=str(exc));return False
            self.rows[spec.key]['summary'].configure(text=self.draft.summary(spec))
            self._update_nav();self._schedule_preview();return True
        entry.configure(command=save)
        entry.bind('<Return>',save);entry.bind('<FocusOut>',save)
        self.rows[spec.key]['probability_entry']=(value,save)

    def _render_typed_row(self,spec,frame,heading):
        summary=ttk.Label(frame,text=self.draft.summary(spec),wraplength=550,justify='left')
        summary.grid(row=2,column=0,sticky='ew',pady=(4,0))
        self.rows[spec.key]=dict(spec=spec,summary=summary,dirty=False,typed=True)
        if spec.fixed_reason:return
        if spec.kind=='bool':self._add_probability(spec,frame,1);return
        line=ttk.Frame(frame);line.grid(row=1,column=0,sticky='w')
        from ..training.dataset_augmentation import relief_profile_preset_label
        labels={'constant_black':'Czarny','constant_gray':'Szary 114','constant_background':'Tło źródła'}
        choices=self.draft.overrides.get(spec.key,{}).get('choices',[getattr(self.base,spec.key)])
        values={v:tk.BooleanVar(self.window,v in choices) for v in spec.choices}
        def save():
            try:self.draft.set_choices(spec,[v for v,var in values.items() if var.get()])
            except ValueError as exc:self.status.configure(text=str(exc));return False
            summary.configure(text=self.draft.summary(spec));self._update_nav();self._schedule_preview();return True
        for index,(value,var) in enumerate(values.items()):
            label=relief_profile_preset_label(value) if spec.key=='relief_profile_preset' else labels.get(value,value)
            ttk.Checkbutton(line,text=label,variable=var,command=save).grid(row=index//3,column=index%3,sticky='w',padx=(0,12))
        self.rows[spec.key]['enum_commit']=save
        self.rows[spec.key]['enum_vars']=values

    def _show_recovery(self):
        self.fit_button.pack_forget();self.auto_button.pack_forget()
        index=self._preview_titles.index(self.preview_view.get()) if self.preview_view.get() in self._preview_titles else 1
        self._current_failure=self._preview_payloads[index].get('geometry_failure',{}) if index<len(self._preview_payloads) else {}
        for action,button in [('fit',self.fit_button),('auto',self.auto_button)]:
            if action in self._current_failure.get('actions',[]):button.pack(side='left',padx=(0,6))

    def _recover_area(self,action):
        failure=self._current_failure
        if action not in failure.get('actions',[]):return
        changes=dict(mz_work_area_mode='auto') if action=='auto' else dict(zip(('mz_work_area_width','mz_work_area_height'),failure['fitted_size']))
        self.base=replace(self.base,**changes);self.draft.profile=replace(self.draft.profile,**changes)
        self.status.configure(text='Zmieniono tylko obszar szkicu dla wybranej próbki. Seria zostanie sprawdzona osobno.')
        self._schedule_preview()

    def apply(self):
        if self.closed or not self._commit_entries():
            return
        result=self.draft.render_profile()
        self.owner._manual_randomness = result.manual_randomness
        self.owner.randomness_mode_var.set(self.owner._randomness_mode_to_label(result.randomness_mode))
        for field,variable in (('mz_work_area_mode','mz_work_area_mode_var'),('mz_work_area_width','mz_work_area_width_var'),('mz_work_area_height','mz_work_area_height_var')):
            if hasattr(self.owner,variable):getattr(self.owner,variable).set(getattr(result,field))
        self.close()
        self.owner._refresh_preview(redraw_only=False)

    def _destroyed(self, event):
        if event.widget is self.window and not self.closed:
            self.close(destroy=False)

    def close(self, *, destroy=True):
        if self.closed:
            return
        self.closed = True
        self._cancel_event.set()
        self._pending = None
        for job in (self._preview_after, self._poll_after, self._resize_after, self._sash_after):
            if job:
                try:
                    self.window.after_cancel(job)
                except tk.TclError:
                    pass
        self._preview_after = self._poll_after = None
        self._resize_after = self._sash_after = None
        try:
            if self.window.grab_current() is self.window:
                self.window.grab_release()
            if destroy:
                self.window.destroy()
        except tk.TclError:
            pass
        if getattr(self.owner, "_manual_randomness_dialog", None) is self:
            self.owner._manual_randomness_dialog = None
        try:
            if self._previous_grab is not None and self._previous_grab.winfo_exists() and self._previous_grab.winfo_viewable():
                self._previous_grab.grab_set()
        except tk.TclError:
            pass
