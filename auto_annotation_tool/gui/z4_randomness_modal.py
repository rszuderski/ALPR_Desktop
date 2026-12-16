"""Category-based, transactional editor for synthetic-series deviations."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import queue
import re
import random
import threading
import tkinter as tk
from tkinter import font as tkfont, ttk

from . import z4_effects_ui as ui
from .form_scroll import FormScroll
from .z4_pz1_copy import EFFECTS as E, EFFECT_MODES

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
        from .z4_plate_scene_ui import source_layout
        self.specs=public_specs(self.base.task_target,self.source_size,spatial="mt" if hasattr(self.base,"frame_version") else getattr(self.base, "scene_version", False),source_layout=source_layout(owner))
        if getattr(owner, "_photo_crop", False):
            self.specs = [s for s in self.specs if s.group != "weather"]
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
        self._running_series = None
        self._pending = None
        self._revision = 0
        self._cancel_event = threading.Event()
        self._results = queue.Queue()
        self._seed_rng = random.Random(self.base.seed)
        self.preview_seeds = tuple(self._seed_rng.randint(1, 2_147_483_647) for _ in range(3))
        self._previous_grab = owner.window.grab_current()
        self.window = tk.Toplevel(owner.window)
        self.window.withdraw()
        self.window.title(E["E03"])
        self.window.resizable(True, True)
        configure_minimizable_modal(self.window)
        sw, sh = self.window.winfo_screenwidth(), self.window.winfo_screenheight()
        width, height = min(ui.px(self.window, 1280), sw - 60), min(ui.px(self.window, 800), sh - 80)
        self.window.geometry(f"{width}x{height}+{max(0, (sw-width)//2)}+{max(0, (sh-height)//2)}")
        self.window.minsize(min(740, width), min(560, height))
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", self._on_escape, add="+")
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.window.bind(seq, lambda event: "break", add="+")
        self.window.bind("<Destroy>", self._destroyed, add="+")
        self.ui = ui.DialogStyle(self.window)
        self._bold_font = self.ui.bold
        gap = self.gap = ui.px(self.window, 8)
        self.inspection = None
        shell = self.shell = ttk.Frame(self.window, padding=ui.px(self.window, 12))
        shell.grid(sticky="nsew")
        self.window.rowconfigure(0, weight=1)
        self.window.columnconfigure(0, weight=1)
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(2, weight=1)
        header = ttk.Frame(shell)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(2, weight=1)
        ttk.Label(header, text=E["E03"], font=self.ui.title).grid(row=0, column=0, sticky="w")
        ui.hint(header, self.ui, "E03").grid(row=0, column=1, padx=gap)
        context = "MT · pełna scena" if self.base.task_target == "plate" else "MZ · wycinek tablicy"
        ttk.Label(header, text=getattr(owner, "effect_scope", context), width=1).grid(row=0, column=2, sticky="ew")
        self._mode_labels = EFFECT_MODES
        self.mode_var = tk.StringVar(self.window, self._mode_labels[self.base.randomness_mode])
        ttk.Label(header, text=E["E04"]).grid(row=0, column=3, padx=(gap, gap))
        self.mode_choice = ttk.Combobox(header, textvariable=self.mode_var, values=list(self._mode_labels.values()),
                                        state="readonly", width=23)
        self.mode_choice.grid(row=0, column=4, sticky="e")
        self.mode_choice.bind("<<ComboboxSelected>>", self._change_profile)
        FormScroll(header)
        ttk.Label(shell, text="Określ, jak mają różnić się parametry efektów w kolejnych obrazach.").grid(
            row=1, column=0, sticky="w", pady=(gap//2, gap))
        self.preview_split = ttk.Panedwindow(shell, orient="horizontal")
        self.preview_split.grid(row=2, column=0, sticky="nsew")
        editor = self.settings_frame = ttk.Frame(self.preview_split, padding=(0, 0, gap, 0), width=640)
        self.preview_split.add(editor, weight=6)
        editor.columnconfigure(0, weight=1)
        editor.rowconfigure(1, weight=1)
        background = self.ui.palette["bg"]
        controls = ttk.Frame(editor)
        controls.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, gap))
        controls.columnconfigure(0, weight=1)
        self.group_labels = dict(GROUP_LABELS)
        if hasattr(self.base, "scene_version"):
            self.group_labels.update(dict(owner._domain_toolboxes()))
        if hasattr(self.base,'frame_version'):
            if not self.base.rain_strength:
                self.specs=[s for s in self.specs if s.group!='weather']
            else:
                self.group_labels['weather']=GROUP_LABELS['weather']
        self.groups = [group for group in self.group_labels if any(s.group == group for s in self.specs)]
        self.nav = ttk.Combobox(controls, values=[self.group_labels[k] for k in self.groups], width=19, state="readonly")
        self.nav.grid(row=0, column=0, sticky="ew", padx=(0, gap))
        self.nav.bind("<<ComboboxSelected>>", self._select_group)
        self.advanced = tk.BooleanVar(self.window, value=False)
        ui.switch(controls, text=E["E16.more"], variable=self.advanced, command=self._toggle_advanced).grid(
            row=0, column=1, sticky="e")
        self.group_title = ttk.Label(controls, font=self._bold_font, anchor="w", justify="left", width=1)
        self.group_title.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(gap, 0))
        ui.wrap(self.group_title)
        self.group_state = ttk.Label(controls, anchor="w", justify="left", width=1)
        self.group_state.grid(row=2, column=0, columnspan=2, sticky="ew")
        ui.wrap(self.group_state)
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
        self.scroll = FormScroll(editor, self.canvas)
        actions = ttk.Frame(editor)
        actions.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(gap, 0))
        self.group_buttons = []
        for i, key in enumerate(("E09.fixed", "E09.draw")):
            item = ui.button(actions, self.ui, E[key], lambda enable=bool(i): self._set_group(enable))
            item.grid(row=0, column=i, sticky="ew", padx=(0, gap))
            actions.columnconfigure(i, uniform="actions")
            self.group_buttons.append(item)

        preview = ttk.Frame(self.preview_split, padding=(gap, 0, 0, 0), width=450)
        self.preview_split.add(preview, weight=4)
        preview.columnconfigure(0, weight=1)
        preview.rowconfigure(2, weight=1)
        top = ttk.Frame(preview)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(2, weight=1)
        ttk.Label(top, text=E["E11"], font=self._bold_font).grid(row=0, column=0, sticky="w")
        ui.hint(top, self.ui, "E11").grid(row=0, column=1, padx=gap)
        self._sample_headings = []
        self._preview_titles = ("Baza", "Próbka 1", "Próbka 2", "Próbka 3")
        self.preview_view = tk.StringVar(self.window, value="Próbka 1")
        self.view_selector = ttk.Combobox(top, textvariable=self.preview_view, state="readonly", width=16,
                                          values=(*self._preview_titles, "Porównanie 2×2"))
        self.view_selector.grid(row=0, column=2, sticky="ew")
        self.view_selector.bind("<<ComboboxSelected>>", lambda event: self._layout_preview_cells())
        self.full_button = ui.button(top, self.ui, E["fullscreen"], self._inspect_selected, "maximize")
        self.full_button.grid(row=0, column=3, padx=(gap, 0))
        self.window.bind("<F11>", self._inspect_selected, add="+")
        FormScroll(top)
        buttons = ttk.Frame(preview)
        buttons.grid(row=3, column=0, sticky="ew", pady=(gap, 0))
        self.reroll_button = ui.button(buttons, self.ui, E["E10"], self.reroll)
        self.expand_preview_button = ui.button(buttons, self.ui, "Powiększ podgląd", self._toggle_preview_expansion, "maximize")
        self._fit_buttons(buttons, (self.reroll_button, self.expand_preview_button))
        group_help = ui.hint(actions, self.ui, "E09")
        self._fit_buttons(actions, self.group_buttons, group_help)
        status_host = ui.line_host(preview)
        status_host.grid(row=1,column=0,sticky='ew',pady=(gap, gap))
        status_host.columnconfigure(0,weight=1)
        self.preview_status = ttk.Label(status_host, text="", width=1, justify="left")
        self.preview_status.grid(row=0,column=0,sticky='ew')
        self.preview_status.configure(anchor="w")
        self.recovery_bar=ttk.Frame(status_host)
        self.recovery_bar.grid(row=0,column=1,sticky='e')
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
            heading = ttk.Label(cell, text=title, font=self._bold_font, anchor="w", width=1)
            heading.grid(row=0, column=0, sticky="ew")
            self._sample_headings.append(heading)
            label = tk.Label(cell, text="Brak obrazu", anchor="center", bg="#111111", fg="white", bd=0, highlightthickness=0)
            label.grid(row=1, column=0, sticky="nsew")
            label.bind("<Configure>", self._preview_resized)
            label.configure(takefocus=True, cursor="hand2", width=1, height=1)
            label.bind("<Button-1>", lambda event: event.widget.focus_set())
            for key in ("<Double-Button-1>", "<Return>", "<KP_Enter>", "<space>"):
                label.bind(key, lambda event, index=i: self._inspect_sample(index))
            caption = ui.line_host(cell, lines=2)
            caption.grid(row=2, column=0, sticky="ew")
            value = ttk.Label(caption, text="", width=1, anchor="nw", justify="left", wraplength=180)
            value.grid(row=0, column=0, sticky="nsew")
            self.preview_cells.append(cell)
            self.preview_labels.append(label)
            self.preview_values.append(value)
        self._preview_profiles = []
        self._selected_field = None

        footer = ttk.Frame(shell)
        footer.grid(row=3, column=0, sticky="ew", pady=(gap, 0))
        footer.columnconfigure(1, weight=1)
        self.details, details = ui.details_area(footer, self.ui, 0, 4, gap)
        self.intro = ttk.Label(details, width=1, justify="left")
        self.intro.grid(row=0, column=0, sticky="ew")
        ui.wrap(self.intro)
        self.preview_info = ttk.Label(details, width=1, justify="left")
        self.preview_info.grid(row=1, column=0, sticky="ew")
        ui.wrap(self.preview_info)
        self.resource_status = ttk.Label(details, width=1, justify="left")
        ui.wrap(self.resource_status)
        self.resource_status.grid(row=2, column=0, sticky="ew")
        ui.disclosure(footer, self.ui, self.details).grid(row=1, column=0, sticky="w")
        status_line = ui.line_host(footer, lines=2)
        status_line.grid(row=1, column=1, sticky="ew", padx=gap)
        self.status = ttk.Label(status_line, text="Zmiany są zapisywane dopiero po zastosowaniu.", width=1, justify="left")
        self.status.grid(row=0, column=0, sticky="ew")
        ui.wrap(self.status)
        self.detail_state = ttk.Label(details, width=1, justify="left")
        self.detail_state.grid(row=3, column=0, sticky="ew")
        ui.wrap(self.detail_state)
        ui.button(footer, self.ui, "Anuluj", self.close, width=13).grid(row=1, column=2, padx=(0, gap))
        self.apply_button = ui.button(footer, self.ui, "Zastosuj", self.apply, style="Accent.TButton", width=13)
        self.apply_button.grid(row=1, column=3)
        footnote = ui.line_host(footer)
        footnote.grid(row=2, column=0, columnspan=4, sticky="ew")
        self.low_ram = ttk.Label(footnote, width=1, anchor="w")
        self.low_ram.grid(row=0, column=0, sticky="ew")
        from ..training.resource_monitor import desktop_resource_sampler, format_desktop_resources
        def resources(snapshot):
            self.resource_status.configure(text=format_desktop_resources(snapshot, compact=True))
            ui.memory(self.low_ram, self.ui, snapshot)
        self._resources = desktop_resource_sampler(self.window)
        self._resources.subscribe(self.resource_status, resources)
        self.preview_split.bind("<Configure>", self._size_panes, add="+")
        self.active_group = "weather" if "weather" in self.groups else self.groups[0]
        # The generator may render the initial immutable series while Tk
        # lays out the controls. Later edits still go through the debounce.
        initial = show and callable(getattr(getattr(owner, "_preview_renderer", None), "validate_series", None))
        if initial:
            self._revision += 1
            self._request_preview()
        self._render_group()
        self._layout_preview_cells()
        self._sash_after = self.window.after_idle(self._place_initial_sash)
        owner._manual_randomness_dialog = self
        if show:
            from .z4_dialog_geometry import fit_dialog
            fit_dialog(self.window, owner.window, width=1280, height=800, scale=True)
            self.window.deiconify()
            self.window.update_idletasks()
            self.window.grab_set()
            self.window.focus_set()
        if not initial:
            self._schedule_preview()

    def focus(self):
        self.window.deiconify()
        self.window.lift()
        self.window.grab_set()
        self.window.focus_set()

    def _fit_buttons(self, parent, buttons, hint=None):
        def layout(event):
            reserved = self.gap + hint.winfo_reqwidth() if hint is not None else 0
            columns = 1 if event.width-reserved < len(buttons)*(max(b.winfo_reqwidth() for b in buttons)+self.gap) else 2
            if columns == getattr(parent, "_button_columns", 0):
                return
            parent._button_columns = columns
            if hint is not None:
                hint.grid(row=0, column=columns, padx=(self.gap, 0), sticky="n")
            # Grid includes the external padding in a uniform column. Split
            # the gap equally so both button faces also have the same width.
            parent.columnconfigure(1, uniform="actions" if columns == 2 else "")
            for index, item in enumerate(buttons):
                col = index % columns
                parent.columnconfigure(col, uniform="actions")
                half = self.gap//2 if columns == 2 else 0
                item.grid(row=index//columns, column=col, sticky="ew",
                          padx=(half, 0) if col else (0, half), pady=(self.gap if index//columns else 0, 0))
        parent.bind("<Configure>", layout, add="+")
        for i, button in enumerate(buttons):
            button.grid(row=0, column=i, sticky="ew")

    def _size_panes(self, event):
        if self._preview_expanded or self.closed or event.width < 300:
            return
        if getattr(self, "_split_width", 0) != event.width:
            self._split_width = event.width
            self.preview_split.sashpos(0, round(event.width * .56))

    def _place_initial_sash(self):
        self._sash_after = None
        if not self.closed and not self._preview_expanded and self.preview_split.winfo_width() > 300:
            self.preview_split.sashpos(0, round(self.preview_split.winfo_width() * .56))

    def _layout_preview_cells(self):
        comparison = self.preview_view.get() == "Porównanie 2×2"
        self.full_button.state(["!disabled"])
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
        if self._preview_profiles:
            self._show_sample_values()

    def _toggle_preview_expansion(self):
        if self._preview_expanded:
            self.preview_split.insert(0, self.settings_frame, weight=6)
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

    def _inspect_selected(self, event=None):
        if self.inspection:
            self.inspection.close()
            return "break"
        if event and event.widget.winfo_class() in ("TEntry", "TSpinbox", "Entry", "TCombobox"):
            return None
        if self.preview_view.get() in self._preview_titles:
            return self._inspect_sample(self._preview_titles.index(self.preview_view.get()))
        if event and event.widget in self.preview_labels:
            return self._inspect_sample(self.preview_labels.index(event.widget))
        return self._inspect_sample(1)

    def _inspect_sample(self, index):
        if (self.inspection or self._busy or self._preview_after or self._pending
                or index >= len(self._preview_sources) or self._preview_sources[index] is None):
            return "break"
        from .z4_sample_inspection import SampleView
        self.inspection = SampleView(self, index)
        return "break"

    def _on_escape(self, event=None):
        if self.inspection:
            self.inspection.close()
        elif self._preview_expanded:
            self._toggle_preview_expansion()
        else:
            self.close()
        return "break"

    def _preview_resized(self, event=None):
        if self.closed:
            return
        if not self._resize_after:
            self._resize_after = self.window.after_idle(self._redraw_preview_images)

    def _update_nav(self):
        actual_mode=self.draft.render_profile().randomness_mode
        self.mode_var.set(self._mode_labels[actual_mode])
        self.intro.configure(text=PROFILE_DESCRIPTIONS[actual_mode])
        self.nav.current(self.groups.index(self.active_group))
        specs = [s for s in self.specs if s.group == self.active_group]
        count = sum(self.draft.is_sampled(s) for s in specs)
        self.group_title.configure(text=f"{self.group_labels[self.active_group]}   ·   Parametry z losowaniem: {count}")
        rain = next((s for s in specs if s.key == "rain_strength"), None)
        if self.active_group == "weather" and rain is not None:
            chance = self.draft.overrides.get(rain.key, {}).get("probability", 100)
            mode, _ = self.draft.state(rain)
            strength = self.base.rain_strength
            if not chance or (not strength and mode == "fixed"):
                note = E["E12"]
            elif not strength and mode == "range" and range_bounds(rain, self.base, self.draft.state(rain)[1])[1] >= rain.step / 2:
                note = E["E12.draw"]
            else:
                note = f"Deszcz · natężenie bazowe {strength:g} · szansa efektu {chance:g}%"
            self.group_state.configure(text=re.sub(r"(?<=\d)\.(?=\d)", ",", note))
            self.group_state.grid()
        else:
            self.group_state.grid_remove()

    def _select_group(self, event=None):
        index = self.nav.current()
        if index < 0:
            return
        group = self.groups[index]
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
        # A filter, mode or group action can add rows above the viewport.
        # Record visible rows in this group. Switching groups starts at the top.
        offset = int(self.canvas.canvasy(0))
        positions = {}
        if getattr(self,"_rendered_group",None)==self.active_group and offset>0:
            for key, row in self.rows.items():
                frame = row["summary"].master
                y = frame.winfo_y()-offset
                if y+frame.winfo_height()>0 and y<self.canvas.winfo_height():
                    positions[key] = y
        self._rendered_group = self.active_group
        for widget in self.fields.winfo_children():
            widget.destroy()
        self.rows = {}
        self._update_nav()
        specs = [s for s in self.specs if s.group == self.active_group and self.base.task_target in s.targets]
        # Configured advanced fields remain visible, even before expanding the rest.
        specs = [s for s in specs if not s.advanced or self.advanced.get() or self.draft.state(s)[0] != "fixed"]
        for index, spec in enumerate(specs):
            frame = ttk.Frame(self.fields, padding=(0, self.gap, self.gap, self.gap))
            frame.grid(row=index*2, column=0, sticky="ew")
            frame.columnconfigure(0, weight=1)
            heading = ttk.Frame(frame)
            heading.grid(row=0, column=0, sticky="ew")
            heading.columnconfigure(0, weight=1)
            if spec.kind == "number":
                base_text = " – ".join(_fmt(float(getattr(self.base, key)), spec) for key in spec.fields)
            elif spec.kind == "bool":
                base_text = "Tak" if getattr(self.base, spec.key) else "Nie"
            else:
                base_text = ""
            name = ttk.Label(heading, text=spec.label, font=self._bold_font, width=1, justify="left")
            name.grid(row=0, column=0, sticky="ew")
            ui.wrap(name)
            if base_text:
                ttk.Label(heading, text=f"Baza  {base_text}").grid(row=0, column=1, padx=self.gap, sticky="e")
            ui.hint(heading, self.ui, "E03.field", title=spec.label, scene_key=spec.key,
                    text=lambda s=spec: self._field_help(s)).grid(row=0, column=2, sticky="e")
            name.bind("<Button-1>", lambda _, s=spec: self._select_field(s))
            if spec.kind!='number':
                self._render_typed_row(spec,frame,heading)
                ttk.Separator(self.fields).grid(row=index*2+1,column=0,sticky='ew')
                continue
            mode, delta = self.draft.state(spec)
            enabled = tk.BooleanVar(self.window, value=mode != "fixed")
            control = ttk.Frame(frame)
            control.grid(row=1, column=0, sticky="ew", pady=(4, 0))
            control.columnconfigure(1, weight=1)
            toggle = ui.switch(control, text=E["E09.toggle"], variable=enabled, command=lambda s=spec: self._toggle(s))
            toggle.grid(row=0, column=0, sticky="w", padx=(0, self.gap))
            amount = tk.DoubleVar(self.window, value=delta)
            text = tk.StringVar(self.window, value=f"{delta:.3f}".rstrip("0").rstrip(".").replace(".", ","))
            ceiling = 180 if spec.angle else spec.maximum-spec.minimum
            scale = ttk.Scale(control, length=80, from_=0, to=ceiling, variable=amount,
                              command=lambda value, s=spec: self._slide(s, value))
            scale.grid(row=0, column=1, sticky="ew", padx=(0, self.gap))
            ttk.Label(control, text="±").grid(row=0, column=2, padx=(0, 4))
            entry = ttk.Entry(control, textvariable=text, width=8, justify="right")
            entry.grid(row=0, column=3)
            ttk.Label(control, text=spec.unit.strip(), width=4, anchor="w").grid(row=0, column=4, padx=(4, 0))
            summary = ttk.Label(frame, width=1, justify="left", wraplength=max(200, self.canvas.winfo_width()-25))
            summary.grid(row=3, column=0, sticky="ew", pady=(4, 0))
            legacy_button = ui.button(control, self.ui, E["E09.range"], lambda s=spec: self._use_range(s))
            legacy_button.grid(row=0, column=1, columnspan=4, sticky="e")
            for action in (entry, scale, toggle, legacy_button):
                action.bind("<FocusIn>", lambda _, s=spec: self._select_field(s), add="+")
            self.rows[spec.key] = dict(spec=spec, enabled=enabled, amount=amount, text=text, toggle=toggle,
                                       scale=scale, entry=entry, summary=summary, legacy_button=legacy_button,
                                       dirty=False, updating=False)
            ui.watch_value(entry, text, lambda *args, s=spec: self._typed(s))
            entry.bind("<Return>", lambda event, s=spec: self._commit_row(s))
            entry.bind("<FocusOut>", lambda event, s=spec: self._commit_row(s))
            if spec.activation:
                self._add_probability(spec,frame,2)
            self._refresh_row(spec)
            ttk.Separator(self.fields).grid(row=index*2+1, column=0, sticky="ew")
        self.scroll.attach()
        if positions:
            self.fields.update_idletasks()
            # Prefer the last edited field when expanding inserts controls
            # between it and the first visible row.
            order = sorted(positions,key=lambda key:key!=self._selected_field)
            top = next((self.rows[k]["summary"].master.winfo_y()-positions[k]
                        for k in order if k in self.rows),offset)
            self.canvas.yview_scroll(int(top-self.canvas.canvasy(0)), "units")
        else:
            self.canvas.yview_moveto(0)
        if self._selected_field not in {s.key for s in specs}:
            self._selected_field = specs[0].key if specs else None
        self._show_sample_values()

    def _select_field(self, spec):
        if self._selected_field != spec.key:
            self._selected_field = spec.key
            self._show_sample_values()

    def _field_help(self, spec):
        text = self._summary(spec, technical=True)
        if spec.kind == "number":
            text = f"{spec.label} · {spec.minimum:g}–{spec.maximum:g} {spec.unit} · krok {spec.step:g}.\n" + text
        return text

    @staticmethod
    def _choice_label(spec, value):
        from ..training.dataset_augmentation import relief_profile_preset_label
        from ..training.plate_scene_profile import TIES
        if spec.key == "relief_profile_preset":
            return relief_profile_preset_label(value)
        if spec.key == "strap_material":
            return TIES.get(value,value)
        if spec.key in ('lamp1_housing','lamp2_housing'):
            from ..training.plate_scene_profile import HOUSINGS
            return HOUSINGS.get(value,value)
        if spec.key.startswith("mt_"):
            from .z4_mt_scene_ui import DEPTH,SOURCES
            return DEPTH.get(value,SOURCES.get(value,value))
        return {"constant_black":"Czarny","constant_gray":"Szary 114",
                "constant_background":"Tło źródła"}.get(value,value)

    def _summary(self, spec, *, technical=False):
        mode, delta = self.draft.state(spec)
        if spec.kind == "enum":
            choices = self.draft.overrides.get(spec.key, {}).get("choices", [getattr(self.base, spec.key)])
            return " · ".join(self._choice_label(spec, value) for value in choices)
        if spec.kind != "number" or spec.fixed_reason:
            return self.draft.summary(spec)
        if mode == "legacy":
            parts = [f"{low:.4g}–{high:.4g}" for low, high in (self.draft.bounds[f] for f in spec.fields)]
            if len(parts) == 2:
                parts = ["Min. " + parts[0], "Maks. " + parts[1]]
            text = EFFECT_MODES[self.draft.base_mode] + "   ·   " + "   /   ".join(parts)
        elif mode == "range":
            low, high = range_bounds(spec, self.base, delta)
            if len(spec.fields) == 2:
                text = "   /   ".join(
                    f"{name} {getattr(self.base, f)+low:g}–{getattr(self.base, f)+high:g}"
                    for name, f in zip(("Min.", "Maks."), spec.fields))
            elif spec.angle:
                text = f"Kierunek bazowy ±{delta:g}°, z przejściem przez ±180°."
            else:
                text = f"Zakres losowania   {low:g}–{high:g} {spec.unit}"
        else:
            text = "Stała wartość bazowa."
        if technical:
            if mode == "range":
                text += " Rozkład trójkątny wokół bazy."
                if len(spec.fields) == 2:
                    text += " Granice przedziału przesuwane razem."
            if spec.note:
                text += " " + spec.note
            if spec.requires:
                from ..training.augmentation_ranges import dependency_note
                # A base value alone cannot diagnose an entire randomized series.
                if all(self.draft.state(s)[0] == "fixed" for s in self.specs if s.key in spec.requires):
                    text += " " + dependency_note(spec, self.base)
        return re.sub(r"(?<=\d)\.(?=\d)", ",", text)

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
        inherited = mode == "legacy" and not reason
        for widget in row["scale"].master.winfo_children():
            if widget not in (row["toggle"], row["legacy_button"]):
                widget.grid_remove() if inherited else widget.grid()
        if inherited:
            row["legacy_button"].grid()
        else:
            row["legacy_button"].grid_remove()
        row["summary"].configure(text=self._summary(spec))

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

    def _schedule_preview(self):
        if self.closed:
            return
        self._revision += 1
        self._cancel_event.set()
        self._pending = None
        if self._preview_after:
            self.window.after_cancel(self._preview_after)
        if self._preview_payloads:
            self.preview_status.configure(text=E["updating"])
        self._preview_after = self.window.after(40, self._request_preview)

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
        self.preview_status.configure(text=E["updating"] if self._preview_payloads else "Przeliczam warianty…")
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
        # The snapshot and its GL resources belong to the parent generator.
        render = getattr(self.owner, "_preview_renderer", None) or preview_augmentation_image

        options = {"procedural_cancel": cancelled} if getattr(render, "supports_cancellation", False) else {}

        validate = getattr(render, "validate_series", None)
        series = (path, profile, seeds)
        cached = getattr(render, "last_series", None) if callable(validate) else None
        self._running_series = (render, series) if callable(validate) else None

        def worker():
            results, error = [], ""
            try:
                if cached and cached[0] == series and not cancelled.is_set():
                    validate(path)
                    results_queue.put((revision, cached[1], ""))
                    return
                jobs = [(replace(profile, randomness_mode="fixed"), seeds[0])] + [(profile, seed) for seed in seeds]
                for job_profile, seed in jobs:
                    if cancelled.is_set():
                        break
                    if results and seed == seeds[0] and profile.randomness_mode == "fixed":
                        # Only the base and first fixed sample have identical inputs.
                        results.append(results[0])
                        continue
                    ok, message, payload = render(path, job_profile, sample_seed=seed, max_pixels=650_000, **options)
                    results.append({key:value for key,value in dict(payload,ok=ok,message=message,seed=seed).items()
                        if key in {'augmented_rgb','train_qualified','sample_profile','full_output_size','full_raster_size',
                                   'geometry_failure','ok','message','seed','source','sampling','procedural_quality',
                                   'procedural_base_quality'}})
                    raster = (payload.get('geometry') or {}).get('procedural_rasterization')
                    if raster:
                        results[-1]['geometry'] = {'procedural_rasterization': raster}
            except Exception as exc:
                error = str(exc)
            results_queue.put((revision, results, error))

        from ..desktop_device import submit_preview
        reason = submit_preview(self.owner, worker, name="z4-deviation-preview")
        if reason:
            results_queue.put((revision, [], reason))
        self._poll_after = self.window.after(25, self._poll_preview)

    def _poll_preview(self):
        self._poll_after = None
        if self.closed:
            return
        try:
            revision, results, error = self._results.get_nowait()
        except queue.Empty:
            self._poll_after = self.window.after(25, self._poll_preview)
            return
        self._busy = False
        running, self._running_series = self._running_series, None
        if revision == self._revision:
            if error:
                self._display_previews([dict(ok=False,message=error)]*4)
            elif len(results) == 4:
                try:
                    self._display_previews(results)
                    # Only the last accepted, bounded presentation rasters.
                    # Never use this cache for production or qualification.
                    if running and all(row.get("ok") for row in results):
                        render, series = running
                        size = sum(getattr(row.get("augmented_rgb"), "nbytes", 0) for row in results)
                        limited = getattr(getattr(self, "low_ram", None), "_memory_notice", "")
                        render.last_series = (series, results) if not limited and 0 < size <= 1024**2 else None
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
        status = f"Gotowe {count}/4"
        if count == 4 and all("train_qualified" in row for row in results):
            status += " · " + ui.verdict_text(results[0].get('procedural_quality'),True) + " " + str(sum(bool(row['train_qualified']) for row in results)) + "/4"
        if count < 4:
            status += "   ·   " + next((item.get("message", "") for item in results if not item.get("ok", True)), "")[:160]
        self.detail_state.configure(text="\n".join(dict.fromkeys(
            item["message"] for item in results if item.get("message"))))
        self.preview_status.configure(text=status)
        source = Path(getattr(self.owner, "_current_sample", "") or "").name
        seeds = " · ".join(str(item.get("seed", "—")) for item in results)
        self.preview_info.configure(text=f"{source}   ·   Ziarna podglądu   {seeds}")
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
                label.configure(image='', text='Brak obrazu', wraplength=max(100,label.winfo_width()-12))
                self._images[index]=None
                continue
            width = label.winfo_width() if label.winfo_width() > 8 else fallback_width
            height = label.winfo_height() if label.winfo_height() > 8 else 240
            scale = min(max(1, width-8)/source.width, max(1, height-8)/source.height)
            # Single view keeps all four samples available. Hidden cells
            # never need an enlargement to the fallback width of the window.
            if not comparison and not self.preview_cells[index].winfo_manager():
                scale = min(1., scale)
            size = (max(1, int(source.width*scale)), max(1, int(source.height*scale)))
            if self._preview_render_keys[index] == size:
                continue
            raster = source if source.size == size else source.resize(size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(raster, master=self.window)
            self._images[index] = photo
            self._preview_render_keys[index] = size
            label.configure(image=photo, text="")
            value.configure(wraplength=max(150, width-8))
        self.preview_status.configure(wraplength=0)

    def _show_sample_values(self):
        spec = next((s for s in self.specs if s.key == self._selected_field), None)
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
            if spec.kind == "number":
                values = values.replace(".", ",") + spec.unit
            elif spec.kind == "enum" and values in spec.choices:
                values = self._choice_label(spec, values)
            # Keep each resolution on the heading line in the compact comparison.
            comparison = self.preview_view.get() == "Porównanie 2×2"
            self._sample_headings[index].configure(text=self._preview_titles[index])
            if not payload.get("ok", True):
                label.configure(text="Wariant odrzucony")
                continue
            if payload.get("train_qualified") is False:
                size = []
                self._sample_headings[index].configure(text=self._preview_titles[index] + " · Tylko podgląd")
            if comparison and size:
                self._sample_headings[index].configure(text=self._preview_titles[index] + "   ·   " +
                                                       " × ".join(map(str, size)) + " px")
                size = []
            label.configure(text=f"{spec.label} · {values}" + ("\n" + " × ".join(map(str, size)) + " px" if size else ""))

    def _change_profile(self,event=None):
        selected = self.mode_var.get()
        if not self._commit_entries():
            self._update_nav()
            return
        mode=next(k for k,v in self._mode_labels.items() if v==selected)
        if self.draft.changed or self.base.randomness_mode=='manual':self._saved_manual=self.draft.export()
        self.base=replace(self.base,randomness_mode=mode,manual_randomness=self._saved_manual)
        self.draft=RangeDraft(self.base,self.source_size)
        self.intro.configure(text=PROFILE_DESCRIPTIONS[mode])
        self._render_group();self._schedule_preview()

    def _add_probability(self,spec,frame,row):
        current=self.draft.overrides.get(spec.key,{}).get('probability',100 if spec.kind!='bool' or bool(getattr(self.base,spec.key)) else 0)
        line=ttk.Frame(frame);line.grid(row=row,column=0,sticky='w',pady=(4,0))
        ttk.Label(line,text='Szansa efektu').pack(side='left')
        value=tk.StringVar(self.window,str(current))
        entry=ttk.Spinbox(line,textvariable=value,from_=0,to=100,increment=1,width=6)
        entry.pack(side='left',padx=4)
        ttk.Label(line, text="%").pack(side="left")
        def save(event=None):
            if self.closed:
                return False
            try:
                previous = self.draft.overrides.get(spec.key, {}).get("probability", current)
                if float(value.get().replace(",", ".")) == float(previous):
                    return True
                self.draft.set_probability(spec,value.get())
            except ValueError:
                self.status.configure(text='Prawdopodobieństwo musi należeć do 0–100%.')
                return False
            self._selected_field = spec.key
            self.rows[spec.key]['summary'].configure(text=self._summary(spec))
            self._update_nav();self._schedule_preview();return True
        entry.configure(command=save)
        entry.bind("<Return>",save);entry.bind("<FocusOut>",save)
        entry.bind("<FocusIn>",lambda _:self._select_field(spec), add="+")
        self.rows[spec.key]['probability_entry']=(value,save)

    def _render_typed_row(self,spec,frame,heading):
        summary=ttk.Label(frame,text=self._summary(spec),width=1,wraplength=max(200, self.canvas.winfo_width()-25),justify='left')
        summary.grid(row=2,column=0,sticky='ew',pady=(4,0))
        self.rows[spec.key]=dict(spec=spec,summary=summary,dirty=False,typed=True)
        if spec.fixed_reason:return
        if spec.kind=='bool':self._add_probability(spec,frame,1);return
        line=ttk.Frame(frame);line.grid(row=1,column=0,sticky='w')
        choices=self.draft.overrides.get(spec.key,{}).get('choices',[getattr(self.base,spec.key)])
        values={v:tk.BooleanVar(self.window,v in choices) for v in spec.choices}
        def save():
            try:self.draft.set_choices(spec,[v for v,var in values.items() if var.get()])
            except ValueError as exc:self.status.configure(text=str(exc));return False
            summary.configure(text=self._summary(spec));self._update_nav();self._schedule_preview();return True
        for index,(value,var) in enumerate(values.items()):
            label=self._choice_label(spec, value)
            ui.switch(line,text=label,variable=var,command=save).grid(row=index//3,column=index%3,sticky='w',padx=(0,12))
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
        if destroy and self.inspection:
            self.inspection.close()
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
        self._images.clear()
        self._preview_sources.clear()
        self._preview_payloads = []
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
