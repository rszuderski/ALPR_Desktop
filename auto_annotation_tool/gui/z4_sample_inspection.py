"""Read-only views of already rendered PZ1 samples and production decisions."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from . import z4_effects_ui as ui
from .z4_pz1_copy import EFFECTS as E
from .z4_pz1_help import status
from .z4_quality_measurements import display_pair, failure_text


def measurements(report):
    """The decision is made on the full-precision values in the receipt."""
    limits = report["thresholds"]
    yield ("Min.", f"{limits['min_width']}×{limits['min_height']}",
           f"{limits['min_core_pixels']} / {limits['min_ring_pixels']}", "—", "—", "—",
           f"{limits['min_median_contrast']:g}",
           display_pair(None, limits["min_contrasting_fraction"], "min_contrasting_fraction")[1])
    for row in report["checks"]:
        visible = transmission = bent = "—"
        if "visible_pixels" in row:
            visible = f"{row['visible_pixels']} / {row['physical_pixels']}"
            transmission = f"{row['mean_transmission']:.2%}".replace(".", ",")
            bent = row["refracted_pixels"]
        fraction, _, _ = display_pair(row["contrasting_fraction"], limits["min_contrasting_fraction"],
                                      "min_contrasting_fraction")
        median = row["contrast_median"]
        yield (f"{row['index']+1}.  {row['character']}", f"{row['width']}×{row['height']}",
               f"{row['ink_pixels']} / {row['ring_pixels']}", visible, transmission, bent,
               "—" if median is None else f"{median:g}".replace(".", ","), fraction)


def show_quality(parent, app, report, base=None):
    """A single non-editable table, including the reason for every failed check."""
    from .z4_dialog_geometry import fit_dialog
    previous = parent.grab_current()
    focus = parent.focus_get()
    window = tk.Toplevel(parent)
    window.withdraw()
    window.title(E["quality_title"])
    window.transient(parent)
    gap = ui.px(parent, 8)
    window.columnconfigure(0, weight=1)
    window.rowconfigure(0, weight=1)
    pane = ttk.Frame(window, padding=ui.px(parent, 12))
    pane.grid(sticky="nsew")
    pane.columnconfigure(0, weight=1)
    pane.rowconfigure(2, weight=2)
    ttk.Label(pane, text=E["quality_title"], font=app.title).grid(row=0, column=0, sticky="w")
    verdict = ttk.Label(pane, anchor="w")
    verdict.grid(row=1, column=0, sticky="ew", pady=gap)
    failed_base = base and base["status"] != "qualified"
    accepted = report["status"] == "qualified" and not failed_base
    status(verdict, "accepted" if accepted else "rejected",
           ui.verdict_text(report,accepted), app)
    headers = ("Znak", "Wymiary [px]", "Rdzeń / tło", E["visibility"], E["transmission"],
               E["refraction"], "Mediana", "Udział")
    widths = (54, 95, 96, 123, 86, 185, 71, 79)
    table = ttk.Treeview(pane, columns=headers, show="headings", height=9, selectmode="browse")
    table.grid(row=2, column=0, sticky="nsew")
    for i, (name, width) in enumerate(zip(headers, widths)):
        anchor = "w" if i == 0 else "e"
        table.heading(name, text=name, anchor=anchor)
        table.column(name, anchor=anchor, width=ui.px(parent, width), minwidth=ui.px(parent, width))
    for values in measurements(report):
        table.insert("", "end", values=values)
    scroll = ttk.Scrollbar(pane, command=table.yview)
    scroll.grid(row=2, column=1, sticky="ns")
    horizontal = ttk.Scrollbar(pane, orient="horizontal", command=table.xview)
    horizontal.grid(row=3, column=0, sticky="ew")
    table.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
    pane.rowconfigure(3, weight=0)
    pane.rowconfigure(4, weight=1)
    details = tk.Text(pane, height=5, width=1, wrap="word", borderwidth=0, highlightthickness=0,
                      font="TkDefaultFont", background=app.style.lookup("TFrame", "background") or parent.cget("background"),
                      foreground=app.style.lookup("TLabel", "foreground") or "black")
    details.grid(row=4, column=0, sticky="nsew", pady=gap)
    bar = ttk.Scrollbar(pane, command=details.yview)
    bar.grid(row=4, column=1, sticky="ns", pady=gap)
    details.configure(yscrollcommand=bar.set)
    limit = report["thresholds"]["pixel_contrast"]
    lines = [f"Kontrast · mediana tła minus jasność rdzenia (0–255). Udział pikseli o kontraście ≥ {limit:g}."]
    if report.get("enforcement")=="geometry":
        from .z4_pz1_copy import QC_SCOPE
        lines.insert(0,E["advisory"]+" · "+QC_SCOPE)
    lines.extend(failure_text(f) for f in report["failures"])
    if failed_base:
        lines.append("Baza odrzucona — jej warianty nie wejdą do datasetu.")
        lines.extend(failure_text(f) for f in base["failures"])
    details.insert("1.0", "\n".join(lines))
    details.configure(state="disabled")

    def close(event=None):
        window.destroy()
        if previous is not None and previous.winfo_exists():
            previous.grab_set()
        if focus is not None and focus.winfo_exists():
            focus.focus_set()
        return "break"

    done = ui.button(pane, app, "Zamknij", close, width=14)
    done.grid(row=5, column=0, sticky="e")
    window.bind("<Escape>", close)
    window.protocol("WM_DELETE_WINDOW", close)
    fit_dialog(window, parent, width=1020, height=520, scale=True)
    window.deiconify()
    window.grab_set()
    done.focus_set()
    return window


class SampleView:
    """Replace the 2×2 grid temporarily. No new render or change to the draft."""
    def __init__(self, owner, index):
        from .zoomable_canvas import ZoomableCanvas
        self.owner = owner
        self.index = index
        self.window = owner.window
        self.saved = self.window.state(), self.window.geometry(), self.window.focus_get()
        self.frame = ttk.Frame(self.window, padding=owner.gap)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(1, weight=1)
        self.frame.grid(row=0, column=0, sticky="nsew")
        owner.shell.grid_remove()
        self.window.attributes("-fullscreen", True)
        bar = ttk.Frame(self.frame)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, owner.gap))
        bar.columnconfigure(1, weight=1)
        ttk.Label(bar, text=owner._preview_titles[index], font=owner.ui.bold).grid(row=0, column=0, sticky="w")
        self.info = ttk.Label(bar, width=1, anchor="w", justify="left")
        self.info.grid(row=0, column=1, sticky="ew", padx=owner.gap)
        ui.wrap(self.info)
        self.canvas = ZoomableCanvas(self.frame, width=1, height=1, bg="#111111", highlightthickness=0)
        self.canvas.show_info = False
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.set_overlay_renderer(self._scale)
        self.mode = tk.StringVar(self.window, value=E["smooth"])
        select = ttk.Combobox(bar, values=(E["smooth"], E["pixels"]), textvariable=self.mode,
                              width=13, state="readonly")
        select.grid(row=0, column=2)
        select.bind("<<ComboboxSelected>>", self._filter)
        select.bind("<MouseWheel>", lambda _: "break")
        self.payload = owner._preview_payloads[index]
        self.image = owner._preview_sources[index]
        self.canvas.resampling_quality = self._quality()
        actions = [(E["fit"], self.fit), ("1:1", self.one)]
        if self.payload.get("procedural_quality"):
            actions.append(("Pomiary jakości…", self.quality))
        actions.append((E["exit_full"], self.close))
        for i, (label, action) in enumerate(actions, 3):
            ui.button(bar, owner.ui, label, action, "quality" if action == self.quality else None).grid(
                row=0, column=i, padx=(owner.gap, 0), sticky="ew")
        self.caption = ttk.Label(self.frame, width=1, anchor="w")
        self.caption.grid(row=2, column=0, sticky="ew", pady=(owner.gap, 0))
        self.caption.configure(text=owner.preview_values[index].cget("text").replace("\n", "   ·   "))
        self.canvas.focus_set()
        self.job = self.frame.after_idle(self.fit)

    def _scale(self, canvas):
        info = ui.image_status(self.payload, canvas.zoom_level)
        self.info.configure(text=f"{E['seed'].format(n=self.payload.get('seed','—'))} · {info}")

    def _quality(self):
        from PIL import Image
        return Image.Resampling.NEAREST if self.mode.get() == E["pixels"] else Image.Resampling.LANCZOS

    def _filter(self, event=None):
        self.canvas.resampling_quality = self._quality()
        self.canvas._update_display()

    def fit(self):
        self.job = None
        self.canvas.set_image_fit_to_view(self.image)

    def one(self):
        self.canvas.set_view(1., (self.canvas.winfo_width()-self.image.width)//2,
                             (self.canvas.winfo_height()-self.image.height)//2)

    def quality(self):
        return show_quality(self.window, self.owner.ui, self.payload["procedural_quality"],
                            self.payload.get("procedural_base_quality"))

    def close(self):
        if self.job:
            self.frame.after_cancel(self.job)
        self.canvas._cancel_zoom_animation()
        self.canvas._cancel_deferred_display()
        self.canvas._cancel_final_quality_display()
        self.frame.destroy()
        self.owner.inspection = None
        self.window.attributes("-fullscreen", False)
        state, geometry, focus = self.saved
        self.window.state(state)
        if state == "normal":
            self.window.geometry(geometry)
        self.owner.shell.grid()
        if focus is not None and focus.winfo_exists():
            focus.focus_set()
        self.owner._preview_resized()
