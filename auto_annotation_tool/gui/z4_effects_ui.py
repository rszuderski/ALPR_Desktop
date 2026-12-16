"""Presentation helpers shared by the two PZ1 effect dialogs. No render jobs."""
import math
from types import SimpleNamespace
import tkinter as tk
from tkinter import font as tkfont, ttk

from . import z4_pz1_help as help_ui
from .z4_pz1_help import px
from .z4_pz1_copy import EFFECTS as E, EFFECT_HELP, EFFECT_EXAMPLE

TOOLBOX_ICONS = dict(geometry="move", color="palette", weather="cloud-rain", material="layers",
                     atmosphere="layers", glass="droplets", optics="focus", relief="scan-line",
                     dirt="droplets", illumination="sun", sensor="camera", mounts="wrench", wind="wind")


class DialogStyle:
    """Read the active ttk theme even when an editor is opened without a tab."""
    def __init__(self, window):
        self.style = ttk.Style(window)
        self.window = window
        self.bold = tkfont.nametofont("TkDefaultFont", root=window).copy()
        self.bold.configure(weight="bold")
        self.title = self.bold.copy()
        self.title.configure(size=self.bold.cget("size") + 2)

    @property
    def palette(self):
        fg = self.style.lookup("TLabel", "foreground") or self.window.option_get("foreground", "Label") or "SystemWindowText"
        bg = self.style.lookup("TFrame", "background") or self.window.cget("background")
        # Windows theme names such as SystemWindowText are resolved by Tk.
        def rgb(value):
            return "#" + "".join(f"{part//257:02x}" for part in self.window.winfo_rgb(value))
        return {"fg": rgb(fg), "bg": bg, "panel": bg, "muted": rgb(fg),
                "warning": rgb(self.style.lookup("PanelStatusWarning.TLabel", "foreground") or fg)}


def hint(parent, app, key, *, title=None, text=None, details=None, scene_key=None):
    """Use the same focus, grab, tooltip and saved examples as PZ1."""
    title = title or E[key]
    text = text or EFFECT_HELP[key]

    def show(anchor):
        win, body = help_ui.card(anchor, title, scrollable=True)
        help_ui.paragraph(body, text() if callable(text) else text)
        if scene_key:
            if scene_key.startswith("mt_"):
                from .z4_mt_scene_ui import illustrate
            else:
                from .z4_plate_scene_ui import illustrate
            illustrate(body, app, scene_key, describe=callable(text))
        if key in ("E05", "E06"):
            help_ui.thumbnails(body, app, procedural_only=True)
            help_ui.paragraph(body, EFFECT_EXAMPLE)
        elif key in ("E01", "E03", "E11"):
            help_ui.mt_example(body, app)
        if key == "E03":
            help_ui.paragraph(body, EFFECT_HELP["E11"])
            help_ui.paragraph(body, "„Zastosuj” przenosi ustawienia do edytora i zamyka okno zmienności.")
        if details:
            help_ui.paragraph(body, details() if callable(details) else details)
        win.show_card()
        return win

    return help_ui.Hint(parent, SimpleNamespace(app=app), key, general=key in ("E01", "E03"),
                        command=show, tip_text=title if callable(text) else text)


def button(parent, app, text, command, icon=None, **options):
    control = ttk.Button(parent, text=text, command=command, **options)
    if icon:
        help_ui.decorate(control, icon, app, 16)

    def invoke(event):
        control.invoke()
        return "break"
    control.bind("<Return>", invoke)
    control.bind("<KP_Enter>", invoke)
    return control


def details_area(parent, app, row, columns, gap):
    """Keep resource and backend details outside the editor's size negotiation."""
    from .form_scroll import FormScroll
    window = parent.winfo_toplevel()
    panel = tk.Toplevel(window)
    panel.withdraw()
    panel.title("Dane techniczne")
    panel.transient(window)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(1, weight=1)
    header = ttk.Frame(panel)
    header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=gap, pady=gap)
    ttk.Label(header, text="Dane techniczne", font=app.bold).pack(side="left")
    panel.dismiss = ttk.Button(header, text="Zamknij")
    panel.dismiss.pack(side="right")
    canvas = tk.Canvas(panel, width=1, height=1, highlightthickness=0, bd=0,
                       background=app.palette["bg"], takefocus=False)
    canvas.grid(row=1, column=0, sticky="nsew", padx=gap, pady=(0, gap))
    scrollbar = ttk.Scrollbar(panel, orient="vertical", command=canvas.yview)
    scrollbar.grid(row=1, column=1, sticky="ns", pady=(0, gap))
    canvas.configure(yscrollcommand=scrollbar.set)
    lines = ttk.Frame(canvas)
    lines.columnconfigure(0, weight=1)
    slot = canvas.create_window(0, 0, window=lines, anchor="nw")
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(slot, width=e.width))
    lines.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    scroll = FormScroll(panel, canvas)
    lines.bind("<Map>", lambda _: scroll.attach(), add="+")
    return panel, lines


def disclosure(parent, app, panel):
    from .z4_dialog_geometry import fit_dialog
    previous = None

    def close(event=None):
        if panel.grab_current() is panel:
            panel.grab_release()
        panel.withdraw()
        if previous is not None and previous.winfo_exists():
            previous.grab_set()
        control.focus_set()
        return "break"

    def toggle():
        nonlocal previous
        if panel.winfo_viewable():
            return close()
        previous = parent.grab_current()
        panel.deiconify()
        fit_dialog(panel, parent.winfo_toplevel(), width=px(parent, 680), height=px(parent, 300))
        panel.grab_set()
        panel.dismiss.focus_set()

    control = button(parent, app, "Dane techniczne", toggle, "info")
    panel.protocol("WM_DELETE_WINDOW", close)
    panel.bind("<Escape>", close)
    panel.dismiss.configure(command=close)
    return control


def line_host(parent, lines=1):
    """Fixed height at the current font size, independent of the current text."""
    height = tkfont.nametofont("TkDefaultFont", root=parent).metrics("linespace")
    frame = ttk.Frame(parent, width=1, height=lines * height + px(parent, 6))
    frame.grid_propagate(False)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    return frame


def watch_value(owner, variable, changed):
    """Keep only this widget's Tcl variable callbacks alive until it closes."""
    if not hasattr(owner, "_effect_traces"):
        owner._effect_traces = []

        def detach(event):
            if event.widget is not owner:
                return
            for value, name in owner._effect_traces:
                try:
                    value.trace_remove("write", name)
                except tk.TclError:
                    pass
            owner._effect_traces.clear()

        owner.bind("<Destroy>", detach, add="+")
    owner._effect_traces.append((variable, variable.trace_add("write", changed)))


def memory(label, app, snapshot):
    percent = snapshot.get("ram_percent")
    available = snapshot.get("ram_available_mib")
    if snapshot.get("stale") or percent is None or available is None:
        message = ""
    elif percent >= 88:
        message = E["E14"].format(n=available)
    elif getattr(label, "_memory_notice", "") and percent >= 85:
        message = E["ram_recovery"].format(percent=percent, n=available)
    else:
        message = ""
    if getattr(label, "_memory_notice", None) == message:
        return
    label._memory_notice = message
    if message:
        help_ui.status(label, "warning", message, app)
        label.grid()
    else:
        label.grid_remove()


def verdict_text(report,accepted):
    if not accepted:
        return E["rejected"]
    return E["geometry_ok"] if (report or {}).get("enforcement")=="geometry" else E["qualified"]


def image_status(payload, scale=None, *, original=False, scene=False):
    """Keep the rendered grid, delivered pixels, and current view distinct."""
    geometry = payload.get("geometry") or {}
    raster = geometry.get("procedural_rasterization") or {}
    parts = [E["scene_view"]] if scene else []
    def dimensions(size):
        return "×".join(map(str, size))
    result = payload.get("full_raster_size") if original else payload.get("full_output_size")
    if result:
        parts.append(E["output"].format(size=dimensions(result)))
    if raster.get("working_size") and not original:
        parts.append(E["render"].format(size=dimensions(raster["working_size"])))
    if scale and not scene:
        parts.append(f"{scale*100:.0f}%")
    if payload.get("procedural_quality"):
        if original:
            accepted = (payload.get("procedural_base_quality") or {}).get("status")
            parts.append(verdict_text(payload.get("procedural_base_quality"),accepted=="qualified") if accepted else E["missing_quality"])
        elif not scene:
            parts.append(verdict_text(payload.get("procedural_quality"),payload.get("train_qualified")))
    return " · ".join(parts)


class PresetActions(ttk.Frame):
    """Same two entry points in PZ1 and in the generator's recipe panel."""
    def __init__(self, parent, app, create, select):
        super().__init__(parent)
        self.gap = px(self, 8)
        self.create = ttk.Button(self, text=E['create_effects'], command=create, takefocus=True)
        self.select = ttk.Button(self, text=E['select_presets'], command=select, takefocus=True)
        for action, icon in ((self.create, 'effects'), (self.select, 'pick')):
            help_ui.decorate(action, icon, app)
            action.bind('<Return>', lambda e: (e.widget.invoke(), 'break')[1])
        self.columnconfigure(0, weight=1, uniform='presets')
        self.create.grid(row=0, column=0, sticky='ew')
        self.select.grid(row=1, column=0, sticky='ew', pady=(self.gap, 0))
        self.stacked = True
        self.bind('<Configure>', self._fit)

    def _fit(self, event):
        width = max(self.create.winfo_reqwidth(), self.select.winfo_reqwidth())
        stacked = event.width < 2*width+self.gap
        if stacked == self.stacked:
            return
        self.stacked = stacked
        self.columnconfigure(1, weight=int(not stacked), uniform='' if stacked else 'presets')
        self.create.grid_configure(padx=(0, 0 if stacked else self.gap//2))
        self.select.grid_configure(row=int(stacked), column=int(not stacked),
                                   padx=(0 if stacked else self.gap//2, 0),
                                   pady=(self.gap if stacked else 0, 0))


def wrap(label, margin=4):
    def resize(event):
        width = max(80, event.width - margin)
        if str(label.cget("wraplength")) != str(width):
            label.configure(wraplength=width)
    label.bind("<Configure>", resize, add="+")


def segments(parent,variable,options,command):
    """Equal, fixed targets using the application's selected tool style."""
    bar = ttk.Frame(parent)
    bar.rowconfigure(0,minsize=px(parent,32))
    bar.items = {}
    for i,(key,label) in enumerate(options):
        bar.columnconfigure(i,weight=1,uniform="segment")
        button = ttk.Radiobutton(bar,text=label,style="Effect.Toolbutton",value=key,
                                 variable=variable,width=1,command=command,takefocus=True)
        button.grid(row=0,column=i,sticky="nsew",padx=(px(parent,4) if i else 0,0))
        button.bind("<Return>",lambda event: (event.widget.invoke(),"break")[1])
        bar.items[key] = button
    return bar


def switch(parent,**options):
    """Use native checkbox traversal with an indicator matched to the font."""
    style = ttk.Style(parent)
    name = "Effect.TCheckbutton"
    if not getattr(parent.winfo_toplevel(),"_effect_switch_ready",False):
        # Reuse Tk's native tick, preserving the app theme's labels,
        # traversal, hover and focus ring.
        if "alt" in style.theme_names():
            indicator = "Effect.Tick.indicator"
            if indicator not in style.element_names():
                style.element_create(indicator,"from","alt","Checkbutton.indicator")
            def elements(layout):
                result = []
                for key,config in layout:
                    if "children" in config:
                        config = dict(config,children=elements(config["children"]))
                    result.append((indicator if key.endswith(".indicator") else key,config))
                return result
            style.layout(name,elements(style.layout("TCheckbutton")))
        style.configure(name,indicatorsize=px(parent,15),indicatormargin=(0,0,px(parent,6),0),
                        padding=(0,px(parent,4)),indicatorcolor=style.lookup("TEntry","fieldbackground"))
        parent.winfo_toplevel()._effect_switch_ready = True
    return ttk.Checkbutton(parent,style=name,**options)


def source_sample(parent,channels,maximum):
    """Actual source RGB. Changing the colour cannot change row geometry."""
    swatch = tk.Frame(parent,width=px(parent,42),height=px(parent,14),highlightthickness=1,
                      highlightbackground=ttk.Style(parent).lookup("TEntry","bordercolor") or "#808080")
    def update(*_):
        values = [round(min(1.,max(0.,v.get()/maximum))*255) for v in channels]
        swatch.configure(background="#%02x%02x%02x" % tuple(values))
    for var in channels:
        watch_value(swatch,var,update)
    update()
    return swatch


def source_status(button,key,variable,*,multiline=False):
    """Keep the state readable independently of the selected channel."""
    def update(*_):
        status = E["on" if variable.get() else "off"]
        button.configure(text=f"{key}\n{status}" if multiline else f"{key}  ·  {status}")
    watch_value(button,variable,update)
    update()


def temperature_sample(parent, warmth, strength, controls):
    from ..synthetic_plates.plate_optics import base_light
    row = ttk.Frame(parent)
    row.grid(row=1,column=0,columnspan=3,sticky="ew",pady=(px(parent,3),0))
    row.columnconfigure(1,weight=1)
    left = ttk.Label(row,text=E["cool"],style="Effect.Value.TLabel")
    left.grid(row=0,column=0,sticky="w")
    right = ttk.Label(row,text=E["warm"],style="Effect.Value.TLabel")
    right.grid(row=0,column=2,sticky="e")
    swatch = tk.Frame(row,height=px(row,13),highlightthickness=1,
                      highlightbackground=ttk.Style(row).lookup("TEntry","bordercolor") or "#808080")
    swatch.grid(row=0,column=1,sticky="ew",padx=px(row,8))
    def update(*_):
        active = float(strength.get())>0.
        for w in (*controls,left,right):
            w.state(["!disabled" if active else "disabled"])
        tint,_ = base_light(warmth.get(),strength.get())
        swatch.configure(background="#%02x%02x%02x" % tuple(round(255*math.sqrt(c)) for c in tint)
                         if active else ttk.Style(row).lookup("TFrame","background"))
    for var in (warmth,strength):
        watch_value(row,var,update)
    update()


def number(parent, variable, start, end, step, formatter, *, enabled=True, changed=None):
    """Keep transient text out of numeric Tk variables until the user commits."""
    value = tk.StringVar(parent)
    field = ttk.Entry(parent, width=8, justify="right", textvariable=value)

    def sync(*_):
        try:
            value.set(formatter(variable.get(), step).replace(".", ","))
        except (tk.TclError, ValueError):
            return
        field.state(["!invalid"])

    def commit(event):
        try:
            raw = float(value.get().strip().replace(",", "."))
            if not math.isfinite(raw) or not min(start, end) <= raw <= max(start, end):
                raise ValueError
        except ValueError:
            if event.keysym == "Return":
                field.state(["invalid"])
                field.selection_range(0, "end")
                field.bell()
            else:
                sync()
            return "break"
        if value.get() != formatter(variable.get(), step).replace(".", ","):
            result = round(round(raw / step) * step, 8) if step else raw
            result = max(min(start, end), min(max(start, end), result))
            if variable.get() != result:
                variable.set(int(result) if isinstance(variable, tk.IntVar) else result)
                if changed:
                    changed()
        sync()
        return "break"

    sync()
    token = variable.trace_add("write", sync)
    field.bind("<Destroy>", lambda _: variable.trace_remove("write", token))
    field.bind("<Return>", commit)
    field.bind("<KP_Enter>", commit)
    field.bind("<FocusOut>", commit)
    field.bind("<Escape>", lambda _: (sync(), "break")[1])
    if not enabled:
        field.state(["disabled"])
    return field


def plan_rows(draft, percent, variants):
    """Fit the existing role counts separately, exactly like the generator."""
    from ..training.pz1_image_count import fit_image_count, image_count
    from ..training.pz1_material_recipe import effect_counts

    config = dict(entries=draft["entries"], clean_percent=percent, variants=variants)
    rows = []
    for role, value in draft.get("counts", {}).items():
        if value is None:
            fitted = config
        else:
            try:
                requested = image_count(value)
                if not requested:
                    rows.append((role.upper(), 0, 0, 0))
                    continue
                fitted = fit_image_count(config, requested)
            except ValueError as exc:
                raise ValueError(f"{role.upper()} — {exc}") from exc
        bases = sum(row["count"] for row in fitted["entries"])
        rows.append((role.upper(), bases, *effect_counts(fitted)))
    return rows


def plan_summary(draft, percent, variants):
    try:
        rows = plan_rows(draft, percent, variants)
    except ValueError as exc:
        return str(exc)
    result = []
    for role, bases, generated, attempts in rows:
        if not attempts:
            result.append(f"{role}  0")
            continue
        def unit(n, one, few, many):
            return one if n == 1 else few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many
        result.append(f"{role.upper()}   {bases} {unit(bases, 'baza', 'bazy', 'baz')} · "
                      f"{generated} {unit(generated, 'wariant', 'warianty', 'wariantów')} · "
                      f"maks. {attempts} {unit(attempts, 'próba', 'próby', 'prób')}")
    return "      /      ".join(result)

class EffectTool(ttk.Button):
    """Fixed touch target for an upstream Lucide asset, or the 1:1 label."""
    def __init__(self, parent, owner, icon, title, action):
        self.owner = owner
        self.title = title
        self.kind = icon
        self.size_px = px(parent, 36)
        super().__init__(parent, text=title, takefocus=True, command=action, style="Effect.Toolbutton")
        for seq in ("<Return>", "<KP_Enter>", "<space>"):
            self.bind(seq, self._invoke)
        for seq in ("<FocusIn>", "<Enter>"):
            self.bind(seq, self._tip)
        for seq in ("<FocusOut>", "<Leave>", "<Destroy>"):
            self.bind(seq, lambda e=None: owner._hide_inspector_tooltip(), add="+")
        self.bind("<<ThemeChanged>>", self._paint, add="+")
        self._paint()

    def _invoke(self, event):
        self.invoke()
        return "break"

    def _tip(self, event):
        self.owner._schedule_inspector_tooltip(self, self.title)

    def update_state(self, selected=False, disabled=False, *, title=None, icon=None):
        state = (selected, disabled, title, icon)
        if state == getattr(self, "_last_state", None):
            return
        self._last_state = state
        self.title = title or self.title
        self.kind = icon or self.kind
        self.state(["selected" if selected else "!selected", "disabled" if disabled else "!disabled"])
        self._paint()

    def _paint(self, event=None):
        if self.kind:
            style = self.owner.ui.style
            color = style.lookup("Effect.Toolbutton", "foreground", self.state()) or self.owner.ui.palette["fg"]
            color = "#" + "".join(f"{n//257:02x}" for n in self.winfo_rgb(color))
            self.icon = help_ui.IconManager.get_image(self.kind, 20, master=self, color=color)
            self.configure(image=self.icon, text=self.title, compound="image")
        else:
            self.configure(text="1:1", width=1)


def toolbar_theme(parent, app):
    style = app.style
    def apply(event=None):
        fg, bg = app.palette["fg"], app.palette["bg"]
        accent = style.lookup("PanelStatusSuccess.TLabel", "foreground") or fg
        hover = style.lookup("TButton", "background", ("active",)) or bg
        disabled = style.lookup("TButton", "foreground", ("disabled",)) or fg
        colors = (fg,bg,accent,hover,disabled)
        if colors == getattr(parent, "_tool_colors", None):
            return
        parent._tool_colors = colors
        style.map("Effect.Value.TLabel",background=[("disabled",bg)],foreground=[("disabled",disabled)])
        style.configure("Effect.Toolbutton", background=bg, foreground=fg, anchor="center",
                        borderwidth=1, padding=0, relief="flat", font="TkDefaultFont")
        style.map("Effect.Toolbutton", background=[("selected",accent),("active",hover),("focus",hover)],
                  foreground=[("disabled",disabled),("selected",bg)],
                  relief=[("pressed","sunken"),("selected","sunken"),("focus","solid")])
    apply()
    parent.bind("<<ThemeChanged>>", apply, add="+")
