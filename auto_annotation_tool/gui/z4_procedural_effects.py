"""Translate a positive effect share to the immutable PZ1 clean-percent contract."""
import tkinter as tk
from tkinter import ttk

from . import z4_effects_ui as ui
from .z4_pz1_copy import EFFECTS as E
from .z4_pz1_help import px, status
from .form_scroll import FormScroll


def totals(rows):
    return "    ·    ".join(f"{role} {effects}/{total}" for role, _, effects, total in rows)


class EffectScope(ttk.Frame):
    """The generator owns clean/variants. The editor uses a private draft pair."""
    def __init__(self, parent, app, clean, variants, *, compact=False):
        super().__init__(parent)
        self.clean, self.variants = clean, variants
        self.mode = tk.StringVar(self)
        self.share = tk.StringVar(self)
        self.partial = 50
        self._sync = False
        gap = px(self, 8)
        labels = (("all", E["all_plates"]), ("part", E["some_plates"]), ("off", E["plain_plates"]))
        self.columnconfigure(1, weight=1)
        title = ttk.Frame(self)
        title.grid(row=0, column=0, sticky="w", padx=(0, gap))
        ttk.Label(title, text=E["E05"], font=app.bold).grid(row=0, column=0)
        ui.hint(title, app, "E05").grid(row=0, column=1, padx=(gap, 0))
        ui.toolbar_theme(self, app)
        self.choices = ui.segments(self, self.mode, labels, self._choose)
        self.choices.grid(row=1 if compact else 0, column=0 if compact else 1,
                          columnspan=3 if compact else 1, sticky="ew", pady=(gap//2 if compact else 0, 0))
        for col in range(3):
            self.choices.columnconfigure(col, minsize=app.bold.measure(E["all_plates"])+gap)
        fields = ttk.Frame(self)
        fields.grid(row=2 if compact else 0, column=0 if compact else 2, columnspan=3 if compact else 1,
                    sticky="ew", padx=(0 if compact else gap, 0), pady=(gap//2 if compact else 0, 0))
        self.percent_field = ttk.Spinbox(fields, from_=1, to=99, width=5, justify="right",
                                         textvariable=self.share)
        self.percent_field.grid(row=0, column=0, sticky="e")
        ttk.Label(fields, text="%").grid(row=0, column=1, padx=(gap//2, gap))
        fields.columnconfigure(2, weight=1)
        ttk.Label(fields, text=E["E06"]).grid(row=0, column=2, sticky="e")
        ui.hint(fields, app, "E06").grid(row=0, column=3, padx=gap)
        self.variant_field = ttk.Spinbox(fields, from_=1, to=20, width=5, justify="right",
                                         textvariable=variants)
        self.variant_field.grid(row=0, column=4, sticky="e")
        ui.watch_value(self, clean, self._restore)
        ui.watch_value(self, self.share, self._edited)
        self._restore()

    def _restore(self, *_):
        if self._sync:
            return
        try:
            value = 100-int(self.clean.get())
        except (ValueError, tk.TclError):
            return
        self._sync = True
        try:
            self.mode.set("off" if value == 0 else "all" if value == 100 else "part")
            self.share.set(str(value))
            if 0 < value < 100:
                self.partial = value
            self.percent_field.state(["!disabled" if self.mode.get()=="part" else "disabled"])
            self.variant_field.state(["!disabled" if value else "disabled"])
        finally:
            self._sync = False

    def _choose(self):
        if self.mode.get() == "off":
            try:
                if not 1 <= int(self.variants.get()) <= 20:
                    raise ValueError
            except (ValueError, tk.TclError):
                self.variants.set(1)
        self.clean.set({"off":100, "all":0, "part":100-self.partial}[self.mode.get()])

    def _edited(self, *_):
        if self._sync:
            return
        value = self.share.get()
        valid = value.isascii() and value.isdecimal() and len(value)<=2 and 0<int(value)<100
        self._sync = True
        try:
            if valid:
                self.partial = int(value)
            self.clean.set(100-self.partial if valid else "")
        finally:
            self._sync = False

    def propose(self):
        if self.mode.get() == "off":
            self.variants.set(1)
            self.clean.set(0)

    def destroy(self):
        # The generator may still be referenced by an outstanding render.
        # Release both local and shared Tk variables here, on the UI thread.
        super().destroy()
        self.mode = self.share = self.clean = self.variants = None


def editor_controls(editor, parent, gap):
    draft, app = editor._procedural_settings, editor.ui
    settings = ttk.Frame(parent)
    settings.grid(row=0, column=0, columnspan=5, sticky="ew", pady=(0, gap))
    settings.columnconfigure(0, weight=1)
    editor._material_fields = {key:tk.StringVar(settings, str(draft[key]))
                               for key in ("clean_percent", "variants")}
    clean, variants = editor._material_fields.values()
    editor.effect_scope_control = EffectScope(settings, app, clean, variants)
    editor.effect_scope_control.grid(row=0, column=0, columnspan=2, sticky="ew")
    footer = ui.line_host(settings)
    footer.grid(row=1, column=0, sticky="ew", pady=(gap//2, 0))
    editor.material_balance = ttk.Label(footer, width=1, anchor="w", font=app.bold)
    editor.material_balance.grid(sticky="ew")
    editor._balance_text = ""
    recovery = ui.button(settings, app, E["one_variant"], lambda: variants.set("1"))
    recovery.grid(row=1, column=1, sticky="e", padx=(gap, 0))
    editor.single_variant = recovery
    FormScroll(settings)

    def refresh(*_):
        if getattr(editor,"_effect_picker",None):
            editor._effect_picker.refresh()
            return
        rows, error, fixable = [], "", False
        try:
            percent, count = int(clean.get()), int(variants.get())
            if not 0 <= percent <= 100 or not 1 <= count <= 20:
                raise ValueError
        except ValueError:
            error, percent = E["range_error"], None
        else:
            try:
                rows = ui.plan_rows(draft, percent, count)
            except ValueError as exc:
                error = str(exc)
                if count != 1 and percent != 100:
                    try:
                        ui.plan_rows(draft, percent, 1)
                    except ValueError:
                        pass
                    else:
                        fixable = True
        recovery.grid() if fixable else recovery.grid_remove()
        effect_count = sum(r[2] for r in rows)
        planned = sum(r[3] for r in rows)
        disabled = percent == 100
        empty = planned and not disabled and not effect_count
        editor._material_error = error or (E["no_variants"] if empty else "")
        notice = E["uncorrected"] if disabled else E["no_variants"] if empty else E["rejection_plan"]
        status(editor.clean_notice, "warning" if disabled or empty or error else "info", notice, app)
        detail = error or ui.plan_summary(draft, percent, count)
        editor._balance_text = detail + "   ·   " + notice
        message = E["bad_variants"] if fixable else error
        editor.material_balance.configure(text=message or E["before_quality"] + "    " + totals(rows))
        if hasattr(editor, "_status_detail"):
            editor._status_detail.configure(text=editor._balance_text)
        if hasattr(editor, "apply_button"):
            editor.apply_button.configure(text=E["keep_plain" if disabled else "apply_effects"])
            ok = not error and not empty
            editor.apply_button.state(["!disabled" if ok else "disabled"])

    editor.refresh_material = refresh
    for variable in (clean, variants):
        ui.watch_value(settings, variable, refresh)
    refresh()
