"""Regression: both native Scale implementations use the same inspector callbacks."""
import os
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk

import pytest
from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal


@pytest.mark.parametrize('kind', ['tk', 'ttk'])
def test_inspector_scale_state(kind):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        if os.environ.get('ALPR_REQUIRE_TK') == '1':
            pytest.fail(f'Tk required for local acceptance: {exc}')
        pytest.skip(str(exc))
    try:
        root.geometry('320x140')
        var = tk.DoubleVar(master=root, value=0.25)
        widget = (tk.Scale if kind == 'tk' else ttk.Scale)(
            root, orient='horizontal', from_=0, to=1, variable=var, length=200)
        widget.pack(fill='x')
        label = ttk.Label(root)
        label.pack()
        root.update()
        calls = []
        errors = []
        root.report_callback_exception = lambda *exc: errors.append(exc)
        host = SimpleNamespace(_inspector_scale_drag_active=False,
            _begin_canvas_live_edit=lambda: calls.append('begin'),
            _end_canvas_live_edit=lambda **kw: calls.append('end'),
            _format_toolbox_value=lambda value, step: str(value))
        Step4AugmentationModal._bind_inspector_scale_click(host, widget, var, label, 0, 1, .01)
        def gesture():
            widget.event_generate('<Button-1>', x=30, y=8)
            root.update()
            widget.event_generate('<B1-Motion>', x=int(widget.winfo_width()*.8), y=8)
            root.update()
            widget.event_generate('<ButtonRelease-1>', x=int(widget.winfo_width()*.8), y=8)
            root.update()
        if kind == 'tk': widget.configure(state='disabled')
        else: widget.state(['disabled'])
        before = var.get()
        gesture()
        assert var.get() == before and not calls and not errors
        if kind == 'tk': widget.configure(state='normal')
        else: widget.state(['!disabled'])
        gesture()
        assert not errors, errors
        assert var.get() >= .65
        assert calls == ['begin', 'end']
        assert not host._inspector_scale_drag_active
        assert widget.grab_current() is None
    finally:
        root.destroy()
