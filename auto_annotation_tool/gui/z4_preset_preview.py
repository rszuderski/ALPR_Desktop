"""Pinned comparison of one procedural source and one preset, outside the scrolling rows."""
from time import perf_counter
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from . import z4_effects_ui as ui
from .z4_pz1_copy import EFFECTS as E
from .z4_pz1_help import px


def fit(source, box):
    factor = min(limit / length for length, limit in zip(source, box))
    return tuple(max(1, round(length * factor)) for length in source)


class PlateComparison(ttk.Frame):
    """Animate only the two display rasters. Never submit rendering work from a frame."""
    def __init__(self, picker, source):
        super().__init__(picker.frame)
        self.picker = picker
        self.source = source
        self.entry = None
        self.effect = None
        self.progress = self.target = 0.
        self.job = None
        self.images = [None, None]
        self._raster_keys = [None, None]
        self.gap = gap = picker.gap
        for i in range(2):
            self.columnconfigure(i, weight=1, uniform='plate')
        self.heading = ttk.Frame(self)
        self.heading.grid(row=0, column=0, columnspan=2)
        ttk.Label(self.heading, text='TRAIN' if getattr(picker,'frames',False) else E['crop_source' if picker.crops else 'plain_plates'], font=picker.app.bold).grid(row=0, column=0)
        self.shuffle = ui.EffectTool(self.heading, picker.owner, 'shuffle', 'Losuj' if getattr(picker,'frames',False) else E['draw_plate'], picker.draw_plate)
        self.shuffle.grid(row=0, column=1, padx=(gap, 0), ipadx=gap//2, ipady=gap//2)
        self.shuffle.update_state(disabled=(len(picker.owner.sample_images)<2 if picker.crops else
                                            not callable(getattr(picker.owner._preview_renderer,'draw_plate',None))))
        self.title = ttk.Label(self, font=picker.app.bold, width=1, anchor='center')
        ui.wrap(self.title)
        self.canvas = c = tk.Canvas(self, width=1, height=px(self, 80), bd=0, highlightthickness=0,
                                    bg=picker.app.palette['bg'], takefocus=True)
        c.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(gap//3, gap//2))
        for event in ('<Button-1>','<Return>','<KP_Enter>','<space>'):
            c.bind(event,lambda _:picker.open_gallery())
        c.bind('<Enter>',lambda _:picker.owner._schedule_inspector_tooltip(c,E['E11']) if picker.gallery_entry() else None)
        c.bind('<Leave>',lambda _:picker.owner._hide_inspector_tooltip())
        self.items = [c.create_image(0, 0) for _ in range(2)]
        self.note = c.create_text(0, 0, fill=picker.app.palette['fg'], justify='center')
        ttk.Separator(self).grid(row=2, column=0, columnspan=2, sticky='ew')
        picker.frame.bind('<Configure>', self._resize, add='+')
        c.bind('<Configure>', self._paint)
        c.bind('<Map>', self._mapped)
        c.bind('<<ThemeChanged>>', self._theme)
        self.bind('<Destroy>', self._stop)

    def _theme(self, event):
        colors = self.picker.app.palette
        self.canvas.configure(bg=colors['bg'])
        self.canvas.itemconfigure(self.note, fill=colors['fg'])

    def _resize(self, event):
        # Keep the row under the pointer stationary when toggling the dice.
        # Reserve enough room for the controls and at least one full row.
        available = event.height - px(self, 429)
        height = max(px(self, 60), min(available, round(event.height*.23), px(self, 168)))
        if self.source:
            height = min(height, round(event.width*.49*self.source.height/self.source.width))
        if int(self.canvas.cget('height')) != height:
            self.canvas.configure(height=max(1, height))

    def show(self, entry):
        if entry is self.entry:
            return
        self.entry = entry
        self.canvas.configure(cursor='hand2' if entry else '')
        self.heading.grid_configure(columnspan=1 if entry else 2)
        if entry:
            self.title.grid(row=0, column=1, sticky='ew', padx=self.gap)
        else:
            self.title.grid_remove()
        self.target = float(entry is not None)
        self.start = self.progress
        self._stop()
        self.refresh()
        if self.canvas.winfo_ismapped() and self.start != self.target:
            self.job = self.after_idle(self._begin)

    def _mapped(self, event):
        if self.job is None and self.target != self.progress:
            self.job = self.after_idle(self._begin)

    def _begin(self):
        self.started = perf_counter()
        self._tick()

    def refresh(self):
        self.canvas.configure(cursor='hand2' if self.picker.gallery_entry() else '')
        entry = self.entry
        if entry:
            self.title.configure(text=entry.caption.get().strip() or E['preset_name'])
        image = entry.preview if entry else self.effect if self.progress else None
        if image is not self.effect:
            self.effect = image
            self._paint()
        note = ''
        if entry and image is None:
            note = entry.picture.cget('text') or E['preview_wait']
        self.canvas.itemconfigure(self.note, text=note)

    def replace_source(self, source):
        self.source = source
        self.refresh()
        self._paint()

    def _stop(self, event=None):
        if self.job is not None:
            self.after_cancel(self.job)
            self.job = None

    def _tick(self):
        self.job = None
        t = min(1., (perf_counter()-self.started)/.22)
        self.progress = self.start + (self.target-self.start)*t*t*(3-2*t)
        if t == 1:
            self.progress = self.target
            if not self.entry:
                self.effect = None
        self._paint()
        self.picker.deviation.position()
        if t < 1 and self.start != self.target:
            self.job = self.after(15, self._tick)

    def _paint(self, event=None):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        if w <= 4*self.gap or h < 2:
            return
        p = self.progress
        box = (w/2-self.gap*2, h)
        c.coords(self.note, w*.75, h/2)
        c.itemconfigure(self.note, width=box[0])
        for i, image in enumerate((self.source, self.effect)):
            if image is None:
                c.itemconfigure(self.items[i], image='')
                self.images[i] = self._raster_keys[i] = None
                continue
            cx = w*(1.17-.42*p) if i else w*(.5-.25*p)
            c.coords(self.items[i], round(cx), round(h/2))
            scale = (.55+.45*p) if i else (.72+.28*p)
            size = fit(image.size, (box[0]*scale, box[1]*scale))
            final = p == self.target
            key = image, size, final
            old = self._raster_keys[i]
            if old and old[0] is image and old[1:] == key[1:]:
                continue
            method = Image.Resampling.LANCZOS if final else Image.Resampling.BILINEAR
            photo = ImageTk.PhotoImage(image.resize(size, method), master=c)
            c.itemconfigure(self.items[i], image=photo)
            self.images[i], self._raster_keys[i] = photo, key
