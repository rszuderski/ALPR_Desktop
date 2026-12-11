"""Native Listbox selection and scrolling with separately colored filenames.

Only visible rows are painted. The native widget remains the source of truth
for indices, selection, bindings and scrollbars, including bulk selection.
"""

import tkinter as tk
import tkinter.font as tkfont

from .z2_inline_hud import fit_text


def column_widths(width, weights, minimums=None):
    """Keep ordinals and destinations legible before sharing flexible space."""
    sizes=[width*w/sum(weights) for w in weights]
    if not minimums:return sizes
    fixed={}
    while True:
        remaining=max(0,width-sum(fixed.values()))
        flexible=sum(w for i,w in enumerate(weights) if i not in fixed)
        sizes=[fixed[i] if i in fixed else remaining*w/flexible if flexible else 0
               for i,w in enumerate(weights)]
        constrained={i:float(v) for i,v in enumerate(minimums)
                     if i not in fixed and v and sizes[i]<v}
        if not constrained:return sizes
        fixed.update(constrained)


class ImageListbox(tk.Listbox):
    def __init__(self, master, *, owner, **kwargs):
        super().__init__(master, **kwargs)
        self.owner = owner
        self._paint_job = None
        self._row_font = None
        self._column_provider = None
        self._column_offset=0
        self._column_width_values=None
        self._column_header=None
        self._surface = tk.Canvas(self, borderwidth=0, highlightthickness=0, takefocus=0)
        self._surface.place(x=0, y=0, relwidth=1, relheight=1)
        # Forward pointer events exactly once, to the native list and its existing
        # application bindings. Keyboard focus stays on the Listbox itself.
        self._surface.bindtags((str(self._surface),))
        events = ["<Motion>", "<Enter>", "<Leave>", "<MouseWheel>"]
        events += [f"<{kind}-{button}>" for kind in ("ButtonPress", "ButtonRelease")
                   for button in range(1, 6)]
        for sequence in events:
            self._surface.bind(sequence, lambda event, seq=sequence: self._forward(seq, event))
        self.bind("<Configure>", self._queue_paint, add="+")
        self.bind("<Destroy>", self._destroy_painter, add="+")
        # Observe Tcl-level mutations too (native keyboard bindings and the fast
        # selection-clear path bypass Python method overrides).
        self._native_command = self._w + "_native"
        self.tk.call("rename", self._w, self._native_command)
        self.tk.createcommand(self._w, self._dispatch)
        self._queue_paint()

    def _dispatch(self, *args):
        result = self.tk.call(self._native_command, *args)
        command = args[0] if args else ""
        if (command in ("insert", "delete", "activate", "see", "scan")
                or command in ("xview", "yview") and len(args) > 1
                or command in ("configure", "config") and len(args) > 2
                or command in ("itemconfigure", "itemconfig") and len(args) > 3
                or command == "selection" and len(args) > 1 and args[1] != "includes"):
            self._queue_paint()
        return result

    def _forward(self, sequence, event):
        if sequence=='<Motion>' and self._column_provider is not None:
            self._column_tooltip(event)
        elif sequence=='<Leave>' or sequence.startswith('<ButtonPress'):
            app=getattr(self.owner,'app',None)
            if app is not None:
                from .app_tooltips import hide_simple_tooltip
                hide_simple_tooltip(app)
            self._last_cell_tooltip=None
        options = dict(x=event.x, y=event.y, rootx=event.x_root, rooty=event.y_root,
                       state=event.state, time=event.time)
        if sequence == "<MouseWheel>":
            options["delta"] = event.delta
        self.event_generate(sequence, **options)
        self._queue_paint()
        return "break"

    def _column_tooltip(self,event):
        app=getattr(self.owner,'app',None)
        if app is None or not hasattr(app,'root') or not self.size() or self._row_font is None:return
        index=self.nearest(event.y);left=-self._column_offset
        try:values=self._column_provider(index,self.get(index))
        except (IndexError,KeyError,tk.TclError):return
        for column,width in enumerate(self.get_column_widths()):
            if left<=event.x<left+width:
                text=str(values[column]);key=(index,column,text)
                if key==getattr(self,'_last_cell_tooltip',None):return
                self._last_cell_tooltip=key
                from .app_tooltips import schedule_simple_tooltip,hide_simple_tooltip
                full=getattr(self,'_column_tooltip_provider',lambda i,c:'')(index,column)
                if full or self._row_font[1].measure(text)>width-10:schedule_simple_tooltip(app,self,full or text)
                else:hide_simple_tooltip(app)
                return
            left+=width

    def _queue_paint(self, _event=None):
        if self._paint_job is None:
            self._paint_job = self.after_idle(self._paint_rows)

    def _destroy_painter(self, event):
        if event.widget is not self:
            return
        if self._paint_job is not None:
            self.after_cancel(self._paint_job)
            self._paint_job = None
        self.tk.deletecommand(self._w)

    def _filename(self, index, label):
        indices = getattr(self.owner, "_preview_list_display_indices", ())
        annotations = getattr(self.owner, "current_annotations", ())
        try:
            filename = str(annotations[indices[index]].filename)
        except (IndexError, KeyError, TypeError, AttributeError):
            return ""
        return filename if filename and label.endswith(filename) else ""

    def _paint_rows(self):
        self._paint_job = None
        surface = self._surface
        background = self.cget("background")
        surface.configure(background=background, cursor=self.cget("cursor"))
        surface.delete("all")
        font_spec = self.cget("font")
        if self._row_font is None or self._row_font[0] != font_spec:
            self._row_font = (font_spec, tkfont.Font(self, font=font_spec))
        font = self._row_font[1]
        red, green, blue = self.winfo_rgb(background)
        dark = (red * .2126 + green * .7152 + blue * .0722) < 32768
        filename_color = "#8be3ff" if dark else "#164e83"
        width, height = self.winfo_width(), self.winfo_height()
        provider=self._column_provider
        if provider:
            self._paint_columns(surface,font,width,height,background,provider)
            return
        if not self.size() or width < 4 or height < 4:
            return
        selected = set(self.curselection())
        for index in range(self.nearest(0), min(self.size(), self.nearest(height) + 1)):
            box = self.bbox(index)
            if box is None:
                continue
            _native_x, y, _text_width, row_height = box
            label = self.get(index)
            filename = self._filename(index, label)
            prefix = label[:-len(filename)] if filename else label
            row_bg = self.itemcget(index, "background") or background
            color = self.itemcget(index, "foreground") or self.cget("foreground")
            file_color = filename_color
            if index in selected:
                row_bg = self.itemcget(index, "selectbackground") or self.cget("selectbackground")
                file_color = self.itemcget(index, "selectforeground") or self.cget("selectforeground")
            surface.create_rectangle(0, y, width, y + row_height + 1, fill=row_bg, outline="")
            # Keep the warning/status color and give the filename its own readable
            # column even when confidence values would otherwise push it offscreen.
            if filename:
                prefix_width = max(20, width * .55)
                if font.measure(prefix) > prefix_width and "]" in prefix:
                    # Drop optional confidence/reuse details before abbreviating
                    # an actionable status such as BRAK GT: 1.
                    prefix = prefix[:prefix.index("]") + 1] + " "
                prefix = fit_text(prefix, font, max(prefix_width, min(font.measure(prefix), width - 90)))
            surface.create_text(5, y, anchor="nw", text=prefix, font=font,
                                fill=color, tags=("image_list_status", f"row_{index}"))
            if filename:
                file_x = 5 + font.measure(prefix) + 8
                surface.create_text(file_x, y, anchor="nw",
                                    text=fit_text(filename, font, max(10, width - file_x - 6)),
                                    font=font, fill=file_color,
                                    tags=("image_list_filename", f"row_{index}"))

    def set_columns(self, headings, provider, weights, minimums=None):
        """Paint only visible cells; keep the native Listbox API and shortcuts."""
        self._column_headings=headings;self._column_provider=provider;self._column_weights=weights
        self._column_minimums=minimums
        self._queue_paint()

    def get_column_widths(self):
        return self._column_width_values or column_widths(self.winfo_width(),self._column_weights,getattr(self,'_column_minimums',None))

    def enable_resizable_columns(self,header,scrollbar):
        from ..config import SESSION
        self._column_header=header;self._column_scrollbar=scrollbar
        self._column_dpi=self.winfo_fpixels('1i')/96
        saved=SESSION.get('annotation','list_column_layout_v2',{}) or {}
        widths=saved.get('widths')
        self._column_auto=not (saved.get('mode')=='manual' and isinstance(widths,list) and len(widths)==6)
        self._column_width_values=[max(self._column_minimums[i],round(v*self._column_dpi)) for i,v in enumerate(widths)] if not self._column_auto else list(self._column_minimums)
        self.bind('<Configure>',lambda e:self._sync_horizontal(),add='+')
        self._sync_horizontal()

    def _sync_horizontal(self):
        if not self._column_width_values:return
        if getattr(self,'_column_auto',False):
            self._column_width_values=list(self._column_minimums)
            extra=max(0,self.winfo_width()-sum(self._column_width_values)-2)
            self._column_width_values[1]+=round(extra*.62)
            self._column_width_values[2]+=extra-round(extra*.62)
        total=sum(self._column_width_values);visible=self.winfo_width()
        self._column_offset=max(0,min(self._column_offset,max(0,total-visible)))
        self._column_scrollbar.set(self._column_offset/total,min(1,(self._column_offset+visible)/total))
        if self._column_header:self._column_header.refresh_heading()
        self._queue_paint()

    def column_xview(self,*args):
        total=sum(self.get_column_widths())
        if not args:return (self._column_offset/total,min(1,(self._column_offset+self.winfo_width())/total))
        if args[0]=='moveto':self._column_offset=int(float(args[1])*total)
        elif args[0]=='scroll':self._column_offset+=int(args[1])*(40 if args[2]=='units' else self.winfo_width()*.8)
        self._sync_horizontal()

    def resize_column(self,column,width,*,persist=False):
        if column==0:return
        self._last_cell_tooltip=None
        self._column_auto=False
        if column==0:width=self._column_minimums[0]
        self._column_width_values[column]=max(self._column_minimums[column],int(width))
        self._sync_horizontal()
        if persist:
            from ..config import SESSION
            SESSION.set('annotation','list_column_layout_v2',dict(mode='manual',widths=[round(w/self._column_dpi) for w in self._column_width_values]))
            SESSION.save_session()

    def reset_column_widths(self):
        from ..config import SESSION
        self._column_auto=True;self._column_offset=0
        SESSION.set('annotation','list_column_layout_v2',dict(mode='auto'))
        SESSION.save_session();self._sync_horizontal()

    def fit_column(self,column):
        font=tkfont.Font(self,font=self.cget('font'))
        width=max(self._column_minimums[column],font.measure(self._column_headings[column])+24)
        values={str(self.size())} if column==0 else {str(self._column_provider(i,self.get(i))[column]) for i in range(self.size())}
        width=max([width,*[font.measure(value)+18 for value in values]])
        self.resize_column(column,min(width,round(680*self._column_dpi)),persist=True)

    def _paint_columns(self,surface,font,width,height,background,provider):
        selected=set(self.curselection())
        header=font.metrics('linespace')+7
        surface.create_rectangle(0,0,width,header,fill=background,outline='')
        positions=[-self._column_offset]
        for size in self.get_column_widths():
            positions.append(positions[-1]+size)
        # A header is placed over one native row; blank first-space is supplied
        # by a sibling label instead, so no selection index is inserted/removed.
        for index in range(self.nearest(0),min(self.size(),self.nearest(height)+1)) if self.size() else ():
            box=self.bbox(index)
            if not box:continue
            _,y,_,row_height=box
            color=self.itemcget(index,'foreground') or self.cget('foreground')
            bg=self.itemcget(index,'background') or background
            if index in selected:
                bg=self.cget('selectbackground');color=self.cget('selectforeground')
            surface.create_rectangle(0,y,width,y+row_height+1,fill=bg,outline='')
            try:values=provider(index,self.get(index))
            except (IndexError,KeyError,tk.TclError):continue
            for col,text in enumerate(values):
                x=positions[col]+5;right=positions[col+1]-5
                surface.create_text(x,y,anchor='nw',text=fit_text(str(text),font,max(1,right-x)),font=font,fill=color,tags=('resource_cell',f'row_{index}'))
                surface.create_line(right+4,y,right+4,y+row_height,fill=self.cget('selectbackground'))
