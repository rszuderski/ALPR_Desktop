"""Photograph-first layout for the existing presentation controller.

This preview is read-only. Annotation and presentation rendering remain in
their existing Canvas and F3 owners.
"""
from pathlib import Path
import tkinter as tk
from tkinter import ttk, font
from types import SimpleNamespace
import weakref
from PIL import Image, ImageTk

from ..gt_pack import _atomic_write_json
from . import mobile_import_preferences as prefs
from .app_tooltips import schedule_simple_tooltip, hide_simple_tooltip

BG = '#f1f4f3'
CARD = '#ffffff'
TEXT = '#182b25'
MUTED = '#586b63'
ACCENT = '#22684f'
BUTTON = '#eef1ef'
HOVER = '#e3e9e5'
PRESSED = '#d9e1dc'
BORDER = '#c7d0cb'
DISABLED = '#8b9790'
SELECTION = '#dde8e1'


def wrapping(label):
    label.bind('<Configure>', lambda e: label.configure(wraplength=max(80,e.width-4)), add='+')
    return label


def detail_tooltip(widget, value):
    owner=SimpleNamespace(root=widget.winfo_toplevel(),palette={'panel':CARD,'fg':TEXT,'guide':'#c8d2cd'})
    widget.bind('<Enter>',lambda _:schedule_simple_tooltip(owner,widget,value.get()),add='+')
    for event in ('<Leave>','<ButtonPress-1>','<Destroy>'):
        widget.bind(event,lambda _:hide_simple_tooltip(owner),add='+')


def ellipsis_label(parent, variable, *, style='PhotoShow.Muted.TLabel'):
    label=ttk.Label(parent,width=1,style=style)
    def update(*_):
        if not label.winfo_exists():return
        full=variable.get();available=max(20,label.winfo_width()-6)
        face=font.Font(root=label,font=ttk.Style(label).lookup(style,'font'))
        text=full
        while text and face.measure(text+('…' if text!=full else ''))>available:text=text[:-1]
        label.configure(text=text+('…' if text!=full else ''))
    token=variable.trace_add('write',update)
    label.bind('<Configure>',update,add='+')
    label.bind('<Destroy>',lambda _:variable.trace_remove('write',token),add='+')
    detail_tooltip(label,variable)
    return label


class ScrollPanel:
    """A local scroll area; no global wheel binding or font-size workaround."""
    def __init__(self,parent):
        self.frame=ttk.Frame(parent,style='PhotoShow.TFrame')
        self.frame.columnconfigure(0,weight=1);self.frame.rowconfigure(0,weight=1)
        self.canvas=tk.Canvas(self.frame,highlightthickness=0,bg=BG,width=310)
        self.canvas.grid(row=0,column=0,sticky='nsew')
        self.bar=ttk.Scrollbar(self.frame,orient='vertical',command=self.canvas.yview,style='PhotoShow.Vertical.TScrollbar')
        self.bar.grid(row=0,column=1,sticky='ns')
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.content=ttk.Frame(self.canvas,style='PhotoShow.TFrame');self.content.columnconfigure(0,weight=1)
        self.item=self.canvas.create_window(0,0,window=self.content,anchor='nw')
        self.canvas.bind('<Configure>',lambda e:self.canvas.itemconfigure(self.item,width=e.width))
        self.content.bind('<Configure>',lambda _:self.canvas.configure(scrollregion=self.canvas.bbox('all')))

    def install(self):
        def wheel(event):
            if self.content.winfo_height()>self.canvas.winfo_height():
                self.canvas.yview_scroll(-1 if event.num==4 else 1 if event.num==5 else -int(event.delta/120),'units')
                return 'break'
        def focus(event):
            top=event.widget.winfo_rooty()-self.content.winfo_rooty()
            bottom=top+event.widget.winfo_height();height=self.content.winfo_height()
            visible_top=self.canvas.canvasy(0);visible_bottom=visible_top+self.canvas.winfo_height()
            if top<visible_top:self.canvas.yview_moveto(max(0,top-8)/height)
            elif bottom>visible_bottom:self.canvas.yview_moveto((bottom-self.canvas.winfo_height()+8)/height)
        def bind(widget):
            for event in ('<MouseWheel>','<Button-4>','<Button-5>'):widget.bind(event,wheel,add='+')
            widget.bind('<FocusIn>',focus,add='+')
            for child in widget.winfo_children():bind(child)
        bind(self.content)


class MaterialPreview:
    def __init__(self, app, parent):
        self.app=app;self.material=None;self.order=[];self.index=0
        self.generation=0;self.future=None;self.image=None;self.photo=None;self.resize_job=None
        self.message='Wybierz katalog fotografii, aby zobaczyć podgląd.'
        from .zoomable_canvas import ZoomableCanvas
        from .station_window_layout import PreviewView,tool,zoom
        self.tv_image=None;self.view_mode=tk.StringVar(value='Fotografia')
        self.panes=ttk.Panedwindow(parent,orient='horizontal',style='PhotoShow.TPanedwindow')
        self.panes.grid(row=2,column=0,columnspan=2,sticky='nsew',pady=(6,6))
        pane=ttk.Frame(self.panes,style='PhotoShow.Card.TFrame');pane.columnconfigure(0,weight=1);pane.rowconfigure(1,weight=1);self.panes.add(pane,weight=1)
        bar=ttk.Frame(pane,style='PhotoShow.Content.TFrame');bar.grid(row=0,column=0,sticky='ew')
        choices=ttk.Combobox(bar,textvariable=self.view_mode,values=('TV','Fotografia'),state='readonly',width=11,style='PhotoShow.TCombobox')
        choices.pack(side='left');choices.bind('<<ComboboxSelected>>',lambda _:self.paint())
        self.canvas=ZoomableCanvas(pane,bg='#e7ede9',highlightthickness=0,takefocus=True,width=450,height=400)
        self.canvas.grid(row=1,column=0,sticky='nsew')
        self.view=PreviewView(self.canvas,self.describe_scale)
        tool(bar,'Dopasuj',self.view.fit,'Dopasuj cały obraz')
        tool(bar,'1:1',lambda:zoom(self.canvas,value=1),'Jeden piksel obrazu na jeden piksel ekranu')
        tool(bar,'−',lambda:zoom(self.canvas,factor=.8),'Pomniejsz');tool(bar,'+',lambda:zoom(self.canvas,factor=1.25),'Powiększ')
        tool(bar,'Pełny',self.full_view,'Pełny widok; Escape przywraca kontrolki')
        self.image_info=tk.StringVar();ellipsis_label(pane,self.image_info).grid(row=2,column=0,sticky='ew')
        self.canvas.bind('<Button-1>',lambda e:self.canvas.focus_set(),add='+')
        self.canvas.bind('<Left>',lambda e:self.move(-1))
        self.canvas.bind('<Right>',lambda e:self.move(1))
        nav=ttk.Frame(parent,style='PhotoShow.Card.TFrame')
        nav.grid(row=3,column=0,columnspan=2,sticky='ew');nav.columnconfigure(1,weight=1)
        self.previous=ttk.Button(nav,text='←',width=4,command=lambda:self.move(-1),state='disabled')
        self.previous.grid(row=0,column=0,padx=(0,10))
        self.caption=tk.StringVar(value='Brak wybranych zdjęć')
        self.caption_label=ellipsis_label(nav,self.caption)
        self.caption_label.grid(row=0,column=1,sticky='ew')
        self.next=ttk.Button(nav,text='→',width=4,command=lambda:self.move(1),state='disabled')
        self.next.grid(row=0,column=2,padx=(10,0))
        app.phone_panel=ttk.Frame(self.panes,style='PhotoShow.Card.TFrame');app.phone_panel.columnconfigure(0,weight=1);app.phone_panel.rowconfigure(1,weight=1)
        phone_bar=ttk.Frame(app.phone_panel,style='PhotoShow.Content.TFrame');phone_bar.grid(row=0,column=0,sticky='ew')
        app.phone_canvas=ZoomableCanvas(app.phone_panel,bg='#e7ede9',highlightthickness=0,width=450,height=400)
        app.phone_canvas.grid(row=1,column=0,sticky='nsew');app.phone_canvas_view=PreviewView(app.phone_canvas,app.describe_phone_canvas)
        tool(phone_bar,'↻',app.request_photo_camera,'Odśwież obraz bieżącej fotografii z telefonu')
        from .photo_material_ui import PHONE_REFRESH_CHOICES
        store=prefs.session()
        try:refresh_seconds=float(store.get('tv_viewer','phone_refresh_seconds',0)) if store else 0.0
        except (ValueError,TypeError):refresh_seconds=0.0
        app.phone_refresh_choice=tk.StringVar(value=next((k for k,v in PHONE_REFRESH_CHOICES.items() if v==refresh_seconds),'Po zmianie'))
        app.phone_refresh_control=ttk.Combobox(phone_bar,textvariable=app.phone_refresh_choice,
            values=tuple(PHONE_REFRESH_CHOICES),state='readonly',width=10,style='PhotoShow.TCombobox')
        app.phone_refresh_control.pack(side='left',padx=(0,4))
        app.phone_refresh_control.bind('<<ComboboxSelected>>',lambda _:app.phone_refresh_changed())
        detail_tooltip(app.phone_refresh_control,tk.StringVar(value='Odświeżanie telefonu. Zmiana fotografii zawsze pobiera nową klatkę. Wybrany odstęp jest liczony po zakończeniu poprzedniego pobrania; nie zmienia czasu pokazu na TV.'))
        tool(phone_bar,'Dopasuj',app.phone_canvas_view.fit,'Dopasuj pełny obraz telefonu')
        tool(phone_bar,'1:1',lambda:zoom(app.phone_canvas,value=1),'Piksele pełnej klatki w skali 1:1')
        tool(phone_bar,'−',lambda:zoom(app.phone_canvas,factor=.8),'Pomniejsz');tool(phone_bar,'+',lambda:zoom(app.phone_canvas,factor=1.25),'Powiększ')
        app.phone_info=tk.StringVar(value='Obraz z telefonu jest opcjonalny.')
        ellipsis_label(app.phone_panel,app.phone_info).grid(row=2,column=0,sticky='ew')
        app.phone_canvas_view.empty('Połącz telefon wspólną ikoną. Pokaz fotografii działa również bez telefonu.')

    def set_material(self, material):
        identity=getattr(material,'material_id',str(getattr(material,'directory','')))
        old_identity=getattr(self.material,'material_id',str(getattr(self.material,'directory','')))
        if self.material is not None and identity==old_identity and self.material.root==material.root:
            self.material=material
            return
        self.material=material;self.order=list(material.order) if material is not None else []
        index=0
        if material is not None and getattr(material,'material_id',None):
            try:
                from ..ranking.photo_reference import read_json
                saved=read_json(material.directory/'view_state.json')
                if saved.get('material_id')==material.material_id and saved.get('image_id') in self.order:
                    index=self.order.index(saved['image_id'])
            except (OSError,ValueError,KeyError):pass
        self.select(index,persist=False)

    def select(self,index,*,persist=True,presented=False):
        self.generation+=1;generation=self.generation
        self.app.invalidate_selected_photo(generation)
        if self.future is not None:self.future.cancel()
        if not self.order:
            self.image=None;self.caption.set('Brak wybranych zdjęć');self.paint();self.controls();return
        self.index=max(0,min(len(self.order)-1,index));key=self.order[self.index]
        material=self.material
        row=material.images[key]
        name=row.get('source_relative_path',row['relative_path'])
        self.caption.set(f'Podgląd {self.index+1} / {len(self.order)}  ·  {name}')
        if self.tv_image is not None and not presented:self.app.status.set('Wczytuję wybraną fotografię; na TV pozostaje poprzedni obraz.')
        self.image=None;self.message='Wczytuję fotografię…';self.paint();self.controls()
        if persist and getattr(material,'material_id',None):
            _atomic_write_json(material.directory/'view_state.json',dict(schema='alpr.photo_material_view.v1',
                material_id=material.material_id,image_id=key))
        target=weakref.ref(self)
        dispatch=self.app.queue
        def ready(result):
            preview=target()
            if preview is None or preview.app is None or preview.app.closed or generation!=preview.generation:return
            image,error=result
            preview.image=image;preview.message=error or '';preview.paint()
            if error:preview.app.status.set('Nie można odczytać fotografii: '+error)
            elif not presented:preview.app.photo_selected(material,key,generation)
        def work():
            try:result=(material.image(key),'')
            except (OSError,ValueError,KeyError) as exc:result=(None,str(exc))
            dispatch.put((ready,result,None))
        self.future=self.app.workers.submit(work)

    def move(self,offset):
        if not self.app.material_actions_available() or not self.order:return
        self.select(self.index+offset)

    def controls(self):
        enabled=self.app.material_actions_available()
        self.previous.configure(state='normal' if enabled and self.index>0 else 'disabled')
        self.next.configure(state='normal' if enabled and self.index+1<len(self.order) else 'disabled')

    def resize(self,event=None):
        if self.app is None:return
        if self.resize_job is not None:
            try:self.canvas.after_cancel(self.resize_job)
            except tk.TclError:pass
        self.resize_job=self.canvas.after(50,self.paint)

    def paint(self):
        self.resize_job=None
        if self.app is None or self.app.closed or not self.canvas.winfo_exists():return
        image=self.tv_image if self.view_mode.get()=='TV' else self.image
        if image is None:
            self.view.empty('Na TV nie ma teraz prezentacji.' if self.view_mode.get()=='TV' else self.message or 'Wybierz fotografię.')
            self.image_info.set('TV: brak prezentacji' if self.view_mode.get()=='TV' else '')
            return
        self.canvas.set_image_fit_to_view(image);self.view.fit();self.describe_scale()

    def show_tv(self,image):
        self.tv_image=image
        if self.view_mode.get()=='TV':self.paint()

    def describe_scale(self):
        image=self.canvas.original_image
        if image is not None:self.image_info.set(f'{self.view_mode.get()} · {image.width} × {image.height} px · {self.canvas.get_zoom_level():.0%}')

    def redisplay(self):
        if self.order:self.app.photo_selected(self.material,self.order[self.index],self.generation)

    def full_view(self):
        full=bool(self.app.window.attributes('-fullscreen'))
        self.app.window.attributes('-fullscreen',not full)
        if not full:self.app.window.bind('<Escape>',lambda _:self.app.window.attributes('-fullscreen',False),add='+')

    def dispose(self):
        self.generation+=1
        if self.future is not None:self.future.cancel()
        if self.resize_job is not None:
            try:self.canvas.after_cancel(self.resize_job)
            except tk.TclError:pass
        self.photo=None;self.image=None
        self.app=None


def configure_style(window):
    style=ttk.Style(window)
    style.configure('PhotoShow.TFrame',background=BG)
    style.configure('PhotoShow.Card.TFrame',background=CARD,bordercolor=BORDER,lightcolor=BORDER,darkcolor=BORDER)
    # Inner rows must not inherit the Desktop Card.TFrame border: their
    # children otherwise cover parts of it and leave a broken outline.
    style.configure('PhotoShow.Content.TFrame',background=CARD,borderwidth=0,relief='flat')
    style.configure('PhotoShow.TLabel',background=CARD,foreground=TEXT,font=('Segoe UI',10))
    style.configure('PhotoShow.Muted.TLabel',background=CARD,foreground=MUTED,font=('Segoe UI',9))
    style.configure('PhotoShow.Title.TLabel',background=BG,foreground=TEXT,font=('Segoe UI',18,'bold'))
    style.configure('PhotoShow.Section.TLabel',background=CARD,foreground=TEXT,font=('Segoe UI',11,'bold'))
    style.configure('PhotoShow.TCheckbutton',background=CARD,foreground=MUTED,font=('Segoe UI',9))
    # A configured normal colour does not override an inherited ttk state map.
    # Keep every state in the existing Sorter/TV palette, even after Desktop
    # switches its shared Tcl interpreter to a dark palette.
    style.map('PhotoShow.TCheckbutton',background=[('disabled',CARD),('active',BUTTON),('!active',CARD)],
        foreground=[('disabled',DISABLED),('!disabled',TEXT)],
        indicatorbackground=[('disabled',BUTTON),('pressed',PRESSED),('!disabled',CARD)],
        indicatorforeground=[('disabled',DISABLED),('!disabled',ACCENT)],
        focuscolor=[('focus',TEXT),('!focus',CARD)],
        upperbordercolor=[('focus',ACCENT),('!focus',BORDER)],lowerbordercolor=[('focus',ACCENT),('!focus',BORDER)])
    style.configure('PhotoShow.TButton',background='#eef1ef',foreground=TEXT,font=('Segoe UI',10),
        borderwidth=1,padding=(10,6),bordercolor='#c7d0cb',lightcolor='#eef1ef',darkcolor='#eef1ef',focuscolor=TEXT)
    style.map('PhotoShow.TButton',background=[('disabled',BUTTON),('pressed','#d9e1dc'),('active','#e3e9e5'),('!disabled','#eef1ef')],
        foreground=[('disabled','#8b9790'),('!disabled',TEXT)],bordercolor=[('focus',TEXT),('!focus','#c7d0cb')],
        lightcolor=[('disabled',BUTTON),('!disabled',BUTTON)],darkcolor=[('disabled',BUTTON),('!disabled',BUTTON)])
    style.configure('PhotoShow.TMenubutton',background='#eef1ef',foreground=TEXT,font=('Segoe UI',10),padding=(10,6),borderwidth=1)
    style.map('PhotoShow.TMenubutton',background=[('disabled',BUTTON),('active',HOVER),('!disabled',BUTTON)],
        foreground=[('disabled',DISABLED),('!disabled',TEXT)],arrowcolor=[('disabled',DISABLED),('!disabled',TEXT)],
        bordercolor=[('focus',TEXT),('!focus',BORDER)],lightcolor=[('disabled',BUTTON),('!disabled',BUTTON)],darkcolor=[('disabled',BUTTON),('!disabled',BUTTON)])
    for kind in ('TEntry','TCombobox','TSpinbox'):
        style.configure('PhotoShow.'+kind,font=('Segoe UI',10),padding=5,borderwidth=1,fieldbackground=CARD,foreground=TEXT)
        style.map('PhotoShow.'+kind,fieldbackground=[('disabled',BUTTON),('readonly',CARD),('!disabled',CARD)],
            background=[('disabled',BUTTON),('active',HOVER),('!disabled',BUTTON)],foreground=[('disabled',DISABLED),('!disabled',TEXT)],
            arrowcolor=[('disabled',DISABLED),('!disabled',TEXT)],lightcolor=[('disabled',BORDER),('!disabled',BORDER)],darkcolor=[('disabled',BORDER),('!disabled',BORDER)],
            bordercolor=[('focus',TEXT),('!focus',BORDER)],selectbackground=[('disabled',BUTTON),('!disabled',SELECTION)],selectforeground=[('disabled',DISABLED),('!disabled',TEXT)])
    style.configure('PhotoShow.TPanedwindow',background=BORDER)
    for orient in ('Horizontal','Vertical'):
        name='PhotoShow.'+orient+'.TScrollbar'
        style.configure(name,background=BORDER,troughcolor=BG,bordercolor=BG,lightcolor=BORDER,darkcolor=BORDER,arrowcolor=MUTED)
        style.map(name,background=[('disabled',BUTTON),('active',DISABLED),('!active',BORDER)],
            lightcolor=[('active',DISABLED),('!active',BORDER)],darkcolor=[('active',DISABLED),('!active',BORDER)],
            arrowcolor=[('disabled',DISABLED),('!disabled',MUTED)])
    window.configure(background=BG)


def local_control_surfaces(window):
    """Restyle existing menu/list surfaces after the Desktop theme callback."""
    def walk(widget):
        if isinstance(widget,tk.Menu):
            widget.configure(background=CARD,foreground=TEXT,activebackground=SELECTION,activeforeground=TEXT,
                disabledforeground=DISABLED,selectcolor=ACCENT)
        elif isinstance(widget,ttk.Combobox) and str(widget.cget('style')).startswith('PhotoShow.'):
            popup=widget.tk.call('ttk::combobox::PopdownWindow',str(widget))
            widget.tk.call(str(popup)+'.f.l','configure','-background',CARD,'-foreground',TEXT,
                '-selectbackground',SELECTION,'-selectforeground',TEXT)
        for child in widget.winfo_children():walk(child)
    walk(window)


def build(app):
    configure_style(app.window)
    page=getattr(app,'presentation_page',app.window)
    shell=ttk.Frame(page,padding=8,style='PhotoShow.TFrame')
    if hasattr(app,'presentation_page'):
        page.columnconfigure(0,weight=1);page.rowconfigure(1,weight=1)
        shell.grid(row=1,column=0,sticky='nsew')
    else:shell.pack(fill='both',expand=True)
    shell.columnconfigure(0,weight=1);shell.rowconfigure(1,weight=1)
    heading=ttk.Frame(shell,style='PhotoShow.TFrame');heading.grid(row=0,column=0,sticky='ew',pady=(0,6))
    heading.columnconfigure(0,weight=1)
    ttk.Label(heading,text='Wyświetlarka TV',style='Station.Title.TLabel').grid(row=0,column=0,sticky='w')
    app.choose_set_btn=ttk.Button(heading,text='Zapisane pokazy…',command=app.open_prepared)
    app.choose_set_btn.grid(row=0,column=1,padx=(16,0))
    app.advanced_btn=ttk.Button(heading,text='Zaawansowane',command=app.toggle_advanced)
    app.advanced_btn.grid(row=0,column=2,padx=(8,0))
    from .phone_connection import owner_for
    phone=owner_for(app.window)
    app.phone_btn=phone.toolbar_icon(heading);app.phone_btn.grid(row=0,column=3,padx=(8,0))
    app.phone_preview_enabled=tk.BooleanVar(value=bool(prefs.session() and str(prefs.session().get('tv_viewer','phone_preview',False)).lower()=='true'))
    ttk.Checkbutton(heading,text='Obraz z telefonu',variable=app.phone_preview_enabled,command=app.toggle_phone_preview,style='PhotoShow.TCheckbutton').grid(row=0,column=4,padx=8)
    body=ttk.Panedwindow(shell,orient='horizontal',style='PhotoShow.TPanedwindow');body.grid(row=1,column=0,sticky='nsew')
    app.material_body=body
    left=ttk.Frame(body,padding=8,style='PhotoShow.Card.TFrame');body.add(left,weight=5)
    left.columnconfigure(0,weight=1);left.rowconfigure(2,weight=1)
    app.preview_title=tk.StringVar(value='Twoje fotografie')
    ellipsis_label(left,app.preview_title,style='PhotoShow.Section.TLabel').grid(row=0,column=0,sticky='ew')
    app.choose_material_btn=ttk.Button(left,text='Wybierz katalog…',command=app.choose_photographs)
    app.choose_material_btn.grid(row=0,column=1,padx=(10,0),sticky='e')
    app.path_label=ellipsis_label(left,app.selected_folder)
    app.path_label.grid(row=1,column=0,columnspan=2,sticky='ew',pady=(6,0))
    app.material_preview=MaterialPreview(app,left)
    app.recursive_checkbox=ttk.Checkbutton(left,text='Uwzględniaj podkatalogi',
        variable=app.recursive_photographs,style='PhotoShow.TCheckbutton')
    app.recursive_checkbox.grid(row=4,column=0,columnspan=2,sticky='w',pady=(12,0))
    app.saved_show_info=tk.StringVar()
    ellipsis_label(left,app.saved_show_info).grid(row=5,column=0,columnspan=2,sticky='ew',pady=(8,0))
    app.sidebar=ScrollPanel(body);body.add(app.sidebar.frame,weight=0)
    sidebar=app.sidebar.content
    settings=ttk.Frame(sidebar,padding=8,style='PhotoShow.Card.TFrame');settings.grid(row=0,column=0,sticky='ew',pady=(0,6));settings.columnconfigure(0,weight=1)
    ttk.Label(settings,text='Ustawienia pokazu',style='PhotoShow.Section.TLabel').grid(row=0,column=0,sticky='w',pady=(0,12))
    ttk.Label(settings,text='Ekran wyświetlania',style='PhotoShow.TLabel').grid(row=1,column=0,sticky='w')
    app.monitor_combo=ttk.Combobox(settings,textvariable=app.screen_choice,values=app.monitor_names,state='readonly',width=24,postcommand=app.refresh_monitors)
    app.monitor_combo.grid(row=2,column=0,sticky='ew',pady=(5,4))
    app.monitor_details=tk.StringVar();detail_tooltip(app.monitor_combo,app.monitor_details)
    app.monitor_role=tk.StringVar()
    wrapping(ttk.Label(settings,textvariable=app.monitor_role,style='PhotoShow.Muted.TLabel',width=1)).grid(row=3,column=0,sticky='ew',pady=(0,12))
    timing=ttk.Frame(settings,style='PhotoShow.Content.TFrame');timing.grid(row=4,column=0,sticky='ew');timing.columnconfigure(0,weight=1)
    ttk.Label(timing,text='Czas zdjęcia',style='PhotoShow.TLabel').grid(row=0,column=0,sticky='w')
    app.dwell_entry=ttk.Entry(timing,textvariable=app.dwell,width=7,justify='right')
    app.dwell_entry.grid(row=0,column=1,padx=(12,6))
    ttk.Label(timing,text='s',style='PhotoShow.TLabel').grid(row=0,column=2)
    app.friendly_plan=tk.StringVar(value='Wybierz fotografie, aby obliczyć czas.')
    wrapping(ttk.Label(settings,textvariable=app.friendly_plan,style='PhotoShow.Muted.TLabel',width=1)).grid(row=5,column=0,sticky='ew',pady=(10,12))
    app.calibration_btn=ttk.Button(settings,text='Plansza kalibracji',command=app.preview_calibration,state='disabled')
    # Kept as an unmapped compatibility control; technical charts are available
    # only from the explicit calibration workflow's existing details menu.
    app.station_btn=ttk.Button(settings,text='Kalibracja stanowiska',command=app.open_station)
    app.station_btn.grid(row=8,column=0,sticky='ew',pady=(6,0))
    store=prefs.session()
    app.sync_phone=tk.BooleanVar(value=bool(store and str(store.get('usb_preview','sync_experiment','false')).lower()=='true'))
    def remember_sync():
        if store:store.set('usb_preview','sync_experiment','true' if app.sync_phone.get() else 'false');store.save_session()
        app.refresh_plan()
    app.sync_phone_btn=ttk.Checkbutton(settings,text='Synchronizuj start i zakończenie\nanalizy na telefonie',
        variable=app.sync_phone,command=remember_sync,style='PhotoShow.TCheckbutton')
    app.sync_phone_btn.grid(row=9,column=0,sticky='w',pady=(6,0))
    from .station_window_layout import Fold
    refs_outer=ttk.Frame(sidebar,padding=8,style='PhotoShow.Card.TFrame');refs_outer.grid(row=1,column=0,sticky='ew',pady=(0,6))
    app.reference_fold=Fold(refs_outer,'Oznaczenia i analiza');refs=app.reference_fold.body;refs.columnconfigure(0,weight=1)
    ttk.Label(refs,text='Oznaczenia fotografii',style='PhotoShow.Section.TLabel').grid(row=0,column=0,sticky='w')
    app.reference_caption=tk.StringVar(value='Opcjonalne — pokaz działa także bez oznaczeń.')
    wrapping(ttk.Label(refs,textvariable=app.reference_caption,style='PhotoShow.Muted.TLabel',width=1)).grid(row=1,column=0,sticky='ew',pady=(6,12))
    app.edit_reference_btn=ttk.Button(refs,text='Utwórz oznaczenia',command=app.edit_material_reference,state='disabled')
    app.edit_reference_btn.grid(row=2,column=0,sticky='ew')
    app.reference_menu_btn=ttk.Menubutton(refs,text='Wczytaj / eksportuj…',state='disabled');app.reference_menu_btn.grid(row=3,column=0,sticky='ew',pady=(6,0))
    menu=tk.Menu(app.reference_menu_btn,tearoff=False);app.reference_menu_btn.configure(menu=menu);app.reference_menu=menu
    for title,command in (('Wczytaj oznaczenia',app.import_material_reference),('Powiązanie oznaczeń ze zdjęciami',app.show_material_binding),('Eksportuj oznaczenia',app.export_material_reference)):
        menu.add_command(label=title,command=command)
    menu.add_separator()
    menu.add_command(label='Uzupełnij tylko cechy fotografii',command=app.edit_scene_labels)
    menu.add_command(label='Połącz 132 + 368 (manifest Sortowni)…',command=app.combine_scene_material)
    app.reference_reason=tk.StringVar()
    wrapping(ttk.Label(refs,textvariable=app.reference_reason,style='PhotoShow.Muted.TLabel',width=1)).grid(row=4,column=0,sticky='ew',pady=(8,0))
    app.remember_folders=tk.BooleanVar(value=prefs.remember_enabled())
    app.window.bind('<FocusIn>',lambda _:app.remember_folders.set(prefs.remember_enabled()),add='+')
    def remember_changed():
        prefs.set_remember_enabled(app.remember_folders.get())
        if app.remember_folders.get():
            if app.source_material:prefs.remember_material(app.source_material)
            if app.prepared:prefs.remember_context(prepared=str(app.prepared),active='prepared')
    ttk.Checkbutton(sidebar,text='Pamiętaj ostatnie foldery',variable=app.remember_folders,
        command=remember_changed,style='PhotoShow.TCheckbutton').grid(row=2,column=0,sticky='ew',pady=(0,12))
    app.sidebar.install()
    def sidebar_width(_=None):
        face=font.Font(root=app.window,family='Segoe UI',size=10)
        app.sidebar.canvas.configure(width=max(310,face.measure('Ekran 1 — 1920 × 1080')+100))
    app.window.bind('<<ThemeChanged>>',sidebar_width,add='+');sidebar_width()
    app.advanced=ttk.Frame(shell,padding=16,style='PhotoShow.Card.TFrame');app.advanced.grid(row=1,column=0,sticky='nsew');app.advanced.columnconfigure(1,weight=1);app.advanced.rowconfigure(6,weight=1)
    for row,(key,title) in enumerate((('xml','GT XML (opcjonalnie)'),('positives','Fotografie'),('negatives','Zdjęcia bez tablic (opcjonalnie)'),('output','Zapis nowych pokazów i raportów'))):
        ttk.Label(app.advanced,text=title,style='PhotoShow.TLabel').grid(row=row,column=0,sticky='w',padx=4,pady=3)
        ttk.Entry(app.advanced,textvariable=app.paths[key]).grid(row=row,column=1,sticky='ew',padx=8)
        ttk.Button(app.advanced,text='Wybierz…',command=lambda k=key:app.browse(k)).grid(row=row,column=2,padx=4)
    checks=ttk.Frame(app.advanced,style='PhotoShow.Card.TFrame');checks.grid(row=4,column=0,columnspan=3,sticky='ew',pady=6)
    ttk.Checkbutton(checks,text='Potwierdzam brak tablic w katalogu negatywów',variable=app.negative_confirmed,style='PhotoShow.TCheckbutton').pack(side='left')
    ttk.Checkbutton(checks,text='Nowy plan bez GT',variable=app.ignore_reference,style='PhotoShow.TCheckbutton').pack(side='right')
    extra=ttk.Frame(app.advanced,style='PhotoShow.Card.TFrame');extra.grid(row=5,column=0,columnspan=3,sticky='ew',pady=4)
    for i,(text,command) in enumerate((('Sprawdź materiał',app.check),('Przygotuj nowy plan',app.prepare),('Wznów zapisany przebieg…',app.resume),('Oś czasu / CSV…',app.show_timeline))):
        extra.columnconfigure(i%2,weight=1)
        ttk.Button(extra,text=text,command=command).grid(row=i//2,column=i%2,sticky='ew',padx=3,pady=3)
    app.details=tk.Text(app.advanced,wrap='word',height=3,font=('Segoe UI',9),background=CARD,foreground=MUTED,relief='flat')
    app.details.grid(row=6,column=0,columnspan=3,sticky='nsew',pady=6)
    wrapping(ttk.Label(app.advanced,textvariable=app.plan,style='PhotoShow.Muted.TLabel',width=1)).grid(row=7,column=0,columnspan=3,sticky='ew')
    legacy_actions=ttk.Frame(app.advanced,style='PhotoShow.Card.TFrame');legacy_actions.grid(row=8,column=0,columnspan=3,sticky='ew',pady=(6,0))
    ttk.Button(legacy_actions,text='Konektor USB…',command=phone.show).pack(side='right')
    app.import_btn=ttk.Button(legacy_actions,text='Wczytaj sesję telefonu…',command=app.import_android);app.import_btn.pack(side='left')
    app.manual_run_btn=ttk.Button(legacy_actions,text='Wskaż zapis pokazu…',command=app.choose_manual_run);app._unmatched_archive=None
    app.advanced.grid_remove()
    app.sorter_btn=ttk.Button(legacy_actions,text='Otwórz Sortownię',command=app.launch_sorter);app.sorter_btn.pack(side='left',padx=8)
    ttk.Button(legacy_actions,text='Uruchom badanie FINAL500',command=app.begin_research).pack(side='left',padx=8)
    footer=ttk.Frame(shell,padding=(0,14,0,0),style='PhotoShow.TFrame');footer.grid(row=3,column=0,sticky='ew');footer.columnconfigure(0,weight=1)
    status=tk.Label(footer,textvariable=app.status,bg=BG,fg=MUTED,font=('Segoe UI',10),justify='left',anchor='w',width=1)
    wrapping(status).grid(row=0,column=0,sticky='ew',padx=(0,20))
    app.clock_label=tk.Label(footer,textvariable=app.clock,bg=BG,fg=TEXT,font=('Segoe UI',10,'bold'),anchor='w',width=1)
    wrapping(app.clock_label).grid(row=1,column=0,sticky='ew',padx=(0,20))
    app.stop_btn=ttk.Button(footer,text='Zatrzymaj pokaz',command=app.abort,state='disabled')
    app.new_show_btn=ttk.Button(footer,text='Nowy pokaz',command=app.begin_countdown)
    app.new_show_btn.grid(row=0,column=1,rowspan=2,padx=(0,10));app.new_show_btn.grid_remove()
    app.start_btn=tk.Button(footer,text='Rozpocznij pokaz',command=app.primary_action,state='disabled',
        bg=ACCENT,fg='white',activebackground='#194e3c',activeforeground='white',disabledforeground='#b7c8bf',
        font=('Segoe UI',11,'bold'),relief='flat',borderwidth=0,padx=22,pady=12,cursor='hand2')
    app.start_btn.grid(row=0,column=2,rowspan=2,sticky='e')
    app.window.bind('<Escape>',app.escape_show,add='+')
    app.show_state=tk.StringVar(value='Wybierz materiał i ekran')
    ttk.Label(settings,textvariable=app.show_state,style='PhotoShow.Section.TLabel').grid(row=7,column=0,sticky='ew',pady=(12,0))
    def secondary_styles(widget):
        styles={'TButton':'PhotoShow.TButton','TMenubutton':'PhotoShow.TMenubutton','TCombobox':'PhotoShow.TCombobox','TEntry':'PhotoShow.TEntry'}
        if widget.winfo_class() in styles:widget.configure(style=styles[widget.winfo_class()])
        for child in widget.winfo_children():secondary_styles(child)
    secondary_styles(shell)
    def reference_changed(*_):
        value=app.reference_info.get().split('| GT:')[-1].strip()
        app.reference_caption.set(('Oznaczenia: '+value+'\n') if value else '' )
        app.reference_caption.set(app.reference_caption.get()+'Opcjonalne — nie blokują pokazu zdjęć.')
    app.reference_info.trace_add('write',reference_changed)
    reference_changed()
    if app.phone_preview_enabled.get():app.material_preview.panes.add(app.phone_panel,weight=1)
