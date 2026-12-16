"""Small offline Lucide controls and contextual PZ1 help. No dataset writes."""
from pathlib import Path
import json
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk
from ..icons import IconManager
from . import z4_pz1_copy as copy
from .z4_dialog_geometry import fit_dialog
from .form_scroll import FormScroll

ICONS={'help':'circle-question-mark','info':'info','pick':'folder-open','preview':'eye',
       'histogram':'chart-no-axes-column','effects':'sliders-horizontal','quality':'shield-check',
       'settings':'settings','locked':'lock','accepted':'circle-check','rejected':'circle-x',
       'warning':'triangle-alert','zoom':'zoom-in','maximize':'maximize','save':'save','next':'arrow-right',
       'expand':'chevron-down','collapse':'chevron-up','unlocked':'lock-open','preset':'dice-perspective'}
EXAMPLES=Path(__file__).resolve().parents[1]/'assets'/'pz1_examples'


def px(widget,value):
    return round(value*widget.winfo_fpixels('1i')/96)


def artwork(widget,kind,app,size=16):
    colors=app.palette
    color=colors.get({'accepted':'success','rejected':'error','warning':'warning','info':'muted',
                      'help':'muted','locked':'muted'}.get(kind,'fg')) or colors['fg']
    return IconManager.get_image(ICONS[kind],size,master=widget,color=color)


def decorate(widget,kind,app,size=18):
    """Keep Tk image ownership local to this interpreter, update on remap/theme."""
    def refresh(event=None):
        image=artwork(widget,kind,app,size)
        if image and getattr(widget,'_pz1_icon',None) is not image:
            widget._pz1_icon=image
            widget.configure(image=image,compound='left')
    refresh()
    for event in ('<Map>','<<ThemeChanged>>','<Configure>'):
        widget.bind(event,refresh,add='+')
    return widget


def status(widget,kind,text,app):
    widget.configure(text=text)
    if not hasattr(widget,'_status_kind'):
        def update(event=None):
            icon=artwork(widget,widget._status_kind,app)
            if getattr(widget,'_pz1_icon',None) is not icon:
                widget._pz1_icon=icon;widget.configure(image=icon,compound='left')
        widget._status_refresh=update
        for event in ('<Map>','<<ThemeChanged>>','<Configure>'):widget.bind(event,update,add='+')
    widget._status_kind=kind;widget._status_refresh()


class Hint(tk.Canvas):
    """Keyboard accessible, borderless help icon with a one-sentence tooltip."""
    def __init__(self,parent,host,key,*,general=False,command=None,tip_text=None):
        super().__init__(parent,highlightthickness=1,borderwidth=0,takefocus=1,cursor='hand2')
        self.host=host;self.key=key;self.command=command;self.general=general
        self.tip_text=tip_text
        self.tip=None;self.timer=None;self.card=None;self.hot=False
        self.bind('<Enter>',self._enter);self.bind('<Leave>',self._leave)
        self.bind('<FocusIn>',self._enter);self.bind('<FocusOut>',self._leave)
        self.bind('<Destroy>',self._hide)
        for event in ('<Button-1>','<Return>','<space>'):self.bind(event,self.invoke)
        for event in ('<Map>','<<ThemeChanged>>','<Configure>'):self.bind(event,self._refresh,add='+')
        # Let Escape also reach the parent dialog after returning from a card.
        self.bind('<Escape>',self._hide)
        self._refresh()

    def _refresh(self,event=None):
        palette=self.host.app.palette
        bg=palette['panel'] if self.hot else palette.get('panel_alt',palette['bg'])
        size=px(self,24)
        icon=artwork(self,'help' if self.general else 'info',self.host.app)
        token=(str(icon),bg,size,palette['fg'])
        if getattr(self,'paint',None)==token and self.cget('background')==bg:return
        self.paint=token;self.icon=icon
        self.configure(width=size-2,height=size-2,bg=bg,highlightbackground=bg,highlightcolor=palette['fg'])
        self.delete('all')
        self.create_image((size-2)//2,(size-2)//2,image=icon)

    def _enter(self,event):
        self._hide();self.hot=True;self._refresh()
        self.timer=self.after(400,self._show)

    def _leave(self,event):
        self.hot=False;self._hide();self._refresh()

    def _show(self):
        self.timer=None
        if not self.winfo_ismapped():return
        win=self.tip=tk.Toplevel(self);win.wm_overrideredirect(True)
        win.transient(self.winfo_toplevel())
        text=(self.tip_text or copy.HELP[self.key]).replace('np. ','np.\u00a0').split('. ')[0].replace('\u00a0',' ').rstrip('.')+'.'
        ttk.Label(win,text=text,padding=8,wraplength=px(self,350),relief='solid',borderwidth=1).pack()
        win.update_idletasks()
        x=min(self.winfo_rootx(),self.winfo_screenwidth()-win.winfo_reqwidth()-8)
        y=self.winfo_rooty()+self.winfo_height()+4
        if y+win.winfo_reqheight()>self.winfo_screenheight()-30:y=self.winfo_rooty()-win.winfo_reqheight()-4
        win.geometry(f'{max(x,0):+d}{max(y,0):+d}')

    def _hide(self,event=None):
        if self.timer:self.after_cancel(self.timer);self.timer=None
        if self.tip:self.tip.destroy();self.tip=None

    def invoke(self,event=None):
        self._hide()
        if self.card is not None and self.card.winfo_exists():
            self.card.lift();return 'break'
        self.card=self.command(self) if self.command else explain(self,self.host,self.key)
        return 'break'


def card(anchor,title,*,scrollable=False):
    parent=anchor.winfo_toplevel()
    win=tk.Toplevel(parent);win.withdraw();win.title(title);win.transient(parent)
    outer=ttk.Frame(win,padding=px(anchor,16));outer.pack(fill='both',expand=True)
    outer.columnconfigure(0,weight=1);outer.rowconfigure(1,weight=1)
    head=ttk.Frame(outer);head.grid(row=0,column=0,sticky='ew',pady=(0,8))
    ttk.Label(head,text=title,font=('Segoe UI Semibold',12),padding=0).pack(side='left')
    previous=parent.grab_current()
    def restore_focus():
        if anchor.winfo_exists() and anchor.winfo_ismapped():
            anchor.focus_set()

    def close(event=None):
        win.destroy()
        if previous is not None and previous.winfo_exists():previous.grab_set()
        # Windows returns focus to the parent after destroying a transient.
        # Restore the keyboard position once Tk has processed that transition.
        parent.after_idle(restore_focus)
        return 'break'
    close_button=ttk.Button(head,text='Zamknij',width=12,command=close)
    close_button.pack(side='right',padx=(16,0))
    win.bind('<Escape>',close);win.protocol('WM_DELETE_WINDOW',close)
    if scrollable:
        # Only the explanation moves. The title and close action stay in view.
        area=ttk.Frame(outer);area.grid(row=1,column=0,sticky='nsew')
        area.columnconfigure(0,weight=1);area.rowconfigure(0,weight=1)
        canvas=tk.Canvas(area,width=1,height=1,bd=0,highlightthickness=0,takefocus=0)
        canvas.grid(row=0,column=0,sticky='nsew')
        bar=ttk.Scrollbar(area,orient='vertical',command=canvas.yview,takefocus=False)
        bar.grid(row=0,column=1,sticky='ns')
        canvas.configure(yscrollcommand=bar.set)
        body=ttk.Frame(canvas)
        item=canvas.create_window(0,0,anchor='nw',window=body)
        def resize(event=None):
            height=body.winfo_reqheight()
            canvas.itemconfigure(item,width=canvas.winfo_width())
            canvas.configure(scrollregion=(0,0,canvas.winfo_width(),height))
            if height>canvas.winfo_height():
                bar.grid()
            else:
                bar.grid_remove();canvas.yview_moveto(0)
        canvas.bind('<Configure>',resize)
        def fit():
            win.update_idletasks()
            canvas.configure(width=body.winfo_reqwidth(),height=body.winfo_reqheight())
            bar.grid_remove()
            fit_dialog(win,parent)
            win.update_idletasks();resize()
            if bar.winfo_manager():
                fit_dialog(win,parent)
        def scroll(units,kind):
            if bar.winfo_manager():canvas.yview_scroll(units,kind)
            return 'break'
        viewport_scroll=FormScroll(area,canvas)
        win.bind('<Prior>',lambda e:scroll(-1,'pages'))
        win.bind('<Next>',lambda e:scroll(1,'pages'))
        win.viewport=canvas
    else:
        body=ttk.Frame(outer);body.grid(row=1,column=0,sticky='nsew')
        def fit():fit_dialog(win,parent)
    win.fit_card=fit
    def show():
        if scrollable:viewport_scroll.attach()
        win.deiconify();fit();win.grab_set();close_button.focus_set()
    win.show_card=show
    return win,body


def paragraph(body,text,width=620,*,strong=False):
    item=ttk.Label(body,text=text,justify='left',anchor='w',wraplength=px(body,width),
                   font=('Segoe UI Semibold' if strong else 'Segoe UI',10),padding=0)
    item.pack(fill='x',pady=4)
    return item


def thumbnails(parent,app,*,procedural_only=False):
    group=ttk.Frame(parent);group.pack(fill='x',pady=8)
    names=('photo.jpg','changed.png','base.png','effect.png')
    start=2 if procedural_only else 0
    for i,(name,caption) in enumerate(zip(names[start:],copy.MATERIAL[start:])):
        group.columnconfigure(i,weight=1,uniform='examples')
        with Image.open(EXAMPLES/name) as image:
            width=px(parent,262 if procedural_only else 158);size=(width,round(width*image.height/image.width))
            pic=ImageTk.PhotoImage(image.resize(size,Image.Resampling.LANCZOS),master=parent)
        label=ttk.Label(group,image=pic,padding=0)
        label.image=pic;label.grid(row=0,column=i,padx=5)
        ttk.Label(group,text=caption,wraplength=width,justify='center',anchor='center',padding=0).grid(row=1,column=i,sticky='new',pady=(8,0))


def _example_data(key):
    return json.loads((EXAMPLES/'SOURCES.json').read_text('utf-8'))[key]


def _mt_source_terms(body):
    terms=ttk.Frame(body)
    terms.pack(fill='x',pady=px(body,4))
    terms.columnconfigure(2,weight=1)
    gap=px(body,8)
    for row,(name,meaning) in enumerate(copy.MT_SOURCE_TERMS):
        ttk.Label(terms,text=name,font=('Segoe UI Semibold',10),padding=0).grid(
            row=row,column=0,sticky='nw',pady=(0,gap))
        ttk.Label(terms,text='–',font=('Segoe UI',10),padding=0).grid(
            row=row,column=1,sticky='n',padx=gap)
        ttk.Label(terms,text=meaning,font=('Segoe UI',10),padding=0,justify='left',
                  wraplength=px(body,420)).grid(row=row,column=2,sticky='nw',pady=(0,gap))


def mt_example(body,app,*,outlines=False):
    """Display the two saved full-frame previews or the control case on the same plate."""
    data=_example_data('mt')
    paragraph(body,copy.MT_CONTROL if outlines else 'Przykład',strong=True)
    group=ttk.Frame(body)
    group.pack(fill='x',pady=px(body,4))
    captions=copy.MT_OUTLINE_CAPTIONS if outlines else copy.MT_FRAME_CAPTIONS
    gap=px(body,8)
    width=min(px(body,298),(body.winfo_screenwidth()-px(body,104))//2)
    for col,caption in enumerate(captions):
        group.columnconfigure(col,weight=1,uniform='frames')
        cell=ttk.Frame(group)
        cell.grid(row=0,column=col,sticky='n',padx=(gap if col else 0,0 if col else gap))
        name='mt_brightness.png' if col and not outlines else 'mt_original.png'
        with Image.open(EXAMPLES/name) as image:
            if outlines:
                image=image.crop(data['detail_box'])
            height=round(width*image.height/image.width)
            picture=ImageTk.PhotoImage(image.resize((width,height),Image.Resampling.LANCZOS),master=body)
        canvas=tk.Canvas(cell,width=width,height=height,highlightthickness=0,bd=0,takefocus=0)
        canvas.image=picture
        canvas.create_image(0,0,anchor='nw',image=picture)
        canvas.pack()
        label=ttk.Label(cell,text=caption,padding=0)
        label.pack(pady=(gap,0))
        if outlines:
            # The second path deliberately crosses. The source raster stays unchanged.
            left,top,right,bottom=data['detail_box']
            pts=[((x-left)*width/(right-left),(y-top)*height/(bottom-top)) for x,y in data['outline_xy']]
            if col:pts[2],pts[3]=pts[3],pts[2]
            color=app.palette['error' if col else 'success']
            for stroke,size in (('white',5),(color,3)):
                canvas.create_line(*pts,pts[0],fill=stroke,width=px(canvas,size),joinstyle='round')
            for number,(x,y) in enumerate(pts,1):
                r=px(canvas,10)
                canvas.create_oval(x-r,y-r,x+r,y+r,fill='white',outline=color,width=px(canvas,2))
                canvas.create_text(x,y,text=str(number),fill='black',font=('Segoe UI Semibold',9))
            status(label,'rejected' if col else 'accepted',caption,app)
    ttk.Label(body,text=data['author']+' · Wikimedia Commons · domena publiczna',
              foreground=app.palette['muted'],anchor='center',padding=0).pack(fill='x',pady=(0,gap))


def histogram_example(body,app):
    """Read-only extract of the test TRAIN histogram. The outlined bar is a requested increment."""
    sample=_example_data('histogram')
    counts=sample['counts']
    extra=sample['increment']
    limit=max(n+extra.get(ch,0) for ch,n in counts.items())
    paragraph(body,copy.HISTOGRAM_EXAMPLE,strong=True)
    grid=ttk.Frame(body)
    grid.pack(fill='x',pady=px(body,4))
    width=px(body,350)
    height=px(body,14)
    for row,(ch,n) in enumerate(counts.items()):
        add=extra.get(ch,0)
        ttk.Label(grid,text=ch,font=('Segoe UI Semibold',10),padding=0).grid(row=row,column=0,pady=2)
        canvas=tk.Canvas(grid,bd=0,highlightthickness=0,width=width,height=height,bg=app.palette['panel'],takefocus=0)
        canvas.grid(row=row,column=1,padx=px(body,10))
        end=round(n*width/limit)
        canvas.create_rectangle(0,0,end,height,fill=app.palette['success'],outline='')
        if add:
            canvas.create_rectangle(end+1,1,round((n+add)*width/limit)-1,height-1,
                                    outline=app.palette['fg'],width=px(body,1),dash=(4,2))
        ttk.Label(grid,text=str(n),padding=0).grid(row=row,column=2,sticky='e')
        if add:
            ttk.Label(grid,text=f'+{add}   →   ≥ {n+add}',padding=0).grid(row=row,column=3,padx=px(body,8))
    paragraph(body,copy.BALANCE_NOTE)


def split_example(body,host,mt):
    if not mt:paragraph(body,'Przykład',strong=True)
    grid=ttk.Frame(body);grid.pack(fill='x',pady=8)
    for i,words in enumerate((('Obraz źródłowy' if mt else 'Fotografia',),('Augmentacja',) if mt else ('Wycinek 1','Wycinek 2'),
                               ('Jedna grupa',),('TRAIN',))):
        cell=ttk.Frame(grid);cell.grid(row=0,column=2*i)
        for word in words:
            ttk.Label(cell,text=word,anchor='center',relief='solid',borderwidth=1,padding=(10,7)).pack(fill='x',pady=2)
        if i<3:decorate(ttk.Label(grid,padding=0),'next',host.app).grid(row=0,column=2*i+1,padx=8)
    paragraph(body,'Jedna grupa trafia w całości do TRAIN, VAL albo TEST.')
    if not mt:paragraph(body,copy.SPLIT_NOTE)


def balance_example(body):
    paragraph(body,'Przykład',strong=True)
    table=ttk.Treeview(body,columns=tuple(range(5)),height=4,show='headings',selectmode='none')
    for col,name in enumerate(copy.COLUMNS):
        align='e' if col else 'w'
        table.heading(col,text=name,anchor=align);table.column(col,width=px(body,105),anchor=align)
    for row in [('TRAIN',379,15,394,391),('VAL',47,0,47,47),('TEST',48,0,48,48),('Razem',474,15,489,486)]:
        table.insert('','end',values=row,tags=('total',) if row[0]=='Razem' else ())
    table.tag_configure('total',font=('Segoe UI',9,'bold'))
    table.pack(fill='x',pady=6)
    paragraph(body,'Z 15 prób przyjęto 12 i odrzucono 3. W TRAIN zapisano 379 + 12 = 391 obrazów.')
    for key in ('before','new','maximum','actual'):paragraph(body,copy.LABELS[key]+' — '+copy.HELP[key])


def explain(anchor,host,key):
    scrollable=key in ('mt_prep','mt_effects','mt_quality','mt_split','split','saved_split',
                       'balance','balance_procedural','preparation','quality','generator','saved_evaluation','clean_percent')
    win,body=card(anchor,copy.LABELS[key],scrollable=scrollable)
    protocol=host._pz1_protocol_state['protocol']
    mt=getattr(host,'_step4_dataset_mode','')=='plate'
    synthetic=protocol=='synthetic_experiment'
    if key=='source':key='mt_split' if mt else protocol
    paragraph(body,copy.HELP[key])
    if key in ('mt_prep','mt_effects','mt_split'):
        if key=='mt_split':_mt_source_terms(body)
        mt_example(body,host.app)
        if key=='mt_split':split_example(body,host,True)
    elif key=='mt_quality':
        mt_example(body,host.app,outlines=True)
        paragraph(body,copy.MT_OUTLINE_LIMIT)
    elif key in ('split','saved_split'):split_example(body,host,False)
    elif key=='composition':balance_example(body)
    elif key=='generator':thumbnails(body,host.app,procedural_only=True)
    elif key in ('origin','plain','procedural','augment','parents',*copy.DOMAINS):
        thumbnails(body,host.app)
        paragraph(body,copy.HELP['plain'] if key!='plain' else copy.HELP['procedural'])
        if key=='parents':paragraph(body,host._pz1_real_reason.get() or host._pz1_originals_var.get())
    elif key in ('balance','balance_procedural'):
        histogram_example(body,host.app)
        paragraph(body,copy.Q_NOTE if not synthetic else copy.Q_NOTE.split('. ')[0]+'.')
    elif key=='preparation':
        paragraph(body,copy.HELP['effects']);paragraph(body,copy.HELP['quality'])
        topic=getattr(getattr(host,'_pz1_balance_hint',None),'key','balance_procedural' if synthetic else 'balance')
        paragraph(body,copy.HELP[topic])
        paragraph(body,copy.Q_NOTE if not synthetic else copy.Q_NOTE.split('. ')[0]+'.')
    elif key=='clean_percent':
        thumbnails(body,host.app,procedural_only=True)
        paragraph(body,copy.EFFECT_EXAMPLE)
    if key in (*copy.DOMAINS,'mt_split'):
        for role,meaning in copy.ROLES:paragraph(body,role+'  ·  '+meaning)
    win.show_card()
    return win
