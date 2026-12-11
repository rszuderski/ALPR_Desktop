"""Presentation helpers for the existing station window; no research state."""
import re
import tkinter as tk
from tkinter import ttk
from . import mobile_import_preferences as prefs
from .photo_presentation_layout import BG,CARD,TEXT,MUTED,ACCENT,BORDER,BUTTON,HOVER,DISABLED,SELECTION,configure_style,detail_tooltip


def styles(window):
    configure_style(window);s=ttk.Style(window)
    s.configure('Station.TNotebook',background=BG,bordercolor=BG,lightcolor=BG,darkcolor=BG,borderwidth=0,tabmargins=(0,0,0,6))
    s.configure('Station.TNotebook.Tab',font=('Segoe UI',10),padding=(16,7),background=BG,foreground=MUTED)
    s.map('Station.TNotebook.Tab',background=[('disabled',BG),('selected',CARD),('active',HOVER),('!selected',BG)],
        foreground=[('disabled',DISABLED),('selected',ACCENT),('!selected',MUTED)],bordercolor=[('focus',ACCENT),('!focus',BORDER)],
        lightcolor=[('!disabled',BORDER),('disabled',BORDER)],darkcolor=[('!disabled',BORDER),('disabled',BORDER)],
        expand=[('selected',(0,0,0,0)),('!selected',(0,0,0,0))],
        padding=[('selected',(16,7)),('!selected',(16,7))])
    s.layout('Focus.Station.TNotebook.Tab',[])
    s.configure('Tool.PhotoShow.TButton',padding=(7,3))
    s.configure('Primary.PhotoShow.TButton',background=ACCENT,foreground='white',padding=(16,8))
    s.map('Primary.PhotoShow.TButton',background=[('disabled','#dde5e0'),('active','#19543d'),('!disabled',ACCENT)],foreground=[('disabled',MUTED),('!disabled','white')])
    s.configure('Station.Title.TLabel',background=BG,foreground=TEXT,font=('Segoe UI',14,'bold'))
    s.configure('Station.Status.TLabel',background=BG,foreground=TEXT,font=('Segoe UI',10))
    s.configure('Station.Warning.TLabel',background='#fff3d5',foreground='#795414',font=('Segoe UI',10),padding=(8,5))
    s.configure('Station.Treeview',font=('Segoe UI',9),rowheight=26,background=CARD,fieldbackground=CARD,foreground=TEXT,bordercolor=BORDER,lightcolor=BORDER,darkcolor=BORDER)
    s.configure('Station.Treeview.Heading',font=('Segoe UI',9,'bold'))
    s.map('Station.Treeview',background=[('selected',SELECTION),('!selected',CARD)],
        foreground=[('disabled',DISABLED),('!disabled',TEXT)])
    s.configure('Station.Treeview.Heading',background=BUTTON,foreground=TEXT,bordercolor=BORDER)
    s.map('Station.Treeview.Heading',background=[('active',HOVER),('!active',BUTTON)],foreground=[('!disabled',TEXT),('disabled',DISABLED)])


class Fold:
    def __init__(self,parent,title,*,opened=False):
        self.frame=ttk.Frame(parent,style='PhotoShow.Content.TFrame');self.frame.pack(fill='x',pady=(0,8))
        self.title=title;self.opened=False
        self.button=ttk.Button(self.frame,style='Tool.PhotoShow.TButton',command=self.toggle);self.button.pack(fill='x')
        self.body=ttk.Frame(self.frame,padding=(8,8),style='PhotoShow.Content.TFrame')
        self.set(opened)
    def set(self,value):
        self.opened=bool(value);self.button.configure(text=('▾ ' if value else '▸ ')+self.title)
        if value:self.body.pack(fill='x')
        else:self.body.pack_forget()
    def toggle(self):self.set(not self.opened)


def tool(parent,text,command,tip):
    b=ttk.Button(parent,text=text,width=max(2,len(text)+1),command=command,style='Tool.PhotoShow.TButton')
    b.pack(side='left',padx=(0,4));v=tk.StringVar(b,value=tip);detail_tooltip(b,v);return b


def distance_diagram(parent):
    """Measurement endpoints only; this schematic does not measure the station."""
    scale=parent.winfo_fpixels('1i')/96
    canvas=tk.Canvas(parent,height=76*scale,width=240,background=CARD,highlightthickness=0)
    def draw(_=None):
        canvas.delete('all');w=max(180,canvas.winfo_width());left=22*scale;right=w-38*scale;y=38*scale
        canvas.create_line(left,20*scale,left,60*scale,fill=ACCENT,width=3*scale)
        canvas.create_rectangle(right+7*scale,23*scale,right+22*scale,59*scale,outline=MUTED,width=2*scale)
        canvas.create_oval(right,33*scale,right+8*scale,43*scale,outline=ACCENT,width=2*scale)
        canvas.create_line(left+3*scale,y,right-3*scale,y,arrow='both',fill=ACCENT,width=1.5*scale)
        canvas.create_text(left,10*scale,text='Ekran TV',anchor='w',fill=TEXT,font=('Segoe UI',8))
        canvas.create_text(w-8*scale,10*scale,text='Obiektyw',anchor='e',fill=TEXT,font=('Segoe UI',8))
        canvas.create_text((left+right)/2,58*scale,text='odległość',fill=MUTED,font=('Segoe UI',8))
    detail_tooltip(canvas,tk.StringVar(canvas,value='Schemat miejsc pomiaru: od powierzchni ekranu TV do przedniej powierzchni obiektywu. Program nie mierzy tej odległości.'))
    canvas.bind('<Configure>',draw,add='+');return canvas


def zoom(canvas,value=None,factor=None):
    controller=getattr(canvas,'_station_view',None)
    if controller:controller.manual()
    state=canvas.get_view_state();state['zoom_level']=value if value is not None else max(.05,min(8,canvas.get_zoom_level()*factor))
    canvas.set_view_state(state)
    if controller:controller.notify()


class PreviewView:
    """Connect resize/toolbar events to the existing full-raster canvas API."""
    def __init__(self,canvas,changed=lambda:None):
        self.canvas=canvas;self.changed=changed;self.fitted=True;self.job=None;self.size=(1,1);self.placeholder=''
        canvas._station_view=self;canvas.show_info=False;canvas.set_interaction_delegate(self)
        canvas.bind('<Configure>',self.resize,add='+');canvas.bind('<Destroy>',self.dispose,add='+')
        for key in ('<Home>','<r>','<R>'):canvas.bind(key,lambda e:self.manual(),add='+')
    def fit(self):
        self.fitted=True;self.canvas.fit_to_view();self.size=(self.canvas.winfo_width(),self.canvas.winfo_height());self.notify()
    def manual(self):
        self.fitted=False
        if self.job:self.canvas.after_cancel(self.job);self.job=None
        self.size=(self.canvas.winfo_width(),self.canvas.winfo_height())
    def notify(self):self.changed()
    def empty(self,text):
        self.placeholder=text;self.canvas.clear_image();self.render()
    def show_empty(self):
        c=self.canvas;c.delete('station_empty')
        if c.original_image is None and self.placeholder:
            c.create_text(c.winfo_width()/2,c.winfo_height()/2,text=self.placeholder,
                width=max(200,min(680,c.winfo_width()-48)),justify='center',fill=TEXT,font=('Segoe UI',12),tags='station_empty')
    def on_zoomable_canvas_zoom(self,*_):self.manual();self.notify();return False
    def on_zoomable_canvas_press(self,*_):self.manual();return False
    def resize(self,_event=None):
        if self.job:self.canvas.after_cancel(self.job)
        self.job=self.canvas.after(35,self.render)
    def render(self):
        self.job=None;c=self.canvas
        if c.original_image is not None:
            if self.fitted:c.fit_to_view()
            else:
                z=c.get_zoom_level();x,y=c.get_image_origin();w,h=self.size
                c.set_view_state(dict(zoom_level=z,center_img_x=(w/2-x)/z,center_img_y=(h/2-y)/z))
        self.size=(c.winfo_width(),c.winfo_height());self.show_empty();self.notify()
    def dispose(self,event):
        if event.widget is self.canvas and self.job:self.canvas.after_cancel(self.job);self.job=None


class WindowPlacement:
    """Debounced UI-only preferences; no profile, photograph or exclusion access."""
    def __init__(self,window):
        self.window=window;self.job=None;self.suspended=False;self.last=None
        store=prefs.session();saved=store.get('station_window','placement',{}) if store else {}
        normal=saved.get('normal','1280x900+60+40');match=re.fullmatch(r'(\d+)x(\d+)([+-]\d+)([+-]\d+)',str(normal))
        if not match:normal='1280x900+60+40'
        self.normal=normal;self.state='zoomed' if saved.get('state')=='zoomed' else 'normal'
        window.geometry(normal);window.resizable(True,True);window.update_idletasks()
        # Keep the restored title bar reachable if a monitor was unplugged.
        try:
            import windows_dpi
            monitors=windows_dpi.final_monitors();x,y=window.winfo_x(),window.winfo_y()
            valid=any(m['x']<=x<m['x']+m['w']-64 and m['y']<=y<m['y']+m['h']-48 for m in monitors)
            if not valid:
                m=next((m for m in monitors if m.get('primary')),monitors[0]);window.geometry(f"{min(1280,m['w']-48)}x{min(900,m['h']-100)}+{m['x']+24}+{m['y']+24}")
                self.normal=window.geometry()
        except (OSError,ValueError,IndexError,KeyError,tk.TclError):pass
        if self.state=='zoomed':window.state('zoomed')
        window.bind('<Configure>',self.changed,add='+')
    def changed(self,event):
        if event.widget is not self.window or self.suspended:return
        state=self.window.state()
        if state not in ('normal','zoomed'):return
        self.state=state
        if state=='normal':self.normal=self.window.geometry()
        if self.job:self.window.after_cancel(self.job)
        self.job=self.window.after(500,self.save)
    def save(self):
        self.job=None;value=dict(normal=self.normal,state=self.state)
        if self.suspended or value==self.last:return
        store=prefs.session()
        if store:
            store.set('station_window','placement',value);store.save_session()
        self.last=value
    def close(self):
        if self.job:self.window.after_cancel(self.job);self.job=None
        self.save()
