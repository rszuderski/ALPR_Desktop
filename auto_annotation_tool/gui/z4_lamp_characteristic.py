"""Read-only angular map and sections from the active lamp's emission model."""
from dataclasses import replace
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image,ImageTk

from . import z4_effects_ui as ui
from .z4_pz1_copy import EFFECTS as E
from ..training.plate_scene_profile import current_scene
from ..synthetic_plates.lamp_housing import characteristic


class LampCharacteristic(ttk.Frame):
    def __init__(self,parent,editor,index):
        super().__init__(parent)
        self.editor,self.index=editor,index
        self.job=None;self.photo=None;self.key=None;self.data=None;self.expanded=False
        self.columnconfigure(0,weight=1)
        self.button=ui.button(self,editor.ui,E['lamp_characteristic'],self.toggle,'expand')
        self.button.grid(row=0,column=0,sticky='ew',pady=ui.px(self,4))
        self.canvas=tk.Canvas(self,width=1,height=ui.px(self,190),highlightthickness=0,bd=0,
                              background=editor.ui.palette['bg'],takefocus=False)
        self.canvas.bind('<Configure>',lambda _:self.paint())
        self.canvas.bind('<Map>',lambda _:self.schedule())
        self.bind('<Destroy>',self.close)

    def toggle(self):
        self.expanded=not self.expanded
        if self.expanded:
            self.canvas.grid(row=1,column=0,sticky='ew')
            self.schedule()
        else:
            self.canvas.grid_remove()
            if self.job is not None:self.after_cancel(self.job);self.job=None
        from .z4_pz1_help import decorate
        decorate(self.button,'collapse' if self.expanded else 'expand',self.editor.ui,16)

    def schedule(self):
        if self.expanded and self.job is None:self.job=self.after(30,self.refresh)

    def refresh(self):
        self.job=None
        if not self.expanded or not self.canvas.winfo_ismapped():return
        try:
            prefix=f'lamp{self.index}_'
            values={k:v.get() for k,v in self.editor._scene_controls.items() if k.startswith(prefix) or k in ('lamp_layout','double_layout')}
            p=replace(current_scene(),seed=self.editor._effect_seed,**values)
            payload=getattr(self.editor,'_last_preview_payload',{}) or {}
            seed=(payload.get('geometry') or {}).get('procedural_effect_seed')
            session=getattr(getattr(self.editor,'_observer',None),'session',None)
            geometry=session.scene.base.reference.get('geometry_id','car_single') if session is not None else 'car_single'
            if seed is None:
                if session is not None:
                    from ..training.procedural_preview_snapshot import procedural_preview_seed
                    seed=procedural_preview_seed(session.scene.base,p)
            key=tuple(values.items()),seed,p.seed,geometry
            if key!=self.key:
                self.data=characteristic(p,self.index,seed,geometry=geometry)
                self.key=key;self.paint()
        except (ValueError,TypeError,tk.TclError):pass
        self.job=self.after(140,self.refresh)

    def paint(self):
        if self.data is None or not self.expanded:return
        c=self.canvas;w=c.winfo_width();gap=ui.px(c,8)
        if w<10:return
        fg=self.editor.ui.palette['fg'];bg=self.editor.ui.palette['bg']
        accent=self.editor.ui.style.lookup('PanelStatusSuccess.TLabel','foreground') or fg
        c.configure(bg=bg);c.delete('all')
        side=min(ui.px(c,142),int(w*.40))
        top=ui.px(c,24);x0=side+gap*4;x1=w-gap
        low=top+side
        angles,values=self.data
        a=np.float32(c.winfo_rgb(accent))/257.;b=np.float32(c.winfo_rgb(bg))/257.
        rgb=b+(a-b)*np.clip(values[...,None]/100.,0,1)
        self.photo=ImageTk.PhotoImage(Image.fromarray(np.rint(rgb).astype('uint8')).resize((side,side),Image.Resampling.BILINEAR),master=c)
        c.create_image(gap,top,anchor='nw',image=self.photo)
        c.create_text(gap,0,anchor='nw',text=E['lamp_map'],fill=fg,font='TkDefaultFont')
        c.create_text(x0,0,anchor='nw',text=E['lamp_sections'],fill=fg,font='TkDefaultFont')
        for value in (0,50,100):
            y=low-side*value/100.
            c.create_line(x0,y,x1,y,fill=fg,dash=(1,5))
            c.create_text(x0-gap/2,y,anchor='e',text=str(value),fill=fg,font='TkDefaultFont')
        middle=len(angles)//2
        for data,dash in ((values[middle],()),(values[:,middle],(5,3))):
            coords=[v for i,value in enumerate(data) for v in (x0+(x1-x0)*i/(len(data)-1),low-side*value/100.)]
            c.create_line(coords,fill=accent,width=ui.px(c,2),dash=dash)
        for pos,label,anchor in ((x0,'−80°','nw'),((x0+x1)/2,'0°','n'),(x1,'80°','ne')):
            c.create_text(pos,low+gap/2,anchor=anchor,text=label,fill=fg,font='TkDefaultFont')
        c.create_text(gap,low+gap*3,anchor='nw',text=E['lamp_sections_legend'],fill=fg,font='TkDefaultFont',width=w-gap*2)
        c.configure(height=max(ui.px(c,190),c.bbox('all')[3]+gap))

    def close(self,event):
        if event.widget is not self:return
        if self.job is not None:self.after_cancel(self.job);self.job=None
        self.photo=None
