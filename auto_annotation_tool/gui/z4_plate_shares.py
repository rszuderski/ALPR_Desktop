"""Percentage editor for PZ1. The wheel changes proportions, never population sizes."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import random
import time
from copy import deepcopy
import tkinter as tk
from tkinter import font as tkfont, ttk

from PIL import Image, ImageTk

from ..synthetic_plates.grammar import CATEGORIES, NAMES, generate_number
from ..synthetic_plates.profiles import combinations, geometry_spec
from ..synthetic_plates.render import render_clean
from ..training.pz1_image_count import SHARE_TOTAL, group_forecast, redistribute
from ..training.pz1_plate_shares import from_weights, weights_for, variant_keys
from .z4_share_graph import draw as draw_rings
from .z4_effects_ui import watch_value, wrap
from .z4_pz1_copy import EFFECTS as E, LABELS
from .z4_pz1_help import px


def percent(units):
    return f'{units/100:.2f}'.rstrip('0').rstrip('.').replace('.',',')


def parse_percent(text):
    raw=text.strip().removesuffix('%').strip().replace(',','.')
    try:
        if not raw or any(c not in '0123456789.' for c in raw):
            raise ValueError
        value=Decimal(raw)*100
        if not 0<=value<=SHARE_TOTAL or int(value)!=value:
            raise ValueError
        return int(value)
    except (InvalidOperation,ValueError):
        raise ValueError(E['share_percent']+' · 0–100%') from None


def overall_display(share,variants):
    """Round only for display and apportion the last hundredths deterministically."""
    products={k:n*share for k,n in variants.items()}
    rounded={k:v//SHARE_TOTAL for k,v in products.items()}
    order=sorted(products,key=lambda k:products[k]%SHARE_TOTAL,reverse=True)
    for k in order[:share-sum(rounded.values())]:
        rounded[k]+=1
    return rounded


def label_sides(anchors):
    """Keep the two stacks balanced, transferring labels only at the poles."""
    right=sorted((a for a in anchors if a[0]>=0),key=lambda a:a[1])
    left=sorted((a for a in anchors if a[0]<0),key=lambda a:a[1])
    crowded,free=(left,right) if len(left)>len(right) else (right,left)
    while len(crowded)>len(free)+1:
        if abs(crowded[0][0])<=abs(crowded[-1][0]):
            free.insert(0,crowded.pop(0))
        else:
            free.append(crowded.pop())
    return right,left


def example(key,seed,prefixes,backend):
    """Use the generator worker and its current renderer. No files or effects."""
    g,c=key
    text=generate_number(c,random.Random(seed),geometry=g,allowed_prefixes=prefixes).text
    sample=render_clean(text,c,seed=seed,geometry=g,quality={'supersampling':1},backend=backend)
    w,h=sample.reference['physical_size_mm']
    rgb=Image.fromarray(sample.image[:,:,::-1])
    return rgb.resize((rgb.width,round(rgb.width*h/w)),Image.Resampling.LANCZOS)


@dataclass
class WheelEdit:
    """One explicit, reversible edit. Preserve legacy weights before rounding."""
    key: str
    groups: dict
    weights: list
    modified: bool
    lanes: dict
    remainder: int = 0


class ShareWheel(tk.Canvas):
    """The two planes share one coordinate system for rendering and hit tests."""
    def __init__(self,parent,editor):
        self.editor=editor
        self.owner=editor.owner
        self.dpi=parent.winfo_fpixels('1i')/96
        palette=self.owner.palette
        self.bg=palette.get('panel') or palette.get('bg') or ttk.Style(parent).lookup('TFrame','background')
        self.fg=palette.get('fg') or ttk.Style(parent).lookup('TLabel','foreground')
        super().__init__(parent,width=1,height=px(parent,232),bg=self.bg,highlightthickness=1,
                         highlightbackground=self.bg,bd=0,takefocus=True)
        self.colors=[palette.get(name) or fallback for name,fallback in (
            ('success',self.fg),('warning',self.fg),('fg',self.fg),('model_role_vehicle',self.fg),('error',self.fg))]
        def rgb(color):
            return tuple(v//257 for v in self.winfo_rgb(color))
        self.paper=rgb(self.bg)
        self.rgb=[]
        for i,col in enumerate(self.colors):
            tone=rgb(col)
            if tone==self.paper or tone in self.rgb:
                tone=tuple(round(a*.56+b*.44) for a,b in zip(self.rgb[i-3],self.paper))
                self.colors[i]='#%02x%02x%02x'%tone
            self.rgb.append(tone)
        self.configure(highlightcolor=self.colors[0])
        self.origin=-math.pi/2
        self.adjustment=None
        self.wheel_unit=1 if self.tk.call('tk','windowingsystem')=='aqua' else 120
        self.cache={}
        self.pending=set()
        self.labels={}
        self.percent_boxes={}
        self.lanes={}
        self.sectors={}
        self.focus_key=None
        self.caption=tkfont.nametofont('TkSmallCaptionFont',root=self)
        self._compact_images={}
        self.data={}
        self.job=self.future=None
        self.phase=self.target=0.
        self.category=None
        self.revision=0
        self.backend_kind=None
        self._last_frame=self.ring=None
        self._selection=None
        self.bind('<Configure>',self.redraw)
        self.bind('<Button-1>',self.press)
        self.bind('<Button-3>',self.open_child)
        for seq in ('<MouseWheel>','<Button-4>','<Button-5>'):
            self.bind(seq,self.scroll_share)
        for seq in ('<Button-1>','<Button-2>','<Button-3>'):
            self.owner.bind(seq,self.outside,add='+')
        self.bind('<FocusOut>',self.finish_adjustment)
        self.bind('<Motion>',self.hover)
        for key,d in (('Left',-100),('Right',100),('Down',-10),('Up',10)):
            self.bind('<'+key+'>',lambda e,delta=d:self.adjust(delta))
            self.bind('<Shift-'+key+'>',lambda e,sign=1 if d>0 else -1:self.adjust(sign))
        for seq in ('<Return>','<space>','<Shift-F10>'):
            self.bind(seq,self.enter)
        self.bind('<Destroy>',self.dispose)

    def dispose(self,event):
        self.adjustment=None
        if self.job is not None:
            self.after_cancel(self.job)
        if self.future is not None:
            self.future.cancel()
        self.cache.clear()
        self._compact_images.clear()
        self.ring=None

    def sync(self,values):
        self.data=values
        if self.focus_key not in self.data:
            self.focus_key=next((k for k,n in values.items() if n),None)
        self.redraw()

    def move_to(self,category):
        self.finish_adjustment()
        self.percent_boxes.clear()
        self.start_phase=self.phase
        self.target=float(category is not None)
        if category is not None:
            self.category=category
        else:
            self.focus_key=self.category
        self.started=time.perf_counter()
        self.labels.clear()
        self.sectors.clear()
        self.focus_set()
        self._selection=category

    def examples(self):
        owner=self.owner
        if owner.closed or owner.render_backend is None:
            return
        self.redraw()
        try:
            seed=int(owner.seed.get())+owner.sample_index
        except ValueError:
            return
        backend=owner.render_backend
        for key in self.editor.visible_pairs():
            raw=owner.variables[key][1].get()
            stamp=(key,seed,raw)
            if self.cache.get(key,(None,))[0]==stamp or stamp in self.pending:
                continue
            self.pending.add(stamp)
            def work(stamp=stamp):
                k,n,p=stamp
                if owner.closed or backend is not owner.render_backend:
                    return None
                try:
                    return example(k,n,[s.strip() for s in p.split(',') if s.strip()],backend)
                except (ValueError,RuntimeError,MemoryError) as exc:
                    return str(exc)
            def show(image, stamp=stamp):
                self.pending.discard(stamp)
                if owner.closed or image is None:
                    return
                k,n,raw=stamp
                if raw!=owner.variables[k][1].get() or not owner.seed.get().strip().isdigit() or n!=int(owner.seed.get())+owner.sample_index:
                    return
                if isinstance(image,str):
                    owner.status.set(image)
                    return
                self._compact_images.pop(k,None)
                self.cache[k]=(stamp,image)
                self.redraw()
            owner._run(work,show)

    def redraw(self,event=None):
        self.revision+=1
        if self.job is None and not self.owner.closed:
            self.job=self.after_idle(self.paint)

    def paint(self):
        # Keep at most one readback in flight during a burst of wheel events.
        self.job=None
        if self.owner.closed:return
        if self.future is not None:
            if not self.future.done():
                self.job=self.after(4,self.paint)
                return
            future,self.future=self.future,None
            try:
                raster=future.result()
            except Exception as exc:
                self.owner.status.set(str(exc))
                return
            # Always present a completed frame of the current wheel session.
            # A switch of level or thumbnail invalidates that session.
            current=self.submitted==self.revision
            same_edit=self.adjustment is not None and self.adjustment is self.submitted_edit
            if (current or same_edit) and self.submitted_size==self.size():
                self.present(raster,*self.layout)
                if current and self.phase==self.target:
                    return
        w,h=self.size()
        if w<100 or h<20 or not self.data:return
        if self.phase!=self.target:
            t=min(1.,(time.perf_counter()-self.started)/(.36*max(.35,abs(self.target-self.start_phase))))
            value=self.start_phase+(self.target-self.start_phase)*t*t*(3.-2.*t)
            # Do not jump to the last frame after a busy generator job.
            phase=self.phase+max(-.14,min(.14,value-self.phase))
            if abs(phase-self.target)<.0001:phase=self.target
        else:
            phase=self.target
        s=self.dpi
        radius=min(h*.41,w*.213,max(58*s,(w*.5-151*s)/1.44))
        cx,cy=w*.5,h*.5
        ox,oy=round(cx-1.47*radius)-2,round(cy-1.19*radius)-2
        size=round(radius*2.94)+5,round(radius*2.38)+5
        main=(cx-.74*radius*phase,cy-.46*radius*phase,radius*(1.-.39*phase),
              self.origin)
        child=(cx+radius*(.68-.24*phase),cy+radius*(.28-.14*phase),
               radius*(.48+.52*phase),self.origin)
        def local(disc):
            x,y,r,angle=disc
            return x-ox,y-oy,r,angle
        groups=self.editor.groups
        front=tuple(groups[self.category]['variants'][g] for g in variant_keys(self.category)) if self.category else ()
        args=size,self.paper,self.rgb,local(main),local(child),tuple(groups[c]['share'] for c in CATEGORIES),front,phase
        backend=self.owner.render_backend
        self.submitted=self.revision
        self.submitted_edit=self.adjustment
        self.submitted_values=self.data.copy()
        self.submitted_size=(w,h)
        self.layout=ox,oy,main,child,phase,w,h
        self.backend_kind=getattr(backend,'kind',None)
        self._drawing=(self.backend_kind,args)
        if self._last_frame==self._drawing and self.ring is not None and self.phase==self.target:
            self.present(None,*self.layout)
            return
        self.future=self.owner.worker.submit(draw_rings,backend,*args)
        self.job=self.after(4,self.paint)

    def size(self):
        return self.winfo_width()-2,self.winfo_height()-2

    def present(self,raster,ox,oy,main,child,phase,w,h):
        previous=self.phase
        self.phase=phase
        self.delete('overlay')
        if raster is not None:
            self._last_frame=self._drawing
            if self.ring is None or self.ring.width()!=raster.width or self.ring.height()!=raster.height:
                self.delete('discs')
                self.ring=ImageTk.PhotoImage(raster,master=self)
                self.create_image(ox,oy,image=self.ring,anchor='nw',tags='discs')
            else:
                self.ring.paste(raster)
                self.coords('discs',ox,oy)
        self.labels.clear()
        self.sectors.clear()
        self.percent_boxes.clear()
        self.lanes.clear()
        self.rear=main
        detail=self.editor.category
        cx,cy,r,angle=child if detail else main
        self.center=(cx,cy)
        self.radius=r
        s=self.dpi
        def tone(color,amount):
            return '#%02x%02x%02x'%tuple(round(x*amount+y*(1-amount)) for x,y in zip(color,self.paper))
        fg=self.rgb[2]
        if phase>.08:
            x,y,b,_=main
            c=self.category
            n=self.editor.groups[c]['share']
            self.create_text(x,y-7*s,text=percent(n)+'%',font=('Segoe UI Semibold',11),
                             fill=tone(fg,phase*.64),tags='overlay')
            if b*.98>=self.caption.measure(NAMES[c]):
                self.create_text(x,y+9*s,text=NAMES[c],font=self.caption,fill=tone(fg,phase*.64),tags='overlay')
        visibility=phase if detail else 1.-phase
        self.create_text(cx,cy-8*s,text='100%',fill=tone(fg,visibility),font=('Segoe UI Semibold',13),tags='overlay')
        if r>65*s:
            self.create_text(cx,cy+12*s,text=E['variants'] if detail else E['categories'],font=self.caption,
                             fill=tone(fg,visibility),tags='overlay')
        anchors=[]
        values=self.submitted_values
        for i,(key,value) in enumerate(values.items()):
            end=angle+math.tau*value/SHARE_TOTAL
            mid=(angle+end)*.5
            self.sectors[key]=(angle,end)
            anchors.append((math.cos(mid),math.sin(mid),key,i))
            angle=end
        active=[a for a in anchors if values[a[2]]]
        right,left=label_sides(active)
        # A zero share still has its own thumbnail and a dashed connector.
        for _,_,key,index in anchors:
            if values[key]:continue
            group=left if len(left)<=len(right) else right
            sign=1 if group is right else -1
            dy=max((-.84,.80,-.04,-.48,.42),key=lambda d:min(
                [abs(d-v[1]) for v in group]+[1.7]))
            group.append((sign*math.sqrt(1-dy*dy),dy,key,index))
            group.sort(key=lambda a:a[1])
        # Reserve the final lanes for both levels. Thumbnail layout never flips mid-flight.
        base_r=min(h*.41,w*.213,max(58*s,(w*.5-151*s)/1.44))
        left_x=w*.5-base_r*(1.35 if detail else 1.)
        for side,group in ((1,right),(-1,left)):
            for i,(dx,dy,key,index) in enumerate(group):
                # Freeze placement for the entire edit, including 0% ↔ 1%.
                # Recompute screen coordinates when the window is resized.
                slot=side,i,len(group)
                if self.adjustment:
                    slot=self.adjustment.lanes.get(key,slot)
                self.lanes[key]=slot
                sign,position,count=slot
                y=h*.5+(position-(count-1)*.5)*min(h/count,s*107)
                if not values[key]:
                    dx=sign*abs(dx)
                if values[key]==SHARE_TOTAL:
                    dx,dy=sign,0.
                if visibility>.19:
                    half=min(36*s,(h/count-6*s)*.5)
                    self._label(key,index,sign,y,half,dx,dy,left_x,w,visibility,
                                w*.5+base_r*(1.44 if detail else 1.),tone(fg,min(1.,(visibility-.19)*1.5)))
        if self.editor.edit is not None:
            self.editor.position_edit()
        if previous!=phase and phase==self.target:
            if self._selection:
                key=max(self.data,key=self.data.get)
                self._selection=None
                self.editor.select(key)
            self.examples()

    def _label(self,key,index,sign,y,half,dx,dy,left_x,width,visibility,right_x,ink):
        s=self.dpi
        cx,cy=self.center
        r=self.radius
        anchor=left_x-21*s if sign<0 else right_x+21*s
        edge=width-9*s if sign>0 else 9*s
        x1,x2=sorted((edge,anchor))
        mid=(x1+x2)*.5
        pair=self.editor.pair(key)
        if visibility>.34:
            self._connector(key,index,sign,dx,dy,anchor,y,visibility)
        self.labels[key]=(x1,y-half,x2,y+half)
        if self.adjustment and self.adjustment.key==key:
            accent=self.colors[0]
            pad=3*s
            self.create_rectangle(x1-pad,y-half,x2+pad,y+half,outline=accent,
                                  width=max(2,round(2*s)),tags=('overlay','active_share'))
            ink=accent
        available=max(12,round(x2-x1))
        # A low viewport has room for two lines, not three. Place the
        # percentage beside the plate and keep the native caption below.
        short=half<36*s
        compact=not short and available<151*s
        if short:
            line=self.caption.metrics('linespace')
            label_y=y+half-line*.5-2*s
            image_y=value_y=y-.5*line-s
            cap=max(12,round(available-65*s)),max(12,round(2*half-line-6*s))
        else:
            label_y=y+(28 if compact else 23)*s
            image_y=y-(19 if compact else 10)*s
            value_y=y+(9 if compact else -10)*s
            cap=int(available if compact else available-66*s),round(s*(32 if compact else 44))
        if pair in self.cache and visibility>.25:
            cached=self._compact_images.get(pair)
            if cached is None or cached[0]!=cap:
                thumb=self.cache[pair][1].copy()
                thumb.thumbnail(cap,Image.Resampling.LANCZOS)
                cached=(cap,ImageTk.PhotoImage(thumb,master=self))
                self._compact_images[pair]=cached
            self.create_image(mid if compact else x1+cap[0]*.5,image_y,image=cached[1],tags='overlay')
        amount=self.create_text(mid if compact else x2,value_y,
                         text=percent(self.submitted_values[key])+'%',anchor='center' if compact else 'e',
                         fill=ink,font=('Segoe UI Semibold',11),tags='overlay')
        ax,ay,bx,by=self.bbox(amount)
        self.percent_boxes[key]=(ax-3*s,ay-2*s,bx+3*s,by+2*s)
        title=geometry_spec(pair[0])['short_name'] if self.editor.category else NAMES[key]
        self.create_text(mid,label_y,text=title,fill=ink,font=self.caption,tags='overlay')

    def _connector(self,key,index,sign,dx,dy,anchor,y,visibility):
        """Route each leader outside the active disc and clear of the parent's caption."""
        s=self.dpi
        cx,cy=self.center
        r=self.radius
        active=bool(self.submitted_values[key])
        target=anchor-sign*8*s
        # Port, short radial lead, horizontal tangent, then the label lane.
        points=[(cx+dx*r,cy+dy*r)]
        a,b=cx+dx*(r+6*s),cy+dy*(r+6*s)
        points.append((a,b))
        if sign*dx<0:
            b=cy+math.copysign(r+7*s,dy)
            points.append((a,b))
        lane=cx+sign*(r+5*s)
        points.append((lane,b))
        if sign<0 and self.editor.category:
            x0,y0,r0,_=self.rear
            # The width between the two circles is intentionally narrow.
            # Round the caption on its top or bottom side before branching.
            guard=24*s if r0*.98>=self.caption.measure(NAMES[self.category]) else 16*s
            safe=y0+math.copysign(max(guard,abs(b-y0)),b-y0)
            if abs(safe-b)>.1:
                points[-1]=(lane,safe)
            points.append((x0-.45*r0,safe))
        points.append((target,y))
        alpha=(.96 if active else .52)*visibility
        rgb=self.rgb[index] if active else self.rgb[2]
        color='#%02x%02x%02x'%tuple(round(a*alpha+b*(1.-alpha)) for a,b in zip(rgb,self.paper))
        opts={} if active else {'dash':(3,4)}
        self.create_line(*points,fill=color,width=max(1,round(1.35*s)),joinstyle='round',
                         tags=('overlay','connector','link_'+key),**opts)
        if active:
            d=2.6*s
            self.create_oval(target-d,y-d,target+d,y+d,fill=color,outline='',tags='overlay')

    def label_at(self,x,y):
        if self.phase==self.target:
            for key,(x1,y1,x2,y2) in self.labels.items():
                if x1<=x<=x2 and y1<=y<=y2:return key
        return None

    def sector_at(self,x,y):
        if self.phase==self.target and self.sectors:
            dx,dy=x-self.center[0],y-self.center[1]
            if self.radius*.54<=math.hypot(dx,dy)<=self.radius:
                angle=(math.atan2(dy,dx)-self.origin)%math.tau+self.origin
                return next((k for k,(a,b) in self.sectors.items() if a<=angle<b),None)
        return None

    def percent_at(self,x,y):
        if self.phase==self.target:
            for k,(x1,y1,x2,y2) in self.percent_boxes.items():
                if x1<=x<=x2 and y1<=y<=y2:return k
        return None

    def hover(self,event):
        x,y=event.x,event.y
        cursor='xterm' if self.percent_at(x,y) else 'hand2' if self.label_at(x,y) or self.sector_at(x,y) else ''
        self.configure(cursor=cursor)

    def open_child(self,event):
        self.finish_adjustment()
        if self.editor.category:
            self.editor.navigate(None)
        else:
            key=self.label_at(event.x,event.y) or self.sector_at(event.x,event.y)
            if key:self.editor.navigate(key)
        return 'break'

    def enter(self,event):
        if self.adjustment:
            self.finish_adjustment()
        elif not self.editor.category and self.focus_key:
            self.editor.navigate(self.focus_key)
        return 'break'

    def outside(self,event):
        if event.widget is not self or event.num==2:
            self.finish_adjustment()

    def finish_adjustment(self,event=None,*,cancel=False):
        session=self.adjustment
        if session is None:return
        self.adjustment=None
        if self.owner.closed:return
        editor=self.editor
        editor.anchor=None
        if cancel or editor.groups==session.groups:
            editor.groups=session.groups
            editor.modified=session.modified
            if editor.weights()!=session.weights:
                editor.set_weights(session.weights)
        editor.update_hint()
        self.redraw()

    def press(self,event):
        if not self.editor.finish():return 'break'
        x,y=event.x,event.y
        amount=self.percent_at(x,y)
        tile=self.label_at(x,y)
        sector=self.sector_at(x,y)
        if self.adjustment and tile==self.adjustment.key and not amount:
            return 'break'
        self.finish_adjustment()
        if amount is not None:
            self.focus_key=amount
            return self.editor.edit_share(amount,on_wheel=True)
        if tile or sector:
            self.focus_set()
            self.focus_key=tile or sector
            if tile and not self.owner.busy:
                self.editor.anchor=None
                self.adjustment=WheelEdit(tile,deepcopy(self.editor.groups),self.editor.weights(),
                                          self.editor.modified,self.lanes.copy())
                self.editor.update_hint()
            self.editor.select(self.focus_key)
            self.redraw()
        elif self.editor.category and hasattr(self,'rear'):
            a,b,r,_=self.rear
            if math.hypot(x-a,y-b)<=r:self.editor.navigate(None)
        return 'break'

    def scroll_share(self,event):
        session=self.adjustment
        if session is None:
            return  # The form's existing scroll tag owns this event.
        if self.owner.closed or self.owner.busy:return 'break'
        grab=self.tk.call('grab','current',self)
        if grab and str(self.tk.call('winfo','toplevel',grab))!=str(self.owner):
            return 'break'
        delta={4:self.wheel_unit,5:-self.wheel_unit}.get(event.num,event.delta)
        step=1 if event.state & 1 else 100
        # Accumulate fractions from high-resolution wheels in hundredths of
        # a percentage point. Never send a second scroll to the outer form.
        total=session.remainder+int(delta)*step
        change=(1 if total>=0 else -1)*(abs(total)//self.wheel_unit)
        session.remainder=total-change*self.wheel_unit
        if change:
            self.adjust(change)
            if self.data[session.key] in (0,SHARE_TOTAL):
                session.remainder=0
        return 'break'

    def adjust(self,delta):
        key=self.adjustment.key if self.adjustment else self.focus_key
        if key not in self.data or self.phase!=self.target:return 'break'
        # Use the same proportions throughout one edit, even after hitting
        # 100%, so one downward tick can undo the final upward tick.
        keys=list(self.data)
        anchor=self.editor.anchor
        weights=anchor[1] if anchor and anchor[0]==key else list(self.data.values())
        others=sum(n>0 for k,n in zip(keys,weights) if k!=key)
        if not others:
            if delta<0 and self.adjustment:self.editor.hint.configure(text=E['share_last'])
            return 'break'
        value=max(0,min(SHARE_TOTAL,self.data[key]+delta))
        if SHARE_TOTAL-others<value<SHARE_TOTAL:
            value=SHARE_TOTAL if delta>0 else SHARE_TOTAL-others
        self.editor.change(key,value)
        return 'break'


class NumberRecipe:
    """One local draft for proportions and TRAIN class goals in procedural PZ1."""
    def __init__(self,owner,body,counts):
        from .z4_procedural_plan import TRAIN_SELECTIONS
        self.owner=owner
        self.counts=counts
        self.category=None
        self.groups=None
        self.modified=False
        self.keys=tuple(combinations())
        self.goals=dict((getattr(owner.host,'_pz1_class_goals',None) or {}).get('increments',{}))
        self.goals_changed=False
        self.histogram=None
        self.anchor=self.edit=None
        self.updating=True
        self.gap=gap=px(body,8)
        nav=self.nav=ttk.Frame(body)
        nav.grid(row=0,column=0,columnspan=3,sticky='ew')
        nav.columnconfigure(1,weight=1)
        self.back=ttk.Button(nav,text=E['categories'],command=lambda:self.navigate(None),width=12)
        self.back.grid(row=0,column=0,sticky='w',padx=(0,gap))
        self.context=ttk.Label(nav,font=('Segoe UI Semibold',10),padding=0)
        self.context.grid(row=0,column=1,sticky='w')
        self.heading=owner.image_count_label=ttk.Label(nav,font=('Segoe UI Semibold',10),padding=0)
        self.heading.grid(row=0,column=2,sticky='e')
        self.wheel=ShareWheel(body,self)
        self.wheel.grid(row=1,column=0,columnspan=3,sticky='nsew',pady=(gap,0))
        body.rowconfigure(1,weight=1)
        self.hint=ttk.Label(body,text=E['share_scroll'],width=1,padding=0)
        self.hint.grid(row=2,column=0,columnspan=3,sticky='ew',pady=gap)
        wrap(self.hint)
        holder=self.table_holder=ttk.Frame(body)
        holder.grid(row=3,column=0,columnspan=3,sticky='ew')
        self.columns=['geometry','category','count','overall','prefixes',*counts]
        table=owner.batch_table=ttk.Treeview(holder,columns=self.columns,show='headings',
                                             height=3,selectmode='browse')
        body_font=tkfont.nametofont('TkDefaultFont',root=owner)
        heading_font=tkfont.nametofont('TkHeadingFont',root=owner)
        samples={'geometry':[geometry_spec(g)['short_name'] for g,c in self.keys],
                 'category':list(NAMES.values()),'count':['100,00'],'overall':['100,00'],'prefixes':['WX, WY']}
        titles=dict(geometry='Geometria',category='Rodzaj',count=E['in_category'],
                    overall=E['in_plan'],prefixes='Wyróżniki')
        self.preferred={}
        for k in self.columns:
            title=titles.get(k,k.upper())
            align='e' if k in ('count','overall') or k in counts else 'w'
            table.heading(k,text=title,anchor=align)
            required=max(heading_font.measure(title),*(body_font.measure(value) for value in
                         samples.get(k,[str(counts.get(k,''))])))+gap
            self.preferred[k]=required
            table.column(k,anchor=align,width=required,minwidth=required,stretch=False)
        table.bind('<Configure>',self.size_columns,add='+')
        holder.columnconfigure(0,weight=1)
        table.grid(row=0,column=0,sticky='ew')
        self.bar=ttk.Scrollbar(holder,orient='vertical',command=table.yview)
        self.xbar=ttk.Scrollbar(holder,orient='horizontal',command=table.xview)
        def xscroll(a,b):
            self.xbar.set(a,b)
            if self.edit is not None:self.position_edit()
            if float(a)<=0 and float(b)>=1:
                self.xbar.grid_remove()
            elif not self.xbar.winfo_manager():
                self.xbar.grid(row=1,column=0,sticky='ew')
        table.configure(yscrollcommand=self.bar.set,xscrollcommand=xscroll)
        for g,c in self.keys:
            count,prefix=tk.IntVar(owner,0),tk.StringVar(owner)
            owner.variables[g,c]=count,prefix
            for var in (count,prefix):
                watch_value(owner,var,lambda *_:owner.update_plan())
        table.bind('<<TreeviewSelect>>',self.preview_row)
        table.bind('<Button-1>',self.press_table)
        table.bind('<Double-1>',self.begin_edit)
        table.bind('<Button-3>',self.open_row)
        table.bind('<Right>',self.open_row)
        for seq in ('<Return>','<F2>'):
            table.bind(seq,lambda e:self.begin_edit())
        owner.bind('<Escape>',self.escape,add='+')
        self.build_table()
        fields=ttk.Frame(body)
        fields.grid(row=5,column=0,columnspan=3,sticky='ew',pady=(gap,0))
        fields.columnconfigure(3,weight=1)
        ttk.Label(fields,text='Seed',padding=0).grid(row=0,column=0,sticky='w')
        seed=ttk.Entry(fields,textvariable=owner.seed,width=12)
        seed.grid(row=0,column=1,padx=(gap,2*gap),sticky='w')
        seed.bind('<Return>',lambda e:owner.preview())
        seed.bind('<FocusOut>',lambda e:owner.preview() if not owner.closed and owner.seed.get().isdigit() else None)
        ttk.Label(fields,text=E['plate_numbers'],padding=0).grid(row=0,column=2,sticky='w')
        self.options=TRAIN_SELECTIONS
        self.choice=ttk.Combobox(fields,values=TRAIN_SELECTIONS,width=19,state='readonly')
        self.choice.grid(row=0,column=3,sticky='w',padx=gap)
        self.choice.bind('<<ComboboxSelected>>',self.choose)
        if 'train' in counts:
            self.classes=owner._button(fields,LABELS['balance']+'…',self.open_histogram,'chart-no-axes-column')
            self.classes.grid(row=0,column=4,sticky='e')
        else:
            self.choice.configure(state='disabled')
        def arrange(event):
            compact=event.width<px(fields,565)
            if compact==getattr(fields,'compact',None):
                return
            fields.compact=compact
            if 'train' in counts:
                self.classes.grid_configure(row=int(compact),column=0 if compact else 4,
                    columnspan=4 if compact else 1,pady=(gap if compact else 0,0))
        fields.bind('<Configure>',arrange)
        self.updating=False

    def restored(self,config):
        self.updating=False
        self.anchor=None
        self.groups=deepcopy(config.get('plate_shares'))
        self.modified=bool(self.groups)
        if not self.groups:
            self.groups=from_weights(dict(zip(self.keys,self.weights())))
        balanced=self.goals or self.owner.mode.get()!='Losowy'
        self.choice.current(int(bool(balanced and 'train' in self.counts)))
        self.owner.update_plan()

    def weights(self):
        return [v[0].get() for v in self.owner.variables.values()]

    def values(self):
        if self.category:
            variants=self.groups[self.category]['variants']
            return {g:variants[g] for g in variant_keys(self.category)}
        return {key:self.groups[key]['share'] for key in CATEGORIES}

    def pair(self,key):
        if self.category:return key,self.category
        local=self.groups[key]['variants']
        return max(variant_keys(key),key=local.get),key

    def visible_pairs(self):
        return [self.pair(k) for k in self.values()]

    def build_table(self):
        table=self.owner.batch_table
        table.delete(*table.get_children())
        detail=self.category is not None
        visible=['geometry','count','overall','prefixes'] if detail else ['category','count']
        rows=variant_keys(self.category) if detail else CATEGORIES
        table.configure(displaycolumns=visible+list(self.counts),height=len(rows))
        self.size_columns()
        table.heading('count',text=E['in_category'] if detail else E['in_plan'])
        for key in rows:
            table.insert('','end',iid=key)
            if detail:table.set(key,'geometry',geometry_spec(key)['short_name'])
            else:table.set(key,'category',NAMES[key])
        self.back.state(['!disabled' if detail else 'disabled'])
        self.update_hint()
        table.xview_moveto(0)
        table.yview_moveto(0)

    def update_hint(self):
        key='share_adjust' if self.wheel.adjustment else 'variant_scroll' if self.category else 'share_scroll'
        # A shorter hint must not move the thumbnail away from the pointer.
        minimum=self.hint.winfo_reqheight()+2*self.gap if self.wheel.adjustment else 0
        self.hint.master.rowconfigure(2,minsize=minimum)
        self.hint.configure(text=E[key])

    def attach_scroll(self,form):
        self.form=form
        # Budget the top of the form for every variant. Settings below the
        # table remain reachable with the surrounding form's scrollbar.
        for item in (form.canvas,self.nav,self.table_holder,self.hint):
            item.bind('<Configure>',self.fit_chart,add='+')
        table=self.owner.batch_table
        table.bindtags((form.tag,*table.bindtags()))
        # Only the chart may handle a wheel event before FormScroll. If no
        # thumbnail was clicked, normal form scrolling remains in force.
        widget=str(self.wheel)
        self.wheel.bindtags((widget,*(tag for tag in self.wheel.bindtags() if tag!=widget)))

    def fit_chart(self,event):
        height=self.form.canvas.winfo_height()
        if height<2 or self.owner.closed:return
        body=self.hint.master
        hint=max(self.hint.winfo_reqheight()+2*self.gap,int(body.rowconfigure(2,'minsize')))
        room=height-self.nav.winfo_reqheight()-self.table_holder.winfo_reqheight()-hint-self.gap
        size=min(px(body,232)+2,max(px(body,164),room-2))
        if int(self.wheel.cget('height'))!=size-2:
            self.wheel.configure(height=size-2)
            body.rowconfigure(1,minsize=size+self.gap)

    def size_columns(self,event=None):
        table=self.owner.batch_table
        columns=table['displaycolumns']
        extra=max(0,table.winfo_width()-5-sum(self.preferred[k] for k in columns))
        for i,k in enumerate(columns):
            width=self.preferred[k]+extra//len(columns)+(i<extra%len(columns))
            if table.column(k,'width')!=width:
                table.column(k,width=width)
        self.position_edit()

    def escape(self,event):
        if self.wheel.adjustment:
            self.wheel.finish_adjustment(cancel=True)
            return 'break'
        if self.category:
            self.navigate(None)
            return 'break'

    def open_row(self,event):
        key=self.owner.batch_table.identify_row(event.y) if event.num==3 else self.owner.batch_table.focus()
        if not self.category and key in CATEGORIES:
            self.navigate(key)
            return 'break'

    def navigate(self,category):
        if category==self.category or not self.finish():return
        self.wheel.move_to(category)
        self.category=category
        self.anchor=None
        self.build_table()
        self.refresh()

    def select(self,key):
        table=self.owner.batch_table
        table.focus(key)
        table.selection_set(key)
        table.see(key)

    def preview_row(self,event):
        selection=self.owner.batch_table.selection()
        if not selection or selection[0] not in self.wheel.data:return
        key=selection[0]
        self.wheel.focus_key=key
        self.wheel.redraw()
        g,c=self.pair(key)
        geometry=geometry_spec(g)['name']
        if (self.owner.geometry_name.get()==geometry and self.owner.category.get()==NAMES[c]
                and not self.owner.manual.get() and self.owner.ready_preview):
            return
        self.owner.geometry_name.set(geometry)
        self.owner.category.set(NAMES[c])
        self.owner._geometry_changed()

    def change(self,key,value):
        values=self.values()
        keys=list(values)
        i=keys.index(key)
        if value==values[key]:return
        if not self.anchor or self.anchor[0]!=key:
            original=list(values.values())
            if not self.modified:
                weights=dict(zip(self.keys,self.weights()))
                if self.category:
                    raw=[weights[g,self.category] for g in keys]
                else:
                    raw=[sum(n for (_,c),n in weights.items() if c==k) for k in keys]
                if any(raw):original=raw
            self.anchor=key,original
        if not any(w for j,w in enumerate(self.anchor[1]) if j!=i):
            raise ValueError(E['share_last'])
        new=redistribute(self.anchor[1],i,value)
        if self.category:
            self.groups[self.category]['variants']=dict(zip(keys,new))
        else:
            for c,n in zip(keys,new):self.groups[c]['share']=n
        self.modified=True
        self.set_weights(weights_for(self.groups,self.keys))

    def set_weights(self,weights):
        self.updating=True
        try:
            for k,n in zip(self.keys,weights):
                var=self.owner.variables[k][0]
                if var.get()!=n:var.set(n)
        finally:
            self.updating=False
        self.owner.update_plan()

    def refresh(self):
        if self.updating or not self.groups:return
        owner=self.owner
        table=owner.batch_table
        weights=self.weights()
        values=self.values()
        self.wheel.sync(values)
        results={}
        problem=''
        for role,n in self.counts.items():
            try:
                results[role]=group_forecast(weights,n,owner.clean_percent.get(),owner.variants.get(),
                                             shares=self.groups if self.modified else None)
            except ValueError as exc:
                problem=problem or role.upper()+' — '+str(exc)
                results[role]=['—']*len(weights)
        overall=overall_display(self.groups[self.category]['share'],values) if self.category else {}
        for key,value in values.items():
            table.set(key,'count',percent(value))
            if self.category:
                indices=[self.keys.index((key,self.category))]
                table.set(key,'overall',percent(overall[key]))
                table.set(key,'prefixes',owner.variables[key,self.category][1].get())
            else:
                indices=[i for i,(_,c) in enumerate(self.keys) if c==key]
            for role,numbers in results.items():
                table.set(key,role,'—' if numbers[indices[0]]=='—' else sum(numbers[i] for i in indices))
        self.context.configure(text=(NAMES[self.category]+' · '+percent(self.groups[self.category]['share'])+'%')
                               if self.category else '')
        self.heading.configure(text='   ·   '.join(f'{r.upper()}  {n or 0}' for r,n in self.counts.items()))
        info=''
        if self.goals and 'train' in self.counts:
            info=f"{self.options[1]} · TRAIN · {len(self.goals)} klas · +{sum(self.goals.values())}"
        owner.plan.set(problem or info)
        owner.generate_button.configure(state='disabled' if problem else 'normal')

    def press_table(self,event):
        t=self.owner.batch_table
        item,col=t.identify_row(event.y),t.identify_column(event.x)
        if item and col=='#2' and t.identify_region(event.x,event.y)=='cell':
            return self.edit_share(item)

    def edit_share(self,item,on_wheel=False):
        if self.owner.busy or not self.finish():return 'break'
        self.select(item)
        return self.open_field(item,'count',on_wheel)

    def begin_edit(self,event=None):
        t=self.owner.batch_table
        item=t.identify_row(event.y) if event else t.focus()
        col=t.identify_column(event.x) if event else '#2'
        if not item or not col or col=='#0' or self.owner.busy:return
        column=t.column(col,'id')
        if column=='count':return self.edit_share(item)
        if column=='prefixes' and self.finish():return self.open_field(item,column,False)
        if not self.category and column=='category':
            self.navigate(item)
            return 'break'

    def open_field(self,item,column,on_wheel):
        self.wheel.finish_adjustment()
        table=self.owner.batch_table
        self.cell=(item,column)
        parent=self.wheel if on_wheel else table
        self.edit=field=ttk.Entry(parent,width=1,justify='right' if column=='count' else 'left')
        field.insert(0,table.set(item,column))
        self.position_edit()
        self.form.attach(field)
        field.focus_set()
        field.selection_range(0,'end')
        def end(save=True):
            if self.finish(save):parent.focus_set()
            return 'break'
        for key in ('<Return>','<KP_Enter>'):
            field.bind(key,lambda e:end())
        field.bind('<FocusOut>',lambda e:self.finish() if self.edit is field else None)
        field.bind('<Escape>',lambda e:end(False))
        if column=='count':
            def move(delta):
                if not self.finish():return 'break'
                keys=list(self.values())
                key=keys[(keys.index(item)+delta)%len(keys)]
                return self.edit_share(key,on_wheel)
            field.bind('<Tab>',lambda e:move(1))
            field.bind('<Shift-Tab>',lambda e:move(-1))
        return 'break'

    def position_edit(self):
        field=self.edit
        if field is None:return
        key,column=self.cell
        if field.master is self.wheel:
            box=self.wheel.percent_boxes.get(key)
            if not box:return
            x1,y1,x2,y2=box
            w=max(x2-x1,round(self.wheel.dpi*58))
            h=field.winfo_reqheight()
            x=max(1,min(self.wheel.winfo_width()-w-2,(x1+x2-w)/2))
            y=(y1+y2-h)/2
        else:
            box=self.owner.batch_table.bbox(key,column)
            if not box:
                field.place_forget()
                return
            x,y,w,h=box
        field.place(x=round(x),y=round(y),width=round(w),height=round(h))

    def finish(self,save=True):
        field=self.edit
        if field is None:return True
        key,column=self.cell
        try:
            if save:
                if column=='count':
                    self.change(key,parse_percent(field.get()))
                else:
                    self.owner.variables[self.pair(key)][1].set(field.get().strip())
                    self.wheel.examples()
                    self.owner.preview()
                self.owner.status.set('')
        except ValueError as exc:
            self.owner.status.set(str(exc))
            field.focus_set()
            return False
        self.edit=None
        field.destroy()
        return True

    def choose(self,event=None):
        if self.choice.current()==0:
            self.set_goals({})
        else:
            self.owner.mode.set('Zrównoważony')
            self.open_histogram()

    def set_goals(self,goals):
        from ..training.pz1_unified_plan import normalize_goals
        self.goals=normalize_goals(goals)
        self.goals_changed=True
        self.choice.current(int(bool(self.goals)))
        self.owner.mode.set('Zrównoważony' if self.goals else 'Losowy')
        self.refresh()

    def open_histogram(self):
        from .z4_character_balance import _CharacterClassDistributionDialog
        if self.histogram and self.histogram.window.winfo_exists():
            self.histogram.window.lift()
            return
        dialog=_CharacterClassDistributionDialog(self.owner.host,None,None,read_only=False,context='pz1_shared')
        dialog.requested_extra_by_symbol=dict(self.goals)
        dialog.recipe_goals=self.set_goals
        self.histogram=dialog
        dialog.show()
        dialog.window.transient(self.owner)
        dialog.window.grab_set()
        def closed(event):
            if event.widget is dialog.window:
                self.histogram=None
                dialog.recipe_goals=None
        dialog.window.bind('<Destroy>',closed,add='+')
