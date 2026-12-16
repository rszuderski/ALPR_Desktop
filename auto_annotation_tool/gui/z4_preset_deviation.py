"""Pinned preset controls with independent numeric ranges and per-image probabilities."""
from dataclasses import replace
import math
import tkinter as tk
from tkinter import ttk

from ..training.augmentation_ranges import RangeDraft, public_specs, dependency_note, GROUP_LABELS
from ..training.plate_scene_profile import current_scene
from . import z4_effects_ui as ui
from .form_scroll import FormScroll
from .z4_pz1_copy import EFFECTS as E, EFFECT_MODES
from .z4_pz1_help import px


def active_parameters(profile, source_size=None):
    """Detect current effects for the picker; this is not the deviation catalog."""
    explicit = (profile.manual_randomness.get('overrides',{})
                if profile.randomness_mode=='manual' else {})
    defaults = current_scene()
    spatial=getattr(profile,"scene_version",False)
    scene=profile if spatial else defaults
    clouds = scene.air_fog or scene.air_dust or scene.air_smoke
    falling = scene.air_rain or scene.camera_snow
    air = clouds or falling
    gates = {
        'air_phase': clouds, 'air_direction': clouds, 'air_scatter': air,
        'dirt_flow_wind_strength': air and profile.dirt_flow_wind_strength,
        'dirt_flow_air_angle': air and profile.dirt_flow_wind_strength,
        'motion_ms': falling or scene.motion_kmh,
        'night_light_warmth': profile.night_light_strength and
            (profile.night_light_strength!=defaults.night_light_strength or
             profile.night_light_warmth!=defaults.night_light_warmth),
        'mud_water': scene.mud_mm and scene.mud_cover, 'mud_cover': scene.mud_mm,
        'asymmetry': scene.bend_mm or scene.vertical_mm,
        'relief_bounce_strength':profile.relief_bounce_depth>1,
        'relief_bounce_depth':profile.relief_bounce_depth>1,
    }
    neutral = {'saturation_limit','geometry_scale','detail_scale','scene_camera_z',
               'night_light_strength','dark_relief_strength'}
    mt = profile.task_target=='plate'
    if mt and hasattr(profile,'frame_version'):
        cloud = profile.mt_air_fog or profile.mt_air_dust or profile.mt_air_smoke
        rain = profile.mt_air_rain or profile.mt_camera_snow
        glass = profile.mt_glass_enabled and (profile.mt_camera_drops or profile.mt_glass_dust or profile.mt_glass_insects)
        gates.update(mt_air_phase=cloud,mt_air_direction=cloud,mt_air_scatter=cloud or rain,
                     mt_motion_ms=rain,mt_wind_force=cloud or rain,
                     mt_glass_tilt=glass,mt_glass_curve=glass)
    for spec in public_specs(profile.task_target,source_size,spatial='mt' if mt and hasattr(profile,'frame_version') else spatial):
        if mt and hasattr(profile,'frame_version') and spec.group=='glass':
            if not profile.mt_glass_enabled:continue
            if spec.key in ('mt_glass_tilt','mt_glass_curve') and profile.mt_glass_shape=='flat':continue
        if not mt and not spatial and spec.group=='weather':continue
        if mt and not profile.rain_strength and spec.key.startswith('rain_'):continue
        if spec.kind!='number' or spec.fixed_reason or len(spec.fields)!=1:
            continue
        key = spec.key
        value = getattr(profile,key)
        if not spec.minimum<=value<=spec.maximum:
            continue
        state = explicit.get(key,{})
        if spec.activation and state.get('probability')==0:
            continue
        if key in explicit and (state.get('enabled') or state.get('probability',0)>0):
            yield spec
            continue
        if not spatial and not spec.activation:
            if key.startswith("dirt_flow_") and not profile.dirt_flow_points:continue
            if key=="contour_detection_sensitivity" and value==getattr(defaults,key):continue
        if key.startswith('traffic_headlight'):
            index = 2 if 'headlight_2' in key else 3 if 'headlight_3' in key else 1
            if index>profile.traffic_headlight_count:
                continue
        if spec.requires:
            active = all((explicit[field]['probability']>0 if 'probability' in explicit.get(field,{})
                          else bool(getattr(profile,field))) for field in spec.requires)
        elif key in gates:
            active = gates[key]
        elif (key.startswith('strap_') and key!='strap_count') or key=='pressure_mm':
            active = profile.strap_count
        elif key in neutral:
            active = value and value!=getattr(defaults,key)
            if key=='saturation_limit':
                active = value!=1
        else:
            active = value!=0
        if active:
            yield spec


def deviation_parameters(profile, source_size=None,*,source_layout=None):
    """Expose scalar ranges and the procedural plate's material switch.

    Dependencies still belong to the renderer: varying a lamp's power cannot
    enable its switch. Retired controls, automatic positions and an explicitly
    disabled windshield are not editable numeric properties of this scene.
    """
    spatial = getattr(profile, 'scene_version', False)
    mt = profile.task_target == 'plate'
    frame = mt and hasattr(profile, 'frame_version')
    for spec in public_specs(profile.task_target, source_size, spatial='mt' if frame else spatial,source_layout=source_layout):
        if spec.fixed_reason or len(spec.fields) != 1:
            continue
        if spec.key == 'plate_seal':
            yield spec
            continue
        if spec.kind != 'number':
            continue
        if not mt and not spatial and spec.group == 'weather':
            continue
        if mt and not profile.rain_strength and spec.key.startswith('rain_'):
            continue
        if frame and spec.group == 'glass':
            if not profile.mt_glass_enabled:
                continue
            if spec.key in ('mt_glass_tilt', 'mt_glass_curve') and profile.mt_glass_shape == 'flat':
                continue
        value = getattr(profile, spec.key)
        if spec.minimum <= value <= spec.maximum:
            yield spec


def base_modified(profile, spec):
    """Compare values, not slider history or the presence of a random range."""
    defaults = type(profile).__dataclass_fields__
    from ..training.plate_scene_profile import NEW_SCENE_DEFAULTS,is_current
    new=NEW_SCENE_DEFAULTS if is_current(profile) else {}
    return any(getattr(profile, key) != new.get(key,defaults[key].default) for key in spec.fields)


def endpoints(spec,base,delta):
    return max(spec.minimum,base-delta),min(spec.maximum,base+delta)


def fmt(number):
    return f"{number:.4f}".rstrip('0').rstrip('.').replace('.',',')


def chance_specs(profile, source_size=None,*,source_layout=None):
    """Only real effect gates, independent of the current numeric strength."""
    spatial=getattr(profile,'scene_version',False)
    mt = profile.task_target=="plate"
    return [s for s in public_specs(profile.task_target,source_size,spatial="mt" if mt and hasattr(profile,"frame_version") else spatial,source_layout=source_layout)
            if not (mt and hasattr(profile,'frame_version') and s.group=='glass' and not profile.mt_glass_enabled)
            and not (mt and s.key=='rain_strength' and not profile.rain_strength)
            and (mt or spatial or s.group!='weather') and (s.activation or s.kind=='bool') and not s.fixed_reason]


def probability(draft,spec):
    value=getattr(draft.profile,spec.key)
    state=draft.overrides.get(spec.key,{})
    # Match the v3 sampler: a range from zero has an implicit 100% gate.
    # An explicit 0% remains authoritative, even with a non-zero deviation.
    varying=state.get('enabled') and state.get('delta',0)>0
    if spec.key=='dent_mm' and not draft.profile.dent_count and not varying:
        return 0
    return state.get('probability',100 if value or varying else 0)


def initial_strength(spec):
    if spec.key=='strap_count':
        return int(max(1,spec.step))
    if spec.key.startswith('traffic_headlight'):
        return .65
    return round(max(spec.step, round(.25*spec.maximum/spec.step)*spec.step),7)


def adjust_probability(draft,spec,percent,base=None):
    """Supply a real on-state for a newly enabled numeric gate, preserving the original if present."""
    if spec.key == 'plate_seal':
        # A plain on/off setting needs no sampling rule. Do not switch a
        # fixed/realistic profile to manual and reroll all its other effects.
        if percent in (0, 100) and spec.key not in draft.overrides:
            draft.profile = replace(draft.profile, plate_seal=bool(percent))
            return
        draft.set_probability(spec, percent)
        draft.profile = replace(draft.profile, plate_seal=percent > 0)
        return
    if spec.kind!='bool':
        old=getattr(draft.profile,spec.key)
        value=old if base is None else base
        if spec.key=='strap_count' and spec.step==2 and value==1 and percent:
            if base is not None:raise ValueError(spec.label)
            value=2
        if not math.isfinite(value) or not spec.minimum<=value<=spec.maximum:
            raise ValueError(spec.label)
        varying=draft.overrides.get(spec.key,{}).get('enabled',False)
        if percent and not value and not varying:
            value=initial_strength(spec)
        if spec.integer:
            value=int(round(value))
        restore_count = spec.key=='dent_mm' and percent and not draft.profile.dent_count
        if old!=value or restore_count:
            changes={spec.key:value}
            if restore_count:
                changes['dent_count']=1
            if spec.key.startswith('traffic_headlight') and value:
                index=2 if '_2_' in spec.key else 3 if '_3_' in spec.key else 1
                changes['traffic_headlight_count']=max(draft.profile.traffic_headlight_count,index)
            draft.profile=replace(draft.profile,**changes).normalized()
            if not old and not draft.overrides.get(spec.key,{}).get('enabled'):
                draft.set(spec,False,0)
    draft.set_probability(spec,percent)


class ParameterLine(ttk.Frame):
    """One range or probability. Only the explicitly focused scale owns the wheel."""
    def __init__(self, panel):
        super().__init__(panel.viewport)
        self.slot=panel.viewport.create_window(0,0,anchor='nw',window=self,state='hidden')
        self.rowconfigure(0,weight=1)
        self.panel = panel
        self.gap = gap = panel.gap
        self.enabled = False
        self.toggle = None
        self.name = ttk.Label(self, width=1, anchor='w', padding=0)
        self.name.grid(row=0, column=0, sticky='ew', padx=gap//2)
        self.name.bind('<Button-1>', lambda e: self.activate())
        self.name.bind('<Enter>',self.hint)
        self.name.bind('<Leave>',lambda _:panel.picker.owner._hide_inspector_tooltip())
        ui.wrap(self.name)
        self.base_text = ttk.Label(self, width=1, anchor='center', padding=0)
        self.interval = ttk.Label(self, width=1, anchor='e', padding=0)
        self.inputs = {}
        for col, key in ((1,'base'),(3,'amount')):
            field = ttk.Spinbox(self, width=1, justify='right', command=lambda k=key: self.commit(k))
            self.inputs[key] = field
            field.grid(row=0, column=col, padx=gap//2, sticky='ew')
            field.bind('<Return>', lambda e,k=key: (self.commit(k),'break')[1])
            field.bind('<FocusOut>', lambda e,k=key: self.commit(k))
            field.bind('<FocusIn>', lambda e: self.activate(False))
        self.base_text.grid(row=0, column=1, sticky='ew')
        self.interval.grid(row=0, column=4, sticky='ew', padx=gap//2)
        bg = panel.picker.app.palette['bg']
        self.canvas = c = tk.Canvas(self, highlightthickness=1, borderwidth=0, takefocus=True,
                                    height=px(self,26), width=1, bg=bg, highlightbackground=bg)
        c.grid(row=0, column=2, sticky='ew', padx=gap//2, pady=gap//4)
        c.bind('<Configure>', self.draw)
        c.bind('<FocusIn>', lambda e:self.activate(False))
        c.bind('<Button-1>', self.press)
        c.bind('<B1-Motion>', self.drag)
        for event, amount in [('<Left>',-1),('<Right>',1),('<Down>',-1),('<Up>',1),
                              ('<Home>',-100000),('<End>',100000)]:
            c.bind(event,lambda e,d=amount:panel.nudge(d))
        c.bind('<Tab>',lambda e:panel.travel(self,1))
        c.bind('<Shift-Tab>',lambda e:panel.travel(self,-1))
        panel.scroller.attach(self)
        # A non-focused track passes the event to the shared scroller.
        c.bindtags((str(c),)+tuple(t for t in c.bindtags() if t!=str(c)))
        for event in panel.wheel_events:
            c.bind(event,self.wheel)

    def load(self, spec):
        panel = self.panel
        self.enabled = True
        self.spec = spec
        self.chance = panel.chance
        self.switch_only = not self.chance and spec.kind == 'bool'
        panel.columns(self)
        self.bounds = None
        self.name.configure(text=panel.labels[spec.key],font='TkDefaultFont')
        self.base = float(getattr(panel.row.profile,spec.key))
        if self.switch_only:
            if self.toggle is None:
                self.toggle_var = tk.BooleanVar(self)
                self.toggle = ui.switch(self, variable=self.toggle_var, takefocus=True, command=self.flip)
                self.toggle.bind('<FocusIn>', lambda e: self.activate(False))
                self.toggle.bind('<Return>', lambda e: (self.toggle.invoke(), 'break')[1])
                self.toggle.bind('<Tab>', lambda e: panel.travel(self,1))
                self.toggle.bind('<Shift-Tab>', lambda e: panel.travel(self,-1))
                panel.scroller.attach(self.toggle)
            for widget in (self.canvas, self.interval, self.base_text, *self.inputs.values()):
                widget.grid_remove()
            self.toggle.grid(row=0, column=1)
            self.update_values()
            return
        if self.toggle is not None:
            self.toggle.grid_remove()
        self.canvas.grid()
        self.inputs['amount'].grid()
        self.minimum,self.ceiling = (0.,100.) if self.chance else (spec.minimum,spec.maximum)
        self.maximum = 100. if self.chance else max(self.base-spec.minimum,spec.maximum-self.base)
        self.step = 1. if self.chance else spec.step
        if self.chance:
            self.delta = probability(panel.row.draft,spec)
            self.limits = 0.,100.
            self.interval.grid_remove()
        else:
            mode,d = panel.row.draft.state(spec)
            if mode=='legacy':
                low,high = panel.row.draft.bounds[spec.key]
                self.delta = min(self.maximum,max(abs(self.base-low),abs(high-self.base)))
                self.limits = max(low,spec.minimum),min(high,spec.maximum)
            else:
                self.delta = min(self.maximum,d if mode=='range' else 0.)
                self.limits = endpoints(spec,self.base,self.delta)
            self.interval.grid()
        field = self.inputs['base']
        if self.chance and spec.kind!='bool':
            self.base_text.grid_remove()
            field.configure(from_=spec.minimum,to=spec.maximum,increment=spec.step)
            field.grid()
        else:
            field.grid_remove()
            self.base_text.grid()
        self.inputs['amount'].configure(from_=0,to=self.maximum,increment=self.step)
        self.update_values()

    def activate(self, focus=True):
        if self.enabled and self.panel.current is not None:
            self.panel.select(self,focus=focus)

    def hint(self, event):
        note=' '.join(s for s in (dependency_note(self.spec,self.panel.row.profile),self.spec.note) if s)
        if note:
            self.panel.picker.owner._schedule_inspector_tooltip(self.name,note)

    def wheel(self,event):
        if self.panel.active is self and self.canvas.focus_get() is self.canvas:
            return self.panel.wheel(event)

    def press(self,event):
        focused = self.canvas.focus_get() is self.canvas
        self.activate()
        if focused:
            self.drag(event)
        return 'break'

    def drag(self,event):
        if not self.enabled or self.panel.current is None:
            return
        x=(event.x-self.gap)/max(1,self.canvas.winfo_width()-2*self.gap)
        value=self.minimum+x*(self.ceiling-self.minimum)
        self.set_delta(value if self.chance else abs(value-self.base))
        return 'break'

    def commit(self,key):
        if not self.enabled or self.switch_only or self.panel.current is None or self.panel.picker.cancel.is_set():
            return
        text=self.inputs[key].get().strip()
        if text==fmt(self.base if key=='base' else self.delta):
            return
        try:
            value=float(text.replace(',','.'))
            if not math.isfinite(value):
                raise ValueError
            if key=='amount':
                self.set_delta(value)
            elif self.chance and self.spec.kind!='bool':
                self.set_delta(self.delta,base=value)
        except (ValueError,TypeError):
            self.bell()
        self.update_values()

    def flip(self):
        if not self.enabled or not self.switch_only or self.panel.current is None:
            return
        row = self.panel.row
        enabled = self.toggle_var.get()
        # A stored per-image draw wins over the base flag in the sampler.
        # Keep its frequency when temporarily switching the seal off and on.
        if not enabled:
            row.seal_chance = probability(row.draft, self.spec)
        adjust_probability(row.draft, self.spec, getattr(row, 'seal_chance', 100) if enabled else 0)
        row.profile = row.draft.render_profile()
        self.update_values()
        self.panel.picker.requeue(self.panel.current)

    def set_delta(self,value,base=None):
        if self.switch_only:
            return
        value=max(0.,min(self.maximum,round(round(value/self.step)*self.step,7)))
        if base is None and abs(value-self.delta)<1.e-9:
            return
        panel, spec = self.panel, self.spec
        row = panel.row
        if self.chance:
            update_fields = (self.delta==0)!=(value==0) or base is not None
            adjust_probability(row.draft,spec,value,base)
            self.base=float(getattr(row.draft.profile,spec.key))
        else:
            self.limits=endpoints(spec,self.base,value)
            row.draft.set(spec,bool(value),value,bounded=True)
        self.delta=value
        row.profile=row.draft.render_profile()
        row.sub.configure(text=E['review'] if row.review else EFFECT_MODES[row.profile.randomness_mode])
        if self.chance and update_fields:
            row.specs=list(deviation_parameters(row.profile,panel.picker.source_size,source_layout=panel.picker.source_layout))
            panel.tabs['deviation'].state(['!disabled' if row.specs else 'disabled'])
        self.update_values()
        panel.picker.requeue(panel.current)

    def update_values(self):
        self.modified=base_modified(self.panel.row.profile,self.spec)
        color=self.accent() if self.modified else self.panel.picker.app.palette['fg']
        self.name.configure(foreground=color)
        self.base_text.configure(foreground=color)
        if self.switch_only:
            self.base = probability(self.panel.row.draft, self.spec) > 0
            self.toggle_var.set(self.base)
            self.toggle.configure(text=E['on' if self.base else 'off'])
            return
        for key,value in (('amount',self.delta),('base',self.base)):
            field=self.inputs[key]
            if field.get()!=fmt(value):
                field.set(fmt(value))
        if self.chance and self.spec.kind=='bool':
            self.base_text.configure(text=E['on' if self.base else 'off'])
        else:
            self.base_text.configure(text=fmt(self.base)+self.spec.unit)
        lo,hi=self.limits
        self.discrete=tuple(n for n in (0,2) if lo<=n<=hi) if self.spec.key=='strap_count' and self.spec.step==2 and self.delta and not self.chance else ()
        text=' lub '.join(map(str,self.discrete)) if self.discrete else fmt(lo)+' – '+fmt(hi)+self.spec.unit
        self.interval.configure(text=text)
        self.draw()

    def accent(self):
        return (self.panel.picker.app.style.lookup('PanelStatusSuccess.TLabel','foreground')
                or self.panel.picker.app.palette['fg'])

    def draw(self,event=None):
        if not self.enabled or self.switch_only:
            return
        c=self.canvas
        w,h=c.winfo_width(),c.winfo_height()
        if w<2*self.gap:
            return
        style=self.panel.picker.app.style
        fg=self.panel.picker.app.palette['fg']
        accent=self.accent()
        track=style.lookup('TButton','bordercolor') or fg
        c.configure(highlightcolor=accent)
        c.delete('all')
        def x(value):
            return self.gap+(w-2*self.gap)*(value-self.minimum)/(self.ceiling-self.minimum)
        mid=h/2
        c.create_line(self.gap,mid,w-self.gap,mid,fill=track,width=px(c,2))
        for i in range(11):
            a=self.gap+(w-2*self.gap)*i/10
            c.create_line(a,mid-3,a,mid+3,fill=track)
        if self.chance:
            a,r=x(self.delta),px(c,6)
            c.create_line(self.gap,mid,a,mid,fill=accent,width=px(c,4))
            c.create_oval(a-r,mid-r,a+r,mid+r,fill=accent,outline=fg)
        else:
            lo,hi=self.limits
            if self.discrete:
                radius=px(c,5)
                for v in self.discrete:c.create_oval(x(v)-radius,mid-radius,x(v)+radius,mid+radius,fill=accent,outline=accent)
            else:
                c.create_line(x(lo),mid,x(hi),mid,fill=accent,width=px(c,4))
                for v,sign in ((lo,1),(hi,-1)):
                    a=x(v)
                    c.create_line(a+sign*self.gap*.6,mid-self.gap,a,mid-self.gap,a,mid+self.gap,
                                  a+sign*self.gap*.6,mid+self.gap,fill=accent,width=px(c,3))
            c.create_line(x(self.base),mid-self.gap*1.35,x(self.base),mid+self.gap*1.35,
                          fill=accent if self.modified else fg,width=px(c,2))


def fold(text):
    import unicodedata
    text=unicodedata.normalize('NFKD',text.casefold().replace('ł','l'))
    return ''.join(char for char in text if not unicodedata.combining(char))


def search_tokens(key, label):
    if key.startswith('lamp'):
        label += ' ' + E['plate_lamps']
    if key == 'plate_seal':
        label += ' ' + E['plate_seal_search']
    return fold(label)


class DeviationStrip(ttk.Frame):
    """One drawer clipped by the table viewport. Its animation shares the comparison timer."""
    wheel_events = ('<MouseWheel>','<Button-4>','<Button-5>')

    def __init__(self,picker):
        super().__init__(picker.canvas)
        self.picker=picker
        self.current=self.row=self.active=None
        self.remainder=0.
        self._positioned=None
        self.lines={}
        self.pool=[]
        self.visible=self.filtered=self.specs=[]
        self.widths={}
        self.groups=dict(picker.owner._domain_toolboxes())
        self.groups['wind']='Wiatr'
        self.group_icons={}
        self.group_positions={}
        self.group_items=[]
        self.gap=gap=picker.gap
        self.columnconfigure(0,weight=1)
        self.rowconfigure(2,weight=1)
        self.accent=(picker.app.style.lookup('PanelStatusSuccess.TLabel','foreground')
                     or picker.app.palette['fg'])
        self.accent='#'+''.join(f'{v//257:02x}' for v in self.winfo_rgb(self.accent))
        self.context_rail=tk.Frame(picker.canvas,bg=self.accent,width=px(self,3))
        tk.Frame(self,bg=self.accent,height=px(self,1)).grid(row=0,column=0,columnspan=2,sticky='ew')
        self.header=header=ttk.Frame(self,style='Picked.TFrame')
        header.grid(row=1,column=0,sticky='ew',pady=gap//2)
        search=ttk.Frame(header,style='Picked.TFrame')
        search.grid(row=0,column=0,sticky='ew',padx=gap//2)
        search.columnconfigure(1,weight=1)
        ttk.Label(search,text=E['search'],padding=0,style='Picked.TLabel').grid(row=0,column=0,padx=(0,gap))
        self.query=tk.StringVar(self)
        self.search=ttk.Entry(search,textvariable=self.query,width=1)
        self.search.grid(row=0,column=1,sticky='ew')
        ui.watch_value(self,self.query,self.filter)
        self.search.bind('<Down>',self.first_result)
        self.search.bind('<Return>',self.first_result)
        self.mode=tk.StringVar(self,'deviation')
        self.tabs={}
        modes=self.modes=ttk.Frame(header,style='Picked.TFrame')
        modes.grid(row=0,column=2)
        for i,k in enumerate(('deviation','probability')):
            tab=self.tabs[k]=ttk.Radiobutton(modes,text=E[k],variable=self.mode,value=k,
                        command=self.switch,style='Effect.Toolbutton',takefocus=True,padding=(gap//2,gap//3))
            tab.grid(row=0,column=i,padx=(gap//2 if i else 0,0))
            tab.bind('<Return>',lambda e:(e.widget.invoke(),'break')[1])
        ttk.Label(header,text=E['base_value'],padding=0,style='Picked.TLabel').grid(row=0,column=1)
        self.amount_title=ttk.Label(header,padding=0,style='Picked.TLabel')
        self.amount_title.grid(row=0,column=3)
        self.range_title=ttk.Label(header,text=E['limits'],padding=0,style='Picked.TLabel')
        self.range_title.grid(row=0,column=4)
        self.close_btn=ui.EffectTool(self,picker.owner,'x','Zamknij',self.hide)
        self.close_btn.grid(row=1,column=1,ipadx=gap//2,ipady=gap//2)
        self.viewport=c=tk.Canvas(self,highlightthickness=0,bd=0,width=1,height=1,
                                  background=picker.app.palette['bg'],takefocus=False)
        c.grid(row=2,column=0,sticky='nsew')
        self.bar=ttk.Scrollbar(self,orient='vertical',command=c.yview)
        self.bar.grid(row=2,column=1,sticky='ns')
        self.empty=c.create_text(gap,gap,anchor='nw',fill=picker.app.palette['fg'])
        c.configure(yscrollcommand=self._scroll)
        c.bind('<Configure>',self._size)
        self.scroller=FormScroll(self,c)

    def columns(self,host):
        # The headings and the recycled lines use exactly the same track widths.
        gap=self.gap
        for i,(units,weight) in enumerate(((30,2),(15,0),(31,3),(12,0),(19,0))):
            if self.chance and i==4:
                units=0
            host.columnconfigure(i,minsize=units*gap,weight=weight)

    def _size(self,event):
        self._layout()
        self._fill()

    def _scroll(self,first,last):
        self.bar.set(first,last)
        if self.current is not None:
            self._fill()

    def _layout(self):
        c=self.viewport
        width=max(1,c.winfo_width())
        height=c.winfo_height()
        per_screen=max(1,round(height/px(c,33)))
        row_height=max(px(c,30),min(px(c,37),height//per_screen))
        font=self.picker.app.bold
        # The two weighted columns in columns() divide extra width 2:3.
        reserved=(88 if self.chance else 107)*self.gap
        label_width=29*self.gap+max(0,width-reserved)*2//5-6
        line_height=font.metrics('linespace')
        y=0
        self.positions={}
        self.group_positions={}
        for item in self.group_items:
            c.delete(item)
        self.group_items=[]
        previous=None
        for spec in self.filtered:
            group=self.category(spec)
            if group!=previous:
                previous=group
                self.group_positions[group]=y
                if group not in self.group_icons:
                    from ..icons import IconManager
                    self.group_icons[group]=IconManager.get_image(ui.TOOLBOX_ICONS[group],18,master=c,color=self.accent)
                heading_height=max(px(c,28),line_height+self.gap)
                self.group_items.append(c.create_image(self.gap,y+heading_height/2,
                    anchor='w',image=self.group_icons[group]))
                self.group_items.append(c.create_text(self.gap+px(c,25),y+heading_height/2,
                    anchor='w',text=self.groups.get(group,GROUP_LABELS.get(group,group)),
                    font=font,fill=self.accent))
                y+=heading_height
            height=row_height
            if self.widths[spec.key]>label_width:
                height=max(height,line_height*2+self.gap)
            self.positions[spec.key]=(y,height)
            y+=height
        self.total_height=y
        c.configure(scrollregion=(0,0,width,max(y,c.winfo_height())))
        if y<=c.winfo_height():
            self.bar.grid_remove()
        elif not self.bar.winfo_manager():
            self.bar.grid()
        c.itemconfigure(self.empty,text='' if self.filtered else f"{E['parameter']} · 0 / {len(self.specs)}")

    def _fill(self):
        """Recycle native fields outside the viewport. Keep a focused field bound to its spec."""
        if self.current is None:
            return
        c=self.viewport
        width=max(1,c.winfo_width())
        top=c.canvasy(0)
        end=top+c.winfo_height()
        pad=px(c,34)
        live=[]
        for spec in self.filtered:
            y,h=self.positions[spec.key]
            if (y+h>=top-pad and y<end+pad) or (self.active and self.active.spec==spec):
                live.append(spec)
        wanted={s.key for s in live}
        for key in list(self.lines):
            if key not in wanted:
                line=self.lines.pop(key)
                line.enabled=False
                c.itemconfigure(line.slot,state='hidden')
        visible=[]
        for spec in live:
            key=spec.key
            y,h=self.positions[key]
            line=self.lines.get(key)
            if line is None:
                line=next((x for x in self.pool if not x.enabled),None)
                if line is None:
                    line=ParameterLine(self)
                    self.pool.append(line)
                line.load(spec)
                self.lines[key]=line
            bounds=(width,y,h)
            if line.bounds!=bounds:
                line.bounds=bounds
                c.coords(line.slot,0,y)
                c.itemconfigure(line.slot,width=width,height=h,state='normal')
            if y+h>top and y<end:
                visible.append(line)
        self.visible=visible

    def select_parameter(self,key,focus=True):
        if key not in self.positions:
            return
        c=self.viewport
        y,h=self.positions[key]
        target=min(y,max(0,y+h-c.winfo_height()))
        if y<c.canvasy(0) or y+h>c.canvasy(0)+c.winfo_height():
            c.yview_moveto(target/max(1,self.total_height))
        self._fill()
        self.select(self.lines[key],focus=focus)

    def travel(self,line,step):
        keys=list(self.positions)
        if line.enabled and line.spec.key in keys:
            i=keys.index(line.spec.key)+step
            if 0<=i<len(keys):
                self.select_parameter(keys[i])
                return 'break'
        return None

    @property
    def chance(self):
        return self.mode.get()=='probability'

    def toggle(self,key):
        row=self.picker.rows[key]
        if self.current==key:
            self.hide()
            return
        if self.current is not None:
            self._release_tool()
        if not hasattr(row,'draft'):
            row.draft=RangeDraft(row.profile,self.picker.source_size)
            row.last_parameter={}
        self.current=key
        self.row=row
        if self.active:
            self.active.name.configure(font='TkDefaultFont')
        self.active=None
        self.mode.set(getattr(row,'last_mode','deviation' if row.specs else 'probability'))
        row.tool.update_state(selected=True,title=E['E03']+'\n'+E['adjust_hint'])
        self.icon_tags=row.tool.bindtags()
        row.tool.bindtags((str(row.tool),)+tuple(t for t in self.icon_tags if t!=str(row.tool)))
        for event in self.wheel_events:
            row.tool.bind(event,self.wheel)
        self.picker.scroller.canvas=self.viewport
        self.picker.scroller.remainder=0.
        self.picker.bar.grid_remove()
        self.picker._prioritize()
        self.switch()
        self.position()

    def position(self):
        """Move the canvas window rather than its scroll position, even for the last row."""
        c=self.picker.canvas
        p=self.picker.comparison.progress
        if self.current is None and p==0.:
            self._positioned=None
            self.place_forget()
            self.context_rail.place_forget()
            c.coords(self.picker.slot,0,0)
            self.picker.scroller.canvas=c
            self.picker.scroller.remainder=0.
            if self.picker.body.winfo_reqheight()>c.winfo_height():
                self.picker.bar.grid()
            return
        if self.row is None or c.winfo_height()<2:
            return
        top=self.row.row.winfo_y()
        offset=round((c.canvasy(0)-top)*p)
        height=max(1,c.winfo_height()-self.row.row.winfo_height())
        y=c.winfo_height()-round(height*p)
        if self._positioned==(offset,y,height):
            return
        self._positioned=offset,y,height
        c.coords(self.picker.slot,0,offset)
        self.place(x=0,y=y,relwidth=1,height=height)
        self.lift()
        self.context_rail.place(x=0,y=0,width=px(self,3),relheight=1)
        self.context_rail.lift()

    def _release_tool(self):
        button=self.row.tool
        button.bindtags(self.icon_tags)
        for event in self.wheel_events:
            button.unbind(event)
        button.update_state(title=E['E03'])

    def hide(self):
        if self.current is None:
            return
        self._release_tool()
        self.current=None
        self.picker.refresh()
        self.position()
        self.row.tool.focus_set()

    def switch(self):
        row=self.row
        row.specs=list(deviation_parameters(row.profile,self.picker.source_size,source_layout=self.picker.source_layout))
        if not row.specs:
            self.mode.set('probability')
        self.tabs['deviation'].state(['!disabled' if row.specs else 'disabled'])
        previous=self.active.spec.key if self.active else None
        row.last_mode=self.mode.get()
        row.tool.update_state(selected=True,title=E['E03']+'\n'+E['probability_hint' if self.chance else 'adjust_hint'])
        self.specs=chance_specs(row.profile,self.picker.source_size,source_layout=self.picker.source_layout) if self.chance else row.specs
        order=list(self.groups)
        self.specs=sorted(self.specs,key=lambda s:order.index(self.category(s)) if self.category(s) in order else len(order))
        self.columns(self.header)
        self.amount_title.configure(text='%' if self.chance else E['deviation'])
        self.range_title.grid_remove() if self.chance else self.range_title.grid()
        self.active=None
        for line in self.lines.values():
            line.enabled=False
            self.viewport.itemconfigure(line.slot,state='hidden')
        self.lines.clear()
        labels={s.key:E['straps'] if self.chance and s.key=='strap_count' else s.label for s in self.specs}
        self.labels=labels
        self.tokens={key:search_tokens(key,label) for key,label in labels.items()}
        self.widths={key:self.picker.app.bold.measure(label) for key,label in labels.items()}
        key=previous if previous in labels else row.last_parameter.get(row.last_mode)
        # Keep a matching search when moving between the value and probability.
        self.filter()
        if self.query.get() and not self.filtered:
            self.query.set('')
        if self.positions:
            self.select_parameter(key if key in self.positions else next(iter(self.positions)))
        self.picker.refresh()

    @staticmethod
    def category(spec):
        return 'weather' if spec.group=='precipitation' else spec.group

    def filter(self,*_):
        words=fold(self.query.get()).split()
        self.filtered=[s for s in self.specs if all(t in self.tokens[s.key] for t in words)]
        self._layout()
        self.viewport.yview_moveto(0)
        if self.active and self.active.spec.key not in self.positions:
            self.select(None,focus=False)
        self._fill()
        if not self.active and self.visible:
            self.select(self.visible[0],focus=False)

    def first_result(self,event):
        if self.visible:
            self.select(self.visible[0])
        return 'break'

    def select(self,line,*,focus=True):
        if self.active is not line:
            if self.active:
                self.active.name.configure(font='TkDefaultFont')
            self.active=line
            self.remainder=0.
            if line:
                line.name.configure(font=self.picker.app.bold)
                self.row.last_parameter[self.mode.get()]=line.spec.key
        if line and focus:
            (line.toggle if line.switch_only else line.canvas).focus_set()

    def wheel(self,event):
        if self.current is None or not self.active or self.active.switch_only:
            return
        raw=120 if event.num==4 else -120 if event.num==5 else event.delta
        self.remainder+=raw/120
        count=math.trunc(self.remainder)
        self.remainder-=count
        if count:
            self.nudge(count)
        return 'break'

    def nudge(self,count):
        if self.current is not None and self.active and not self.active.switch_only:
            self.active.set_delta(self.active.delta+count*self.active.step)
        return 'break'
