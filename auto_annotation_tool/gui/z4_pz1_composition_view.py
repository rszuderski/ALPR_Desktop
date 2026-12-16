"""One native composition table and split chart for MT and MZ."""
import tkinter as tk
from tkinter import ttk
from ..training.pz1_composition import ROLES,percentages
from .z4_pz1_copy import COLUMNS,SECTIONS
from . import z4_pz1_copy as copy
from .z4_pz1_help import Hint,px


def metrics(widget):
    scale=widget.winfo_fpixels('1i')/96
    return dict(unit=round(4*scale),gap=round(8*scale),pad=round(12*scale),icon_gap=round(6*scale),scale=scale)


def section(parent,index,host,topic):
    values=metrics(parent)
    title=SECTIONS[index-1]
    panel=ttk.LabelFrame(parent,text=title,padding=(values['pad'],values['unit'],values['pad'],values['gap']),style='Step4PZ1Section.TLabelframe')
    header=ttk.Frame(panel)
    ttk.Label(header,text=title,font=('Segoe UI Semibold',10),padding=0).pack(side='left')
    panel.help_icon=Hint(header,host,topic,general=True)
    panel.help_icon.pack(side='left',padx=(values['icon_gap'],0))
    panel.configure(labelwidget=header)
    return panel


def layout_columns(body,prep,balance,*,preparation_width):
    """Use stable minima; stretched Treeviews must not raise the breakpoint."""
    values=metrics(body);gap=values['pad']
    left=round(preparation_width*values['scale'])
    right=round(348*values['scale'])+2*values['pad']+4
    stacked=body.winfo_width()<left+right+gap
    prep.grid_configure(row=0,column=0,columnspan=2 if stacked else 1)
    balance.grid_configure(row=1 if stacked else 0,column=0 if stacked else 1,
        columnspan=2 if stacked else 1,padx=0 if stacked else (gap,0),pady=(gap,0) if stacked else 0)
    body.columnconfigure(0,weight=58,uniform='' if stacked else 'funnel',minsize=0 if stacked else left)
    body.columnconfigure(1,weight=0 if stacked else 42,uniform='' if stacked else 'funnel',minsize=0 if stacked else right+gap)


def preparation_text(phase,counts=None):
    title=copy.PREPARATION[phase]
    if counts and phase!='prepare':
        return title+'    ·    '+'    '.join(f"{r.upper()} {counts.get(r,'—')}" for r in ROLES)
    return title


def show_new_count(field,ready):
    """Keep the saved profile intact. There is no pending request in the saved view."""
    if ready:
        if not hasattr(field,'saved_zero'):
            info=field.grid_info()
            field.saved_zero=ttk.Label(field.master,text='0',anchor='e',padding=0,width=9)
            gap=metrics(field)['gap']
            field.master.columnconfigure(info['column'],minsize=field.winfo_reqwidth()+gap)
            field.saved_zero.grid(row=info['row'],column=info['column'],sticky='ew',padx=(0,gap))
        field.grid_remove();field.saved_zero.grid()
    elif hasattr(field,'saved_zero'):
        field.saved_zero.grid_remove();field.grid()


class CompositionView(ttk.Frame):
    def __init__(self,parent,host):
        super().__init__(parent)
        self.host=host;self._counts=None
        self.columnconfigure(0,weight=1)
        heading=ttk.Frame(self);heading.grid(row=0,column=0,sticky='ew',pady=(0,6))
        self.title=ttk.Label(heading,font=('Segoe UI Semibold',10),padding=0)
        self.title.grid(row=0,column=0,sticky='w')
        self.reference=ttk.Label(heading,font=('Segoe UI',9),padding=0,wraplength=400)
        self.table=ttk.Treeview(self,columns=('role','before','new','maximum','actual'),show='headings',height=4,selectmode='none')
        scale=metrics(self)['scale']
        for key,text,width in zip(('role','before','new','maximum','actual'),COLUMNS,(60,59,88,64,77)):
            self.table.heading(key,text=text,anchor='w' if key=='role' else 'e')
            self.table.column(key,width=round(width*scale),minwidth=round(width*scale),stretch=True,anchor='w' if key=='role' else 'e')
        self.table.bind('<F1>',lambda event:parent.help_icon.invoke(),add='+')
        self.table.bind('<Button-1>',lambda e:parent.help_icon.invoke() if self.table.identify_region(e.x,e.y)=='heading' else None,add='+')
        for role in (*ROLES,'total'):
            self.table.insert('', 'end',iid=role,values=('Razem' if role=='total' else role.upper(),'—','—','—','—'),tags=('total',) if role=='total' else ())
        self.table.tag_configure('total',font=('Segoe UI',9,'bold'))
        self.table.grid(row=1,column=0,sticky='ew')
        self.caption=ttk.Label(self,padding=0)
        self.caption.grid(row=2,column=0,sticky='w',pady=(7,3))
        self.bar=tk.Canvas(self,height=round(12*scale),highlightthickness=0,bd=0)
        self.bar.grid(row=3,column=0,sticky='ew');self.bar.bind('<Configure>',lambda e:self.draw())
        self.legend=ttk.Frame(self);self.legend.grid(row=4,column=0,sticky='ew',pady=(4,0))
        self.legend_labels={}
        for col,role in enumerate(ROLES):
            label=ttk.Label(self.legend,text=role.upper()+' —',padding=0)
            label.grid(row=0,column=col,sticky='w',padx=(0,10));self.legend_labels[role]=label
        self.note=ttk.Label(self,text='',padding=0,wraplength=400,justify='left')
        self.note.grid(row=5,column=0,sticky='ew',pady=(5,0))
        def wrap(event):
            for label in (self.note,self.reference):label.configure(wraplength=max(200,event.width))
        self.bind('<Configure>',wrap,add='+')

    def update_counts(self,before,requested,maximum,actual=None,*,extending=False,reference='',note=''):
        self.phase='ready' if actual is not None else 'extend' if extending else 'prepare'
        self.title.configure(text=copy.BALANCE_TITLE[self.phase])
        self.reference.configure(text=reference)
        if reference:self.reference.grid(row=1,column=0,sticky='w',pady=(2,0))
        else:self.reference.grid_remove()
        values=(before,requested,maximum,actual or {})
        for role in (*ROLES,'total'):
            row=[]
            for counts in values:
                value=(sum(counts[r] for r in ROLES) if all(isinstance(counts.get(r),int) for r in ROLES) else None) if role=='total' else counts.get(role)
                row.append('—' if value is None else str(value))
            self.table.item(role,values=('Razem' if role=='total' else role.upper(),*row))
        self._counts=actual if actual is not None else maximum
        self.caption.configure(text=copy.SHARE_CAPTION[actual is not None])
        self.note.configure(text=copy.BALANCE_NOTE_BY_PHASE[self.phase]+('\n'+note if note else ''))
        self.draw()

    def draw(self):
        palette=getattr(self.host.app,'palette',{}) or {}
        colors=(palette.get('success','#49854e'),palette.get('warning','#b48634'),palette.get('fg','#24352a'))
        shares=percentages(self._counts or {})
        self.bar.delete('all');self.bar.configure(bg=palette.get('panel','#eeeeee'))
        width=self.bar.winfo_width();height=self.bar.winfo_height();left=0
        for role,color in zip(ROLES,colors):
            percent=shares[role] if shares is not None else None
            if percent is not None:
                right=left+width*percent/100;self.bar.create_rectangle(left,0,right,height,fill=color,outline='');left=right
            self.legend_labels[role].configure(text=role.upper()+' '+(f'{percent:.1f}%'.replace('.',',') if percent is not None else '—'),foreground=color)
