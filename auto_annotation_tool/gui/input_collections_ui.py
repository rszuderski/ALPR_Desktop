"""Native naming and editing of manifest collection metadata."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox
from .. import input_collections as collections
from ..campaign_manager import CAMPAIGN

def _show_owned(window,parent,focus):
    owner=parent.winfo_toplevel()
    previous=owner.grab_current()
    window.update_idletasks()
    width=min(window.winfo_reqwidth(),window.winfo_screenwidth()-40)
    height=min(window.winfo_reqheight(),window.winfo_screenheight()-80)
    x=max(0,min(owner.winfo_rootx()+(owner.winfo_width()-width)//2,window.winfo_screenwidth()-width))
    y=max(0,min(owner.winfo_rooty()+(owner.winfo_height()-height)//2,window.winfo_screenheight()-height-60))
    window.geometry(f'{width}x{height}+{x}+{y}')
    def restore(event):
        if event.widget is window and previous is not None and previous.winfo_exists():
            previous.grab_set();previous.focus_set()
    window.bind('<Destroy>',restore,add='+');window.grab_set();focus.focus_set()


def prompt(parent,source,*,value=None):
    window=tk.Toplevel(parent);window.title('Zbiór wejściowy');window.transient(parent.winfo_toplevel())
    frame=ttk.Frame(window,padding=16);frame.pack(fill='both',expand=True)
    name=tk.StringVar(value=(value or {}).get('name') or Path(source).name or 'Fotografie')
    description=tk.StringVar(value=(value or {}).get('description',''))
    ttk.Label(frame,text='Nazwa zbioru').grid(row=0,column=0,sticky='w')
    entry=ttk.Entry(frame,textvariable=name,width=52);entry.grid(row=1,column=0,sticky='ew',pady=(3,10))
    ttk.Label(frame,text='Opis (opcjonalny)').grid(row=2,column=0,sticky='w')
    ttk.Entry(frame,textvariable=description,width=52).grid(row=3,column=0,sticky='ew',pady=(3,12))
    result=[]
    def save():
        if not name.get().strip():entry.focus_set();return
        result.append(dict(value or collections.new_collection(name.get()),name=name.get().strip(),description=description.get().strip()))
        window.destroy()
    buttons=ttk.Frame(frame);buttons.grid(row=4,column=0,sticky='e')
    ttk.Button(buttons,text='Anuluj',command=window.destroy).pack(side='left',padx=6)
    ttk.Button(buttons,text='Zapisz' if value else 'Dalej',command=save).pack(side='left')
    window.bind('<Return>',lambda e:save());window.bind('<Escape>',lambda e:window.destroy())
    _show_owned(window,parent,entry);parent.wait_window(window)
    return result[0] if result else None


def manage(host,parent=None,on_changed=None):
    parent=parent or host.frame
    manifest=collections.ensure(CAMPAIGN)
    window=tk.Toplevel(parent);window.title('Zbiory wejściowe projektu');window.transient(parent.winfo_toplevel())
    frame=ttk.Frame(window,padding=12);frame.pack(fill='both',expand=True)
    table=ttk.Treeview(frame,columns=('name','count','description'),show='headings',height=10)
    for key,label,width in [('name','Zbiór',220),('count','Fotografie',90),('description','Opis',300)]:
        table.heading(key,text=label);table.column(key,width=width)
    table.pack(fill='both',expand=True)
    def refresh():
        nonlocal manifest
        manifest=CAMPAIGN.load_ingest_manifest();totals=collections.counts(manifest)
        table.delete(*table.get_children())
        for ident,value in manifest.get('input_collections',{}).items():
            table.insert('', 'end',iid=ident,values=(value['name'],totals[ident],value.get('description','')))
    def edit():
        selected=table.selection()
        if not selected:return
        ident=selected[0];value=prompt(window,'',value=manifest['input_collections'][ident])
        if value:
            collections.rename(CAMPAIGN,ident,value['name'],value['description']);refresh()
            if on_changed:on_changed()
    ttk.Button(frame,text='Zmień nazwę / opis',command=edit).pack(side='left',pady=8)
    ttk.Button(frame,text='Zamknij',command=window.destroy).pack(side='right',pady=8)
    table.bind('<Double-1>',lambda event:edit())
    window._collection_table=table;window._edit_collection=edit
    window.bind('<Escape>',lambda _:window.destroy())
    refresh();_show_owned(window,parent,table)
    return window
