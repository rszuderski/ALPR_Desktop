"""Editable path draft: commit once on Enter/focus-out, never per keystroke."""
import tkinter as tk


def bind_path_entry(entry, committed, validate=None):
    draft=tk.StringVar(master=entry,value=committed.get())
    entry.configure(textvariable=draft,state='normal')
    state={'last':str(committed.get()),'syncing':False}
    def mirror(*_):
        value=str(committed.get());state['last']=value
        if draft.get()!=value:draft.set(value)
    trace=committed.trace_add('write',mirror)
    def commit(event=None):
        value=draft.get().strip().strip('"')
        if value==state['last']:return 'break' if event and event.type==tk.EventType.KeyPress else None
        if validate is not None and not validate(value):return 'break'
        committed.set(value)
        return 'break' if event and event.type==tk.EventType.KeyPress else None
    entry.bind('<Return>',commit,add='+');entry.bind('<FocusOut>',commit,add='+')
    menu=tk.Menu(entry,tearoff=False)
    for label,event in [('Wytnij','<<Cut>>'),('Kopiuj','<<Copy>>'),('Wklej','<<Paste>>')]:
        menu.add_command(label=label,command=lambda e=event:entry.event_generate(e))
    def select_all():entry.selection_range(0,tk.END);entry.icursor(tk.END)
    menu.add_command(label='Zaznacz wszystko',command=select_all)
    def popup(event):
        entry.focus_set()
        try:menu.tk_popup(event.x_root,event.y_root)
        finally:menu.grab_release()
        return 'break'
    entry.bind('<Button-3>',popup,add='+')
    def destroy(event):
        if event.widget is entry:
            try:committed.trace_remove('write',trace)
            except tk.TclError:pass
    entry.bind('<Destroy>',destroy,add='+')
    entry._path_draft=draft;entry._path_commit=commit;entry._path_menu=menu
    return entry
