"""Compact Desktop access to the shared Worker controller and owner controls."""
import tkinter as tk
from ..icons import IconManager
from alpr_worker.controller import Controller, icon_state
from alpr_worker.local import open_operator


def controller_for(app):
    controller=getattr(app,'_compute_controller',None)
    if controller is None:
        from alpr_worker.client import Stations
        app._compute_controller=controller=Controller(Stations(getattr(app,'compute_stations_root',None)),root=getattr(app,'worker_root',None))
        app.root.bind('<Destroy>',lambda e:controller.close() if e.widget==app.root else None,add='+')
    return controller


def toolbar_icon(app,parent):
    controller=controller_for(app)
    button=tk.Button(parent,relief='flat',bd=0,padx=5,pady=2,takefocus=True)
    def menu():
        from .compute_stations import open_manager
        data=controller.snapshot().get('local',{})
        m=tk.Menu(button,tearoff=False)
        m.add_command(label='Wyłącz nasłuch' if data.get('daemon') else 'Włącz nasłuch',
            command=lambda:open_manager(app).toggle_listen())
        for label,view in [('Udostępniane urządzenia','devices'),('Stanowiska połączone','clients'),('Zadania','jobs'),('Ustawienia Workera','settings')]:
            m.add_command(label=label,command=lambda v=view:open_manager(app).show_owner(v))
        m.add_separator();m.add_command(label='Stanowiska obliczeniowe…',command=lambda:open_manager(app))
        try:m.tk_popup(button.winfo_rootx(),button.winfo_rooty()+button.winfo_height())
        finally:m.grab_release()
    button.configure(command=menu)
    def tip(event):
        from .app_tooltips import schedule_simple_tooltip
        schedule_simple_tooltip(app,button,icon_state(controller.snapshot())[2])
    def hide(event):
        from .app_tooltips import hide_simple_tooltip
        hide_simple_tooltip(app)
    button.bind('<Enter>',tip);button.bind('<Leave>',hide)
    def tick():
        if not button.winfo_exists():return
        icon,color,text=icon_state(controller.snapshot());palette=app.palette
        button._image=IconManager.get_image(icon,size=(24,24),master=button,color=palette.get(color,palette['fg']))
        button.configure(image=button._image,bg=palette['panel'],activebackground=palette['panel'])
        button.after(1500,tick)
    tick();return button
