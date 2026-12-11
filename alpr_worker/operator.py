"""Optional Windows tray UI in its own process. The daemon stays headless."""
from __future__ import annotations
import os
from pathlib import Path
import queue
import threading
import time

from .common import atomic_json,file_lock,read_json
from .local import REPO,desktop_available,start,status,stop_and_wait


class TrayShutdown:
    """Tk asks for consent; the existing lifecycle helper stops off the UI thread."""
    def __init__(self,root_path,events,confirm):
        self.root_path=root_path;self.events=events;self.confirm=confirm;self.pending=False

    def request(self):
        if self.pending:return False
        self.pending=True
        try:
            state=status(self.root_path)
            running=sum(j.get('status') in ('starting','running') for j in state.get('jobs',[]))
            queued=sum(j.get('status')=='queued' for j in state.get('jobs',[]))
            message=''
            if running:
                message=(f'Trwające treningi: {running}. Zamknięcie Workera wyłączy nasłuch i odbiór wyników, '
                    'ale rozpoczęte treningi będą działać dalej. Monitorowanie i odbiór wrócą po ponownym włączeniu Workera.')
            elif queued:
                message=f'Zadania oczekujące: {queued}. Pozostaną w kolejce; ich wykonanie wróci po ponownym włączeniu Workera.'
            elif state.get('daemon') and (state.get('error') or state.get('starting')):
                message=('Nie można jeszcze potwierdzić bieżącego stanu zadań. Zamknięcie Workera wyłączy nasłuch; '
                    'nie przerwie treningów, które mogły już wystartować.')
            if message and not self.confirm(message+'\n\nZamknąć Worker i ikonę?'):
                self.pending=False;return False
        except Exception as exc:
            self.pending=False;self.events.put(('shutdown_error',str(exc)));return False
        def finish():
            try:stop_and_wait(self.root_path)
            except Exception as exc:
                self.pending=False;self.events.put(('shutdown_error',str(exc)))
            else:self.events.put(('shutdown_done',None))
        threading.Thread(target=finish,name='ALPRTrayShutdown',daemon=True).start()
        return True


def main(root_path):
    from windows_dpi import enable_windows_dpi_awareness
    enable_windows_dpi_awareness()
    import tkinter as tk
    from tkinter import ttk,messagebox
    import psutil
    import pystray
    # Resolve the public tray API before any window or readiness marker exists.
    # Keep direct references; a failed/partial import must fail the launcher probe.
    from pystray import Icon,Menu,MenuItem
    print('Tray API:',pystray.__file__,Menu.__module__,flush=True)
    from PIL import Image
    from types import SimpleNamespace
    from auto_annotation_tool.gui.compute_stations import open_manager
    from auto_annotation_tool.gui.compute_owner import AccessApproval
    root_path=Path(root_path);root_path.mkdir(parents=True,exist_ok=True)
    try:lock=file_lock(root_path/'operator.lock',timeout=0);lock.__enter__()
    except (OSError,RuntimeError,TimeoutError):return 0
    root=tk.Tk();root.withdraw();root.title('ALPR Worker')
    # Reuse the Desktop palette/styles without initializing the application or models.
    from auto_annotation_tool.gui.app_theme_definitions import get_theme_palette,DEFAULT_THEME_KEY
    from auto_annotation_tool.config import SESSION
    palette=get_theme_palette(SESSION.get('ui','theme',DEFAULT_THEME_KEY) if SESSION else DEFAULT_THEME_KEY)
    style=ttk.Style(root)
    style.theme_use('clam')
    style.configure('.',font=('Segoe UI',9),background=palette['panel'],foreground=palette['fg'])
    for kind in ('TFrame','TLabel','TCheckbutton'):
        style.configure(kind,background=palette['panel'],foreground=palette['fg'])
        style.map(kind,background=[('active',palette['panel'])],foreground=[('disabled',palette['muted'])])
    style.configure('TButton',background=palette['field'],foreground=palette['fg'],padding=(8,5))
    style.map('TButton',background=[('active',palette['button_hover'])])
    style.configure('TEntry',fieldbackground=palette['field'],foreground=palette['fg'])
    style.configure('Treeview',background=palette['field'],fieldbackground=palette['field'],foreground=palette['fg'],rowheight=round(24*root.winfo_fpixels('1i')/96))
    style.map('Treeview',background=[('selected',palette['selection_bg'])],foreground=[('selected',palette['selection_fg'])])
    style.configure('Treeview.Heading',background=palette['panel'],foreground=palette['fg'])
    for suffix in ('TFrame','TLabel','TCheckbutton'):style.configure('Panel.'+suffix,background=palette['panel'],foreground=palette['fg'])
    style.configure('PanelMuted.TLabel',background=palette['panel'],foreground=palette['muted'])
    app=SimpleNamespace(root=root,palette=palette,tabs={},worker_operator_only=True,worker_root=root_path)
    events=queue.Queue();windows={};last_command=0
    def confirm_shutdown(message):
        parent=getattr(app,'_compute_stations_window',None)
        if parent is None or not parent.winfo_exists():parent=root
        return messagebox.askyesno('Zamknięcie Workera',message,parent=parent,default=messagebox.NO)
    shutdown=TrayShutdown(root_path,events,confirm_shutdown)
    last_icon=None;last_render_error=''
    assets=REPO/'auto_annotation_tool/assets/lucide/icons'
    image=Image.open(assets/'server-32.png').convert('RGBA')
    alpha=image.getchannel('A');image=Image.new('RGBA',image.size,'#2878b5');image.putalpha(alpha)
    def event(view):return lambda *args:events.put(view)
    menu=Menu(MenuItem('Stanowiska obliczeniowe',event('status'),default=True),
        MenuItem('Udostępniane urządzenia',event('devices')),
        MenuItem('Zaufane stanowiska',event('clients')),MenuItem('Zadania',event('jobs')),
        MenuItem('Nasłuch i ustawienia',event('settings')),Menu.SEPARATOR,
        MenuItem('Zamknij ikonę — pozostaw Worker',event('exit'),enabled=lambda item:not shutdown.pending),
        MenuItem('Zamknij Worker i ikonę',event('shutdown'),enabled=lambda item:not shutdown.pending))
    icon=Icon('ALPRWorker',image,'ALPR Worker',menu)
    tray_thread=threading.Thread(target=icon.run,name='ALPRTray',daemon=True);tray_thread.start()
    def show(view):
        window=open_manager(app)
        if view!='status':window.show_owner(view)
    def tick():
        nonlocal last_command,last_icon,last_render_error
        while not events.empty():
            view=events.get_nowait()
            if isinstance(view,tuple):
                action,error=view
                if action=='shutdown_done':root.destroy();return
                if action=='shutdown_error':
                    print('Zamknięcie Workera:',error,flush=True)
                    messagebox.showerror('Nie zamknięto Workera',error+'\nIkona pozostaje dostępna.',parent=root)
                continue
            if shutdown.pending:continue
            if view=='shutdown':shutdown.request();continue
            if view=='exit':root.destroy();return
            show(view)
        command=read_json(root_path/'operator_command.json',{})
        if command.get('at',0)>last_command:
            last_command=command['at']
            if command.get('view')=='shutdown':shutdown.request()
            elif command.get('view')=='exit' and not shutdown.pending:root.destroy();return
            elif not shutdown.pending:
                if command.get('enable'):
                    def enable():
                        try:start(root_path,lan=True)
                        except Exception as exc:events.put('settings');atomic_json(root_path/'operator_start_error.json',dict(error=str(exc)))
                    threading.Thread(target=enable,daemon=True).start()
                show(command.get('view','status'))
        state=status(root_path)
        if icon.visible:
            atomic_json(root_path/'operator.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
        from .controller import icon_state
        glyph,color,description=icon_state(dict(local=state,nodes={}))
        icon.title='ALPR Worker — zamykanie nasłuchu…' if shutdown.pending else ('ALPR Worker — '+description)[:127]
        if (glyph,color)!=last_icon:
            try:
                with Image.open(assets/(glyph+'-32.png')) as source:alpha=source.getchannel('A')
                rendered=Image.new('RGBA',alpha.size,palette.get(color,palette['fg']));rendered.putalpha(alpha);icon.icon=rendered
                last_icon=(glyph,color);last_render_error=''
            except (OSError,ValueError) as exc:
                error='Nie można odczytać ikony '+glyph+': '+str(exc)
                if error!=last_render_error:print(error,flush=True)
                last_render_error=error;icon.title='ALPR Worker — brak zasobu ikony. Stan i zapytania pozostają dostępne w oknie.'
        atomic_json(root_path/'operator_ui_status.json',dict(at=time.time(),pid=os.getpid(),tray_visible=icon.visible,tray_thread=tray_thread.is_alive(),image_error=last_render_error,closing_worker=shutdown.pending))
        if not shutdown.pending and desktop_available():
            for p in (root_path/'access_requests').glob('*.json'):
                record=read_json(p,{})
                if record.get('status')=='pending' and not record.get('operator_approved') and record.get('expires',0)>time.time():
                    old=windows.get(record['id'])
                    if not old or not old.winfo_exists():
                        windows[record['id']]=AccessApproval(root,record,state.get('capabilities',{}),palette,root_path)
        for key,window in list(windows.items()):
            record=read_json(root_path/'access_requests'/(key+'.json'),{})
            if record.get('expires',0)<time.time() or record.get('status') in ('rejected','cancelled','approved'):
                if window.winfo_exists():window.destroy()
                windows.pop(key,None)
    def safe_tick():
        try:tick()
        except Exception as exc:print('Obsługa panelu Workera:',type(exc).__name__,str(exc),flush=True)
        finally:
            try:
                if root.winfo_exists():root.after(1000,safe_tick)
            except tk.TclError:pass
    root.after(200,safe_tick)
    try:root.mainloop()
    finally:
        icon.stop()
        controller=getattr(app,'_compute_controller',None)
        if controller:controller.close()
        (root_path/'operator.json').unlink(missing_ok=True);lock.__exit__(None,None,None)
    return 0
