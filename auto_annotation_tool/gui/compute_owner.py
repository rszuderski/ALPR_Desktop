"""Local owner controls shared by the existing station dialog and tray host."""
import os
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
from alpr_worker.common import local_root,read_json,atomic_json
from alpr_worker import local,policy


def toggle_listen(window):
    state=local.status(window.worker_root)
    if state.get('daemon'):
        running=[j for j in state.get('jobs',[]) if j['status'] in ('starting','running')]
        if running and not messagebox.askyesno('Wyłączenie nasłuchu','Trening będzie działał dalej. Monitorowanie i odbiór wrócą po włączeniu nasłuchu. Wyłączyć nasłuch?',parent=window):return
        window.task(lambda:local.stop(window.worker_root),lambda _:window.status.set('Kończę nasłuch. Rozpoczęte treningi działają niezależnie.'))
    else:
        window.task(lambda:(local.open_operator(enable=True,root=window.worker_root),local.start(window.worker_root,lan=True)),lambda _:window.status.set('Nasłuch uruchomiony. Dostęp wymaga osobnej zgody.'))


def show_owner(window,view):
    box=window.owner_box
    for child in box.winfo_children():child.destroy()
    box.grid(row=7,column=0,sticky='ew',pady=6)
    ttk.Button(box,text='Zwiń',command=box.grid_remove).pack(anchor='e')
    root=window.worker_root
    if view=='jobs':
        window.nodes.selection_set('local');window.show_selected()
        ttk.Label(box,text='Zadania tego komputera są w tabeli powyżej.',style='Panel.TLabel').pack(anchor='w');return
    if view=='clients':
        ttk.Label(box,text='Dostęp do tego komputera',style='Panel.TLabel').pack(anchor='w')
        tree=ttk.Treeview(box,columns=('scope',),height=3);tree.heading('#0',text='Zaufane stanowisko');tree.heading('scope',text='Udostępnione urządzenia');tree.pack(fill='x')
        for row in read_json(root/'clients.json',{}).values():
            tree.insert('', 'end',iid=row['id'],text=row['name'],values=(', '.join(row.get('permissions',{}).get('devices',[])) or 'Dotychczasowe GPU',))
        def revoke():
            selected=tree.selection()
            if selected:window.task(lambda:policy.revoke_local(root,selected[0]),lambda _:show_owner(window,'clients'))
        window.button(box,'Cofnij dostęp','link-off',revoke).pack(anchor='w',pady=4);return
    if view=='devices':
        ttk.Label(box,text='Wybierz urządzenia udostępniane innym stanowiskom',style='Panel.TLabel').pack(anchor='w')
        def loaded(cap):
            if not box.winfo_exists():return
            current=policy.load(root,cap);variables={}
            for key,label in [(str(g['index']),f"CUDA:{g['index']} — {g['name']} · {g['memory_gb']:.1f} GiB") for g in cap['gpus']]+[('cpu','CPU — udostępnij świadomie')]:
                var=tk.BooleanVar(value=key in current['devices']);variables[key]=var
                ttk.Checkbutton(box,text=label,variable=var).pack(anchor='w')
            def save():
                chosen=[key for key,v in variables.items() if v.get()]
                window.task(lambda:policy.set_devices(root,chosen),lambda _:window.status.set('Zapisano udostępniane urządzenia. Aktywny trening zachowuje swoją konfigurację.'))
            window.button(box,'Zapisz urządzenia','shield-check',save).pack(anchor='w',pady=4)
        from alpr_worker.capabilities import hardware
        window.task(lambda:hardware(root),loaded);return
    config=read_json(root/'config.json',{})
    ttk.Label(box,text='Worker na tym komputerze',style='Panel.TLabel').pack(anchor='w')
    bar=ttk.Frame(box,style='Panel.TFrame');bar.pack(fill='x',pady=4)
    window.button(bar,'Włącz / wyłącz nasłuch','server',lambda:toggle_listen(window)).pack(side='left')
    state=local.status(root);enabled=state.get('sharing',{}).get('enabled',True)
    window.button(bar,'Wstrzymaj udostępnianie' if enabled else 'Wznów udostępnianie','square' if enabled else 'play',
        lambda:window.task(lambda:policy.set_enabled(root,not enabled),lambda _:show_owner(window,'settings'))).pack(side='left',padx=5)
    def logs():
        path=root/'daemon.log'
        if path.is_file():os.startfile(str(path))
        else:window.status.set('Dziennik powstanie po pierwszym uruchomieniu Workera.')
    window.button(bar,'Dziennik','file-text',logs).pack(side='left')
    def trust_model():
        path=filedialog.askopenfilename(parent=window,title='Wybierz zaufane lokalne wagi modelu',filetypes=[('Wagi PyTorch','*.pt')])
        if not path:return
        from pathlib import Path
        from alpr_worker.storage import Store
        def inspected(asset):
            if messagebox.askyesno('Zaufanie do wag modelu',f"Plik: {Path(path).name}\nSHA-256: {asset['sha256']}\n\nZatwierdzić ten konkretny model? Pliki PT mogą zawierać kod wykonywany podczas odczytu. Wybieraj wyłącznie znane, zaufane źródła.",parent=window):
                def save():
                    from alpr_worker.common import file_lock
                    with file_lock(root/'trusted-models.lock'):
                        trusted=read_json(root/'trusted-models.json',{});trusted[asset['sha256']]=dict(asset,name=Path(path).name)
                        atomic_json(root/'trusted-models.json',trusted)
                window.task(save,lambda _:window.status.set('Zatwierdzono sumę SHA wybranego modelu. Plik źródłowy pozostaje bez zmian.'))
        window.task(lambda:Store(root).register(Path(path),external=True),inspected)
    window.button(box,'Zatwierdź lokalne wagi modelu…','database',trust_model).pack(anchor='w',pady=4)
    def network_access():
        import subprocess,sys
        from alpr_worker.local import REPO
        cfg=read_json(root/'config.json',{})
        subprocess.Popen([str(REPO/'ALPR_Worker.exe'),'--configure-network','--program',sys.executable,'--port',str(cfg.get('port',8765))],cwd=str(REPO))
    window.button(box,'Zezwól na dostęp w sieci prywatnej…','network',network_access).pack(anchor='w',pady=4)
    ttk.Label(box,text='Zamknięcie tego okna nie zatrzymuje Workera ani treningów.',style='PanelMuted.TLabel').pack(anchor='w')


class AccessApproval(tk.Toplevel):
    def __init__(self,parent,record,cap,palette,root_path):
        super().__init__(parent)
        self.record=record;self.root_path=root_path
        self.title('Udostępnienie stanowiska ALPR');self.resizable(True,False)
        box=ttk.Frame(self,padding=16,style='Panel.TFrame');box.pack(fill='both',expand=True)
        ttk.Label(box,text=record['hello']['name']+' prosi o dostęp',font=('Segoe UI',12,'bold'),style='Panel.TLabel').pack(anchor='w')
        ttk.Label(box,text='Porównaj kod na obu komputerach. Zatwierdź tylko zgodny kod.',style='Panel.TLabel').pack(anchor='w',pady=(8,0))
        ttk.Label(box,text=record['code'],font=('Segoe UI',20,'bold'),style='Panel.TLabel').pack(anchor='w',pady=6)
        import hashlib
        identity=hashlib.sha256(bytes.fromhex(record['hello']['public_key'])).hexdigest()
        ttk.Label(box,text='Tożsamość klienta: '+identity[:24]+'…',style='PanelMuted.TLabel').pack(anchor='w')
        ttk.Label(box,text='Zakres: trening tablic i znaków, przesyłanie danych i odbiór własnych wyników.',wraplength=550,style='Panel.TLabel').pack(anchor='w',pady=6)
        self.devices={}
        for key,label in [(str(g['index']),f"CUDA:{g['index']} — {g['name']} · {g['memory_gb']:.1f} GiB") for g in cap.get('gpus',[])]+[('cpu','CPU')]:
            var=tk.BooleanVar(value=key!='cpu');self.devices[key]=var
            ttk.Checkbutton(box,text=label,variable=var).pack(anchor='w')
        self.remember=tk.BooleanVar(value=True)
        ttk.Checkbutton(box,text='Zapamiętaj zaufane stanowisko',variable=self.remember).pack(anchor='w',pady=6)
        self.message=tk.StringVar(value='Zgoda na urządzenie nie zatwierdza nowych wag modeli.')
        ttk.Label(box,textvariable=self.message,wraplength=550,style='PanelMuted.TLabel').pack(anchor='w')
        bar=ttk.Frame(box,style='Panel.TFrame');bar.pack(fill='x',pady=(10,0))
        ttk.Button(bar,text='Odrzuć',command=lambda:self.decide(False)).pack(side='right')
        ttk.Button(bar,text='Kod zgodny — udostępnij',command=lambda:self.decide(True)).pack(side='right',padx=6)
        self.protocol('WM_DELETE_WINDOW',lambda:self.decide(False))

    def decide(self,accept):
        from alpr_worker.access import decide
        try:
            decide(self.root_path,self.record['id'],accept=accept,devices=[k for k,v in self.devices.items() if v.get()],persistent=self.remember.get())
            self.destroy()
        except Exception as exc:self.message.set(str(exc))
