"""Small station manager and Z4 adapter; network work never runs in Tk callbacks."""
from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from alpr_worker.client import Stations
from alpr_worker.common import read_json
from ..icons import IconManager

STATUS = {"queued": "W kolejce", "starting": "Uruchamianie", "running": "Trening",
          "completed": "Zakończone", "failed": "Niepowodzenie", "cancelled": "Anulowane",
          "interrupted": "Proces przerwany", "paused": "Wstrzymane", "submitting": "Sprawdzanie przyjęcia"}


def open_manager(app):
    old = getattr(app, "_compute_stations_window", None)
    if old and old.winfo_exists():
        old.deiconify(); old.lift(); return old
    window = StationWindow(app)
    app._compute_stations_window = window
    return window


class StationWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app.root)
        self.app = app; self.store = Stations(getattr(app,'compute_stations_root',None)); self.events = queue.Queue(); self.busy = False
        from alpr_worker.common import local_root
        self.worker_root=getattr(app,'worker_root',None) or local_root()
        from .compute_toolbar import controller_for
        self.controller=controller_for(app);self.access_pending=None;self._jobs_signature=None
        self._access_feedback_node=None
        self.title("Stanowiska obliczeniowe")
        self.geometry("960x650"); self.minsize(720, 480)
        self.configure(background=app.palette.get("bg", "#f6f7f4"))
        self.images = []
        body = ttk.Frame(self, padding=12, style="Panel.TFrame"); body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1); body.rowconfigure(4, weight=1)
        header = ttk.Frame(body, style="Panel.TFrame"); header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Stanowiska obliczeniowe", style="Panel.TLabel", font=("Segoe UI", 13, "bold")).pack(side="left")
        self.button(header, "Sprawdź", "refresh-cw", self.refresh).pack(side="right")
        self.button(header, "Odłącz", "link-off", self.revoke).pack(side="right", padx=5)
        self.nodes = ttk.Treeview(body, columns=("gpu", "status", "queue"), height=4)
        self.nodes.heading("#0", text="Stanowisko"); self.nodes.column("#0", width=210)
        self.nodes.heading('gpu',text='GPU / pamięć');self.nodes.column('gpu',width=280)
        self.nodes.heading('queue',text='Aktywne / oczekujące');self.nodes.column('queue',width=130)
        self.nodes.heading("status", text="Dostępność")
        self.nodes.grid(row=1, column=0, sticky="ew", pady=(8, 4))
        self.nodes.bind("<<TreeviewSelect>>", lambda _: self.show_selected())
        self.status = tk.StringVar(value="Wybierz stanowisko, aby sprawdzić sprzęt i kolejkę.")
        ttk.Label(body, textvariable=self.status, style="PanelMuted.TLabel", wraplength=850, justify="left").grid(row=2, column=0, sticky="ew", pady=5)
        bar = ttk.Frame(body, style="Panel.TFrame"); bar.grid(row=3, column=0, sticky="ew", pady=4)
        ttk.Label(bar, text="Zadania tego Desktopu", style="Panel.TLabel").pack(side="left")
        self.button(bar, "Monitoruj / odbierz w Z4", "download", self.monitor).pack(side="right")
        self.button(bar, "Zatrzymaj zadanie", "square", self.cancel).pack(side="right", padx=4)
        self.jobs = ttk.Treeview(body, columns=("state", "receipt"), height=6)
        self.jobs.heading("#0", text="Trening"); self.jobs.column("#0", width=420)
        self.jobs.heading("state", text="Stan"); self.jobs.heading("receipt", text="Odbiór wyników")
        self.jobs.grid(row=4, column=0, sticky="nsew")
        self.body=body
        self.pair_toggle = ttk.Button(body, text="Dodaj ręcznie…", command=self.toggle_pair)
        self.pair_toggle.grid(row=5, column=0, sticky="w", pady=(8, 0))
        self.button(body,'Poproś o dostęp','link',self.request_access).grid(row=5,column=0,sticky='e',pady=(8,0))
        self.access_box=ttk.Frame(body,style='Panel.TFrame',padding=8)
        self.owner_box=ttk.Frame(body,style='Panel.TFrame',padding=8)
        self.pair_box = ttk.Frame(body, style="Panel.TFrame", padding=(0, 7))
        self.pair_box.columnconfigure(1, weight=1)
        self.name = tk.StringVar(); self.url = tk.StringVar(); self.document = tk.StringVar(); self.code = tk.StringVar()
        for i, (text, var) in enumerate((("Nazwa", self.name), ("Adres HTTPS", self.url), ("Certyfikat Workera", self.document), ("Kod jednorazowy", self.code))):
            ttk.Label(self.pair_box, text=text, style="Panel.TLabel").grid(row=i, column=0, sticky="w", padx=(0, 8), pady=2)
            ttk.Entry(self.pair_box, textvariable=var, show="•" if var is self.code else "").grid(row=i, column=1, sticky="ew", pady=2)
        self.button(self.pair_box, "Wybierz…", "folder-open", self.pick_certificate).grid(row=2, column=2, padx=6)
        self.button(self.pair_box, "Sparuj", "link", self.pair).grid(row=3, column=2, padx=6)
        ttk.Label(self.pair_box, text="Na Workerze: python ./worker.py pair. Zaimportuj jego publiczny plik pairing.alprworker.json.",
                  style="PanelMuted.TLabel", wraplength=850).grid(row=4, column=0, columnspan=3, sticky="w", pady=4)
        self.load_nodes()
        self.after(100, self.drain)
        self.after(700,self.auto_refresh)
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    def button(self, parent, text, icon, command):
        image = IconManager.get_image(icon, size=(20, 20), master=self, color=self.app.palette.get("fg", "#26372b"))
        self.images.append(image)
        return ttk.Button(parent, text=text, image=image, compound="left", command=command)

    def load_nodes(self):
        data=self.controller.snapshot();local=data.get('local',{})
        rows={'local':('Ten komputer', 'Nasłuch aktywny' if local.get('daemon') else 'Nasłuch wyłączony',local.get('capabilities',{}),local.get('jobs',[]))}
        from alpr_worker.contract import compatibility
        from alpr_worker.capabilities import software
        for key,entry in data.get('nodes',{}).items():
            state='Wykryte — poproś o dostęp' if entry.get('discovered') else 'Zaufane — niedostępne'
            if entry.get('revoked'):state='Dostęp wygasł lub cofnięty'
            if entry.get('available'):
                state='Dostępne' if not compatibility(software(),entry['cap']) else 'Wymaga zgodnej wersji'
            if self.access_pending and key==self.access_pending.node['worker_id']:state='Oczekiwanie na akceptację'
            rows[key]=(entry['node']['name'],state,entry.get('cap',{}),entry.get('jobs',[]))
        for key,node in self.store.all().items():rows.setdefault(key,(node['name'],'Sprawdzanie…',{},[]))
        for key in self.nodes.get_children():
            if key not in rows:self.nodes.delete(key)
        for key,(name,state,cap,jobs) in rows.items():
            gpu='; '.join(f"{g['name']} · {g['memory_gb']:.1f} GiB" for g in cap.get('gpus',[])) or ('CPU' if cap else '—')
            values=(gpu,state,f"{sum(j['status'] in ('starting','running') for j in jobs)} / {sum(j['status']=='queued' for j in jobs)}")
            if self.nodes.exists(key):self.nodes.item(key,text=name,values=values)
            else:self.nodes.insert('', 'end',iid=key,text=name,values=values)
        if not self.nodes.selection():self.nodes.selection_set('local')

    def show_selected(self):
        selected=self.nodes.selection()
        if not selected:return
        key=selected[0];data=self.controller.snapshot()
        entry=data.get('local',{}) if key=='local' else data.get('nodes',{}).get(key,{})
        jobs=entry.get('jobs',[])
        sig=repr((key,jobs))
        if sig!=self._jobs_signature:
            self._jobs_signature=sig;self.jobs.delete(*self.jobs.get_children())
            for job in jobs:
                receipt=('Informacja o niepowodzeniu odebrana' if job['status']=='failed' else 'Wyniki odebrane') if job.get('received') else 'Do odebrania' if job['status'] in ('completed','failed','interrupted') else '—'
                self.jobs.insert('', 'end',iid=job['job_id'],text=job.get('name') or job['run_id'],values=(STATUS.get(job['status'],job['status']),receipt))
        if self.access_pending:return
        if self._access_feedback_node is not None:
            if key==self._access_feedback_node and entry.get('available'):
                self._access_feedback_node=None;self.access_box.grid_remove()
            elif key==self._access_feedback_node:self.access_box.grid()
            else:self.access_box.grid_remove()
        if key=='local':self.status.set('Ten komputer. Włączenie nasłuchu nie udziela dostępu innym stanowiskom.')
        elif entry.get('error'):self.status.set('Stanowisko niedostępne. '+entry['error'])
        elif entry.get('discovered'):self.status.set('Wybierz „Poproś o dostęp”. Porównaj kod na obu komputerach; operator drugiego stanowiska wybierze udostępniane urządzenia.')
        elif entry.get('cap'):
            cap=entry['cap'];permissions=cap.get('permissions',{})
            self.status.set(f"Udostępnione urządzenia: {', '.join(permissions.get('devices',[])) or 'brak'}. Wolne miejsce: {cap['disk_free']/1024**3:.1f} GiB. {entry['node']['url']}")

    def auto_refresh(self):
        if not self.winfo_exists():return
        self.load_nodes();self.show_selected()
        if self.access_pending and not self.busy:
            self.task(self.access_pending.poll,self.access_result)
        self.after(2000,self.auto_refresh)

    def request_access(self):
        selected=self.nodes.selection()
        if not selected or selected[0]=='local':return
        entry=self.controller.snapshot().get('nodes',{}).get(selected[0],{})
        node=entry.get('node')
        if selected[0] in self.store.all() and not entry.get('revoked'):
            self.status.set('Stanowisko jest już zaufane. Nie wymaga ponownego parowania.');return
        if not node:return
        from alpr_worker.access import AccessClient
        def begin():
            access=AccessClient(self.store,node);result=access.begin();return access,result
        def show(value):
            self.access_pending,result=value
            self._access_feedback_node=None
            for child in self.access_box.winfo_children():child.destroy()
            self.access_box.grid(row=6,column=0,sticky='ew',pady=6)
            ttk.Label(self.access_box,text='Porównaj kod z komputerem '+node['name'],style='Panel.TLabel').pack(anchor='w')
            ttk.Label(self.access_box,text=self.access_pending.code,font=('Segoe UI',18,'bold'),style='Panel.TLabel').pack(anchor='w')
            self.button(self.access_box,'Kod jest zgodny','shield-check',self.confirm_access).pack(side='left')
            self.button(self.access_box,'Anuluj','x',self.cancel_access).pack(side='left',padx=6)
            self.access_result(result)
        self.task(begin,show)

    def confirm_access(self):
        if self.access_pending:
            self.access_pending.confirmed=True
            self.task(self.access_pending.poll,self.access_result)

    def cancel_access(self):
        if self.access_pending:
            self.access_pending.cancelled=True
            self.task(self.access_pending.poll,self.access_result)
            self.status.set('Wycofuję zapytanie o dostęp…')

    def access_result(self,result):
        if result['status']=='approved':
            self.access_pending=None;self.access_box.grid_remove();self.status.set('Dostęp przyznany. Stanowisko zapisano.');self.load_nodes()
            tab=self.app.tabs.get('training')
            if tab and hasattr(tab,'compute_station_combo'):refresh_choices(tab)
        elif result['status'] in ('rejected','cancelled'):
            node=self.access_pending.node
            self._access_feedback_node=node['worker_id'];self.access_pending=None
            for child in self.access_box.winfo_children():child.destroy()
            outcome='Prośba odrzucona' if result['status']=='rejected' else 'Prośba anulowana'
            message=f"{node['name']}: {outcome} — dostęp nie został przyznany. Możesz wysłać nową prośbę."
            ttk.Label(self.access_box,text=message,style='PanelMuted.TLabel',wraplength=850,justify='left').pack(anchor='w')
            self.access_box.grid(row=6,column=0,sticky='ew',pady=6)
            self.status.set(message);self.show_selected()
        else:self.status.set('Porównaj kod na obu komputerach i potwierdź zgodność. Oczekuję na zgodę operatora stanowiska wykonawczego.')

    def show_owner(self,view='settings'):
        from .compute_owner import show_owner
        show_owner(self,view)

    def toggle_listen(self):
        from .compute_owner import toggle_listen
        toggle_listen(self)

    def task(self, action, callback):
        if self.busy:
            return
        self.busy = True
        def run():
            try:
                result = action(); self.events.put((callback, result, None))
            except Exception as exc:
                self.events.put((callback, None, str(exc)))
        threading.Thread(target=run, name="ALPRStationQuery", daemon=True).start()

    def drain(self):
        if not self.winfo_exists():return
        try:
            while True:
                callback, value, error = self.events.get_nowait(); self.busy = False
                if error:
                    self.status.set(error)
                    import time
                    if self.access_pending and self.access_pending.record and self.access_pending.record['expires']<time.time():
                        self.access_pending=None;self.access_box.grid_remove()
                else:
                    callback(value)
        except queue.Empty:
            pass
        self.after(150, self.drain)

    def refresh(self):
        selection = self.nodes.selection()
        if not selection or self.busy:
            return
        key = selection[0]; self.status.set("Sprawdzam sprzęt i dostępność stanowiska…")
        def query():
            if key == "local":
                from alpr_worker.capabilities import hardware, software
                from ..config import CONFIG
                return {**software(), **hardware(CONFIG.WORKSPACE_DIR)}, []
            c = self.store.client(key)
            return c.request("GET", "/v1/capabilities"), c.request("GET", "/v1/jobs")["jobs"]
        def show(result):
            cap, jobs = result
            gpu = "; ".join(f"{p['name']} · {p['memory_gb']:.1f} GiB VRAM" for p in cap["gpus"]) or "CPU"
            self.status.set(f"{gpu}   |   RAM wolne: {cap['ram_available']/1024**3:.1f} GiB   |   Dysk: {cap['disk_free']/1024**3:.1f} GiB\n"
                            f"Python {cap['versions']['python']} · PyTorch {cap['versions']['torch']} · Ultralytics {cap['versions']['ultralytics']}   |   {len(jobs)} zadań")
            from alpr_worker.contract import compatibility
            from alpr_worker.capabilities import software
            self.nodes.set(key, "status", "Dostępne" if not compatibility(software(),cap) else 'Wymaga zgodnej wersji')
            self.jobs.delete(*self.jobs.get_children())
            for job in jobs:
                self.jobs.insert("", "end", iid=job["job_id"], text=job["name"] or job["run_id"],
                    values=(STATUS.get(job["status"], job["status"]), ('Informacja o niepowodzeniu odebrana' if job['status']=='failed' else 'Wyniki odebrane') if job["received"] else "Do odebrania" if job["status"] in ("completed", "failed", "interrupted") else "—"))
            tab = self.app.tabs.get("training")
            if tab and hasattr(tab, "compute_station_combo"):
                refresh_choices(tab)
        self.task(query, show)

    def toggle_pair(self):
        if self.pair_box.winfo_manager():
            self.pair_box.grid_remove()
        else:
            self.pair_box.grid(row=8, column=0, sticky="ew")

    def pick_certificate(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("Certyfikat stanowiska", "*.alprworker.json")])
        if path:
            try:
                doc = read_json(path)
                self.document.set(path); self.url.set(doc["url"]); self.name.set(doc["name"])
                self.status.set("Odcisk certyfikatu: " + doc["fingerprint"])
            except Exception as exc:
                self.status.set("Nie można odczytać dokumentu parowania: " + str(exc))

    def pair(self):
        args = (self.document.get(), self.code.get(), self.name.get(), self.url.get())
        self.code.set("")
        self.task(lambda: self.store.pair(*args), lambda _: (self.status.set("Stanowisko sparowane. Poświadczenia zapisano dla bieżącego użytkownika Windows."), self.load_nodes()))

    def revoke(self):
        selected = self.nodes.selection()
        if selected and selected[0] != "local":
            key = selected[0]
            self.task(lambda: self.store.revoke(key), lambda _: (self.status.set("Zgoda Workera została odwołana."), self.load_nodes()))

    def cancel(self):
        node = self.nodes.selection(); job = self.jobs.selection()
        if node and job and node[0] != "local":
            key, jid = node[0], job[0]
            self.task(lambda: self.store.client(key).request("POST", f"/v1/jobs/{jid}/cancel", {}), lambda _: self.status.set("Zlecono zatrzymanie. Worker potwierdzi zakończenie po finalizacji runtime."))

    def monitor(self):
        if getattr(self.app,'worker_operator_only',False):
            self.status.set('Odbierz wynik w Z4 na Desktopie, który zlecił trening.');return
        selected = self.jobs.selection()
        if not selected:
            return
        record_path = self.store.root / "jobs" / (selected[0] + ".json")
        record = read_json(record_path)
        if not record:
            self.status.set("Brak lokalnego powiązania projektu. Odbierz zadanie na Desktopie, który je wysłał."); return
        tab = self.app._ensure_tab_loaded("training", select=True)
        if tab is None:
            return
        tab._ensure_step4_train_tab_built()
        if tab.trainer.is_training:
            self.status.set("Z4 już monitoruje trening. Zatrzymanie lub zamknięcie klienta nie usuwa zadań Workera."); return
        from ..training.trainer import YOLOPoseTrainer
        from ..training.training_history import TrainingHistory
        from alpr_worker.integration import RemoteExecution
        tab.history = TrainingHistory(Path(record["history_dir"]), reconcile_on_load=False)
        tab.trainer = YOLOPoseTrainer(tab.history)
        tab.current_run_id = record["run"]["id"]
        tab._bind_trainer_callbacks()
        backend = RemoteExecution(record["node_id"], registry_dispatch=lambda action: register_on_ui(tab, action))
        def reconnect():
            backend.reconnect(tab.trainer, record_path)
        self.task(reconnect, lambda _: (tab._set_training_running_ui_state(tab.current_run_id, status_text="Monitoruję zadanie Workera."), tab._load_history()))
        try:
            tab.main_nb.select(tab.tab_train)
        except (AttributeError, tk.TclError):
            pass


def selected_node(host):
    value = getattr(host, "compute_station_var", None)
    return (getattr(host, "_compute_station_ids", {}) or {}).get(value.get()) if value else None


def refresh_choices(host):
    nodes = Stations().all()
    host._compute_station_ids = {"Lokalne": None, **{node["name"] + " · " + key[:6]: key for key, node in nodes.items()}}
    host.compute_station_combo.configure(values=list(host._compute_station_ids))
    if host.compute_station_var.get() not in host._compute_station_ids:
        host.compute_station_var.set("Lokalne")


def build_selector(host, parent, *, toolbar=False):
    box = ttk.Frame(parent, style="Panel.TFrame")
    box.pack(fill="x", pady=(0, 8))
    ttk.Label(box, text="Stanowisko", style="Panel.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6))
    host.compute_station_var = tk.StringVar(value="Lokalne")
    host.compute_station_combo = ttk.Combobox(box, textvariable=host.compute_station_var, state="readonly", width=24)
    host.compute_station_combo.grid(row=0, column=1, sticky="ew")
    icon = IconManager.get_image("network", size=(20,20), master=box, color=host.app.palette.get("fg", "#26372b"))
    host._compute_network_icon = icon
    ttk.Button(box, image=icon, command=lambda: open_manager(host.app), width=3).grid(row=0, column=2, padx=(4,0))
    host.device_var = getattr(host, "device_var", tk.StringVar(value="auto"))
    device_label=ttk.Label(box, text="Urządzenie", style="Panel.TLabel")
    device_label.grid(row=1, column=0, sticky="w", pady=3)
    host.device_combo = ttk.Combobox(box, textvariable=host.device_var, state="readonly", width=24)
    host.device_combo.grid(row=1, column=1, columnspan=2, sticky="ew", pady=3)
    host.compute_summary_var = tk.StringVar(value="Trening na tym komputerze. Worker nie jest wymagany.")
    label = ttk.Label(box, textvariable=host.compute_summary_var, style="PanelMuted.TLabel", wraplength=340, justify="left")
    label.grid(row=2, column=0, columnspan=3, sticky="ew", pady=3)
    box.columnconfigure(1, weight=1)
    host._compute_capabilities = None; host._compute_selection_generation = 0
    refresh_choices(host)
    host.device_combo.configure(values=host._get_available_devices())
    host.device_combo.bind("<<ComboboxSelected>>", lambda _: host._refresh_training_recommendation_table())
    host.compute_station_combo.bind("<<ComboboxSelected>>", lambda _: station_changed(host))
    if toolbar:
        from .form_scroll import FormScroll
        box.pack_configure(pady=0)
        box.columnconfigure(1,weight=0);box.columnconfigure(4,weight=0);box.columnconfigure(5,weight=1)
        host.device_combo.configure(width=36)
        device_label.grid_configure(row=0,column=3,padx=(20,8),pady=0)
        host.device_combo.grid_configure(row=0,column=4,columnspan=1,pady=0)
        label.grid_configure(row=1,column=0,columnspan=5,pady=(4,0))
        def summary(*_):
            if selected_node(host):label.grid()
            else:label.grid_remove()
        def fit(event):
            if event.widget is not box:return
            label.configure(wraplength=max(200,event.width-12))
            compact=event.width<round(760*box.winfo_fpixels('1i')/96)
            device_label.grid_configure(row=1 if compact else 0,column=0 if compact else 3,padx=(0,8) if compact else (20,8),pady=(6,0) if compact else 0)
            host.device_combo.grid_configure(row=1 if compact else 0,column=1 if compact else 4,columnspan=2 if compact else 1,pady=(6,0) if compact else 0)
            label.grid_configure(row=2 if compact else 1,columnspan=5)
            summary()
        host.compute_summary_var.trace_add('write',summary);box.bind('<Configure>',fit)
        summary();FormScroll(box)
        host.compute_selector_box=box


def station_changed(host):
    host._compute_selection_generation += 1
    generation = host._compute_selection_generation
    node_id = selected_node(host)
    host._compute_capabilities = None
    if not node_id:
        host.compute_summary_var.set("Trening na tym komputerze. Worker nie jest wymagany.")
        host.device_combo.configure(values=host._get_available_devices()); host.device_var.set("Auto")
        host._refresh_training_recommendation_table(); return
    host.compute_summary_var.set("Sprawdzam stanowisko i dostępne urządzenia…")
    host.device_combo.configure(values=(), state="disabled")
    def query():
        try:
            cap = Stations().client(node_id).request("GET", "/v1/capabilities")
            error = ""
        except Exception as exc:
            cap = None; error = str(exc)
        def apply():
            if host._compute_selection_generation != generation:
                return
            host._compute_capabilities = cap
            if cap:
                choices=host._get_available_devices()
                host.device_combo.configure(values=choices, state="readonly")
                host.device_var.set(choices[0] if choices else '')
                gpu = ", ".join(g["name"] for g in cap["gpus"]) or "CPU"
                host.compute_summary_var.set(f"{gpu} · wolne {cap['disk_free']/1024**3:.1f} GiB. Dataset, wagi i wielkość transferu zostaną sprawdzone przy starcie.")
                host._refresh_training_recommendation_table()
            else:
                host.compute_summary_var.set("Stanowisko niedostępne. Sprawdź Workera i połączenie. " + error)
        host._ui(apply)
    threading.Thread(target=query, name="ALPRStationCapabilities", daemon=True).start()


def execution_request(host, request):
    from ..campaign_manager import CAMPAIGN
    from ..config import CONFIG
    from ..registry.az_registry import project_id_from_folder_name
    from ..workflow_context import resolve_work_context
    context = dict(dataset_name=Path(request["dataset_path"]).name, training_target=request["training_target"],
                   workspace_root=str(CONFIG.WORKSPACE_DIR), models_dir=str(CONFIG.DIR_6_MODELS))
    if resolve_work_context(host).project:
        name = CAMPAIGN.get_active_project_name(); root = Path(CAMPAIGN.get_project_root_dir(name)).resolve()
        context.update(project_name=name, project_root=str(root), project_id=project_id_from_folder_name(root.name),
                       iteration=CAMPAIGN.get_current_iteration_num(), wizard_step=4, models_dir=str(root / "6_models"))
    request["execution_context"] = context
    node_id = selected_node(host)
    if not node_id:
        return
    if not getattr(host, "_compute_capabilities", None):
        raise ValueError("Nie potwierdzono połączenia z wybranym Workerem. Sprawdź stanowisko przed startem.")
    from alpr_worker.integration import RemoteExecution
    def summary(report, node):
        host._ui(lambda: host.compute_summary_var.set(f"{node['name']} · środowisko zgodne · wagi zaufane\n"
            f"Do przesłania: {report['missing_bytes']/1024**2:.1f} MiB · wolne: {report['disk_free']/1024**3:.1f} GiB · kolejka: {report['queue']}"))
    request["execution_backend"] = RemoteExecution(node_id, context=context, preflight=summary,
        registry_dispatch=lambda action: register_on_ui(host, action))


def register_on_ui(host, action):
    """Serialize native project writes with GUI edits/iteration changes."""
    if threading.current_thread() is threading.main_thread():
        return action()
    finished = threading.Event(); errors = []
    def apply():
        try:
            action()
        except Exception as exc:
            errors.append(exc)
        finally:
            finished.set()
    if host._ui(apply) is False or not finished.wait(30):
        raise RuntimeError("Nie potwierdzono zapisu do projektu. Wyniki są zachowane; odbierz je po ponownym otwarciu Desktopu.")
    if errors:
        raise errors[0]


def remote_run(host):
    return (getattr(getattr(host.trainer, "current_run", None), "execution", {}) or {}).get("mode") == "remote"
