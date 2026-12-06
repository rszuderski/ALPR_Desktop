"""Small controlled-experiment section and asynchronous frozen validation for Z4."""
from __future__ import annotations

from ..workflow_context import resolve_work_context

from copy import deepcopy
from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ..campaign_manager import CAMPAIGN
from .z4_flow_models import TrainingSource, TrainingSourceStats
from ..training.mz_experiment_runtime import (
    MZ_VARIANTS, MZExperimentSelection, prepare_mz_experiment, read_mz_experiment_protocol,
)
from ..training.mz_experiment_runtime import selected_dataset, protocol_variants, SYNTHETIC_PAIR_SCHEMA, build_synthetic_pair_protocol

_FIELDS = ("dataset_var", "dataset_variant_var", "base_model_var", "base_custom_var", "name_var",
           "epochs_var", "batch_var", "imgsz_var", "lr0_var", "device_var")
_ADVANCED_FIELDS = ("ft_memory_policy_var", "ft_amp_var", "ft_mosaic_var", "ft_cache_var",
           "ft_workers_var", "ft_plots_var", "ft_seed_var", "ft_optimizer_var")
from ..training.online_augmentation import FIELDS as ONLINE_FIELDS
_ADVANCED_FIELDS += tuple('ft_aug_'+key+'_var' for key in ONLINE_FIELDS if key!='mosaic') + ('ft_aug_profile_var','ft_aug_albu_var')
_CONTEXT_FIELDS = ("_step4_dataset_mode", "_step4_route_selected", "_step4_train_unlocked",
    "_campaign_training_target", "_last_training_source", "_pending_step4_input_training_source",
    "_step4_dataset_summary_split_counts", "_dataset_variant_choices", "_current_training_dataset_is_pose",
    "_last_training_cockpit_summary", "_step4_creator_source_mode",
    "_step4_fine_tune_parent_run_id", "_step4_fine_tune_parent_model_path",
    "_step4_fine_tune_parent_history_dir")
_STORAGE_FIELDS = ("history", "trainer")


class _DetachedValue:
    """Route switch sees an empty source without writing normal Tk variables."""
    def __init__(self):
        self.value = ""

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def is_active(host) -> bool:
    variable = getattr(host, "mz_mode_var", None)
    return bool(variable is not None and variable.get() and getattr(host, "_mz_protocol", None))


def frozen_model_origin(host):
    return 'Wspólny checkpoint rodzica z protokołu' if host._mz_protocol.get('schema')==SYNTHETIC_PAIR_SCHEMA else 'Oficjalny checkpoint protokołu'


def _busy(host) -> bool:
    return bool(getattr(host, "_mz_validation_in_progress", False)
        or getattr(host, "_training_start_in_progress", False)
        or getattr(getattr(host, "trainer", None), "is_training", False))


def _frozen_widgets(host):
    for name in ("dataset_variant_combo", "base_combo", "base_custom_entry", "base_custom_btn",
                 "device_combo", "btn_apply_training_recommendation", "training_history_model_button"):
        widget = getattr(host, name, None)
        if widget is not None:
            yield widget
    for row in getattr(host, "_train_recommendation_cells", []) or []:
        if row.get("editor") is not None:
            yield row["editor"]
    for widget,_ in getattr(host,'_ft_protocol_controls',[]):
        yield widget


def refresh_controls(host) -> None:
    active = is_active(host)
    busy = _busy(host)
    details=getattr(host,'mz_details',None)
    if details is not None:
        if host.mz_mode_var.get():details.pack(fill='x',pady=(6,0))
        else:details.pack_forget()
    for name in ("mz_mode_check", "mz_load_button", "mz_variant_combo"):
        widget = getattr(host, name, None)
        if widget is not None:
            widget.configure(state="disabled" if busy else ("readonly" if name == "mz_variant_combo" else "normal"))
    if active:
        for widget in _frozen_widgets(host):
            widget.configure(state="disabled")
        if not host._mz_protocol.get('training',{}).get('online_augmentation'):
            host.btn_start_train.configure(state='disabled')
            _status(host,'Odczytano starszy protokół bez pełnej receptury augmentacji. Utwórz nową wersję protokołu przed treningiem.')
    elif getattr(host,'mz_mode_var',None) is not None and host.mz_mode_var.get():
        host.btn_start_train.configure(state='disabled')
    _sync_budget_controls(host)
    from . import z4_fine_tune_protocol
    z4_fine_tune_protocol.refresh_visibility(host)


def _sync_budget_controls(host):
    entry=getattr(host,'mz_budget_entry',None)
    if entry is None:return
    steps=host.mz_budget_mode.get()=='Kroki optymalizatora'
    host.mz_budget_limit=host.mz_steps_var if steps else host.epochs_var
    # Epoch budget is the basic form's variable, not a second numeric setting.
    entry.configure(textvariable=host.mz_budget_limit,state='disabled' if is_active(host) or _busy(host) else 'normal')
    host.mz_budget_combo.configure(state='disabled' if is_active(host) or _busy(host) else 'readonly')


def _status(host, text):
    variable = getattr(host, "mz_status_var", None)
    if variable is not None:
        variable.set(text)


def _selection_status(selection):
    if selection.preflight.get('historical_read_only'):
        return 'Odczyt archiwalny — start zablokowany. Brak pełnej receptury augmentacji; utwórz nową wersję protokołu.'
    protocol = selection.protocol
    training = protocol["training"]
    budget=protocol.get('budget') or {'mode':'epochs','limit':training['epochs']}
    unit='kroków optymalizacji' if budget['mode']=='optimizer_steps' else 'epok'
    return (f"Protokół zweryfikowany: {protocol['experiment_id']} / {selection.variant}.\n"
            f"Budżet: {budget['limit']} {unit}. Wartości w formularzu wynikają z protokołu i są zablokowane.")


def frozen_cockpit_summary(host):
    if not is_active(host):
        return None
    protocol = host._mz_protocol
    variant = host._mz_active_variant
    dataset, training = selected_dataset(protocol,variant), protocol["training"]
    target=protocol.get('task_target','char');task='Pose' if target=='plate' else 'Detect'
    architecture = protocol["models"][variant]["architecture"].replace("yolo", "YOLO", 1) + ' '+task
    environment = protocol.get("environment", {})
    hardware = "CPU" if training["device"] == "cpu" else str(environment.get("gpu") or training["device"])
    memory = float(environment.get("gpu_memory_bytes") or 0) / (1024 ** 3)
    if memory and training["device"] != "cpu":
        hardware += f" | {memory:.1f} GB VRAM"
    counts = {name:dataset[name + "_count"] for name in ("train", "val", "test")}
    legacy = not training.get('online_augmentation')
    return {"status":"Odczyt archiwalny — start zablokowany" if legacy else "Protokół zweryfikowany", "tone":"warning" if legacy else "success",
        "subtitle":f"{protocol['experiment_id']} • {variant} • {task}",
        "cards":[("Dataset", dataset["dataset_id"], "Dataset tablic (YOLO Pose)" if target=='plate' else "Dataset znaków (YOLO Detect)"),
            ("Próbka", f"{sum(counts.values())} obrazów", f"train {counts['train']} | val {counts['val']} | test {counts['test']}"),
            ("Model", architecture, "Wspólny checkpoint rodzica, SHA z protokołu" if protocol.get('schema')==SYNTHETIC_PAIR_SCHEMA else "Oficjalny checkpoint z protokołu"),
            ("Sprzęt", hardware, f"batch {training['batch']} | imgsz {training['imgsz']} | epoki {training['epochs']}")]}


def frozen_execution_summary_rows(host):
    summary = frozen_cockpit_summary(host)
    if summary is None:
        return None
    training = host._mz_protocol["training"]
    return [("Tor", "Tablice (YOLO Pose)" if host._mz_protocol.get('task_target')=='plate' else "Znaki (YOLO Detect)"), ("Eksperyment", host._mz_protocol["experiment_id"]),
        ("Dataset", selected_dataset(host._mz_protocol,host.mz_variant_var.get())["dataset_id"]),
        ("Model", summary["cards"][2][1]), ("Sprzęt", summary["cards"][3][1]),
        ("Parametry", f"{training['epochs']} epok | batch {training['batch']} | {training['imgsz']}px | LR {training['lr0']}"),
        ("Optimizer / seed", f"{training['optimizer']} / {training['seed']}"), ("Status", summary["status"])]


def validate_gui_context(host, protocol, *, require_target=True):
    if protocol.get('schema')!=SYNTHETIC_PAIR_SCHEMA and (getattr(host, "_step4_fine_tune_parent_run_id", "") or host._resolve_step4_fine_tune_parent_run() is not None):
        raise ValueError("Tryb kontrolowany wymaga oficjalnych wag bazowych. Wyłącz kontekst dotrenowania przed startem.")
    project = resolve_work_context(host).project
    if project and protocol.get("project") and project != protocol["project"]:
        raise ValueError("Otwórz projekt wskazany w protokole: " + protocol["project"])
    if project and protocol.get("iteration") is not None and CAMPAIGN.get_current_iteration_num() != protocol["iteration"]:
        raise ValueError("Aktywna iteracja nie odpowiada protokołowi eksperymentu.")
    locked = host._get_locked_campaign_training_target() if project else None
    target=protocol.get('task_target','char')
    if project and locked and locked != target:
        raise ValueError("Tor aktywnej kampanii nie odpowiada torowi zapisanemu w protokole.")
    if (require_target or project) and host._get_selected_training_target() != target:
        raise ValueError("Wybierz tor tablic (MT)." if target=='plate' else "Wybierz tor znaków (MZ).")


def _capture_state(host):
    variables = {name:getattr(host, name).get() for name in (*_FIELDS, *_ADVANCED_FIELDS, "rank_models_dir") if hasattr(host, name)}
    attributes = {name:(hasattr(host, name), deepcopy(getattr(host, name, None))) for name in _CONTEXT_FIELDS}
    storage = {name:(hasattr(host, name), getattr(host, name, None)) for name in _STORAGE_FIELDS}
    widgets = []
    combos = [getattr(host, name, None) for name in ("base_combo", "dataset_variant_combo", "device_combo")]
    for widget in _frozen_widgets(host):
        config = {"state":str(widget.cget("state"))}
        if widget in combos:
            config["values"] = widget.cget("values")
        widgets.append((widget, config))
    return {"variables":variables, "attributes":attributes, "storage":storage, "widgets":widgets,
        "protocol":deepcopy(getattr(host, "_mz_protocol", None)), "variant":getattr(host, "_mz_active_variant", None),
        "mode":is_active(host)}


def _switch_free_route(host, mode):
    saved = {name:getattr(host, name) for name in ("dataset_var", "dataset_variant_var") if hasattr(host, name)}
    try:
        for name in saved:
            setattr(host, name, _DetachedValue())
        host._set_step4_dataset_mode(mode, show_locked_message=False)
        if host._get_selected_training_target() != mode:
            raise ValueError("Nie udało się przełączyć typu datasetu na " + mode + ".")
    finally:
        for name, variable in saved.items():
            setattr(host, name, variable)


def _refresh_context(host):
    for name in ("_refresh_step4_dataset_mode_ui", "_refresh_step4_training_inputs_mode_ui",
                 "_refresh_training_base_model_identity_ui", "_refresh_training_execution_summary",
                 "_refresh_training_start_state"):
        callback = getattr(host, name, None)
        if callable(callback):
            callback()
    callback = getattr(host, "_refresh_training_cockpit", None)
    if callable(callback):
        callback()


def _restore_state(host, snapshot):
    host._mz_applying_protocol = True
    try:
        host.mz_mode_var.set(False)
        for name, (exists, value) in snapshot["storage"].items():
            if exists:
                setattr(host, name, value)
            elif hasattr(host, name):
                delattr(host, name)
        if not resolve_work_context(host).project:
            previous_mode = snapshot["attributes"]["_step4_dataset_mode"][1] or "char"
            if host._get_selected_training_target() != previous_mode:
                _switch_free_route(host, previous_mode)
        for name, (exists, value) in snapshot["attributes"].items():
            if exists:
                setattr(host, name, deepcopy(value))
            elif hasattr(host, name):
                delattr(host, name)
        for name, value in snapshot["variables"].items():
            getattr(host, name).set(value)
        for widget, config in snapshot["widgets"]:
            widget.configure(**config)
        host._mz_protocol = deepcopy(snapshot["protocol"])
        host._mz_active_variant = snapshot["variant"]
        host.mz_mode_var.set(snapshot["mode"])
        bind = getattr(host, "_bind_trainer_callbacks", None)
        if callable(bind):
            bind()
    finally:
        host._mz_applying_protocol = False


def _apply_selection(host, selection: MZExperimentSelection) -> None:
    validate_gui_context(host, selection.protocol, require_target=False)
    before = _capture_state(host)
    normal = getattr(host, "_mz_normal_state", None)
    variant_only = before["mode"] and before["protocol"] == selection.protocol
    if selection.protocol.get('schema')==SYNTHETIC_PAIR_SCHEMA:
        variant_only=False # A/B have different datasets; update the source and counts too.
    request = selection.request
    host._mz_applying_protocol = True
    try:
        host._mz_protocol = deepcopy(selection.protocol)
        host._mz_active_variant = selection.variant
        host.mz_variant_combo.configure(values=protocol_variants(selection.protocol))
        host.mz_variant_var.set(selection.variant)
        host.mz_mode_var.set(True)
        if not variant_only:
            target=request.get('training_target','char')
            if not resolve_work_context(host).project:
                _switch_free_route(host, target)
            host._step4_dataset_mode = target
            host._step4_route_selected = True
            host._step4_train_unlocked = True
            host._current_training_dataset_is_pose = target=='plate'
            dataset=selected_dataset(selection.protocol,selection.variant)
            counts = {name:dataset[name + "_count"] for name in ("train", "val", "test")}
            counts["total"] = sum(counts.values())
            source = TrainingSource(target=target, kind="yolo_dataset", dataset_dir=request["dataset_path"],
                yaml_path=str(Path(request["dataset_path"]) / "data.yaml"), validated=bool(selection.preflight.get('ok')),
                stats=TrainingSourceStats.from_mapping(counts), provenance="Protokół eksperymentu", source_stage="Z4/PZ2")
            host._last_training_source = source
            host._pending_step4_input_training_source = source
            host._step4_dataset_summary_split_counts = dict(counts)
            host.dataset_var.set(request["dataset_path"])
            host.dataset_variant_var.set(dataset["dataset_id"])
        label = host._get_custom_base_model_label()
        host.base_custom_var.set(request["base_model"])
        host.base_model_var.set(label)
        for field, key in (("epochs_var", "epochs"), ("batch_var", "batch_size"),
                           ("imgsz_var", "img_size"), ("lr0_var", "lr0"), ("device_var", "device")):
            getattr(host, field).set(request[key])
        host.name_var.set(request["name"])
        training=selection.protocol['training']
        for key in ('amp','mosaic','cache','workers','plots','seed','optimizer'):
            variable=getattr(host,f'ft_{key}_var',None)
            if variable is not None and key in training:variable.set(training[key])
        if hasattr(host,'ft_memory_policy_var'):host.ft_memory_policy_var.set('Stałe parametry')
        from .z4_fine_tune_protocol import sync_augmentation_protocol
        sync_augmentation_protocol(host, training)
        if hasattr(host,'mz_budget_mode'):
            budget=selection.protocol.get('budget') or dict(mode='epochs',limit=training['epochs'])
            host.mz_budget_mode.set('Kroki optymalizatora' if budget['mode']=='optimizer_steps' else 'Epoki')
            _sync_budget_controls(host);host.mz_budget_limit.set(budget['limit'])
        _refresh_context(host)
        validate_gui_context(host, selection.protocol)
    except Exception:
        _restore_state(host, before)
        try:
            _refresh_context(host)
        except Exception:
            pass
        raise
    finally:
        host._mz_applying_protocol = False
    if normal is None:
        host._mz_normal_state = before
        host._mz_normal_values = before["variables"]
    _status(host, _selection_status(selection))
    refresh_controls(host)


def disable_mode(host) -> None:
    if _busy(host):
        host.mz_mode_var.set(bool(getattr(host, "_mz_protocol", None)))
        return
    host.mz_mode_var.set(False)
    snapshot = getattr(host, "_mz_normal_state", None)
    if snapshot is not None:
        _restore_state(host, snapshot)
        host.mz_mode_var.set(False)
        _refresh_context(host)
    host._mz_normal_state = None
    host._mz_normal_values = None
    _status(host, "Tryb kontrolowany wyłączony. Zwykły trening.")
    host._refresh_training_start_state()
    refresh_controls(host)


def _run_validation(host, protocol_loader, variant, on_success, *, loading=False, configure_context=False):
    if _busy(host):
        return
    host._mz_validation_in_progress = True
    _status(host, "Sprawdzam protokół, dane, wagi i środowisko…")
    refresh_controls(host)
    host.btn_start_train.configure(state="disabled")

    def finish(selection, error):
        host._mz_validation_in_progress = False
        host._mz_validation_thread = None
        refresh_controls(host)
        if error:
            if is_active(host) and getattr(host, "_mz_active_variant", None):
                host.mz_variant_var.set(host._mz_active_variant)
            if loading and not getattr(host, "_mz_normal_values", None):
                host.mz_mode_var.set(False)
            _status(host, "Protokół nie został zaakceptowany: " + error)
            messagebox.showerror("Eksperyment kontrolowany", error)
            host._refresh_training_start_state()
            return
        try:
            validate_gui_context(host, selection.protocol, require_target=not configure_context)
            on_success(selection)
            _status(host, _selection_status(selection))
        except Exception as exc:
            if is_active(host) and getattr(host, "_mz_active_variant", None):
                host.mz_variant_var.set(host._mz_active_variant)
            if loading and not getattr(host, "_mz_normal_values", None):
                host.mz_mode_var.set(False)
            _status(host, "Start zablokowany: " + str(exc))
            messagebox.showerror("Eksperyment kontrolowany", str(exc))
            host._refresh_training_start_state()

    def worker():
        try:
            protocol=protocol_loader()
            chosen=variant if variant in protocol_variants(protocol) else protocol_variants(protocol)[0]
            if configure_context and not protocol.get('training',{}).get('online_augmentation'):
                if protocol.get('schema') not in (SYNTHETIC_PAIR_SCHEMA,'alpr.experiment.mz_ns.v1'):
                    raise ValueError('Nieznany format protokołu.')
                selection = MZExperimentSelection(deepcopy(protocol),chosen,dict(ok=False,historical_read_only=True))
                selection.request  # Validate required shape, without mutating archived files.
            else:
                selection = prepare_mz_experiment(protocol, chosen)
            error = ""
        except Exception as exc:
            selection, error = None, str(exc)
        host._ui(lambda result=selection, detail=error: finish(result, detail))

    thread = threading.Thread(target=worker, name="Z4MZFrozenPreflight", daemon=True)
    host._mz_validation_thread = thread
    try:
        thread.start()
    except Exception as exc:
        finish(None, str(exc))


def load_protocol(host, path=None):
    if _busy(host):
        return
    path = path or filedialog.askopenfilename(parent=host.frame, title="Wczytaj protokół eksperymentu",
        filetypes=[("Protokół JSON", "*.json")])
    if not path:
        if not getattr(host, "_mz_normal_values", None):
            host.mz_mode_var.set(False)
        return
    variant = host.mz_variant_var.get()
    _run_validation(host, lambda:read_mz_experiment_protocol(path), variant,
        lambda selection:_apply_selection(host, selection), loading=True, configure_context=True)


def toggle_mode(host):
    if host.mz_mode_var.get():
        if getattr(host, "_mz_protocol", None):
            frozen = deepcopy(host._mz_protocol)
            _run_validation(host, lambda:frozen, host.mz_variant_var.get(),
                lambda selection:_apply_selection(host, selection), loading=True, configure_context=True)
        else:
            _status(host, 'Wczytaj zapisany protokół albo przygotuj porównanie A/B. Parametry zostaną zastosowane po weryfikacji.')
    else:
        disable_mode(host)
    refresh_controls(host)


def select_variant(host):
    if not is_active(host):
        return
    frozen = deepcopy(host._mz_protocol)
    _run_validation(host, lambda:frozen, host.mz_variant_var.get(), lambda selection:_apply_selection(host, selection), configure_context=True)


def verify_before_start(host, continuation):
    try:
        validate_gui_context(host, host._mz_protocol)
        from ..training.online_augmentation import validate_recipe
        validate_recipe(host._mz_protocol['training'],target=host._get_selected_training_target())
    except ValueError as exc:
        return messagebox.showerror("Eksperyment kontrolowany", str(exc))
    frozen = deepcopy(host._mz_protocol)
    _run_validation(host, lambda:frozen, host.mz_variant_var.get(), continuation)


def create_synthetic_pair(host, *, comparison_kind='original_vs_augmented'):
    if _busy(host):return
    target=host._get_selected_training_target()
    original=filedialog.askdirectory(parent=host.frame,title='Wariant A: oryginały i syntetyki' if comparison_kind=='mixed_vs_synthetic' else 'Wariant A: oryginały, z gotowym podziałem')
    if not original:return
    augmented=filedialog.askdirectory(parent=host.frame,title='Wariant B: tylko syntetyki train' if comparison_kind=='mixed_vs_synthetic' else 'Wariant B: ten sam zbiór i dodatkowe syntetyki train')
    if not augmented:return
    checkpoint=filedialog.askopenfilename(parent=host.frame,title='Wspólne wagi startowe '+('MT' if target=='plate' else 'MZ'),filetypes=[('Checkpoint','*.pt')])
    if not checkpoint:return
    output=filedialog.asksaveasfilename(parent=host.frame,title='Zapisz zamrożony protokół A/B',defaultextension='.json',filetypes=[('Protokół','*.json')])
    if not output:return
    try:
        from ..training.experiment_protocol import source_only_recipe
        mode='optimizer_steps' if host.mz_budget_mode.get()=='Kroki optymalizatora' else 'epochs'
        limit=int(host.mz_budget_limit.get())
        training=source_only_recipe(epochs=limit if mode=='epochs' else max(limit,int(host.epochs_var.get())),
            batch=int(host.batch_var.get()),imgsz=int(host.imgsz_var.get()),lr0=float(host.lr0_var.get()),
            device=host._device_to_ultralytics(host.device_var.get()),step_budget=mode=='optimizer_steps')
        from .z4_fine_tune_protocol import collect_augmentation
        from ..training.online_augmentation import NEUTRAL
        training.update(collect_augmentation(host))
        training['augmentation_policy']='source_only' if training['online_augmentation']['profile']==NEUTRAL else 'explicit_online'
    except Exception as exc:return messagebox.showerror('Nie przygotowano porównania',str(exc),parent=host.frame)
    def prepare():
        protocol=build_synthetic_pair_protocol(original,augmented,checkpoint,training,
            budget=dict(mode=mode,limit=limit),experiment_id=Path(output).stem,
            comparison_kind=comparison_kind,task_target=target)
        Path(output).write_text(__import__('json').dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
        return protocol
    _run_validation(host,prepare,'A',lambda selection:_apply_selection(host,selection),loading=True,configure_context=True)


def build_section(host, parent):
    host.mz_mode_var = tk.BooleanVar(master=host.frame, value=False)
    host.mz_variant_var = tk.StringVar(master=host.frame, value='')
    host.mz_status_var = tk.StringVar(master=host.frame, value='')
    section = ttk.Frame(parent, padding=(8,5))
    section.pack(fill=tk.X, pady=(0, getattr(host, "_train_left_section_gap", 16)))
    host.mz_mode_check = ttk.Checkbutton(section, text="Eksperyment kontrolowany", variable=host.mz_mode_var,
        command=lambda:toggle_mode(host))
    host.mz_mode_check.pack(anchor=tk.W)
    host.mz_details=ttk.Frame(section)
    row = ttk.Frame(host.mz_details)
    row.pack(fill=tk.X, pady=(5, 5))
    host.mz_load_button = ttk.Menubutton(row, text="Protokół eksperymentu")
    menu=tk.Menu(host.mz_load_button,tearoff=False)
    menu.add_command(label='Wczytaj protokół…',command=lambda:load_protocol(host))
    menu.add_command(label='Przygotuj porównanie syntetyków A/B…',command=lambda:create_synthetic_pair(host))
    menu.add_command(label='Porównanie A/B: mieszany i tylko syntetyki…',command=lambda:create_synthetic_pair(host,comparison_kind='mixed_vs_synthetic'))
    menu.configure(postcommand=lambda:menu.entryconfigure(1,state='normal' if host._get_selected_training_target()=='char' else 'disabled'))
    host.mz_load_button.configure(menu=menu)
    host.mz_load_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
    ttk.Label(row, text="Wariant:").pack(side=tk.LEFT, padx=(8, 4))
    host.mz_variant_combo = ttk.Combobox(row, values=(), textvariable=host.mz_variant_var, state="readonly", width=6)
    host.mz_variant_combo.pack(side=tk.LEFT)
    host.mz_variant_combo.bind("<<ComboboxSelected>>", lambda event:select_variant(host))
    budget=ttk.Frame(host.mz_details);budget.pack(fill='x',pady=(0,5))
    ttk.Label(budget,text='Budżet:').pack(side='left')
    host.mz_budget_mode=tk.StringVar(master=host.frame,value='Epoki')
    host.mz_steps_var=tk.IntVar(master=host.frame,value=100)
    host.mz_budget_limit=host.epochs_var
    host.mz_budget_combo=ttk.Combobox(budget,textvariable=host.mz_budget_mode,values=('Epoki','Kroki optymalizatora'),state='readonly',width=22)
    host.mz_budget_combo.pack(side='left',padx=5)
    host.mz_budget_entry=ttk.Entry(budget,textvariable=host.mz_budget_limit,width=7);host.mz_budget_entry.pack(side='left')
    host.mz_budget_mode.trace_add('write',lambda *_:_sync_budget_controls(host))
    summary = ttk.Label(host.mz_details, textvariable=host.mz_status_var, justify=tk.LEFT, wraplength=470)
    summary.pack(fill=tk.X)
    host._register_train_left_wrap_target(summary, padding=24, min_wrap=220)
    return section
