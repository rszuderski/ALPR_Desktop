"""Adapter at the existing trainer's process boundary; no second trainer."""
from __future__ import annotations

import copy
from datetime import datetime
import json
from pathlib import Path
import shutil
import threading
import time

from .client import Stations, client_root
from .common import TERMINAL, atomic_json, digest, file_lock, inside, read_json, sha256
from .contract import build
from .prepare import prepare_dataset


def freeze(trainer, native, *, context=None, transport=True):
    from auto_annotation_tool.config import CONFIG
    run = trainer.current_run
    folder = Path(run.output_dir) / "_ipc" / "compute"
    from . import dynamic_mz
    run_data=run.to_dict();proof=None
    if dynamic_mz.enabled(run_data):
        spec=run_data['training_protocol_requested']['dynamic_mz']
        proof=dynamic_mz.source_proof(native['dataset_path'],CONFIG.WORKSPACE_DIR,spec.get('recipe'),
                                      readout=spec.get('schema') in ('alpr.dynamic_mz_request.v2','alpr.dynamic_mz_request.v3'),
                                      research_series=(spec.get('experiment') or {}).get('purpose')=='research')
    dataset, paths = prepare_dataset(native["dataset_path"], folder / "dataset_metadata",
        target=run.training_target, workspace=CONFIG.WORKSPACE_DIR, transfer=transport,dynamic_source_proof=proof)
    weights = Path(native["model_file"]).resolve()
    model = dict(sha256=sha256(weights), size=weights.stat().st_size, name=weights.name)
    paths[model["sha256"]] = str(weights)
    resume = None
    if native.get("resume_from"):
        checkpoint = Path(native["resume_from"]).resolve()
        resume = dict(sha256=sha256(checkpoint), size=checkpoint.stat().st_size, name=checkpoint.name)
        paths[resume["sha256"]] = str(checkpoint)
    context = dict(context or {})
    context.setdefault("dataset_id", (run.training_dataset_input_snapshot or run.training_dataset_snapshot or {}).get("dataset_id", ""))
    context.setdefault("model_sha256", model["sha256"])
    dynamic=dynamic_mz.freeze(run_data,native,dataset,proof,paths) if proof else None
    contract = build(run_data, native, dataset, model, context=context, resume=resume, transport=transport,dynamic_mz=dynamic)
    atomic_json(folder / "contract.json", contract)
    atomic_json(folder / "local_resources.json", paths)
    return contract, paths


def publish_history(history_dir, run):
    """Merge this one run, never replace unrelated current/history entries."""
    from auto_annotation_tool.training.training_history import TrainingHistory, TrainingRun
    history_dir = Path(history_dir)
    with file_lock(history_dir / ".compute-history.lock"):
        history = TrainingHistory(history_dir, reconcile_on_load=False)
        old = history.get_run(run["id"])
        if old and (old.execution or {}).get("job_id") not in (None, run.get("execution", {}).get("job_id")):
            raise ValueError("Identyfikator historii jest przypisany do innego zadania.")
        history.runs[run["id"]] = TrainingRun.from_dict(run)
        history._save()
        persisted = read_json(history.history_file, {}).get("runs", {}).get(run["id"], {})
        if persisted.get("execution") != run.get("execution") or persisted.get("status") != run.get("status"):
            raise OSError("Nie potwierdzono trwałego zapisu odebranych wyników do historii.")
    return history


def register_project(run):
    """Native artifact registry, frozen project/iteration, no gate/model promotion."""
    context = (run.get("execution") or {}).get("context") or {}
    project = context.get("project_name")
    if not project:
        return
    from auto_annotation_tool.campaign_manager import CAMPAIGN
    from auto_annotation_tool.registry.az_registry import project_id_from_folder_name
    # Validate the original project's identity rather than using the active GUI.
    root = Path(CAMPAIGN.get_project_root_dir(project)).resolve()
    if str(root) != context.get("project_root"):
        raise ValueError("Zmieniono położenie projektu. Wyniki pozostają odebrane; sprawdź przypisanie projektu przed rejestracją.")
    actual_id = project_id_from_folder_name(root.name)
    if context.get("project_id") and actual_id != context["project_id"]:
        raise ValueError("Tożsamość projektu zmieniła się. Wyniki nie zostały przypisane do innego projektu.")
    iteration = int(context["iteration"])
    payload = dict(run_id=run["id"], target=run["training_target"], status=run["status"],
        iteration=iteration, trained_iteration=iteration, dataset_path=run["dataset_path"],
        dataset_id=context.get("dataset_id", ""), output_dir=run["output_dir"],
        best_weights=run.get("best_weights", ""), last_weights=run.get("last_weights", ""),
        current_epoch=run.get("current_epoch", 0), epochs=run["epochs"],
        execution=run["execution"], created_at=run.get("created_at", ""),
        updated_at=datetime.now().isoformat(timespec="seconds"))
    # The current candidate pointer remains unchanged when a newer run exists.
    old = CAMPAIGN.get_iteration_state(iteration_num=iteration, project_name=project)
    updates = {"compute_training_runs": {run["id"]: payload}}
    previous = old.get("step4_training", {})
    previous_created = previous.get("created_at")
    if previous and not previous_created:
        previous_run = read_json(Path(run["output_dir"]).parent / "training_history.json", {}).get("runs", {}).get(previous.get("run_id"), {})
        previous_created = previous_run.get("created_at")
    def created_time(value):
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError, OverflowError):
            return None
    before = created_time(previous_created); current = created_time(payload["created_at"])
    newer_submission = before is not None and current is not None and current > before
    if not previous or previous.get("run_id") == run["id"] or newer_submission:
        updates["step4_training"] = payload
    CAMPAIGN.upsert_iteration_state(iteration_num=iteration, updates=updates, project_name=project)
    CAMPAIGN.upsert_iteration_artifact_bundle(iteration_num=iteration, updates=updates, project_name=project)


def publish_model(history, result, folder):
    """Use exactly the existing trainer's publication and metadata routine."""
    if result["status"] != "completed":
        return None
    import yaml
    from auto_annotation_tool.config import CONFIG
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    from auto_annotation_tool.campaign_manager import CAMPAIGN
    from auto_annotation_tool.registry.az_registry import project_id_from_folder_name
    context = result["execution"].get("context", {})
    if context.get("project_name"):
        project = Path(CAMPAIGN.get_project_root_dir(context["project_name"])).resolve()
        if str(project) != context["project_root"] or project_id_from_folder_name(project.name) != context["project_id"]:
            raise ValueError("Nie potwierdzono pierwotnego projektu. Model pozostaje w odebranym katalogu treningu.")
        models_dir = project / "6_models"
    else:
        models_dir = Path(context.get("models_dir") or CONFIG.DIR_6_MODELS)
    run = history.get_run(result["id"])
    target = models_dir / "trained" / ("plates" if run.training_target == "plate" else "chars") / f"{run.training_target}_{run.id}_map{int(float(run.best_map50)*100):02d}.pt"
    if target.is_file() and sha256(target) != sha256(run.best_weights):
        raise ValueError("Model o tej nazwie już istnieje i ma inną zawartość. Nie został nadpisany.")
    configuration = yaml.safe_load((Path(folder) / "dataset/data.yaml").read_text("utf-8-sig"))
    trainer = YOLOPoseTrainer(history)
    path = trainer.register_completed_model(run, models_dir=models_dir, dataset_config=configuration)
    if sha256(path) != sha256(run.best_weights):
        raise ValueError("Nie potwierdzono integralności modelu w natywnym katalogu modeli.")
    return dict(path=str(path), sha256=sha256(path))


def receive(client, contract, local_run, history_dir, receipt_root, *, register=register_project):
    folder = Path(receipt_root) / contract["job_id"]
    manifest = client.download(contract, folder)
    native_history = read_json(folder / "history/training_history.json", {}).get("runs", {})
    remote = native_history.get(local_run["id"])
    if not remote:
        # A pre-runtime failure still has logs, but never a fabricated model.
        remote = dict(local_run, status="failed", error_message="Proces nie utworzył wpisu treningu. Sprawdź odebrany stdout.log.")
    result = copy.deepcopy(remote)
    local_output = Path(local_run["output_dir"]).resolve()
    remote_output = str(remote.get("output_dir", ""))
    for row in manifest["files"]:
        if row["path"].startswith("run/"):
            source = inside(folder, row["path"])
            dest = inside(local_output, row["path"][4:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            previous=(contract.get('dynamic_mz') or {}).get('previous_outputs',{}).get(row['path'][4:])
            current=sha256(dest) if dest.exists() else None
            if current is not None and current != row["sha256"] and current!=previous:
                # Never replace an unrelated locally modified result.
                raise ValueError("Lokalny plik wynikowy już istnieje i ma inną zawartość: " + str(dest))
            if current!=row['sha256']:
                shutil.copyfile(source, dest)
            if sha256(dest) != row["sha256"]:
                raise ValueError("Błąd integralności przy zapisie wyników.")
    if contract.get('dynamic_mz') and (local_output/'dynamic_mz/frozen.json').is_file():
        from auto_annotation_tool.training.dynamic_mz_data import materialize_views
        materialize_views(local_output/'dynamic_mz')
    elif contract.get('dynamic_mz') and (local_output/'mz_series.json').is_file():
        from .dynamic_mz import relocate_series
        relocate_series(local_output,local_run['dataset_path'],local_run['base_model'])
    for key in ("best_weights", "last_weights", "report_html", "plots_dir", "resource_report"):
        value = result.get(key, "")
        if value:
            normalized = str(value).replace("\\", "/")
            prefix = remote_output.replace("\\", "/").rstrip("/") + "/"
            if not normalized.startswith(prefix):
                raise ValueError("Wynik wskazuje plik spoza katalogu treningu: " + key)
            result[key] = str(inside(local_output, normalized[len(prefix):]))
    for key in ("dataset_path", "base_model", "parent_model_path", "parent_dataset_path", "output_dir"):
        result[key] = local_run.get(key, "")
    result["execution"] = dict(local_run["execution"], received=False, result_manifest_sha256=digest(manifest))
    if manifest["status"] != "completed" and result.get("status") not in ("failed", "cancelled", "paused"):
        result["status"] = "failed"
        result["error_message"] = manifest.get("error") or "Worker nie potwierdził poprawnego zakończenia procesu. Zachowano odebrane pliki; checkpoint wymaga natywnej weryfikacji przed wznowieniem."
        result["best_weights"] = ""
    result["execution"]["worker_status"] = manifest["status"]
    atomic_json(local_output / "worker_result_manifest.json", manifest)
    atomic_json(local_output / "worker_contract.json", contract)
    history = publish_history(history_dir, result)
    model = publish_model(history, result, folder)
    if model:
        result["execution"]["registered_model"] = model
    result["execution"]["received"] = True
    history = publish_history(history_dir, result)
    register(result)
    client.request("POST", f"/v1/jobs/{contract['job_id']}/received", {})
    return history, result


class RemoteExecution:
    def __init__(self, node_id, *, stations_root=None, context=None, preflight=None, registry_dispatch=None):
        self.stations = Stations(stations_root)
        self.node_id = node_id
        self.context = context or {}
        self.preflight_callback = preflight
        self.registry_dispatch = registry_dispatch
        self.detached = threading.Event()
        self.cancelled = threading.Event()
        self.client = self.stations.client(node_id)
        self.contract = None
        self.offset = 0
        self.log_offset = 0

    def submit(self, trainer, native, *, progress=None):
        self.trainer = trainer
        self.contract, paths = freeze(trainer, native, context=self.context)
        if self.contract.get('dynamic_mz'):
            from .dynamic_mz import validate_capability
            validate_capability(self.contract,self.client.request('GET','/v1/capabilities'))
        self.context = self.contract["context"]
        self.local_run = trainer.current_run.to_dict()
        execution = dict(mode="remote", schema="alpr.execution.v1", job_id=self.contract["job_id"],
            node_id=self.node_id, node_name=self.client.node["name"], context=self.context,
            contract_sha256=self.contract["contract_sha256"], received=False)
        self.local_run["execution"] = execution
        trainer.current_run.execution = execution
        trainer.history.update_run(trainer.current_run.id, execution=execution)
        report = self.client.preflight(self.contract)
        if self.preflight_callback:
            self.preflight_callback(report, self.client.node)
        def transfer(sent, total):
            if progress:
                progress("Przesyłam brakujące zasoby", 96.0, f"{sent/1024**2:.1f} / {total/1024**2:.1f} MiB")
        transfer_result = self.client.upload(self.contract, paths, progress=transfer, cancelled=self.cancelled.is_set)
        self.record = dict(contract=self.contract, run=self.local_run, history_dir=str(trainer.history.history_dir),
            node_id=self.node_id, offset=0, log_offset=0, received=False, transfer=transfer_result, state="submitting")
        self.record_path = self.stations.root / "jobs" / (self.contract["job_id"] + ".json")
        # Journal BEFORE sending: timeout/restart can safely retry the same ID.
        atomic_json(self.record_path, self.record)
        try:
            state = self.client.request("POST", "/v1/jobs", self.contract, timeout=600)
            self.record["state"] = state["status"]
        except (OSError, TimeoutError) as exc:
            # Unknown receipt is not a failed/duplicate job. Same-ID retry is safe.
            self.record["connection_error"] = str(exc)
        atomic_json(self.record_path, self.record)
        try:
            self.register(self.local_run)
        except Exception as exc:
            # The worker may already be running. A local registry problem must
            # never be reported as a failed remote START or cause a duplicate.
            self.record["registration_error"] = str(exc)
            atomic_json(self.record_path, self.record)
        self.start_monitor()

    def reconnect(self, trainer, record_path):
        from auto_annotation_tool.training.training_history import TrainingRun, TrainingHistory
        self.record_path = Path(record_path)
        self.record = read_json(self.record_path)
        self.contract = self.record["contract"]; self.local_run = self.record["run"]
        self.offset = self.record.get("offset", 0); self.log_offset = self.record.get("log_offset", 0)
        self.trainer = trainer
        trainer.history = TrainingHistory(Path(self.record["history_dir"]), reconcile_on_load=False)
        trainer.current_run = trainer.history.get_run(self.local_run["id"]) or TrainingRun.from_dict(self.local_run)
        trainer._remote_execution = self; trainer.is_training = True
        if self.record.get("state") == "submitting":
            self.client.request("POST", "/v1/jobs", self.contract, timeout=600)
        self.start_monitor()

    def start_monitor(self):
        self.thread = threading.Thread(target=self.monitor, name="ALPRRemoteTraining", daemon=True)
        self.thread.start()

    def register(self, run):
        if self.registry_dispatch:
            self.registry_dispatch(lambda: register_project(run))
        else:
            register_project(run)

    def notify(self, message):
        callback = getattr(self.trainer, "on_remote_status", None)
        if callback:
            callback(message)
        elif self.trainer.on_progress:
            run = self.trainer.current_run
            measured = 100.0 * int(getattr(run, "current_epoch", 0) or 0) / max(1, int(run.epochs))
            self.trainer.on_progress(measured, message)

    def monitor(self):
        last_error = None
        last_state = None
        while not self.detached.wait(2):
            try:
                jid = self.contract["job_id"]
                if self.record.get("state") == "submitting":
                    state = self.client.request("POST", "/v1/jobs", self.contract, timeout=600)
                    self.record["state"] = state["status"]
                state = self.client.request("GET", f"/v1/jobs/{jid}")
                payload = self.client.request("GET", f"/v1/jobs/{jid}/events?offset={self.offset}")
                for event in payload["events"]:
                    # Completion is emitted only after all artifacts are verified
                    # and registered; worker-local paths are not host paths.
                    if event.get("type") not in ("training_end", "resource_report"):
                        self.trainer._emit_worker_event(event)
                self.offset = payload["offset"]
                logs = self.client.request("GET", f"/v1/jobs/{jid}/log?offset={self.log_offset}")
                self.log_offset = logs["offset"]
                if logs["text"] and getattr(self.trainer, "on_remote_log", None):
                    self.trainer.on_remote_log(logs["text"])
                self.record.update(offset=self.offset, log_offset=self.log_offset, state=state["status"], error=state.get("error", ""))
                atomic_json(self.record_path, self.record)
                last_error = None
                if state["status"] in TERMINAL:
                    if state["status"] == "cancelled" and not state.get("started"):
                        result = dict(self.local_run, status="cancelled", finished_at=datetime.now().isoformat())
                        history = publish_history(self.record["history_dir"], result)
                    else:
                        history, result = receive(self.client, self.contract, self.local_run, self.record["history_dir"], self.stations.root / "receipts", register=self.register)
                    self.record.update(received=True, state=state["status"]); atomic_json(self.record_path, self.record)
                    self.trainer.history = history; self.trainer.current_run = history.get_run(result["id"])
                    self.trainer.is_training = False
                    if self.trainer.on_training_end:
                        self.trainer.on_training_end(result["status"] == "completed", "Wyniki odebrane i zweryfikowane." if result["status"] == "completed" else result.get("error_message") or "Zatrzymano")
                    return
                if last_state != state["status"]:
                    self.notify(state.get("waiting_reason") or {"queued": "Zadanie oczekuje w kolejce Workera.", "starting": "Worker przygotowuje proces treningowy."}.get(state["status"], "Trening na stanowisku " + self.client.node["name"]))
                    last_state = state["status"]
            except Exception as exc:
                message = str(exc)
                if message != last_error:
                    self.record.update(connection_error=message); atomic_json(self.record_path, self.record)
                    self.notify("Nie potwierdzono aktualnego stanu Workera. Wyniki i zadanie pozostają zachowane; ponawiam połączenie. " + message)
                    last_error = message
                if self.detached.wait(5):
                    break

    def control(self, *, pause=False):
        self.cancelled.set()
        if self.contract and getattr(self, "record", None):
            # Never block the Tk handler on network IO.
            def send():
                try:
                    self.client.request("POST", f"/v1/jobs/{self.contract['job_id']}/cancel", dict(pause=pause))
                except Exception as exc:
                    self.notify("Nie potwierdzono zatrzymania na Workerze: " + str(exc))
            threading.Thread(target=send, name="ALPRRemoteStop", daemon=True).start()

    def detach(self):
        self.detached.set()  # closing a client never sends STOP to the worker

