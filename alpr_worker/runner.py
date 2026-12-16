"""Owned child: configure a private workspace, then invoke the native runtime."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time
import traceback

from .common import atomic_json, read_json, sha256


def main(path):
    directory = Path(path).resolve()
    import psutil
    atomic_json(directory / "process.json", dict(pid=os.getpid(), created=psutil.Process().create_time()))
    # No access to the daemon machine's project database or global preferences.
    os.environ["ALPR_WORKSPACE_DIR"] = str(directory / "workspace")
    os.environ["ALPR_DATA_DIR"] = str(directory / "settings")
    os.environ["YOLO_CONFIG_DIR"] = str(directory / "settings" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(directory / "settings" / "matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["TORCH_HOME"] = str(directory / "settings" / "torch")
    os.environ["TEMP"] = os.environ["TMP"] = str(directory / "tmp")
    for key in ("ALPR_WORKSPACE_DIR", "ALPR_DATA_DIR", "YOLO_CONFIG_DIR", "MPLCONFIGDIR", "TORCH_HOME", "TEMP"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    # Ultralytics checks writability before creating its nested directory and
    # otherwise falls back to the process cwd. Both paths must already exist.
    (Path(os.environ["YOLO_CONFIG_DIR"]) / "Ultralytics").mkdir(exist_ok=True)
    os.chdir(directory)
    try:
        from .contract import validate
        from .common import runtime_signature
        contract = read_json(directory / "contract.json")
        validate(contract)
        if runtime_signature() != contract["requirements"]["runtime"]:
            raise ValueError("Kod Workera zmienił się po wysłaniu zadania. Trening nie został uruchomiony.")
        native = read_json(directory / "native.json")
        if contract.get('dynamic_mz'):
            from .dynamic_mz import validate_capability,validate_proof
            from .capabilities import software
            validate_capability(contract,software())
            validate_proof(contract['dynamic_mz']['source_proof'],contract['dataset'])
            if native.get('dynamic_mz_source_proof')!=contract['dynamic_mz']['source_proof']:
                raise ValueError('Zmieniono dowód danych PZ1 w zadaniu wykonawczym.')
            if native.get('resume_from'):
                from .dynamic_mz import relocate_series
                relocate_series(Path(native['history_dir'])/native['run_id'],native['dataset_path'],native['model_file'])
        from auto_annotation_tool.training.training_history import TrainingHistory, TrainingRun
        from auto_annotation_tool.training.trainer import YOLOPoseTrainer
        history = TrainingHistory(Path(native["history_dir"]), reconcile_on_load=False)
        run = TrainingRun.from_dict(read_json(directory / "run.json"))
        history.runs[run.id] = run
        history._save()
        trainer = YOLOPoseTrainer(history)
        from auto_annotation_tool.training.online_augmentation import validate_recipe
        validate_recipe(run.training_protocol_requested, target=run.training_target)
        ok, message, _ = trainer.validate_dataset(Path(native["dataset_path"]),source_proof=native.get('dynamic_mz_source_proof'))
        if not ok:
            raise ValueError(message)
        # Native validation is necessary but does not replace the transferred
        # exact content/lineage manifest checked before this process is spawned.
        if sha256(native["model_file"]) != contract["model"]["sha256"]:
            raise ValueError("Wagi startowe zmieniły się po kontroli.")
        from auto_annotation_tool.validators import validate_model_file
        valid, message, metadata = validate_model_file(Path(native["model_file"]), write_sidecar=False)
        expected = "pose" if contract["kind"] == "train_pose" else "detect"
        if not valid or (metadata.get("task") or metadata.get("type")) != expected:
            raise ValueError("Natywna kontrola wag startowych: " + str(message))
        from auto_annotation_tool.training.training_worker import run_job
        exit_code = run_job(directory / "native.json")
        final = read_json(Path(native["history_dir"]) / "training_history.json", {}).get("runs", {}).get(run.id, {})
        # run_job's process return code alone is not evidence of successful training.
        atomic_json(directory / "exit.json", dict(exit_code=exit_code, status=final.get("status", "failed"), finished=time.time(), error=final.get("error_message", "")))
        return exit_code
    except BaseException as exc:
        traceback.print_exc()
        atomic_json(directory / "exit.json", dict(exit_code=1, status="failed", finished=time.time(), error=str(exc)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
