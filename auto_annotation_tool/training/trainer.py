#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trener modeli YOLO Pose.
"""

import gc
import csv
import json
import hashlib
import math
import os
import re
import subprocess
from alpr_runtime import python_module_command
import sys
import threading
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable, Dict, Tuple

from ..config import (
    CONFIG,
    logger,
    YOLO_AVAILABLE,
    AVAILABLE_POSE_MODELS,
    AVAILABLE_DETECT_MODELS,
    get_torch_module,
    get_yolo_class,
    is_cuda_available,
)
from ..utils import cleanup_gpu_memory, safe_load_yaml
from ..validators import (
    validate_model_file,
    read_model_metadata_sidecar,
    write_model_metadata_sidecar,
)
from .dataset_augmentation import ensure_yolo_dataset_yaml_points_to_root
from .model_provenance import (
    build_checkpoint_training_snapshot,
    build_output_checkpoint_training_snapshot,
    build_training_dataset_snapshot,
    normalize_epoch_index_to_completed_epoch,
    training_dataset_snapshots_match,
)
from .training_history import TrainingHistory, TrainingRun, TrainingStatus
from .training_report import TrainingReportGenerator
from .resource_monitor import format_resource_sample_line, sample_system_memory
from .experiment_protocol import (
    CONTROLLED_TRAIN_FIELDS, protocol_differences, training_protocol_snapshot, validate_requested_protocol,
)

YOLO = None


_ULTRALYTICS_SAVE_MODEL_PATCHED = False


def _patch_ultralytics_save_model_closed_file_bug():
    global _ULTRALYTICS_SAVE_MODEL_PATCHED
    if _ULTRALYTICS_SAVE_MODEL_PATCHED or not YOLO_AVAILABLE:
        return

    try:
        from ultralytics.engine.trainer import BaseTrainer
    except Exception:
        return

    original = getattr(BaseTrainer, "save_model", None)
    if not callable(original):
        return
    if getattr(original, "_aat_closed_file_patch", False):
        _ULTRALYTICS_SAVE_MODEL_PATCHED = True
        return

    original_globals = getattr(original, "__globals__", {}) or {}
    torch_mod = original_globals.get("torch")
    deepcopy_fn = original_globals.get("deepcopy")
    unwrap_model_fn = original_globals.get("unwrap_model")
    convert_opt_state = original_globals.get("convert_optimizer_state_dict_to_fp16")
    datetime_mod = original_globals.get("datetime")
    ultralytics_version = original_globals.get("__version__", "")
    git_meta = original_globals.get("GIT")
    if not all([torch_mod, deepcopy_fn, unwrap_model_fn, convert_opt_state, datetime_mod]):
        return

    def _safe_torch_save_to_path(payload: dict, path_obj: Path):
        tmp_path = path_obj.with_suffix(path_obj.suffix + ".tmp")
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        torch_mod.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(path_obj))

    def _fallback_save_model(self):
        ckpt = {
            "epoch": self.epoch,
            "best_fitness": self.best_fitness,
            "model": None,
            "ema": deepcopy_fn(unwrap_model_fn(self.ema.ema)).half(),
            "updates": self.ema.updates,
            "optimizer": convert_opt_state(deepcopy_fn(self.optimizer.state_dict())),
            "scaler": self.scaler.state_dict(),
            "train_args": vars(self.args),
            "train_metrics": {**getattr(self, "metrics", {}), **{"fitness": self.fitness}},
            "train_results": self.read_results_csv(),
            "date": datetime_mod.now().isoformat(),
            "version": ultralytics_version,
            "git": {
                "root": str(getattr(git_meta, "root", "")),
                "branch": str(getattr(git_meta, "branch", "")),
                "commit": str(getattr(git_meta, "commit", "")),
                "origin": str(getattr(git_meta, "origin", "")),
            },
            "license": "AGPL-3.0 (https://ultralytics.com/license)",
            "docs": "https://docs.ultralytics.com",
        }

        self.wdir.mkdir(parents=True, exist_ok=True)
        _safe_torch_save_to_path(ckpt, Path(self.last))
        if self.best_fitness == self.fitness:
            _safe_torch_save_to_path(ckpt, Path(self.best))
        if (self.save_period > 0) and (self.epoch % self.save_period == 0):
            _safe_torch_save_to_path(ckpt, Path(self.wdir) / f"epoch{self.epoch}.pt")

    def patched_save_model(self):
        try:
            return original(self)
        except ValueError as e:
            if "closed file" not in str(e or "").lower():
                raise
            logger.warning(
                "Ultralytics save_model() wywalił się na 'closed file'. "
                "Uruchamiam bezpieczny fallback zapisu checkpointu bez BytesIO."
            )
            return _fallback_save_model(self)

    setattr(patched_save_model, "_aat_closed_file_patch", True)
    BaseTrainer.save_model = patched_save_model
    _ULTRALYTICS_SAVE_MODEL_PATCHED = True


class YOLOPoseTrainer:
    """
    Trener modeli YOLO Pose.
    """

    def __init__(self, history: TrainingHistory = None):
        self.history = history or TrainingHistory()
        self.current_run: Optional[TrainingRun] = None
        self.model: Optional["YOLO"] = None

        self.is_training = False
        self.should_pause = False
        self.should_stop = False

        self.on_epoch_end: Optional[Callable[[int, Dict], None]] = None
        self.on_batch_progress: Optional[Callable[[int, int, int, float], None]] = None
        self.on_training_end: Optional[Callable[[bool, str], None]] = None
        self.on_progress: Optional[Callable[[float, str], None]] = None
        self.on_resource_sample: Optional[Callable[[Dict], None]] = None
        self.on_resource_report: Optional[Callable[[Dict], None]] = None
        self._training_batch_state: Optional[Dict] = None
        self._worker_process: Optional[subprocess.Popen] = None
        self._worker_monitor_thread: Optional[threading.Thread] = None
        self._worker_stdout_handle = None
        self._ipc_dir: Optional[Path] = None
        self._event_file_path: Optional[Path] = None
        self._control_file_path: Optional[Path] = None
        self._job_file_path: Optional[Path] = None
        self._stdout_log_path: Optional[Path] = None
        self._last_event_offset: int = 0
        self._worker_end_event_seen: bool = False

    def _apply_ultralytics_runtime_safety_overrides(self, *, device, is_pose: bool) -> None:
        """Ogranicza znane źródła niestabilności w workerze treningowym."""
        try:
            from ultralytics import SETTINGS as ULTRALYTICS_SETTINGS

            try:
                if bool(ULTRALYTICS_SETTINGS.get("sync", True)):
                    ULTRALYTICS_SETTINGS.update({"sync": False})
                    logger.info("Wyłączono sync/telemetrię Ultralytics w workerze treningowym.")
            except Exception:
                pass
        except Exception:
            ULTRALYTICS_SETTINGS = None

        try:
            from ultralytics.utils.events import events as ultralytics_events

            ultralytics_events.enabled = False
        except Exception:
            pass

        if str(device).strip().lower() != "cpu":
            return

        try:
            torch = get_torch_module()
            if torch is not None:
                try:
                    torch.backends.mkldnn.enabled = False
                    logger.info("CPU training: wyłączono MKLDNN dla stabilności.")
                except Exception:
                    pass

                try:
                    torch.set_num_threads(1)
                except Exception:
                    pass
                try:
                    torch.set_num_interop_threads(1)
                except Exception:
                    pass
                logger.info("CPU training: ograniczono wątki PyTorch do 1/1.")
        except Exception as e:
            logger.debug(f"Nie udało się zastosować CPU safety overrides: {e}")

    def _reset_runtime_state(self):
        """Czyści stan modelu i pamięć CUDA przed kolejną próbą treningu."""
        try:
            model_ref = getattr(self, "model", None)
            self.model = None
            if model_ref is not None:
                try:
                    trainer_ref = getattr(model_ref, "trainer", None)
                    if trainer_ref is not None:
                        setattr(trainer_ref, "stop", True)
                except Exception:
                    pass
                del model_ref
        except Exception:
            self.model = None

        gc.collect()
        cleanup_gpu_memory()

    def _resolve_runtime_epoch(self, trainer=None, *, include_running_epoch: bool = False) -> int:
        run = getattr(self, "current_run", None)
        fallback_epoch = 0
        if run is not None:
            try:
                history_run = self.history.get_run(run.id)
            except Exception:
                history_run = None
            try:
                fallback_epoch = int(getattr(history_run, "current_epoch", 0) or getattr(run, "current_epoch", 0) or 0)
            except Exception:
                fallback_epoch = 0

        batch_state = getattr(self, "_training_batch_state", None)
        if isinstance(batch_state, dict):
            try:
                fallback_epoch = max(fallback_epoch, int(batch_state.get("completed_epoch", 0) or 0))
            except Exception:
                pass

            if include_running_epoch:
                try:
                    running_epoch = int(batch_state.get("epoch", -1) or -1)
                    current_batch = int(batch_state.get("batch", 0) or 0)
                    total_batches = int(batch_state.get("total_batches", 0) or 0)
                except Exception:
                    running_epoch = -1
                    current_batch = 0
                    total_batches = 0
                if running_epoch >= 0 and total_batches > 0 and current_batch >= total_batches:
                    return max(fallback_epoch, running_epoch + 1)

        if not include_running_epoch:
            return max(0, fallback_epoch)

        trainer_ref = trainer
        if trainer_ref is None:
            try:
                trainer_ref = getattr(self.model, "trainer", None)
            except Exception:
                trainer_ref = None

        if trainer_ref is not None:
            try:
                trainer_epoch = int(getattr(trainer_ref, "epoch", -1))
            except Exception:
                trainer_epoch = -1
            if trainer_epoch >= 0:
                return max(fallback_epoch, trainer_epoch + 1)

        return max(0, fallback_epoch)

    def _is_runtime_epoch_complete(self) -> bool:
        batch_state = getattr(self, "_training_batch_state", None)
        if not isinstance(batch_state, dict):
            return False
        try:
            running_epoch = int(batch_state.get("epoch", -1) or -1)
            current_batch = int(batch_state.get("batch", 0) or 0)
            total_batches = int(batch_state.get("total_batches", 0) or 0)
        except Exception:
            return False
        return bool(running_epoch >= 0 and total_batches > 0 and current_batch >= total_batches)

    def _format_runtime_epoch_state(self) -> str:
        batch_state = getattr(self, "_training_batch_state", None)
        if not isinstance(batch_state, dict):
            return ""
        try:
            completed_epoch = int(batch_state.get("completed_epoch", 0) or 0)
            running_epoch = int(batch_state.get("epoch", -1) or -1)
            current_batch = int(batch_state.get("batch", 0) or 0)
            total_batches = int(batch_state.get("total_batches", 0) or 0)
        except Exception:
            return ""
        if running_epoch < 0 or total_batches <= 0:
            return f"Ukończone epoki: {completed_epoch}."
        return (
            f"Ukończone epoki: {completed_epoch}. "
            f"Przerwano w epoce {running_epoch + 1}, batch {current_batch}/{total_batches}; "
            "ta epoka nie została zaliczona jako ukończona."
        )

    def _resolve_completed_epoch_from_checkpoint(self, checkpoint_path: str | Path) -> Optional[int]:
        path = Path(str(checkpoint_path or "").strip())
        if not path.exists():
            return None
        torch = get_torch_module()
        if torch is None:
            return None
        checkpoint = None
        try:
            try:
                checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            except TypeError:
                checkpoint = torch.load(str(path), map_location="cpu")
            if not isinstance(checkpoint, dict):
                return None
            raw_epoch = checkpoint.get("epoch")
            if raw_epoch is None:
                return None
            return normalize_epoch_index_to_completed_epoch(raw_epoch)
        except Exception as e:
            logger.debug(f"Nie udało się odczytać epoki z checkpointu {path}: {e}")
            return None
        finally:
            try:
                del checkpoint
            except Exception:
                pass
            gc.collect()

    @staticmethod
    def _metric_rows_completed_epoch(rows) -> Optional[int]:
        if not isinstance(rows, list) or not rows:
            return None
        parsed_epochs = []
        for index, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                continue
            raw_epoch = row.get("epoch")
            if raw_epoch is None:
                raw_epoch = row.get("Epoch")
            try:
                parsed = int(float(str(raw_epoch).strip()))
            except Exception:
                parsed = index
            parsed_epochs.append(max(0, parsed))
        if not parsed_epochs:
            return None
        if min(parsed_epochs) == 0:
            return max(parsed_epochs) + 1
        return max(parsed_epochs)

    def _resolve_finished_run_completed_epoch(self, run: TrainingRun, *, last_checkpoint: Path | None = None) -> int:
        candidates: list[int] = []
        runtime_epoch = self._resolve_runtime_epoch()
        if runtime_epoch > 0:
            candidates.append(runtime_epoch)

        metrics_epoch = self._metric_rows_completed_epoch(getattr(run, "metrics_history", None) or [])
        if metrics_epoch is not None:
            candidates.append(metrics_epoch)

        # Reading a YOLO checkpoint with torch.load can temporarily consume
        # hundreds of MiB. During normal finalization runtime/metrics already
        # provide the completed epoch count, so use the checkpoint only as a
        # true fallback.
        checkpoint_epoch = (
            self._resolve_completed_epoch_from_checkpoint(last_checkpoint)
            if last_checkpoint and not candidates
            else None
        )
        if checkpoint_epoch is not None:
            candidates.append(checkpoint_epoch)

        return max((max(0, int(value)) for value in candidates), default=0)

    def _is_official_pretrained_base(self, base_model: str, model_file: str) -> bool:
        raw_base = str(base_model or "").strip()
        file_name = Path(str(model_file or raw_base or "")).name.lower()
        catalog_files = {
            str(info.get("file") or "").strip().lower()
            for catalog in (AVAILABLE_POSE_MODELS, AVAILABLE_DETECT_MODELS)
            for info in catalog.values()
            if isinstance(info, dict)
        }
        catalog_keys = {
            str(key or "").strip().lower()
            for catalog in (AVAILABLE_POSE_MODELS, AVAILABLE_DETECT_MODELS)
            for key in catalog.keys()
        }
        if raw_base.lower() in catalog_keys or file_name in catalog_files:
            return True
        return bool(re.match(r"^yolo(v?\d+|\d+)[a-z0-9_-]*(?:-pose)?(?:\.pt)?$", file_name))

    def _materialize_official_pretrained_checkpoint(
        self,
        base_model: str,
        model_file: str,
        *,
        training_target: str = "",
    ) -> str:
        if not self._is_official_pretrained_base(base_model, model_file):
            return str(model_file)

        file_name = Path(str(model_file or base_model or "")).name
        if not file_name.lower().endswith(".pt"):
            file_name = f"{file_name}.pt"

        direct = Path(str(model_file or ""))
        if direct.exists() and direct.is_file():
            return str(direct)

        target = CONFIG.normalize_task_target(training_target or "")
        if not target:
            target = "plate" if "-pose" in file_name.lower() else "char"
        target_path = Path(CONFIG.get_base_models_dir(target)) / file_name
        if target_path.exists() and target_path.is_file():
            return str(target_path)

        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            from ultralytics.utils.downloads import attempt_download_asset  # type: ignore

            downloaded = Path(attempt_download_asset(str(target_path)))
            if downloaded.exists() and downloaded.is_file():
                return str(downloaded)
        except Exception as exc:
            raise RuntimeError(
                f"Nie można przygotować oficjalnego checkpointu pretrained {file_name}: {exc}"
            ) from exc

        if target_path.exists() and target_path.is_file():
            return str(target_path)
        raise RuntimeError(f"Nie można przygotować oficjalnego checkpointu pretrained {file_name}.")

    def _validate_resume_dataset_contract(
        self,
        run: TrainingRun,
        dataset_path: str,
        *,
        training_target: str = "",
        require_snapshot: bool = False,
    ) -> bool:
        if ((run.training_protocol_requested or {}).get('dynamic_mz') or {}).get('policy',{}).get('enabled'):
            from .dynamic_mz_data import active_revision
            # Dynamic resume uses this run's frozen TRAIN0/VAL and committed
            # revisions, also after rebasing a Worker execution subset.
            active_revision(Path(run.output_dir)/'dynamic_mz')
            return True
        stored_snapshot = getattr(run, "training_dataset_snapshot", None) or {}
        if not stored_snapshot:
            message = (
                "Run nie ma zamrożonego snapshotu datasetu. "
                "Nie można formalnie potwierdzić, że resume dotyczy tego samego zbioru."
            )
            if require_snapshot:
                logger.error(message)
                return False
            logger.warning(message + " Dopuszczam legacy resume, provenance pozostanie częściowe.")
            return True

        try:
            current_snapshot = build_training_dataset_snapshot(dataset_path, target=training_target)
        except Exception as exc:
            logger.error(f"Nie można wznowić treningu: nie udało się zbudować aktualnego snapshotu datasetu: {exc}")
            return False

        matches, reason = training_dataset_snapshots_match(stored_snapshot, current_snapshot)
        if matches:
            logger.info(f"Resume dataset guard: {reason}")
            return True

        logger.error(
            "Nie można wznowić tego przebiegu treningowego.\n\n"
            "Zbiór danych różni się od zbioru użytego przed przerwaniem treningu.\n"
            "Wznowienie zmieniłoby warunki tego samego przebiegu.\n\n"
            "Jeżeli chcesz trenować na zmienionym zbiorze, uruchom nowy etap dotrenowania (fine-tune).\n"
            f"Szczegóły: {reason}"
        )
        return False

    @staticmethod
    def _is_training_memory_error(error: Exception) -> bool:
        text = str(error or "").strip().lower()
        if not text:
            return False
        needles = (
            "out of memory",
            "outofmemory",
            "cuda outofmemoryerror",
            "memory allocation failure",
            "unable to allocate",
            "defaultcpuallocator: not enough memory",
            "not enough memory",
            "cuda error: unknown error",
        )
        return any(needle in text for needle in needles)

    @staticmethod
    def _is_cuda_runtime_broken_error(error: Exception) -> bool:
        text = str(error or "").strip().lower()
        if not text:
            return False
        needles = (
            "cuda error: unknown error",
            "unable to find an engine to execute this computation",
            "get was unable to find an engine to execute this computation",
        )
        return any(needle in text for needle in needles)

    @staticmethod
    def _is_nonfinite_training_error(error: Exception) -> bool:
        text = str(error or "").strip().lower()
        if not text:
            return False
        needles = (
            "nan",
            "inf",
            "non-finite",
            "non finite",
            "not finite",
        )
        return any(needle in text for needle in needles)

    @staticmethod
    def _assert_finite_training_metrics(epoch: int, metrics: Dict) -> None:
        bad_fields = []
        for key, value in (metrics or {}).items():
            try:
                numeric = float(value)
            except Exception:
                continue
            if not math.isfinite(numeric):
                bad_fields.append(str(key))
        if bad_fields:
            raise FloatingPointError(
                "Trening wygenerował NaN/Inf w metrykach epoki "
                f"{int(epoch)} ({', '.join(bad_fields)}). "
                "Zatrzymuję run, żeby nie produkować kolejnych uszkodzonych checkpointów."
            )

    @staticmethod
    def _next_lower_training_imgsz(value: int) -> int:
        steps = [256, 320, 384, 416, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280]
        try:
            current = int(value or 640)
        except Exception:
            current = 640
        lower_steps = [step for step in steps if step < current]
        return int(lower_steps[-1] if lower_steps else steps[0])

    @staticmethod
    def _format_ram_state(ram_state: Dict) -> str:
        try:
            percent = float((ram_state or {}).get("ram_percent") or 0.0)
        except Exception:
            percent = 0.0
        try:
            available = float((ram_state or {}).get("ram_available_mib") or 0.0)
            total = float((ram_state or {}).get("ram_total_mib") or 0.0)
        except Exception:
            available = 0.0
            total = 0.0
        if not total:
            return "RAM: brak danych"
        return f"RAM {percent:.1f}% | wolne {available / 1024.0:.2f} GB z {total / 1024.0:.2f} GB"

    @staticmethod
    def _is_ram_pressure_high(ram_state: Dict, dataset_profile: Dict) -> bool:
        if not ram_state:
            return False
        try:
            percent = float(ram_state.get("ram_percent") or 0.0)
            available_mib = float(ram_state.get("ram_available_mib") or 0.0)
        except Exception:
            return False
        train_images = int((dataset_profile or {}).get("train_images", 0) or 0)
        is_pose = bool((dataset_profile or {}).get("is_pose"))
        if percent >= 82.0:
            return True
        if available_mib and available_mib < 2048.0:
            return True
        if train_images >= 1000 and available_mib and available_mib < 4096.0:
            return True
        if is_pose and train_images >= 1000 and percent >= 75.0:
            return True
        return False

    def _build_ram_safe_training_attempt(
        self,
        *,
        batch_size: int,
        img_size: int,
        lr0: float,
        dataset_profile: Dict,
        label: str,
        preserve_lr: bool = False,
    ) -> Dict:
        is_pose = bool((dataset_profile or {}).get("is_pose"))
        safe_batch = 1 if is_pose else max(1, min(int(batch_size or 1), 2))
        safe_img_size = 512 if int(img_size or 640) >= 640 else self._next_lower_training_imgsz(int(img_size or 640))
        safe_img_size = max(256, int(safe_img_size))
        safe_lr0 = float(lr0) if preserve_lr else round(max(0.0025, float(lr0 or 0.01) * 0.85), 4)
        return {
            "batch_size": int(safe_batch),
            "img_size": int(safe_img_size),
            "lr0": float(safe_lr0),
            "amp": False,
            "mosaic": 0.0,
            "close_mosaic": 0,
            "plots": False,
            "cache": False,
            "workers": 0,
            "label": str(label),
            "ram_safe": True,
        }

    def _build_train_args(
        self,
        run: TrainingRun,
        dataset_path,
        epochs: int,
        batch_size: int,
        img_size: int,
        device,
        lr0: float,
        *,
        amp: bool = True,
        mosaic: float | None = None,
        close_mosaic: int | None = None,
        plots: bool = True,
        cache: bool = False,
        workers: int = 0,
    ) -> Dict:
        train_args = {
            "data": str(Path(dataset_path) / "data.yaml"),
            "epochs": int(epochs),
            "batch": int(batch_size),
            "imgsz": int(img_size),
            "device": 0 if device == "auto" and is_cuda_available() else device,
            "lr0": float(lr0),
            "project": run.output_dir,
            "name": "train",
            "exist_ok": True,
            "pretrained": True,
            "verbose": True,
            "save": True,
            "save_period": 10,
            "patience": 50,
            "plots": bool(plots),
            "workers": max(0, int(workers or 0)),
            # Jawne cache=False zapobiega niekontrolowanemu trzymaniu obrazów w RAM.
            "cache": bool(cache),
            "amp": bool(amp),
        }
        if mosaic is not None:
            train_args["mosaic"] = float(mosaic)
        if close_mosaic is not None:
            train_args["close_mosaic"] = int(close_mosaic)
        requested = dict(getattr(run, "training_protocol_requested", None) or {})
        if str(getattr(run,'training_target','')).lower() in ('char','character'):
            train_args.update(fliplr=0.0,flipud=0.0)
        train_args["seed"] = int(requested.get("seed", 0))
        train_args["optimizer"] = str(requested.get("optimizer", "auto"))
        if bool(getattr(run, "strict_experiment", False)):
            validate_requested_protocol(requested)
            # A memory retry must never silently replace the requested core
            # configuration. Optional/default args below implement the recipe.
            core = {key:train_args[key] for key in ("batch","imgsz","epochs","lr0","device")}
            changed = protocol_differences({key:requested[key] for key in core}, core)
            if changed:
                raise RuntimeError("Strict experiment parameter drift: " + str(changed))
            train_args.update({key:value for key,value in requested.items() if key in CONTROLLED_TRAIN_FIELDS})
        if requested.get('online_augmentation'):
            from .online_augmentation import ARG_FIELDS, validate_recipe
            validate_recipe(requested, target=getattr(run, 'training_target', 'plate'))
            train_args.update({key:requested[key] for key in ARG_FIELDS})
            if not getattr(run, 'strict_experiment', False):
                # Preserve the actual adaptive attempt; record its differences.
                if mosaic is not None:train_args['mosaic'] = float(mosaic)
                if close_mosaic is not None:train_args['close_mosaic'] = int(close_mosaic)
        return train_args

    def _capture_training_protocol(self, run, arguments, *, source):
        requested = dict(getattr(run, "training_protocol_requested", None) or {})
        strict = bool(getattr(run, "strict_experiment", False))
        snapshot = training_protocol_snapshot(requested, arguments, strict=strict, source=source)
        actual = dict(snapshot.get("actual") or {})
        for key in ("memory_policy", "ram_safe_applied", "attempt_label"):
            if key in arguments:
                actual[key] = arguments.get(key)
        snapshot["actual"] = actual
        previous = dict(getattr(run, 'training_protocol_snapshot', None) or {})
        for key in ('memory_policy','ram_safe_applied','attempt_label'):
            if key not in actual and key in previous.get('actual',{}):actual[key]=previous['actual'][key]
        for key in ('augmentation_runtime', 'augmentation_events', 'resume_recipe', 'deviation_reason', 'resolved_arguments', 'resolved_arguments_full', 'trainer_arguments_full', 'execution_environment', 'dynamic_mz'):
            if key in previous:snapshot[key] = previous[key]
        if source=='model_train_arguments':snapshot['resolved_arguments']=dict(actual)
        # Report the full persisted configuration, not just comparison fields.
        full_key = 'resolved_arguments_full' if source == 'model_train_arguments' else 'trainer_arguments_full'
        snapshot[full_key] = json.loads(json.dumps(arguments, ensure_ascii=False, default=str))
        if source == 'ultralytics_pretrain_runtime':
            import platform
            torch = get_torch_module()
            environment = dict(python=platform.python_version(), system=platform.platform(),
                cpu=platform.processor(), torch=str(getattr(torch, '__version__', 'N/D')),
                cuda=getattr(getattr(torch, 'version', None), 'cuda', None),
                device=arguments.get('runtime_device'), ram=sample_system_memory())
            if str(environment['device']).startswith('cuda') and torch is not None:
                device = environment['device']
                props = torch.cuda.get_device_properties(device)
                environment['gpu'] = dict(name=props.name, vram_total_bytes=props.total_memory,
                    vram_free_bytes=torch.cuda.mem_get_info(device)[0])
            snapshot['execution_environment'] = environment
        snapshot['online_augmentation'] = dict(requested.get('online_augmentation') or {})
        if actual.get('ram_safe_applied'):
            snapshot['deviation_reason'] = 'RAM-safe: ochrona pamięci zmniejszyła obciążenie; różnice względem receptury są zapisane jawnie.'
        self.history.update_run(run.id, training_protocol_snapshot=snapshot)
        run.training_protocol_snapshot = snapshot
        if strict and snapshot["differences"]:
            raise RuntimeError("Strict experiment runtime parameter drift: " + str(snapshot["differences"]))
        if requested.get('mz_recipe')=='alpr.mz_safe.v1':
            drift={key:value for key,value in snapshot['differences'].items() if key in ('fliplr','flipud','imgsz')}
            if drift:raise RuntimeError('Rzeczywiste parametry MZ nie odpowiadają bezpiecznej recepturze: '+str(drift))

    def _reject_experiment_memory_fallback(self, run, reason):
        snapshot = dict(getattr(run, "training_protocol_snapshot", None) or {})
        snapshot.update(schema="alpr.training_protocol_snapshot.v1", comparable=False,
            strict_experiment=True, memory_fallback_required=True, failure_reason=str(reason))
        self.history.update_run(run.id, training_protocol_snapshot=snapshot)
        run.training_protocol_snapshot = snapshot
        raise RuntimeError("Strict experiment cannot change protocol for RAM/OOM safety: " + str(reason))

    @staticmethod
    def _apply_experiment_data_policy(run, runtime_trainer):
        if (getattr(run, 'training_protocol_requested', None) or {}).get('online_augmentation'):
            # Already passed explicitly to model.train/get_cfg ([] versus None).
            return
        if not bool(getattr(run, "strict_experiment", False)):
            return
        requested = dict(getattr(run, "training_protocol_requested", None) or {})
        if requested.get("augmentation_policy") != "source_only":
            raise RuntimeError("Strict experiment requires an explicit augmentation policy")
        # Ultralytics 8.4.19 supports hyp.augmentations in its dataset builder,
        # but not as a validated top-level model.train keyword. This callback
        # runs before get_dataset()/loader creation; no global patch is used.
        runtime_trainer.args.augmentations = []

    def register_completed_model(self, run, *, models_dir=None, dataset_config=None, activate=False):
        """Native model publication, reused after a verified remote receipt.

        Remote receipts supply the frozen destination and keep activate=False.
        A Worker only retains artifacts; publication belongs to the client.
        Local completion preserves its existing active-model update, without
        approving the Wizard gate.
        """
        best_weights = Path(run.best_weights)
        if run.status != TrainingStatus.COMPLETED.value or not best_weights.is_file():
            raise ValueError("Nie ma zakończonego treningu i zweryfikowanego best.pt.")
        if (getattr(run, "execution", None) or {}).get("mode") == "worker":
            logger.info("Checkpointy zachowane. Rejestrację modelu w projekcie wykona Desktop po odbiorze.")
            return None
        dataset_profile = {"is_pose": run.training_target == "plate"}
        import shutil
        from ..campaign_manager import CAMPAIGN

        final_map = float(self.history.get_run(run.id).best_map50) * 100
        task_tag = str(getattr(run, "training_target", "") or "").strip().lower()
        if task_tag not in {"plate", "char", "vehicle"}:
            if str(getattr(self.model, "task", "") or "").lower() == "pose" or dataset_profile.get("is_pose"):
                task_tag = "plate"
            elif any(word in f"{run.dataset_path} {run.name}".lower() for word in ("char", "znak")):
                task_tag = "char"
            else:
                task_tag = "vehicle"

        # Zapisz model w katalogu modeli aktywnego projektu.
        project_models_dir = models_dir if models_dir is not None else CAMPAIGN.get_dir("models")
        if project_models_dir is None:
            # Fallback do globalnego katalogu modeli.
            project_models_dir = Path(CONFIG.DIR_6_MODELS)

        project_models_dir = Path(project_models_dir)

        # Uporządkuj modele według typu zadania w nowym drzewie trained/<target>.
        trained_root = project_models_dir / "trained"
        target_dir = trained_root / {"plate": "plates", "char": "chars", "vehicle": "vehicles"}[task_tag]

        target_dir.mkdir(parents=True, exist_ok=True)

        safe_model_name = f"{task_tag}_{run.id}_map{int(final_map):02d}.pt"
        target_path = (target_dir / safe_model_name).resolve()

        logger.info("Kopiowanie najlepszego modelu:")
        logger.info(f"   SRC: {best_weights}")
        logger.info(f"   DST: {target_path}")

        shutil.copy2(best_weights, target_path)
        logger.info(f"[OK] Skopiowano najlepszy model do: {target_path.name}")

        source_metadata = read_model_metadata_sidecar(best_weights)
        if source_metadata is not None:
            metadata_info = source_metadata[2] if len(source_metadata) >= 3 else {}
            metadata_ok = bool(source_metadata[0])
            metadata_message = str(source_metadata[1] or "")
        else:
            # best.pt is a successful output of the just-finished
            # training run. Do not instantiate YOLO(target_path)
            # again only to build UI metadata: that duplicates the
            # model in CPU RAM at the worst possible moment.
            task_type = "pose" if task_tag == "plate" else "detect"
            dataset_cfg = {}
            try:
                dataset_cfg = dataset_config if dataset_config is not None else safe_load_yaml(Path(run.dataset_path) / "data.yaml")
                if not isinstance(dataset_cfg, dict):
                    dataset_cfg = {}
            except Exception:
                dataset_cfg = {}
            names = dataset_cfg.get("names")
            if isinstance(names, dict):
                def _name_sort_key(value):
                    text = str(value)
                    return (0, int(text)) if text.isdigit() else (1, text)
                classes = [str(names[key]) for key in sorted(names, key=_name_sort_key)]
            elif isinstance(names, (list, tuple)):
                classes = [str(value) for value in names]
            else:
                classes = []
            source_model = str(getattr(run, "base_model", "") or "").strip()
            source_model_name = Path(source_model).name if source_model else ""
            identity_match = re.search(
                r"yolo(?:v)?(8|11|26)([nsmlx])(?:[-_ ]?(pose))?",
                source_model_name.lower(),
            )
            identity = {}
            if identity_match:
                version = str(identity_match.group(1) or "")
                size = str(identity_match.group(2) or "").lower()
                family = f"YOLOv{version}" if version == "8" else f"YOLO{version}"
                variant = f"{family}{size}"
                identity = {
                    "yolo_family": family,
                    "yolo_version": version,
                    "yolo_size": size,
                    "yolo_variant": variant,
                    "architecture_label": f"{variant} {'Pose' if task_type == 'pose' else 'Detect'}",
                }
            metadata_info = {
                "type": task_type,
                "task": task_type,
                "classes": classes,
                "num_classes": len(classes),
                "keypoints": bool(task_type == "pose"),
                "kpt_shape": dataset_cfg.get("kpt_shape") if task_type == "pose" else None,
                "file_name": target_path.name,
                "source_model": source_model,
                "source_model_name": source_model_name,
                "source_architecture_label": str(identity.get("architecture_label") or ""),
                **identity,
            }
            try:
                metadata_info["file_size_mb"] = round(target_path.stat().st_size / (1024 * 1024), 2)
            except Exception:
                metadata_info["file_size_mb"] = 0
            metadata_ok = True
            metadata_message = "Model utworzony przez zakończony run treningowy"
        write_model_metadata_sidecar(
            target_path,
            metadata_info,
            validation_ok=metadata_ok,
            validation_message=metadata_message,
            extra={
                "source": "training_finalization",
                "run_id": str(run.id or ""),
                "training_target": task_tag,
                "metadata_scope": "lightweight_completed_training_output",
            },
        )
        logger.info(f"[OK] Zapisano lekkie metadata modelu: {target_path.name}.metadata.json")
        if activate and CAMPAIGN.get_active_project_name():
            CAMPAIGN.set_global_model(task_tag, str(target_path))
            logger.info(f"Menadżer Kampanii: Zaktualizowano model {task_tag}.")
            if CAMPAIGN.get_current_step() >= 4:
                logger.info("Menadzer Kampanii: Zapisano aktywny model projektu. Oczekiwanie na ręczne domknięcie iteracji w Z4.")
        return target_path

    def _export_training_report_artifacts(self, run: TrainingRun) -> None:
        if run is None:
            return

        run_dir = Path(str(getattr(run, "output_dir", "") or "").strip())
        if not run_dir.exists():
            return

        train_dir = run_dir / "train"
        try:
            previous_report = run_dir / 'training_report.html'
            if previous_report.is_file():
                # Finalization/resume retains the previous report as evidence.
                raw = previous_report.read_bytes()
                prior = run_dir / ('training_report_' + hashlib.sha256(raw).hexdigest()[:16] + '.html')
                if not prior.exists():
                    prior.write_bytes(raw)
            plots_dir = TrainingReportGenerator.export_plots(train_dir, run_dir)
            refreshed_run = self.history.get_run(run.id) or run
            report_path = TrainingReportGenerator.generate_html(
                refreshed_run.to_dict(),
                run_dir / "training_report.html",
                plots_dir,
                extra_info={
                    "plots_dir": str(plots_dir),
                    "train_dir": str(train_dir),
                },
            )
            self.history.update_run(
                run.id,
                plots_dir=str(plots_dir),
                report_html=str(report_path),
            )
            try:
                run.plots_dir = str(plots_dir)
                run.report_html = str(report_path)
            except Exception:
                pass
            logger.info(f"Raport treningu zapisany: {report_path}")
        except Exception as report_err:
            logger.warning(f"Nie udało się przygotować raportu i wykresów treningu: {report_err}")

    def _get_dataset_runtime_profile(self, dataset_path) -> Dict:
        profile = {
            "ok": False,
            "train_images": 0,
            "val_images": 0,
            "test_images": 0,
            "is_pose": False,
        }
        try:
            ok, _msg, stats = self.validate_dataset(Path(dataset_path))
            profile["ok"] = bool(ok)
            profile["train_images"] = int((stats or {}).get("train_images", 0) or 0)
            profile["val_images"] = int((stats or {}).get("val_images", 0) or 0)
            profile["test_images"] = int((stats or {}).get("test_images", 0) or 0)
            profile["is_pose"] = bool((stats or {}).get("kpt_shape"))
        except Exception:
            pass
        return profile

    def _close_worker_stdout_handle(self):
        handle = getattr(self, "_worker_stdout_handle", None)
        self._worker_stdout_handle = None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    def _reset_worker_ipc_state(self):
        self._close_worker_stdout_handle()
        self._worker_process = None
        self._worker_monitor_thread = None
        self._ipc_dir = None
        self._event_file_path = None
        self._control_file_path = None
        self._job_file_path = None
        self._stdout_log_path = None
        self._last_event_offset = 0
        self._worker_end_event_seen = False

    def _prepare_worker_ipc(self, run: TrainingRun) -> Dict[str, str]:
        ipc_dir = Path(run.output_dir) / "_ipc"
        ipc_dir.mkdir(parents=True, exist_ok=True)
        event_path = ipc_dir / "events.jsonl"
        control_path = ipc_dir / "control.json"
        job_path = ipc_dir / "job.json"
        stdout_path = ipc_dir / "worker_stdout.log"

        try:
            event_path.write_text("", encoding="utf-8")
        except Exception:
            pass
        try:
            stdout_path.write_text("", encoding="utf-8")
        except Exception:
            pass
        control_path.write_text(
            json.dumps({"pause": False, "stop": False}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self._ipc_dir = ipc_dir
        self._event_file_path = event_path
        self._control_file_path = control_path
        self._job_file_path = job_path
        self._stdout_log_path = stdout_path
        self._last_event_offset = 0
        self._worker_end_event_seen = False

        return {
            "ipc_dir": str(ipc_dir),
            "event_file": str(event_path),
            "control_file": str(control_path),
            "job_file": str(job_path),
            "stdout_log": str(stdout_path),
        }

    def _write_worker_control(self, *, pause: bool | None = None, stop: bool | None = None):
        control_path = getattr(self, "_control_file_path", None)
        if control_path is None:
            return

        payload = {"pause": False, "stop": False}
        try:
            if Path(control_path).exists():
                payload = json.loads(Path(control_path).read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    payload = {"pause": False, "stop": False}
        except Exception:
            payload = {"pause": False, "stop": False}

        if pause is not None:
            payload["pause"] = bool(pause)
        if stop is not None:
            payload["stop"] = bool(stop)

        try:
            Path(control_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.debug(f"Nie udało się zapisać sterowania workerem treningu: {e}")

    def _clear_worker_control_flags(self):
        try:
            self._write_worker_control(pause=False, stop=False)
        except Exception:
            pass

    def _emit_worker_event(self, event: Dict):
        event_type = str((event or {}).get("type") or "").strip().lower()
        if not event_type:
            return

        if event_type == "batch_progress":
            if self.on_batch_progress:
                try:
                    self.on_batch_progress(
                        int(event.get("epoch", 0) or 0),
                        int(event.get("batch_idx", 0) or 0),
                        int(event.get("total_batches", 0) or 0),
                        float(event.get("batch_pct", 0.0) or 0.0),
                    )
                except Exception:
                    pass
            return

        if event_type == "epoch_end":
            if self.current_run is not None:
                try:
                    self.current_run.current_epoch = int(event.get("epoch", 0) or getattr(self.current_run, "current_epoch", 0) or 0)
                except Exception:
                    pass
            if self.on_epoch_end:
                try:
                    self.on_epoch_end(
                        int(event.get("epoch", 0) or 0),
                        dict(event.get("metrics") or {}),
                    )
                except Exception:
                    pass
            return

        if event_type == "progress":
            observed = event.get('training_protocol_snapshot')
            if isinstance(observed, dict) and self.current_run is not None:
                # Worker owns the history file. Update only the UI's in-memory run.
                self.current_run.training_protocol_snapshot = observed
            if self.on_progress:
                try:
                    self.on_progress(
                        float(event.get("percent", 0.0) or 0.0),
                        str(event.get("message", "") or "").strip(),
                    )
                except Exception:
                    pass
            return

        if event_type == "resource_monitor_start":
            if self.on_progress:
                try:
                    self.on_progress(0.0, "Monitoring zasobów treningu uruchomiony.")
                except Exception:
                    pass
            return

        if event_type == "resource_sample":
            sample = dict(event.get("sample") or {})
            if self.on_resource_sample:
                try:
                    self.on_resource_sample(sample)
                except Exception:
                    pass
            return

        if event_type == "resource_report":
            report = dict(event.get("report") or {})
            if self.current_run is not None:
                try:
                    run_id = self.current_run.id
                    self._reload_history_from_disk()
                    refreshed = self.history.get_run(run_id)
                    if refreshed is not None:
                        self.current_run = refreshed
                    self.history.update_run(
                        run_id,
                        resource_report=str(report.get("report_path") or ""),
                        resource_summary=str(report.get("summary_text") or format_resource_sample_line(report.get("last_sample") or {})),
                    )
                    refreshed = self.history.get_run(run_id)
                    if refreshed is not None:
                        self.current_run = refreshed
                except Exception:
                    pass
            if self.on_resource_report:
                try:
                    self.on_resource_report(report)
                except Exception:
                    pass
            return

        if event_type == "training_end":
            self._worker_end_event_seen = True
            self._reload_history_from_disk()
            if self.on_training_end:
                try:
                    self.on_training_end(
                        bool(event.get("success", False)),
                        str(event.get("message", "") or "").strip(),
                    )
                except Exception:
                    pass
            return

    def _drain_worker_events(self):
        event_path = getattr(self, "_event_file_path", None)
        if event_path is None:
            return

        path_obj = Path(event_path)
        if not path_obj.exists():
            return

        try:
            with path_obj.open("r", encoding="utf-8") as handle:
                handle.seek(int(getattr(self, "_last_event_offset", 0) or 0))
                while True:
                    line = handle.readline()
                    if not line:
                        break
                    self._last_event_offset = handle.tell()
                    raw = str(line or "").strip()
                    if not raw:
                        continue
                    try:
                        event = json.loads(raw)
                    except Exception:
                        continue
                    if isinstance(event, dict):
                        self._emit_worker_event(event)
        except Exception as e:
            logger.debug(f"Nie udało się odczytać zdarzeń workera treningu: {e}")

    def _reload_history_from_disk(self):
        try:
            refreshed = TrainingHistory(history_dir=self.history.history_dir)
        except Exception:
            return
        self.history = refreshed
        if self.current_run is not None:
            try:
                self.current_run = self.history.get_run(self.current_run.id) or self.current_run
            except Exception:
                pass

    def _finalize_worker_exit_without_end_event(self, return_code: int | None):
        run = self.current_run
        if run is None:
            return

        self._reload_history_from_disk()
        try:
            refreshed_run = self.history.get_run(run.id)
        except Exception:
            refreshed_run = None
        if refreshed_run is not None:
            run = refreshed_run
            self.current_run = refreshed_run

        status_value = str(getattr(run, "status", "") or "").strip().lower()
        if status_value == TrainingStatus.RUNNING.value:
            message = (
                "Proces treningu zakończył się nieoczekiwanie poza GUI. "
                f"Kod wyjścia workera: {return_code if return_code is not None else 'brak'}."
            )
            if return_code and int(return_code) < 0:
                message += " Worker został przerwany przez błąd natywny biblioteki treningowej."
            self.history.update_run(
                run.id,
                status=TrainingStatus.FAILED.value,
                finished_at=datetime.now().isoformat(),
                error_message=message,
            )
            try:
                self.current_run = self.history.get_run(run.id) or self.current_run
            except Exception:
                pass
            status_value = TrainingStatus.FAILED.value

        if self.on_training_end:
            final_message = str(getattr(self.current_run, "error_message", "") or "").strip()
            if status_value == TrainingStatus.COMPLETED.value:
                final_message = "Trening zakończony"
                success = True
            elif status_value == TrainingStatus.PAUSED.value:
                final_message = final_message or "Wstrzymano"
                success = False
            elif status_value == TrainingStatus.CANCELLED.value:
                final_message = final_message or "Zatrzymano"
                success = False
            else:
                final_message = final_message or "Trening zakończony błędem"
                success = False
            try:
                self.on_training_end(success, final_message)
            except Exception:
                pass

    def _monitor_worker_process(self, process: subprocess.Popen):
        try:
            while True:
                self._drain_worker_events()
                return_code = process.poll()
                if return_code is not None:
                    break
                time.sleep(0.25)

            self._drain_worker_events()
            self._reload_history_from_disk()
            if not self._worker_end_event_seen:
                self._finalize_worker_exit_without_end_event(process.returncode)
        finally:
            self.is_training = False
            self.should_pause = False
            self.should_stop = False
            self._clear_worker_control_flags()
            self._close_worker_stdout_handle()
            self._worker_process = None
            self._worker_monitor_thread = None

    def get_available_models(self) -> Dict:
        return AVAILABLE_POSE_MODELS

    def _resolve_run_id_from_resume_checkpoint(self, resume_from: str) -> str:
        raw_path = str(resume_from or "").strip()
        if not raw_path:
            return ""

        try:
            resume_path = Path(raw_path)
        except Exception:
            return ""

        candidate_dirs = [
            resume_path.parent.parent.parent,
            resume_path.parent.parent,
            resume_path.parent,
        ]
        for candidate in candidate_dirs:
            run_id = str(getattr(candidate, "name", "") or "").strip()
            if run_id and self.history.get_run(run_id) is not None:
                return run_id

        try:
            resolved_checkpoint = str(resume_path.resolve())
        except Exception:
            resolved_checkpoint = raw_path

        for run_id, run in getattr(self.history, "runs", {}).items():
            last_weights = str(getattr(run, "last_weights", "") or "").strip()
            if not last_weights:
                continue
            try:
                resolved_last = str(Path(last_weights).resolve())
            except Exception:
                resolved_last = last_weights
            if resolved_last == resolved_checkpoint:
                return str(run_id or "").strip()

        return ""

    def get_latest_pose_model(self) -> str:
        priority = [
            "yolo26m-pose",
            "yolo26s-pose",
            "yolo26n-pose",
            "yolo11s-pose",
            "yolo11n-pose",
            "yolo11m-pose",
            "yolov8s-pose",
            "yolov8n-pose",
        ]
        for model_key in priority:
            if model_key in AVAILABLE_POSE_MODELS:
                return model_key
        return "yolov8n-pose"

    def get_recommended_model(self) -> str:
        preferred = ["yolo26m-pose", "yolo26s-pose", "yolo11s-pose", "yolov8s-pose"]
        for model_key in preferred:
            if model_key in AVAILABLE_POSE_MODELS:
                return model_key
        return self.get_latest_pose_model()

    def validate_dataset(self, dataset_path: Path, *, source_proof=None) -> Tuple[bool, str, Dict]:
        stats = {"train_images": 0, "val_images": 0, "test_images": 0, "kpt_shape": None, "nc": 0}

        dataset_path = Path(dataset_path)
        yaml_file = dataset_path / "data.yaml"
        if not yaml_file.exists():
            return False, "Brak data.yaml", stats
        project_block_message=''
        if (dataset_path/'metadata_manifest.json').is_file():
            from .mz_project_material import _dataset_header,dataset_status
            manifest_path=dataset_path/'metadata_manifest.json';stat=manifest_path.stat()
            header=_dataset_header(str(manifest_path.resolve()),stat.st_size,stat.st_mtime_ns)
            if header.get('binding'):
                status=dataset_status(dataset_path,CONFIG.WORKSPACE_DIR)
                if not status['current'] or status['working']:project_block_message=status['message']

        yaml_ok, yaml_msg, yaml_changed = ensure_yolo_dataset_yaml_points_to_root(dataset_path)
        if not yaml_ok:
            return False, str(yaml_msg or "Nie udało się zweryfikować data.yaml"), stats
        if yaml_changed:
            logger.info(f"Poprawiono data.yaml datasetu treningowego: {dataset_path}")

        try:
            config = safe_load_yaml(yaml_file)
            if not isinstance(config, dict):
                return False, "Nieprawidłowy data.yaml", stats

            # Dataset detekcyjny nie musi definiować kpt_shape.
            if "kpt_shape" in config:
                stats["kpt_shape"] = config["kpt_shape"]

            stats["nc"] = config.get("nc", 1)

        except Exception as e:
            return False, f"Błąd: {e}", stats

        def _resolve_config_root() -> Path:
            raw_root = str(config.get("path") or "").strip()
            if not raw_root:
                return dataset_path
            root_path = Path(raw_root)
            if not root_path.is_absolute():
                root_path = dataset_path / root_path
            try:
                return root_path.resolve()
            except Exception:
                return root_path

        def _resolve_split_dir(split_name: str) -> Path:
            raw_split = str(config.get(split_name) or f"images/{split_name}").strip()
            split_path = Path(raw_split)
            if not split_path.is_absolute():
                split_path = _resolve_config_root() / split_path
            try:
                return split_path.resolve()
            except Exception:
                return split_path

        try:
            dataset_root = dataset_path.resolve()
        except Exception:
            dataset_root = dataset_path

        for split in ["train", "val"]:
            img_dir = _resolve_split_dir(split)
            try:
                img_dir.relative_to(dataset_root)
            except Exception:
                return False, f"Split {split} w data.yaml wychodzi poza wybrany dataset", stats
            if not img_dir.exists():
                return False, f"Brak: {config.get(split) or f'images/{split}'}", stats

            count = sum(1 for f in img_dir.iterdir() if f.suffix.lower() in CONFIG.IMAGE_EXTENSIONS)
            stats[f"{split}_images"] = count
            if count == 0:
                return False, f"Brak obrazów w {config.get(split) or f'images/{split}'}", stats

        test_dir = _resolve_split_dir("test")
        if test_dir.exists():
            stats["test_images"] = sum(
                1 for f in test_dir.iterdir() if f.suffix.lower() in CONFIG.IMAGE_EXTENSIONS
            )
        if project_block_message:return False,project_block_message,stats

        try:
            if source_proof is not None:
                # The authenticated Worker envelope binds these exact TRAIN/VAL
                # files to native PZ1 qualification; omitted TEST is never rebuilt.
                from alpr_worker.dynamic_mz import inspect_transferred_source
                inspect_transferred_source(dataset_path,source_proof,recipe=source_proof['recipe'])
            else:
                from ..registry.source_purpose import require_dataset_allowed
                require_dataset_allowed(dataset_path)
        except (ValueError, OSError) as exc:
            return False, str(exc), stats
        return True, "Dataset OK", stats

    def _resolve_best_epoch_for_snapshot(self, run: TrainingRun) -> tuple[Optional[int], str]:
        metrics = getattr(run, "metrics_history", None) or []
        best_epoch = None
        best_score = None
        if isinstance(metrics, list):
            for row in metrics:
                if not isinstance(row, dict):
                    continue
                try:
                    epoch = int(float(str(row.get("epoch") or row.get("Epoch") or "").strip()))
                except Exception:
                    continue
                score_95 = TrainingHistory._safe_float(
                    row.get("map50_95")
                    or row.get("box_map50_95")
                    or row.get("pose_map50_95")
                    or row.get("metrics/mAP50-95(B)")
                    or row.get("metrics/mAP50-95"),
                    -1.0,
                )
                score_50 = TrainingHistory._safe_float(
                    row.get("map50")
                    or row.get("box_map50")
                    or row.get("pose_map50")
                    or row.get("metrics/mAP50(B)")
                    or row.get("metrics/mAP50"),
                    -1.0,
                )
                score = (float(score_95), float(score_50))
                if best_score is None or score > best_score:
                    best_score = score
                    best_epoch = max(0, epoch)
        if best_epoch is not None:
            return best_epoch, "metrics_history"
        try:
            current_epoch = int(getattr(run, "current_epoch", 0) or 0)
            return (current_epoch, "run_state") if current_epoch > 0 else (None, "unknown")
        except Exception:
            return None, "unknown"

    def start_training(
        self,
        name: str,
        dataset_path: str,
        base_model: str = "yolo11s-pose",
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        device: str = "auto",
        lr0: float = 0.01,
        resume_from: str = None,
        **kwargs,
    ) -> Optional[str]:
        progress_callback = kwargs.pop("progress_callback", None)
        execution_backend = kwargs.pop("execution_backend", None)
        execution_context = kwargs.pop("execution_context", None)
        preflight_started = time.perf_counter()
        preflight_timings: list[tuple[str, float]] = []

        def report_preflight(stage: str, progress: float, detail: str = "") -> None:
            if callable(progress_callback):
                try:
                    progress_callback(stage, float(progress), detail)
                except Exception as exc:
                    logger.debug(f"Callback postępu preflightu treningu nie powiódł się: {exc}")

        def finish_phase(name: str, started_at: float) -> None:
            elapsed = max(0.0, time.perf_counter() - started_at)
            preflight_timings.append((name, elapsed))
            logger.info(f"[PREFLIGHT] {name:<24} {elapsed:.2f} s")

        if not YOLO_AVAILABLE:
            logger.error("YOLO niedostępny")
            return None
        if execution_backend is None:
            YoloClass = get_yolo_class()
            if YoloClass is None:
                logger.error("Nie udało się załadować YOLO")
                return None
            _patch_ultralytics_save_model_closed_file_bug()

        if self.is_training:
            logger.warning("Trening już trwa")
            return None

        phase_started = time.perf_counter()
        report_preflight("Waliduję zbiór danych", 10.0, str(dataset_path))
        is_valid, msg, validation_stats = self.validate_dataset(Path(dataset_path))
        self._last_preflight_dataset_validation = {
            "ok": bool(is_valid), "message": str(msg), "stats": dict(validation_stats or {}),
            "dataset_root": str(dataset_path), "target": str(kwargs.get("training_target") or ""),
        }
        finish_phase("validate_dataset", phase_started)
        if not is_valid:
            logger.error(f"Dataset: {msg}")
            return None
        counts = self._last_preflight_dataset_validation["stats"]
        report_preflight("Zbiór danych sprawdzony", 20.0, ", ".join(
            f"{split}={counts.get(f'{split}_images', 0)}" for split in ("train", "val", "test")
        ))

        if kwargs.pop("validate_custom_model", False) and execution_backend is None:
            phase_started = time.perf_counter()
            report_preflight("Sprawdzam model startowy", 25.0, str(base_model))
            ok, model_message, info = validate_model_file(Path(base_model),write_sidecar=False)
            if not ok:
                raise ValueError(f"Model startowy: {model_message}")
            cfg = safe_load_yaml(Path(dataset_path) / "data.yaml")
            expected_task = "pose" if "kpt_shape" in cfg else "detect"
            actual_task = str(info.get("task") or info.get("type") or "").lower()
            if actual_task != expected_task:
                raise ValueError(f"Dataset wymaga modelu {expected_task}, wybrano model {actual_task or 'nieznany'}.")
            finish_phase("model_validation", phase_started)

        self._reset_runtime_state()
        self._reset_worker_ipc_state()

        # base_model może być: klucz (np. yolo26m-pose) albo ścieżka do .pt
        model_file = base_model
        if base_model in AVAILABLE_POSE_MODELS:
            model_file = AVAILABLE_POSE_MODELS[base_model]["file"]
        elif not str(base_model).lower().endswith(".pt"):
            model_file = f"{base_model}.pt"

        run_metadata = {}
        requested_protocol = dict(kwargs.pop("training_protocol", None) or {})
        strict_experiment = bool(kwargs.get("strict_experiment", False))
        if strict_experiment:
            try:
                validate_requested_protocol(requested_protocol)
                if resume_from:
                    raise ValueError("Controlled MZ comparisons start from official base weights, not resume")
            except ValueError as exc:
                logger.error(str(exc))
                return None
        run_metadata.update(strict_experiment=strict_experiment,
            experiment_id=str(kwargs.get("experiment_id") or ""), training_protocol_requested=requested_protocol)
        run_metadata['training_budget']=dict(kwargs.get('training_budget') or {})
        for key in (
            "lineage_mode",
            "parent_run_id",
            "parent_model_path",
            "parent_model_name",
            "parent_model_target",
            "parent_dataset_path",
            "parent_best_map50",
            "parent_best_map50_95",
            "training_target",
        ):
            if key in kwargs:
                run_metadata[key] = kwargs.get(key)
        training_target = str(run_metadata.get("training_target") or run_metadata.get("parent_model_target") or "").strip()
        try:
            training_target = CONFIG.normalize_task_target(training_target) if training_target else ""
        except Exception:
            training_target = str(training_target or "").strip().lower()
        if not training_target:
            lowered_context = " ".join(str(item or "").lower() for item in (dataset_path, model_file, name))
            if "vehicle" in lowered_context or "pojazd" in lowered_context:
                training_target = "vehicle"
            elif "plate" in lowered_context or "tablic" in lowered_context or "pose" in lowered_context:
                training_target = "plate"
            elif "char" in lowered_context or "znak" in lowered_context:
                training_target = "char"
        if training_target:
            run_metadata["training_target"] = training_target

        if not resume_from and training_target in ('plate','char','character'):
            from .online_augmentation import resolve_new_protocol
            requested_protocol = resolve_new_protocol(requested_protocol, target=training_target, strict=strict_experiment)
            run_metadata['training_protocol_requested'] = requested_protocol

        if training_target in ('char','character') and not resume_from:
            if any(requested_protocol.get(k,0)!=0 for k in ('fliplr','flipud')):
                raise ValueError('Nowe treningi MZ wymagają fliplr=0 i flipud=0.')
            requested_protocol.update(fliplr=0.0,flipud=0.0,imgsz=int(img_size),mz_recipe='alpr.mz_safe.v1')
            manifest_path=Path(dataset_path)/'metadata_manifest.json'
            if manifest_path.is_file():
                manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
                sizes={int(p['model_input_size']) for item in manifest.get('items',[])
                    if (p:=(item.get('provenance') or {}).get('image_preparation') or item.get('image_preparation') or {}).get('model_input_size')}
                if sizes and sizes!={int(img_size)} and not kwargs.get('resolution_experiment'):
                    raise ValueError('Rozdzielczość treningu nie odpowiada profilowi wycinków MZ: '+str(sorted(sizes))+'. Ustaw ją w PZ2.')
                if kwargs.get('resolution_experiment'):
                    requested_protocol['resolution_experiment']=str(kwargs['resolution_experiment'])
            run_metadata['training_protocol_requested']=requested_protocol

        if not resume_from and requested_protocol.get('dynamic_mz'):
            from .dynamic_mz import request
            dynamic_request=request(requested_protocol['dynamic_mz'])
            if dynamic_request:
                if training_target not in ('char','character'):raise ValueError('Dynamiczne uzupełnianie dotyczy tylko MZ Detect.')
                if (kwargs.get('training_budget') or {}).get('mode') not in (None,'epochs'):
                    raise ValueError('Dynamiczny MZ wymaga zaplanowanej liczby epok, bez budżetu kroków optymalizatora.')
                requested_protocol.update(dynamic_mz=dynamic_request,ui_fine_tune_protocol=True,memory_policy='fixed',ram_safe_enabled=False)
                run_metadata['training_protocol_requested']=requested_protocol

        if resume_from:
            run_id = self._resolve_run_id_from_resume_checkpoint(resume_from)
            logger.info(f"Rozpoznany run do wznowienia z checkpointu: {run_id or '[BRAK]'} | checkpoint={resume_from}")
            self.current_run = self.history.get_run(run_id)
            if not self.current_run:
                logger.error(f"Nie znaleziono runu: {run_id}")
                return None
            if (self.current_run.training_protocol_requested or {}).get('dynamic_mz'):
                supplied=dict(epochs=epochs,batch_size=batch_size,img_size=img_size,lr0=lr0,device=device)
                for key,value in supplied.items():
                    stored=getattr(self.current_run,key)
                    if (str(value).removeprefix('cuda:')!=str(stored).removeprefix('cuda:') if key=='device' else value!=stored):
                        raise ValueError('Wznowienie dynamiczne zachowuje ustawienia przebiegu: '+key)
            from .online_augmentation import inspect_resume_recipe
            if (self.current_run.training_protocol_requested or {}).get('dynamic_mz'):
                from .dynamic_mz_state import inspect_resume
                resume_recipe=inspect_resume(self.current_run,resume_from)
            else:resume_recipe = inspect_resume_recipe(self.current_run, resume_from)
            if resume_recipe.get('warning'):
                logger.warning(resume_recipe['warning'])
                if self.on_progress:self.on_progress(0., resume_recipe['warning'])
            snap = dict(self.current_run.training_protocol_snapshot or {})
            snap['resume_recipe'] = resume_recipe
            self.current_run.training_protocol_snapshot = snap
            phase_started = time.perf_counter()
            report_preflight("Sprawdzam warunki wznowienia", 72.0, str(run_id or ""))
            require_resume_snapshot = bool(
                kwargs.get("controlled_experiment")
                or kwargs.get("controlled_comparison")
                or kwargs.get("require_resume_dataset_snapshot")
            )
            if not self._validate_resume_dataset_contract(
                self.current_run,
                dataset_path,
                training_target=training_target,
                require_snapshot=require_resume_snapshot,
            ):
                finish_phase("resume_guard", phase_started)
                return None
            finish_phase("resume_guard", phase_started)

            phase_started = time.perf_counter()
            report_preflight("Tworzę zapis przebiegu", 85.0, str(run_id or ""))
            self.history.update_run(
                run_id,
                status=TrainingStatus.RUNNING.value,
                started_at=datetime.now().isoformat(),
                paused_at=None,
                finished_at=None,
                error_message="",
            )
            finish_phase("create_run", phase_started)
        else:
            checkpoint_kind = "custom_parent" if run_metadata.get("parent_model_path") else "custom_base"
            if not run_metadata.get("parent_model_path"):
                model_name = Path(str(model_file or "")).name.lower()
                if self._is_official_pretrained_base(base_model, model_file):
                    checkpoint_kind = "pretrained_base"
                    phase_started = time.perf_counter()
                    report_preflight("Przygotowuję model bazowy", 30.0, str(model_file or base_model or ""))
                    try:
                        model_file = self._materialize_official_pretrained_checkpoint(
                            base_model,
                            model_file,
                            training_target=training_target,
                        )
                    except Exception as exc:
                        finish_phase("pretrained_materialize", phase_started)
                        logger.error(f"Nie można uruchomić treningu badawczego bez SHA checkpointu pretrained: {exc}")
                        return None
                    finish_phase("pretrained_materialize", phase_started)
            try:
                phase_started = time.perf_counter()
                report_preflight("Zamrażam fingerprint zbioru", 45.0, str(dataset_path))
                run_metadata["training_dataset_snapshot"] = build_training_dataset_snapshot(
                    dataset_path,
                    target=training_target,
                )
                run_metadata["training_dataset_snapshot"]['report_metadata'] = TrainingReportGenerator.capture_dataset_report_metadata(Path(dataset_path))
                run_metadata["training_dataset_input_snapshot"] = dict(run_metadata["training_dataset_snapshot"])
                finish_phase("dataset_snapshot", phase_started)
            except Exception as snapshot_error:
                finish_phase("dataset_snapshot", phase_started)
                logger.warning(f"Nie udało się zamrozić snapshotu datasetu treningowego: {snapshot_error}")
                run_metadata["training_dataset_snapshot"] = {
                    "schema": "alpr.training_dataset_snapshot.v1",
                    "captured_at": datetime.now().isoformat(),
                    "target": training_target,
                    "local_path_hint": str(dataset_path or ""),
                    "provenance_status": "partial",
                    "error": str(snapshot_error),
                }
            phase_started = time.perf_counter()
            report_preflight("Liczę SHA-256 checkpointu", 60.0, str(model_file or ""))
            run_metadata["input_checkpoint_snapshot"] = build_checkpoint_training_snapshot(
                model_file,
                name=Path(str(model_file or "")).name,
                kind=checkpoint_kind,
            )
            finish_phase("checkpoint_sha256", phase_started)
            phase_started = time.perf_counter()
            report_preflight("Tworzę zapis przebiegu", 85.0, str(name or ""))
            self.current_run = self.history.create_run(
                name=name,
                dataset_path=str(dataset_path),
                base_model=model_file,
                epochs=epochs,
                batch_size=batch_size,
                img_size=img_size,
                device=device,
                lr0=lr0,
                **run_metadata,
            )
            finish_phase("create_run", phase_started)

        phase_started = time.perf_counter()
        report_preflight("Uruchamiam proces treningowy", 95.0, str(getattr(self.current_run, "id", "") or ""))
        self.is_training = True
        self.should_pause = False
        self.should_stop = False
        try:
            ipc_paths = self._prepare_worker_ipc(self.current_run)
            job_payload = {
                "history_dir": str(self.history.history_dir),
                "run_id": str(self.current_run.id),
                "model_file": str(model_file),
                "dataset_path": str(dataset_path),
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "img_size": int(img_size),
                "device": device,
                "lr0": float(lr0),
                "resume_from": str(resume_from or ""),
                "event_file": ipc_paths["event_file"],
                "control_file": ipc_paths["control_file"],
                "resource_interval_s": 2.0,
            }
            Path(ipc_paths["job_file"]).write_text(
                json.dumps(job_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            if execution_backend is not None:
                self._remote_execution = execution_backend
                execution_backend.submit(self, job_payload, progress=report_preflight)
                return self.current_run.id
            self._remote_execution = None
            if self.current_run.training_target in ("plate", "char") and execution_context is not None:
                from alpr_worker.integration import freeze
                envelope, _ = freeze(self, job_payload, context=execution_context, transport=False)
                self.history.update_run(self.current_run.id, execution={
                    "mode": "local", "job_id": envelope["job_id"], "context": execution_context,
                    "contract_sha256": envelope["contract_sha256"],
                })

            worker_module = "auto_annotation_tool.training.training_worker"
            stdout_handle = open(ipc_paths["stdout_log"], "a", encoding="utf-8", errors="replace")
            self._worker_stdout_handle = stdout_handle
            env = os.environ.copy()
            env.setdefault("PYTHONFAULTHANDLER", "1")
            process = subprocess.Popen(
                python_module_command(worker_module, ipc_paths["job_file"]),
                cwd=str(Path(CONFIG.WORKSPACE_DIR).parent),
                stdout=stdout_handle,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            self.is_training = False
            if self.current_run is not None:
                try:
                    self.history.update_run(
                        self.current_run.id,
                        status=TrainingStatus.FAILED.value,
                        finished_at=datetime.now().isoformat(),
                        error_message=str(exc),
                    )
                except Exception:
                    pass
            self._close_worker_stdout_handle()
            self._reset_worker_ipc_state()
            raise

        self._worker_stdout_handle = stdout_handle
        self._worker_process = process
        monitor = threading.Thread(target=self._monitor_worker_process, args=(process,), daemon=True)
        self._worker_monitor_thread = monitor
        monitor.start()

        finish_phase("spawn_worker", phase_started)
        total_elapsed = max(0.0, time.perf_counter() - preflight_started)
        logger.info(
            "[PREFLIGHT] TOTAL "
            f"{total_elapsed:.2f} s | "
            + ", ".join(f"{name}={elapsed:.2f}s" for name, elapsed in preflight_timings)
        )
        report_preflight("Trening uruchomiony", 100.0, str(self.current_run.id))
        return self.current_run.id

    def _capture_prepared_dataset_snapshot(self, run: TrainingRun, dataset_path, *, is_resuming: bool = False) -> None:
        """Freeze data after the loader has validated/repaired images, before gradients."""
        dataset_root = Path(dataset_path)
        if not (dataset_root / "data.yaml").is_file():
            raise RuntimeError("Brak data.yaml podczas potwierdzania przygotowanego datasetu.")
        proof=getattr(self,'_dynamic_source_proof',None)
        if proof:
            from alpr_worker.dynamic_mz import prepared_snapshot
            prepared=prepared_snapshot(dataset_root,proof)
        else:prepared = build_training_dataset_snapshot(dataset_root, target=run.training_target)
        if not prepared.get("split_sha256") or not prepared.get("total_images"):
            raise RuntimeError("Nie udało się potwierdzić plików przygotowanego datasetu.")
        stored = dict(run.training_dataset_snapshot or {})
        initial = dict(run.training_dataset_input_snapshot or stored)
        if 'report_metadata' in initial:
            prepared['report_metadata'] = initial['report_metadata']
        dynamic=((run.training_protocol_requested or {}).get('dynamic_mz') or {}).get('policy',{}).get('enabled')
        if is_resuming and stored and not dynamic:
            matches, reason = training_dataset_snapshots_match(stored, prepared)
            if not matches:
                raise RuntimeError(f"Dataset zmienił się podczas przygotowania wznowienia treningu: {reason}")
        changed = bool(initial and initial.get("dataset_id") != prepared.get("dataset_id"))
        self.history.update_run(
            run.id,
            training_dataset_input_snapshot=initial,
            training_dataset_snapshot=stored if is_resuming and stored else prepared,
            dataset_preparation={
                "schema": "alpr.dataset_preparation.v1", "status": "verified_before_first_epoch",
                "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "input_dataset_id": initial.get("dataset_id", ""),
                "dataset_id": prepared["dataset_id"], "content_changed_during_preparation": changed,
                "is_resume": bool(is_resuming),
            },
        )
        logger.info(f"Dataset po przygotowaniu: {prepared['dataset_id']} | zmiana plików: {changed}")

    def _training_loop(self, model_file, dataset_path, epochs, batch_size, img_size, device, lr0, resume_from):
        if (((self.current_run.training_protocol_requested or {}).get('dynamic_mz') or {}).get('experiment') and not getattr(self,'_mz_series_child',False)):
            from .mz_series import run_series
            return run_series(self,model_file,dataset_path,epochs,batch_size,img_size,device,lr0,resume_from)
        run = self.current_run
        used_memory_fallback=False
        dynamic_context=None
        try:
            self._reset_runtime_state()
            if not YOLO_AVAILABLE:
                raise RuntimeError("YOLO niedostępny w procesie treningu.")
            YoloClass = get_yolo_class()
            if YoloClass is None:
                raise RuntimeError("Nie udało się załadować klasy YOLO w procesie treningu.")
            _patch_ultralytics_save_model_closed_file_bug()

            is_resuming = bool(resume_from and Path(resume_from).exists())
            dataset_profile = self._get_dataset_runtime_profile(dataset_path)
            # Z4FTGUI001-FIX02 trainer protocol
            requested_protocol = dict(getattr(run, "training_protocol_requested", None) or {})
            dynamic_spec=None
            if (requested_protocol.get('dynamic_mz') or {}).get('policy',{}).get('enabled'):
                from .dynamic_mz import request as dynamic_request
                dynamic_spec=dynamic_request(requested_protocol['dynamic_mz'])
            if dynamic_spec:
                from .dynamic_mz import DynamicRun
                dynamic_context=DynamicRun(self,dataset_path,model_file,dynamic_spec,resume_from=resume_from,
                    test_hooks=getattr(self,'_dynamic_test_hooks',None))
                requested_protocol.update(ui_fine_tune_protocol=True,memory_policy='fixed',ram_safe_enabled=False)
            explicit_ft_protocol = bool(requested_protocol.get("ui_fine_tune_protocol"))
            explicit_augmentation = bool(requested_protocol.get('online_augmentation'))
            if not is_resuming and (getattr(run,'training_target','') in ('plate','char','character') or getattr(run,'strict_experiment',False)):
                from .online_augmentation import validate_recipe
                validate_recipe(requested_protocol,target=getattr(run,'training_target','') or 'char')
            ram_safe_enabled = bool(requested_protocol.get("ram_safe_enabled", True)) if explicit_ft_protocol else True
            allow_automatic_safety = (not explicit_ft_protocol) or ram_safe_enabled
            requested_amp = bool(requested_protocol.get("amp", True))
            try:
                requested_mosaic = float(requested_protocol.get("mosaic", 1.0))
            except Exception:
                requested_mosaic = 1.0
            requested_close_mosaic = requested_protocol.get("close_mosaic", 0 if requested_mosaic <= 0.0 else None)
            requested_cache = bool(requested_protocol.get("cache", False))
            requested_workers = max(0, int(requested_protocol.get("workers", 0) or 0))
            requested_plots = bool(requested_protocol.get("plots", True))

            disable_mosaic_from_start = bool(
                allow_automatic_safety
                and not is_resuming
                and bool(dataset_profile.get("is_pose"))
                and int(dataset_profile.get("train_images", 0) or 0) >= 1000
            )
            self._apply_ultralytics_runtime_safety_overrides(
                device=device,
                is_pose=bool(dataset_profile.get("is_pose")),
            )
            start_with_safe_pose_profile = bool(
                allow_automatic_safety
                and not is_resuming
                and bool(dataset_profile.get("is_pose"))
                and int(batch_size) <= 1
                and int(img_size) <= 448
            )
            ram_state = sample_system_memory()
            start_with_ram_safe_profile = bool(
                ram_safe_enabled
                and not is_resuming
                and self._is_ram_pressure_high(ram_state, dataset_profile)
            )
            strict_experiment = bool(getattr(run, "strict_experiment", False))
            if strict_experiment and (start_with_ram_safe_profile or start_with_safe_pose_profile or disable_mosaic_from_start):
                self._reject_experiment_memory_fallback(run, "RAM-safe preflight or automatic safety profile")
            if disable_mosaic_from_start:
                logger.info(
                    "Duży dataset POSE tablic wykryty. Startuję trening bez mosaic, "
                    "aby ograniczyć ryzyko awarii pamięci po stronie augmentacji."
                )
            elif start_with_safe_pose_profile:
                logger.info(
                    "Wykryto ostrożny profil startowy dla POSE tablic "
                    "(batch=1 i mały imgsz). Startuję od razu bez mosaic i bez AMP, "
                    "żeby nie czekać na pierwszy OOM."
                )
            if start_with_ram_safe_profile:
                ram_msg = (
                    "Wykryto presję RAM przed startem treningu. "
                    f"{self._format_ram_state(ram_state)}. "
                    "Uruchamiam profil oszczędzania pamięci: cache=off, workers=0, "
                    "mosaic=0, amp=off, plots=off oraz lżejszy batch/imgsz."
                )
                logger.warning(ram_msg)
                if self.on_progress:
                    self.on_progress(0.0, ram_msg)

            if explicit_ft_protocol and not ram_safe_enabled and self._is_ram_pressure_high(ram_state, dataset_profile):
                fixed_msg = (
                    "Trening ma politykę `Stałe parametry`. Wykryto presję RAM, "
                    "ale aplikacja nie zmieni batch/imgsz/LR ani opcji runtime. "
                    f"{self._format_ram_state(ram_state)}"
                )
                logger.warning(fixed_msg)
                if self.on_progress:
                    self.on_progress(0.0, fixed_msg)

            self.history.update_run(
                run.id,
                status=TrainingStatus.RUNNING.value,
                started_at=datetime.now().isoformat(),
            )

            try:
                completed_epoch = int(getattr(run, "current_epoch", 0) or 0)
            except Exception:
                completed_epoch = 0
            batch_state = {
                "epoch": -1,
                "batch": 0,
                "total_batches": 0,
                "completed_epoch": completed_epoch,
            }
            self._training_batch_state = batch_state
            dataset_verified = False

            def on_pretrain_routine_start(_trainer):
                if not is_resuming:self._apply_experiment_data_policy(run, _trainer)

            def on_pretrain_routine_end(_trainer):
                nonlocal dataset_verified
                if explicit_augmentation or getattr(run,'training_protocol_requested',{}).get('mz_recipe')=='alpr.mz_safe.v1':
                    from .experiment_protocol import install_training_budget
                    install_training_budget(_trainer,run.training_budget,run.training_budget_snapshot,
                        resume=is_resuming or bool(dynamic_context and dynamic_context.resume_state))
                runtime_args = getattr(_trainer, "args", None)
                runtime_args = runtime_args if isinstance(runtime_args, dict) else getattr(runtime_args, "__dict__", None)
                if isinstance(runtime_args, dict):
                    actual = dict(runtime_args)
                    if getattr(_trainer, 'device', None) is not None:
                        actual['runtime_device'] = str(_trainer.device)
                    if strict_experiment and requested_protocol.get('augmentation_policy')=='source_only':
                        if actual.get("augmentations") != []:
                            raise RuntimeError("Strict source_only policy was not applied before loader creation")
                    if hasattr(_trainer, "amp"):
                        actual["amp"] = bool(_trainer.amp)
                    optimizer = getattr(_trainer, "optimizer", None)
                    if optimizer is not None:
                        actual["optimizer"] = type(optimizer).__name__
                    self._capture_training_protocol(run, actual, source="ultralytics_pretrain_runtime")
                    if strict_experiment:
                        policy_snapshot = dict(run.training_protocol_snapshot)
                        policy_snapshot["augmentation_policy"] = requested_protocol.get('augmentation_policy')
                        policy_snapshot["albumentations_transforms"] = actual.get('augmentations')
                        self.history.update_run(run.id, training_protocol_snapshot=policy_snapshot)
                        run.training_protocol_snapshot = policy_snapshot
                if explicit_augmentation:
                    capture_augmentation(_trainer, 'initialized')
                if self.on_progress:
                    self.on_progress((completed_epoch / max(1, epochs)) * 100,
                                     "Potwierdzam dataset po przygotowaniu obrazów...")
                self._capture_prepared_dataset_snapshot(run, dataset_path, is_resuming=is_resuming)
                dataset_verified = True

            def capture_augmentation(runtime, stage):
                from .online_augmentation import capture_runtime
                evidence = capture_runtime(run, runtime, stage=stage)
                snap = dict(run.training_protocol_snapshot or {})
                previous = snap.get('augmentation_runtime') or {}
                if previous.get('pipelines') != evidence['pipelines'] or stage == 'initialized':
                    events = list(snap.get('augmentation_events') or [])
                    events.append(evidence)
                    snap.update(augmentation_runtime=evidence, augmentation_events=events)
                    run.training_protocol_snapshot = snap
                    self.history.update_run(run.id, training_protocol_snapshot=snap)
                    if self.on_progress:self.on_progress(0., 'Augmentacja potwierdzona: '+evidence['profile'])

            def on_train_epoch_start(trainer):
                if self.should_stop:
                    raise InterruptedError("Zatrzymano")
                if self.should_pause:
                    if dynamic_context is None:self._save_checkpoint(trainer)
                    raise InterruptedError("Wstrzymano")
                if not dataset_verified:
                    on_pretrain_routine_end(trainer)
                batch_state["epoch"] = int(getattr(trainer, "epoch", -1))
                batch_state["batch"] = 0
                total_batches = max(1, int(len(getattr(trainer, "train_loader", []) or [])))
                batch_state["total_batches"] = total_batches
                if self.on_batch_progress:
                    self.on_batch_progress(batch_state["epoch"] + 1, 0, total_batches, 0.0)

            augmentation_epoch = [-1]
            dynamic_stop_notice = [False]
            def on_train_batch_start(trainer):
                # Ultralytics closes Mosaic after on_train_epoch_start, before
                # the first batch. Observe the actual rebuilt transform graph.
                if explicit_augmentation and augmentation_epoch[0] != int(trainer.epoch):
                    capture_augmentation(trainer, 'first_batch')
                    augmentation_epoch[0] = int(trainer.epoch)

            def on_train_batch_end(trainer):
                current_epoch = int(getattr(trainer, "epoch", -1))
                total_batches = max(1, int(len(getattr(trainer, "train_loader", []) or [])))
                if batch_state["epoch"] != current_epoch:
                    batch_state["epoch"] = current_epoch
                    batch_state["batch"] = 0
                batch_state["total_batches"] = total_batches
                batch_state["batch"] = min(total_batches, int(batch_state["batch"]) + 1)

                if self.on_batch_progress:
                    self.on_batch_progress(
                        current_epoch + 1,
                        int(batch_state["batch"]),
                        total_batches,
                        (float(batch_state["batch"]) / float(total_batches)) * 100.0,
                    )

                if dynamic_context is not None and (self.should_stop or self.should_pause) and not dynamic_stop_notice[0]:
                    dynamic_stop_notice[0]=True
                    if self.on_progress:self.on_progress(100.0*current_epoch/max(1,epochs),'Kończenie bieżącej epoki i zapis pełnego stanu. Nowe obrazy nie zostaną dodane.')

                if self.should_stop and dynamic_context is None:
                    raise InterruptedError("Zatrzymano")
                if self.should_pause and dynamic_context is None:
                    self._save_checkpoint(trainer)
                    raise InterruptedError("Wstrzymano")

            def _safe_epoch_metric_float(value, default: float = 0.0) -> float:
                try:
                    return float(value)
                except Exception:
                    return float(default)

            def _metric_from_sources(raw_metrics: Dict, csv_row: Dict, *keys: str) -> float:
                for key in keys:
                    if key in raw_metrics and raw_metrics.get(key) not in (None, ""):
                        return _safe_epoch_metric_float(raw_metrics.get(key))
                for key in keys:
                    if key in csv_row and csv_row.get(key) not in (None, ""):
                        return _safe_epoch_metric_float(csv_row.get(key))
                return 0.0

            def _read_epoch_results_csv_row(epoch: int) -> Dict:
                results_path = Path(run.output_dir) / "train" / "results.csv"
                if not results_path.exists():
                    return {}
                rows: list[Dict] = []
                try:
                    with results_path.open("r", encoding="utf-8-sig", newline="") as handle:
                        for row in csv.DictReader(handle):
                            if isinstance(row, dict):
                                rows.append(row)
                except Exception:
                    return {}
                if not rows:
                    return {}
                for row in reversed(rows):
                    try:
                        if int(float(str(row.get("epoch", "")).strip() or 0)) == int(epoch):
                            return row
                    except Exception:
                        continue
                return rows[-1]

            def _loss_from_sources(trainer, csv_row: Dict) -> float:
                raw_loss = getattr(trainer, "loss", None)
                try:
                    if hasattr(raw_loss, "item"):
                        return float(raw_loss.item())
                    if raw_loss is not None:
                        return float(raw_loss)
                except Exception:
                    pass

                loss_keys = (
                    "train/box_loss",
                    "train/pose_loss",
                    "train/kobj_loss",
                    "train/cls_loss",
                    "train/dfl_loss",
                    "train/rle_loss",
                )
                values: list[float] = []
                for key in loss_keys:
                    value = csv_row.get(key)
                    if value in (None, ""):
                        continue
                    try:
                        values.append(float(value))
                    except Exception:
                        continue
                return float(sum(values)) if values else 0.0

            def _build_epoch_metrics(trainer, epoch: int) -> Dict:
                raw_metrics = getattr(trainer, "metrics", {}) or {}
                if hasattr(raw_metrics, "results_dict"):
                    raw_metrics = getattr(raw_metrics, "results_dict", {}) or {}
                raw_metrics = dict(raw_metrics or {})
                csv_row = _read_epoch_results_csv_row(epoch)
                return {
                    "loss": _loss_from_sources(trainer, csv_row),
                    "map50": _metric_from_sources(raw_metrics, csv_row, "metrics/mAP50(B)", "metrics/mAP50"),
                    "map50_95": _metric_from_sources(raw_metrics, csv_row, "metrics/mAP50-95(B)", "metrics/mAP50-95"),
                    "precision": _metric_from_sources(raw_metrics, csv_row, "metrics/precision(B)", "metrics/precision"),
                    "recall": _metric_from_sources(raw_metrics, csv_row, "metrics/recall(B)", "metrics/recall"),
                    "box_map50": _metric_from_sources(raw_metrics, csv_row, "metrics/mAP50(B)", "metrics/mAP50"),
                    "box_map50_95": _metric_from_sources(raw_metrics, csv_row, "metrics/mAP50-95(B)", "metrics/mAP50-95"),
                    "box_precision": _metric_from_sources(raw_metrics, csv_row, "metrics/precision(B)", "metrics/precision"),
                    "box_recall": _metric_from_sources(raw_metrics, csv_row, "metrics/recall(B)", "metrics/recall"),
                    "pose_map50": _metric_from_sources(raw_metrics, csv_row, "metrics/mAP50(P)", "metrics/mAP50"),
                    "pose_map50_95": _metric_from_sources(raw_metrics, csv_row, "metrics/mAP50-95(P)", "metrics/mAP50-95"),
                    "pose_precision": _metric_from_sources(raw_metrics, csv_row, "metrics/precision(P)", "metrics/precision"),
                    "pose_recall": _metric_from_sources(raw_metrics, csv_row, "metrics/recall(P)", "metrics/recall"),
                }

            def on_fit_epoch_end(trainer):
                if self.should_stop and dynamic_context is None:
                    raise InterruptedError("Zatrzymano")

                if self.should_pause and dynamic_context is None:
                    self._save_checkpoint(trainer)
                    raise InterruptedError("Wstrzymano")

                epoch = trainer.epoch + 1
                metrics = _build_epoch_metrics(trainer, epoch)

                self._assert_finite_training_metrics(epoch, metrics)
                self.history.add_metrics(run.id, epoch, metrics)
                batch_state["completed_epoch"] = int(epoch)
                batch_state["batch"] = 0
                batch_state["total_batches"] = 0

                if self.on_epoch_end:
                    self.on_epoch_end(epoch, metrics)

                if self.on_progress:
                    self.on_progress((epoch / epochs) * 100, f"Epoka {epoch}/{epochs}")

            if start_with_ram_safe_profile:
                training_attempts = [
                    self._build_ram_safe_training_attempt(
                        batch_size=int(batch_size),
                        img_size=int(img_size),
                        lr0=float(lr0),
                        dataset_profile=dataset_profile,
                        label="ram_safe_preflight",
                        preserve_lr=explicit_ft_protocol,
                    )
                ]
            else:
                training_attempts = [
                    {
                        "batch_size": int(batch_size),
                        "img_size": int(img_size),
                        "lr0": float(lr0),
                        "amp": (requested_amp if explicit_ft_protocol else (False if start_with_safe_pose_profile else True)),
                        "mosaic": (requested_mosaic if explicit_ft_protocol else (0.0 if (disable_mosaic_from_start or start_with_safe_pose_profile) else requested_mosaic if explicit_augmentation else None)),
                        "close_mosaic": (requested_close_mosaic if explicit_ft_protocol or explicit_augmentation else (0 if (disable_mosaic_from_start or start_with_safe_pose_profile) else None)),
                        "plots": (requested_plots if explicit_ft_protocol else True),
                        "cache": (requested_cache if explicit_ft_protocol else False),
                        "workers": (requested_workers if explicit_ft_protocol else 0),
                        "label": "start",
                        "ram_safe": False,
                    }
                ]
            used_memory_fallback = False
            if ram_safe_enabled and not is_resuming and not start_with_ram_safe_profile and not strict_experiment:
                fallback_attempt = self._build_ram_safe_training_attempt(
                    batch_size=int(batch_size),
                    img_size=int(img_size),
                    lr0=float(lr0),
                    dataset_profile=dataset_profile,
                    label="oom_fallback",
                    preserve_lr=explicit_ft_protocol,
                )
                if fallback_attempt != training_attempts[0]:
                    training_attempts.append(fallback_attempt)

            last_training_error = None
            for attempt_index, attempt in enumerate(training_attempts):
                dataset_verified = False
                if is_resuming and dynamic_context is None:
                    logger.info(f"Wznawiam z: {resume_from}")
                    self.model = YoloClass(resume_from)
                else:
                    logger.info(f"Ładuję: {model_file}")
                    self.model = YoloClass(model_file)

                self.history.update_run(
                    run.id,
                    batch_size=int(attempt["batch_size"]),
                    img_size=int(attempt["img_size"]),
                    lr0=float(attempt["lr0"]),
                )
                try:
                    run.batch_size = int(attempt["batch_size"])
                    run.img_size = int(attempt["img_size"])
                    run.lr0 = float(attempt["lr0"])
                except Exception:
                    pass

                self.model.add_callback("on_pretrain_routine_start", on_pretrain_routine_start)
                self.model.add_callback("on_pretrain_routine_end", on_pretrain_routine_end)
                self.model.add_callback("on_train_epoch_start", on_train_epoch_start)
                self.model.add_callback("on_train_batch_start", on_train_batch_start)
                self.model.add_callback("on_train_batch_end", on_train_batch_end)
                self.model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

                if attempt_index > 0:
                    retry_msg = (
                        "Wykryto problem pamięci. Ponawiam trening na lżejszych ustawieniach: "
                        f"batch={int(attempt['batch_size'])}, imgsz={int(attempt['img_size'])}, "
                        "mosaic=0, amp=off, cache=off, plots=off."
                    )
                    logger.warning(retry_msg)
                    if self.on_progress:
                        self.on_progress(0.0, retry_msg)
                elif bool(attempt.get("ram_safe")):
                    logger.info(
                        "Start profilu RAM-safe: "
                        f"batch={int(attempt['batch_size'])}, imgsz={int(attempt['img_size'])}, "
                        "mosaic=0, amp=off, cache=off, plots=off."
                    )

                logger.info("Rozpoczynam trening...")
                try:
                    if (
                        not is_resuming
                        and attempt_index < (len(training_attempts) - 1)
                        and not bool(attempt.get("ram_safe"))
                    ):
                        ram_guard_state = sample_system_memory()
                        if self._is_ram_pressure_high(ram_guard_state, dataset_profile):
                            raise RuntimeError(
                                "not enough memory: RAM guard przed pierwszym batchem. "
                                f"{self._format_ram_state(ram_guard_state)}"
                            )
                    if is_resuming and dynamic_context is None:
                        # Ultralytics oczekuje samej flagi resume=True przy wznawianiu treningu.
                        self.model.train(resume=True)
                    else:
                        train_args = self._build_train_args(
                            run,
                            dataset_path,
                            epochs,
                            int(attempt["batch_size"]),
                            int(attempt["img_size"]),
                            device,
                            float(attempt["lr0"]),
                            amp=bool(attempt["amp"]),
                            mosaic=attempt.get("mosaic"),
                            close_mosaic=attempt.get("close_mosaic"),
                            plots=bool(attempt.get("plots", True)),
                            cache=bool(attempt.get("cache", False)),
                            workers=int(attempt.get("workers", requested_workers) or 0),
                        )
                        protocol_actual = dict(train_args)
                        protocol_actual.update({
                            "memory_policy": ("adaptive" if ram_safe_enabled else "fixed"),
                            "ram_safe_applied": bool(attempt.get("ram_safe")),
                            "attempt_label": str(attempt.get("label") or ""),
                        })
                        self._capture_training_protocol(run, protocol_actual, source="model_train_arguments")
                        if dynamic_context is not None:
                            from functools import partial
                            from .dynamic_mz_trainer import DynamicDetectionTrainer
                            self.model.train(trainer=partial(DynamicDetectionTrainer,dynamic_context=dynamic_context),**train_args)
                        else:self.model.train(**train_args)
                    last_training_error = None
                    break
                except Exception as train_error:
                    last_training_error = train_error
                    if strict_experiment and self._is_training_memory_error(train_error):
                        self._reject_experiment_memory_fallback(run, str(train_error))
                    if explicit_ft_protocol and not ram_safe_enabled and self._is_training_memory_error(train_error):
                        raise RuntimeError(
                            "Trening z polityką `Stałe parametry` napotkał błąd pamięci. "
                            "Aplikacja nie zmieni automatycznie batch/imgsz/LR ani opcji runtime. "
                            "Zmień ustawienia jawnie w Z4/PZ2 i uruchom nowy run. "
                            f"Ustawienia: batch={int(attempt['batch_size'])}, "
                            f"imgsz={int(attempt['img_size'])}, lr0={float(attempt['lr0']):.6g}."
                        ) from train_error
                    progressed_batches = int(batch_state.get("batch", 0) or 0) > 0
                    can_retry = (
                        ram_safe_enabled
                        and not strict_experiment
                        and
                        attempt_index < (len(training_attempts) - 1)
                        and not is_resuming
                        and not self.should_stop
                        and not self.should_pause
                        and self._is_training_memory_error(train_error)
                        and not self._is_cuda_runtime_broken_error(train_error)
                        and not progressed_batches
                    )
                    if can_retry:
                        used_memory_fallback = True
                        logger.warning(
                            "Trening przerwany przez błąd pamięci na ustawieniach: "
                            f"batch={int(attempt['batch_size'])}, imgsz={int(attempt['img_size'])}. "
                            "Czyszczę stan i próbuję ponownie."
                        )
                        self._reset_runtime_state()
                        continue
                    if progressed_batches and self._is_training_memory_error(train_error):
                        last_training_error = RuntimeError(
                            "Trening napotkał błąd pamięci (out of memory) już w trakcie realnej pracy na batchach. "
                            "Nie ponawiam próby w tym samym workerze, bo po takim OOM kolejne "
                            "starty w tym samym procesie często kończą się fałszywymi błędami "
                            "alokatora CPU/CUDA. Uruchom ponownie trening na lżejszych ustawieniach "
                            "(najlepiej w świeżym workerze)."
                        )
                        raise last_training_error
                    raise

            if last_training_error is not None:
                raise last_training_error

            if run.training_budget_snapshot:
                from .experiment_protocol import finish_training_budget
                if not self.should_stop and not self.should_pause:
                    finish_training_budget(run.training_budget_snapshot)
                self.history.update_run(run.id,training_budget_snapshot=run.training_budget_snapshot)

            runtime_epoch = self._resolve_runtime_epoch()
            if self.should_stop or self.should_pause:
                interrupted_status = TrainingStatus.PAUSED.value if self.should_pause else TrainingStatus.CANCELLED.value
                train_dir = Path(run.output_dir) / "train"
                last_weights = train_dir / "weights" / "last.pt"
                if dynamic_context is not None:
                    from .dynamic_mz_state import latest_path
                    last_weights=latest_path(run) or last_weights
                update_payload = {
                    "status": interrupted_status,
                    "current_epoch": runtime_epoch,
                    "last_weights": str(last_weights) if last_weights.exists() else "",
                }
                if self.should_pause:
                    update_payload["paused_at"] = datetime.now().isoformat()
                else:
                    update_payload["finished_at"] = datetime.now().isoformat()
                self.history.update_run(run.id, **update_payload)
                logger.info(
                    f"Trening zakończony przed czasem: status={interrupted_status}, epoka={runtime_epoch}/{epochs}"
                )
                if self.on_training_end:
                    self.on_training_end(False, "Wstrzymano" if self.should_pause else "Zatrzymano")
                return

            # model.train() has already returned. Release the live training
            # model before checkpoint provenance/report/export work. On 8 GiB
            # systems keeping the training graph alive while loading best/last
            # checkpoints can push Windows into paging and make Tk appear hung.
            self._reset_runtime_state()

            train_dir = Path(run.output_dir) / "train"
            best_weights = train_dir / "weights" / "best.pt"
            last_weights = train_dir / "weights" / "last.pt"
            if not best_weights.is_file() and not last_weights.is_file():
                raise RuntimeError("Trening nie zapisał pliku best.pt ani last.pt.")
            history_run_for_snapshot = self.history.get_run(run.id) or run
            completed_epoch = self._resolve_finished_run_completed_epoch(
                history_run_for_snapshot,
                last_checkpoint=last_weights if last_weights.exists() else None,
            )
            # model.train() has returned after final validation and weights exist.
            # Persist completion before optional metadata/report/UI work.
            self.history.update_run(
                run.id,
                status=TrainingStatus.COMPLETED.value,
                finished_at=datetime.now().isoformat(),
                best_weights=str(best_weights) if best_weights.exists() else "",
                last_weights=str(last_weights) if last_weights.exists() else "",
                current_epoch=completed_epoch,
                output_checkpoint_snapshot={},
                error_message="",
                paused_at=None,
            )
            try:
                best_epoch, best_epoch_source = self._resolve_best_epoch_for_snapshot(history_run_for_snapshot)
                output_checkpoint_snapshot = build_output_checkpoint_training_snapshot(
                    best_checkpoint=best_weights if best_weights.exists() else None,
                    last_checkpoint=last_weights if last_weights.exists() else None,
                    best_epoch=best_epoch,
                    best_epoch_source=best_epoch_source,
                    inspect_checkpoint_epoch=False,
                )
                self.history.update_run(run.id, output_checkpoint_snapshot=output_checkpoint_snapshot)
            except Exception as snapshot_err:
                logger.warning(f"Trening ukończony, ale nie udało się zapisać metadanych checkpointu: {snapshot_err}")
            # Błędy eksportu modelu nie powinny przerywać zakończonego treningu.
            try:
                if best_weights.exists():
                    self.register_completed_model(self.history.get_run(run.id) or run, activate=True)

            except Exception as export_err:
                logger.warning(f"Nie udało się wyeksportować best.pt do katalogu modeli projektu: {export_err}")

            logger.info(f"Trening zakończony: {run.id}")

            if self.on_training_end:
                try:
                    self.on_training_end(True, "Trening zakończony")
                except Exception as notification_err:
                    logger.warning(f"Trening ukończony, ale nie udało się powiadomić interfejsu: {notification_err}")

        except InterruptedError as e:
            status = TrainingStatus.PAUSED.value if self.should_pause else TrainingStatus.CANCELLED.value
            runtime_epoch = self._resolve_runtime_epoch()
            train_dir = Path(run.output_dir) / "train"
            last_weights = train_dir / "weights" / "last.pt"
            if dynamic_context is not None:
                from .dynamic_mz_state import latest_path
                last_weights=latest_path(run) or last_weights

            update_payload = {
                "status": status,
                "current_epoch": runtime_epoch,
                "last_weights": str(last_weights) if last_weights.exists() else "",
            }
            if self.should_pause:
                update_payload["paused_at"] = datetime.now().isoformat()
            else:
                update_payload["finished_at"] = datetime.now().isoformat()

            self.history.update_run(run.id, **update_payload)

            logger.info(f"Przerwano: {e}")
            if self.on_training_end:
                self.on_training_end(False, str(e))

        except Exception as e:
            if self._is_training_memory_error(e):
                logger.warning("Wykryto błąd pamięci. Czyszczę pamięć CUDA przed kolejną próbą treningu.")
                self._reset_runtime_state()

            logger.exception("Błąd treningu")
            error_text = str(e)
            if self._is_cuda_runtime_broken_error(e):
                error_text = (
                    "Bieżący proces treningu utracił sprawny stan CUDA. "
                    "Po takim błędzie kolejne próby GPU w tej samej sesji aplikacji mogą dalej się wywracać. "
                    "Zamknij i uruchom ponownie aplikację przed następną próbą na GPU.\n"
                    + error_text
                )
            if self._is_training_memory_error(e) and used_memory_fallback:
                error_text = (
                    "Trening został przerwany przez błąd pamięci mimo automatycznej próby "
                    "lżejszych ustawień (mniejszy batch, mniejszy imgsz, mosaic=0, amp=off).\n"
                    + error_text
                )
            epoch_state_text = self._format_runtime_epoch_state()
            if epoch_state_text:
                error_text = f"{error_text}\n\n{epoch_state_text}"

            runtime_epoch = self._resolve_runtime_epoch()
            train_dir = Path(run.output_dir) / "train"
            last_weights = train_dir / "weights" / "last.pt"
            last_weights_value = "" if self._is_nonfinite_training_error(e) else str(last_weights) if last_weights.exists() else ""
            if dynamic_context is not None:
                from .dynamic_mz_state import latest_path
                checkpoint=latest_path(run)
                last_weights_value=str(checkpoint) if checkpoint else ''
            self.history.update_run(
                run.id,
                status=TrainingStatus.FAILED.value,
                current_epoch=runtime_epoch,
                finished_at=datetime.now().isoformat(),
                best_weights="",
                last_weights=last_weights_value,
                error_message=error_text,
            )

            if self.on_training_end:
                self.on_training_end(False, error_text)

        finally:
            self.is_training = False
            self.should_pause = False
            self.should_stop = False
            self._clear_worker_control_flags()
            self._training_batch_state = None
            self._reset_runtime_state()
            if not getattr(self, '_defer_report_finalization', False):
                self._export_training_report_artifacts(self.history.get_run(run.id) or run)

    def _save_checkpoint(self, trainer):
        try:
            run = self.current_run
            checkpoint = Path(run.output_dir) / "train" / "weights" / "last.pt"

            try:
                save_model = getattr(trainer, "save_model", None)
                if callable(save_model) and self._is_runtime_epoch_complete():
                    save_model()
                elif callable(save_model):
                    logger.info(
                        "Pauza/zatrzymanie w trakcie niedomkniętej epoki. "
                        "Nie wymuszam zapisu checkpointu mid-epoch, aby nie oznaczyć "
                        "nieukończonej epoki jako ukończonej."
                    )
            except Exception as save_err:
                logger.warning(f"Nie udało się wymusić zapisu checkpointu pauzy: {save_err}")

            completed_epoch = self._resolve_runtime_epoch(trainer)
            last_weights_value = str(checkpoint) if checkpoint.exists() else str(getattr(run, "last_weights", "") or "")
            self.history.update_run(
                run.id,
                last_weights=last_weights_value,
                current_epoch=completed_epoch,
            )

            logger.info(f"Checkpoint: {last_weights_value or '[brak]'} | ukończone epoki: {completed_epoch}")

        except Exception as e:
            logger.error(f"Błąd checkpointu: {e}")

    def pause_training(self):
        if getattr(self, "_remote_execution", None) is not None and self.is_training:
            self.should_pause = True
            self._remote_execution.control(pause=True)
            return
        if self.is_training:
            self.should_pause = True
            self._write_worker_control(pause=True)
            logger.info("Pauza...")

    def stop_training(self):
        if getattr(self, "_remote_execution", None) is not None and self.is_training:
            self.should_stop = True
            self._remote_execution.control()
            return
        if self.is_training:
            self.should_stop = True
            self._write_worker_control(stop=True)
            try:
                trainer = getattr(self.model, "trainer", None)
                if trainer is not None:
                    setattr(trainer, "stop", True)
            except Exception:
                pass
            logger.info("Stop...")

    def shutdown(self, wait_timeout: float = 0.8, terminate_timeout: float = 1.5, kill_timeout: float = 1.5):
        if getattr(self, "_remote_execution", None) is not None:
            self._remote_execution.detach()
            self.is_training = False
            return
        self.should_pause = False
        self.should_stop = True

        try:
            self._write_worker_control(pause=False, stop=True)
        except Exception:
            pass

        try:
            trainer = getattr(self.model, "trainer", None)
            if trainer is not None:
                setattr(trainer, "stop", True)
        except Exception:
            pass

        process = getattr(self, "_worker_process", None)
        if process is not None:
            try:
                if process.poll() is None:
                    try:
                        process.wait(timeout=max(0.0, float(wait_timeout or 0.0)))
                    except subprocess.TimeoutExpired:
                        logger.warning("Treningowy worker nie zamknął się po miękkim stopie. Wysyłam terminate().")
                        try:
                            process.terminate()
                        except Exception:
                            pass
                        try:
                            process.wait(timeout=max(0.0, float(terminate_timeout or 0.0)))
                        except subprocess.TimeoutExpired:
                            logger.warning("Treningowy worker nadal żyje. Wysyłam kill().")
                            try:
                                process.kill()
                            except Exception:
                                pass
                            try:
                                process.wait(timeout=max(0.0, float(kill_timeout or 0.0)))
                            except Exception:
                                pass
            except Exception as e:
                logger.debug(f"Nie udało się domknąć worker process podczas shutdownu: {e}")

        self.is_training = False
        self._reset_worker_ipc_state()
        self._reset_runtime_state()

    def resume_training(self, run_id: str, *, progress_callback=None, execution_backend=None, execution_context=None) -> Optional[str]:
        run = self.history.get_run(run_id)
        if not run:
            return None

        if run.status not in [TrainingStatus.PAUSED.value, TrainingStatus.FAILED.value]:
            logger.error(f"Nie można wznowić: {run.status}")
            return None

        if self._is_nonfinite_training_error(RuntimeError(str(getattr(run, "error_message", "") or ""))):
            logger.error(
                "Nie można bezpiecznie wznowić tego runu: poprzedni trening wygenerował NaN/Inf "
                "albo checkpoint last.pt został oznaczony jako uszkodzony. Uruchom nowy trening "
                "z ostatniego poprawnego modelu bazowego albo lżejszych ustawień."
            )
            return None

        last_weights = str(run.last_weights or "").strip()
        if not last_weights or not Path(last_weights).exists():
            try:
                fallback_last = Path(str(run.output_dir or "")) / "train" / "weights" / "last.pt"
                if fallback_last.exists():
                    last_weights = str(fallback_last)
            except Exception:
                pass
        if not last_weights or not Path(last_weights).exists():
            logger.error("Brak checkpointu")
            return None

        # Qualify before repairing any historical progress/path metadata.
        from .online_augmentation import inspect_resume_recipe
        if (run.training_protocol_requested or {}).get('dynamic_mz'):
            from .dynamic_mz_state import latest_path,inspect_resume
            last_weights=latest_path(run)
            if last_weights is None:raise ValueError('Brak pełnego checkpointu dynamicznego treningu.')
            qualified=inspect_resume(run,last_weights)
            checkpoint_completed_epoch=qualified['completed_epoch']
        else:
            inspect_resume_recipe(run, last_weights)
            checkpoint_completed_epoch = self._resolve_completed_epoch_from_checkpoint(last_weights)
        if checkpoint_completed_epoch is not None:
            try:
                history_epoch = int(getattr(run, "current_epoch", 0) or 0)
            except Exception:
                history_epoch = 0
            if checkpoint_completed_epoch < history_epoch:
                logger.warning(
                    "Historia runu wskazywała epokę późniejszą niż checkpoint. "
                    f"Koryguję current_epoch: {history_epoch} -> {checkpoint_completed_epoch}."
                )
                self.history.update_run(run.id, current_epoch=int(checkpoint_completed_epoch))
                run.current_epoch = int(checkpoint_completed_epoch)

        target_epochs = max(
            int(getattr(run, "epochs", 0) or 0),
            int(getattr(run, "current_epoch", 0) or 0) + 1,
            1,
        )
        if (Path(run.output_dir)/'mz_series.json').is_file():target_epochs=run.epochs

        return self.start_training(
            name=run.name + " (wznowiony)",
            dataset_path=run.dataset_path,
            base_model=run.base_model,
            epochs=target_epochs,
            batch_size=run.batch_size,
            img_size=run.img_size,
            device=run.device,
            lr0=run.lr0,
            resume_from=last_weights,
            progress_callback=progress_callback,
            execution_backend=execution_backend,
            execution_context=execution_context,
        )
