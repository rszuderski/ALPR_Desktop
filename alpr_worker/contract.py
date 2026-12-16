"""One immutable execution envelope around the existing ALPR training job."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import uuid

from . import JOB_SCHEMA
from .common import digest, relative_name, valid_id, valid_sha, versions, runtime_signature

EXECUTION_FIELDS = ("epochs", "batch_size", "img_size", "device", "lr0")
RUN_FIELDS = (
    "id", "name", "created_at", "epochs", "batch_size", "img_size", "device", "lr0",
    "training_target", "strict_experiment", "experiment_id", "lineage_mode", "parent_run_id",
    "parent_model_name", "parent_model_target", "parent_best_map50", "parent_best_map50_95",
    "training_protocol_requested", "training_budget", "training_dataset_snapshot",
    "training_dataset_input_snapshot", "input_checkpoint_snapshot",
    "current_epoch", "metrics_history", "training_protocol_snapshot", "training_budget_snapshot",
    "dataset_preparation", "output_checkpoint_snapshot",
)


def build(run, native_job, dataset, model, *, context=None, job_id=None, resume=None, transport=True,dynamic_mz=None):
    payload = dict(schema=JOB_SCHEMA, job_id=job_id or uuid.uuid4().hex,
        kind="train_pose" if run["training_target"] == "plate" else "train_detect",
        context=copy.deepcopy(context or {}), run={key: copy.deepcopy(run[key]) for key in RUN_FIELDS if key in run},
        parameters={key: native_job[key] for key in EXECUTION_FIELDS}, dataset=dataset,
        model=model, resume=resume, requirements=dict(versions=versions(), runtime=runtime_signature()),
        checkpoint_policy=dict(save=True, save_period=10, best=True, last=True))
    if dynamic_mz:payload['dynamic_mz']=copy.deepcopy(dynamic_mz)
    payload["contract_sha256"] = digest(payload)
    if transport:
        validate(payload)
    return payload


def validate(job):
    if job.get("schema") != JOB_SCHEMA or job.get("kind") not in ("train_pose", "train_detect"):
        raise ValueError("Nieobsługiwany rodzaj lub wersja zadania ALPR.")
    valid_id(job.get("job_id")); valid_id(job.get("run", {}).get("id"))
    unsigned = {k: v for k, v in job.items() if k != "contract_sha256"}
    if digest(unsigned) != job.get("contract_sha256"):
        raise ValueError("Konfiguracja zadania zmieniła się po zatwierdzeniu.")
    expected_target = "plate" if job["kind"] == "train_pose" else "char"
    if job["run"].get("training_target") != expected_target:
        raise ValueError("Tor modelu nie pasuje do zadania.")
    if set(job["run"]) - set(RUN_FIELDS):
        raise ValueError("Nieobsługiwane pola konfiguracji treningu.")
    params = job["parameters"]
    if set(params) != set(EXECUTION_FIELDS):
        raise ValueError("Niepełne parametry wykonania.")
    for key, low, high in (("epochs", 1, 100000), ("batch_size", 1, 65536), ("img_size", 32, 8192)):
        if type(params[key]) is not int or not low <= params[key] <= high:
            raise ValueError("Nieprawidłowy parametr: " + key)
    if not isinstance(params["lr0"], (int, float)) or not math.isfinite(params["lr0"]) or params["lr0"] <= 0:
        raise ValueError("Nieprawidłowy współczynnik uczenia.")
    import re
    if not re.fullmatch(r"cpu|auto|(?:cuda:)?[0-9]+", str(params["device"])):
        raise ValueError("W pierwszym etapie obsługiwany jest jeden proces i jedno urządzenie.")
    for key in EXECUTION_FIELDS:
        if job["run"].get(key) != params[key]:
            raise ValueError("Rozbieżność parametrów zadania i historii: " + key)
    dataset = job["dataset"]
    from . import dynamic_mz
    dynamic=job.get('dynamic_mz')
    if dynamic_mz.enabled(job['run'])!=bool(dynamic):raise ValueError('Dynamiczny MZ wymaga pełnego kontraktu wykonawczego; nie przełączono na tryb statyczny.')
    if dynamic:
        if job['kind']!='train_detect':raise ValueError('Dynamiczny trening dotyczy tylko MZ Detect.')
        dynamic_mz.validate(dynamic,dataset,job['run'],job.get('resume'))
    if digest({k: v for k, v in dataset.items() if k != "sha256"}) != dataset.get("sha256"):
        raise ValueError("Nieprawidłowy manifest datasetu.")
    seen = set()
    for row in dataset["files"]:
        name = relative_name(row["path"])
        suffix = Path(name).suffix.lower()
        allowed = (name.startswith("images/") and suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}) or (name.startswith("labels/") and suffix == ".txt") or name in {"data.yaml", "metadata_manifest.json", "source_inventory.json", "source_data.yaml"}
        if not allowed:
            raise ValueError("Nieobsługiwany rodzaj pliku datasetu: " + name)
        if name.casefold() in seen:
            raise ValueError("Kolizja nazw w datasecie.")
        seen.add(name.casefold()); valid_sha(row["sha256"])
        if type(row["size"]) is not int or row["size"] < 0:
            raise ValueError("Nieprawidłowy rozmiar zasobu.")
    if "data.yaml" not in seen or len(seen) > 400000:
        raise ValueError("Niepełny lub zbyt duży wykaz zasobów.")
    protection = dataset.get("protection", {})
    if protection.get("status") != "checked" or protection.get("unresolved_sources") != 0:
        raise ValueError("Nie potwierdzono pochodzenia i ochrony materiału.")
    protected = set(protection.get("blocked_transfer", []))
    image_rows = {r["path"]: r["sha256"] for r in dataset["files"] if r["path"].startswith("images/")}
    source_rows = {r["path"]: r["sha256"] for r in dataset.get("sources", [])}
    if source_rows != image_rows or len(source_rows) != len(dataset.get("sources", [])):
        raise ValueError("Manifest pochodzenia nie obejmuje dokładnie wszystkich obrazów.")
    for row in dataset.get("sources", []):
        if row.get("split") not in ("train", "val") or not row["path"].startswith("images/" + row["split"] + "/"):
            raise ValueError("Niedozwolony lub niespójny split zasobu.")
        valid_sha(row["source_sha256"])
        if row.get("source_kind") == "procedural" or row.get("procedural_root"):
            from auto_annotation_tool.synthetic_plates.provenance import validate_root
            root = validate_root(row.get("procedural_root"))
            synthetic_val=bool(dynamic and dynamic['source_proof']['evaluation_domain']=='synthetic' and row['split']=='val')
            if (row["split"] != "train" and not synthetic_val) or root["sha256"] != row["source_sha256"]:
                raise ValueError("Korzeń proceduralny wymaga zgodnego SHA i roli TRAIN.")
        denied = protected | set(protection.get("blocked_" + row["split"], []))
        if not row.get("source_sha256") or denied.intersection(row.get("ancestry", []) + [row["sha256"], row["source_sha256"]]):
            raise ValueError("Chroniony materiał lub jego pochodna nie może zostać wysłana do treningu.")
    for asset in (job["model"], job.get("resume")):
        if asset:
            valid_sha(asset["sha256"])
            if not 0 < int(asset["size"]) < 20 * 1024**3:
                raise ValueError("Nieprawidłowy rozmiar wag.")
    if len(str(job["run"].get("name", ""))) > 500:
        raise ValueError("Nazwa treningu jest zbyt długa.")


def validate_dataset_configuration(root, job):
    import yaml
    cfg = yaml.safe_load((Path(root) / "data.yaml").read_text("utf-8-sig"))
    if not isinstance(cfg, dict) or set(cfg) - {"names", "nc", "kpt_shape", "flip_idx", "train", "val"}:
        raise ValueError("Konfiguracja wykonawcza datasetu zawiera nieobsługiwane pola (np. pobieranie lub zewnętrzne ścieżki).")
    if cfg.get("train") != "images/train" or cfg.get("val") != "images/val":
        raise ValueError("Ścieżki splitów nie pasują do zamrożonego datasetu.")
    names = cfg.get("names")
    if not isinstance(names, (list, dict)) or not names or len(names) > 10000:
        raise ValueError("Nieprawidłowy katalog klas datasetu.")
    if isinstance(names, dict) and set(names) != set(range(len(names))):
        raise ValueError("Klasy datasetu wymagają kolejnych indeksów liczbowych.")
    if any(not isinstance(n, str) or len(n) > 200 for n in (names.values() if isinstance(names, dict) else names)):
        raise ValueError("Nieprawidłowe nazwy klas.")
    if job["kind"] == "train_pose" and cfg.get("kpt_shape") not in ([4, 2], [4, 3]):
        raise ValueError("Trening MT wymaga czterech narożników tablicy.")
    if job["kind"] == "train_detect" and "kpt_shape" in cfg:
        raise ValueError("Dataset Pose nie pasuje do treningu MZ.")


def resources(job):
    result = {}
    dynamic=job.get('dynamic_mz') or {}
    for row in [*job["dataset"]["files"], job["model"], *([job["resume"]] if job.get("resume") else []),*dynamic.get('assets',[]),*dynamic.get('resume_files',[])]:
        sha = valid_sha(row["sha256"])
        if sha in result and result[sha] != row["size"]:
            raise ValueError("Sprzeczne rozmiary zasobu SHA.")
        result[sha] = row["size"]
    return result


def compatibility(requirements, capabilities):
    differences = []
    if requirements["runtime"] != capabilities["runtime"]:
        differences.append("kod runtime ALPR")
    for name in ("python", "torch", "torchvision", "ultralytics", "numpy", "opencv-python", "Pillow", "PyYAML",
                 "albumentations", "albucore"):
        wanted = requirements["versions"].get(name, "missing").split("+")[0]
        actual = capabilities["versions"].get(name, "missing").split("+")[0]
        if name == "python":
            wanted, actual = ".".join(wanted.split(".")[:2]), ".".join(actual.split(".")[:2])
        optional_missing = name in {"albumentations", "albucore"} and wanted == actual == "missing"
        if wanted != actual or (actual == "missing" and not optional_missing):
            differences.append(f"{name}: {actual}, wymagane {wanted}")
    return differences

