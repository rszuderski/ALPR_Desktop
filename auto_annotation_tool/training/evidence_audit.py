"""Native Z4 audit/export of existing runs and dataset/source inventories."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import shutil
import uuid

from .run_evidence import inspect_run, source, file_sha, text
from .source_inventory import build_source_inventory, _source_sha
from .model_provenance import _run_like_dict, _safe_yaml, build_dataset_training_provenance


def json_file(path, default=None):
    data = text(path)
    return json.loads(data) if data else default


def audit_dataset(path, *, role, snapshot):
    root = Path(path)
    cfg = _safe_yaml(root / "data.yaml")
    actual = build_dataset_training_provenance(root, target=role)
    inventory = build_source_inventory(root, role=role, dataset_id=actual.get("dataset_id", ""))
    metadata = json_file(root / "metadata_manifest.json", {}) or {}
    augment = json_file(root / "augmentation_manifest.json", {}) or {}
    synthetic = {str(Path(x["image"])): x for x in augment.get("generated_files", [])}
    originals = {str(Path(x["image_path"])): x for x in metadata.get("items", [])}
    rows, proofs, summaries = [], [], []
    for split in ("train", "val", "test"):
        folder = root / "images" / split
        if not folder.is_dir():
            summaries.append({"split": split, "kind": "UNKNOWN", "files": None, "annotation_rows": None,
                              "status": "UNKNOWN", "reason": "UNSUPPORTED_OR_MISSING_SPLIT_LAYOUT"})
            continue
        for image in sorted(folder.iterdir()):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            relative = str(image.relative_to(root))
            derivation = synthetic.get(relative)
            original_relative = str(Path(derivation["source_image"])) if derivation else relative
            original = originals.get(original_relative, {})
            scene_sha = _source_sha(original)
            if not scene_sha and role in {"plate", "vehicle"}:
                original_path = root / original_relative
                scene_sha = file_sha(original_path)
            label = root / "labels" / split / (image.stem + ".txt")
            labels = [line for line in text(label).splitlines() if line.strip()] if label.is_file() else None
            image_proof, label_proof = source(image), source(label)
            proofs.extend([image_proof, label_proof])
            rows.append({"split": split, "kind": "synthetic" if derivation else "original",
                         "image": str(image.resolve()), "image_sha256": image_proof["file_sha256"],
                         "label": str(label.resolve()), "label_sha256": label_proof["file_sha256"],
                         "annotation_rows": len(labels) if labels is not None else None,
                         "scene_sha256": scene_sha or None, "scene_identity_status": "VERIFIED_IMAGE_BYTES" if role in {"plate", "vehicle"} else "METADATA_ONLY_FROZEN_PROVENANCE", "real_scene_domain": original.get("real_scene_domain"),
                         "status": "VERIFIED" if labels is not None else "UNKNOWN"})
        for kind in ("original", "synthetic"):
            selected = [r for r in rows if r["split"] == split and r["kind"] == kind]
            missing = sum(r["annotation_rows"] is None for r in selected)
            summaries.append({"split": split, "kind": kind, "files": len(selected),
                              "annotation_rows": None if missing else sum(r["annotation_rows"] for r in selected),
                              "known_annotation_rows": sum(r["annotation_rows"] or 0 for r in selected),
                              "missing_labels": missing,
                              "unique_source_scenes": len({r["scene_sha256"] for r in selected if r["scene_sha256"]}),
                              "unresolved_sources": sum(not r["scene_sha256"] for r in selected),
                              "unit": "scene/crop files; annotation rows; synthetic separately",
                              "status": "UNKNOWN" if missing else "VERIFIED"})
    for name in ("data.yaml", "metadata_manifest.json", "split_assignment_manifest.json",
                 "augmentation_manifest.json", "augmentation_scope.json", "dataset_source_manifest.json"):
        if (root / name).is_file():
            proofs.append(source(root / name))
    conflicts = [r for r in inventory["source_scene_hashes"] if len(r["splits"]) > 1]
    consumed = []
    for proof in proofs:
        path = Path(proof["source_path"])
        if proof["file_sha256"] and path.is_relative_to(root.resolve()):
            rel = path.relative_to(root.resolve()).as_posix()
            if rel.startswith(("images/", "labels/")) and len(Path(rel).parts) >= 3:
                consumed.append({"split": Path(rel).parts[1], "relative_path": rel,
                                 "sha256": proof["file_sha256"], "size": proof["size_bytes"]})
    consumed.sort(key=lambda r:(r["split"],r["relative_path"]))
    consumed_sha = hashlib.sha256(json.dumps(consumed,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    checks = {key: actual.get(key) == snapshot.get(key) if key in snapshot and snapshot[key] is not None else None
              for key in ("split_sha256", "manifest_sha256", "data_yaml_sha256")}
    checks["consumed_files_match_fingerprint"] = consumed_sha == actual.get("split_sha256")
    checks["consumed_manifests_unchanged"] = all(file_sha(root / r["name"]) == r["sha256"] for r in actual.get("manifests", []))
    return {"path": str(root.resolve()), "dataset_id": snapshot.get("dataset_id") or actual.get("dataset_id"),
            "current_fingerprint": actual, "snapshot_matches": checks, "summary": summaries,
            "records": rows, "source_inventory": inventory, "cross_split": conflicts,
            "annotation_contract": {"names": cfg.get("names"), "kpt_shape": cfg.get("kpt_shape"), "nc": cfg.get("nc", len(cfg["names"]) if cfg.get("names") is not None else None)},
            "augmentation": {k: v for k, v in augment.items() if k != "generated_files"},
            "status": "CONFLICT" if any(v is False for v in checks.values()) else "VERIFIED" if all(v is True for v in checks.values()) else "METADATA_ONLY",
            "proof": proofs, "upstream": "UNKNOWN"}


def cohort(path):
    payload = json_file(path)
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("members"), list):
        records = payload["members"]
    elif isinstance(payload, dict) and isinstance(payload.get("images"), dict):
        records = list(payload["images"].values())
    elif isinstance(payload, dict) and isinstance(payload.get("exposures"), list):
        records = payload["exposures"]
    else:
        raise ValueError("Unsupported cohort manifest: " + str(path))
    values = []
    for r in records:
        sha = r.get("sha256") or r.get("source_file_sha256") or r.get("photo_sha256")
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Cohort record without exact source SHA")
        values.append({"sha256": sha, "file": r.get("file") or r.get("original_name") or r.get("source_relative_path")})
    return {"name": Path(path).parent.name + "/" + Path(path).name, "records": values,
            "proof": source(path), "status": "METADATA_ONLY", "unit": "original scene identity in manifest"}


def build_audit(runs, *, cohorts=(), progress=None):
    results, datasets = [], {}
    for index, value in enumerate(runs):
        run = _run_like_dict(value)
        if progress:
            progress(f"Run {index + 1}/{len(runs)}: {run.get('id')}")
        report = inspect_run(run)
        report["source_run"] = run
        key = str(run.get("dataset_path") or "")
        if key and key not in datasets:
            datasets[key] = audit_dataset(key, role=run.get("training_target") or ("plate" if report["requested"].get("task") == "pose" else "char"),
                                         snapshot=run.get("training_dataset_snapshot") or {})
        report["dataset_audit_key"] = key
        results.append(report)
    populations = [cohort(p) for p in cohorts]
    for path, data in datasets.items():
        populations.append({"name": data["dataset_id"] or path, "status": data["source_inventory"]["status"],
                            "records": data["source_inventory"]["source_scene_hashes"]})
    overlaps = []
    for i, left in enumerate(populations):
        for right in populations[i + 1:]:
            common = sorted({r["sha256"] for r in left["records"]} & {r["sha256"] for r in right["records"]})
            overlaps.append({"left": left["name"], "right": right["name"], "exact_source_overlap": len(common),
                             "shared_sha256": common, "unit": "source scene identity",
                             "status": "VERIFIED_MANIFEST_COMPARISON",
                             "scope": "declared source identities; not universal near-duplicate or upstream proof"})
    comparisons = []
    for i, a in enumerate(results):
        for b in results[i + 1:]:
            if a["training_target"] != b["training_target"]:
                continue
            fields = {"dataset_split_sha": ((datasets.get(a["dataset_audit_key"], {}).get("current_fingerprint") or {}).get("split_sha256"),
                                            (datasets.get(b["dataset_audit_key"], {}).get("current_fingerprint") or {}).get("split_sha256")),
                      "input_checkpoint_sha": (a["input_checkpoint"]["sha256"], b["input_checkpoint"]["sha256"]),
                      "epochs_executed": (a["epochs_executed"], b["epochs_executed"]),
                      "effective_optimizer": (a["effective"]["optimizer"], b["effective"]["optimizer"]),
                      "effective_lr0": (a["effective"]["lr0"], b["effective"]["lr0"])}
            for key in ("seed", "imgsz", "batch", "mosaic", "hsv_h", "hsv_s", "hsv_v", "fliplr", "translate", "scale", "amp"):
                fields[key] = a["requested"].get(key), b["requested"].get(key)
            for key, (v1, v2) in fields.items():
                comparisons.append({"left_run": a["run_id"], "right_run": b["run_id"], "parameter": key,
                                    "left": v1, "right": v2,
                                    "comparison": "UNKNOWN" if v1 is None or v2 is None else "SAME" if v1 == v2 else "DIFFERENT"})
    return {"schema": "alpr.native_training_audit.v1", "analyzed_at": datetime.now(timezone.utc).isoformat(),
            "code_sha256": {name: file_sha(Path(__file__).with_name(name)) for name in ("evidence_audit.py", "run_evidence.py", "model_provenance.py", "source_inventory.py")},
            "runs": results, "datasets": datasets, "populations": populations,
            "overlaps": overlaps, "comparisons": comparisons, "inference_performed": False}


def _write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def export_audit(report, output_root):
    output = Path(output_root) / ("training_evidence_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    protected = [Path(r["source_run"][key]).resolve() for r in report["runs"]
                 for key in ("output_dir", "dataset_path") if r["source_run"].get(key)]
    if any(Path(output_root).resolve().is_relative_to(p) for p in protected):
        raise ValueError("Export inside a historical run/dataset is forbidden")
    proofs = {}
    for run in report["runs"]:
        for p in run["proof"] + [run["effective"]["proof"], *run["best"]["proof"].values()]:
            proofs[p["source_path"]] = p
    for data in report["datasets"].values():
        for p in data["proof"]:
            proofs[p["source_path"]] = p
    for pop in report["populations"]:
        if pop.get("proof"):
            proofs[pop["proof"]["source_path"]] = pop["proof"]
    for p in proofs.values():
        if file_sha(p["source_path"]) != p["file_sha256"]:
            raise ValueError("Evidence changed before export: " + p["source_path"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    models = []
    for r in report["runs"]:
        models.append({"run_id": r["run_id"], "name": r["name"], "dataset_id": r["dataset_id"], "parent_run_id": r["parent_run_id"],
                       "best_epoch": r["best"]["best_epoch"], "best_epoch_status": r["best"]["status"],
                       "historical_best_epoch": r["historical_best_epoch"], "conflict": r["best_epoch_conflict"],
                       "epochs_executed": r["epochs_executed"], "requested": r["requested"], "effective": r["effective"],
                       "input_checkpoint": r["input_checkpoint"], "output_checkpoint": r["output_checkpoint"]})
        # Existing native curves and raw CSV; never substitute synthetic training history.
        root = Path(r["source_run"]["output_dir"])
        dest = output / "curves" / (str(r["run_id"]) + "_" + file_sha(root / "train/results.csv")[:10] if (root / "train/results.csv").is_file() else uuid.uuid4().hex)
        dest.mkdir(parents=True)
        for relative in ("train/results.csv", "plots/results_metrics_from_csv.png", "plots/train_val_losses_from_csv.png", "train/results.png"):
            p = root / relative
            if p.is_file():
                shutil.copyfile(p, dest / p.name)
                proofs[str(p.resolve())] = source(p)
    _write_csv(output / "models.csv", models)
    _write_csv(output / "datasets.csv", [{"dataset_id": d["dataset_id"], **r} for d in report["datasets"].values() for r in d["summary"]])
    _write_csv(output / "dataset_records.csv", [{"dataset_id": d["dataset_id"], **r} for d in report["datasets"].values() for r in d["records"]])
    _write_csv(output / "cross_split.csv", [{"dataset_id": d["dataset_id"], **r} for d in report["datasets"].values() for r in d["cross_split"]])
    _write_csv(output / "comparisons.csv", report["comparisons"])
    _write_csv(output / "overlaps.csv", report["overlaps"])
    _write_csv(output / "source_manifest.csv", list(proofs.values()))
    (output / "README.md").write_text("# Natywny audyt treningów Z4\n\nDane obliczone z istniejących źródeł; bez inferencji. "
        "audit.json zawiera rekordy i dowody; models/datasets/comparisons/overlaps.csv są ich projekcjami. "
        "UNKNOWN i puste wartości nie oznaczają zera. Metadane domen realnych scen i dane upstream mogą być nieznane. "
        "Exact SHA nie certyfikuje braku podobnych klatek. Profile DAY/NIGHT opisują augmentację, nie potwierdzają domeny oryginałów.\n",
        encoding="utf-8")
    return output
