"""Read-only evidence from a saved training run. Never loads a model or unpickles."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import pickletools
import re
import zipfile
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
import os

SCHEMA = "alpr.training_run_evidence.v1"
MAX_PICKLE = 32 * 1024 * 1024
MAX_TEXT = 64 * 1024 * 1024
_HASH_SESSION = ContextVar('training_evidence_hash_session', default=None)


@contextmanager
def hash_session():
    """Deduplicate stable files inside one operation, never across user operations."""
    existing = _HASH_SESSION.get()
    if existing is not None:
        yield existing
        return
    state = dict(cache={}, reads=0, hits=0, bytes=0)
    token = _HASH_SESSION.set(state)
    try:
        yield state
    finally:
        _HASH_SESSION.reset(token)


def file_sha(path):
    path = Path(path)
    if not path.is_file():
        return None
    session = _HASH_SESSION.get()
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
    key = os.path.normcase(str(path.resolve()))
    if session is not None and session['cache'].get(key, (None,))[0] == signature:
        session['hits'] += 1
        return session['cache'][key][1]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if signature != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino):
        raise ValueError('SOURCE_CHANGED_DURING_HASH: ' + str(path))
    if session is not None:
        session['cache'][key] = (signature, digest)
        session['reads'] += 1
        session['bytes'] += stat.st_size
    return digest


def run_identity(run_like):
    from .model_provenance import _run_like_dict
    run = _run_like_dict(run_like)
    return (str(run.get('id') or run.get('run_id') or ''),
            os.path.normcase(str(Path(run.get('output_dir') or '.').resolve())))


def verified_run_parameters(run_like):
    """Checkpoint/CSV/args/log only. Does not enumerate or audit a dataset."""
    from .model_provenance import _run_like_dict, _safe_yaml
    run = _run_like_dict(run_like)
    if not run.get('output_dir'):
        raise ValueError('RUN_OUTPUT_MISSING')
    root = Path(run['output_dir'])
    with hash_session() as hashes:
        weights = resolve_checkpoint(run)
        checkpoint = weights['path'] or root/'__missing_checkpoint__'
        best = matched_checkpoint_epoch(checkpoint, root/'train/results.csv', expected_sha=weights['expected_sha256'])
        if weights['status'] != 'VERIFIED':
            best.update(status='UNKNOWN', best_epoch=None, reason='CHECKPOINT_IDENTITY_NOT_VERIFIED')
        result = dict(identity=run_identity(run), checkpoint=weights, best=best,
                      requested=_safe_yaml(root/'train/args.yaml'), requested_proof=source(root/'train/args.yaml'),
                      effective=effective_optimizer(root/'_ipc/worker_stdout.log'),
                      historical_best_epoch=(run.get('output_checkpoint_snapshot') or {}).get('best_epoch'))
        result['hashes'] = {k: hashes[k] for k in ('reads','hits','bytes')}
        return result


def source(path):
    path = Path(path).resolve()
    return {"source_path": str(path), "file_sha256": file_sha(path),
            "size_bytes": path.stat().st_size if path.is_file() else None}


def text(path, *, errors="strict"):
    path = Path(path)
    if not path.is_file():
        return ""
    if path.stat().st_size > MAX_TEXT:
        raise ValueError("Evidence text exceeds size limit: " + path.name)
    return path.read_text(encoding="utf-8-sig", errors=errors)


def csv_rows(path):
    return [{str(k).strip(): v.strip() for k, v in row.items() if k is not None}
            for row in csv.DictReader(text(path).splitlines())]


def checkpoint_scalars(path):
    """Static pickle opcode inspection. GLOBAL/REDUCE/BUILD are never executed."""
    result = {"metrics": {}, "version": None, "status": "UNKNOWN", "reason": "CHECKPOINT_UNAVAILABLE"}
    path = Path(path)
    if not path.is_file():
        return result
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [i for i in archive.infolist() if i.filename.endswith("/data.pkl") or i.filename == "data.pkl"]
            if len(entries) != 1 or entries[0].file_size > MAX_PICKLE:
                raise ValueError("Missing, duplicated or oversized checkpoint metadata")
            data = archive.read(entries[0])
        # Stream opcodes; no tensor storage read, no reconstruction of pickle objects.
        waiting_version = False
        collecting = False
        pending = None
        sections = 0
        memo_ops = {"BINPUT", "LONG_BINPUT", "MEMOIZE"}
        for op, arg, _ in pickletools.genops(data):
            if waiting_version:
                if op.name in memo_ops:
                    continue
                if op.name in {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"}:
                    result["version"] = arg
                waiting_version = False
            if not collecting:
                if arg == "version" and result["version"] is None:
                    waiting_version = True
                if arg == "train_metrics":
                    sections += 1
                    if sections != 1:
                        raise ValueError("Ambiguous checkpoint train_metrics")
                    collecting = True
                continue
            if op.name in memo_ops or op.name in {"EMPTY_DICT", "MARK"}:
                continue
            if op.name == "SETITEMS":
                collecting = False
                continue
            if op.name in {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"} and pending is None:
                pending = arg
            elif op.name in {"BINFLOAT", "FLOAT", "BININT", "BININT1", "BININT2", "INT"} and pending:
                value = float(arg)
                if not math.isfinite(value) or pending in result["metrics"]:
                    raise ValueError("Invalid checkpoint scalar")
                result["metrics"][pending] = value
                pending = None
            else:
                raise ValueError("Unsupported non-scalar train_metrics")
        if sections == 1 and result["metrics"] and not collecting and pending is None:
            result.update(status="VERIFIED", reason="STATIC_SCALAR_METADATA")
        else:
            result.update(reason="SCALAR_METRICS_MISSING")
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, RuntimeError) as exc:
        result.update(metrics={}, status="UNKNOWN", reason=str(exc))
    return result


def matched_checkpoint_epoch(checkpoint, results_csv, *, expected_sha=None):
    proof = {"checkpoint": source(checkpoint), "results_csv": source(results_csv)}
    result = {"best_epoch": None, "status": "UNKNOWN", "reason": "NO_UNIQUE_METRIC_MATCH",
              "matching_epochs": [], "proof": proof, "metrics": {}, "version": None}
    if expected_sha and proof["checkpoint"]["file_sha256"] != expected_sha:
        return {**result, "reason": "CHECKPOINT_SHA_MISMATCH"}
    inspected = checkpoint_scalars(checkpoint)
    result.update(metrics=inspected["metrics"], version=inspected["version"])
    rows = csv_rows(results_csv)
    if inspected["status"] != "VERIFIED" or not rows:
        return {**result, "reason": inspected["reason"] if not inspected["metrics"] else "RESULTS_CSV_MISSING"}
    columns = sorted(set(inspected["metrics"]) & set(rows[0]))
    # A single aggregate score is insufficient to identify saved weights.
    if len(columns) < 2:
        return {**result, "reason": "INSUFFICIENT_MATCHED_METRICS"}
    matches = set()
    for row in rows:
        try:
            epoch_value = float(row["epoch"])
            if not epoch_value.is_integer() or epoch_value <= 0:
                continue
            if all(math.isfinite(float(row[k])) and abs(float(row[k]) - inspected["metrics"][k]) <= 1e-6 for k in columns):
                matches.add(int(epoch_value))
        except (ValueError, TypeError, KeyError):
            continue
    result.update(matching_epochs=sorted(matches), matched_columns=columns)
    if len(matches) == 1:
        result.update(best_epoch=next(iter(matches)), status="VERIFIED", reason="CHECKPOINT_METRICS_MATCHED_TO_CSV")
    elif matches:
        result["reason"] = "AMBIGUOUS_METRIC_MATCH"
    return result


def effective_optimizer(log):
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
             for line in text(log, errors="replace").splitlines() if "optimizer:" in line or "EarlyStopping:" in line or "epochs completed" in line]
    matches = {tuple(m.groups()) for line in lines
               for m in [re.search(r"optimizer:\s+([A-Za-z0-9_]+)\(lr=([0-9.eE+-]+),\s*momentum=([0-9.eE+-]+)\)", line)] if m}
    value = next(iter(matches)) if len(matches) == 1 else None
    return {"optimizer": value[0] if value else None, "lr0": float(value[1]) if value else None,
            "momentum": float(value[2]) if value else None, "status": "VERIFIED" if value else "UNKNOWN",
            "reason": "ORIGINAL_WORKER_LOG" if value else "NO_UNIQUE_OPTIMIZER_LOG",
            "log_lines": lines, "proof": source(log)}


def resolve_checkpoint(run, *, input_weights=False):
    snap = run.get("input_checkpoint_snapshot" if input_weights else "output_checkpoint_snapshot") or {}
    expected = snap.get("sha256") if input_weights else (snap.get("best_checkpoint_sha256") or (snap.get("best") or {}).get("sha256"))
    value = run.get("base_model" if input_weights else "best_weights") or ""
    candidates = [Path(value)] if value else []
    if input_weights:
        if snap.get("path_hint"):
            candidates.append(Path(snap["path_hint"]))
        if snap.get("name"):
            candidates.append(Path(__file__).resolve().parents[2] / Path(snap["name"]).name)
    output = Path(run["output_dir"]) if run.get("output_dir") else None
    if output:
        if not input_weights:
            candidates.append(output / "train/weights/best.pt")
        # Bounded lookup in the model registry associated with this run.
        for parent in list(output.parents)[:3]:
            registry = parent / "6_models/trained"
            if registry.is_dir() and re.fullmatch(r"[A-Za-z0-9_-]+", str(run.get("id", ""))):
                candidates.extend(registry.glob("*/" + str(run["id"]) + "*.pt"))
                candidates.extend(registry.glob("*/*_" + str(run["id"]) + "_*.pt"))
    checked = []
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        digest = file_sha(path)
        checked.append({"path": str(path.resolve()), "sha256": digest})
        if expected and digest == expected:
            return {"path": str(path.resolve()), "sha256": digest, "expected_sha256": expected,
                    "status": "VERIFIED", "candidates": checked}
        if not expected and len(checked) == 1:
            # Preserve availability without inventing historical identity.
            available = {"path": str(path.resolve()), "sha256": digest, "expected_sha256": None,
                         "status": "METADATA_ONLY", "candidates": checked}
    if not expected and checked:
        return available
    return {"path": None, "sha256": None, "expected_sha256": expected, "status": "UNKNOWN", "candidates": checked}


def inspect_run(run_like):
    from .model_provenance import _run_like_dict, _safe_yaml
    run = _run_like_dict(run_like)
    output = Path(run["output_dir"]) if run.get("output_dir") else None
    if output is None:
        raise ValueError("Run has no output directory")
    args_path, results = output / "train/args.yaml", output / "train/results.csv"
    requested = _safe_yaml(args_path)
    rows = csv_rows(results)
    weights = resolve_checkpoint(run)
    checkpoint = weights["path"] or output / "__missing_checkpoint__"
    best = matched_checkpoint_epoch(checkpoint, results, expected_sha=weights["expected_sha256"])
    historical = (run.get("output_checkpoint_snapshot") or {}).get("best_epoch")
    history_proof = None
    for history in (output.parent / "training_history.json", output.parent.parent / "training_history.json"):
        if history.is_file():
            saved = json.loads(text(history)).get("runs", {}).get(run.get("id"))
            if saved and saved.get("output_checkpoint_snapshot") == run.get("output_checkpoint_snapshot"):
                history_proof = {**source(history), "record_key": str(run.get("id")),
                                 "status": "VERIFIED_SNAPSHOT_ORIGIN"}
                break
    try:
        executed = len({int(r["epoch"]) for r in rows}) if rows else None
    except (ValueError, KeyError):
        executed = None
    return {"schema": SCHEMA, "run_id": run.get("id"), "name": run.get("name"),
            "dataset_id": (run.get("training_dataset_snapshot") or {}).get("dataset_id"),
            "dataset_path": run.get("dataset_path"), "parent_run_id": run.get("parent_run_id") or None,
            "training_target": run.get("training_target"), "requested": requested,
            "effective": effective_optimizer(output / "_ipc/worker_stdout.log"),
            "epochs_executed": executed, "best": best, "historical_best_epoch": historical,
            "best_epoch_conflict": historical is not None and best["best_epoch"] is not None and historical != best["best_epoch"],
            "output_checkpoint": weights, "input_checkpoint": resolve_checkpoint(run, input_weights=True),
            "curves": rows, "history_proof": history_proof, "proof": [source(args_path), source(results)] + ([history_proof] if history_proof else []), "unit": "training run",
            "unknown": ["upstream_training_data", "real_scene_domain_without_tags"]}
