"""Client-side snapshot builder using native ALPR source/ancestry validation.

This module loads application code only on an explicit preparation request.
It is never imported by the idle daemon.
"""
from __future__ import annotations

from pathlib import Path
import json

from .common import atomic_bytes, atomic_json, digest, read_json, sha256


def snapshot_protection(workspace):
    """Keep native train-only reservations distinct from train+val protection."""
    from auto_annotation_tool.registry.source_purpose import current_store
    store = current_store(workspace)
    blocked = store.blocked()
    final = set()
    if store.database.db_path.is_file():
        with store.database.read_connection() as connection:
            final = {row[0] for row in connection.execute(
                "SELECT si.canonical_sha256 FROM reservations r JOIN source_images si USING(source_image_id) "
                "JOIN evaluation_tracks t USING(track_id) WHERE r.active=1 "
                "AND (t.name LIKE '%FINAL500%' OR t.track_id LIKE '%FINAL500%')") if row[0]}
            if final:
                final = store._closure(final, store._relations(connection))
    return dict(blocked_train=sorted(blocked["train"]), blocked_val=sorted(blocked["val"]),
                blocked_transfer=sorted(blocked["val"] | final))


def prepare_dataset(root, destination, *, target, workspace, transfer=True,dynamic_source_proof=None):
    import yaml
    from auto_annotation_tool.registry.source_purpose import require_dataset_allowed, current_store
    from auto_annotation_tool.training.source_inventory import build_source_inventory, _resolve_scene, IMAGE_SUFFIXES
    root = Path(root).resolve()
    destination = Path(destination)
    require_dataset_allowed(root, workspace=workspace)
    inventory = build_source_inventory(root, role=target)
    if transfer and inventory["status"] != "complete":
        raise ValueError("Nie potwierdzono pochodzenia wszystkich fotografii/wycinków. Uzupełnij istniejący manifest źródeł przed transferem.")
    protection = snapshot_protection(workspace)
    # No protected source or derivative is transported, including test inputs.
    protected = set(protection["blocked_transfer"])
    sources_to_use = {r["sha256"] for r in inventory["source_scene_hashes"] if set(r["splits"]) & {"train", "val"}}
    artifacts_to_use = {r["sha256"] for r in inventory["artifact_hashes"] if r["split"] in ("train", "val")}
    if transfer and (sources_to_use | artifacts_to_use) & protected:
        raise ValueError("Dataset treningowy zawiera materiał zarezerwowany lub jego pochodną. Transfer zablokowany.")
    cfg = yaml.safe_load((root / "data.yaml").read_text("utf-8-sig"))
    data_root = (root / str(cfg.get("path") or ".")).resolve()
    rows = {}
    for name in ("metadata_manifest.json", "split_assignment_manifest.json", "scene_split_assignment.json"):
        for row in (read_json(root / name, {}) or {}).get("items", []):
            if row.get("image_path"):
                rows.setdefault((root / row["image_path"]).resolve(), []).append(row)
    for row in (read_json(root / "augmentation_manifest.json", {}) or {}).get("generated_files", []):
        rows.setdefault((root / row["image"]).resolve(), []).append({"source_image": row["source_image"], "_derived_artifact": True})
    files, sources, local_files, metadata = [], [], {}, []

    def add(path, relative):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Zasób datasetu wychodzi poza jego katalog: " + relative)
        before = path.stat()
        h = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Dataset zmienił się w czasie przygotowania transferu.")
        files.append(dict(path=relative, sha256=h, size=after.st_size))
        local_files[h] = str(path)
        return h

    for split in ("train", "val"):
        raw = cfg.get(split)
        if not isinstance(raw, str):
            raise ValueError("Wybierz natywny wariant Z4 z katalogami train i val.")
        folder = (data_root / raw).resolve()
        if not folder.is_dir() or not folder.is_relative_to(root):
            raise ValueError("Brak lokalnego katalogu splitu: " + split)
        image_paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not image_paths:
            raise ValueError("Pusty split " + split)
        for image in image_paths:
            rel = image.relative_to(folder).as_posix()
            new_name = f"images/{split}/{rel}"
            h = add(image, new_name)
            text = str(image)
            separator = "\\" if "\\" in text else "/"
            label = Path(text.rsplit(separator + "images" + separator, 1)[0] + separator + "labels" + separator + text.rsplit(separator + "images" + separator, 1)[1]).with_suffix(".txt") if separator + "images" + separator in text else None
            if transfer and (label is None or not label.is_file()):
                raise ValueError("Brak jawnego pliku etykiet (także dla pustego obrazu): " + str(image))
            if label is not None and label.is_file():
                add(label, f"labels/{split}/{Path(rel).with_suffix('.txt').as_posix()}")
            from auto_annotation_tool.synthetic_plates.provenance import resolve_procedural
            procedural = resolve_procedural(image.resolve(),root=root,rows=rows)
            source = procedural["sha256"] if procedural else _resolve_scene(image.resolve(), root=root, rows=rows, role="character" if target == "char" else "plate")
            if transfer and (not source or {h, source} & protected):
                raise ValueError("Niepotwierdzone lub chronione źródło: " + new_name)
            sources.append(dict(path=new_name, sha256=h, source_sha256=source, ancestry=[source], split=split,
                                source_kind="procedural" if procedural else "photograph",
                                **({"procedural_root":procedural} if procedural else {})))
            old = (rows.get(image.resolve()) or [{}])[0]
            row = dict(old, image_path=new_name, image_sha256=h, split=split)
            if procedural:
                row["procedural_root"]=procedural
                row.pop("source_image_sha256",None)
            else:
                row["source_image_sha256"]=source
            row.pop("source_image", None)  # external local hint, never a worker dependency
            metadata.append(row)
    destination.mkdir(parents=True, exist_ok=True)
    if dynamic_source_proof:
        from .dynamic_mz import transport_inventory
        inventory=transport_inventory(inventory,dynamic_source_proof)
    # Ultralytics resolves a YAML without 'path' relative to that YAML file.
    execution_cfg = {key: cfg[key] for key in ("names", "nc", "kpt_shape", "flip_idx") if key in cfg}
    execution_cfg.update(train="images/train", val="images/val")
    generated = {
        "data.yaml": yaml.safe_dump(execution_cfg, allow_unicode=True, sort_keys=False).encode(),
        "metadata_manifest.json": json.dumps(dict(schema="alpr.worker.dataset_metadata.v1", items=metadata), ensure_ascii=False).encode(),
        "source_inventory.json": json.dumps(inventory, ensure_ascii=False).encode(),
        "source_data.yaml": (root / "data.yaml").read_bytes(),
    }
    for name, data in generated.items():
        path = destination / name
        atomic_bytes(path, data)
        h = sha256(path)
        files.append(dict(path=name, sha256=h, size=len(data))); local_files[h] = str(path)
    result = dict(schema="alpr.worker.dataset.v1", files=sorted(files, key=lambda x: x["path"]), sources=sources,
        original_dataset_name=root.name, excluded_splits=["test"],
        original_inventory=inventory, protection=dict(status="checked" if transfer else "native_local_validation", unresolved_sources=inventory["unresolved_source_count"],
            mechanism="SourcePurposeStore closure + require_dataset_allowed + build_source_inventory",
            **protection))
    result["sha256"] = digest(result)
    atomic_json(destination / "manifest.json", result)
    return result, local_files

