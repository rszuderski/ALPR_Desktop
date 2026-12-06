from pathlib import Path
import json
import hashlib
from unittest.mock import patch
import pytest
from auto_annotation_tool.training.evidence_audit import audit_dataset, build_audit, export_audit, cohort
from auto_annotation_tool.training.model_provenance import build_dataset_training_provenance
from test_training_run_evidence import fixture


def dataset(tmp_path):
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    (root / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plate\nkpt_shape: [4, 3]\n")
    for split in ("train", "val"):
        (root / "images" / split / "scene.jpg").write_bytes(b"same original")
        (root / "labels" / split / "scene.txt").write_text("0 0.5 0.5 0.2 0.1\n")
    (root / "images/train/aug.jpg").write_bytes(b"synthetic")
    (root / "labels/train/aug.txt").write_text("0 0.5 0.5 0.2 0.1\n")
    (root / "augmentation_manifest.json").write_text(json.dumps({"generated_files": [
        {"image": "images/train/aug.jpg", "source_image": "images/train/scene.jpg"}], "profile": {"brightness": .4}}))
    return root


def test_original_synthetic_counts_and_source_cross_split(tmp_path):
    root = dataset(tmp_path)
    snap = build_dataset_training_provenance(root, target="plate")
    result = audit_dataset(root, role="plate", snapshot=snap)
    assert result["status"] == "VERIFIED"
    assert len(result["cross_split"]) == 1
    assert result["cross_split"][0]["splits"] == ["train", "val"]
    train = [r for r in result["summary"] if r["split"] == "train"]
    assert [(r["kind"], r["files"], r["annotation_rows"]) for r in train] == [("original", 1, 1), ("synthetic", 1, 1)]
    assert result["annotation_contract"]["kpt_shape"] == [4, 3]


def test_missing_labels_produce_unknown_not_zero(tmp_path):
    root = dataset(tmp_path)
    (root / "labels/train/scene.txt").unlink()
    result = audit_dataset(root, role="plate", snapshot={})
    row = next(r for r in result["summary"] if r["split"] == "train" and r["kind"] == "original")
    assert row["annotation_rows"] is None
    assert row["missing_labels"] == 1 and row["status"] == "UNKNOWN"


def test_changed_dataset_is_conflict(tmp_path):
    root = dataset(tmp_path)
    snap = build_dataset_training_provenance(root, target="plate")
    (root / "images/train/scene.jpg").write_bytes(b"changed")
    result = audit_dataset(root, role="plate", snapshot=snap)
    assert result["status"] == "CONFLICT"


def test_native_export_and_cohort_overlap_without_model_load(tmp_path):
    run = fixture(tmp_path)
    root = dataset(tmp_path)
    run.update(dataset_path=str(root), training_target="plate",
               training_dataset_snapshot=build_dataset_training_provenance(root, target="plate"))
    sha = hashlib.sha256(b"same original").hexdigest()
    a = tmp_path / "selection.json"; a.write_text(json.dumps([{"sha256": sha, "file": "one.jpg"}]))
    b = tmp_path / "material.json"; b.write_text(json.dumps({"images": {"one": {"source_file_sha256": sha}}}))
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*") if p.is_file()}
    with patch("auto_annotation_tool.config.get_torch_module", side_effect=AssertionError("No torch")):
        report = build_audit([run], cohorts=[a, b])
        dest = export_audit(report, tmp_path / "exports")
    assert report["overlaps"][0]["exact_source_overlap"] == 1
    assert json.loads((dest / "audit.json").read_text(encoding="utf-8"))["runs"][0]["best"]["best_epoch"] == 1
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in before.items())


def test_source_change_between_inspection_and_export_is_rejected(tmp_path):
    run = fixture(tmp_path)
    report = build_audit([run])
    Path(run["best_weights"]).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="changed"):
        export_audit(report, tmp_path / "exports")
    assert not (tmp_path / "exports").exists()


def test_unresolved_cohort_identity_rejected(tmp_path):
    p = tmp_path / "bad.json"; p.write_text('[{"file":"name_without_identity.jpg"}]')
    with pytest.raises(ValueError, match="source SHA"):
        cohort(p)




def test_empty_but_recorded_manifest_fingerprint_is_not_missing(tmp_path):
    root=dataset(tmp_path)
    (root/"augmentation_manifest.json").unlink()
    snap=build_dataset_training_provenance(root,target="plate")
    assert snap["manifest_sha256"]==""
    result=audit_dataset(root,role="plate",snapshot=snap)
    assert result["snapshot_matches"]["manifest_sha256"] is True
    assert result["status"]=="VERIFIED"
