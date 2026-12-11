import hashlib
import pickle
import zipfile
from pathlib import Path
from unittest.mock import patch
import pytest
from auto_annotation_tool.training.run_evidence import (
    matched_checkpoint_epoch, effective_optimizer, inspect_run, checkpoint_scalars)
from auto_annotation_tool.training.model_provenance import build_checkpoint_metric_summary


def fixture(tmp_path, *, duplicate=False):
    output = tmp_path / "run"
    weights = output / "train/weights/best.pt"
    weights.parent.mkdir(parents=True)
    metrics = {"metrics/mAP50(B)": .8, "metrics/mAP50-95(B)": .6, "val/box_loss": 1.2}
    with zipfile.ZipFile(weights, "w") as z:
        z.writestr("model/data.pkl", pickle.dumps({"epoch": -1, "version": "fixture",
                                                  "train_metrics": metrics}, protocol=2))
    (output / "train/results.csv").write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss\n"
        "1,0.8,0.6,1.2\n" + ("2,0.8,0.6,1.2\n" if duplicate else "2,0.9,0.5,1.5\n"))
    (output / "train/args.yaml").write_text("task: detect\noptimizer: auto\nlr0: 0.123\n")
    (output / "_ipc").mkdir()
    (output / "_ipc/worker_stdout.log").write_text(
        "optimizer: 'optimizer=auto' found, ignoring 'lr0=0.123'\n"
        "optimizer: AdamW(lr=0.00025, momentum=0.9) with parameter groups\n"
        "EarlyStopping: Training stopped early. Best results observed at epoch 1\n")
    return {"id": "fixture", "output_dir": str(output), "best_weights": str(weights),
            "output_checkpoint_snapshot": {"best_epoch": 2, "best_epoch_source": "metrics_history",
                 "best_checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()},
            "metrics_history": [{"epoch": 1, "map50": .8}, {"epoch": 2, "map50": .9}]}


def test_native_checkpoint_match_beats_final_callback_without_loading_torch(tmp_path):
    run = fixture(tmp_path)
    original = pickle.dumps(run)
    with patch("auto_annotation_tool.training.model_provenance._checkpoint_completed_epoch",
               side_effect=AssertionError("must not load checkpoint")):
        value = build_checkpoint_metric_summary(run)
    assert value["best_epoch"] == 1
    assert value["best_epoch_conflict"]
    assert value["best_map50"] == .8
    assert pickle.dumps(run) == original


def test_real_log_separates_requested_optimizer_and_lr(tmp_path):
    value = inspect_run(fixture(tmp_path))
    assert value["requested"]["optimizer"] == "auto"
    assert value["requested"]["lr0"] == .123
    assert value["effective"]["optimizer"] == "AdamW"
    assert value["effective"]["lr0"] == .00025
    assert value["epochs_executed"] == 2
    assert value["best"]["best_epoch"] == 1


def test_ambiguous_match_is_unknown_not_last_epoch(tmp_path):
    run = fixture(tmp_path, duplicate=True)
    with patch("auto_annotation_tool.training.model_provenance._checkpoint_completed_epoch",
               side_effect=AssertionError("must not fall through")):
        value = build_checkpoint_metric_summary(run)
    assert value["best_epoch"] is None
    assert inspect_run(run)["best"]["status"] == "UNKNOWN"


def test_mismatched_checkpoint_rejects_epoch(tmp_path):
    run = fixture(tmp_path)
    value = matched_checkpoint_epoch(run["best_weights"],
        Path(run["output_dir"]) / "train/results.csv", expected_sha="0" * 64)
    assert value["best_epoch"] is None
    assert value["reason"] == "CHECKPOINT_SHA_MISMATCH"


def test_missing_log_and_csv_are_not_zero(tmp_path):
    assert effective_optimizer(tmp_path / "missing")["lr0"] is None
    value = matched_checkpoint_epoch(tmp_path / "none.pt", tmp_path / "none.csv")
    assert value["best_epoch"] is None and value["status"] == "UNKNOWN"


def test_multiple_effective_optimizers_are_unknown(tmp_path):
    p = tmp_path / "worker.log"
    p.write_text("optimizer: SGD(lr=0.01, momentum=0.9)\noptimizer: AdamW(lr=0.001, momentum=0.9)\n")
    assert effective_optimizer(p)["optimizer"] is None


def test_static_parser_never_executes_pickle_reduce(tmp_path):
    class Payload:
        def __reduce__(self):
            return (eval, ("__import__('builtins').exec('raise AssertionError()')",))
    p = tmp_path / "model.pt"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x/data.pkl", pickle.dumps({"payload": Payload(), "train_metrics": {"a": .1, "b": .2}}, protocol=2))
    assert checkpoint_scalars(p)["metrics"] == {"a": .1, "b": .2}


def test_duplicate_pickle_members_rejected(tmp_path):
    p = tmp_path / "model.pt"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("a/data.pkl", b"x")
        z.writestr("b/data.pkl", b"x")
    assert checkpoint_scalars(p)["status"] == "UNKNOWN"



def test_log_non_utf8_prefix_does_not_hide_ascii_optimizer_evidence(tmp_path):
    path=tmp_path/"worker.log"
    path.write_bytes(b"legacy \xea\noptimizer: AdamW(lr=0.00025, momentum=0.9)\n")
    assert effective_optimizer(path)["lr0"]==.00025
