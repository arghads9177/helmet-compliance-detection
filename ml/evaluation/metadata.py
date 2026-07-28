"""Assemble a `artifacts/experiment_results/<round>/metadata.json` record from a training
round's checkpoint directory, per `assets/templates` conventions (model name/version,
dataset, hyperparameters, metrics, exports).

One round's promotion is `build_metadata(...)` + `write_metadata(...)`; Round 2 reuses both
functions unchanged, pointed at `artifacts/checkpoints/round2/` and a new `round_name`.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

MODEL_NAME = "helmet-detector"


def _read_test_metrics(checkpoint_dir: Path) -> dict:
    return json.loads((checkpoint_dir / "test_metrics.json").read_text())


def _read_train_args(checkpoint_dir: Path) -> dict:
    return yaml.safe_load((checkpoint_dir / "args.yaml").read_text())


def build_metadata(
    checkpoint_dir: Path,
    dataset_info_path: Path,
    round_name: str,
    status: str,
    git_commit: str,
    exports: list[str],
    notes: str,
    training_date: str,
    targets_report=None,
    processed_dir: str = "data/processed",
) -> dict:
    """`status` is "provisional" (pipeline-validated, not yet trained on the full target
    domain -- e.g. Round 1 before mobile-recording data exists) or "final" (meets or has
    a documented waiver for every Phase 0 target). `targets_report` is an optional
    `ml.evaluation.targets.TargetsReport`."""
    test_metrics = _read_test_metrics(checkpoint_dir)
    train_args = _read_train_args(checkpoint_dir)
    dataset_info = json.loads(dataset_info_path.read_text())

    no_helmet = test_metrics["per_class"]["no_helmet"]
    helmet = test_metrics["per_class"]["helmet"]
    per_split = dataset_info["counts"]["per_split"]

    metadata = {
        "model_name": MODEL_NAME,
        "version": round_name,
        "status": status,
        "task": "object-detection",
        "architecture": "yolo11n",
        "base_weights": train_args.get("model", "yolo11n.pt"),
        "training_date": training_date,
        "trained_by": "user (Colab T4)",
        "git_commit": git_commit,
        "dataset": {
            "name": dataset_info["dataset_version"],
            "version": dataset_info["dataset_version"],
            "location": f"{processed_dir}/ (see dataset.yaml)",
            "processed_dir": processed_dir,
            "num_train_images": per_split["train"]["images"],
            "num_val_images": per_split["val"]["images"],
            "num_test_images": per_split["test"]["images"],
            "classes": ["helmet", "no_helmet"],
        },
        "hyperparameters": {
            "epochs": train_args.get("epochs"),
            "batch_size": train_args.get("batch"),
            "img_size": train_args.get("imgsz"),
            "lr0": train_args.get("lr0"),
            "seed": train_args.get("seed"),
            "patience": train_args.get("patience"),
        },
        "metrics": {
            "eval_set": f"{dataset_info['dataset_version']}/test",
            "mAP50": test_metrics["mAP50"],
            "mAP50-95": test_metrics["mAP50_95"],
            "helmet_precision": helmet["precision"],
            "helmet_recall": helmet["recall"],
            "no_helmet_precision": no_helmet["precision"],
            "no_helmet_recall": no_helmet["recall"],
        },
        "exports": exports,
        "notes": notes,
    }

    if targets_report is not None:
        metadata["targets_met"] = {
            check.name: check.met for check in targets_report.checks
        }
        metadata["targets_all_met"] = targets_report.all_met

    return metadata


def find_latest_metadata(experiment_results_dir: Path) -> dict | None:
    """The currently-promoted version's metadata.json -- whichever `<version>/metadata.json`
    under `experiment_results_dir` has the newest mtime, since `write_metadata` writes it
    at the same time `promote_model.py` copies that version's weights into `ml/models/`.
    Used by api-services' health/status endpoints and by any test that needs to know
    which dataset the currently-promoted model actually corresponds to (different
    versions are not interchangeable -- e.g. `helmet-dataset-v3`'s head-level boxes vs
    `helmet-dataset-v2`'s full-person boxes)."""
    candidates = sorted(
        experiment_results_dir.glob("*/metadata.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None
    return json.loads(candidates[0].read_text())


def write_metadata(metadata: dict, experiment_results_dir: Path, round_name: str) -> Path:
    out_dir = experiment_results_dir / round_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metadata.json"
    out_path.write_text(json.dumps(metadata, indent=2) + "\n")
    logger.info("Wrote %s", out_path)
    return out_path
