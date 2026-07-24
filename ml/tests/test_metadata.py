import json

import pytest
import yaml

from ml.evaluation.metadata import build_metadata, write_metadata
from ml.evaluation.targets import check_targets


@pytest.fixture
def checkpoint_dir(tmp_path):
    d = tmp_path / "round1"
    d.mkdir()
    (d / "test_metrics.json").write_text(json.dumps({
        "round": 1,
        "mAP50": 0.893,
        "mAP50_95": 0.692,
        "per_class": {
            "helmet": {"precision": 0.869, "recall": 0.827, "AP50": 0.895},
            "no_helmet": {"precision": 0.911, "recall": 0.7905, "AP50": 0.890},
        },
    }))
    (d / "args.yaml").write_text(yaml.dump({
        "model": "yolo11n.pt", "epochs": 100, "batch": 16, "imgsz": 640,
        "lr0": 0.001, "seed": 42, "patience": 20,
    }))
    return d


@pytest.fixture
def dataset_info_path(tmp_path):
    p = tmp_path / "dataset_info.json"
    p.write_text(json.dumps({
        "dataset_version": "helmet-dataset-v2",
        "counts": {"per_split": {
            "train": {"images": 516}, "val": {"images": 65}, "test": {"images": 65},
        }},
    }))
    return p


def test_build_metadata_pulls_metrics_and_hyperparameters(checkpoint_dir, dataset_info_path):
    metadata = build_metadata(
        checkpoint_dir=checkpoint_dir,
        dataset_info_path=dataset_info_path,
        round_name="round1",
        status="provisional",
        git_commit="abc123",
        exports=["ml/models/best.pt"],
        notes="test run",
        training_date="2026-07-24",
    )
    assert metadata["version"] == "round1"
    assert metadata["architecture"] == "yolo11n"
    assert metadata["metrics"]["mAP50"] == 0.893
    assert metadata["metrics"]["no_helmet_recall"] == 0.7905
    assert metadata["hyperparameters"]["epochs"] == 100
    assert metadata["dataset"]["num_train_images"] == 516
    assert "targets_met" not in metadata


def test_build_metadata_records_targets_when_report_given(checkpoint_dir, dataset_info_path):
    test_metrics = json.loads((checkpoint_dir / "test_metrics.json").read_text())
    targets_report = check_targets(
        test_metrics, {"map50_min": 0.75, "no_helmet_precision_min": 0.80, "no_helmet_recall_min": 0.80}
    )
    metadata = build_metadata(
        checkpoint_dir=checkpoint_dir,
        dataset_info_path=dataset_info_path,
        round_name="round1",
        status="provisional",
        git_commit="abc123",
        exports=[],
        notes="test run",
        training_date="2026-07-24",
        targets_report=targets_report,
    )
    assert metadata["targets_all_met"] is False
    assert metadata["targets_met"]["no_helmet recall"] is False
    assert metadata["targets_met"]["mAP50 (overall)"] is True


def test_write_metadata_creates_versioned_file(tmp_path, checkpoint_dir, dataset_info_path):
    metadata = build_metadata(
        checkpoint_dir=checkpoint_dir,
        dataset_info_path=dataset_info_path,
        round_name="round1",
        status="provisional",
        git_commit="abc123",
        exports=[],
        notes="test run",
        training_date="2026-07-24",
    )
    out_path = write_metadata(metadata, tmp_path / "experiment_results", "round1")
    assert out_path == tmp_path / "experiment_results" / "round1" / "metadata.json"
    assert json.loads(out_path.read_text())["version"] == "round1"
