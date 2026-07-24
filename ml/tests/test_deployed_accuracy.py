from pathlib import Path

from PIL import Image

from ml.evaluation.deployed_accuracy import (
    Detection,
    run_deployed_accuracy_validation,
)
from ml.preprocessing.relabel_person_boxes import Box


def _write_image(path: Path, width: int = 100, height: int = 100) -> None:
    Image.new("RGB", (width, height)).save(path)


def _write_yolo_label(path: Path, class_id: int, cx: float, cy: float, w: float, h: float) -> None:
    path.write_text(f"{class_id} {cx} {cy} {w} {h}\n")


def test_perfect_predictions_yield_precision_and_recall_of_one(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    _write_image(images_dir / "a.jpg")
    _write_yolo_label(labels_dir / "a.txt", class_id=1, cx=0.5, cy=0.5, w=0.4, h=0.4)

    def predict_fn(image_path):
        return [Detection(class_id=1, box=Box(30, 30, 70, 70), conf=0.9)]

    report = run_deployed_accuracy_validation(predict_fn, images_dir, labels_dir, iou_threshold=0.5)

    assert report.images_evaluated == 1
    no_helmet = report.per_class["no_helmet"]
    assert no_helmet.precision == 1.0
    assert no_helmet.recall == 1.0
    assert report.per_class["helmet"].true_positives == 0


def test_missed_detection_lowers_recall_not_precision(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    _write_image(images_dir / "a.jpg")
    _write_yolo_label(labels_dir / "a.txt", class_id=1, cx=0.5, cy=0.5, w=0.4, h=0.4)

    def predict_fn(image_path):
        return []

    report = run_deployed_accuracy_validation(predict_fn, images_dir, labels_dir, iou_threshold=0.5)

    no_helmet = report.per_class["no_helmet"]
    assert no_helmet.recall == 0.0
    assert no_helmet.false_negatives == 1
    assert no_helmet.false_positives == 0


def test_misclassification_counts_as_fp_for_predicted_and_fn_for_true_class(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    _write_image(images_dir / "a.jpg")
    _write_yolo_label(labels_dir / "a.txt", class_id=1, cx=0.5, cy=0.5, w=0.4, h=0.4)

    def predict_fn(image_path):
        return [Detection(class_id=0, box=Box(30, 30, 70, 70), conf=0.9)]

    report = run_deployed_accuracy_validation(predict_fn, images_dir, labels_dir, iou_threshold=0.5)

    assert report.per_class["helmet"].false_positives == 1
    assert report.per_class["no_helmet"].false_negatives == 1


def test_no_ground_truth_and_no_predictions_gives_full_precision_and_recall(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    _write_image(images_dir / "a.jpg")

    report = run_deployed_accuracy_validation(lambda p: [], images_dir, labels_dir, iou_threshold=0.5)

    for acc in report.per_class.values():
        assert acc.precision == 1.0
        assert acc.recall == 1.0
