"""Detection -> YOLO-label conversion for round-2 pre-annotation. No real model load
here -- ml/tests/test_predictor-equivalent coverage for Predictor itself already exists;
this only checks the shape translation this script adds on top of it."""
from ml.inference.predictor import Detection
from ml.preprocessing.relabel_person_boxes import Box, write_yolo_labels
from scripts.annotation.auto_label_heads import detections_to_classified


def test_detections_to_classified_preserves_class_and_box():
    detections = [
        Detection(box=(10.0, 20.0, 50.0, 80.0), class_id=0, class_name="helmet", confidence=0.9),
        Detection(box=(5.0, 5.0, 15.0, 25.0), class_id=1, class_name="no_helmet", confidence=0.4),
    ]

    classified = detections_to_classified(detections)

    assert classified == [
        ("helmet", Box(10.0, 20.0, 50.0, 80.0)),
        ("no_helmet", Box(5.0, 5.0, 15.0, 25.0)),
    ]


def test_no_detections_produces_empty_background_label(tmp_path):
    classified = detections_to_classified([])
    output_path = tmp_path / "empty.txt"

    write_yolo_labels(classified, img_width=100, img_height=100, output_path=output_path)

    assert output_path.read_text() == ""
