from datetime import datetime

import numpy as np

from ml.inference.predictor import Detection
from ml.postprocessing.evidence import draw_detections, render_evidence, save_evidence


def _frame():
    return np.zeros((100, 100, 3), dtype=np.uint8)


def _det(class_name="no_helmet"):
    return Detection(box=(10, 10, 50, 50), class_id=1, class_name=class_name, confidence=0.9)


def test_draw_detections_does_not_mutate_original_frame():
    frame = _frame()
    original = frame.copy()
    draw_detections(frame, [_det()])
    assert np.array_equal(frame, original)


def test_draw_detections_changes_pixels_within_box_region():
    frame = _frame()
    annotated = draw_detections(frame, [_det()])
    assert not np.array_equal(annotated, frame)


def test_render_evidence_returns_distinct_annotated_and_original():
    frame = _frame()
    annotated, original = render_evidence(frame, [_det()], datetime(2026, 7, 24, 14, 10, 25))
    assert np.array_equal(original, frame)
    assert not np.array_equal(annotated, original)


def test_save_evidence_writes_both_files(tmp_path):
    frame = _frame()
    annotated, original = render_evidence(frame, [_det()], datetime(2026, 7, 24, 14, 10, 25))
    annotated_path, original_path = save_evidence(annotated, original, tmp_path, event_id=3)
    assert annotated_path.exists()
    assert original_path.exists()
    assert "0003" in annotated_path.name
