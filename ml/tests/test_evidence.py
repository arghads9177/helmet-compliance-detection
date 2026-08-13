from datetime import datetime

import numpy as np

from ml.inference.predictor import Detection
from ml.postprocessing.evidence import draw_detections, render_evidence, save_evidence


def _frame():
    return np.zeros((100, 100, 3), dtype=np.uint8)


def _det(class_name="no_helmet", track_id=None):
    return Detection(box=(10, 10, 50, 50), class_id=1, class_name=class_name, confidence=0.9, track_id=track_id)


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


def test_save_evidence_uses_store_event_id_as_is(tmp_path):
    """API path (spec §24): the store's own EVTnnnn id is used verbatim, not reformatted
    as a zero-padded int, so filenames can never collide across camera reconnects the way
    a locally-restarting int counter did."""
    frame = _frame()
    annotated, original = render_evidence(frame, [_det()], datetime(2026, 7, 24, 14, 10, 25))
    annotated_path, original_path = save_evidence(annotated, original, tmp_path, event_id="EVT0003")
    assert annotated_path.name == "EVT0003_annotated.jpg"
    assert original_path.name == "EVT0003_original.jpg"


def test_draw_detections_default_signature_unchanged():
    """Phase 6 added `inactive`/`polygon_px`, both defaulted -- the CLI callers
    (ml/inference/image.py, ml/inference/video.py) predate zones/tracking and must keep
    working unmodified against the two-arg call."""
    frame = _frame()
    annotated = draw_detections(frame, [_det()])
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)


def test_draw_detections_draws_polygon_when_supplied():
    frame = _frame()
    polygon_px = np.array([[5, 5], [90, 5], [90, 90], [5, 90]], dtype=np.float32)
    without_polygon = draw_detections(frame, [])
    with_polygon = draw_detections(frame, [], polygon_px=polygon_px)
    assert not np.array_equal(with_polygon, without_polygon)


def test_draw_detections_inactive_boxes_are_distinguishable_from_active():
    """Muted grey + dashed edge for out-of-zone detections must actually render
    differently from an in-zone box at the same location, not just be a no-op."""
    frame = _frame()
    active_only = draw_detections(frame, [_det()])
    inactive_only = draw_detections(frame, [], inactive=[_det()])
    assert not np.array_equal(active_only, inactive_only)
    assert not np.array_equal(inactive_only, frame)


def test_draw_detections_appends_track_id_to_active_label():
    """Track id is drawn as part of the label text -- verified indirectly by confirming
    the two annotated frames (with vs without a track_id) differ, since label pixels
    aren't otherwise inspectable without an OCR dependency. Uses a larger frame than
    `_frame()` so the longer "#7"-suffixed label isn't clipped identically to the
    unsuffixed one at the canvas edge, which would mask the difference."""
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    box = (100, 100, 140, 140)
    without_track_id = draw_detections(
        frame, [Detection(box=box, class_id=1, class_name="no_helmet", confidence=0.9)]
    )
    with_track_id = draw_detections(
        frame, [Detection(box=box, class_id=1, class_name="no_helmet", confidence=0.9, track_id=7)]
    )
    assert not np.array_equal(without_track_id, with_track_id)
