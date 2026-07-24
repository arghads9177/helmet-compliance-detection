from ml.evaluation.error_analysis import Detection, iou, load_yolo_detections, match_image
from ml.preprocessing.relabel_person_boxes import Box

HELMET, NO_HELMET = 0, 1


def _det(class_id, x1, y1, x2, y2, conf=1.0):
    return Detection(class_id=class_id, box=Box(x1, y1, x2, y2), conf=conf)


def test_iou_identical_boxes_is_one():
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == 1.0


def test_iou_disjoint_boxes_is_zero():
    a = Box(0, 0, 10, 10)
    b = Box(20, 20, 30, 30)
    assert iou(a, b) == 0.0


def test_iou_partial_overlap():
    a = Box(0, 0, 10, 10)
    b = Box(5, 0, 15, 10)
    # intersection 5x10=50, union 100+100-50=150
    assert iou(a, b) == 50 / 150


def test_match_image_correct_class_is_true_positive():
    preds = [_det(HELMET, 0, 0, 10, 10)]
    gts = [_det(HELMET, 0, 0, 10, 10)]
    result = match_image(preds, gts, iou_threshold=0.5)
    assert len(result.true_positives) == 1
    assert result.failure_count == 0


def test_match_image_wrong_class_is_misclassification_not_fp_and_fn():
    preds = [_det(NO_HELMET, 0, 0, 10, 10)]
    gts = [_det(HELMET, 0, 0, 10, 10)]
    result = match_image(preds, gts, iou_threshold=0.5)
    assert len(result.misclassifications) == 1
    assert result.false_positives == []
    assert result.false_negatives == []
    assert result.failure_count == 1


def test_match_image_unmatched_prediction_is_false_positive():
    preds = [_det(HELMET, 0, 0, 10, 10), _det(NO_HELMET, 50, 50, 60, 60)]
    gts = [_det(HELMET, 0, 0, 10, 10)]
    result = match_image(preds, gts, iou_threshold=0.5)
    assert len(result.true_positives) == 1
    assert len(result.false_positives) == 1
    assert result.false_positives[0].class_id == NO_HELMET


def test_match_image_unmatched_ground_truth_is_false_negative():
    preds = [_det(HELMET, 0, 0, 10, 10)]
    gts = [_det(HELMET, 0, 0, 10, 10), _det(NO_HELMET, 50, 50, 60, 60)]
    result = match_image(preds, gts, iou_threshold=0.5)
    assert len(result.true_positives) == 1
    assert len(result.false_negatives) == 1
    assert result.false_negatives[0].class_id == NO_HELMET


def test_match_image_below_iou_threshold_counts_as_fp_and_fn_not_match():
    preds = [_det(HELMET, 0, 0, 10, 10)]
    gts = [_det(HELMET, 6, 6, 16, 16)]  # low overlap
    result = match_image(preds, gts, iou_threshold=0.5)
    assert result.true_positives == []
    assert result.misclassifications == []
    assert len(result.false_positives) == 1
    assert len(result.false_negatives) == 1


def test_match_image_greedy_prefers_highest_iou_pair():
    # Two predictions both overlap the single ground truth; the better-overlapping one
    # should claim it, leaving the other as a false positive.
    gts = [_det(HELMET, 0, 0, 10, 10)]
    preds = [
        _det(HELMET, 0, 0, 9, 9),   # good overlap
        _det(HELMET, 2, 2, 12, 12),  # worse overlap
    ]
    result = match_image(preds, gts, iou_threshold=0.3)
    assert len(result.true_positives) == 1
    matched_pred, _ = result.true_positives[0]
    assert matched_pred is preds[0]
    assert result.false_positives == [preds[1]]


def test_load_yolo_detections_converts_normalized_to_pixel_coords(tmp_path):
    label_path = tmp_path / "img.txt"
    # class 1, center (0.5, 0.5), width 0.2, height 0.4, in a 100x200 image
    label_path.write_text("1 0.5 0.5 0.2 0.4\n")
    detections = load_yolo_detections(label_path, img_width=100, img_height=200)
    assert len(detections) == 1
    det = detections[0]
    assert det.class_id == 1
    assert det.box.x1 == 40.0
    assert det.box.x2 == 60.0
    assert det.box.y1 == 60.0
    assert det.box.y2 == 140.0


def test_load_yolo_detections_missing_file_returns_empty():
    from pathlib import Path

    assert load_yolo_detections(Path("/nonexistent/file.txt"), 100, 100) == []


def test_load_yolo_detections_skips_malformed_lines(tmp_path):
    label_path = tmp_path / "img.txt"
    label_path.write_text("1 0.5 0.5 0.2 0.4\nmalformed line\n0 0.1 0.1 0.05 0.05\n")
    detections = load_yolo_detections(label_path, img_width=100, img_height=100)
    assert len(detections) == 2
