from PIL import Image

from ml.evaluation.error_analysis import Detection
from ml.evaluation.head_reliance import classify_outcome, occlude_top_fraction, occlusion_box
from ml.preprocessing.relabel_person_boxes import Box

HELMET, NO_HELMET = 0, 1


def _det(class_id, x1, y1, x2, y2, conf=1.0):
    return Detection(class_id=class_id, box=Box(x1, y1, x2, y2), conf=conf)


def test_occlusion_box_is_top_fraction_of_box_full_width():
    box = Box(x1=10, y1=0, x2=30, y2=100)  # height 100
    region = occlusion_box(box, fraction=0.3)
    assert region.x1 == 10
    assert region.x2 == 30
    assert region.y1 == 0
    assert region.y2 == 30


def test_occlude_top_fraction_blanks_only_the_top_region():
    image = Image.new("RGB", (40, 100), color=(255, 0, 0))
    box = Box(x1=0, y1=0, x2=40, y2=100)

    occluded = occlude_top_fraction(image, box, fraction=0.3)

    assert occluded.getpixel((20, 10)) == (114, 114, 114)  # inside occluded top 30%
    assert occluded.getpixel((20, 90)) == (255, 0, 0)  # below the occlusion, untouched
    assert image.getpixel((20, 10)) == (255, 0, 0)  # original image is not mutated


def test_classify_outcome_unchanged_when_same_class_still_detected():
    gt = _det(HELMET, 0, 0, 10, 10)
    reoccluded_preds = [_det(HELMET, 0, 0, 10, 10)]
    assert classify_outcome(gt, reoccluded_preds, iou_threshold=0.5) == "unchanged"


def test_classify_outcome_flipped_when_class_changes():
    gt = _det(HELMET, 0, 0, 10, 10)
    reoccluded_preds = [_det(NO_HELMET, 0, 0, 10, 10)]
    assert classify_outcome(gt, reoccluded_preds, iou_threshold=0.5) == "flipped"


def test_classify_outcome_disappeared_when_no_prediction_overlaps():
    gt = _det(HELMET, 0, 0, 10, 10)
    reoccluded_preds = [_det(HELMET, 50, 50, 60, 60)]
    assert classify_outcome(gt, reoccluded_preds, iou_threshold=0.5) == "disappeared"


def test_classify_outcome_disappeared_when_no_predictions_at_all():
    gt = _det(HELMET, 0, 0, 10, 10)
    assert classify_outcome(gt, [], iou_threshold=0.5) == "disappeared"


def test_classify_outcome_below_iou_threshold_counts_as_disappeared():
    gt = _det(HELMET, 0, 0, 10, 10)
    reoccluded_preds = [_det(HELMET, 6, 6, 16, 16)]  # low overlap
    assert classify_outcome(gt, reoccluded_preds, iou_threshold=0.5) == "disappeared"


def test_classify_outcome_picks_best_overlapping_prediction():
    gt = _det(HELMET, 0, 0, 10, 10)
    reoccluded_preds = [
        _det(NO_HELMET, 6, 6, 16, 16),  # low overlap, wrong class -- should be ignored
        _det(HELMET, 0, 0, 10, 10),  # perfect overlap, right class -- should win
    ]
    assert classify_outcome(gt, reoccluded_preds, iou_threshold=0.5) == "unchanged"
