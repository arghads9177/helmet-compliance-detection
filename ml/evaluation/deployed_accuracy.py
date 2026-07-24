"""Phase 7 accuracy validation: re-run Phase 3's test-split evaluation, but through the
same `Predictor` object `api-services`/the CLI use (config-driven conf/iou/imgsz, frames
read via `cv2.imread` like the camera loop) instead of a bare `ultralytics.YOLO.predict`
call. Phase 3 already proved the *model* clears its targets; this catches drift the model
metrics can't see -- a threshold or preprocessing difference between the training
notebook and the deployed service.

Only precision/recall at the single deployed operating threshold are computed here, not
mAP50 -- mAP is a ranking metric swept across confidence thresholds and is unaffected by
which code path calls the model, so re-deriving it through the API would just reproduce
Phase 3's number at extra cost. Precision/recall at the operating threshold is exactly
what FR-5/FR-6 alerting depends on in production, so it's what this module checks.

Reuses the IoU-matching machinery from `ml.evaluation.error_analysis` (`iou`,
`match_image`, `load_yolo_detections`, `Detection`, `Box`) so both evaluation paths agree
on what counts as a true positive.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from ml.evaluation.error_analysis import Detection, load_yolo_detections, match_image
from ml.preprocessing.relabel_person_boxes import Box

logger = logging.getLogger(__name__)

CLASS_NAMES = {0: "helmet", 1: "no_helmet"}


@dataclass
class ClassAccuracy:
    class_name: str
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 1.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 1.0


@dataclass
class DeployedAccuracyReport:
    images_evaluated: int
    per_class: dict[str, ClassAccuracy]

    def to_dict(self) -> dict:
        return {
            "images_evaluated": self.images_evaluated,
            "per_class": {
                name: {
                    "precision": round(acc.precision, 4),
                    "recall": round(acc.recall, 4),
                    "true_positives": acc.true_positives,
                    "false_positives": acc.false_positives,
                    "false_negatives": acc.false_negatives,
                }
                for name, acc in self.per_class.items()
            },
        }


PredictFn = Callable[[Path], list[Detection]]


def run_deployed_accuracy_validation(
    predict_fn: PredictFn,
    images_dir: Path,
    labels_dir: Path,
    iou_threshold: float,
) -> DeployedAccuracyReport:
    """`predict_fn` takes an image path and returns `Detection`s in the same
    (class_id, Box, conf) shape `ml.evaluation.error_analysis` uses -- the caller decides
    how predictions are produced (the real `Predictor` in the CLI script, a stub in
    tests), so this function stays pure and fast to unit test."""
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    per_class = {
        name: ClassAccuracy(class_name=name, true_positives=0, false_positives=0, false_negatives=0)
        for name in CLASS_NAMES.values()
    }

    for image_path in image_paths:
        with Image.open(image_path) as img:
            width, height = img.size
        preds = predict_fn(image_path)
        gts = load_yolo_detections(labels_dir / f"{image_path.stem}.txt", width, height)

        match = match_image(preds, gts, iou_threshold)
        for pred, _gt in match.true_positives:
            per_class[CLASS_NAMES[pred.class_id]].true_positives += 1
        for pred in match.false_positives:
            per_class[CLASS_NAMES[pred.class_id]].false_positives += 1
        for gt in match.false_negatives:
            per_class[CLASS_NAMES[gt.class_id]].false_negatives += 1
        # A misclassification is simultaneously a false positive for the predicted class
        # and a false negative for the true class -- the box was found, the label was not.
        for pred, gt in match.misclassifications:
            per_class[CLASS_NAMES[pred.class_id]].false_positives += 1
            per_class[CLASS_NAMES[gt.class_id]].false_negatives += 1

    logger.info(
        "Deployed accuracy validation: %d images, %s",
        len(image_paths),
        {name: (round(acc.precision, 3), round(acc.recall, 3)) for name, acc in per_class.items()},
    )
    return DeployedAccuracyReport(images_evaluated=len(image_paths), per_class=per_class)


def predictor_predict_fn(predictor) -> PredictFn:
    """Adapts `ml.inference.predictor.Predictor` (frame in, `ml.inference.predictor.Detection`
    out) to the `Detection`/`Box` shape `ml.evaluation.error_analysis` expects, reading
    frames via `cv2.imread` -- the same way `process_frame`/the CLI read frames, unlike
    Phase 3's `model.predict(source=path)` which goes through Ultralytics' own loader."""
    import cv2

    def predict_fn(image_path: Path) -> list[Detection]:
        frame = cv2.imread(str(image_path))
        detections = predictor.predict(frame)
        return [
            Detection(
                class_id=det.class_id,
                box=Box(*det.box),
                conf=det.confidence,
            )
            for det in detections
        ]

    return predict_fn
