"""Head-reliance diagnostic: for every ground-truth box the model already detects
correctly, blank the top of its region and re-predict. If the class survives with the
class-bearing region erased, the model was never reading it -- it was keyed on whatever
else was left in the box (torso, clothing, pose). This is the diagnostic that motivated
`helmet-dataset-v3` (see `.claude/feature-specs/head-level-reannotation.md`): measured on
`helmet-dataset-v2`'s full-person boxes, 47.5% of correctly-detected boxes kept their
label with the helmet region completely erased.

For a head-level box, `occlusion_fraction` is configured at 1.0 (see
`configs/evaluation.yaml`'s comment) -- the whole box is blanked, not just a top slice.
A person box has a body left over after erasing the head, so a small top fraction tests
"is the body enough". A head box has nothing left over, so the only way to test the same
shortcut concern is to blank all of it: "unchanged" then means the model classified
correctly with zero legitimate class-bearing evidence in the box -- i.e. off surrounding
context (scene, other people), not the head.

Split into pure, unit-testable pieces (`occlusion_box`, `occlude_top_fraction`,
`classify_outcome`) and an orchestration function (`run_head_reliance_test`) that needs a
real model and image files, mirroring `ml/evaluation/error_analysis.py`'s structure --
reuses its `Detection`/`iou`/`match_image`/`load_yolo_detections` rather than
reimplementing prediction-to-ground-truth matching.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image, ImageDraw

from ml.evaluation.error_analysis import Detection, iou, load_yolo_detections, match_image
from ml.preprocessing.relabel_person_boxes import Box

logger = logging.getLogger(__name__)

# Flat mid-gray fill for the occluded region -- neutral (no color/edge cue of its own),
# matching the padding color Ultralytics itself uses for letterboxing.
OCCLUSION_FILL = (114, 114, 114)


def occlusion_box(box: Box, fraction: float) -> Box:
    """The region to blank: the top `fraction` of `box`'s height, full width."""
    return Box(x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y1 + fraction * box.height)


def occlude_top_fraction(image: Image.Image, box: Box, fraction: float) -> Image.Image:
    """Return a copy of `image` with the top `fraction` of `box` blanked out."""
    occluded = image.copy()
    region = occlusion_box(box, fraction)
    ImageDraw.Draw(occluded).rectangle(
        [region.x1, region.y1, region.x2, region.y2], fill=OCCLUSION_FILL
    )
    return occluded


def classify_outcome(
    gt: Detection,
    reoccluded_preds: list[Detection],
    iou_threshold: float,
) -> str:
    """Bucket what happened to one previously-correctly-detected ground-truth box after
    occlusion: "unchanged" (still detected, same class -- the model wasn't reading the
    occluded region), "flipped" (still detected, different class), or "disappeared" (no
    prediction now overlaps this location at all)."""
    best_iou = 0.0
    best_pred: Detection | None = None
    for pred in reoccluded_preds:
        score = iou(gt.box, pred.box)
        if score > best_iou:
            best_iou = score
            best_pred = pred

    if best_pred is None or best_iou < iou_threshold:
        return "disappeared"
    if best_pred.class_id == gt.class_id:
        return "unchanged"
    return "flipped"


def run_head_reliance_test(
    weights_path: Path,
    images_dir: Path,
    labels_dir: Path,
    conf_threshold: float,
    iou_threshold: float,
    occlusion_fraction: float,
) -> dict:
    from ultralytics import YOLO  # heavy import, kept local so pure functions stay import-light

    model = YOLO(str(weights_path))
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    outcomes = {"unchanged": 0, "flipped": 0, "disappeared": 0}
    per_box: list[dict] = []

    for image_path in image_paths:
        with Image.open(image_path) as raw:
            img = raw.convert("RGB")
        width, height = img.size

        result = model.predict(source=str(image_path), conf=conf_threshold, verbose=False)[0]
        preds = [
            Detection(class_id=int(b.cls[0]), box=Box(*b.xyxy[0].tolist()), conf=float(b.conf[0]))
            for b in (result.boxes or [])
        ]
        gts = load_yolo_detections(labels_dir / f"{image_path.stem}.txt", width, height)
        match = match_image(preds, gts, iou_threshold)

        for _pred, gt in match.true_positives:
            occluded = occlude_top_fraction(img, gt.box, occlusion_fraction)
            occ_result = model.predict(source=occluded, conf=conf_threshold, verbose=False)[0]
            occ_preds = [
                Detection(class_id=int(b.cls[0]), box=Box(*b.xyxy[0].tolist()), conf=float(b.conf[0]))
                for b in (occ_result.boxes or [])
            ]
            outcome = classify_outcome(gt, occ_preds, iou_threshold)
            outcomes[outcome] += 1
            per_box.append({"image": image_path.name, "class": gt.class_id, "outcome": outcome})

        if len(per_box) and len(per_box) % 100 == 0:
            logger.info("Tested %d correctly-detected boxes so far", len(per_box))

    total = sum(outcomes.values())
    fractions = {k: (v / total if total else 0.0) for k, v in outcomes.items()}

    report = {
        "images_evaluated": len(image_paths),
        "correctly_detected_boxes_tested": total,
        "outcomes": outcomes,
        "fractions": fractions,
        "per_box": per_box,
        "settings": {
            "weights": str(weights_path),
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "occlusion_fraction": occlusion_fraction,
        },
    }
    logger.info(
        "Head-reliance test: %d boxes tested, outcomes=%s, fractions=%s",
        total, outcomes, {k: round(v, 4) for k, v in fractions.items()},
    )
    return report
