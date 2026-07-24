"""Compare a model's predictions against ground truth on a split, categorize failures
(false positive / false negative / misclassification), and surface the worst offenders.

Split into pure, unit-testable matching logic (`iou`, `match_image`) and an orchestration
function (`run_error_analysis`) that needs a real model and image files. Round-independent:
`run_error_analysis` takes `weights_path`/`images_dir`/`labels_dir` as arguments, so Round 2
error analysis is the same function pointed at `artifacts/checkpoints/round2/best.pt` and
`data/processed/{images,labels}/test/`.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw

from ml.preprocessing.relabel_person_boxes import Box

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    class_id: int
    box: Box
    conf: float = 1.0


@dataclass
class MatchResult:
    true_positives: list[tuple[Detection, Detection]] = field(default_factory=list)
    misclassifications: list[tuple[Detection, Detection]] = field(default_factory=list)
    false_positives: list[Detection] = field(default_factory=list)
    false_negatives: list[Detection] = field(default_factory=list)

    @property
    def failure_count(self) -> int:
        return len(self.misclassifications) + len(self.false_positives) + len(self.false_negatives)


def iou(a: Box, b: Box) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    area_a = max(0.0, a.width) * max(0.0, a.height)
    area_b = max(0.0, b.width) * max(0.0, b.height)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_image(
    preds: list[Detection], gts: list[Detection], iou_threshold: float
) -> MatchResult:
    """Greedy match: each ground-truth box claims its best-IoU unclaimed prediction
    (regardless of predicted class), highest IoU first. A claimed pair with matching
    classes is a true positive; mismatched classes is a misclassification (a real box
    was found in the right place with the wrong label, distinct from a missed or
    spurious detection). Leftover predictions are false positives, leftover ground
    truth is false negatives."""
    candidates = []
    for gi, gt in enumerate(gts):
        for pi, pred in enumerate(preds):
            score = iou(gt.box, pred.box)
            if score >= iou_threshold:
                candidates.append((score, gi, pi))
    candidates.sort(key=lambda c: c[0], reverse=True)

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    result = MatchResult()

    for _score, gi, pi in candidates:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        gt, pred = gts[gi], preds[pi]
        if gt.class_id == pred.class_id:
            result.true_positives.append((pred, gt))
        else:
            result.misclassifications.append((pred, gt))

    result.false_positives = [p for i, p in enumerate(preds) if i not in matched_pred]
    result.false_negatives = [g for i, g in enumerate(gts) if i not in matched_gt]
    return result


def load_yolo_detections(label_path: Path, img_width: int, img_height: int) -> list[Detection]:
    if not label_path.exists():
        return []
    detections = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:5])
        box = Box(
            x1=(cx - w / 2) * img_width,
            y1=(cy - h / 2) * img_height,
            x2=(cx + w / 2) * img_width,
            y2=(cy + h / 2) * img_height,
        )
        detections.append(Detection(class_id=class_id, box=box))
    return detections


def _draw_detections(draw: ImageDraw.ImageDraw, detections: list[Detection], color: str, label: str) -> None:
    for det in detections:
        box = det.box
        draw.rectangle([box.x1, box.y1, box.x2, box.y2], outline=color, width=3)
        draw.text((box.x1 + 2, box.y1 + 2), label, fill=color)


def save_annotated_failure(image_path: Path, match: MatchResult, out_path: Path) -> None:
    """Red = false positive, orange = false negative, yellow = misclassification
    (predicted box drawn, since that's what a viewer sees on the live feed)."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    _draw_detections(draw, match.false_positives, "red", "FP")
    _draw_detections(draw, match.false_negatives, "orange", "FN")
    _draw_detections(draw, [pred for pred, _gt in match.misclassifications], "yellow", "wrong-class")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def run_error_analysis(
    weights_path: Path,
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    conf_threshold: float,
    iou_threshold: float,
    worst_offenders_count: int,
) -> dict:
    from ultralytics import YOLO  # heavy import, kept local so pure functions stay import-light

    model = YOLO(str(weights_path))
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    per_image: list[dict] = []
    totals = {"true_positives": 0, "misclassifications": 0, "false_positives": 0, "false_negatives": 0}

    for image_path in image_paths:
        with Image.open(image_path) as img:
            width, height = img.size

        results = model.predict(source=str(image_path), conf=conf_threshold, verbose=False)[0]
        preds = [
            Detection(class_id=int(box.cls[0]), box=Box(*box.xyxy[0].tolist()), conf=float(box.conf[0]))
            for box in (results.boxes or [])
        ]
        gts = load_yolo_detections(labels_dir / f"{image_path.stem}.txt", width, height)

        match = match_image(preds, gts, iou_threshold)
        for key in totals:
            totals[key] += len(getattr(match, key))

        if match.failure_count > 0:
            per_image.append({"image": image_path.name, "failure_count": match.failure_count})
            save_annotated_failure(image_path, match, output_dir / "failures" / image_path.name)

    per_image.sort(key=lambda r: r["failure_count"], reverse=True)
    worst = per_image[:worst_offenders_count]

    report = {
        "images_evaluated": len(image_paths),
        "images_with_failures": len(per_image),
        "totals": totals,
        "worst_offenders": worst,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "error_analysis_report.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info(
        "Error analysis: %d/%d images had at least one failure. Totals: %s",
        len(per_image),
        len(image_paths),
        totals,
    )
    return report
