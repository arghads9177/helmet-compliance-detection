"""Generate head-level YOLO pre-annotations for a directory of frames, using the
currently promoted head-level detector (ml/models/best.pt, helmet-dataset-v3) instead of
a generic COCO person detector.

Round 1's auto_label_persons.py had to fall back to a "default class, human decides"
scheme because no head-level detector existed yet. That gap is closed: the deployed
Predictor already detects `helmet`/`no_helmet` heads directly, so it can pre-annotate new
frames the same way any human-in-the-loop pipeline uses its own best model to speed up
its own next review pass.

Runs below the deployed operating threshold (configs/inference.yaml's 0.5) by default,
since pre-annotation wants recall over precision -- a reviewer deletes a spurious box in
one click, but a missed box means drawing one from scratch.

Usage:
    uv run python -m scripts.annotation.auto_label_heads \
        --images data/interim/round2_selected_frames \
        --output data/interim/round2_auto_labels \
        --conf-threshold 0.35
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2

from ml.inference.predictor import Detection, Predictor
from ml.preprocessing.relabel_person_boxes import Box, write_yolo_labels
from scripts.utilities.config import load_config
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def detections_to_classified(detections: list[Detection]) -> list[tuple[str, Box]]:
    """Predictor output -> the (class_name, Box) shape write_yolo_labels expects."""
    return [(det.class_name, Box(*det.box)) for det in detections]


def build_predictor(conf_threshold: float) -> Predictor:
    config = dict(load_config("inference"))
    config["conf_threshold"] = conf_threshold
    return Predictor.from_config(config)


def run_auto_labeling(
    images_dir: Path,
    output_dir: Path,
    predictor: Predictor,
    limit: int | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if limit is not None:
        image_paths = image_paths[:limit]

    stats = {
        "images": 0,
        "helmet_boxes": 0,
        "no_helmet_boxes": 0,
        "images_with_no_detections": 0,
    }

    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            logger.warning("Could not read image, skipping: %s", image_path)
            continue
        img_height, img_width = frame.shape[:2]

        detections = predictor.predict(frame)
        classified = detections_to_classified(detections)
        write_yolo_labels(classified, img_width, img_height, output_dir / f"{image_path.stem}.txt")

        stats["images"] += 1
        if not classified:
            stats["images_with_no_detections"] += 1
        for class_name, _ in classified:
            stats[f"{class_name}_boxes"] += 1

        if stats["images"] % 50 == 0:
            logger.info("Auto-labeled %d/%d images", stats["images"], len(image_paths))

    logger.info("Auto-labeling complete: %s", stats)
    return {
        "stats": stats,
        "settings": {
            "weights": str(predictor.weights_path),
            "conf_threshold": predictor.conf_threshold,
            "iou_threshold": predictor.iou_threshold,
            "img_size": predictor.img_size,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.35,
        help="Below the deployed 0.5 operating threshold -- pre-annotation favors "
        "recall so the reviewer starts from more candidates, not fewer.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--report", type=Path, default=Path("data/metadata/round2_auto_label_report.json")
    )
    args = parser.parse_args()

    setup_logging()
    predictor = build_predictor(args.conf_threshold)
    report = run_auto_labeling(args.images, args.output, predictor, args.limit)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Report written to %s", args.report)


if __name__ == "__main__":
    main()
