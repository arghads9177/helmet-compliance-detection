"""Generate YOLO-format `helmet`/`no_helmet` labels for a directory of raw images, as
the pre-annotation input to the Label Studio human-review pass (Phase 1.4).

Person boxes come from a pretrained COCO detector (`yolo11n.pt`, class 0), because the
project's classes are *whole-person* boxes, not equipment boxes.

Assigning each person box a class needs a head-level helmet signal, which can come from
one of two places:

  * `--source-annotations DIR` — the source dataset's own annotations (Pascal-VOC XML as
    shipped by SHWD-style GitHub datasets, or YOLO `.txt`). Boxes named by
    `--helmet-class-names` (default `hat,helmet`) are treated as "helmet worn on head":
    a person box whose upper `--helmet-zone-fraction` contains one is labelled `helmet`,
    every other person box `no_helmet`. The geometry lives in
    `ml/preprocessing/relabel_person_boxes.py` and is already unit tested.
  * nothing — when no source annotation exists for an image, every person box falls back
    to `--default-class` (default `no_helmet`) and the class is left for the human
    reviewer to set. `no_helmet` is the deliberate default: a box that slips through
    review unfixed then produces a *visible* false alarm in the demo rather than a
    silently missed violation.

Boxes are the part that is expensive to draw by hand and cheap to verify; classes are the
opposite. The report written by `--report` records, per image, which images had no helmet
signal, so the review pass can prioritise them.

Usage:
    uv run python -m scripts.annotation.auto_label_persons \
        --images data/raw/images \
        --output data/interim/auto_labels \
        --weights artifacts/pretrained/yolo11n.pt
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from ml.preprocessing.relabel_person_boxes import (
    Box,
    classify_person_boxes,
    filter_person_detections,
    parse_voc_annotation_file,
    parse_yolo_label_file,
    write_yolo_labels,
)
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_HELMET_CLASS_NAMES = ("hat", "helmet")


def find_source_annotation(annotations_dir: Path | None, stem: str) -> Path | None:
    """Locate the source annotation for an image stem, VOC XML first then YOLO text."""
    if annotations_dir is None:
        return None
    for suffix in (".xml", ".txt"):
        candidate = annotations_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def load_helmet_boxes(
    annotation_path: Path,
    img_width: int,
    img_height: int,
    helmet_class_names: tuple[str, ...] = DEFAULT_HELMET_CLASS_NAMES,
    helmet_class_id: int = 0,
) -> list[Box]:
    """Head-level helmet boxes from a source annotation file, in pixel space."""
    if annotation_path.suffix.lower() == ".xml":
        return [
            box
            for _, box in parse_voc_annotation_file(
                annotation_path, keep_names=set(helmet_class_names)
            )
        ]
    return [
        box
        for _, box in parse_yolo_label_file(
            annotation_path, img_width, img_height, keep_class_ids={helmet_class_id}
        )
    ]


def detections_from_result(result) -> list[dict]:
    """Ultralytics `Results` -> the plain dict shape ml.preprocessing expects."""
    return [
        {"cls": int(cls), "conf": float(conf), "xyxy": tuple(xyxy)}
        for cls, conf, xyxy in zip(
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.xyxy.tolist(),
        )
    ]


def run_auto_labeling(
    images_dir: Path,
    output_dir: Path,
    weights: str = "artifacts/pretrained/yolo11n.pt",
    conf_threshold: float = 0.4,
    helmet_zone_fraction: float = 0.3,
    source_annotations: Path | None = None,
    helmet_class_names: tuple[str, ...] = DEFAULT_HELMET_CLASS_NAMES,
    default_class: str = "no_helmet",
    limit: int | None = None,
) -> dict:
    model = YOLO(weights)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if limit is not None:
        image_paths = image_paths[:limit]

    stats = {
        "images": 0,
        "helmet_boxes": 0,
        "no_helmet_boxes": 0,
        "images_with_no_detections": 0,
        "images_with_helmet_signal": 0,
    }
    images_without_helmet_signal: list[str] = []

    for image_path in image_paths:
        with Image.open(image_path) as img:
            img_width, img_height = img.size

        result = model.predict(source=str(image_path), verbose=False)[0]
        person_boxes = filter_person_detections(
            detections_from_result(result),
            conf_threshold=conf_threshold,
            img_width=img_width,
            img_height=img_height,
        )

        annotation_path = find_source_annotation(source_annotations, image_path.stem)
        if annotation_path is not None:
            helmet_boxes = load_helmet_boxes(
                annotation_path, img_width, img_height, helmet_class_names
            )
            classified = classify_person_boxes(person_boxes, helmet_boxes, helmet_zone_fraction)
            stats["images_with_helmet_signal"] += 1
        else:
            classified = [(default_class, box) for box in person_boxes]
            images_without_helmet_signal.append(image_path.name)

        write_yolo_labels(classified, img_width, img_height, output_dir / f"{image_path.stem}.txt")

        stats["images"] += 1
        if not classified:
            stats["images_with_no_detections"] += 1
        for class_name, _ in classified:
            stats[f"{class_name}_boxes"] += 1

        if stats["images"] % 100 == 0:
            logger.info("Auto-labeled %d/%d images", stats["images"], len(image_paths))

    logger.info("Auto-labeling complete: %s", stats)
    return {
        "stats": stats,
        "settings": {
            "weights": weights,
            "conf_threshold": conf_threshold,
            "helmet_zone_fraction": helmet_zone_fraction,
            "source_annotations": str(source_annotations) if source_annotations else None,
            "default_class": default_class,
        },
        "images_without_helmet_signal": images_without_helmet_signal,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", default="artifacts/pretrained/yolo11n.pt")
    parser.add_argument("--conf-threshold", type=float, default=0.4)
    parser.add_argument("--helmet-zone-fraction", type=float, default=0.3)
    parser.add_argument(
        "--source-annotations",
        type=Path,
        default=None,
        help="Optional directory of source VOC .xml / YOLO .txt head-level annotations.",
    )
    parser.add_argument(
        "--helmet-class-names",
        default=",".join(DEFAULT_HELMET_CLASS_NAMES),
        help="Comma-separated VOC object names meaning 'helmet worn on head'.",
    )
    parser.add_argument("--default-class", choices=("helmet", "no_helmet"), default="no_helmet")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--report", type=Path, default=Path("data/metadata/auto_label_report.json"))
    args = parser.parse_args()

    setup_logging()
    report = run_auto_labeling(
        images_dir=args.images,
        output_dir=args.output,
        weights=args.weights,
        conf_threshold=args.conf_threshold,
        helmet_zone_fraction=args.helmet_zone_fraction,
        source_annotations=args.source_annotations,
        helmet_class_names=tuple(n.strip() for n in args.helmet_class_names.split(",") if n.strip()),
        default_class=args.default_class,
        limit=args.limit,
    )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Report written to %s", args.report)


if __name__ == "__main__":
    main()
