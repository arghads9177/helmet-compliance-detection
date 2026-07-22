"""Convert a YOLO-format split (images/ + labels/) into a Label Studio task-import
JSON with the existing boxes attached as *predictions* (pre-annotations), so a human
reviewer accepts/corrects/relabels boxes in Label Studio instead of drawing from
scratch. This is the human-review step of docs/helmet-compliance-poc-spec.md §6.2,
using Label Studio in place of CVAT.

Tasks reference images via Label Studio's local-file-serving feature
(`/data/local-files/?d=<path>`), so LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT must be set
to a directory containing the image path used here (this script uses paths relative to
--document-root).

Usage:
    uv run python -m scripts.annotation.yolo_to_label_studio \
        --images data/processed/images/train \
        --labels data/processed/labels/train \
        --document-root data/processed \
        --class-names data/metadata/class_names.txt \
        --output data/interim/label_studio/train_tasks.json
"""
from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path

from PIL import Image

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_class_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def yolo_box_to_percent(cx: float, cy: float, w: float, h: float) -> dict:
    """YOLO normalized (0-1) center box -> Label Studio percent (0-100) top-left box."""
    return {
        "x": (cx - w / 2) * 100,
        "y": (cy - h / 2) * 100,
        "width": w * 100,
        "height": h * 100,
    }


def build_task(
    image_path: Path,
    label_path: Path,
    document_root: Path,
    class_names: list[str],
    model_version: str,
) -> dict:
    with Image.open(image_path) as img:
        img_width, img_height = img.size

    relative_path = image_path.resolve().relative_to(document_root.resolve())
    image_url = f"/data/local-files/?d={relative_path.as_posix()}"

    results = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            class_id, cx, cy, w, h = line.split()
            class_id = int(class_id)
            box_percent = yolo_box_to_percent(float(cx), float(cy), float(w), float(h))
            results.append(
                {
                    "id": uuid.uuid4().hex[:10],
                    "type": "rectanglelabels",
                    "from_name": "label",
                    "to_name": "image",
                    "original_width": img_width,
                    "original_height": img_height,
                    "image_rotation": 0,
                    "value": {
                        **box_percent,
                        "rotation": 0,
                        "rectanglelabels": [class_names[class_id]],
                    },
                }
            )

    return {
        "data": {"image": image_url, "filename": image_path.name},
        "predictions": [{"model_version": model_version, "result": results}],
    }


def convert_split(
    images_dir: Path,
    labels_dir: Path,
    document_root: Path,
    class_names: list[str],
    model_version: str = "yolo11n-relabel-v1",
) -> list[dict]:
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    tasks = []
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        tasks.append(
            build_task(image_path, label_path, document_root, class_names, model_version)
        )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--document-root", type=Path, required=True)
    parser.add_argument("--class-names", type=Path, default=Path("data/metadata/class_names.txt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    setup_logging()
    class_names = load_class_names(args.class_names)
    tasks = convert_split(args.images, args.labels, args.document_root, class_names)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(tasks, f, indent=2)

    logger.info("Wrote %d Label Studio tasks to %s", len(tasks), args.output)


if __name__ == "__main__":
    main()
