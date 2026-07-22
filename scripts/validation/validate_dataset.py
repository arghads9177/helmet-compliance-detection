"""Dataset-wide integrity checks: corrupted images, duplicate images (perceptual hash),
missing image/label pairs, and zero/invalid image dimensions.

Usage:
    uv run python -m scripts.validation.validate_dataset --images DIR --labels DIR
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class ValidationReport:
    corrupted_images: list[str] = field(default_factory=list)
    zero_dimension_images: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    duplicate_groups: list[list[str]] = field(default_factory=list)
    total_images: int = 0

    @property
    def is_clean(self) -> bool:
        return not (
            self.corrupted_images
            or self.zero_dimension_images
            or self.missing_labels
            or self.orphan_labels
            or self.duplicate_groups
        )


def validate_dataset(images_dir: Path, labels_dir: Path) -> ValidationReport:
    report = ValidationReport()
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    report.total_images = len(image_paths)

    hashes: dict[str, list[str]] = {}
    for image_path in image_paths:
        try:
            with Image.open(image_path) as img:
                img.verify()
            with Image.open(image_path) as img:
                width, height = img.size
                if width == 0 or height == 0:
                    report.zero_dimension_images.append(image_path.name)
                phash = str(imagehash.phash(img))
                hashes.setdefault(phash, []).append(image_path.name)
        except (UnidentifiedImageError, OSError):
            report.corrupted_images.append(image_path.name)
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            report.missing_labels.append(image_path.name)

    image_stems = {p.stem for p in image_paths}
    for label_path in labels_dir.glob("*.txt"):
        if label_path.stem not in image_stems:
            report.orphan_labels.append(label_path.name)

    report.duplicate_groups = [names for names in hashes.values() if len(names) > 1]

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()

    setup_logging()
    report = validate_dataset(args.images, args.labels)

    logger.info("Validated %d images", report.total_images)
    logger.info("Corrupted: %d", len(report.corrupted_images))
    logger.info("Zero-dimension: %d", len(report.zero_dimension_images))
    logger.info("Missing labels: %d", len(report.missing_labels))
    logger.info("Orphan labels: %d", len(report.orphan_labels))
    logger.info("Duplicate groups: %d", len(report.duplicate_groups))

    if not report.is_clean:
        if report.corrupted_images:
            logger.warning("Corrupted images: %s", report.corrupted_images[:20])
        if report.zero_dimension_images:
            logger.warning("Zero-dimension images: %s", report.zero_dimension_images[:20])
        if report.missing_labels:
            logger.warning("Missing labels: %s", report.missing_labels[:20])
        if report.orphan_labels:
            logger.warning("Orphan labels: %s", report.orphan_labels[:20])
        if report.duplicate_groups:
            logger.warning("Duplicate groups: %s", report.duplicate_groups[:10])
        raise SystemExit(1)

    logger.info("Dataset validation clean.")


if __name__ == "__main__":
    main()
