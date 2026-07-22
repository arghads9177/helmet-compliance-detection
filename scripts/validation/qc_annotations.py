"""Systematic annotation QC: invalid/degenerate boxes, duplicate annotations within a
label file, and out-of-range class ids. Spot-check-free -- every label file is checked,
not a sample.

Usage:
    uv run python -m scripts.validation.qc_annotations --labels DIR --num-classes 2
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


@dataclass
class QCReport:
    invalid_boxes: list[str] = field(default_factory=list)
    degenerate_boxes: list[str] = field(default_factory=list)
    out_of_range_class: list[str] = field(default_factory=list)
    duplicate_annotations: list[str] = field(default_factory=list)
    malformed_lines: list[str] = field(default_factory=list)
    total_label_files: int = 0
    total_boxes: int = 0

    @property
    def is_clean(self) -> bool:
        return not (
            self.invalid_boxes
            or self.degenerate_boxes
            or self.out_of_range_class
            or self.duplicate_annotations
            or self.malformed_lines
        )


def check_label_file(label_path: Path, num_classes: int) -> QCReport:
    report = QCReport(total_label_files=1)
    seen_boxes = set()

    for line_no, line in enumerate(label_path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            report.malformed_lines.append(f"{label_path.name}:{line_no}")
            continue

        try:
            class_id = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            report.malformed_lines.append(f"{label_path.name}:{line_no}")
            continue

        report.total_boxes += 1

        if not (0 <= class_id < num_classes):
            report.out_of_range_class.append(f"{label_path.name}:{line_no}")

        if w <= 0 or h <= 0:
            report.degenerate_boxes.append(f"{label_path.name}:{line_no}")
            continue

        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        # Small tolerance: center/width/height round-tripped through 6 decimal places
        # can put an edge-touching box a few 1e-6 outside [0, 1] with no real effect.
        epsilon = 1e-4
        if x1 < -epsilon or y1 < -epsilon or x2 > 1 + epsilon or y2 > 1 + epsilon:
            report.invalid_boxes.append(f"{label_path.name}:{line_no}")

        box_key = (class_id, round(cx, 4), round(cy, 4), round(w, 4), round(h, 4))
        if box_key in seen_boxes:
            report.duplicate_annotations.append(f"{label_path.name}:{line_no}")
        seen_boxes.add(box_key)

    return report


def merge_reports(reports: list[QCReport]) -> QCReport:
    merged = QCReport()
    for r in reports:
        merged.invalid_boxes.extend(r.invalid_boxes)
        merged.degenerate_boxes.extend(r.degenerate_boxes)
        merged.out_of_range_class.extend(r.out_of_range_class)
        merged.duplicate_annotations.extend(r.duplicate_annotations)
        merged.malformed_lines.extend(r.malformed_lines)
        merged.total_label_files += r.total_label_files
        merged.total_boxes += r.total_boxes
    return merged


def qc_annotations(labels_dir: Path, num_classes: int) -> QCReport:
    label_paths = sorted(labels_dir.glob("*.txt"))
    reports = [check_label_file(p, num_classes) for p in label_paths]
    return merge_reports(reports)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, default=2)
    args = parser.parse_args()

    setup_logging()
    report = qc_annotations(args.labels, args.num_classes)

    logger.info(
        "QC'd %d label files, %d boxes", report.total_label_files, report.total_boxes
    )
    logger.info("Invalid boxes (out of [0,1] bounds): %d", len(report.invalid_boxes))
    logger.info("Degenerate boxes (w/h <= 0): %d", len(report.degenerate_boxes))
    logger.info("Out-of-range class ids: %d", len(report.out_of_range_class))
    logger.info("Duplicate annotations: %d", len(report.duplicate_annotations))
    logger.info("Malformed lines: %d", len(report.malformed_lines))

    if not report.is_clean:
        for name, items in [
            ("Invalid boxes", report.invalid_boxes),
            ("Degenerate boxes", report.degenerate_boxes),
            ("Out-of-range class ids", report.out_of_range_class),
            ("Duplicate annotations", report.duplicate_annotations),
            ("Malformed lines", report.malformed_lines),
        ]:
            if items:
                logger.warning("%s: %s", name, items[:20])
        raise SystemExit(1)

    logger.info("Annotation QC clean.")


if __name__ == "__main__":
    main()
