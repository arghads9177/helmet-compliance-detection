"""Convert a Label Studio export (JSON, `Export > JSON` in the project UI) back into
YOLO-format label files, overwriting the reviewed split in data/processed/labels/.
Completes the human-review loop started by yolo_to_label_studio.py.

Only tasks with at least one completed annotation are written; skipped/unreviewed
tasks are left untouched (so a partial review can be applied without clobbering
not-yet-reviewed labels) -- pass --require-all-reviewed to instead fail if any task in
the export has no annotation.

Usage:
    uv run python -m scripts.annotation.label_studio_to_yolo \
        --export data/interim/label_studio/train_export.json \
        --labels-output data/processed/labels/train \
        --class-names data/metadata/class_names.txt
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def load_class_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def percent_box_to_yolo(value: dict) -> tuple[float, float, float, float]:
    """Label Studio percent (0-100) top-left box -> YOLO normalized (0-1) center box."""
    x1 = value["x"] / 100
    y1 = value["y"] / 100
    w = value["width"] / 100
    h = value["height"] / 100
    cx = x1 + w / 2
    cy = y1 + h / 2
    return cx, cy, w, h


def task_to_yolo_lines(task: dict, class_names: list[str]) -> list[str] | None:
    """Returns YOLO label lines for a task's latest completed annotation, or None if
    the task has no annotation (not yet reviewed)."""
    annotations = task.get("annotations", [])
    if not annotations:
        return None

    # Label Studio may keep multiple annotation attempts; take the most recently updated.
    annotation = max(annotations, key=lambda a: a.get("updated_at", ""))
    lines = []
    for result in annotation.get("result", []):
        if result.get("type") != "rectanglelabels":
            continue
        class_name = result["value"]["rectanglelabels"][0]
        class_id = class_names.index(class_name)
        cx, cy, w, h = percent_box_to_yolo(result["value"])
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def convert_export(
    export_path: Path,
    labels_output: Path,
    class_names: list[str],
    require_all_reviewed: bool = False,
) -> dict[str, int]:
    tasks = json.loads(export_path.read_text())
    labels_output.mkdir(parents=True, exist_ok=True)

    stats = {"written": 0, "skipped_unreviewed": 0}
    for task in tasks:
        filename = task["data"].get("filename") or Path(task["data"]["image"]).name
        stem = Path(filename).stem

        lines = task_to_yolo_lines(task, class_names)
        if lines is None:
            stats["skipped_unreviewed"] += 1
            if require_all_reviewed:
                raise ValueError(f"Task for {filename} has no completed annotation")
            continue

        output_path = labels_output / f"{stem}.txt"
        output_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        stats["written"] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--labels-output", type=Path, required=True)
    parser.add_argument("--class-names", type=Path, default=Path("data/metadata/class_names.txt"))
    parser.add_argument("--require-all-reviewed", action="store_true")
    args = parser.parse_args()

    setup_logging()
    class_names = load_class_names(args.class_names)
    stats = convert_export(args.export, args.labels_output, class_names, args.require_all_reviewed)

    logger.info("Written: %d, skipped (unreviewed): %d", stats["written"], stats["skipped_unreviewed"])


if __name__ == "__main__":
    main()
