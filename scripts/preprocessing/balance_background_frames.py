"""Cap the share of background (zero-box) images in an assembled dataset split, keeping
the visually most diverse ones.

Background negatives are a deliberate and useful part of a detection training set --
Ultralytics recommends roughly 10% of images to suppress false positives, and this
project's earlier versions were short of that (v2: 0.9%, v3: 2.0%). Round 2's mobile
clips overshot in the other direction: several clips are almost entirely empty-room
footage, pushing helmet-dataset-v4's train split to ~22% background.

Excess negatives are not free. They contribute only negative gradient, which broadly
depresses detection confidence and therefore costs **recall** -- the metric this project
is already closest to failing (v3 `no_helmet` recall 0.7909 against a 0.80 PRD target).

Which frames to drop matters as much as how many. Rather than truncating arbitrarily,
this picks the kept subset by farthest-point sampling on perceptual hash: start from one
frame, then repeatedly add whichever remaining frame is *least* similar to everything
already kept. That preserves distinct scenes (different rooms, angles, lighting) and
sheds the redundant views of the same empty corner.

Only the named splits are touched. val/test background is normally left alone on purpose:
there, background images measure the false-alarm rate, which is a real quality signal for
a system where a spurious `no_helmet` box raises a violation event and writes a snapshot.

Usage:
    uv run python -m scripts.preprocessing.balance_background_frames \
        --dataset data/processed_v4 --splits train --max-ratio 0.12 \
        --split-csv data/metadata/splits/v4_splits.csv \
        --statistics data/metadata/statistics_v4.csv \
        --report data/metadata/v4_background_balance.json --apply
"""
from __future__ import annotations

import argparse
import json
import logging
from math import floor
from pathlib import Path

import imagehash
from PIL import Image

from scripts.dataset_split.split_by_video import IMAGE_EXTENSIONS, write_split_csv
from scripts.dataset_split.split_dataset import (
    SPLITS,
    collect_statistics,
    write_statistics_csv,
)
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def is_background(label_path: Path) -> bool:
    return not label_path.exists() or label_path.read_text().strip() == ""


def partition_split(dataset_dir: Path, split: str) -> tuple[list[Path], list[Path]]:
    """(background_images, positive_images) for one assembled split."""
    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    background, positive = [], []
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if is_background(labels_dir / f"{image_path.stem}.txt"):
            background.append(image_path)
        else:
            positive.append(image_path)
    return background, positive


def target_background_count(num_positive: int, max_ratio: float) -> int:
    """Largest B satisfying B / (positive + B) <= max_ratio.

    The epsilon matters on exact boundaries: 0.12 * 88 / 0.88 is 12 in real arithmetic
    but 11.999... in binary floating point, which would floor to 11 and drop a frame the
    ratio actually permits.
    """
    if not 0 <= max_ratio < 1:
        raise ValueError("max_ratio must be in [0, 1)")
    return floor(max_ratio * num_positive / (1 - max_ratio) + 1e-9)


def select_diverse(image_paths: list[Path], keep_n: int) -> list[Path]:
    """Farthest-point sampling by perceptual hash: greedily keep the frames that are
    least similar to the ones already kept, so distinct scenes survive and redundant
    near-copies are what gets dropped."""
    if keep_n <= 0:
        return []
    if keep_n >= len(image_paths):
        return list(image_paths)

    hashes = {}
    for path in image_paths:
        with Image.open(path) as img:
            hashes[path] = imagehash.phash(img)

    selected = [image_paths[0]]
    remaining = image_paths[1:]
    while len(selected) < keep_n and remaining:
        farthest = max(
            remaining, key=lambda p: min(hashes[p] - hashes[s] for s in selected)
        )
        selected.append(farthest)
        remaining.remove(farthest)
    return selected


def balance_split(
    dataset_dir: Path, split: str, max_ratio: float, apply: bool
) -> dict:
    background, positive = partition_split(dataset_dir, split)
    keep_n = target_background_count(len(positive), max_ratio)
    kept = select_diverse(background, keep_n)
    dropped = [p for p in background if p not in set(kept)]

    if apply:
        labels_dir = dataset_dir / "labels" / split
        for image_path in dropped:
            image_path.unlink()
            label_path = labels_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                label_path.unlink()

    total_before = len(positive) + len(background)
    total_after = len(positive) + len(kept)
    return {
        "split": split,
        "positive": len(positive),
        "background_before": len(background),
        "background_kept": len(kept),
        "background_dropped": len(dropped),
        "ratio_before": round(len(background) / total_before, 4) if total_before else 0.0,
        "ratio_after": round(len(kept) / total_after, 4) if total_after else 0.0,
        "dropped_files": sorted(p.name for p in dropped),
    }


def rebuild_assignment(dataset_dir: Path) -> dict[str, str]:
    """Re-derive {filename: split} from what is actually on disk after balancing."""
    assignment = {}
    for split in SPLITS:
        images_dir = dataset_dir / "images" / split
        if not images_dir.exists():
            continue
        for image_path in sorted(images_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                assignment[image_path.name] = split
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--splits", nargs="+", default=["train"],
        help="Splits to balance. Default: train only -- val/test background is a "
        "deliberate false-alarm measurement, not surplus.",
    )
    parser.add_argument("--max-ratio", type=float, default=0.12)
    parser.add_argument("--split-csv", type=Path, default=None)
    parser.add_argument("--statistics", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--apply", action="store_true", help="Actually delete the surplus files."
    )
    args = parser.parse_args()

    setup_logging()
    results = [
        balance_split(args.dataset, split, args.max_ratio, args.apply)
        for split in args.splits
    ]

    for r in results:
        logger.info(
            "%-6s positive=%d background %d -> %d (dropped %d), ratio %.1f%% -> %.1f%%",
            r["split"], r["positive"], r["background_before"], r["background_kept"],
            r["background_dropped"], r["ratio_before"] * 100, r["ratio_after"] * 100,
        )

    if not args.apply:
        logger.warning("Dry run -- re-run with --apply to delete the surplus frames.")
        return

    if args.split_csv:
        write_split_csv(rebuild_assignment(args.dataset), args.split_csv)
        logger.info("Rewrote %s", args.split_csv)
    if args.statistics:
        write_statistics_csv(collect_statistics(args.dataset), args.statistics)
        logger.info("Rewrote %s", args.statistics)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({"max_ratio": args.max_ratio, "splits": results}, indent=2) + "\n"
        )
        logger.info("Report written to %s", args.report)


if __name__ == "__main__":
    main()
