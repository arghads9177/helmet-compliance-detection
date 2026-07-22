"""Split Phase-2 mobile-recording frames by source video/session, never by random frame
-- all frames extracted from one clip go entirely into one split, per
docs/helmet-compliance-poc-spec.md §6.6 (near-duplicate leakage between adjacent frames
of the same clip would otherwise inflate validation metrics).

Expects extracted-frame filenames produced by scripts/preprocessing/extract_frames.py,
named `<session>_frame%06d.jpg` (session = source clip identifier, e.g.
`2026-07-22_session1_clip01`).

Usage:
    uv run python -m scripts.dataset_split.split_by_video \
        --images DIR --train 0.8 --val 0.1 --test 0.1 --seed 42 \
        --output data/metadata/splits/mobile_splits.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
from collections import defaultdict
from pathlib import Path

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def session_id_from_filename(filename: str) -> str:
    """`2026-07-22_session1_clip01_frame000123.jpg` -> `2026-07-22_session1_clip01`."""
    stem = Path(filename).stem
    if "_frame" not in stem:
        raise ValueError(f"Filename does not match '<session>_frame<N>' pattern: {filename}")
    return stem.rsplit("_frame", 1)[0]


def split_by_video(
    images_dir: Path,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int = 42,
) -> dict[str, str]:
    """Assign every image to a split, grouped by session so a session's frames never
    straddle splits. Returns {filename: split_name}."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1.0")

    sessions: dict[str, list[str]] = defaultdict(list)
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        session = session_id_from_filename(image_path.name)
        sessions[session].append(image_path.name)

    session_ids = sorted(sessions.keys())
    rng = random.Random(seed)
    rng.shuffle(session_ids)

    n = len(session_ids)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)

    assignment: dict[str, str] = {}
    for i, session in enumerate(session_ids):
        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"
        for filename in sessions[session]:
            assignment[filename] = split

    logger.info(
        "Split %d sessions (%d frames) -> train=%d val=%d test=%d sessions",
        n,
        len(assignment),
        n_train,
        n_val,
        n - n_train - n_val,
    )
    return assignment


def write_split_csv(assignment: dict[str, str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split"])
        for filename, split in sorted(assignment.items()):
            writer.writerow([filename, split])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    setup_logging()
    assignment = split_by_video(args.images, args.train, args.val, args.test, args.seed)
    write_split_csv(assignment, args.output)
    logger.info("Wrote split assignments to %s", args.output)


if __name__ == "__main__":
    main()
