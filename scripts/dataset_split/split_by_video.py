"""Split Phase-2 mobile-recording frames by source video/session, never by random frame
-- all frames extracted from one clip go entirely into one split, per
docs/helmet-compliance-poc-spec.md §6.6 (near-duplicate leakage between adjacent frames
of the same clip would otherwise inflate validation metrics).

Expects extracted-frame filenames produced by scripts/preprocessing/extract_frames.py,
named `<session>_frame%06d.jpg` (session = source clip identifier, e.g.
`2026-07-22_session1_clip01`).

`--pin-session NAME=SPLIT` forces a clip into a chosen split. With few clips, a purely
random session shuffle can put every clip containing a given class into one split -- which
is exactly what happened on the first Round 2 split (all three hardhat clips landed in
train, leaving val/test with zero mobile-domain `helmet` examples and no way to measure
whether the model learned them). Pinning makes per-split class coverage an explicit
decision instead of a lottery.

Usage:
    uv run python -m scripts.dataset_split.split_by_video \
        --images DIR --train 0.8 --val 0.1 --test 0.1 --seed 42 \
        --pin-session video_12=val --pin-session video_13=test \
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
SPLITS = ("train", "val", "test")


def session_id_from_filename(filename: str) -> str:
    """`2026-07-22_session1_clip01_frame000123.jpg` -> `2026-07-22_session1_clip01`."""
    stem = Path(filename).stem
    if "_frame" not in stem:
        raise ValueError(f"Filename does not match '<session>_frame<N>' pattern: {filename}")
    return stem.rsplit("_frame", 1)[0]


def assign_sessions(
    session_ids: list[str],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int = 42,
    pinned: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assign each session to a split. Pinned sessions take their requested split first;
    the rest are shuffled and fill whatever capacity remains, train first. Returns
    {session: split}."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1.0")

    pinned = dict(pinned or {})
    unknown = sorted(set(pinned) - set(session_ids))
    if unknown:
        raise ValueError(f"--pin-session names no such session: {unknown}")
    bad_splits = sorted({s for s in pinned.values() if s not in SPLITS})
    if bad_splits:
        raise ValueError(f"--pin-session names no such split: {bad_splits}")

    n = len(session_ids)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    capacity = {"train": n_train, "val": n_val, "test": n - n_train - n_val}
    for split in SPLITS:
        capacity[split] = max(0, capacity[split] - sum(1 for v in pinned.values() if v == split))

    free = [s for s in sorted(session_ids) if s not in pinned]
    random.Random(seed).shuffle(free)

    session_split = dict(pinned)
    for session in free:
        for split in SPLITS:
            if capacity[split] > 0:
                session_split[session] = split
                capacity[split] -= 1
                break
        else:
            # Pins consumed every slot; remaining sessions fall back to train rather than
            # being silently dropped.
            session_split[session] = "train"

    return session_split


def split_by_video(
    images_dir: Path,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int = 42,
    pinned: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assign every image to a split, grouped by session so a session's frames never
    straddle splits. Returns {filename: split_name}."""
    sessions: dict[str, list[str]] = defaultdict(list)
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        session = session_id_from_filename(image_path.name)
        sessions[session].append(image_path.name)

    session_split = assign_sessions(
        sorted(sessions.keys()), train_frac, val_frac, test_frac, seed, pinned
    )

    assignment: dict[str, str] = {}
    for session, split in session_split.items():
        for filename in sessions[session]:
            assignment[filename] = split

    per_split = {split: sum(1 for v in session_split.values() if v == split) for split in SPLITS}
    logger.info(
        "Split %d sessions (%d frames) -> %s sessions",
        len(session_split),
        len(assignment),
        per_split,
    )
    for split in SPLITS:
        members = sorted(s for s, v in session_split.items() if v == split)
        logger.info("  %-5s: %s", split, members)
    return assignment


def write_split_csv(assignment: dict[str, str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split"])
        for filename, split in sorted(assignment.items()):
            writer.writerow([filename, split])


def parse_pins(pin_args: list[str]) -> dict[str, str]:
    pins = {}
    for item in pin_args:
        if "=" not in item:
            raise ValueError(f"--pin-session expects NAME=SPLIT, got: {item}")
        name, split = item.split("=", 1)
        pins[name.strip()] = split.strip()
    return pins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pin-session",
        action="append",
        default=[],
        metavar="NAME=SPLIT",
        help="Force a session into a split, e.g. video_12=val. Repeatable.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    setup_logging()
    assignment = split_by_video(
        args.images, args.train, args.val, args.test, args.seed, parse_pins(args.pin_session)
    )
    write_split_csv(assignment, args.output)
    logger.info("Wrote split assignments to %s", args.output)


if __name__ == "__main__":
    main()
