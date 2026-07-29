"""Thin a directory of extracted video frames down to a diverse, review-worthy set.

At the ~6fps extraction rate scripts.preprocessing.extract_mobile_video_frames uses,
consecutive frames of a paused or slow-moving scene are near-duplicates -- reviewing all
of them wastes labelling time without adding signal. This walks each session's frames in
extraction order and keeps a frame only if it differs enough (perceptual-hash Hamming
distance) from the last *kept* frame in that same session. A static stretch collapses to
one kept frame; a stretch with real motion (someone walking in/out of frame) keeps many.
This adapts to each clip's actual motion instead of requiring a per-clip movement
classification up front.

Sessions are grouped by scripts.dataset_split.split_by_video's own filename convention
(`<session>_frame%06d.jpg`), reusing its parser so the two scripts can never disagree on
what a "session" is.

Usage:
    uv run python -m scripts.preprocessing.thin_video_frames \
        --images data/interim/extracted_frames \
        --output data/interim/round2_selected_frames \
        --min-distance 10 \
        --report data/metadata/round2_frame_selection.json
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

from scripts.dataset_split.split_by_video import session_id_from_filename
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def group_by_session(images_dir: Path) -> dict[str, list[Path]]:
    sessions: dict[str, list[Path]] = defaultdict(list)
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        session = session_id_from_filename(image_path.name)
        sessions[session].append(image_path)
    return dict(sessions)


def thin_session(frame_paths: list[Path], min_distance: int) -> list[Path]:
    """Frames are assumed sorted in extraction (temporal) order. Always keeps the first
    frame; each later frame is kept only if its phash differs from the last kept frame's
    by more than min_distance."""
    if not frame_paths:
        return []

    kept = [frame_paths[0]]
    with Image.open(frame_paths[0]) as img:
        last_kept_hash = imagehash.phash(img)

    for frame_path in frame_paths[1:]:
        with Image.open(frame_path) as img:
            current_hash = imagehash.phash(img)
        if current_hash - last_kept_hash > min_distance:
            kept.append(frame_path)
            last_kept_hash = current_hash

    return kept


def thin_frames(images_dir: Path, min_distance: int) -> dict[str, list[Path]]:
    sessions = group_by_session(images_dir)
    return {
        session: thin_session(frame_paths, min_distance)
        for session, frame_paths in sessions.items()
    }


def write_selected_frames(selection: dict[str, list[Path]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame_paths in selection.values():
        for frame_path in frame_paths:
            shutil.copy(frame_path, output_dir / frame_path.name)


def build_report(
    images_dir: Path, min_distance: int, extracted: dict[str, list[Path]], selection: dict[str, list[Path]]
) -> dict:
    per_session = {
        session: {"extracted": len(extracted[session]), "kept": len(selection[session])}
        for session in sorted(extracted)
    }
    return {
        "images_dir": str(images_dir),
        "min_distance": min_distance,
        "sessions": len(extracted),
        "total_extracted": sum(len(v) for v in extracted.values()),
        "total_kept": sum(len(v) for v in selection.values()),
        "per_session": per_session,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--min-distance",
        type=int,
        default=10,
        help="Min phash Hamming distance from the last kept frame to keep a new one. "
        "Higher = more aggressive thinning.",
    )
    parser.add_argument(
        "--report", type=Path, default=Path("data/metadata/round2_frame_selection.json")
    )
    args = parser.parse_args()

    setup_logging()
    extracted = group_by_session(args.images)
    selection = {
        session: thin_session(frame_paths, args.min_distance)
        for session, frame_paths in extracted.items()
    }
    write_selected_frames(selection, args.output)

    report = build_report(args.images, args.min_distance, extracted, selection)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")

    logger.info(
        "Thinned %d extracted frames -> %d kept across %d sessions (min_distance=%d)",
        report["total_extracted"],
        report["total_kept"],
        report["sessions"],
        args.min_distance,
    )
    logger.info("Selected frames written to %s", args.output)
    logger.info("Report written to %s", args.report)


if __name__ == "__main__":
    main()
