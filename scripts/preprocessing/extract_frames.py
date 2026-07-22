"""Extract frames from Phase-2 mobile recordings, per
docs/helmet-compliance-poc-spec.md §6.3: every 5th frame for high-movement clips, every
10th frame for low-movement clips.

Not runnable until mobile recordings exist under data/raw/mobile_recordings/ (Phase 1.2
of the implementation plan -- a manual recording session, out of scope for automation).

Output filenames follow `<session>_frame%06d.jpg`, the pattern
scripts/dataset_split/split_by_video.py expects for grouping frames by source clip.

Usage:
    uv run python -m scripts.preprocessing.extract_frames \
        --video data/raw/mobile_recordings/2026-07-22_session1_clip01.mp4 \
        --output data/interim/extracted_frames/2026-07-22_session1_clip01 \
        --every-nth 5
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def extract_frames(video_path: Path, output_dir: Path, every_nth: int) -> int:
    if every_nth < 1:
        raise ValueError("every_nth must be >= 1")

    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = video_path.stem

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_index = 0
    saved_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % every_nth == 0:
                out_path = output_dir / f"{session_id}_frame{frame_index:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved_count += 1
            frame_index += 1
    finally:
        capture.release()

    logger.info("Extracted %d frames (of %d total) from %s", saved_count, frame_index, video_path)
    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--every-nth",
        type=int,
        default=5,
        help="5 for high-movement clips, 10 for low-movement clips (spec §6.3)",
    )
    args = parser.parse_args()

    setup_logging()
    extract_frames(args.video, args.output, args.every_nth)


if __name__ == "__main__":
    main()
