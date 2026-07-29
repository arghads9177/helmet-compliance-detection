"""Batch wrapper around scripts.preprocessing.extract_frames for a directory of Phase-1
Round-2 mobile-recording clips (docs/workflow/dataset_plan.md "Round 2"). Extracts every
Nth frame from each clip into one shared output directory -- filenames are prefixed by
the video's stem, so `scripts/dataset_split/split_by_video.py`'s
`<session>_frame%06d.jpg` grouping works unchanged across clips without collision.

This intentionally over-collects frames (redundancy is removed by the separate thinning
step, scripts/preprocessing/thin_video_frames.py) rather than trying to guess a perfect
per-clip extraction rate up front.

Usage:
    uv run python -m scripts.preprocessing.extract_mobile_video_frames \
        --videos data/raw/videos \
        --output data/interim/extracted_frames \
        --every-nth 5 \
        --report data/metadata/round2_frame_extraction.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from scripts.preprocessing.extract_frames import extract_frames
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def list_videos(videos_dir: Path) -> list[Path]:
    return sorted(p for p in videos_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)


def extract_all(videos_dir: Path, output_dir: Path, every_nth: int) -> dict:
    video_paths = list_videos(videos_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_video: dict[str, int] = {}
    failed: list[str] = []
    total_frames_saved = 0

    for video_path in video_paths:
        try:
            saved = extract_frames(video_path, output_dir, every_nth)
        except RuntimeError as exc:
            logger.error("Failed to extract %s: %s", video_path, exc)
            failed.append(video_path.name)
            continue
        per_video[video_path.stem] = saved
        total_frames_saved += saved

    logger.info(
        "Extracted %d frames from %d/%d clips into %s",
        total_frames_saved,
        len(per_video),
        len(video_paths),
        output_dir,
    )

    return {
        "videos_dir": str(videos_dir),
        "output_dir": str(output_dir),
        "every_nth": every_nth,
        "clips_processed": len(per_video),
        "clips_failed": failed,
        "frames_per_clip": per_video,
        "total_frames_saved": total_frames_saved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every-nth", type=int, default=5)
    parser.add_argument(
        "--report", type=Path, default=Path("data/metadata/round2_frame_extraction.json")
    )
    args = parser.parse_args()

    setup_logging()
    report = extract_all(args.videos, args.output, args.every_nth)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Report written to %s", args.report)


if __name__ == "__main__":
    main()
