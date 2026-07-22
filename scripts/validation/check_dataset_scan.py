"""Parse an Ultralytics dataset-scan log line and assert the reported background count
matches expectations. Ultralytics prints a line like:

    train: Scanning /path/to/labels... 1200 images, 84 backgrounds, 0 corrupt: 100%|...

Catches tools that silently drop unlabeled (background-negative) images, per
docs/helmet-compliance-poc-spec.md §6.5.

Usage:
    uv run python -m scripts.validation.check_dataset_scan --log-file FILE --expected-backgrounds 84
    # or pipe training stdout directly:
    yolo detect train ... 2>&1 | uv run python -m scripts.validation.check_dataset_scan --expected-backgrounds 84
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

SCAN_LINE_RE = re.compile(
    r"(?P<images>\d+)\s+images,\s+(?P<backgrounds>\d+)\s+backgrounds,\s+(?P<corrupt>\d+)\s+corrupt"
)


def parse_scan_line(text: str) -> dict[str, int] | None:
    """Return the last matching scan-line's counts, or None if no match found."""
    match = None
    for m in SCAN_LINE_RE.finditer(text):
        match = m
    if match is None:
        return None
    return {
        "images": int(match.group("images")),
        "backgrounds": int(match.group("backgrounds")),
        "corrupt": int(match.group("corrupt")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--expected-backgrounds", type=int, required=True)
    args = parser.parse_args()

    setup_logging()
    text = args.log_file.read_text() if args.log_file else sys.stdin.read()

    counts = parse_scan_line(text)
    if counts is None:
        logger.error("No Ultralytics dataset-scan line found in input.")
        raise SystemExit(1)

    logger.info("Scan reports: %s", counts)

    if counts["corrupt"] != 0:
        logger.error("Scan reports %d corrupt images.", counts["corrupt"])
        raise SystemExit(1)

    if counts["backgrounds"] != args.expected_backgrounds:
        logger.error(
            "Background count mismatch: scan reports %d, expected %d.",
            counts["backgrounds"],
            args.expected_backgrounds,
        )
        raise SystemExit(1)

    logger.info("Dataset scan matches expected background count.")


if __name__ == "__main__":
    main()
