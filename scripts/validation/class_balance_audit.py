"""Count helmet vs no_helmet boxes across a label directory and report the balance
against the spec's >=65/35 target (docs/helmet-compliance-poc-spec.md §6.2, §6.7).

Usage:
    uv run python -m scripts.validation.class_balance_audit --labels DIR
"""
from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

CLASS_NAMES = {0: "helmet", 1: "no_helmet"}
MIN_MAJORITY_FRACTION = 0.65


def audit_class_balance(labels_dir: Path) -> Counter:
    counts: Counter = Counter()
    background_count = 0
    for label_path in labels_dir.glob("*.txt"):
        lines = [line for line in label_path.read_text().splitlines() if line.strip()]
        if not lines:
            background_count += 1
            continue
        for line in lines:
            class_id = int(line.split()[0])
            counts[CLASS_NAMES.get(class_id, str(class_id))] += 1
    counts["_background_images"] = background_count
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()

    setup_logging()
    counts = audit_class_balance(args.labels)
    helmet = counts.get("helmet", 0)
    no_helmet = counts.get("no_helmet", 0)
    total = helmet + no_helmet

    logger.info("helmet: %d", helmet)
    logger.info("no_helmet: %d", no_helmet)
    logger.info("background images: %d", counts.get("_background_images", 0))

    if total == 0:
        logger.error("No class-2 boxes found -- cannot compute balance.")
        raise SystemExit(1)

    majority_fraction = max(helmet, no_helmet) / total
    logger.info("Majority class fraction: %.3f (target: <= %.2f)", majority_fraction, MIN_MAJORITY_FRACTION)

    if majority_fraction > MIN_MAJORITY_FRACTION:
        minority_name = "no_helmet" if helmet > no_helmet else "helmet"
        logger.warning(
            "Class imbalance exceeds 65/35 target -- %s is scarce (%d boxes). "
            "Supplement from SHWD per spec §6.2.",
            minority_name,
            min(helmet, no_helmet),
        )
        raise SystemExit(1)

    logger.info("Class balance within target.")


if __name__ == "__main__":
    main()
