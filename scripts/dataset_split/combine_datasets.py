"""Combine an already-assembled processed dataset (images/labels already split into
train/val/test) with one or more freshly-split flat sources into one new dataset
version.

Built for helmet-dataset-v3 + Round 2 (mobile video frames): v3 is copied wholesale
(its split, decided when it was built, is preserved untouched), then each flat source is
assembled into the same output directory using its own filename->split CSV (as written by
split_dataset.py / split_by_video.py). Filenames must not collide between sources -- a
collision would silently overwrite one source's file with another's.

Reuses scripts.dataset_split.split_dataset's assemble/report helpers rather than
reimplementing them, so a combined dataset's dataset.yaml/statistics.csv are byte-for-byte
the same shape as any single-source one.

Usage:
    uv run python -m scripts.dataset_split.combine_datasets \
        --base data/processed_v3 \
        --source data/interim/round2_selected_frames data/interim/round2_reviewed_labels data/metadata/splits/round2_splits.csv \
        --output data/processed_v4 \
        --split-csv data/metadata/splits/v4_splits.csv \
        --statistics data/metadata/statistics_v4.csv
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from scripts.dataset_split.split_by_video import IMAGE_EXTENSIONS, write_split_csv
from scripts.dataset_split.split_dataset import (
    SPLITS,
    assemble_split,
    collect_statistics,
    read_split_csv,
    write_dataset_yaml,
    write_statistics_csv,
)
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def copy_base_dataset(base_dir: Path, output_dir: Path) -> dict[str, str]:
    """Copy an already-assembled dataset's images/labels wholesale, preserving its split.
    Returns the {filename: split} assignment it had, reconstructed from its directory
    layout (a base dataset built by split_dataset.py has no single split-csv path baked
    in, so the assignment is read back from where the files actually live)."""
    assignment: dict[str, str] = {}
    for split in SPLITS:
        images_out = output_dir / "images" / split
        labels_out = output_dir / "labels" / split
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        for image_path in sorted((base_dir / "images" / split).iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            shutil.copy2(image_path, images_out / image_path.name)
            label_path = base_dir / "labels" / split / f"{image_path.stem}.txt"
            shutil.copy2(label_path, labels_out / f"{image_path.stem}.txt")
            assignment[image_path.name] = split

    return assignment


def assemble_flat_source(
    images_dir: Path, labels_dir: Path, split_csv: Path, output_dir: Path
) -> dict[str, str]:
    image_names = {p.name for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    inherited = read_split_csv(split_csv)
    assignment = {name: inherited[name] for name in image_names if name in inherited}
    missing = sorted(image_names - inherited.keys())
    if missing:
        raise ValueError(f"{len(missing)} images have no entry in {split_csv}: {missing[:20]}")

    assemble_split(images_dir, labels_dir, assignment, output_dir)
    return assignment


def combine(
    base_dir: Path,
    flat_sources: list[tuple[Path, Path, Path]],
    output_dir: Path,
) -> dict[str, dict[str, str]]:
    """Returns {source_label: {filename: split}} for every source combined, source_label
    being "base" or the flat source's images_dir name."""
    combined = {"base": copy_base_dataset(base_dir, output_dir)}

    seen = set(combined["base"])
    for images_dir, labels_dir, split_csv in flat_sources:
        assignment = assemble_flat_source(images_dir, labels_dir, split_csv, output_dir)
        collision = seen & set(assignment)
        if collision:
            raise ValueError(
                f"{len(collision)} filenames from {images_dir} collide with an earlier "
                f"source: {sorted(collision)[:20]}"
            )
        seen |= set(assignment)
        combined[images_dir.name] = assignment

    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, required=True, help="Already-assembled processed dataset dir."
    )
    parser.add_argument(
        "--source",
        nargs=3,
        metavar=("IMAGES", "LABELS", "SPLIT_CSV"),
        action="append",
        default=[],
        dest="sources",
        help="A flat (images_dir, labels_dir, split_csv) source. Repeatable.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    args = parser.parse_args()

    setup_logging()
    flat_sources = [(Path(i), Path(l), Path(c)) for i, l, c in args.sources]
    combined = combine(args.base, flat_sources, args.output)

    full_assignment: dict[str, str] = {}
    for source_assignment in combined.values():
        full_assignment.update(source_assignment)

    dataset_yaml = write_dataset_yaml(args.output)
    write_split_csv(full_assignment, args.split_csv)
    rows = collect_statistics(args.output)
    write_statistics_csv(rows, args.statistics)

    for source_label, assignment in combined.items():
        counts: dict[str, int] = {}
        for split in assignment.values():
            counts[split] = counts.get(split, 0) + 1
        logger.info("Source %-25s %d images: %s", source_label, len(assignment), counts)

    for row in rows:
        logger.info(
            "%-6s images=%d helmet=%d no_helmet=%d background=%d",
            row["split"], row["images"], row["helmet_boxes"], row["no_helmet_boxes"],
            row["background_images"],
        )
    logger.info("Wrote %s, %s, %s", dataset_yaml, args.split_csv, args.statistics)


if __name__ == "__main__":
    main()
