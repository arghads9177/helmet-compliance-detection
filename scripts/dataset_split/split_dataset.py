"""Split a reviewed image-level dataset into train/val/test and assemble it into
`data/processed/{images,labels}/{train,val,test}/` + `dataset.yaml`, ready for Phase 2
fine-tuning.

Use this for still-image sources (the GitHub helmet subset in `data/raw/images/`), where
each image is an independent scene. Video frames must **not** go through here — adjacent
frames of one clip are near-duplicates and would leak across splits; use
`scripts/dataset_split/split_by_video.py` for those.

The split is **stratified by the class composition of each image** (`helmet_only`,
`no_helmet_only`, `mixed`, `background`) rather than uniformly random, so a small val/test
split cannot end up with almost no `no_helmet` examples — the class the whole alerting
feature depends on. Within each stratum, filenames are shuffled with a fixed seed, so the
same inputs always produce the same split.

Usage:
    uv run python -m scripts.dataset_split.split_dataset \
        --images data/raw/images \
        --labels data/interim/reviewed_labels \
        --output data/processed \
        --train 0.8 --val 0.1 --test 0.1 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

from scripts.dataset_split.split_by_video import write_split_csv
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")
CLASS_NAMES = {0: "helmet", 1: "no_helmet"}


def read_class_ids(label_path: Path) -> list[int]:
    if not label_path.exists():
        return []
    return [
        int(line.split()[0])
        for line in label_path.read_text().splitlines()
        if line.strip()
    ]


def stratum_for(class_ids: list[int]) -> str:
    """Bucket an image by which classes it contains — the quantity the split must keep
    proportional across train/val/test."""
    unique = set(class_ids)
    if not unique:
        return "background"
    if unique == {0}:
        return "helmet_only"
    if unique == {1}:
        return "no_helmet_only"
    return "mixed"


def stratified_split(
    strata: dict[str, list[str]],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int = 42,
) -> dict[str, str]:
    """Assign every filename to a split, keeping each stratum's proportions. Returns
    {filename: split_name}."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1.0")

    rng = random.Random(seed)
    assignment: dict[str, str] = {}

    for stratum in sorted(strata):
        filenames = sorted(strata[stratum])
        rng.shuffle(filenames)
        n = len(filenames)
        n_train = round(n * train_frac)
        n_val = round(n * val_frac)
        # A stratum of 1-2 images would otherwise round entirely into train; give val and
        # test the tail so every stratum is represented in the evaluation splits when the
        # count allows it at all.
        if n >= 3:
            n_train = min(n_train, n - 2)
            n_val = max(1, min(n_val, n - n_train - 1))

        for i, filename in enumerate(filenames):
            if i < n_train:
                assignment[filename] = "train"
            elif i < n_train + n_val:
                assignment[filename] = "val"
            else:
                assignment[filename] = "test"

    return assignment


def read_split_csv(path: Path) -> dict[str, str]:
    """Read a `filename,split` CSV as written by `write_split_csv` into an assignment
    dict. Used by --from-split-csv to inherit a prior version's train/val/test
    assignment exactly, instead of re-stratifying -- keeps a head-vs-person (or any
    other) A/B comparison from being confounded by different images landing in
    different splits."""
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return {row["filename"]: row["split"] for row in reader}


def assignment_from_split_csv(
    image_names: set[str], split_csv_path: Path
) -> tuple[dict[str, str], list[str]]:
    """Restrict an inherited filename,split CSV to the images actually present. Returns
    (assignment, missing_from_csv) -- images present here but absent from the CSV,
    mirroring build_strata's (strata, missing_labels) shape."""
    inherited = read_split_csv(split_csv_path)
    assignment = {name: inherited[name] for name in image_names if name in inherited}
    missing_from_csv = sorted(image_names - inherited.keys())
    return assignment, missing_from_csv


def build_strata(images_dir: Path, labels_dir: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Group image filenames by class-composition stratum. Images with no label file are
    returned separately — an unlabeled image is a review gap, not a background negative,
    so it is never silently trained on as one."""
    strata: dict[str, list[str]] = defaultdict(list)
    missing_labels: list[str] = []

    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(image_path.name)
            continue
        strata[stratum_for(read_class_ids(label_path))].append(image_path.name)

    return dict(strata), missing_labels


def assemble_split(
    images_dir: Path,
    labels_dir: Path,
    assignment: dict[str, str],
    output_dir: Path,
) -> dict[str, int]:
    """Copy images + labels into output_dir/{images,labels}/{train,val,test}/."""
    for split in SPLITS:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {split: 0 for split in SPLITS}
    for filename, split in sorted(assignment.items()):
        stem = Path(filename).stem
        shutil.copy2(images_dir / filename, output_dir / "images" / split / filename)
        shutil.copy2(labels_dir / f"{stem}.txt", output_dir / "labels" / split / f"{stem}.txt")
        counts[split] += 1
    return counts


def write_dataset_yaml(output_dir: Path) -> Path:
    """Ultralytics dataset descriptor. `path` is absolute and local; the Colab notebook
    (Phase 2) rewrites it to the Drive mount path after upload."""
    path = output_dir / "dataset.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "path": str(output_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(CLASS_NAMES),
                "names": {i: name for i, name in sorted(CLASS_NAMES.items())},
            },
            sort_keys=False,
        )
    )
    return path


def collect_statistics(output_dir: Path) -> list[dict]:
    """Per-split box and image counts, for data/metadata/statistics.csv."""
    rows = []
    totals = {"images": 0, "helmet_boxes": 0, "no_helmet_boxes": 0, "background_images": 0}

    for split in SPLITS:
        row = {"split": split, "images": 0, "helmet_boxes": 0, "no_helmet_boxes": 0,
               "background_images": 0}
        for label_path in sorted((output_dir / "labels" / split).glob("*.txt")):
            class_ids = read_class_ids(label_path)
            row["images"] += 1
            if not class_ids:
                row["background_images"] += 1
            for class_id in class_ids:
                row[f"{CLASS_NAMES[class_id]}_boxes"] += 1
        rows.append(row)
        for key in totals:
            totals[key] += row[key]

    rows.append({"split": "total", **totals})
    return rows


def write_statistics_csv(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "images", "helmet_boxes", "no_helmet_boxes", "background_images"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-csv", type=Path, default=Path("data/metadata/splits/image_splits.csv")
    )
    parser.add_argument(
        "--from-split-csv",
        type=Path,
        default=None,
        help="Inherit a prior version's train/val/test assignment from a "
        "filename,split CSV (as written by --split-csv) instead of re-stratifying. "
        "Keeps a comparison between dataset versions from being confounded by a "
        "different split.",
    )
    parser.add_argument("--statistics", type=Path, default=Path("data/metadata/statistics.csv"))
    parser.add_argument(
        "--allow-missing-labels",
        action="store_true",
        help="Skip images that have no label file instead of failing.",
    )
    args = parser.parse_args()

    setup_logging()
    image_names = {
        p.name for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    }

    if args.from_split_csv:
        assignment, missing_from_csv = assignment_from_split_csv(image_names, args.from_split_csv)
        if missing_from_csv:
            logger.error(
                "%d images have no entry in %s: %s",
                len(missing_from_csv), args.from_split_csv, missing_from_csv[:20],
            )
            raise SystemExit(1)

        missing_labels = sorted(
            name for name in assignment if not (args.labels / f"{Path(name).stem}.txt").exists()
        )
        if missing_labels:
            logger.warning(
                "%d images have no label file: %s", len(missing_labels), missing_labels[:20]
            )
            if not args.allow_missing_labels:
                logger.error(
                    "Refusing to split with unlabeled images -- finish the review pass, or pass "
                    "--allow-missing-labels to exclude them."
                )
                raise SystemExit(1)
            assignment = {
                name: split for name, split in assignment.items() if name not in missing_labels
            }
    else:
        strata, missing_labels = build_strata(args.images, args.labels)

        if missing_labels:
            logger.warning(
                "%d images have no label file: %s", len(missing_labels), missing_labels[:20]
            )
            if not args.allow_missing_labels:
                logger.error(
                    "Refusing to split with unlabeled images -- finish the review pass, or pass "
                    "--allow-missing-labels to exclude them."
                )
                raise SystemExit(1)

        for stratum, filenames in sorted(strata.items()):
            logger.info("Stratum %-15s %d images", stratum, len(filenames))

        assignment = stratified_split(strata, args.train, args.val, args.test, args.seed)

    counts = assemble_split(args.images, args.labels, assignment, args.output)
    logger.info("Assembled %s into %s", counts, args.output)

    dataset_yaml = write_dataset_yaml(args.output)
    write_split_csv(assignment, args.split_csv)
    rows = collect_statistics(args.output)
    write_statistics_csv(rows, args.statistics)

    for row in rows:
        logger.info(
            "%-6s images=%d helmet=%d no_helmet=%d background=%d",
            row["split"], row["images"], row["helmet_boxes"], row["no_helmet_boxes"],
            row["background_images"],
        )
    logger.info("Wrote %s, %s, %s", dataset_yaml, args.split_csv, args.statistics)


if __name__ == "__main__":
    main()
