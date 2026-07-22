"""Integrity gate for a freshly-collected raw image directory, run *before* any
labelling work: find unreadable/truncated/zero-dimension images and duplicate images,
and remove them so no reviewer time is spent on files that cannot be trained on.

Two kinds of duplicate are detected:
  * **exact** — byte-identical content (SHA-256), the common case when a public dataset
    ships the same photo under two filenames;
  * **near** — visually identical but not byte-identical (perceptual hash within
    --phash-threshold Hamming distance), e.g. re-encoded or resized copies.

Both matter for the same reason: a duplicate that lands in two different splits leaks
the test set into training and inflates the reported metrics.

Within each duplicate group the first filename in sorted order is kept and the rest are
removed. Removal is opt-in: without --apply the script only reports (and exits 1 if
anything was found, so it can gate a pipeline). With --apply, rejects are moved into
--rejected-dir by default -- pass --on-reject delete to unlink them instead.

Usage:
    uv run python -m scripts.validation.validate_raw_images --images data/raw/images
    uv run python -m scripts.validation.validate_raw_images --images data/raw/images --apply
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError

from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_REJECTED_DIR = Path("data/interim/rejected")


@dataclass
class DuplicateGroup:
    kind: str  # "exact" | "near"
    keep: str
    drop: list[str]


@dataclass
class RawImageReport:
    images_dir: str = ""
    total_images: int = 0
    corrupted: list[str] = field(default_factory=list)
    duplicate_groups: list[DuplicateGroup] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    action: str = "report-only"

    @property
    def duplicate_files(self) -> list[str]:
        return [name for group in self.duplicate_groups for name in group.drop]

    @property
    def rejected_files(self) -> list[str]:
        return self.corrupted + self.duplicate_files

    @property
    def is_clean(self) -> bool:
        return not self.rejected_files

    @property
    def kept_images(self) -> int:
        return self.total_images - len(self.rejected_files)


def list_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def content_hash(image_path: Path) -> str:
    digest = hashlib.sha256()
    with image_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_image_fingerprint(image_path: Path) -> tuple[str, imagehash.ImageHash] | None:
    """(sha256, perceptual hash) for a fully-decodable image, or None if the file is
    corrupt. `verify()` alone only checks the header, so the image is decoded a second
    time with `load()` -- that is what catches the truncated JPEGs that otherwise blow
    up mid-training."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
            if width == 0 or height == 0:
                return None
            phash = imagehash.phash(img)
    except (UnidentifiedImageError, OSError, ValueError):
        return None
    return content_hash(image_path), phash


def group_near_duplicates(
    phashes: dict[str, imagehash.ImageHash], threshold: int
) -> list[list[str]]:
    """Greedy single-pass grouping of visually-similar images. Each image joins the
    first existing group whose representative is within `threshold` Hamming distance;
    otherwise it starts a new group. Deterministic given sorted input, and O(n * groups)
    rather than O(n^2) on datasets with few duplicates."""
    representatives: list[tuple[str, imagehash.ImageHash]] = []
    groups: dict[str, list[str]] = {}

    for name in sorted(phashes):
        phash = phashes[name]
        for rep_name, rep_hash in representatives:
            if phash - rep_hash <= threshold:
                groups[rep_name].append(name)
                break
        else:
            representatives.append((name, phash))
            groups[name] = [name]

    return [members for members in groups.values() if len(members) > 1]


def scan_raw_images(images_dir: Path, phash_threshold: int = 0) -> RawImageReport:
    report = RawImageReport(images_dir=str(images_dir))
    image_paths = list_images(images_dir)
    report.total_images = len(image_paths)

    by_content: dict[str, list[str]] = {}
    phashes: dict[str, imagehash.ImageHash] = {}

    for image_path in image_paths:
        fingerprint = read_image_fingerprint(image_path)
        if fingerprint is None:
            report.corrupted.append(image_path.name)
            continue
        sha, phash = fingerprint
        by_content.setdefault(sha, []).append(image_path.name)
        phashes[image_path.name] = phash

    exact_duplicate_names: set[str] = set()
    for names in by_content.values():
        if len(names) > 1:
            keep, *drop = sorted(names)
            report.duplicate_groups.append(DuplicateGroup("exact", keep, drop))
            exact_duplicate_names.update(drop)

    # Near-duplicate search runs over what survives exact deduplication, so an exact
    # duplicate is never reported twice under two different kinds.
    remaining = {name: h for name, h in phashes.items() if name not in exact_duplicate_names}
    for members in group_near_duplicates(remaining, phash_threshold):
        keep, *drop = members
        report.duplicate_groups.append(DuplicateGroup("near", keep, drop))

    return report


def apply_removals(
    report: RawImageReport,
    images_dir: Path,
    on_reject: str = "quarantine",
    rejected_dir: Path = DEFAULT_REJECTED_DIR,
) -> None:
    """Remove corrupt and duplicate files from images_dir, mutating `report.removed`.

    Quarantine (the default) moves rejects to <rejected_dir>/{corrupt,duplicates}/ so a
    wrong call is recoverable; delete unlinks them.
    """
    if on_reject not in {"quarantine", "delete"}:
        raise ValueError(f"Unknown --on-reject value: {on_reject}")

    buckets = [("corrupt", report.corrupted), ("duplicates", report.duplicate_files)]
    for bucket, names in buckets:
        for name in names:
            source = images_dir / name
            if not source.exists():
                logger.warning("Already gone, skipping: %s", name)
                continue
            if on_reject == "delete":
                source.unlink()
            else:
                destination_dir = rejected_dir / bucket
                destination_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(destination_dir / name))
            report.removed.append(name)

    report.action = f"{on_reject}d" if on_reject == "delete" else "quarantined"


def write_report(report: RawImageReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    payload["kept_images"] = report.kept_images
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=0,
        help="Max Hamming distance between perceptual hashes to call two images "
        "near-duplicates. 0 = visually identical only; 5 is a typical loose setting.",
    )
    parser.add_argument("--apply", action="store_true", help="Actually remove the rejects.")
    parser.add_argument("--on-reject", choices=("quarantine", "delete"), default="quarantine")
    parser.add_argument("--rejected-dir", type=Path, default=DEFAULT_REJECTED_DIR)
    parser.add_argument(
        "--report", type=Path, default=Path("data/metadata/raw_image_validation.json")
    )
    args = parser.parse_args()

    setup_logging()
    report = scan_raw_images(args.images, args.phash_threshold)

    logger.info("Scanned %d images in %s", report.total_images, args.images)
    logger.info("Corrupted: %d", len(report.corrupted))
    logger.info(
        "Duplicate groups: %d (%d files to remove)",
        len(report.duplicate_groups),
        len(report.duplicate_files),
    )
    for group in report.duplicate_groups[:20]:
        logger.info("  %s duplicate: keep %s, drop %s", group.kind, group.keep, group.drop)
    if report.corrupted:
        logger.warning("Corrupted images: %s", report.corrupted[:20])

    if args.apply and not report.is_clean:
        apply_removals(report, args.images, args.on_reject, args.rejected_dir)
        logger.info("Removed %d files (%s)", len(report.removed), report.action)

    write_report(report, args.report)
    logger.info("Report written to %s", args.report)
    logger.info("Usable images: %d", report.kept_images)

    if not report.is_clean and not args.apply:
        logger.warning("Re-run with --apply to remove the %d rejects.", len(report.rejected_files))
        raise SystemExit(1)

    if report.is_clean:
        logger.info("Raw image set is clean: no corrupt files, no duplicates.")


if __name__ == "__main__":
    main()
