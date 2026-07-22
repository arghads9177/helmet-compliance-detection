"""Raw-image intake gate: a corrupt file or a duplicate that reaches the labelling stage
costs reviewer time, and a duplicate that survives into two splits inflates test metrics."""
import json
import shutil

from PIL import Image, ImageDraw

from scripts.validation.validate_raw_images import (
    apply_removals,
    scan_raw_images,
    write_report,
)


def make_image(path, variant=0, size=(96, 96)):
    """Distinct-looking image per `variant`. Perceptual hashing is degenerate on flat
    single-colour images (they all hash alike), so each test image gets real structure
    and two images share a hash only when they are genuinely the same picture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (20 + variant * 11 % 200, 40, 60))
    draw = ImageDraw.Draw(img)
    offset = (variant * 13) % 40
    draw.rectangle([offset, offset, offset + 30, offset + 45], fill=(240, 200, 30))
    draw.ellipse([size[0] - 40 - offset, 10, size[0] - 10 - offset, 40], fill=(15, 15, 15))
    img.save(path)
    return path


def test_clean_directory_reports_no_issues(tmp_path):
    images = tmp_path / "images"
    make_image(images / "a.jpg", variant=1)
    make_image(images / "b.jpg", variant=2)

    report = scan_raw_images(images)

    assert report.total_images == 2
    assert report.is_clean
    assert report.kept_images == 2


def test_corrupt_and_non_image_files_are_flagged(tmp_path):
    images = tmp_path / "images"
    make_image(images / "good.jpg")
    (images / "truncated.jpg").write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    (images / "notes.md").write_text("ignored: not an image extension")

    report = scan_raw_images(images)

    assert report.total_images == 2  # notes.md is not scanned
    assert report.corrupted == ["truncated.jpg"]
    assert not report.is_clean


def test_exact_duplicates_keep_first_filename_only(tmp_path):
    images = tmp_path / "images"
    make_image(images / "a_original.jpg", variant=3)
    shutil.copy(images / "a_original.jpg", images / "b_copy.jpg")

    report = scan_raw_images(images)

    assert len(report.duplicate_groups) == 1
    group = report.duplicate_groups[0]
    assert group.kind == "exact"
    assert group.keep == "a_original.jpg"
    assert group.drop == ["b_copy.jpg"]
    assert report.kept_images == 1


def test_near_duplicate_rescaled_copy_flagged_within_threshold(tmp_path):
    """A rescaled, re-encoded copy is not byte-identical, so only the perceptual hash
    catches it -- and only once --phash-threshold tolerates the resampling drift."""
    images = tmp_path / "images"
    make_image(images / "a.jpg", variant=4)
    Image.open(images / "a.jpg").resize((192, 192)).save(images / "b_rescaled.jpg", quality=60)

    strict = scan_raw_images(images, phash_threshold=0)
    tolerant = scan_raw_images(images, phash_threshold=5)

    assert strict.duplicate_groups == []
    assert [g.kind for g in tolerant.duplicate_groups] == ["near"]
    assert tolerant.duplicate_groups[0].drop == ["b_rescaled.jpg"]


def test_exact_duplicate_not_double_reported_as_near_duplicate(tmp_path):
    images = tmp_path / "images"
    make_image(images / "a.jpg", variant=5)
    shutil.copy(images / "a.jpg", images / "b.jpg")
    shutil.copy(images / "a.jpg", images / "c.jpg")

    report = scan_raw_images(images, phash_threshold=5)

    assert len(report.duplicate_groups) == 1
    assert report.duplicate_groups[0].kind == "exact"
    assert report.duplicate_files == ["b.jpg", "c.jpg"]


def test_apply_removals_quarantines_by_default(tmp_path):
    images = tmp_path / "images"
    make_image(images / "keep.jpg", variant=6)
    shutil.copy(images / "keep.jpg", images / "zdup.jpg")
    (images / "broken.jpg").write_bytes(b"not an image")
    rejected = tmp_path / "rejected"

    report = scan_raw_images(images)
    apply_removals(report, images, on_reject="quarantine", rejected_dir=rejected)

    assert sorted(p.name for p in images.iterdir()) == ["keep.jpg"]
    assert (rejected / "corrupt" / "broken.jpg").exists()
    assert (rejected / "duplicates" / "zdup.jpg").exists()
    assert sorted(report.removed) == ["broken.jpg", "zdup.jpg"]


def test_apply_removals_delete_unlinks(tmp_path):
    images = tmp_path / "images"
    make_image(images / "keep.jpg", variant=7)
    shutil.copy(images / "keep.jpg", images / "zdup.jpg")

    report = scan_raw_images(images)
    apply_removals(report, images, on_reject="delete")

    assert sorted(p.name for p in images.iterdir()) == ["keep.jpg"]
    assert report.action == "deleted"


def test_report_json_records_counts(tmp_path):
    images = tmp_path / "images"
    make_image(images / "a.jpg", variant=8)
    shutil.copy(images / "a.jpg", images / "b.jpg")
    report_path = tmp_path / "meta" / "raw_image_validation.json"

    report = scan_raw_images(images)
    write_report(report, report_path)
    payload = json.loads(report_path.read_text())

    assert payload["total_images"] == 2
    assert payload["kept_images"] == 1
    assert payload["duplicate_groups"][0]["drop"] == ["b.jpg"]
