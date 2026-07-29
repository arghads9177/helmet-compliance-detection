"""Combining an already-assembled base dataset with a freshly-split flat source into one
new dataset version -- the operation used to merge helmet-dataset-v3 with Round 2's
mobile-video frames."""
import csv

from PIL import Image

from scripts.dataset_split.combine_datasets import combine


def make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (10, 20, 30)).save(path)


def make_base_dataset(base_dir, layout):
    """layout: {split: [(filename, label_lines)]}. Mirrors split_dataset.py's
    assemble_split, which always creates all three split directories up front even when
    a split ends up empty."""
    for split in ("train", "val", "test"):
        (base_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (base_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split, files in layout.items():
        for filename, label_lines in files:
            make_image(base_dir / "images" / split / filename)
            label_path = base_dir / "labels" / split / f"{filename.rsplit('.', 1)[0]}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))


def make_flat_source(tmp_path, name, files, assignment):
    """files: [(filename, label_lines)]; assignment: {filename: split}."""
    images_dir = tmp_path / f"{name}_images"
    labels_dir = tmp_path / f"{name}_labels"
    for filename, label_lines in files:
        make_image(images_dir / filename)
        label_path = labels_dir / f"{filename.rsplit('.', 1)[0]}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

    split_csv = tmp_path / f"{name}_splits.csv"
    with split_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split"])
        for filename, split in sorted(assignment.items()):
            writer.writerow([filename, split])

    return images_dir, labels_dir, split_csv


def test_combine_preserves_base_split_and_assembles_flat_source(tmp_path):
    base_dir = tmp_path / "base"
    make_base_dataset(
        base_dir,
        {
            "train": [("a.jpg", ["0 0.5 0.5 0.2 0.2"])],
            "val": [("b.jpg", [])],
            "test": [],
        },
    )
    images_dir, labels_dir, split_csv = make_flat_source(
        tmp_path,
        "round2",
        [("video_1_frame000000.jpg", ["1 0.5 0.5 0.1 0.1"]), ("video_1_frame000010.jpg", [])],
        {"video_1_frame000000.jpg": "train", "video_1_frame000010.jpg": "test"},
    )
    output_dir = tmp_path / "combined"

    combined = combine(base_dir, [(images_dir, labels_dir, split_csv)], output_dir)

    assert combined["base"] == {"a.jpg": "train", "b.jpg": "val"}
    assert (output_dir / "images" / "train" / "a.jpg").exists()
    assert (output_dir / "images" / "train" / "video_1_frame000000.jpg").exists()
    assert (output_dir / "images" / "val" / "b.jpg").exists()
    assert (output_dir / "images" / "test" / "video_1_frame000010.jpg").exists()
    assert (output_dir / "labels" / "train" / "video_1_frame000000.txt").read_text().strip() == (
        "1 0.5 0.5 0.1 0.1"
    )


def test_combine_rejects_filename_collision_between_sources(tmp_path):
    base_dir = tmp_path / "base"
    make_base_dataset(base_dir, {"train": [("dup.jpg", [])], "val": [], "test": []})
    images_dir, labels_dir, split_csv = make_flat_source(
        tmp_path, "round2", [("dup.jpg", [])], {"dup.jpg": "train"}
    )

    try:
        combine(base_dir, [(images_dir, labels_dir, split_csv)], tmp_path / "combined")
        assert False, "expected a collision ValueError"
    except ValueError as exc:
        assert "dup.jpg" in str(exc)


def test_combine_raises_on_image_missing_from_split_csv(tmp_path):
    base_dir = tmp_path / "base"
    make_base_dataset(base_dir, {"train": [], "val": [], "test": []})
    images_dir, labels_dir, split_csv = make_flat_source(
        tmp_path, "round2", [("known.jpg", [])], {"known.jpg": "train"}
    )
    make_image(images_dir / "unknown.jpg")  # present on disk, absent from the split csv

    try:
        combine(base_dir, [(images_dir, labels_dir, split_csv)], tmp_path / "combined")
        assert False, "expected a missing-from-csv ValueError"
    except ValueError as exc:
        assert "unknown.jpg" in str(exc)
