"""Dataset split: proportions, determinism, no cross-split leakage, and the guarantee
that `no_helmet` images reach val/test (the class the alerting feature depends on)."""
import pytest
import yaml
from PIL import Image

from scripts.dataset_split.split_by_video import write_split_csv
from scripts.dataset_split.split_dataset import (
    assemble_split,
    assignment_from_split_csv,
    build_strata,
    collect_statistics,
    stratified_split,
    stratum_for,
    write_dataset_yaml,
)

HELMET_BOX = "0 0.5 0.5 0.2 0.4\n"
NO_HELMET_BOX = "1 0.3 0.5 0.2 0.4\n"


def make_dataset(tmp_path, spec):
    """spec: {filename_stem: label_file_contents}."""
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for stem, content in spec.items():
        Image.new("RGB", (32, 32)).save(images / f"{stem}.jpg")
        (labels / f"{stem}.txt").write_text(content)
    return images, labels


@pytest.mark.parametrize(
    "class_ids,expected",
    [
        ([], "background"),
        ([0], "helmet_only"),
        ([0, 0], "helmet_only"),
        ([1], "no_helmet_only"),
        ([0, 1], "mixed"),
        ([1, 0, 1], "mixed"),
    ],
)
def test_stratum_for(class_ids, expected):
    assert stratum_for(class_ids) == expected


def test_build_strata_groups_by_class_composition(tmp_path):
    images, labels = make_dataset(
        tmp_path,
        {
            "a": HELMET_BOX,
            "b": NO_HELMET_BOX,
            "c": HELMET_BOX + NO_HELMET_BOX,
            "d": "",
        },
    )

    strata, missing = build_strata(images, labels)

    assert strata == {
        "helmet_only": ["a.jpg"],
        "no_helmet_only": ["b.jpg"],
        "mixed": ["c.jpg"],
        "background": ["d.jpg"],
    }
    assert missing == []


def test_build_strata_reports_images_without_labels(tmp_path):
    images, labels = make_dataset(tmp_path, {"a": HELMET_BOX})
    Image.new("RGB", (32, 32)).save(images / "unlabeled.jpg")

    strata, missing = build_strata(images, labels)

    assert missing == ["unlabeled.jpg"]
    assert strata == {"helmet_only": ["a.jpg"]}


def test_split_proportions_and_no_overlap():
    strata = {
        "helmet_only": [f"h{i}.jpg" for i in range(60)],
        "no_helmet_only": [f"n{i}.jpg" for i in range(30)],
        "background": [f"b{i}.jpg" for i in range(10)],
    }

    assignment = stratified_split(strata, 0.8, 0.1, 0.1, seed=42)

    assert len(assignment) == 100
    counts = {split: sum(1 for s in assignment.values() if s == split) for split in
              ("train", "val", "test")}
    assert counts == {"train": 80, "val": 10, "test": 10}


def test_each_stratum_is_represented_in_every_split():
    strata = {
        "helmet_only": [f"h{i}.jpg" for i in range(60)],
        "no_helmet_only": [f"n{i}.jpg" for i in range(20)],
        "background": [f"b{i}.jpg" for i in range(6)],
    }

    assignment = stratified_split(strata, 0.8, 0.1, 0.1, seed=42)

    for prefix in ("h", "n", "b"):
        splits = {split for name, split in assignment.items() if name.startswith(prefix)}
        assert splits == {"train", "val", "test"}, f"stratum {prefix} missing from a split"


def test_tiny_stratum_still_reaches_val_and_test():
    """3 images in a stratum: naive rounding sends all 3 to train, leaving val/test blind
    to that class combination."""
    assignment = stratified_split({"mixed": ["a.jpg", "b.jpg", "c.jpg"]}, 0.8, 0.1, 0.1, seed=1)

    assert sorted(assignment.values()) == ["test", "train", "val"]


def test_split_is_deterministic_for_a_seed():
    strata = {"helmet_only": [f"h{i}.jpg" for i in range(40)]}

    first = stratified_split(strata, 0.8, 0.1, 0.1, seed=7)
    second = stratified_split(strata, 0.8, 0.1, 0.1, seed=7)
    other_seed = stratified_split(strata, 0.8, 0.1, 0.1, seed=8)

    assert first == second
    assert first != other_seed


def test_fractions_must_sum_to_one():
    with pytest.raises(ValueError):
        stratified_split({"helmet_only": ["a.jpg"]}, 0.7, 0.1, 0.1)


def test_assemble_copies_images_and_labels_and_writes_yaml(tmp_path):
    images, labels = make_dataset(
        tmp_path, {"a": HELMET_BOX, "b": NO_HELMET_BOX, "c": "", "d": HELMET_BOX}
    )
    output = tmp_path / "processed"
    assignment = {"a.jpg": "train", "b.jpg": "val", "c.jpg": "test", "d.jpg": "train"}

    counts = assemble_split(images, labels, assignment, output)

    assert counts == {"train": 2, "val": 1, "test": 1}
    assert (output / "images" / "train" / "a.jpg").exists()
    assert (output / "labels" / "train" / "a.txt").read_text() == HELMET_BOX
    assert (output / "images" / "val" / "b.jpg").exists()
    assert (output / "labels" / "test" / "c.txt").read_text() == ""

    dataset_yaml = yaml.safe_load(write_dataset_yaml(output).read_text())
    assert dataset_yaml["nc"] == 2
    assert dataset_yaml["names"] == {0: "helmet", 1: "no_helmet"}
    assert dataset_yaml["train"] == "images/train"

    stats = {row["split"]: row for row in collect_statistics(output)}
    assert stats["train"] == {
        "split": "train", "images": 2, "helmet_boxes": 2, "no_helmet_boxes": 0,
        "background_images": 0,
    }
    assert stats["test"]["background_images"] == 1
    assert stats["total"]["images"] == 4


def test_assignment_from_split_csv_matches_prior_version_exactly(tmp_path):
    """A v3-style rerun with --from-split-csv must reproduce a prior version's
    train/val/test assignment exactly, not re-stratify -- otherwise a head-vs-person
    comparison would be confounded by different images landing in different splits."""
    prior_assignment = {"a.jpg": "train", "b.jpg": "val", "c.jpg": "test", "d.jpg": "train"}
    split_csv = tmp_path / "image_splits.csv"
    write_split_csv(prior_assignment, split_csv)

    assignment, missing_from_csv = assignment_from_split_csv(
        set(prior_assignment), split_csv
    )

    assert assignment == prior_assignment
    assert missing_from_csv == []


def test_assignment_from_split_csv_reports_images_missing_from_csv(tmp_path):
    prior_assignment = {"a.jpg": "train", "b.jpg": "val"}
    split_csv = tmp_path / "image_splits.csv"
    write_split_csv(prior_assignment, split_csv)

    assignment, missing_from_csv = assignment_from_split_csv(
        {"a.jpg", "b.jpg", "new.jpg"}, split_csv
    )

    assert assignment == prior_assignment
    assert missing_from_csv == ["new.jpg"]
