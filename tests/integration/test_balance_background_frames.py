"""Capping the background-image share of an assembled split. Excess negatives depress
detection confidence and cost recall, but *which* ones get dropped matters -- the
redundant near-copies should go and the distinct scenes should stay."""
import pytest
from PIL import Image, ImageDraw

from scripts.preprocessing.balance_background_frames import (
    balance_split,
    partition_split,
    rebuild_assignment,
    select_diverse,
    target_background_count,
)


def make_scene(path, variant: int):
    """Distinct structure per variant so perceptual hashes are genuinely far apart;
    identical variants hash identically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([variant * 7 % 60, 5, variant * 7 % 60 + 50, 60], fill=(0, 0, 0))
    draw.ellipse([70, 70 + (variant * 5 % 30), 120, 120], fill=(30, 30, 30))
    img.save(path)


def make_split(dataset_dir, split, positives, backgrounds):
    """positives/backgrounds: list of (filename, variant)."""
    for filename, variant in positives:
        make_scene(dataset_dir / "images" / split / filename, variant)
        label = dataset_dir / "labels" / split / f"{filename.rsplit('.', 1)[0]}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n")
    for filename, variant in backgrounds:
        make_scene(dataset_dir / "images" / split / filename, variant)
        label = dataset_dir / "labels" / split / f"{filename.rsplit('.', 1)[0]}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("")


@pytest.mark.parametrize(
    "positive,ratio,expected",
    [
        (88, 0.12, 12),   # 12/(88+12) = 0.12 exactly
        (100, 0.10, 11),  # 11/111 = 0.099 <= 0.10; 12/112 = 0.107 would exceed
        (10, 0.0, 0),     # drop every background
        (0, 0.12, 0),
    ],
)
def test_target_background_count(positive, ratio, expected):
    assert target_background_count(positive, ratio) == expected


def test_target_background_count_rejects_ratio_of_one():
    with pytest.raises(ValueError):
        target_background_count(10, 1.0)


def test_partition_split_separates_empty_labels(tmp_path):
    dataset = tmp_path / "ds"
    make_split(dataset, "train", [("p1.jpg", 1)], [("b1.jpg", 2), ("b2.jpg", 3)])

    background, positive = partition_split(dataset, "train")

    assert [p.name for p in positive] == ["p1.jpg"]
    assert [p.name for p in background] == ["b1.jpg", "b2.jpg"]


def test_select_diverse_prefers_distinct_scenes_over_duplicates(tmp_path):
    """Three copies of one scene plus one different scene: keeping 2 must keep the
    different scene, not a second copy."""
    paths = []
    for name, variant in [("a1.jpg", 1), ("a2.jpg", 1), ("a3.jpg", 1), ("z.jpg", 40)]:
        p = tmp_path / name
        make_scene(p, variant)
        paths.append(p)

    kept = select_diverse(paths, keep_n=2)

    assert {p.name for p in kept} == {"a1.jpg", "z.jpg"}


def test_select_diverse_edge_cases(tmp_path):
    paths = []
    for i, name in enumerate(["a.jpg", "b.jpg"]):
        p = tmp_path / name
        make_scene(p, i)
        paths.append(p)

    assert select_diverse(paths, 0) == []
    assert select_diverse(paths, 5) == paths


def test_balance_split_dry_run_reports_without_deleting(tmp_path):
    dataset = tmp_path / "ds"
    make_split(
        dataset, "train",
        [(f"p{i}.jpg", i) for i in range(8)],
        [(f"b{i}.jpg", 20 + i) for i in range(8)],
    )

    report = balance_split(dataset, "train", max_ratio=0.2, apply=False)

    assert report["positive"] == 8
    assert report["background_before"] == 8
    assert report["background_kept"] == 2  # 2/(8+2) = 0.2
    assert report["background_dropped"] == 6
    assert len(list((dataset / "images" / "train").iterdir())) == 16  # nothing deleted


def test_balance_split_apply_deletes_images_and_labels(tmp_path):
    dataset = tmp_path / "ds"
    make_split(
        dataset, "train",
        [(f"p{i}.jpg", i) for i in range(8)],
        [(f"b{i}.jpg", 20 + i) for i in range(8)],
    )

    report = balance_split(dataset, "train", max_ratio=0.2, apply=True)

    remaining = sorted(p.name for p in (dataset / "images" / "train").iterdir())
    assert len(remaining) == 10
    assert sum(1 for n in remaining if n.startswith("p")) == 8
    for dropped in report["dropped_files"]:
        stem = dropped.rsplit(".", 1)[0]
        assert not (dataset / "images" / "train" / dropped).exists()
        assert not (dataset / "labels" / "train" / f"{stem}.txt").exists()


def test_balance_split_is_a_noop_when_already_under_ratio(tmp_path):
    dataset = tmp_path / "ds"
    make_split(dataset, "train", [(f"p{i}.jpg", i) for i in range(20)], [("b0.jpg", 50)])

    report = balance_split(dataset, "train", max_ratio=0.12, apply=True)

    assert report["background_dropped"] == 0
    assert (dataset / "images" / "train" / "b0.jpg").exists()


def test_rebuild_assignment_reflects_disk_after_balancing(tmp_path):
    dataset = tmp_path / "ds"
    make_split(dataset, "train", [("p1.jpg", 1)], [("b1.jpg", 2), ("b2.jpg", 3)])
    make_split(dataset, "val", [("v1.jpg", 4)], [])
    make_split(dataset, "test", [("t1.jpg", 5)], [])

    balance_split(dataset, "train", max_ratio=0.0, apply=True)
    assignment = rebuild_assignment(dataset)

    assert assignment == {"p1.jpg": "train", "v1.jpg": "val", "t1.jpg": "test"}
