"""Sequential per-session near-duplicate thinning, the redundancy-removal step between
video frame extraction and human review."""
from PIL import Image, ImageDraw

from scripts.preprocessing.thin_video_frames import (
    build_report,
    group_by_session,
    thin_frames,
    thin_session,
)


def make_scene(path, scene: str):
    """Two visually distinct, high-contrast scenes so their perceptual hashes are
    guaranteed far apart -- unlike near-identical frames of the same paused moment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (128, 128), (0, 0, 0) if scene == "a" else (255, 255, 255))
    draw = ImageDraw.Draw(img)
    if scene == "a":
        draw.rectangle([10, 10, 50, 50], fill=(255, 255, 255))
    else:
        draw.ellipse([70, 70, 118, 118], fill=(0, 0, 0))
    img.save(path)
    return path


def make_session_frames(images_dir, session: str, scenes: list[str]):
    paths = []
    for i, scene in enumerate(scenes):
        path = images_dir / f"{session}_frame{i:06d}.jpg"
        make_scene(path, scene)
        paths.append(path)
    return paths


def test_group_by_session_splits_by_filename_prefix(tmp_path):
    images = tmp_path / "images"
    make_session_frames(images, "video_1", ["a", "a"])
    make_session_frames(images, "video_2", ["b", "b", "b"])

    sessions = group_by_session(images)

    assert set(sessions) == {"video_1", "video_2"}
    assert len(sessions["video_1"]) == 2
    assert len(sessions["video_2"]) == 3


def test_static_stretch_collapses_to_first_frame(tmp_path):
    images = tmp_path / "images"
    frames = make_session_frames(images, "video_1", ["a", "a", "a", "a"])

    kept = thin_session(frames, min_distance=10)

    assert kept == [frames[0]]


def test_scene_change_is_kept_as_a_new_frame(tmp_path):
    images = tmp_path / "images"
    frames = make_session_frames(images, "video_1", ["a", "a", "a", "b", "b"])

    kept = thin_session(frames, min_distance=10)

    assert kept == [frames[0], frames[3]]


def test_first_frame_always_kept_even_alone(tmp_path):
    images = tmp_path / "images"
    frames = make_session_frames(images, "video_1", ["a"])

    kept = thin_session(frames, min_distance=10)

    assert kept == frames


def test_thinning_is_independent_per_session(tmp_path):
    images = tmp_path / "images"
    make_session_frames(images, "video_1", ["a", "a", "a"])
    make_session_frames(images, "video_2", ["b", "a", "b"])

    selection = thin_frames(images, min_distance=10)

    assert len(selection["video_1"]) == 1
    assert len(selection["video_2"]) == 3  # every frame is a scene change from the last


def test_report_counts_extracted_and_kept_per_session(tmp_path):
    images = tmp_path / "images"
    make_session_frames(images, "video_1", ["a", "a", "b"])

    extracted = group_by_session(images)
    selection = thin_frames(images, min_distance=10)
    report = build_report(images, 10, extracted, selection)

    assert report["sessions"] == 1
    assert report["total_extracted"] == 3
    assert report["total_kept"] == 2
    assert report["per_session"]["video_1"] == {"extracted": 3, "kept": 2}
