"""Batch video-frame extraction aggregation, exercised against tiny synthetic clips
(a real corrupt-file case is exercised via the RuntimeError path, not a truly broken
video, since building an unreadable-but-present .mp4 is unreliable across environments)."""
import cv2
import numpy as np

from scripts.preprocessing.extract_mobile_video_frames import extract_all, list_videos


def make_video(path, num_frames: int, size=(32, 32)):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for i in range(num_frames):
        img = np.full((size[1], size[0], 3), i % 256, dtype="uint8")
        writer.write(img)
    writer.release()
    return path


def test_list_videos_filters_by_extension(tmp_path):
    videos = tmp_path / "videos"
    make_video(videos / "clip1.mp4", 3)
    (videos / "notes.txt").write_text("not a video")

    assert [p.name for p in list_videos(videos)] == ["clip1.mp4"]


def test_extract_all_aggregates_across_clips(tmp_path):
    videos = tmp_path / "videos"
    make_video(videos / "clip_a.mp4", num_frames=10)
    make_video(videos / "clip_b.mp4", num_frames=7)
    output = tmp_path / "extracted"

    report = extract_all(videos, output, every_nth=3)

    assert report["clips_processed"] == 2
    assert report["clips_failed"] == []
    # frames 0,3,6,9 -> 4 saved for a 10-frame clip; frames 0,3,6 -> 3 for a 7-frame clip
    assert report["frames_per_clip"]["clip_a"] == 4
    assert report["frames_per_clip"]["clip_b"] == 3
    assert report["total_frames_saved"] == 7

    saved_names = sorted(p.name for p in output.iterdir())
    assert saved_names[0].startswith("clip_a_frame")
    assert len(saved_names) == 7


def test_extract_all_continues_past_an_unopenable_video(tmp_path):
    videos = tmp_path / "videos"
    make_video(videos / "good.mp4", num_frames=5)
    (videos / "broken.mp4").write_bytes(b"not a real video file")
    output = tmp_path / "extracted"

    report = extract_all(videos, output, every_nth=2)

    assert report["clips_failed"] == ["broken.mp4"]
    assert report["frames_per_clip"] == {"good": 3}  # frames 0,2,4
