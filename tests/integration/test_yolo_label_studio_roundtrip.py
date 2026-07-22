"""YOLO -> Label Studio -> YOLO round trip must preserve box geometry and class,
since this is the human-review hand-off/hand-back path for Phase 1 (§6.2)."""
import json

import pytest
from PIL import Image

from scripts.annotation.label_studio_to_yolo import (
    convert_export,
    percent_box_to_yolo,
    task_to_yolo_lines,
)
from scripts.annotation.yolo_to_label_studio import build_task, yolo_box_to_percent

CLASS_NAMES = ["helmet", "no_helmet"]


def test_yolo_to_percent_and_back_is_identity():
    cx, cy, w, h = 0.4, 0.6, 0.2, 0.3
    percent = yolo_box_to_percent(cx, cy, w, h)
    cx2, cy2, w2, h2 = percent_box_to_yolo(percent)
    assert cx2 == pytest.approx(cx)
    assert cy2 == pytest.approx(cy)
    assert w2 == pytest.approx(w)
    assert h2 == pytest.approx(h)


def test_build_task_and_task_to_yolo_lines_roundtrip(tmp_path):
    document_root = tmp_path
    image_path = document_root / "images" / "img1.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(image_path)

    label_path = document_root / "labels" / "img1.txt"
    label_path.parent.mkdir(parents=True)
    label_path.write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.05 0.05\n")

    task = build_task(image_path, label_path, document_root, CLASS_NAMES, "test-model")
    assert task["data"]["filename"] == "img1.jpg"
    assert task["data"]["image"] == "/data/local-files/?d=images/img1.jpg"

    # Simulate a Label Studio export: predictions accepted as-is into an annotation.
    exported_task = {
        "data": task["data"],
        "annotations": [
            {"updated_at": "2026-07-20T00:00:00Z", "result": task["predictions"][0]["result"]}
        ],
    }
    lines = task_to_yolo_lines(exported_task, CLASS_NAMES)
    assert lines == ["0 0.500000 0.500000 0.200000 0.400000", "1 0.100000 0.100000 0.050000 0.050000"]


def test_convert_export_skips_unreviewed_tasks(tmp_path):
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps(
            [
                {"data": {"filename": "reviewed.jpg"}, "annotations": [{"updated_at": "t", "result": []}]},
                {"data": {"filename": "unreviewed.jpg"}, "annotations": []},
            ]
        )
    )
    labels_output = tmp_path / "labels_out"

    stats = convert_export(export_path, labels_output, CLASS_NAMES, require_all_reviewed=False)

    assert stats == {"written": 1, "skipped_unreviewed": 1}
    assert (labels_output / "reviewed.txt").exists()
    assert not (labels_output / "unreviewed.txt").exists()


def test_convert_export_require_all_reviewed_raises(tmp_path):
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps([{"data": {"filename": "unreviewed.jpg"}, "annotations": []}])
    )
    labels_output = tmp_path / "labels_out"

    with pytest.raises(ValueError):
        convert_export(export_path, labels_output, CLASS_NAMES, require_all_reviewed=True)
