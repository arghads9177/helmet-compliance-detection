import pytest

from ml.preprocessing.relabel_person_boxes import (
    Box,
    classify_person_boxes,
    clip_box,
    filter_person_detections,
    helmet_present_for_person,
    parse_voc_annotation_file,
    parse_yolo_label_file,
    relabel_image,
    to_yolo_label_line,
    write_yolo_labels,
)

PERSON = Box(x1=100, y1=100, x2=200, y2=400)  # 100 wide, 300 tall


def test_helmet_center_inside_upper_zone_is_helmet():
    # Upper 30% of a 300px-tall box spans y in [100, 190]. Center at y=150 qualifies.
    helmet = Box(x1=130, y1=130, x2=170, y2=170)
    assert helmet_present_for_person(PERSON, [helmet], helmet_zone_fraction=0.3) is True


def test_helmet_center_below_upper_zone_is_no_helmet():
    # Center at y=300 is well below the upper-30% cutoff (y=190).
    helmet_in_hand = Box(x1=130, y1=280, x2=170, y2=320)
    assert helmet_present_for_person(PERSON, [helmet_in_hand], helmet_zone_fraction=0.3) is False


def test_helmet_center_outside_horizontal_extent_is_no_helmet():
    # Vertically in-zone but centered well outside the person's x-range (someone else's helmet).
    other_persons_helmet = Box(x1=500, y1=110, x2=540, y2=150)
    assert helmet_present_for_person(PERSON, [other_persons_helmet]) is False


def test_no_helmet_boxes_at_all():
    assert helmet_present_for_person(PERSON, []) is False


def test_multiple_helmets_one_matches():
    far_away = Box(x1=900, y1=900, x2=940, y2=940)
    matching = Box(x1=130, y1=110, x2=170, y2=150)
    assert helmet_present_for_person(PERSON, [far_away, matching]) is True


def test_classify_person_boxes_mixed():
    matching_helmet = Box(x1=130, y1=110, x2=170, y2=150)
    no_match_person = Box(x1=1000, y1=1000, x2=1100, y2=1300)
    classified = classify_person_boxes([PERSON, no_match_person], [matching_helmet])
    names = [name for name, _ in classified]
    assert names == ["helmet", "no_helmet"]


def test_filter_person_detections_confidence_threshold():
    detections = [
        {"cls": 0, "conf": 0.9, "xyxy": (0, 0, 10, 10)},
        {"cls": 0, "conf": 0.2, "xyxy": (0, 0, 10, 10)},  # below threshold, dropped
        {"cls": 2, "conf": 0.95, "xyxy": (0, 0, 10, 10)},  # not a person, dropped
    ]
    boxes = filter_person_detections(detections, conf_threshold=0.4)
    assert len(boxes) == 1


def test_filter_person_detections_empty_input():
    assert filter_person_detections([], conf_threshold=0.4) == []


def test_clip_box_within_bounds_unchanged():
    box = Box(x1=10, y1=10, x2=50, y2=50)
    assert clip_box(box, img_width=100, img_height=100) == box


def test_clip_box_clamps_overflow():
    box = Box(x1=-5, y1=-2, x2=105, y2=103)
    assert clip_box(box, img_width=100, img_height=100) == Box(0, 0, 100, 100)


def test_filter_person_detections_clips_to_image_bounds():
    detections = [{"cls": 0, "conf": 0.9, "xyxy": (-1, -1, 101, 101)}]
    boxes = filter_person_detections(
        detections, conf_threshold=0.4, img_width=100, img_height=100
    )
    assert boxes == [Box(0, 0, 100, 100)]


def test_parse_yolo_label_file_missing_returns_empty(tmp_path):
    assert parse_yolo_label_file(tmp_path / "missing.txt", 100, 100) == []


def test_parse_yolo_label_file_filters_class_ids(tmp_path):
    label_path = tmp_path / "label.txt"
    label_path.write_text("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    only_helmet = parse_yolo_label_file(label_path, 100, 100, keep_class_ids={0})
    assert len(only_helmet) == 1
    assert only_helmet[0][0] == 0


def test_parse_yolo_label_file_pixel_conversion(tmp_path):
    label_path = tmp_path / "label.txt"
    label_path.write_text("0 0.5 0.5 0.2 0.4\n")
    parsed = parse_yolo_label_file(label_path, 200, 100)
    _, box = parsed[0]
    assert box == pytest.approx(Box(x1=80, y1=30, x2=120, y2=70))


def test_to_yolo_label_line_roundtrip():
    box = Box(x1=80, y1=30, x2=120, y2=70)
    line = to_yolo_label_line("no_helmet", box, img_width=200, img_height=100)
    class_id, cx, cy, w, h = line.split()
    assert class_id == "1"
    assert float(cx) == pytest.approx(0.5)
    assert float(cy) == pytest.approx(0.5)
    assert float(w) == pytest.approx(0.2)
    assert float(h) == pytest.approx(0.4)


def test_write_yolo_labels_empty_is_background_negative(tmp_path):
    output_path = tmp_path / "out.txt"
    write_yolo_labels([], 100, 100, output_path)
    assert output_path.exists()
    assert output_path.read_text() == ""


def test_write_yolo_labels_creates_parent_dirs(tmp_path):
    output_path = tmp_path / "nested" / "dir" / "out.txt"
    write_yolo_labels([("helmet", PERSON)], 300, 400, output_path)
    assert output_path.exists()
    assert len(output_path.read_text().splitlines()) == 1


def test_relabel_image_no_person_boxes(tmp_path):
    source_label = tmp_path / "src.txt"
    source_label.write_text("0 0.5 0.5 0.1 0.1\n")
    classified = relabel_image(
        detections=[],
        source_label_path=source_label,
        img_width=200,
        img_height=200,
    )
    assert classified == []


def test_relabel_image_end_to_end(tmp_path):
    # Person box occupies most of a 200x400 image; a helmet box sits in its upper zone.
    source_label = tmp_path / "src.txt"
    # helmet (class 0) centered at (0.5, 0.15) -> pixel (100, 60), within upper 30% of
    # a person spanning y in [40, 380] (zone cutoff y = 40 + 0.3*340 = 142).
    # reflective_jacket (class 1) must be discarded even though present.
    source_label.write_text("0 0.5 0.15 0.1 0.1\n1 0.5 0.6 0.3 0.3\n")
    detections = [{"cls": 0, "conf": 0.8, "xyxy": (20, 40, 180, 380)}]
    classified = relabel_image(
        detections=detections,
        source_label_path=source_label,
        img_width=200,
        img_height=400,
        source_helmet_class_id=0,
    )
    assert len(classified) == 1
    assert classified[0][0] == "helmet"


def test_relabel_image_discards_reflective_jacket_only_no_helmet_match(tmp_path):
    source_label = tmp_path / "src.txt"
    # Only a reflective_jacket (class 1) box present, positioned where a helmet would
    # match if it weren't filtered out -- confirms it's discarded, not just ignored by
    # geometry.
    source_label.write_text("1 0.5 0.15 0.1 0.1\n")
    detections = [{"cls": 0, "conf": 0.8, "xyxy": (20, 40, 180, 380)}]
    classified = relabel_image(
        detections=detections,
        source_label_path=source_label,
        img_width=200,
        img_height=400,
        source_helmet_class_id=0,
    )
    assert len(classified) == 1
    assert classified[0][0] == "no_helmet"


# --- Pascal-VOC source annotations (SHWD-style GitHub datasets) ---

VOC_XML = """<annotation>
  <size><width>200</width><height>400</height><depth>3</depth></size>
  <object>
    <name>hat</name>
    <bndbox><xmin>130</xmin><ymin>130</ymin><xmax>170</xmax><ymax>170</ymax></bndbox>
  </object>
  <object>
    <name>person</name>
    <bndbox><xmin>10</xmin><ymin>300</ymin><xmax>40</xmax><ymax>340</ymax></bndbox>
  </object>
</annotation>
"""


def test_parse_voc_annotation_returns_pixel_boxes(tmp_path):
    path = tmp_path / "img.xml"
    path.write_text(VOC_XML)

    objects = parse_voc_annotation_file(path)

    assert [name for name, _ in objects] == ["hat", "person"]
    assert objects[0][1] == Box(130, 130, 170, 170)


def test_parse_voc_annotation_keeps_only_requested_names(tmp_path):
    path = tmp_path / "img.xml"
    path.write_text(VOC_XML)

    objects = parse_voc_annotation_file(path, keep_names={"hat"})

    assert len(objects) == 1
    assert objects[0][0] == "hat"


def test_parse_voc_annotation_missing_file_returns_empty(tmp_path):
    assert parse_voc_annotation_file(tmp_path / "absent.xml") == []


def test_voc_hat_box_classifies_person_as_helmet(tmp_path):
    """End-to-end of the VOC path: a `hat` box in the upper zone -> helmet."""
    path = tmp_path / "img.xml"
    path.write_text(VOC_XML)
    helmet_boxes = [box for _, box in parse_voc_annotation_file(path, keep_names={"hat"})]

    classified = classify_person_boxes([PERSON], helmet_boxes, helmet_zone_fraction=0.3)

    assert classified[0][0] == "helmet"
