"""Convert equipment-labeled (helmet/jacket) datasets into full-person helmet/no_helmet
labels, per docs/helmet-compliance-poc-spec.md §6.2.

Pipeline: run a pretrained person detector on each image, then for every detected person
box, check whether a source-label helmet box has its center in the upper portion of the
person box. Reusable across sources since the geometry logic is independent of which
detector or source annotation format (YOLO text, Pascal-VOC XML) produced the inputs.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

logger = logging.getLogger(__name__)

COCO_PERSON_CLASS_ID = 0


class Box(NamedTuple):
    """Absolute pixel coordinates, top-left/bottom-right."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def clip_box(box: Box, img_width: int, img_height: int) -> Box:
    """Clamp a box to image bounds. Detector output can extend a fraction of a pixel
    past the edge due to float imprecision, which would otherwise produce out-of-[0,1]
    normalized coordinates in the YOLO label output."""
    return Box(
        x1=max(0.0, min(box.x1, img_width)),
        y1=max(0.0, min(box.y1, img_height)),
        x2=max(0.0, min(box.x2, img_width)),
        y2=max(0.0, min(box.y2, img_height)),
    )


def filter_person_detections(
    detections: list[dict],
    conf_threshold: float = 0.4,
    person_class_id: int = COCO_PERSON_CLASS_ID,
    img_width: int | None = None,
    img_height: int | None = None,
) -> list[Box]:
    """Keep class-0 (person) detections at or above conf_threshold.

    `detections` is a list of dicts with keys "cls", "conf", "xyxy" (x1, y1, x2, y2),
    the shape produced by iterating an Ultralytics `Results.boxes`. If img_width/
    img_height are given, boxes are clipped to image bounds.
    """
    boxes = []
    for det in detections:
        if det["cls"] != person_class_id:
            continue
        if det["conf"] < conf_threshold:
            continue
        x1, y1, x2, y2 = det["xyxy"]
        box = Box(x1, y1, x2, y2)
        if img_width is not None and img_height is not None:
            box = clip_box(box, img_width, img_height)
        boxes.append(box)
    return boxes


def parse_yolo_label_file(
    label_path: Path,
    img_width: int,
    img_height: int,
    keep_class_ids: set[int] | None = None,
) -> list[tuple[int, Box]]:
    """Parse a YOLO-format label file (normalized cx,cy,w,h) into pixel-space boxes.

    Returns (class_id, Box) pairs. If keep_class_ids is given, only those classes are
    returned (e.g. only the source "safety_helmet" class, dropping "reflective_jacket").
    """
    if not label_path.exists():
        return []

    results = []
    for line in label_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        class_id = int(parts[0])
        if keep_class_ids is not None and class_id not in keep_class_ids:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        x1 = (cx - w / 2) * img_width
        y1 = (cy - h / 2) * img_height
        x2 = (cx + w / 2) * img_width
        y2 = (cy + h / 2) * img_height
        results.append((class_id, Box(x1, y1, x2, y2)))
    return results


def parse_voc_annotation_file(
    annotation_path: Path,
    keep_names: set[str] | None = None,
) -> list[tuple[str, Box]]:
    """Parse a Pascal-VOC XML annotation into (object name, pixel-space Box) pairs.

    The GitHub helmet datasets (SHWD and its derivatives) ship VOC XML rather than YOLO
    text, with head-level boxes named `hat` (helmet worn) and `person` (bare head). VOC
    coordinates are already absolute pixels, so no image size is needed. If keep_names is
    given, only those object names are returned.
    """
    if not annotation_path.exists():
        return []

    root = ElementTree.parse(annotation_path).getroot()
    results = []
    for obj in root.iterfind("object"):
        name = (obj.findtext("name") or "").strip()
        if keep_names is not None and name not in keep_names:
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        results.append(
            (
                name,
                Box(
                    x1=float(bndbox.findtext("xmin", "0")),
                    y1=float(bndbox.findtext("ymin", "0")),
                    x2=float(bndbox.findtext("xmax", "0")),
                    y2=float(bndbox.findtext("ymax", "0")),
                ),
            )
        )
    return results


def helmet_present_for_person(
    person_box: Box,
    helmet_boxes: list[Box],
    helmet_zone_fraction: float = 0.3,
) -> bool:
    """True if any helmet box's center falls inside the upper helmet_zone_fraction of
    person_box's height, and within its horizontal extent."""
    zone_y_max = person_box.y1 + helmet_zone_fraction * person_box.height
    for helmet_box in helmet_boxes:
        hx, hy = helmet_box.center
        if person_box.x1 <= hx <= person_box.x2 and person_box.y1 <= hy <= zone_y_max:
            return True
    return False


def classify_person_boxes(
    person_boxes: list[Box],
    helmet_boxes: list[Box],
    helmet_zone_fraction: float = 0.3,
) -> list[tuple[str, Box]]:
    """Classify each person box as "helmet" or "no_helmet"."""
    classified = []
    for person_box in person_boxes:
        label = "helmet" if helmet_present_for_person(
            person_box, helmet_boxes, helmet_zone_fraction
        ) else "no_helmet"
        classified.append((label, person_box))
    return classified


# Output class ids, matching data/metadata/class_names.txt / dataset.yaml.
OUTPUT_CLASS_IDS = {"helmet": 0, "no_helmet": 1}


def to_yolo_label_line(class_name: str, box: Box, img_width: int, img_height: int) -> str:
    class_id = OUTPUT_CLASS_IDS[class_name]
    cx = (box.x1 + box.x2) / 2 / img_width
    cy = (box.y1 + box.y2) / 2 / img_height
    w = box.width / img_width
    h = box.height / img_height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def write_yolo_labels(
    classified: list[tuple[str, Box]],
    img_width: int,
    img_height: int,
    output_path: Path,
) -> None:
    """Write classified person boxes as a YOLO label file. Writes an empty file (no
    lines) when classified is empty -- a valid background-negative label."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [to_yolo_label_line(name, box, img_width, img_height) for name, box in classified]
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def relabel_image(
    detections: list[dict],
    source_label_path: Path,
    img_width: int,
    img_height: int,
    source_helmet_class_id: int = 0,
    conf_threshold: float = 0.4,
    helmet_zone_fraction: float = 0.3,
) -> list[tuple[str, Box]]:
    """Full per-image conversion: detector output + source label file -> classified
    person boxes. Discards all non-helmet source classes (e.g. reflective_jacket)."""
    person_boxes = filter_person_detections(
        detections,
        conf_threshold=conf_threshold,
        img_width=img_width,
        img_height=img_height,
    )
    helmet_boxes = [
        box
        for _, box in parse_yolo_label_file(
            source_label_path, img_width, img_height, keep_class_ids={source_helmet_class_id}
        )
    ]
    return classify_person_boxes(person_boxes, helmet_boxes, helmet_zone_fraction)
