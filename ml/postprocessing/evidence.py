"""FR-7 evidence snapshot: on violation, save one annotated image (full frame + boxes +
class labels + burned-in timestamp) plus the original unannotated frame, so a reviewer
can always see what the model actually saw versus what it drew."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from ml.inference.predictor import Detection

logger = logging.getLogger(__name__)

BOX_COLORS = {"helmet": (0, 200, 0), "no_helmet": (0, 0, 220)}  # BGR
DEFAULT_COLOR = (0, 165, 255)
INACTIVE_COLOR = (140, 140, 140)  # BGR muted grey -- out-of-zone detections (spec §22/§25)
ZONE_FILL_COLOR = (255, 200, 0)  # BGR -- translucent polygon boundary
ZONE_FILL_ALPHA = 0.2


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    inactive: Iterable[Detection] = (),
    polygon_px: np.ndarray | None = None,
) -> np.ndarray:
    """Draws the active zone polygon (if any), then out-of-zone `inactive` detections
    muted, then in-zone `detections` in full color -- this order and drawing logic backs
    both the live MJPEG stream and the saved evidence snapshot (spec §22/§23/§25), so
    there is no separate client-side polygon rendering on /live."""
    annotated = frame.copy()
    if polygon_px is not None:
        _draw_zone_polygon(annotated, polygon_px)
    for det in inactive:
        _draw_inactive_box(annotated, det)
    for det in detections:
        _draw_active_box(annotated, det)
    return annotated


def _draw_active_box(annotated: np.ndarray, det: Detection) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in det.box)
    color = BOX_COLORS.get(det.class_name, DEFAULT_COLOR)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    label = f"{det.class_name} {det.confidence:.2f}"
    if det.track_id is not None:
        label += f" #{det.track_id}"
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(annotated, (x1, y1 - text_h - 6), (x1 + text_w + 4, y1), color, -1)
    cv2.putText(annotated, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def _draw_inactive_box(annotated: np.ndarray, det: Detection) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in det.box)
    _draw_dashed_rect(annotated, (x1, y1), (x2, y2), INACTIVE_COLOR)
    cv2.putText(
        annotated, det.class_name, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, INACTIVE_COLOR, 1
    )


def _draw_dashed_rect(
    annotated: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int],
    thickness: int = 2, dash_len: int = 6,
) -> None:
    (x1, y1), (x2, y2) = pt1, pt2
    corners = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for start, end in corners:
        _draw_dashed_line(annotated, start, end, color, thickness, dash_len)


def _draw_dashed_line(
    annotated: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int],
    thickness: int, dash_len: int,
) -> None:
    (x1, y1), (x2, y2) = pt1, pt2
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length == 0:
        return
    dashes = max(int(length // dash_len), 1)
    for i in range(0, dashes, 2):
        start_frac = i / dashes
        end_frac = min((i + 1) / dashes, 1.0)
        start = (int(round(x1 + (x2 - x1) * start_frac)), int(round(y1 + (y2 - y1) * start_frac)))
        end = (int(round(x1 + (x2 - x1) * end_frac)), int(round(y1 + (y2 - y1) * end_frac)))
        cv2.line(annotated, start, end, color, thickness)


def _draw_zone_polygon(annotated: np.ndarray, polygon_px: np.ndarray) -> None:
    pts = polygon_px.astype(np.int32).reshape(-1, 1, 2)
    overlay = annotated.copy()
    cv2.fillPoly(overlay, [pts], ZONE_FILL_COLOR)
    cv2.addWeighted(overlay, ZONE_FILL_ALPHA, annotated, 1 - ZONE_FILL_ALPHA, 0, dst=annotated)
    cv2.polylines(annotated, [pts], isClosed=True, color=ZONE_FILL_COLOR, thickness=2)


def draw_timestamp(frame: np.ndarray, timestamp: datetime) -> np.ndarray:
    annotated = frame.copy()
    text = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(annotated, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return annotated


def render_evidence(
    frame: np.ndarray,
    detections: list[Detection],
    timestamp: datetime,
    inactive: Iterable[Detection] = (),
    polygon_px: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (annotated_frame, original_frame) -- original is an untouched copy so it
    can be saved unmodified alongside the annotated version (§17 #10). `inactive`/
    `polygon_px` let the saved snapshot show the same zone context as the live stream
    (spec §25) -- both default to "nothing to draw" so existing CLI callers are unaffected."""
    annotated = draw_timestamp(draw_detections(frame, detections, inactive=inactive, polygon_px=polygon_px), timestamp)
    return annotated, frame.copy()


def save_evidence(
    annotated_frame: np.ndarray, original_frame: np.ndarray, output_dir: Path, event_id: int | str
) -> tuple[Path, Path]:
    """`event_id` is either the CLI pipeline's local int counter (`ml/inference/video.py`,
    formatted `event_0001_...` as before) or the API's own EVTnnnn store id (spec §24
    evidence-filename fix -- the caller inserts the event first to obtain it, so two
    cameras/connections can never collide on the same filename the way a
    locally-restarting counter did); a string id is used as-is."""
    name = f"event_{event_id:04d}" if isinstance(event_id, int) else event_id
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / f"{name}_annotated.jpg"
    original_path = output_dir / f"{name}_original.jpg"
    cv2.imwrite(str(annotated_path), annotated_frame)
    cv2.imwrite(str(original_path), original_frame)
    logger.info("Saved evidence for event %s: %s", event_id, annotated_path)
    return annotated_path, original_path
