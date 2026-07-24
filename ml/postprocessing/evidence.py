"""FR-7 evidence snapshot: on violation, save one annotated image (full frame + boxes +
class labels + burned-in timestamp) plus the original unannotated frame, so a reviewer
can always see what the model actually saw versus what it drew."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ml.inference.predictor import Detection

logger = logging.getLogger(__name__)

BOX_COLORS = {"helmet": (0, 200, 0), "no_helmet": (0, 0, 220)}  # BGR
DEFAULT_COLOR = (0, 165, 255)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.box)
        color = BOX_COLORS.get(det.class_name, DEFAULT_COLOR)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - text_h - 6), (x1 + text_w + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return annotated


def draw_timestamp(frame: np.ndarray, timestamp: datetime) -> np.ndarray:
    annotated = frame.copy()
    text = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(annotated, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return annotated


def render_evidence(
    frame: np.ndarray, detections: list[Detection], timestamp: datetime
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (annotated_frame, original_frame) -- original is an untouched copy so it
    can be saved unmodified alongside the annotated version (§17 #10)."""
    annotated = draw_timestamp(draw_detections(frame, detections), timestamp)
    return annotated, frame.copy()


def save_evidence(
    annotated_frame: np.ndarray, original_frame: np.ndarray, output_dir: Path, event_id: int
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / f"event_{event_id:04d}_annotated.jpg"
    original_path = output_dir / f"event_{event_id:04d}_original.jpg"
    cv2.imwrite(str(annotated_path), annotated_frame)
    cv2.imwrite(str(original_path), original_frame)
    logger.info("Saved evidence for event %d: %s", event_id, annotated_path)
    return annotated_path, original_path
