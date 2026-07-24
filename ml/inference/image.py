"""Phase 4.1 image inference: single still image in, one annotated image out."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2

from ml.inference.predictor import Detection, Predictor
from ml.postprocessing.evidence import draw_detections

logger = logging.getLogger(__name__)


def run_on_image(predictor: Predictor, image_path: Path, output_dir: Path) -> tuple[Path, list[Detection]]:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Could not read image: {image_path}")

    detections = predictor.predict(frame)
    annotated = draw_detections(frame, detections)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{Path(image_path).stem}_annotated.jpg"
    cv2.imwrite(str(output_path), annotated)
    logger.info("Image inference: %s -> %d detections, saved %s", image_path, len(detections), output_path)
    return output_path, detections
