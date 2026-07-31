"""Loads the promoted model (`configs/inference.yaml` -> model_weights) and runs a single
forward pass per frame. This is the only place `ultralytics.YOLO` gets instantiated for
inference -- api-services and ui-services import `Predictor`, never the raw model, so the
promoted-weights path and thresholds stay centralized in one config-driven object."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2, absolute pixels
    class_id: int
    class_name: str
    confidence: float

    @property
    def is_no_helmet(self) -> bool:
        return self.class_name == "no_helmet"


class Predictor:
    """Wraps a YOLO model with the operating thresholds it was configured with, so a
    caller never has to remember conf/iou/img_size alongside the weights path."""

    def __init__(
        self,
        weights_path: str | Path,
        conf_threshold: float,
        iou_threshold: float,
        img_size: int,
        device: str = "auto",
    ) -> None:
        import torch
        from ultralytics import YOLO

        # PyTorch's CPU intra-op thread pool defaults to half the logical CPUs, not all
        # of them (e.g. 2 of 4 on this dev machine) -- letterbox/tensor pre- and
        # post-processing around the OpenVINO/PyTorch forward pass runs through this pool
        # either way, so leaving it capped under-uses the box for no benefit.
        torch.set_num_threads(os.cpu_count() or 1)

        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = None if device == "auto" else device
        self.model = YOLO(str(self.weights_path))

    @classmethod
    def from_config(cls, config: dict) -> "Predictor":
        weights_path = Path(config["model_weights"])
        if not weights_path.is_absolute():
            weights_path = REPO_ROOT / weights_path
        return cls(
            weights_path=weights_path,
            conf_threshold=config["conf_threshold"],
            iou_threshold=config["iou_threshold"],
            img_size=config["img_size"],
            device=config.get("device", "auto"),
        )

    def predict(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        names = result.names
        detections = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            detections.append(
                Detection(
                    box=(x1, y1, x2, y2),
                    class_id=class_id,
                    class_name=names[class_id],
                    confidence=float(box.conf.item()),
                )
            )
        return detections
