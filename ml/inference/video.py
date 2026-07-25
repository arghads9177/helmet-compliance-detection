"""Phase 4.2/4.3/4.4 -- video file, webcam, and MJPEG/HTTP mobile-camera stream inference
all reduce to the same loop, because `cv2.VideoCapture` accepts a file path, a webcam
device index, or a stream URL identically. `iter_frames` unifies the source; `run_stream`
is the one loop the video/webcam/stream CLI subcommands each call with a different
`source` value.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ml.inference.predictor import Predictor
from ml.postprocessing.compliance_state import ComplianceStateMachine
from ml.postprocessing.evidence import draw_detections, render_evidence, save_evidence

logger = logging.getLogger(__name__)


def iter_frames(source: str | int, max_frames: int | None = None) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Could not open frame source: {source}")
    # Keep only the newest frame buffered so a slow consumer (inference is the dominant
    # cost, see docs/reports/performance_round1.md) doesn't fall further behind a live
    # source's real-time backlog with every frame processed.
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    try:
        count = 0
        while max_frames is None or count < max_frames:
            ok, frame = capture.read()
            if not ok:
                logger.warning("Frame source %s ended or dropped a frame after %d frames", source, count)
                break
            yield frame
            count += 1
    finally:
        capture.release()


@dataclass
class StreamStats:
    frames_processed: int = 0
    events_emitted: int = 0


def run_stream(
    predictor: Predictor,
    source: str | int,
    output_video_path: Path | None = None,
    state_machine: ComplianceStateMachine | None = None,
    evidence_dir: Path | None = None,
    fps: float = 20.0,
    max_frames: int | None = None,
) -> StreamStats:
    """Drives predictor (+ optional compliance state machine + evidence saving) over any
    frame source. `output_video_path` writes the annotated feed to disk; pass None to
    skip that (e.g. a headless webcam smoke test)."""
    stats = StreamStats()
    writer: cv2.VideoWriter | None = None

    for frame in iter_frames(source, max_frames=max_frames):
        detections = predictor.predict(frame)
        annotated = draw_detections(frame, detections)
        stats.frames_processed += 1

        if writer is None and output_video_path is not None:
            output_video_path.parent.mkdir(parents=True, exist_ok=True)
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        if writer is not None:
            writer.write(annotated)

        if state_machine is not None:
            event = state_machine.update(detections, datetime.now())
            if event is not None:
                stats.events_emitted += 1
                logger.info("Violation event %d at frame %d", event.event_id, stats.frames_processed)
                if evidence_dir is not None:
                    evidence_annotated, evidence_original = render_evidence(frame, detections, event.timestamp)
                    save_evidence(evidence_annotated, evidence_original, evidence_dir, event.event_id)

    if writer is not None:
        writer.release()
    logger.info(
        "Stream inference complete: %d frames, %d events (source=%s)",
        stats.frames_processed, stats.events_emitted, source,
    )
    return stats
