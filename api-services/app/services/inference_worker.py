"""Spec Gap #2: a single background thread owns the camera loop (read frame ->
ml.inference -> ml.postprocessing) and is the only thing that touches the camera or the
model. Every route reads results back out of `LiveState`/`EventStore` instead.

`process_frame` is factored out from the thread's run loop so it can be unit- and
integration-tested directly against a single frame or a recorded clip, without spinning
up a real camera thread.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from app.services.event_store import EventStore
from app.services.live_state import LiveState
from ml.inference.predictor import Detection, Predictor
from ml.postprocessing.compliance_state import ComplianceStateMachine
from ml.postprocessing.evidence import draw_detections, render_evidence, save_evidence

logger = logging.getLogger(__name__)


def process_frame(
    predictor: Predictor,
    state_machine: ComplianceStateMachine,
    frame,
    timestamp: datetime,
    camera_id: str,
    evidence_dir: Path,
    live_state: LiveState,
    event_store: EventStore,
    fps: float = 0.0,
) -> tuple[bytes, list[Detection]]:
    """Runs one frame through predict -> state machine -> (on violation) evidence +
    event storage, and writes the result into `live_state`. Returns the annotated JPEG
    bytes and the raw detections, for callers (tests, the stream worker) that want them."""
    detections = predictor.predict(frame)
    annotated = draw_detections(frame, detections)
    ok, buffer = cv2.imencode(".jpg", annotated)
    annotated_jpeg = buffer.tobytes() if ok else b""

    person_count = len(detections)
    helmet_count = sum(1 for d in detections if d.class_name == "helmet")
    no_helmet_count = sum(1 for d in detections if d.is_no_helmet)

    event = state_machine.update(detections, timestamp)

    live_state.update_frame(
        annotated_jpeg=annotated_jpeg,
        person_count=person_count,
        helmet_count=helmet_count,
        no_helmet_count=no_helmet_count,
        compliance_state=state_machine.state.value,
        fps=fps,
    )

    if event is not None:
        evidence_annotated, evidence_original = render_evidence(frame, detections, event.timestamp)
        annotated_path, _ = save_evidence(evidence_annotated, evidence_original, evidence_dir, event.event_id)
        event_store.add_event(
            camera_id=camera_id,
            event_type="helmet_violation",
            detection=[
                {"class_name": d.class_name, "confidence": d.confidence, "box": list(d.box)}
                for d in event.detections
            ],
            timestamp=event.timestamp,
            snapshot=str(annotated_path),
        )
        live_state.record_violation(event.timestamp)
        logger.info("Violation event stored for camera %s at %s", camera_id, event.timestamp)

    return annotated_jpeg, detections


class InferenceWorker:
    """Owns the camera loop on a background thread. Retries `VideoCapture` open/read
    failures with backoff (mobile IP-webcam feeds drop often, per FR-1/§14) instead of
    crashing the API; `live_state.camera_connected` reflects reality for the dashboard's
    connection indicator."""

    def __init__(
        self,
        camera_source: str | int,
        predictor: Predictor,
        state_machine: ComplianceStateMachine,
        live_state: LiveState,
        event_store: EventStore,
        evidence_dir: Path,
        camera_id: str = "camera-1",
        retry_backoff_seconds: float = 2.0,
        max_retries: int = 5,
    ) -> None:
        self.camera_source = camera_source
        self.predictor = predictor
        self.state_machine = state_machine
        self.live_state = live_state
        self.event_store = event_store
        self.evidence_dir = evidence_dir
        self.camera_id = camera_id
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_retries = max_retries
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        retries = 0
        while not self._stop_event.is_set():
            capture = cv2.VideoCapture(self.camera_source)
            if not capture.isOpened():
                self._handle_camera_failure(retries)
                retries += 1
                if retries > self.max_retries:
                    logger.error("Camera %s unreachable after %d retries, giving up", self.camera_source, retries)
                    return
                continue
            # Without this, an IP-webcam stream that arrives faster than we can run
            # inference builds up a backlog inside cv2/ffmpeg's internal buffer, so `read()`
            # keeps handing us older and older frames and the displayed feed falls further
            # behind real time the longer it runs. A buffer of 1 forces every `read()` to
            # drop stale frames and return the newest one, trading "process every frame" for
            # "process the current moment" -- the right trade for a live dashboard.
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            retries = 0
            last_time = time.monotonic()
            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    logger.warning("Camera %s dropped a frame or ended", self.camera_source)
                    break
                now = time.monotonic()
                fps = 1.0 / (now - last_time) if now > last_time else 0.0
                last_time = now
                process_frame(
                    self.predictor, self.state_machine, frame, datetime.now(),
                    self.camera_id, self.evidence_dir, self.live_state, self.event_store, fps=fps,
                )
            capture.release()
            self.live_state.set_disconnected()

    def _handle_camera_failure(self, retries: int) -> None:
        self.live_state.set_disconnected()
        logger.warning(
            "Could not open camera source %s (attempt %d/%d), retrying in %.1fs",
            self.camera_source, retries + 1, self.max_retries, self.retry_backoff_seconds,
        )
        time.sleep(self.retry_backoff_seconds)
