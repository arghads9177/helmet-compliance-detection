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
from app.services.zone_runtime import ZoneRuntime
from ml.inference.predictor import Detection, Predictor
from ml.postprocessing.compliance_state import ComplianceStateMachine
from ml.postprocessing.evidence import draw_detections, render_evidence, save_evidence
from ml.postprocessing.track_compliance import TrackComplianceMonitor
from ml.postprocessing.zone import ZoneFilter, ZoneMode

logger = logging.getLogger(__name__)

ComplianceMonitor = ComplianceStateMachine | TrackComplianceMonitor


def process_frame(
    predictor: Predictor,
    compliance: ComplianceMonitor,
    frame,
    timestamp: datetime,
    camera_id: str,
    evidence_dir: Path,
    live_state: LiveState,
    event_store: EventStore,
    zone_runtime: ZoneRuntime | None = None,
    tracking_enabled: bool = False,
    fps: float = 0.0,
) -> tuple[bytes, list[Detection]]:
    """Runs one frame through detect/track -> zone filter -> compliance -> (on
    violation) evidence + event storage, and writes the result into `live_state`.
    Returns the annotated JPEG bytes and the *active* (in-zone) detections, for callers
    (tests, the stream worker) that want them.

    `zone_runtime` and `tracking_enabled` default to None/False so existing callers get
    the exact full_camera + presence-based pipeline unchanged --
    `ZoneFilter.full_camera().split()` evaluates no geometry at all, and `compliance` is
    driven the same way `ComplianceStateMachine` always was (§17 backward-compat
    guarantee, verified by construction rather than by branching on a mode flag here).
    """
    if zone_runtime is not None and zone_runtime.take_reset():
        # Zone change: reset the tracker and per-track compliance state together so no
        # track_id or streak survives across it (§B.7/§27-28). `compliance.reset` only
        # exists on TrackComplianceMonitor -- ComplianceStateMachine has nothing to reset
        # here since it isn't per-track.
        predictor.reset_tracker()
        reset = getattr(compliance, "reset", None)
        if reset is not None:
            reset()

    raw_detections = predictor.track(frame) if tracking_enabled else predictor.predict(frame)

    zone_filter = zone_runtime.current() if zone_runtime is not None else ZoneFilter.full_camera()
    active, inactive = zone_filter.split(raw_detections, frame.shape)
    polygon_px = zone_filter.pixel_points(frame.shape) if zone_filter.mode is ZoneMode.POLYGON else None

    annotated = draw_detections(frame, active, inactive=inactive, polygon_px=polygon_px)
    ok, buffer = cv2.imencode(".jpg", annotated)
    annotated_jpeg = buffer.tobytes() if ok else b""

    person_count = len(active)
    helmet_count = sum(1 for d in active if d.class_name == "helmet")
    no_helmet_count = sum(1 for d in active if d.is_no_helmet)

    if isinstance(compliance, TrackComplianceMonitor):
        events: list = compliance.update(active, timestamp)
        aggregate_state = compliance.aggregate_state()
    else:
        single_event = compliance.update(active, timestamp)
        events = [single_event] if single_event is not None else []
        aggregate_state = compliance.state.value

    zone_mode, zone_name = zone_runtime.describe() if zone_runtime is not None else ("full_camera", None)

    live_state.update_frame(
        annotated_jpeg=annotated_jpeg,
        person_count=person_count,
        helmet_count=helmet_count,
        no_helmet_count=no_helmet_count,
        compliance_state=aggregate_state,
        fps=fps,
        frame_width=frame.shape[1],
        frame_height=frame.shape[0],
        zone_mode=zone_mode,
        zone_name=zone_name,
        persons_outside_zone=len(inactive),
    )

    for event in events:
        evidence_annotated, evidence_original = render_evidence(
            frame, event.detections, event.timestamp, inactive=inactive, polygon_px=polygon_px
        )
        # Insert first (snapshot=None) to obtain the unique EVTnnnn id, then name the
        # evidence files from it and fill the snapshot column back in -- otherwise
        # filenames come from a locally-restarting counter and a reconnect silently
        # overwrites a previous event's evidence (§24 evidence-filename fix).
        record = event_store.add_event(
            camera_id=camera_id,
            event_type="helmet_violation",
            detection=[
                {"class_name": d.class_name, "confidence": d.confidence, "box": list(d.box)}
                for d in event.detections
            ],
            timestamp=event.timestamp,
            snapshot=None,
            track_id=getattr(event, "track_id", None),
            zone_mode=zone_mode,
            zone_name=zone_name,
        )
        annotated_path, _ = save_evidence(evidence_annotated, evidence_original, evidence_dir, record.event_id)
        event_store.set_snapshot(record.event_id, str(annotated_path))
        live_state.record_violation(event.timestamp)
        logger.info("Violation event %s stored for camera %s at %s", record.event_id, camera_id, event.timestamp)

    return annotated_jpeg, active


class InferenceWorker:
    """Owns the camera loop on a background thread. Retries `VideoCapture` open/read
    failures with backoff (mobile IP-webcam feeds drop often, per FR-1/§14) instead of
    crashing the API; `live_state.camera_connected` reflects reality for the dashboard's
    connection indicator."""

    def __init__(
        self,
        camera_source: str | int,
        predictor: Predictor,
        compliance: ComplianceMonitor,
        live_state: LiveState,
        event_store: EventStore,
        evidence_dir: Path,
        zone_runtime: ZoneRuntime | None = None,
        tracking_enabled: bool = False,
        camera_id: str = "camera-1",
        retry_backoff_seconds: float = 2.0,
        max_retries: int = 5,
    ) -> None:
        self.camera_source = camera_source
        self.predictor = predictor
        self.compliance = compliance
        self.live_state = live_state
        self.event_store = event_store
        self.evidence_dir = evidence_dir
        self.zone_runtime = zone_runtime
        self.tracking_enabled = tracking_enabled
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
                    self.predictor, self.compliance, frame, datetime.now(),
                    self.camera_id, self.evidence_dir, self.live_state, self.event_store,
                    zone_runtime=self.zone_runtime, tracking_enabled=self.tracking_enabled, fps=fps,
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
