"""Operator-driven camera connect/disconnect (live-camera-source-control). CameraManager
owns the one expensive-to-build object (Predictor: loads YOLO weights) for the lifetime
of the process and rebuilds only the cheap, per-connection objects
(ComplianceStateMachine, InferenceWorker) on every connect() call, so switching cameras
never re-loads the model. All mutation is serialized through a single threading.Lock so
two concurrent HTTP requests (e.g. a double-clicked Connect button) can't race each
other; the documented InferenceWorker stop()-join() race against *itself* (old thread
still blocked in capture.read() past the 5s join timeout) is accepted, not eliminated --
see _stop_worker_locked.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

from app.services.event_store import EventStore
from app.services.inference_worker import InferenceWorker
from app.services.live_state import LiveState
from app.services.zone_runtime import ZoneRuntime
from ml.inference.predictor import Predictor
from ml.postprocessing.compliance_state import ComplianceStateMachine
from ml.postprocessing.track_compliance import TrackComplianceMonitor

logger = logging.getLogger(__name__)


class CameraManagerError(Exception):
    """Raised by connect() when there's no model loaded for a worker to run."""


class CameraManager:
    def __init__(
        self,
        inference_cfg: dict,
        api_cfg: dict,
        live_state: LiveState,
        event_store: EventStore,
        evidence_dir: Path,
        model_loaded: bool,
        zone_runtime: ZoneRuntime,
    ) -> None:
        self._inference_cfg = inference_cfg
        self._api_cfg = api_cfg
        self._live_state = live_state
        self._event_store = event_store
        self._evidence_dir = evidence_dir
        self._zone_runtime = zone_runtime
        # Public (not underscored): tests flip this directly to exercise connect()
        # without a real weights file on disk. See tests/test_camera.py.
        self.model_loaded = model_loaded
        self._predictor: Predictor | None = None
        self._worker: InferenceWorker | None = None
        self._lock = threading.Lock()

    def current_url(self) -> str | None:
        return self._live_state.snapshot()["camera_url"]

    def connect(self, camera_url: str) -> None:
        """(Re)point the worker at camera_url. Synchronous and fast -- only spawns a
        thread, does not wait for the camera to open. Always tears down any existing
        worker first, even if camera_url is unchanged (a Connect click always means
        "try again"), which is simpler than special-casing "already connected to this
        exact URL" and correctly resets the compliance state machine's debounce."""
        if not self.model_loaded:
            raise CameraManagerError("Cannot connect: no model weights loaded")
        with self._lock:
            self._stop_worker_locked()
            if self._predictor is None:
                self._predictor = Predictor.from_config(self._inference_cfg)
            tracking_cfg = self._inference_cfg["tracking"]
            tracking_enabled = tracking_cfg["enabled"]
            compliance = (
                TrackComplianceMonitor(
                    violation_confirm_frames=tracking_cfg["violation_confirm_frames"],
                    violation_clear_frames=tracking_cfg["violation_clear_frames"],
                    per_track_cooldown_seconds=tracking_cfg["per_track_cooldown_seconds"],
                    track_ttl_frames=tracking_cfg["track_ttl_frames"],
                )
                if tracking_enabled
                else ComplianceStateMachine(
                    grace_frames=self._inference_cfg["violation_grace_frames"],
                    cooldown_seconds=self._inference_cfg["alert_cooldown_seconds"],
                )
            )
            self._live_state.set_camera_url(camera_url)
            worker = InferenceWorker(
                camera_source=camera_url,
                predictor=self._predictor,
                compliance=compliance,
                live_state=self._live_state,
                event_store=self._event_store,
                evidence_dir=self._evidence_dir,
                zone_runtime=self._zone_runtime,
                tracking_enabled=tracking_enabled,
                retry_backoff_seconds=self._api_cfg["camera_retry_backoff_seconds"],
                max_retries=self._api_cfg["camera_max_retries"],
            )
            worker.start()
            self._worker = worker

    def disconnect(self) -> None:
        with self._lock:
            self._stop_worker_locked()
            self._live_state.set_camera_url(None)

    def _stop_worker_locked(self) -> None:
        """Caller must hold self._lock."""
        if self._worker is None:
            return
        worker, self._worker = self._worker, None
        worker.stop()
        if worker.is_alive():
            logger.warning(
                "Inference worker thread for %s still alive after stop()'s 5s join "
                "timeout -- it may write one more stray frame before noticing "
                "stop_event. Accepted race for this POC.",
                worker.camera_source,
            )
        # A reconnect (same predictor, new worker) must never inherit tracks from the
        # previous camera/stream -- reset_tracker() is a no-op if ByteTrack hasn't been
        # built yet (predictor never called track()), so this is always safe.
        if self._predictor is not None:
            self._predictor.reset_tracker()


async def wait_for_camera_connected(
    live_state: LiveState, camera_url: str, timeout_seconds: float, poll_interval_seconds: float
) -> bool:
    """Polls live_state for up to timeout_seconds, using asyncio.sleep (never a blocking
    time.sleep) so the FastAPI event loop keeps serving other requests while a connect
    call waits a bounded amount of time for the first frame. Checks camera_url still
    matches (not just camera_connected) so a concurrent connect() to a *different* URL
    from another request can't make this return a false positive for the wrong camera."""
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout_seconds
    while True:
        snapshot = live_state.snapshot()
        if snapshot["camera_url"] == camera_url and snapshot["camera_connected"]:
            return True
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(poll_interval_seconds)
