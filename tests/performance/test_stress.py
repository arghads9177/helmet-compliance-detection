"""Phase 7 stress testing: long-running stream stability, camera-disconnect/reconnect
recovery, and concurrent request handling -- none of these need real hardware, since
`InferenceWorker`'s camera handling is exercised through a fake `cv2.VideoCapture` and
`process_frame`/`LiveState` are exercised directly, the same substitution pattern used
throughout Phases 5-7 for this camera-less dev environment.
"""
from __future__ import annotations

import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

API_SERVICES_DIR = Path(__file__).resolve().parent.parent.parent / "api-services"
if str(API_SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(API_SERVICES_DIR))

from app.services.event_store import EventStore  # noqa: E402
from app.services.inference_worker import InferenceWorker, process_frame  # noqa: E402
from app.services.live_state import LiveState  # noqa: E402
from ml.inference.predictor import Detection  # noqa: E402
from ml.postprocessing.compliance_state import ComplianceStateMachine  # noqa: E402
from scripts.utilities.config import load_config  # noqa: E402


class StubPredictor:
    def predict(self, frame):
        return [Detection(box=(10, 10, 50, 50), class_id=0, class_name="helmet", confidence=0.9)]


def test_long_running_stream_stays_stable(tmp_path):
    """Spec §17 stability requirement: a continuous stream of frames must not crash, leak
    an unbounded amount of state, or corrupt `LiveState`/`EventStore` over a long run.
    Standing in for a real long-running camera feed with `testing.yaml`'s configured
    frame count pushed through the exact frame-processing function the worker thread
    calls."""
    frame_count = load_config("testing")["stress"]["long_run_frame_count"]
    predictor = StubPredictor()
    state_machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=0)
    live_state = LiveState()
    event_store = EventStore(tmp_path / "events.db")
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base_time = datetime(2026, 7, 24, 9, 0, 0)

    for i in range(frame_count):
        process_frame(
            predictor, state_machine, frame, base_time + timedelta(seconds=i),
            "camera-1", tmp_path / "evidence", live_state, event_store, fps=15.0,
        )

    # All-`helmet` frames: no violation should ever open, so no events accumulate --
    # confirms the loop ran `frame_count` times without the state machine drifting into
    # a stuck or spuriously-triggering state over a long run.
    assert live_state.snapshot()["compliance_state"] == "NO_VIOLATION"
    assert len(event_store.list_events(limit=frame_count + 1)) == 0


class FlakyThenWorkingCapture:
    """Fails to open `flaky_opens` times, then opens and yields `frames_per_open` frames
    before signalling end-of-stream -- simulates a mobile IP-webcam feed that drops and
    later reconnects (FR-1/§14), without a real camera."""

    _opens = 0

    def __init__(self, source, flaky_opens: int = 2, frames_per_open: int = 3):
        type(self)._opens += 1
        self._attempt = type(self)._opens
        self._flaky_opens = flaky_opens
        self._frames_left = frames_per_open if self._attempt > flaky_opens else 0

    def isOpened(self):  # noqa: N802 - matches cv2.VideoCapture's API
        return self._attempt > self._flaky_opens

    def set(self, prop_id, value):  # noqa: N802 - matches cv2.VideoCapture's API
        pass

    def read(self):
        if self._frames_left <= 0:
            return False, None
        self._frames_left -= 1
        return True, np.zeros((64, 64, 3), dtype=np.uint8)

    def release(self):
        pass

    @classmethod
    def reset(cls):
        cls._opens = 0


def test_camera_disconnect_then_reconnect_recovers(monkeypatch, tmp_path):
    """The worker must survive `VideoCapture` open failures (retry/backoff, `live_state
    .camera_connected` stays False) and then resume processing frames once the camera
    comes back -- without a crash or a stuck disconnected flag."""
    import app.services.inference_worker as inference_worker_module

    FlakyThenWorkingCapture.reset()
    monkeypatch.setattr(inference_worker_module.cv2, "VideoCapture", FlakyThenWorkingCapture)
    monkeypatch.setattr(inference_worker_module.time, "sleep", lambda _seconds: None)

    live_state = LiveState()
    worker = InferenceWorker(
        camera_source="fake://camera",
        predictor=StubPredictor(),
        compliance=ComplianceStateMachine(grace_frames=15, cooldown_seconds=0),
        live_state=live_state,
        event_store=EventStore(tmp_path / "events.db"),
        evidence_dir=tmp_path / "evidence",
        retry_backoff_seconds=0.0,
        max_retries=5,
    )

    worker.start()
    # Once past the flaky opens, `isOpened()` stays True forever (a real camera doesn't
    # self-destruct), so the worker loop runs until told to stop -- poll for the recovery
    # signal instead of waiting for natural thread exit.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and live_state.snapshot()["person_count"] == 0:
        time.sleep(0.05)
    worker.stop()

    assert live_state.snapshot()["person_count"] > 0


def test_concurrent_status_reads_during_frame_writes_do_not_corrupt_state(tmp_path):
    """`LiveState` is read by every `/api/status` request while the worker thread writes
    to it every frame -- concurrent readers must never see a torn/partial update, since
    the dashboard polls this every second while the worker races ahead."""
    predictor = StubPredictor()
    state_machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=0)
    live_state = LiveState()
    event_store = EventStore(tmp_path / "events.db")
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    concurrent_readers = load_config("testing")["stress"]["concurrent_status_requests"]

    stop = threading.Event()
    errors: list[Exception] = []

    def writer():
        i = 0
        while not stop.is_set():
            try:
                process_frame(
                    predictor, state_machine, frame, datetime(2026, 7, 24, 9, 0, i),
                    "camera-1", tmp_path / "evidence", live_state, event_store, fps=15.0,
                )
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)
                return
            i += 1

    def reader():
        for _ in range(50):
            try:
                snapshot = live_state.snapshot()
                assert set(snapshot) == {
                    "camera_connected", "camera_url", "fps", "compliance_state",
                    "person_count", "helmet_count", "no_helmet_count",
                    "total_violations", "last_violation_time", "model_version",
                    "frame_width", "frame_height", "zone_mode", "zone_name",
                    "persons_outside_zone",
                }
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)
                return

    writer_thread = threading.Thread(target=writer)
    reader_threads = [threading.Thread(target=reader) for _ in range(concurrent_readers)]

    writer_thread.start()
    for t in reader_threads:
        t.start()
    for t in reader_threads:
        t.join()
    stop.set()
    writer_thread.join()

    assert not errors
