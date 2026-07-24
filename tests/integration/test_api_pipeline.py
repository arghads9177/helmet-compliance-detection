"""Phase 5 gate check: a full violation cycle -- frame -> event -> snapshot -> SQLite
row -- verified against `inference_worker.process_frame` directly, in place of a live
camera (a `StubPredictor` supplies deterministic detections, since detection accuracy is
Phase 3's job, not this wiring test's)."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

API_SERVICES_DIR = Path(__file__).resolve().parent.parent.parent / "api-services"
if str(API_SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(API_SERVICES_DIR))

from app.services.event_store import EventStore  # noqa: E402
from app.services.inference_worker import process_frame  # noqa: E402
from app.services.live_state import LiveState  # noqa: E402
from ml.inference.predictor import Detection  # noqa: E402
from ml.postprocessing.compliance_state import ComplianceStateMachine  # noqa: E402


class StubPredictor:
    def __init__(self, detections_by_frame: list[list[Detection]]):
        self._detections_by_frame = detections_by_frame
        self._i = 0

    def predict(self, frame):
        result = self._detections_by_frame[min(self._i, len(self._detections_by_frame) - 1)]
        self._i += 1
        return result


def _no_helmet() -> Detection:
    return Detection(box=(10, 10, 50, 50), class_id=1, class_name="no_helmet", confidence=0.9)


def test_full_violation_cycle_frame_to_event_to_snapshot_to_row(tmp_path):
    predictor = StubPredictor([[_no_helmet()]])
    state_machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=0)
    live_state = LiveState()
    event_store = EventStore(tmp_path / "events.db")
    evidence_dir = tmp_path / "evidence"
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    annotated_jpeg, detections = process_frame(
        predictor, state_machine, frame, datetime(2026, 7, 24, 10, 0, 0),
        "camera-1", evidence_dir, live_state, event_store, fps=15.0,
    )

    assert annotated_jpeg
    assert len(detections) == 1

    records = event_store.list_events(limit=10)
    assert len(records) == 1
    record = records[0]
    assert record.event_type == "helmet_violation"
    snapshot_path = Path(record.snapshot)
    assert snapshot_path.exists()

    live_snapshot = live_state.snapshot()
    assert live_snapshot["total_violations"] == 1
    assert live_snapshot["compliance_state"] == "VIOLATION_ACTIVE"


def test_no_duplicate_event_while_violation_stays_visible(tmp_path):
    predictor = StubPredictor([[_no_helmet()]])
    state_machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=0)
    live_state = LiveState()
    event_store = EventStore(tmp_path / "events.db")
    evidence_dir = tmp_path / "evidence"
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    for _ in range(3):
        process_frame(
            predictor, state_machine, frame, datetime(2026, 7, 24, 10, 0, 0),
            "camera-1", evidence_dir, live_state, event_store, fps=15.0,
        )

    assert len(event_store.list_events(limit=10)) == 1
