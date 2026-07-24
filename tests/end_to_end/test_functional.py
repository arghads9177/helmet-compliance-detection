"""Phase 7 functional testing: every FR-1-FR-10 behavior exercised through the real,
running FastAPI app (no camera hardware, so violation frames are pushed through
`inference_worker.process_frame` directly -- the same function the background worker
calls per frame -- exactly like Phase 5's gate check, but here asserting the full
user-facing contract: health, status, event list/detail/snapshot, and FR-5/FR-6
duplicate-suppression + reset end to end through the live API, not just the store.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

API_SERVICES_DIR = Path(__file__).resolve().parent.parent.parent / "api-services"
if str(API_SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(API_SERVICES_DIR))

from app.services.event_store import EventStore  # noqa: E402
from app.services.inference_worker import process_frame  # noqa: E402
from ml.inference.predictor import Detection  # noqa: E402
from ml.postprocessing.compliance_state import ComplianceStateMachine  # noqa: E402
from main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class StubPredictor:
    """Feeds a scripted sequence of per-frame detections, standing in for the camera +
    model in place of hardware this dev environment doesn't have."""

    def __init__(self, frames: list[list[Detection]]):
        self._frames = frames
        self._i = 0

    def predict(self, frame):
        result = self._frames[min(self._i, len(self._frames) - 1)]
        self._i += 1
        return result


def _no_helmet() -> Detection:
    return Detection(box=(10, 10, 50, 50), class_id=1, class_name="no_helmet", confidence=0.9)


def _clear() -> Detection:
    return Detection(box=(10, 10, 50, 50), class_id=0, class_name="helmet", confidence=0.9)


@pytest.fixture
def client(tmp_path):
    with TestClient(app) as test_client:
        test_client.app.state.event_store.close()
        test_client.app.state.event_store = EventStore(tmp_path / "events.db")
        yield test_client


def test_health_reports_model_loaded_and_version(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] != "unknown"


def test_status_reflects_no_camera_attached(client):
    response = client.get("/api/status")

    assert response.status_code == 200
    body = response.json()
    assert body["camera_connected"] is False
    assert body["compliance_state"] == "NO_VIOLATION"


def test_violation_cycle_is_visible_end_to_end_through_the_api(client, tmp_path):
    """FR-4/FR-7/FR-9/FR-10: a violation frame produces one event, retrievable via the
    list endpoint, the detail endpoint, and the snapshot endpoint -- the full path a
    dashboard actually walks."""
    live_state = client.app.state.live_state
    event_store = client.app.state.event_store
    predictor = StubPredictor([[_no_helmet()]])
    state_machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=0)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    process_frame(
        predictor, state_machine, frame, datetime(2026, 7, 24, 9, 0, 0),
        "camera-1", tmp_path / "evidence", live_state, event_store, fps=15.0,
    )

    status = client.get("/api/status").json()
    assert status["compliance_state"] == "VIOLATION_ACTIVE"
    assert status["no_helmet_count"] == 1

    events = client.get("/api/events").json()["events"]
    assert len(events) == 1
    event_id = events[0]["eventId"]

    detail = client.get(f"/api/events/{event_id}")
    assert detail.status_code == 200
    assert detail.json()["eventType"] == "helmet_violation"

    snapshot = client.get(f"/api/events/{event_id}/snapshot")
    assert snapshot.status_code == 200
    assert snapshot.headers["content-type"].startswith("image/")


def test_fr5_no_duplicate_event_while_violation_stays_visible(client, tmp_path):
    live_state = client.app.state.live_state
    event_store = client.app.state.event_store
    predictor = StubPredictor([[_no_helmet()]])
    state_machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=0)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    for _ in range(10):
        process_frame(
            predictor, state_machine, frame, datetime(2026, 7, 24, 9, 0, 0),
            "camera-1", tmp_path / "evidence", live_state, event_store, fps=15.0,
        )

    events = client.get("/api/events").json()["events"]
    assert len(events) == 1


def test_fr6_new_event_after_grace_period_reset(client, tmp_path):
    """FR-6: once the violation clears for >= grace_frames consecutive frames, the state
    machine resets, and the next no_helmet frame opens a brand-new event -- two events
    total, visible via /api/events."""
    live_state = client.app.state.live_state
    event_store = client.app.state.event_store
    grace_frames = 15
    frames = [[_no_helmet()]] + [[_clear()]] * grace_frames + [[_no_helmet()]]
    predictor = StubPredictor(frames)
    state_machine = ComplianceStateMachine(grace_frames=grace_frames, cooldown_seconds=0)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base_time = datetime(2026, 7, 24, 9, 0, 0)

    for i in range(len(frames)):
        process_frame(
            predictor, state_machine, frame, base_time + timedelta(seconds=i),
            "camera-1", tmp_path / "evidence", live_state, event_store, fps=15.0,
        )

    events = client.get("/api/events").json()["events"]
    assert len(events) == 2


def test_cors_allows_the_configured_dashboard_origin(client):
    response = client.get("/api/health", headers={"Origin": "http://localhost:4200"})

    assert response.headers.get("access-control-allow-origin") == "http://localhost:4200"
