import numpy as np
import pytest

import app.services.camera_manager as camera_manager_module
import app.services.inference_worker as inference_worker_module


class _FakePredictor:
    def predict(self, frame):
        return []

    def track(self, frame):
        return []

    def reset_tracker(self):
        pass


class _FakeCapture:
    def __init__(self, source):
        pass

    def isOpened(self):
        return True

    def set(self, prop, value):
        pass

    def read(self):
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def release(self):
        pass


@pytest.fixture
def fake_camera_backend(monkeypatch, client):
    """Fakes the two IO/ML boundaries (model load, camera capture) so the real
    CameraManager/InferenceWorker/ComplianceStateMachine/LiveState run for real without a
    weights file or a camera on the test machine."""
    monkeypatch.setattr(
        camera_manager_module.Predictor,
        "from_config",
        classmethod(lambda cls, cfg: _FakePredictor()),
    )
    monkeypatch.setattr(inference_worker_module.cv2, "VideoCapture", _FakeCapture)
    client.app.state.camera_manager.model_loaded = True
    yield
    client.app.state.camera_manager.disconnect()


def test_connect_rejects_blank_url(client):
    response = client.post("/api/camera/connect", json={"camera_url": "   "})
    assert response.status_code == 400


def test_connect_without_model_loaded_returns_503(client):
    client.app.state.camera_manager.model_loaded = False
    response = client.post("/api/camera/connect", json={"camera_url": "rtsp://fake"})
    assert response.status_code == 503


def test_connect_starts_worker_and_reports_connected(fake_camera_backend, client):
    response = client.post("/api/camera/connect", json={"camera_url": "rtsp://fake"})
    assert response.status_code == 200
    body = response.json()
    assert body["camera_connected"] is True
    assert body["camera_url"] == "rtsp://fake"

    status_body = client.get("/api/status").json()
    assert status_body["camera_url"] == "rtsp://fake"
    assert status_body["camera_connected"] is True


def test_reconnect_to_new_url_resets_state(fake_camera_backend, client):
    client.post("/api/camera/connect", json={"camera_url": "rtsp://fake-1"})
    response = client.post("/api/camera/connect", json={"camera_url": "rtsp://fake-2"})
    assert response.json()["camera_url"] == "rtsp://fake-2"
    assert client.get("/api/status").json()["camera_url"] == "rtsp://fake-2"


def test_disconnect_clears_camera_url(fake_camera_backend, client):
    client.post("/api/camera/connect", json={"camera_url": "rtsp://fake"})
    response = client.post("/api/camera/disconnect")
    assert response.status_code == 200
    assert response.json()["camera_connected"] is False

    status_body = client.get("/api/status").json()
    assert status_body["camera_connected"] is False
    assert status_body["camera_url"] is None


def test_disconnect_when_not_connected_is_noop(client):
    response = client.post("/api/camera/disconnect")
    assert response.status_code == 200
