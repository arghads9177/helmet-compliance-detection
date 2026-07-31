from datetime import datetime


def test_status_reflects_live_state(client):
    live_state = client.app.state.live_state
    live_state.update_frame(
        annotated_jpeg=b"fake-jpeg",
        person_count=2,
        helmet_count=1,
        no_helmet_count=1,
        compliance_state="VIOLATION_ACTIVE",
        fps=12.5,
    )
    live_state.record_violation(datetime(2026, 7, 24, 10, 0, 0))

    response = client.get("/api/status")

    assert response.status_code == 200
    body = response.json()
    assert body["person_count"] == 2
    assert body["helmet_count"] == 1
    assert body["no_helmet_count"] == 1
    assert body["compliance_state"] == "VIOLATION_ACTIVE"
    assert body["total_violations"] == 1
    assert body["camera_connected"] is True
    assert body["fps"] == 12.5


def test_status_defaults_before_any_frame(client):
    response = client.get("/api/status")

    assert response.status_code == 200
    body = response.json()
    assert body["camera_connected"] is False
    assert body["camera_url"] is None
    assert body["total_violations"] == 0
    assert body["last_violation_time"] is None
