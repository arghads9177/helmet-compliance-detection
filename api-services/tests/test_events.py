from datetime import datetime


def test_events_list_and_detail_round_trip(client):
    event_store = client.app.state.event_store
    record = event_store.add_event(
        camera_id="camera-1",
        event_type="helmet_violation",
        detection=[{"class_name": "no_helmet", "confidence": 0.9, "box": [1.0, 2.0, 3.0, 4.0]}],
        timestamp=datetime(2026, 7, 24, 10, 0, 0),
        snapshot=None,
    )

    list_response = client.get("/api/events")
    assert list_response.status_code == 200
    body = list_response.json()
    assert body["events"][0]["eventId"] == record.event_id
    assert body["events"][0]["detection"][0]["class_name"] == "no_helmet"

    detail_response = client.get(f"/api/events/{record.event_id}")
    assert detail_response.status_code == 200
    assert detail_response.json()["eventId"] == record.event_id


def test_get_event_404_for_unknown_id(client):
    response = client.get("/api/events/EVT9999")
    assert response.status_code == 404


def test_events_pagination_respects_limit(client):
    event_store = client.app.state.event_store
    for i in range(5):
        event_store.add_event(
            camera_id="camera-1",
            event_type="helmet_violation",
            detection=[],
            timestamp=datetime(2026, 7, 24, 10, 0, i),
            snapshot=None,
        )

    response = client.get("/api/events?limit=2")

    assert response.status_code == 200
    body = response.json()
    assert len(body["events"]) == 2
    assert body["limit"] == 2


def test_event_snapshot_returns_the_image_file(client, tmp_path):
    event_store = client.app.state.event_store
    snapshot_path = tmp_path / "snap.jpg"
    snapshot_path.write_bytes(b"\xff\xd8\xff\xd9")
    record = event_store.add_event(
        camera_id="camera-1",
        event_type="helmet_violation",
        detection=[],
        timestamp=datetime(2026, 7, 24, 10, 0, 0),
        snapshot=str(snapshot_path),
    )

    response = client.get(f"/api/events/{record.event_id}/snapshot")

    assert response.status_code == 200
    assert response.content == snapshot_path.read_bytes()


def test_event_snapshot_404_when_missing(client):
    event_store = client.app.state.event_store
    record = event_store.add_event(
        camera_id="camera-1",
        event_type="helmet_violation",
        detection=[],
        timestamp=datetime(2026, 7, 24, 10, 0, 0),
        snapshot=None,
    )

    response = client.get(f"/api/events/{record.event_id}/snapshot")

    assert response.status_code == 404
