from app.services.zone_settings_store import ZoneSettingsStore
from ml.postprocessing.zone import Polygon, ZoneMode

SQUARE = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]


def _polygon_body(points=SQUARE, name="Helmet Safety Zone"):
    return {"mode": "polygon", "polygon": {"name": name, "points": points}}


# --- ZoneSettingsStore (unit-level, no HTTP) ---------------------------------------

def test_load_defaults_to_full_camera_when_file_absent(tmp_path):
    store = ZoneSettingsStore(tmp_path / "zone_settings.json")
    settings = store.load()
    assert settings.mode is ZoneMode.FULL_CAMERA
    assert settings.polygon is None
    assert settings.updated_at is None
    assert settings.last_error is None


def test_save_then_load_round_trips_a_polygon(tmp_path):
    store = ZoneSettingsStore(tmp_path / "zone_settings.json")
    store.save(ZoneMode.POLYGON, Polygon(name="Helmet Safety Zone", points=SQUARE))

    loaded = store.load()
    assert loaded.mode is ZoneMode.POLYGON
    assert loaded.polygon is not None
    assert loaded.polygon.name == "Helmet Safety Zone"
    assert loaded.polygon.points == SQUARE
    assert loaded.updated_at is not None


def test_corrupt_json_falls_back_to_full_camera_with_error(tmp_path):
    path = tmp_path / "zone_settings.json"
    path.write_text("{not valid json")
    store = ZoneSettingsStore(path)

    settings = store.load()  # must not raise

    assert settings.mode is ZoneMode.FULL_CAMERA
    assert settings.polygon is None
    assert settings.last_error is not None


def test_invalid_stored_polygon_falls_back_to_full_camera_with_error(tmp_path):
    """Well-formed JSON, but a degenerate polygon -- same fail-safe path as corrupt JSON."""
    path = tmp_path / "zone_settings.json"
    path.write_text(
        '{"version": 1, "mode": "polygon", '
        '"polygon": {"name": "z", "points": [[0.1, 0.1], [0.2, 0.1]]}, '
        '"updated_at": null}'
    )
    store = ZoneSettingsStore(path)

    settings = store.load()

    assert settings.mode is ZoneMode.FULL_CAMERA
    assert settings.last_error is not None


def test_switching_to_full_camera_retains_stored_polygon(tmp_path):
    store = ZoneSettingsStore(tmp_path / "zone_settings.json")
    store.save(ZoneMode.POLYGON, Polygon(name="Zone A", points=SQUARE))

    settings = store.save(ZoneMode.FULL_CAMERA, None)
    assert settings.mode is ZoneMode.FULL_CAMERA
    assert settings.polygon is not None
    assert settings.polygon.name == "Zone A"  # retained, not deleted

    loaded = store.load()
    assert loaded.mode is ZoneMode.FULL_CAMERA
    assert loaded.polygon is not None
    assert loaded.polygon.name == "Zone A"


def test_switching_back_to_polygon_without_redrawing_reuses_stored_polygon(tmp_path):
    store = ZoneSettingsStore(tmp_path / "zone_settings.json")
    store.save(ZoneMode.POLYGON, Polygon(name="Zone A", points=SQUARE))
    store.save(ZoneMode.FULL_CAMERA, None)

    settings = store.save(ZoneMode.POLYGON, None)  # no polygon in this call
    assert settings.mode is ZoneMode.POLYGON
    assert settings.polygon is not None
    assert settings.polygon.name == "Zone A"


def test_polygon_mode_with_no_polygon_and_none_stored_raises():
    store = ZoneSettingsStore("/nonexistent/does-not-matter.json")
    try:
        store.save(ZoneMode.POLYGON, None)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "at least 3 points" in str(exc)


def test_saving_an_invalid_polygon_raises_with_validation_message(tmp_path):
    store = ZoneSettingsStore(tmp_path / "zone_settings.json")
    try:
        store.save(ZoneMode.POLYGON, Polygon(name="z", points=[(0.1, 0.1), (0.2, 0.1)]))
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "at least 3 points" in str(exc)


def test_settings_persist_across_a_fresh_store_instance(tmp_path):
    """A new ZoneSettingsStore pointed at the same file is the store-level proxy for a
    process restart: it holds no in-memory cache, so it must see exactly what a prior
    instance wrote."""
    path = tmp_path / "zone_settings.json"
    ZoneSettingsStore(path).save(ZoneMode.POLYGON, Polygon(name="Zone A", points=SQUARE))

    loaded = ZoneSettingsStore(path).load()
    assert loaded.mode is ZoneMode.POLYGON
    assert loaded.polygon is not None
    assert loaded.polygon.name == "Zone A"
    assert loaded.polygon.points == SQUARE


# --- REST API ------------------------------------------------------------------------

def test_get_zone_settings_defaults_to_full_camera(client):
    response = client.get("/api/settings/zone")
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "full_camera"
    assert body["polygon"] is None
    assert body["config_error"] is None


def test_put_polygon_then_get_round_trips(client):
    response = client.put("/api/settings/zone", json=_polygon_body())
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "polygon"
    assert body["polygon"]["name"] == "Helmet Safety Zone"

    get_body = client.get("/api/settings/zone").json()
    assert get_body["mode"] == "polygon"
    assert get_body["polygon"]["points"] == [list(p) for p in SQUARE]


def test_put_full_camera_is_the_default_and_accepted(client):
    response = client.put("/api/settings/zone", json={"mode": "full_camera"})
    assert response.status_code == 200
    assert response.json()["mode"] == "full_camera"


def test_put_switching_to_full_camera_preserves_polygon_for_later(client):
    client.put("/api/settings/zone", json=_polygon_body())
    client.put("/api/settings/zone", json={"mode": "full_camera"})

    response = client.put("/api/settings/zone", json={"mode": "polygon"})
    assert response.status_code == 200
    assert response.json()["polygon"]["name"] == "Helmet Safety Zone"


def test_put_rejects_too_few_points(client):
    response = client.put("/api/settings/zone", json=_polygon_body(points=[(0.1, 0.1), (0.2, 0.1)]))
    assert response.status_code == 422
    assert "at least 3 points" in response.json()["detail"]


def test_put_rejects_points_outside_frame(client):
    response = client.put(
        "/api/settings/zone", json=_polygon_body(points=[(0.1, 0.1), (1.5, 0.1), (0.5, 0.9)])
    )
    assert response.status_code == 422
    assert "inside the camera frame" in response.json()["detail"]


def test_put_rejects_self_intersecting_polygon(client):
    bowtie = [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)]
    response = client.put("/api/settings/zone", json=_polygon_body(points=bowtie))
    assert response.status_code == 422
    assert "non-self-intersecting" in response.json()["detail"]


def test_put_rejects_too_small_polygon(client):
    tiny = [(0.5, 0.5), (0.501, 0.5), (0.501, 0.501), (0.5, 0.501)]
    response = client.put("/api/settings/zone", json=_polygon_body(points=tiny))
    assert response.status_code == 422
    assert "too small" in response.json()["detail"]


def test_put_polygon_mode_with_nothing_stored_and_no_polygon_is_rejected(client):
    response = client.put("/api/settings/zone", json={"mode": "polygon"})
    assert response.status_code == 422
    assert "at least 3 points" in response.json()["detail"]


def test_put_unknown_mode_is_rejected(client):
    response = client.put("/api/settings/zone", json={"mode": "bogus"})
    assert response.status_code == 422


def test_get_reflects_config_error_after_corrupt_file(client, tmp_path):
    bad_path = tmp_path / "corrupt_zone_settings.json"
    bad_path.write_text("not json at all")
    client.app.state.zone_settings_store = ZoneSettingsStore(bad_path)

    body = client.get("/api/settings/zone").json()
    assert body["mode"] == "full_camera"
    assert body["config_error"] is not None
