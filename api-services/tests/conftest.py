"""Makes `api-services/` and the repo root importable regardless of pytest's cwd (the
root `pyproject.toml` runs `uv run pytest` from repo root, so `main`/`app.*` need this),
and gives every test an isolated `EventStore` and `ZoneSettingsStore` instead of the
defaults (`outputs/events.db`, `outputs/zone_settings.json`) so tests never share or
pollute state -- and never write to the real repo's outputs/ directory."""
from __future__ import annotations

import sys
from pathlib import Path

API_SERVICES_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = API_SERVICES_DIR.parent
for path in (str(REPO_ROOT), str(API_SERVICES_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.services.event_store import EventStore  # noqa: E402
from app.services.zone_runtime import ZoneRuntime  # noqa: E402
from app.services.zone_settings_store import ZoneSettingsStore  # noqa: E402
from main import app  # noqa: E402
from ml.postprocessing.zone import ZoneMode  # noqa: E402
from scripts.utilities.config import load_config  # noqa: E402


@pytest.fixture
def client(tmp_path):
    with TestClient(app) as test_client:
        test_client.app.state.event_store.close()
        test_client.app.state.event_store = EventStore(tmp_path / "events.db")

        zone_cfg = load_config("inference")["zone"]
        test_client.app.state.zone_settings_store = ZoneSettingsStore(tmp_path / "zone_settings.json")
        test_client.app.state.zone_runtime = ZoneRuntime(
            mode=ZoneMode.FULL_CAMERA,
            polygon=None,
            margin_px=zone_cfg["boundary_margin_px"],
            enter_frames=zone_cfg["enter_frames"],
            exit_frames=zone_cfg["exit_frames"],
        )
        yield test_client
