"""Makes `api-services/` and the repo root importable regardless of pytest's cwd (the
root `pyproject.toml` runs `uv run pytest` from repo root, so `main`/`app.*` need this),
and gives every test an isolated `EventStore` instead of the default
`outputs/events.db` so tests never share or pollute state."""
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
from main import app  # noqa: E402


@pytest.fixture
def client(tmp_path):
    with TestClient(app) as test_client:
        test_client.app.state.event_store.close()
        test_client.app.state.event_store = EventStore(tmp_path / "events.db")
        yield test_client
