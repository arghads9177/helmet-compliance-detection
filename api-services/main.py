"""api-services entry point. Thin -- routes live under app/routes/, business logic under
app/services/, which calls into ml.inference / ml.postprocessing for predictions. The
background inference worker (Spec Gap #2, app/services/inference_worker.py) is started
here on startup and stopped on shutdown; it is the only thing that touches the camera or
the model. This is also the only place `setup_logging()` runs for this service, matching
the CLI's convention from Phase 4.
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

API_SERVICES_DIR = Path(__file__).resolve().parent
REPO_ROOT = API_SERVICES_DIR.parent
for path in (str(REPO_ROOT), str(API_SERVICES_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

# "settings" (the route module) is aliased to avoid shadowing app.utils.config's
# `settings` object, imported by that name a few lines below.
from app.routes import camera, events, health, status, stream  # noqa: E402
from app.routes import settings as zone_settings_routes  # noqa: E402
from app.services.camera_manager import CameraManager  # noqa: E402
from app.services.event_store import EventStore  # noqa: E402
from app.services.live_state import LiveState  # noqa: E402
from app.services.model_info import read_promoted_model_metadata  # noqa: E402
from app.services.zone_runtime import ZoneRuntime  # noqa: E402
from app.services.zone_settings_store import ZoneSettingsStore  # noqa: E402
from app.utils.config import settings  # noqa: E402
from scripts.utilities.config import load_config  # noqa: E402
from scripts.utilities.logging_setup import setup_logging  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    inference_cfg = load_config("inference")
    api_cfg = load_config("api")

    app.state.api_cfg = api_cfg
    app.state.live_state = LiveState()
    app.state.event_store = EventStore(REPO_ROOT / api_cfg["event_db_path"])
    app.state.device = inference_cfg.get("device", "auto")

    metadata = read_promoted_model_metadata(REPO_ROOT / "artifacts" / "experiment_results")
    app.state.model_loaded = (REPO_ROOT / inference_cfg["model_weights"]).exists()
    app.state.model_version = metadata["version"] if metadata else "unknown"
    app.state.live_state.model_version = app.state.model_version

    app.state.zone_settings_store = ZoneSettingsStore(REPO_ROOT / api_cfg["zone_settings_path"])
    loaded_zone_settings = app.state.zone_settings_store.load()
    zone_cfg = inference_cfg["zone"]
    app.state.zone_runtime = ZoneRuntime(
        mode=loaded_zone_settings.mode,
        polygon=loaded_zone_settings.polygon,
        margin_px=zone_cfg["boundary_margin_px"],
        enter_frames=zone_cfg["enter_frames"],
        exit_frames=zone_cfg["exit_frames"],
    )

    app.state.camera_manager = CameraManager(
        inference_cfg=inference_cfg,
        api_cfg=api_cfg,
        live_state=app.state.live_state,
        event_store=app.state.event_store,
        evidence_dir=REPO_ROOT / api_cfg["snapshot_dir"],
        model_loaded=app.state.model_loaded,
        zone_runtime=app.state.zone_runtime,
    )
    if settings.camera_url and app.state.model_loaded:
        app.state.camera_manager.connect(settings.camera_url)

    yield

    app.state.camera_manager.disconnect()
    app.state.event_store.close()


app = FastAPI(title="Helmet Compliance Detection API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=load_config("api")["cors_allowed_origins"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(status.router)
app.include_router(events.router)
app.include_router(health.router)
app.include_router(stream.router)
app.include_router(camera.router)
app.include_router(zone_settings_routes.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=settings.api_host, port=settings.api_port)
