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

from app.routes import events, health, status, stream  # noqa: E402
from app.services.event_store import EventStore  # noqa: E402
from app.services.inference_worker import InferenceWorker  # noqa: E402
from app.services.live_state import LiveState  # noqa: E402
from app.services.model_info import read_promoted_model_metadata  # noqa: E402
from app.utils.config import settings  # noqa: E402
from ml.inference.predictor import Predictor  # noqa: E402
from ml.postprocessing.compliance_state import ComplianceStateMachine  # noqa: E402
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

    worker = None
    if settings.camera_url and app.state.model_loaded:
        predictor = Predictor.from_config(inference_cfg)
        state_machine = ComplianceStateMachine(
            grace_frames=inference_cfg["violation_grace_frames"],
            cooldown_seconds=inference_cfg["alert_cooldown_seconds"],
        )
        worker = InferenceWorker(
            camera_source=settings.camera_url,
            predictor=predictor,
            state_machine=state_machine,
            live_state=app.state.live_state,
            event_store=app.state.event_store,
            evidence_dir=REPO_ROOT / api_cfg["snapshot_dir"],
            retry_backoff_seconds=api_cfg["camera_retry_backoff_seconds"],
            max_retries=api_cfg["camera_max_retries"],
        )
        worker.start()

    yield

    if worker is not None:
        worker.stop()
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=settings.api_host, port=settings.api_port)
