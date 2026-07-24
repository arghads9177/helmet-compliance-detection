# Phase 5 — REST API

**Spec sections used:** spec §8 FR-10, §12 event data model, §16 stack; plan Spec Gap #1
(`/api/stream`) and Spec Gap #2 (concurrency model).
**Depends on:** Phase 4 (`ml/inference`, `ml/postprocessing`), `ml/models/best.pt`
(Round 1, provisional).

## Scope

1. **`api-services/app/services/live_state.py`** — `LiveState`: a lock-guarded dataclass
   holding the latest annotated JPEG bytes, per-frame counts (persons/helmet/no_helmet),
   compliance state, camera-connected flag, rolling FPS, model version. Endpoints only
   ever read this object — never the camera or model directly.
2. **`api-services/app/services/event_store.py`** — SQLite-backed event log mirroring
   spec §12 exactly: `eventId` (`EVT0001`-style, derived from `max(id)+1` so a restart
   doesn't collide), `cameraId`, `eventType`, `detection` (JSON), `timestamp`,
   `snapshot` (path). `add_event`, `list_events(limit, offset)`, `get_event(event_id)`.
3. **`api-services/app/services/inference_worker.py`** — background thread started at
   FastAPI startup: `iter_frames(CAMERA_URL)` → `Predictor.predict` →
   `ComplianceStateMachine.update` → on a new `Event`, `render_evidence` +
   `save_evidence` + `event_store.add_event`; every frame updates `LiveState` (annotated
   JPEG via `draw_detections` + `cv2.imencode`, counts, FPS). Retries `VideoCapture` with
   backoff on open/read failure, sets `LiveState.camera_connected = False`, logs
   `WARNING` (mobile IP-webcam feeds drop often, per FR-1/§14) — does not crash the API.
4. **Routes** (`api-services/app/routes/`), all reading `LiveState`/`event_store` off
   `app.state`, never touching camera/model:
   - `GET /api/status` — camera status, total persons, helmet/no_helmet counts, last
     violation time, FPS, compliance state.
   - `GET /api/events` — paginated recent events (`configs/api.yaml` page-size defaults).
   - `GET /api/events/{id}` — single event detail, 404 if missing.
   - `GET /api/events/{id}/snapshot` — the annotated evidence image file, 404 if missing.
   - `GET /api/health` — `{status, model_loaded, model_version, device}`, version/status
     read from `artifacts/experiment_results/<version>/metadata.json` via the promoted
     model, not hardcoded.
   - `GET /api/stream` — `multipart/x-mixed-replace` MJPEG feed of `LiveState`'s latest
     annotated JPEG (Spec Gap #1 — not in the original FR-10 list, added because §9
     requires a live annotated view and the model runs server-side).
5. **`api-services/app/schemas/`** — pydantic response models for the above (`StatusResponse`,
   `EventResponse`, `EventListResponse`, `HealthResponse`).
6. **Config additions:**
   - `api-services/config/.env(.example)`: already has `CAMERA_URL`; add nothing secret-shaped
     beyond what's there.
   - `configs/api.yaml`: add `event_db_path` (`outputs/events.db`) and `snapshot_dir`
     (`outputs/inference/images`) — non-secret pipeline paths, versioned like the rest of
     `configs/`.
   - Reuses `configs/inference.yaml` for model weights/thresholds/state-machine params —
     no duplication.
7. **`api-services/main.py`**: FastAPI `lifespan` starts the worker thread on startup,
   stops it on shutdown; `setup_logging()` called once here (the service's entry point,
   matching the CLI's convention from Phase 4).
8. **Tests:**
   - `api-services/tests/` — route/schema unit tests against a `TestClient`, with the
     worker replaced by a stub `LiveState`/`event_store` populated directly (no camera,
     no model) for `/api/status`, `/api/events*`, `/api/health`, `/api/stream`.
   - `ml/tests/` — none new; nothing new belongs there.
   - `tests/integration/test_api_pipeline.py` — a recorded test clip fed through
     `inference_worker`'s frame-processing function in place of a live camera, asserting
     a full cycle: frame → event → snapshot file → SQLite row — matching the Phase 5 gate
     wording exactly.

## Explicitly out of scope (per spec §3)

- Stream start/stop control endpoints.
- Multiple simultaneous cameras.
- Auth/rate-limiting enforcement (configured in `configs/api.yaml` but not wired to
  middleware this phase — POC).
- The optional SSE endpoint mentioned in the plan (nice-to-have, not required by FR-10).

## Gate → Phase 6

All FR-10 endpoints plus `/api/stream` covered by `api-services/tests/`; `/api/health`
reports the promoted model version; a full violation cycle (frame → event → snapshot →
SQLite row) verified against a recorded test clip fed through the worker in place of a
live camera.
