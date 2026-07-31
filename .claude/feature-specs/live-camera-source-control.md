# Live camera source control

**Status:** implemented.
**Scope:** `api-services/` (camera lifecycle) + `ui-services/angular/` (UI control). No ML
model changes.
**Depends on:** Phase 5 API (`app.state.live_state`, `InferenceWorker`,
`Predictor.from_config`), Phase 6/dashboard-redesign `VideoPanel` component.

## Why

Today the camera source is only configurable via a static `CAMERA_URL` in
`api-services/config/.env`, read once at FastAPI startup by the `lifespan` function.
Changing cameras means editing that file and restarting the server. An operator should be
able to type a camera IP/URL into the dashboard and connect/disconnect it live.

## Scope

1. **`api-services/app/services/camera_manager.py`** (new) — `CameraManager` owns the one
   expensive-to-build object (`Predictor`, loads YOLO weights) for the process lifetime and
   rebuilds only the cheap per-connection objects (`ComplianceStateMachine`,
   `InferenceWorker`) on every `connect(camera_url)` call. All mutation serialized through
   one `threading.Lock`. `disconnect()` tears down the current worker if any. Module-level
   `wait_for_camera_connected(...)` polls `LiveState` with `asyncio.sleep` (never a
   blocking `time.sleep`) so a route handler can await a bounded window for the first
   frame without freezing the event loop for other requests.
2. **`api-services/app/services/inference_worker.py`** — added `is_alive()` so
   `CameraManager` doesn't reach into the private `_thread` attribute. No behavior change;
   the existing `stop()`-join-timeout race (a thread blocked in `capture.read()` past the
   5s join can still be alive briefly) is accepted, not eliminated — logged if it happens.
3. **`api-services/app/services/live_state.py`** — added `camera_url: str | None` field +
   `set_camera_url()` (also resets `camera_connected = False` in the same lock
   acquisition, so a stale `True` from a previous connection is never misread as "already
   connected" for a new target), included in `snapshot()`.
4. **`api-services/app/routes/camera.py`** (new) — `POST /api/camera/connect` (body
   `{camera_url}`, `400` on blank, `503` if no model loaded, otherwise starts the worker
   and awaits up to `camera_connect_wait_seconds` for the first frame before responding);
   `POST /api/camera/disconnect` (idempotent no-op if nothing connected).
5. **`api-services/app/schemas/camera.py`** (new) — `CameraConnectRequest`,
   `CameraConnectResponse`, `CameraDisconnectResponse`, snake_case like `Status`/`Health`.
6. **`api-services/app/schemas/status.py`** — `StatusResponse` gains `camera_url: str |
   None` so the dashboard's existing 1Hz status poll surfaces it with no second poll loop.
7. **`api-services/main.py`** — `lifespan` now builds `app.state.camera_manager` (was:
   closure-local `worker`/`predictor`/`state_machine`, unreachable from any route) and
   still auto-connects at startup if `settings.camera_url` is set, preserving today's
   zero-touch-deployment behavior. Shutdown calls `camera_manager.disconnect()`.
8. **`configs/api.yaml`** — `camera_connect_wait_seconds` (5.0), `camera_connect_poll_seconds`
   (0.25): non-secret, versioned tunables for the bounded connect-wait.
9. **Frontend** (`ui-services/angular/`): `StatusResponse`/`camera.model.ts` gain
   `camera_url`; `ApiService.connectCamera()`/`disconnectCamera()`; new
   `features/live-monitoring/components/camera-settings/` (gear icon in `VideoPanel`'s
   header strip opens a popover: IP/URL input, Connect/Disconnect, status message).
10. **Tests:** `api-services/tests/test_camera.py` (fakes `Predictor.from_config` and
    `cv2.VideoCapture` so the real `CameraManager`/`InferenceWorker`/
    `ComplianceStateMachine`/`LiveState` run for real without a camera or model on disk);
    extended `test_status.py`; new `camera-settings.spec.ts`; updated `video-panel.spec.ts`
    (nested component now injects `ApiService`/`HttpClient`); extended
    `api.service.spec.ts`.

## Explicitly out of scope

- **Persistence** — the chosen camera URL is in-memory only (`app.state`/`LiveState`);
  it does not survive an `api-services` restart. `.env`'s `CAMERA_URL` remains the only
  way to get an auto-connect-at-boot default.
- **Multiple simultaneous cameras** — unchanged from Phase 5; still exactly one
  `InferenceWorker` at a time.
- **Camera URL format validation** — still none, same as today; `cv2.VideoCapture(...)
  .isOpened()` is the only real validity check, discovered asynchronously.
- **Eliminating the `stop()`/new-worker overlap race** — would require restructuring
  frame reads to be interruptible; out of scope for this POC, just logged.

## Gate

`api-services/tests/test_camera.py` + extended `test_status.py` pass; full existing
backend/frontend suites stay green; verified live against a real `api-services` + `ng
serve`: gear icon → enter a reachable camera URL → Connect reports "Connected to ..." and
the header's connection dot/FPS update; Disconnect reverts to "Disconnected".
