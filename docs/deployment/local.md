# Local Deployment Guide

**Target:** local PC / local GPU workstation (PRD §9 M9, TDD §9 — Docker/Kubernetes
excluded from the POC's required scope per spec §3; `docker/` exists as a stretch goal,
untouched by this guide). This is the only deployment target for this POC.

Two ways to run the demo:

- **One command** — `deployment/local/start.sh` / `stop.sh` (recommended, matches what
  was actually used to tune the live-camera path against a real mobile IP-Webcam feed).
- **Manual**, running `api-services` and `ui-services/angular` in separate terminals —
  useful when you want to watch logs directly or restart just one side.

Both assume the fresh-clone setup in the next section has been done once. A third,
optional way — `docker compose up`/`down` — is documented separately in
`docs/deployment/docker.md`; it's a stretch goal (spec §3 excludes Docker from this
POC's required scope), not the primary path this guide covers.

---

## 1. Fresh-clone setup

```bash
git clone <repo-url> helmet-compliance-detection
cd helmet-compliance-detection

# Python environment (repo root) — see README/CLAUDE.md for the exFAT/.venv caveat if
# the repo lives on an exFAT-formatted drive: UV_PROJECT_ENVIRONMENT must point outside
# the mount, since exFAT has no symlink support and uv's default .venv relies on one.
uv sync
uv run pytest   # smoke-check the environment before touching servers

# Angular frontend
cd ui-services/angular
npm install     # .npmrc (bin-links=false) is committed for the same exFAT reason
cd ../..
```

### Model weights

`ml/models/` is gitignored — it holds only the currently-promoted model, not part of
the git history. Before either server can start:

1. Confirm `artifacts/experiment_results/<version>/metadata.json` for the version you
   want (currently `v4`, `status: "final"`) exists — it's committed and names the
   checkpoint that should be promoted.
2. If `ml/models/best.pt` isn't already present, promote it:
   ```bash
   uv run python -m scripts.evaluation.promote_model --version v4 --status final
   ```
   This also regenerates `ml/models/best_openvino_model/` (see the note in
   `configs/inference.yaml` — the deployed `Predictor` loads the OpenVINO IR, not
   `best.pt` directly, for a ~3x faster CPU forward pass; bit-identical detections,
   pure runtime-format difference). Pass `--skip-openvino-export` only for a fast
   dev/test promotion, never for an actual deployment.
3. Confirm both exist: `ls ml/models/best.pt ml/models/best_openvino_model/`.

### Environment files

Both services ship a committed `.env.example` documenting every variable with a safe
default — copy it once per service:

```bash
cp api-services/config/.env.example api-services/config/.env
cp ui-services/config/.env.example ui-services/config/.env   # UI_PORT/API_BASE_URL only; unused by the built Angular app at runtime (see below)
```

`api-services/config/.env`:

| Variable | Default | Notes |
|---|---|---|
| `API_HOST` | `0.0.0.0` | |
| `API_PORT` | `8000` | must match `start.sh`'s `API_PORT` if changed |
| `CAMERA_URL` | *(empty)* | leave empty for a camera-less dashboard demo (no-camera guard in `main.py`'s `lifespan`); set to a reachable mobile IP-Webcam MJPEG/HTTP URL, e.g. `http://192.168.1.10:8080/video`, to auto-connect at startup. Can also be set/changed live from the dashboard's camera-settings popover (gear icon, top of the video panel) without editing this file or restarting — see [Live camera source control](#4-connecting-a-live-camera) below |
| `LOG_LEVEL` | `INFO` | |

The Angular app reads its API base URL from a build-time constant
(`ui-services/angular/src/environments/environment.ts`, mirroring
`ui-services/config/.env`'s `API_BASE_URL` since a browser bundle can't read a server-side
`.env` file at runtime) — edit that file, not the `.env`, if the API moves off
`localhost:8000`.

---

## 2. Run: one command

```bash
deployment/local/start.sh
```

This:
- refuses to start if port 8000 or 4200 is already bound (run `stop.sh` first, or free
  the port manually);
- copies `api-services/config/.env` from the example if missing;
- launches `uvicorn main:app` (api-services) and `ng serve` (ui-services/angular) as
  background processes, logging to `outputs/logs/api-services.local.log` and
  `outputs/logs/ui-services.local.log`;
- polls both ports until they respond (up to 90s for the API — longer than the UI's 60s
  because a `CAMERA_URL` set at boot means the API also loads the model and opens the
  camera synchronously before it starts accepting connections) and prints ready URLs.

```bash
deployment/local/stop.sh
```

Stops both by PID (SIGTERM, escalating to SIGKILL after 5s), then does a port-based
sweep as a safety net for any child process a tracked PID didn't cover (e.g. `ng serve`'s
esbuild workers).

---

## 3. Run: manual (two terminals)

```bash
# Terminal 1 — API
cd api-services
uv run uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2 — dashboard
cd ui-services/angular
node node_modules/@angular/cli/bin/ng.js serve --port 4200
```

(`node node_modules/@angular/cli/bin/ng.js`, not `npx ng` — the committed `.npmrc`
disables binary symlinks for the same exFAT reason as `.venv`, so `npx` can't resolve the
`ng` binary directly.)

---

## 4. Connecting a live camera

The camera source is controlled at runtime, not only via `.env` (see
`.claude/feature-specs/live-camera-source-control.md`):

- **At startup:** if `CAMERA_URL` is set in `api-services/config/.env` and a model is
  promoted, `api-services` auto-connects during its FastAPI `lifespan`.
- **Live, from the dashboard:** open `http://localhost:4200`, on the Live Monitoring page
  click the gear icon in the video panel's header, enter the camera's IP/URL (mobile
  IP-Webcam app's MJPEG endpoint, typically `http://<phone-ip>:8080/video`), click
  **Connect**. The popover reports "Connected to …" once the worker's first frame lands
  (bounded wait, `camera_connect_wait_seconds` in `configs/api.yaml`) or a not-yet-ready
  message if the camera hasn't responded within that window. **Disconnect** tears the
  worker down and reverts to "Not connected".
- **Live, via the API directly:**
  ```bash
  curl -X POST http://localhost:8000/api/camera/connect \
    -H 'Content-Type: application/json' \
    -d '{"camera_url": "http://192.168.1.10:8080/video"}'
  curl -X POST http://localhost:8000/api/camera/disconnect
  ```
- Only one camera connects at a time (no multi-stream support, per PRD scope); connecting
  a new URL tears down and replaces the previous worker.
- The chosen camera URL is **in-memory only** — it does not survive an `api-services`
  restart; `.env`'s `CAMERA_URL` remains the only persisted auto-connect default.

---

## 5. Live demo checklist

Run through this before calling a demo session ready:

- [ ] **Camera reachable** — phone and the machine running `api-services` are on the same
      network; the IP-Webcam app's stream URL loads in a browser tab on its own.
- [ ] **Model loaded** — `curl http://localhost:8000/api/health` returns
      `{"status":"ok","model_loaded":true,"model_version":"v4",...}`.
- [ ] **Dashboard reachable** — `http://localhost:4200` loads, Live Monitoring page shows
      the KPI row and video panel without console errors.
- [ ] **Camera connects** — via the gear-icon popover or `POST /api/camera/connect`;
      `GET /api/status` then shows `camera_connected: true` and a nonzero `fps`.
- [ ] **One live no-helmet trigger produces an event end to end** — stand in frame
      without a helmet on; within `violation_grace_frames`/the compliance state machine's
      window, `compliance_state` flips to a violation state, a new row appears in
      `GET /api/events`, and its `GET /api/events/{id}/snapshot` returns a real annotated
      JPEG. Put the helmet back on and confirm the state clears after the grace period
      (no duplicate event for the same continuous violation).
- [ ] **Clean shutdown** — `deployment/local/stop.sh` (or Ctrl-C both terminals) leaves no
      process bound to ports 8000/4200 (`deployment/local/stop.sh`'s port-sweep exists
      for exactly this).

## Known gaps carried into this phase

- **Webcam/stream live-hardware verification:** every prior phase (4–7) ran its
  automated code path against real weights but flagged live physical-camera testing as
  out of that session's reach. The `start.sh` timing tuning and the inference config's
  `img_size`/`conf_threshold`/capture-buffering choices *were* made against a real mobile
  IP-Webcam stream in a later session — this guide documents that as the deployment
  target's real-world validation, but a fresh reviewer should still re-run the checklist
  above against their own camera before trusting the demo.
- **No dedicated GPU on the dev machine** — the OpenVINO CPU path above is this project's
  answer to that constraint, not a substitute for testing on the actual target hardware if
  it differs (e.g. a GPU workstation) — re-run `tests/performance/test_latency.py` there.
- **Docker (`docker/`)** — remains a stretch goal per spec §3 exclusions and TDD §9 (this
  guide, not Docker, is the required deployment path), but it is now adapted for this
  project's actual stack and verified working — see `docs/deployment/docker.md`.
