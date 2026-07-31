# Docker Deployment Guide

**Status:** stretch goal — spec §3 explicitly excludes Docker/Kubernetes from this POC's
required scope (TDD §9), and `docs/deployment/local.md`'s one-command
`deployment/local/start.sh` remains the primary, required deployment path. This guide
documents `docker/` as a working alternative for anyone who wants the app in containers,
verified end to end this session (not just written and assumed to work — see
[Verification notes](#verification-notes)).

## Prerequisites

Same model-promotion step as the non-Docker path (`docs/deployment/local.md` §1) —
`ml/models/` is gitignored and Docker needs it present on the host before building:

```bash
uv run python -m scripts.evaluation.promote_model --version v4 --status final
ls ml/models/best.pt ml/models/best_openvino_model/   # confirm both exist
```

Copy the API's env file (the UI image doesn't read one — see the note in
[How this differs from the non-Docker path](#how-this-differs-from-the-non-docker-path)):

```bash
cp api-services/config/.env.example api-services/config/.env
# edit CAMERA_URL if you want auto-connect at container startup, or leave blank and
# connect later from the dashboard (same live-camera-source-control flow as local.md §4)
```

## Start

```bash
docker compose -f docker/docker-compose.yml up -d --build
```

`--build` the first time (and after any code/dependency change) — Compose otherwise
reuses a previously built image even if the source changed. This builds two images:

- **`api`** (`docker/Dockerfile.api`, `python:3.11-slim`): installs
  `api-services/requirements.txt`, copies in `ml/`, `configs/`, `scripts/`,
  `artifacts/experiment_results/`, and `api-services/` (the same siblings `main.py`
  needs outside Docker too — see the comments in the Dockerfile for exactly why each one
  is there), and runs `uvicorn`.
- **`ui`** (`docker/Dockerfile.ui`, multi-stage): builds the Angular app with
  `node:20-alpine`, then serves the static output with `nginx:alpine` (an SPA fallback
  in `docker/nginx.conf` so client-side routes like `/events` don't 404 on a hard
  refresh).

Once up:

- API: `http://localhost:8000` (docs at `/docs`, health at `/api/health`)
- Dashboard: `http://localhost:4200`

`docker-compose.yml` bind-mounts `ml/models/`, `artifacts/experiment_results/`, and
`outputs/` from the host, so re-promoting a model or inspecting recorded events/snapshots
doesn't require touching the containers.

## Stop

```bash
docker compose -f docker/docker-compose.yml down
```

Add `-v` only if you also want to drop the (unnamed, host-bind-mounted) volumes — there
aren't any named volumes here to lose data from; `outputs/events.db` and the snapshot
JPEGs live on the host via the bind mount either way, so `docker compose down` alone
never deletes them.

## How this differs from the non-Docker path

- **UI config is baked at build time, not runtime.** `ui-services/config/.env` (used by
  the non-Docker `ng serve` path) has no equivalent for the Docker image — Angular's
  `environment.ts` hardcodes `apiBaseUrl: 'http://localhost:8000'` at `ng build` time,
  which works here because `docker-compose.yml` publishes the `api` container's port
  8000 straight to the host, same as the non-Docker deployment. If you remap the API's
  host port, you must change `environment.ts` and rebuild the `ui` image — there's no
  env var to flip instead.
- **The model is bind-mounted, not baked in per-promotion.** `docker/Dockerfile.api`
  does `COPY ml/ ml/` so a standalone `docker build` works on its own, but
  `docker-compose.yml` additionally bind-mounts `ml/models/` read-only over that,
  so promoting a new model on the host (`promote_model.py`) takes effect on the next
  `docker compose restart api` — no rebuild needed.
- **Live camera source control works identically** — same `/api/camera/connect`/
  `disconnect` endpoints, same dashboard gear-icon popover (`docs/deployment/local.md`
  §4). The only difference is network reachability — see below.

## Known limitation: reaching a LAN camera from the container

Verified this session: a mobile IP-Webcam camera that connects successfully when
`api-services` runs directly on the host (the non-Docker path) **timed out** when the
same URL was used from inside the `api` container on Docker's default bridge network
(`Connection to tcp://<phone-ip>:8080 failed: Connection timed out`, from the container's
logs). This is a Docker networking characteristic, not an app bug — the container's
bridge network doesn't automatically get the same LAN reachability the host has.

If `POST /api/camera/connect` reports "Still connecting" indefinitely against a real
camera, try (Linux hosts only — `network_mode: host` isn't available on Docker
Desktop for Mac/Windows):

```yaml
# docker/docker-compose.yml, api service
services:
  api:
    network_mode: host
    # remove `ports:` when using network_mode: host -- it's ignored and Compose warns
```

This was **not** re-verified live in this session (it would have required rebinding
port 8000, which the already-running non-Docker demo was using) — the reasoning above
is standard Docker behavior, not a guess, but treat it as the next thing to confirm if
you hit this.

## Verification notes

Actually built and run this session, not just written:

- `docker compose build` succeeded for both images (one retry needed for a transient
  `pip install` network timeout downloading a large wheel — unrelated to the Dockerfile
  itself).
- Ran both containers on non-conflicting ports (the host's real deployment was live on
  8000/4200 at the time) and confirmed: `GET /api/health` → `model_loaded: true,
  model_version: "v4"`; `GET /api/status` returned a clean no-camera-connected state;
  the dashboard root and a client-side route (`/events`) both returned HTTP 200 (the
  nginx SPA fallback works); a CORS-headers check against an `Origin: http://localhost:4200`
  request returned `access-control-allow-origin` correctly.
- Fixed two real bugs found only by actually building, not just reading the Dockerfiles:
  `docker/Dockerfile.api` was missing `scripts/` and `artifacts/experiment_results/` (
  `main.py` imports `scripts.utilities.config`/`logging_setup` and reads the promoted
  model's metadata — it would have crashed on startup) and `docker/Dockerfile.ui` still
  targeted the scaffold's default Streamlit UI, not this project's Angular app. Also
  filtered a `-e .` line out of the exported `api-services/requirements.txt` at install
  time (unresolvable by plain `pip install`, only ever worked via `uv sync`).
- Cleaned up all test containers/images afterward; the live host demo on 8000/4200 was
  confirmed undisturbed throughout.
