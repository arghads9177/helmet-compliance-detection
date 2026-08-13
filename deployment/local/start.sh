#!/usr/bin/env bash
# Phase 8 local demo: start api-services (FastAPI/uvicorn) and ui-services/angular
# (ng serve) together with one command. Companion to stop.sh, which reads the same PID
# file this script writes.
#
# Usage:
#   deployment/local/start.sh
#
# Requires (see docs/implementation-plan.md Phase 0/README): `uv sync` already run at
# the repo root, `npm install` already run in ui-services/angular/, and
# api-services/config/.env present (copy from .env.example if missing -- CAMERA_URL can
# stay empty for a camera-less demo, per the guard in api-services/main.py).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$REPO_ROOT/outputs/local-run"
LOG_DIR="$REPO_ROOT/outputs/logs"
PID_FILE="$RUN_DIR/pids.env"
API_LOG="$LOG_DIR/api-services.local.log"
UI_LOG="$LOG_DIR/ui-services.local.log"
API_PORT=8000
UI_PORT=4200

# exFAT (no POSIX symlinks) can't host `uv`'s default .venv -- see README/CLAUDE.md.
# If the repo's own .venv is missing/broken and the caller hasn't already pointed
# UV_PROJECT_ENVIRONMENT elsewhere, default to the off-mount path documented there
# (~/.venvs/<repo-name>) rather than requiring it to be pre-exported in the caller's
# shell profile, since `uv run` otherwise fails with "not a valid Python environment".
if [[ -z "${UV_PROJECT_ENVIRONMENT:-}" && ! -x "$REPO_ROOT/.venv/bin/python" ]]; then
    export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/$(basename "$REPO_ROOT")"
    echo "Repo .venv missing/broken (exFAT symlink limitation) -- using UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT" >&2
fi

mkdir -p "$RUN_DIR" "$LOG_DIR"

port_in_use() {
    # A plain TCP connect probe via bash's /dev/tcp, not `lsof`/`ss` -- those enumerate
    # every process's open file descriptors to map a socket back to a PID, which needs
    # read access `lsof` doesn't always have (sandboxed/containerized shells in
    # particular can see the port respond over loopback while `lsof -ti` reports
    # nothing, which previously made this check false-negative and made start.sh roll
    # back a server that had actually come up cleanly). A connect attempt only needs
    # the kernel's routing, not process introspection, so it works everywhere.
    #
    # The fd-open/close must both happen inside the `(...)` subshell: a bare `exec
    # 3<>...`/`exec 3>&-` with no command word applies its redirections to the calling
    # shell *permanently*, not just to this check -- done at the top level that would
    # silently nuke start.sh's own stderr (and everything piped through it) the first
    # time this function runs.
    (exec 3<>"/dev/tcp/127.0.0.1/$1" && exec 3>&-) 2>/dev/null
}

if port_in_use "$API_PORT"; then
    echo "Port $API_PORT is already in use -- api-services (or something else) is already running. Run deployment/local/stop.sh first, or free the port manually." >&2
    exit 1
fi
if port_in_use "$UI_PORT"; then
    echo "Port $UI_PORT is already in use -- ui-services (or something else) is already running. Run deployment/local/stop.sh first, or free the port manually." >&2
    exit 1
fi

if [[ ! -f "$REPO_ROOT/api-services/config/.env" ]]; then
    echo "api-services/config/.env not found -- copying from .env.example (CAMERA_URL empty, edit if you have a camera)." >&2
    cp "$REPO_ROOT/api-services/config/.env.example" "$REPO_ROOT/api-services/config/.env"
fi

echo "Starting api-services (uvicorn) -- log: $API_LOG"
(
    cd "$REPO_ROOT/api-services"
    exec uv run uvicorn main:app --host 0.0.0.0 --port "$API_PORT"
) >"$API_LOG" 2>&1 &
API_PID=$!

echo "Starting ui-services/angular (ng serve) -- log: $UI_LOG"
(
    cd "$REPO_ROOT/ui-services/angular"
    exec node node_modules/@angular/cli/bin/ng.js serve --port "$UI_PORT"
) >"$UI_LOG" 2>&1 &
UI_PID=$!

cat >"$PID_FILE" <<EOF
API_PID=$API_PID
UI_PID=$UI_PID
EOF

wait_for_port() {
    local port="$1" label="$2" log="$3" timeout_s="$4"
    local waited=0
    while ! port_in_use "$port"; do
        sleep 1
        waited=$((waited + 1))
        if [[ "$waited" -ge "$timeout_s" ]]; then
            echo "$label did not come up on port $port within ${timeout_s}s -- see $log" >&2
            return 1
        fi
    done
}

# 90s, not 20s: when CAMERA_URL is set, api-services' FastAPI lifespan loads the YOLO
# model AND opens cv2.VideoCapture on the camera synchronously before the port starts
# accepting connections (main.py's `if settings.camera_url and app.state.model_loaded`
# branch) -- noticeably slower than the camera-less path a tighter timeout was tuned
# against, especially on a loaded CPU-only machine.
if ! wait_for_port "$API_PORT" "api-services" "$API_LOG" 90; then
    "$REPO_ROOT/deployment/local/stop.sh" >/dev/null 2>&1 || true
    exit 1
fi
if ! wait_for_port "$UI_PORT" "ui-services" "$UI_LOG" 60; then
    "$REPO_ROOT/deployment/local/stop.sh" >/dev/null 2>&1 || true
    exit 1
fi

echo
echo "api-services up: http://localhost:$API_PORT  (docs: /docs, health: /api/health)"
echo "ui-services up:  http://localhost:$UI_PORT"
echo
echo "Logs: $API_LOG , $UI_LOG"
echo "Stop both with: deployment/local/stop.sh"
