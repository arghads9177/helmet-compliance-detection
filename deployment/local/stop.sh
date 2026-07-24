#!/usr/bin/env bash
# Phase 8 local demo: stop the api-services and ui-services processes started by
# start.sh, using the PID file it wrote.
#
# Usage:
#   deployment/local/stop.sh
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$REPO_ROOT/outputs/local-run"
PID_FILE="$RUN_DIR/pids.env"
# Must match the ports start.sh launches on.
API_PORT=8000
UI_PORT=4200

API_PID=""
UI_PID=""
if [[ -f "$PID_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$PID_FILE"
else
    echo "No PID file at $PID_FILE -- checking ports $API_PORT/$UI_PORT directly in case something is still running." >&2
fi

stop_pid() {
    local name="$1" pid="$2"
    if [[ -z "$pid" ]]; then
        return
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "$name (PID $pid) is not running."
        return
    fi
    echo "Stopping $name (PID $pid)..."
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || return
        sleep 0.5
    done
    echo "$name (PID $pid) did not exit after SIGTERM, sending SIGKILL." >&2
    kill -9 "$pid" 2>/dev/null || true
}

stop_pid "ui-services (ng serve)" "${UI_PID:-}"
stop_pid "api-services (uvicorn)" "${API_PID:-}"

# Guaranteed cleanup: kill whatever is actually bound to the demo ports, in case either
# process spawned children start.sh's tracked PID didn't cover (e.g. ng serve's esbuild
# workers). The port, not the PID, is what actually needs to be free for the next start.
stop_port() {
    local port="$1" label="$2"
    command -v lsof >/dev/null 2>&1 || return
    local leftover
    leftover="$(lsof -ti tcp:"$port" 2>/dev/null || true)"
    if [[ -n "$leftover" ]]; then
        echo "Port $port ($label) still bound by PID(s) $leftover -- killing."
        # shellcheck disable=SC2086
        kill -9 $leftover 2>/dev/null || true
    fi
}
stop_port "$API_PORT" "api-services"
stop_port "$UI_PORT" "ui-services"

rm -f "$PID_FILE"
echo "Stopped."
