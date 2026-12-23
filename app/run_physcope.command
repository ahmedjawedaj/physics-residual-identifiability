#!/bin/bash
# PhyScope local launcher. Keep this Terminal window open while using the app. Press Control-C to stop.
#
# Discovers Python and Node instead of assuming install paths, refuses to start on a busy port,
# and only reports "ready" after the API answers AND the frontend can reach the API through its
# own proxy (a frontend that returns 200 over a dead API is treated as a failure).
#
# Options:   --check   print what would be used and exit
#            --smoke   after startup, run app/scripts/smoke_test.py, then stop
# Environment: PHYSCOPE_PYTHON, PHYSCOPE_NODE, PHYSCOPE_API_PORT (8012), PHYSCOPE_FRONTEND_PORT (3001),
#              PHYSCOPE_LOG_DIR, PHYSCOPE_RUNS_DIR, PHYSCOPE_REBUILD=1 (force a frontend rebuild)
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
FRONTEND_DIR="$SCRIPT_DIR/frontend"
API_PORT="${PHYSCOPE_API_PORT:-8012}"
FRONTEND_PORT="${PHYSCOPE_FRONTEND_PORT:-3001}"
LOG_DIR="${PHYSCOPE_LOG_DIR:-${TMPDIR:-/tmp}/physcope}"
API_LOG="$LOG_DIR/api.log"
FRONTEND_LOG="$LOG_DIR/frontend.log"
MODE="run"
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --smoke) MODE="smoke" ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done

say() { printf '%s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

find_python() {
  local candidates=() c
  [ -n "${PHYSCOPE_PYTHON:-}" ] && candidates+=("$PHYSCOPE_PYTHON")
  [ -n "${VIRTUAL_ENV:-}" ] && candidates+=("$VIRTUAL_ENV/bin/python")
  [ -n "${CONDA_PREFIX:-}" ] && candidates+=("$CONDA_PREFIX/bin/python")
  for c in python3 python; do
    command -v "$c" >/dev/null 2>&1 && candidates+=("$(command -v "$c")")
  done
  candidates+=("/opt/anaconda3/bin/python" "$HOME/anaconda3/bin/python" "$HOME/miniforge3/bin/python" \
               "$HOME/miniconda3/bin/python" "/opt/homebrew/bin/python3" "/usr/local/bin/python3")
  for c in "${candidates[@]}"; do
    [ -x "$c" ] || continue
    if "$c" -c 'import numpy, scipy, torch, fastapi, uvicorn, pydantic' >/dev/null 2>&1; then
      PYTHON="$c"; return 0
    fi
    REJECTED_PYTHON="${REJECTED_PYTHON:-}  $c: missing one of numpy scipy torch fastapi uvicorn pydantic
"
  done
  return 1
}

find_node() {
  local candidates=() c
  [ -n "${PHYSCOPE_NODE:-}" ] && candidates+=("$PHYSCOPE_NODE")
  command -v node >/dev/null 2>&1 && candidates+=("$(command -v node)")
  candidates+=("/opt/homebrew/bin/node" "/usr/local/bin/node")
  for c in "$HOME"/.nvm/versions/node/*/bin/node; do [ -x "$c" ] && candidates+=("$c"); done
  for c in "${candidates[@]}"; do
    [ -x "$c" ] && "$c" --version >/dev/null 2>&1 && { NODE="$c"; return 0; }
  done
  return 1
}

port_owner() { lsof -nP -iTCP:"$1" -sTCP:LISTEN 2>/dev/null | tail -n +2; }

PYTHON=""; NODE=""; REJECTED_PYTHON=""
find_python || die "No Python with numpy, scipy, torch, fastapi, uvicorn and pydantic was found.
${REJECTED_PYTHON}Set PHYSCOPE_PYTHON to a suitable interpreter, or install: python -m pip install numpy scipy torch fastapi uvicorn pydantic"
find_node || die "No working Node.js was found. Install Node 20+ or set PHYSCOPE_NODE."

say "Project:  $PROJECT_DIR"
say "Python:   $PYTHON ($("$PYTHON" --version 2>&1))"
say "Node:     $NODE ($("$NODE" --version))"
say "Ports:    API $API_PORT, frontend $FRONTEND_PORT"
say "Logs:     $API_LOG and $FRONTEND_LOG"
[ "$MODE" = "check" ] && exit 0

mkdir -p "$LOG_DIR" || die "Cannot create log directory $LOG_DIR"
: > "$API_LOG"; : > "$FRONTEND_LOG"

for p in "$API_PORT" "$FRONTEND_PORT"; do
  owner="$(port_owner "$p")"
  if [ -n "$owner" ]; then
    say "Port $p is already in use:"; say "$owner"
    die "Stop that process (kill <PID>) or choose another port with PHYSCOPE_API_PORT / PHYSCOPE_FRONTEND_PORT."
  fi
done

if [ "$API_PORT" != "8012" ] && [ -z "${PHYSCOPE_REBUILD:-}" ]; then
  die "The frontend build proxies to the API port chosen at build time (default 8012). Re-run with PHYSCOPE_REBUILD=1 to rebuild for port $API_PORT."
fi
# A build older than the source would show old screens without any warning, so it is rebuilt.
STALE=""
if [ -f "$FRONTEND_DIR/.next/BUILD_ID" ]; then
  STALE="$(cd "$FRONTEND_DIR" && find app components lib package.json package-lock.json next.config.ts -type f -newer .next/BUILD_ID 2>/dev/null | head -n 1)"
  [ -n "$STALE" ] && say "The frontend source changed since the last build ($STALE)."
fi
if [ ! -f "$FRONTEND_DIR/.next/BUILD_ID" ] || [ -n "$STALE" ] || [ -n "${PHYSCOPE_REBUILD:-}" ]; then
  say "Building the frontend (this takes about a minute)..."
  ( cd "$FRONTEND_DIR" || exit 1
    export PATH="$(dirname "$NODE"):$PATH" NEXT_TELEMETRY_DISABLED=1 PHYSCOPE_API_URL="http://127.0.0.1:$API_PORT"
    [ -d node_modules ] || npm ci --no-audit --no-fund
    npm run build ) > "$LOG_DIR/build.log" 2>&1 || { tail -n 25 "$LOG_DIR/build.log"; die "Frontend build failed. Full log: $LOG_DIR/build.log"; }
  [ -f "$FRONTEND_DIR/.next/BUILD_ID" ] || die "Build finished without a BUILD_ID. See $LOG_DIR/build.log"
fi

# Supervisor loops restart a crashed service, but give up after five crashes within ten seconds each.
supervise() {  # name logfile dir command...
  local name="$1" log="$2" dir="$3"; shift 3
  local quick=0 start end child=""
  # On TERM or INT the supervisor stops the service it owns, so nothing is left running.
  trap '[ -n "$child" ] && kill "$child" 2>/dev/null && wait "$child" 2>/dev/null; exit 0' TERM INT
  while true; do
    start=$(date +%s)
    ( cd "$dir" && exec "$@" ) >> "$log" 2>&1 &
    child=$!
    wait "$child"
    end=$(date +%s)
    if [ $((end - start)) -lt 10 ]; then quick=$((quick + 1)); else quick=0; fi
    if [ "$quick" -ge 5 ]; then echo "$name crashed five times in a row; giving up. See $log" >&2; return 1; fi
    echo "$name exited; restarting in 2 seconds. See $log"
    sleep 2
  done
}

export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT_DIR" NEXT_TELEMETRY_DISABLED=1
supervise API "$API_LOG" "$PROJECT_DIR" "$PYTHON" -m uvicorn app.backend.main:app --host 127.0.0.1 --port "$API_PORT" &
API_SUP=$!
supervise Frontend "$FRONTEND_LOG" "$FRONTEND_DIR" "$NODE" ./node_modules/next/dist/bin/next start --hostname 127.0.0.1 --port "$FRONTEND_PORT" &
FRONTEND_SUP=$!

stop_all() {
  trap - INT TERM EXIT
  say "Stopping PhyScope..."
  kill "$API_SUP" "$FRONTEND_SUP" 2>/dev/null   # each supervisor stops the service it owns
  wait "$API_SUP" "$FRONTEND_SUP" 2>/dev/null
}
trap stop_all INT TERM EXIT

fail_startup() {
  say ""; say "STARTUP FAILED: $1"
  say "--- last API log lines ($API_LOG)"; tail -n 15 "$API_LOG"
  say "--- last frontend log lines ($FRONTEND_LOG)"; tail -n 15 "$FRONTEND_LOG"
  exit 1
}

wait_for() {  # description url required-substring seconds
  local i=0
  while [ "$i" -lt "$4" ]; do
    if curl -fsS --max-time 3 "$2" 2>/dev/null | grep -q "$3"; then say "  ok: $1"; return 0; fi
    kill -0 "$API_SUP" 2>/dev/null && kill -0 "$FRONTEND_SUP" 2>/dev/null || fail_startup "a service supervisor stopped"
    sleep 1; i=$((i + 1))
  done
  return 1
}

say "Waiting for services..."
wait_for "API health" "http://127.0.0.1:$API_PORT/api/health" '"status":"ok"' 60 || fail_startup "the API did not report status ok within 60 s (it may be degraded: check /api/health)"
wait_for "frontend page" "http://127.0.0.1:$FRONTEND_PORT/" "PHYSCOPE" 60 || fail_startup "the frontend page did not load within 60 s"
wait_for "frontend reaches API through its proxy" "http://127.0.0.1:$FRONTEND_PORT/api/health" '"status":"ok"' 30 || fail_startup "the frontend loads but cannot reach the API (check PHYSCOPE_API_URL used at build time)"

say ""
say "PhyScope is ready:  http://127.0.0.1:$FRONTEND_PORT/   (API docs: http://127.0.0.1:$API_PORT/docs)"
if [ "$MODE" = "smoke" ]; then
  "$PYTHON" "$SCRIPT_DIR/scripts/smoke_test.py" --api "http://127.0.0.1:$API_PORT" --frontend "http://127.0.0.1:$FRONTEND_PORT"
  exit $?
fi
say "Keep this Terminal window open; press Control-C to stop."
wait
