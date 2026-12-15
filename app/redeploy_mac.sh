#!/bin/bash
# One-time Mac redeploy: stop stale PhyScope processes, rebuild the frontend, start the real services
# on the intended ports, and run the API smoke test against them. Run it from Terminal on the Mac.
#   bash app/redeploy_mac.sh            (from physics-residual-identifiability)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "Listeners on the PhyScope ports right now:"
for p in 8012 3001 3002; do lsof -nP -iTCP:$p -sTCP:LISTEN 2>/dev/null | tail -n +2 | sed "s/^/  port $p: /"; done
read -r -p "Stop only the uvicorn app.backend and next processes listed above? [y/N] " yn
[ "$yn" = "y" ] || { echo "Nothing stopped."; exit 1; }
for p in 8012 3001 3002; do
  for pid in $(lsof -nP -tiTCP:$p -sTCP:LISTEN 2>/dev/null); do
    cmd="$(ps -o command= -p "$pid")"
    case "$cmd" in
      *uvicorn*app.backend*|*next*start*|*next-server*) echo "stopping $pid ($cmd)"; kill "$pid" ;;
      *) echo "SKIPPING $pid, not a PhyScope process: $cmd" ;;
    esac
  done
done
sleep 2
cd "$HERE/.." || exit 1
echo "Rebuilding and starting; the smoke test runs once the services answer."
PHYSCOPE_REBUILD=1 bash "$HERE/run_physcope.command" --smoke || { echo "SMOKE FAILED. Logs: ${TMPDIR:-/tmp}/physcope"; exit 1; }
echo
echo "Smoke passed. Start the app for normal use with:  bash app/run_physcope.command"
echo "Then open http://127.0.0.1:3001/ and run the browser checklist in app/MAC_BROWSER_CHECKLIST.md"
