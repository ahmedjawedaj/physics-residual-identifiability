#!/bin/bash
# One window. Stops the old PhyScope launcher and its servers (uvicorn app.backend, next) on ports 8012, 3001
# and 3002, rebuilds the frontend so the newest Research panel is included, then starts PhyScope.
# Keep this Terminal window open while using the app. Press Control-C to stop.
cd "$(dirname "$0")" || exit 1
# 1. Old launcher supervisors (they restart a stopped server within 2 seconds, so they go first)
for pid in $(pgrep -f "run_physcope.command"); do
  if [ "$pid" != "$$" ] && [ "$pid" != "$PPID" ]; then echo "stopping old PhyScope launcher $pid"; kill "$pid"; fi
done
sleep 4
# 2. Anything still listening on the PhyScope ports must be a PhyScope server, else we leave it alone
for p in 8012 3001 3002; do
  for pid in $(lsof -nP -tiTCP:$p -sTCP:LISTEN 2>/dev/null); do
    cmd="$(ps -o command= -p "$pid")"
    case "$cmd" in
      *uvicorn*app.backend*|*next*) echo "stopping stale PhyScope process $pid on port $p"; kill "$pid" ;;
      *) echo "port $p is held by something that is not PhyScope ($pid: $cmd). Not touching it."; exit 1 ;;
    esac
  done
done
sleep 3
PHYSCOPE_REBUILD=1 exec bash ./run_physcope.command
