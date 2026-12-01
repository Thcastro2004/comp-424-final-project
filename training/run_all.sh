#!/usr/bin/env bash
# Start the whole training ground in the background: every job and the dashboard.
#   training/run_all.sh          start everything, then open http://127.0.0.1:8426
#   training/run_all.sh stop     stop every job and the dashboard
#   training/run_all.sh status
set -euo pipefail
cd "$(dirname "$0")/.."
PY=env/bin/python
RESULTS="${GG_RESULTS:-training/results}"
mkdir -p "$RESULTS/logs"

case "${1:-start}" in
  start)
    $PY training/pipeline.py start
    if [ -f "$RESULTS/server.pid" ] && kill -0 "$(cat "$RESULTS/server.pid")" 2>/dev/null; then
      echo "dashboard already running"
    else
      nohup $PY -u training/server.py >> "$RESULTS/logs/server.log" 2>&1 &
      echo $! > "$RESULTS/server.pid"
      echo "dashboard started"
    fi
    echo "open http://127.0.0.1:8426"
    ;;
  stop)
    $PY training/pipeline.py stop
    if [ -f "$RESULTS/server.pid" ]; then kill "$(cat "$RESULTS/server.pid")" 2>/dev/null || true; rm -f "$RESULTS/server.pid"; fi
    echo "dashboard stopped"
    ;;
  status)
    $PY training/pipeline.py status
    ;;
  *)
    echo "usage: training/run_all.sh [start|stop|status]"; exit 1
    ;;
esac
