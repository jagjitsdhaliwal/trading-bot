#!/usr/bin/env bash
# One command: update, install, and run the whole pipeline in the background.
#   ./autopilot.sh            start (safe to re-run; finished steps are cached)
#   ./autopilot.sh status     show progress
#   ./autopilot.sh stop       stop a running autopilot
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/autopilot
LOG=data/autopilot/autopilot.log
PID=data/autopilot/autopilot.pid

case "${1:-start}" in
  status)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "running (pid $(cat "$PID"))"; else echo "not running"; fi
    tail -n 25 "$LOG" 2>/dev/null || true
    exit 0 ;;
  stop)
    [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null && echo "stopped" || echo "not running"
    exit 0 ;;
esac

if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then
  echo "autopilot already running (pid $(cat "$PID")). ./autopilot.sh status to check it."; exit 0
fi

git pull --ff-only || echo "(git pull skipped)"
command -v ffmpeg >/dev/null || { command -v brew >/dev/null && brew install ffmpeg; }
command -v deno   >/dev/null || { command -v brew >/dev/null && brew install deno; } || true
uv sync --all-extras -q

nohup uv run python autopilot.py "$@" >"$LOG" 2>&1 &
echo $! >"$PID"
echo "autopilot started in the background (pid $!)."
echo "  progress:  ./autopilot.sh status"
echo "  results:   data/autopilot/summary.md  (you'll also get a notification when it finishes)"
