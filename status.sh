#!/usr/bin/env bash
# Quick progress check (safe to run anytime, from the same or a new shell).
done=$(find results -maxdepth 1 -name '*.csv' 2>/dev/null | wc -l | tr -d ' ')
echo "finished configs: ${done} / 36 (full grid)"
if [ -f run.pid ] && kill -0 "$(cat run.pid)" 2>/dev/null; then
  echo "status: RUNNING (PID $(cat run.pid))"
elif pgrep -f "python.*launch\.py" >/dev/null 2>&1; then
  echo "status: RUNNING"
else
  echo "status: not running"
fi
echo "--- last 5 log lines ---"
tail -n 5 logs/run.log 2>/dev/null || true
