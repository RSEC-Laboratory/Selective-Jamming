#!/usr/bin/env bash
# Stop the detached run and its child worker processes cleanly.
if [ -f run.pid ]; then
  PID=$(cat run.pid)
  if kill -0 "$PID" 2>/dev/null; then
    pkill -TERM -P "$PID" 2>/dev/null || true
    kill -TERM "$PID" 2>/dev/null || true
    sleep 3
    pkill -KILL -P "$PID" 2>/dev/null || true
    kill -KILL "$PID" 2>/dev/null || true
  fi
  rm -f run.pid
else
  pkill -TERM -f "python.*launch\.py" 2>/dev/null || true
  sleep 2
  pkill -KILL -f "python.*launch\.py" 2>/dev/null || true
fi
echo "stopped. GPU memory now:"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader 2>/dev/null || true
