#!/usr/bin/env bash
# Launch the full grid DETACHED so it survives logout and frees your shell.
# Resumable: re-run this after a disconnect/crash and it continues where it left off.
#
#   bash run.sh            # full grid on all 8 GPUs, in the background
#   bash run.sh --smoke    # tiny end-to-end sanity run, in the background
#
# Monitor:   tail -f logs/run.log        (or logs/gpu0.log ... gpu7.log)
# Progress:  bash status.sh
# Stop:      bash stop.sh
set -e
mkdir -p logs results checkpoints
# reduce allocator fragmentation (the OOM culprit under multi-config GPUs)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$#" -eq 0 ]; then
  set -- --gpus 8
fi
nohup python -u launch.py "$@" > logs/run.log 2>&1 &
echo $! > run.pid
echo "launched: PID $(cat run.pid), args: $*"
echo "monitor:  tail -f logs/run.log"
echo "you can safely close this shell now."
