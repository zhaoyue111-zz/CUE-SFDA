#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
QUEUE=analysis/hierarchical_dice_self_training/experiment_queue.json
LOG=analysis/hierarchical_dice_self_training/scheduler.log
if [[ ! -f "$QUEUE" ]]; then
  echo "Queue is missing: $QUEUE" >&2
  exit 2
fi
mkdir -p analysis/hierarchical_dice_self_training
echo "Starting durable two-GPU scheduler in the managed foreground session; queue=$QUEUE log=$LOG"
exec python scripts/hierarchical_dice_self_training/scheduler.py --queue "$QUEUE" --devices 0 1 >> "$LOG" 2>&1
