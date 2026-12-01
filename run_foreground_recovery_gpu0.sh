#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
experiments=(M0 M1a M2 M5)
gpu=0
status_dir="outputs/foreground_recovery/queue_gpu${gpu}"
mkdir -p "$status_dir"
for method in "${experiments[@]}"; do
  out="outputs/foreground_recovery/${method}"
  if [[ -f "$out/training_summary.json" ]]; then
    echo "[$method] complete; skipping"
    continue
  fi
  log="$status_dir/${method}.log"
  printf 'running\t%s\t%s\n' "$method" "$(date -Is)" > "$status_dir/${method}.status"
  set +e
  CUDA_VISIBLE_DEVICES="$gpu" python scripts/run_otsu_ema_self_training.py \
      --config "configs/foreground_recovery_${method,,}.yaml" \
      --gpu-id 0 --output-dir "$out" --gt-path /data/hilab/datasets/WCH_MRI145/DWI/labels \
      2>&1 | tee "$log"
  code=${PIPESTATUS[0]}
  set -e
  if [[ $code -eq 0 ]]; then
    printf 'complete\t%s\n' "$(date -Is)" > "$status_dir/${method}.status"
  else
    printf 'failed\texit=%s\t%s\n' "$code" "$(date -Is)" > "$status_dir/${method}.status"
    echo "[$method] failed (exit $code); see $log" >&2
    exit "$code"
  fi
done
