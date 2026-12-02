#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
gpu=1
root="outputs/p3a_stage2_low_confidence"
baseline="$root/baseline_iteration_000300/baseline_audit.json"
while [[ ! -f "$baseline" ]]; do
  echo "[GPU1] waiting for fresh iteration-300 baseline audit: $baseline"
  sleep 30
done

status_dir="$root/queue_gpu${gpu}"
mkdir -p "$status_dir"
for method in S2 S4; do
  out="$root/$method"
  if [[ -f "$out/training_summary.json" ]]; then
    echo "[$method] complete; skipping"
    continue
  fi
  log="$status_dir/${method}.log"
  printf 'running\t%s\t%s\n' "$method" "$(date -Is)" > "$status_dir/${method}.status"
  set +e
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=.:src python scripts/run_p3a_stage2.py \
    --config "configs/p3a_stage2_${method,,}.yaml" --method "$method" \
    --gpu-id 0 --output-dir "$out" 2>&1 | tee "$log"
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
