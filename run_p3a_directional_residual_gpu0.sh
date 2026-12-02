#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
gpu=0
root="outputs/p3a_stage2_directional_residual_queue/gpu${gpu}"
mkdir -p "$root"

run_stage() {
  local method="$1" stem="$2" output="$3"
  local config="configs/p3a_stage2_${stem}.yaml"
  mkdir -p "$output"
  if [[ -f "$output/training_summary.json" ]]; then
    echo "[$method] complete; skipping"
    return 0
  fi
  if [[ "$method" == R1-* ]]; then
    if CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=.:src python scripts/prepare_p3a_directional_test_gates.py \
      --config "$config" --gpu-id 0 2>&1 | tee "$output/test_gate_generation.log"; then
      :
    else
      local -a status=("${PIPESTATUS[@]}")
      return "${status[0]}"
    fi
  fi
  if CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=.:src python scripts/run_p3a_directional.py \
    --config "$config" --method "$method" --gpu-id 0 --output-dir "$output" 2>&1 | tee "$output/console.log"; then
    return 0
  else
    local -a status=("${PIPESTATUS[@]}")
    return "${status[0]}"
  fi
}

for entry in "S1-FP s1_fp outputs/p3a_stage2_directional/S1-FP" \
             "R1-FP r1_fp outputs/p3a_stage2_residual/R1-FP" \
             "R1-Both r1_both outputs/p3a_stage2_residual/R1-Both"; do
  read -r method stem output <<< "$entry"
  printf 'running\t%s\t%s\n' "$method" "$(date -Is)" > "$root/${method}.status"
  if run_stage "$method" "$stem" "$output"; then
    printf 'complete\t%s\n' "$(date -Is)" > "$root/${method}.status"
  else
    code=$?
    printf 'failed\texit=%s\t%s\n' "$code" "$(date -Is)" > "$root/${method}.status"
    exit "$code"
  fi
done
