#!/usr/bin/env bash
# Scheduler entry after GPU0 B0 completion: anchor replay screen and selected full run.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
RUN_ID=${1:?usage: run_gpu1_full.sh SAME_UNIQUE_RUN_ID}
[[ "$RUN_ID" != */* ]] || { echo "RUN_ID must be one path component" >&2; exit 2; }
RUN="$ROOT/outputs/cue-sfda-dwi-liver-cancer/$RUN_ID"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
umask 077
if [[ ! -f "$RUN/b0/training_summary.json" ]]; then
  echo "B0 is not complete: missing $RUN/b0/training_summary.json. Run scripts/run_gpu0_full.sh $RUN_ID and wait for B0 to finish first." >&2
  exit 1
fi
if [[ ! -f "$RUN/b0/checkpoints/best.pt" ]]; then
  echo "B0 best checkpoint is missing: $RUN/b0/checkpoints/best.pt" >&2
  exit 1
fi
python scripts/select_reconstructed_b1.py --run-dir "$RUN" --preflight
LAB_DIR="$RUN/anchors" python scripts/prepare_c2_anchors.py \
  --config "$RUN/b0.yaml" --checkpoint "$RUN/b0/checkpoints/best.pt" \
  --output "$RUN/anchors" --gpu-id 1
LAB_DIR="$RUN/b1_005" python scripts/run_reconstructed_c2.py --config "$RUN/b1_005.yaml" --gpu-id 1
LAB_DIR="$RUN/b1_010" python scripts/run_reconstructed_c2.py --config "$RUN/b1_010.yaml" --gpu-id 1
if ! SELECTED=$(python scripts/select_reconstructed_b1.py --run-dir "$RUN"); then
  python scripts/summarize_reconstructed_c2.py --run-dir "$RUN"
  exit 0
fi
LAB_DIR="$RUN/$SELECTED" python scripts/run_reconstructed_c2.py \
  --config "$RUN/$SELECTED.yaml" --gpu-id 1 --end-iteration 1000
if python scripts/select_reconstructed_b1.py --run-dir "$RUN" --check-removal "$SELECTED"; then
  LAB_DIR="$RUN/removed" python scripts/run_reconstructed_c2.py --config "$RUN/removed.yaml" --gpu-id 1
fi
python scripts/summarize_reconstructed_c2.py --run-dir "$RUN"
