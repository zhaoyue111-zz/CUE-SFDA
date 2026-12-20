#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_DIR="/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1"
PHYSICAL_GPU="${1:-${CUE_SFDA_GPU1:-1}}"
PYTHON_BIN="${2:-${CUE_SFDA_PYTHON:-/home/ubuntu/anaconda3/bin/python}}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment missing or not executable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -d "$PROJECT_DIR" ]]; then
  echo "Project directory missing: $PROJECT_DIR" >&2
  exit 2
fi
cd "$PROJECT_DIR"
if ! "$PYTHON_BIN" -c 'import torch, yaml, numpy, scipy, transformers, nnunetv2' >/dev/null 2>&1; then
  echo "Python environment lacks a required project dependency (torch, PyYAML, NumPy, SciPy, Transformers, nnunetv2): $PYTHON_BIN" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export CUE_SFDA_PHYSICAL_GPU="$PHYSICAL_GPU"
exec "$PYTHON_BIN" scripts/local_dice_night/queue_runner.py --physical-gpu "$PHYSICAL_GPU" \
  --groups P0_cross_prompt_uniform P1_cross_prompt_hierarchical \
           C0_global_style_consistency C1_protected_context
