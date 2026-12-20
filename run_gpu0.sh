#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_DIR="/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1"
PHYSICAL_GPU="${1:-${CUE_SFDA_GPU0:-0}}"
PYTHON_BIN="${CUE_SFDA_PYTHON:-/home/ubuntu/anaconda3/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment missing or not executable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -d "$PROJECT_DIR" ]]; then
  echo "Project directory missing: $PROJECT_DIR" >&2
  exit 2
fi
cd "$PROJECT_DIR"
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export CUE_SFDA_PHYSICAL_GPU="$PHYSICAL_GPU"
exec "$PYTHON_BIN" scripts/local_dice_night/queue_runner.py --physical-gpu "$PHYSICAL_GPU" \
  --groups B0_control I1_interval O0_region_pixel O1_region_hierarchical
