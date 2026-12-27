#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "${ROOT}"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_dual/dwi_empty_insert.yaml}"
GPU="${GPU:-0}"

CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/scripts/voxtell_dual/dwi_empty_insert_assets.py" \
    --config "${CONFIG}" --gpu 0
python "${ROOT}/scripts/voxtell_dual/dwi_empty_insert_preflight.py" --config "${CONFIG}"
