#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "${ROOT}"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_dual/dwi_feature.yaml}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/voxtell_dwi_feature_20261228}"
GPU="${EVAL_GPU:-${GPU:-0}}"

for group in DWI_Split_Feature DWI_Split_Feature_Conflict; do
    lab_dir="${RUN_ROOT}/experiments/${group}/attempt-001"
    CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/scripts/voxtell_dual/evaluate_group_best.py" \
        --config "${CONFIG}" --lab-dir "${lab_dir}" --gpu 0
done

CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/scripts/voxtell_dual/dwi_feature_topk.py" \
    --config "${CONFIG}" --gpu 0
python "${ROOT}/scripts/voxtell_dual/report_dwi_feature.py" --config "${CONFIG}"
