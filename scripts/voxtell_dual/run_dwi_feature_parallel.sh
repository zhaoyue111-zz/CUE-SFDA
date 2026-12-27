#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "${ROOT}"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_dual/dwi_feature.yaml}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/voxtell_dwi_feature_20261228}"
GPU_FEATURE="${GPU_FEATURE:-0}"
GPU_CONFLICT="${GPU_CONFLICT:-1}"

launch_group() {
    local group="$1" gpu="$2"
    local lab_dir="${RUN_ROOT}/experiments/${group}/attempt-001"
    local log_dir="${RUN_ROOT}/logs"
    mkdir -p -- "${lab_dir}" "${log_dir}"
    CUDA_VISIBLE_DEVICES="${gpu}" python "${ROOT}/scripts/voxtell_dual/train_group.py" \
        --config "${CONFIG}" --group "${group}" --lab-dir "${lab_dir}" \
        >"${log_dir}/${group}.log" 2>&1 &
    LAST_PID=$!
    echo "launching ${group} on GPU ${gpu}; LAB_DIR=${lab_dir}; PID=${LAST_PID}"
}

launch_group DWI_Split_Feature "${GPU_FEATURE}"
pid_feature="${LAST_PID}"
launch_group DWI_Split_Feature_Conflict "${GPU_CONFLICT}"
pid_conflict="${LAST_PID}"
status_feature=0
status_conflict=0
wait "${pid_feature}" || status_feature=$?
wait "${pid_conflict}" || status_conflict=$?
echo "DWI_Split_Feature exit=${status_feature}; DWI_Split_Feature_Conflict exit=${status_conflict}"
if (( status_feature != 0 || status_conflict != 0 )); then
    exit 1
fi
