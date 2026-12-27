#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "${ROOT}"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_dual/dwi_dual_lora.yaml}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/voxtell_dwi_dual_lora_20261227}"
GPU_SPLIT="${GPU_SPLIT:-0}"
GPU_ISOLATE="${GPU_ISOLATE:-1}"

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

launch_group DWI_P_Split "${GPU_SPLIT}"
pid_split="${LAST_PID}"
launch_group DWI_P_Isolate "${GPU_ISOLATE}"
pid_isolate="${LAST_PID}"
status_split=0
status_isolate=0
wait "${pid_split}" || status_split=$?
wait "${pid_isolate}" || status_isolate=$?
echo "DWI_P_Split exit=${status_split}; DWI_P_Isolate exit=${status_isolate}"
if (( status_split != 0 || status_isolate != 0 )); then
    exit 1
fi
