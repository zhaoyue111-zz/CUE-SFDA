#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "${ROOT}"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_dual/dwi_empty_insert.yaml}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/voxtell_dwi_empty_insert_20261227}"
GPU_INSERT="${GPU_INSERT:-0}"
GPU_SWAP="${GPU_SWAP:-1}"

python "${ROOT}/scripts/voxtell_dual/dwi_empty_insert_preflight.py" --config "${CONFIG}"

# This is a short formal-path smoke, not the 600-step experiment. It exercises
# the real 192^3 model, four-prompt multi-window backward, the new objective,
# and latest.ckpt restore/rotation state before either isolated LAB_DIR starts.
CUDA_VISIBLE_DEVICES="${GPU_INSERT}" python "${ROOT}/scripts/voxtell_dual/dual_lora_training_entry_smoke.py" \
    --config "${CONFIG}" --gpu 0 --groups DWI_P_Split DWI_Split_Insert DWI_Split_Swap

# The prior Split/Isolate runs are already complete. Reuse their best weights,
# independently reload them only when the sealed 44-case best reload is absent.
verify_existing_reload() {
    local group="$1"
    PYTHONPATH="${ROOT}/scripts/voxtell_dual:${ROOT}/src" python - "${group}" <<'PY'
import sys
from pathlib import Path
from report_dwi_dual_lora import load_group

root = Path("outputs/voxtell_dwi_dual_lora_20261227").resolve()
result, _ = load_group(root, sys.argv[1])
print(f"verified and reused {sys.argv[1]} best reload at step {result['best_iteration']}")
PY
}

for group in DWI_P_Split DWI_P_Isolate; do
    lab_dir="${ROOT}/outputs/voxtell_dwi_dual_lora_20261227/experiments/${group}/attempt-001"
    if [[ -f "${lab_dir}/independent_validation/best_reload.json" ]]; then
        verify_existing_reload "${group}"
    else
        gpu="${GPU_INSERT}"
        [[ "${group}" != "DWI_P_Isolate" ]] || gpu="${GPU_SWAP}"
        CUDA_VISIBLE_DEVICES="${gpu}" python "${ROOT}/scripts/voxtell_dual/evaluate_group_best.py" \
            --config "${ROOT}/configs/voxtell_dual/dwi_dual_lora.yaml" \
            --lab-dir "${lab_dir}" --gpu 0
    fi
done
python "${ROOT}/scripts/voxtell_dual/report_dwi_dual_lora.py" \
    --config "${ROOT}/configs/voxtell_dual/dwi_dual_lora.yaml"

launch_group() {
    local group="$1" gpu="$2"
    local lab_dir="${RUN_ROOT}/experiments/${group}/attempt-001"
    mkdir -p -- "${lab_dir}" "${RUN_ROOT}/logs"
    CUDA_VISIBLE_DEVICES="${gpu}" python "${ROOT}/scripts/voxtell_dual/train_group.py" \
        --config "${CONFIG}" --group "${group}" --lab-dir "${lab_dir}" \
        >"${RUN_ROOT}/logs/${group}.log" 2>&1 &
    LAST_PID=$!
    echo "launching ${group} on GPU ${gpu}; LAB_DIR=${lab_dir}; PID=${LAST_PID}"
}

launch_group DWI_Split_Insert "${GPU_INSERT}"
pid_insert="${LAST_PID}"
launch_group DWI_Split_Swap "${GPU_SWAP}"
pid_swap="${LAST_PID}"
status_insert=0
status_swap=0
wait "${pid_insert}" || status_insert=$?
wait "${pid_swap}" || status_swap=$?
echo "DWI_Split_Insert exit=${status_insert}; DWI_Split_Swap exit=${status_swap}"
if (( status_insert != 0 || status_swap != 0 )); then
    exit 1
fi

CUDA_VISIBLE_DEVICES="${GPU_INSERT}" python "${ROOT}/scripts/voxtell_dual/evaluate_group_best.py" \
    --config "${CONFIG}" \
    --lab-dir "${RUN_ROOT}/experiments/DWI_Split_Insert/attempt-001" --gpu 0
CUDA_VISIBLE_DEVICES="${GPU_SWAP}" python "${ROOT}/scripts/voxtell_dual/evaluate_group_best.py" \
    --config "${CONFIG}" \
    --lab-dir "${RUN_ROOT}/experiments/DWI_Split_Swap/attempt-001" --gpu 0
CUDA_VISIBLE_DEVICES="${GPU_INSERT}" python "${ROOT}/scripts/voxtell_dual/dwi_topk_analysis.py" \
    --config "${CONFIG}" --gpu 0
python "${ROOT}/scripts/voxtell_dual/report_dwi_empty_insert.py" --config "${CONFIG}"
