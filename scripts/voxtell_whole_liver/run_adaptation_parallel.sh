#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_whole_liver.yaml}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/voxtell_whole_liver_20261228}"
CONDA_ENV="${CONDA_ENV:-voxtell}"
PYTHON="${PYTHON:-python}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
USE_CONDA="${USE_CONDA:-1}"

if [[ "${GPU0}" == "${GPU1}" ]]; then
    echo "GPU0 and GPU1 must be different physical GPUs" >&2
    exit 2
fi
mkdir -p -- "${RUN_ROOT}/experiments" "${RUN_ROOT}/logs" "${RUN_ROOT}/report"
RUN_ROOT="$(realpath -m -- "${RUN_ROOT}")"
CONFIG="$(realpath -- "${CONFIG}")"

run_in_env() {
    if [[ "${USE_CONDA}" == "1" ]]; then
        conda run --no-capture-output -n "${CONDA_ENV}" "${PYTHON}" "$@"
    else
        "${PYTHON}" "$@"
    fi
}

run_group() {
    local group="$1" gpu="$2" base_group="${3:-}"
    local stamp log_path status=0 attempt=1 lab_dir
    stamp="$(date +%Y%m%d_%H%M%S)"
    log_path="${RUN_ROOT}/logs/${group}_${stamp}.log"
    while :; do
        lab_dir="${RUN_ROOT}/experiments/${group}/attempt-$(printf '%03d' "${attempt}")"
        if [[ ! -e "${lab_dir}" && ! -L "${lab_dir}" ]]; then
            break
        fi
        if [[ -f "${lab_dir}/metrics_summary.json" ]]; then
            echo "Refusing to overwrite completed group LAB_DIR: ${lab_dir}" >&2
            return 2
        fi
        if [[ ! -f "${lab_dir}/failure.json" ]]; then
            echo "Refusing to replace incomplete or source-unknown LAB_DIR: ${lab_dir}" >&2
            return 2
        fi
        attempt=$((attempt + 1))
    done
    mkdir -p -- "${RUN_ROOT}/experiments/${group}"
    echo "launch group=${group} physical_gpu=${gpu} lab_dir=${lab_dir} log=${log_path}"
    if [[ -n "${base_group}" ]]; then
        CUDA_VISIBLE_DEVICES="${gpu}" run_in_env \
            "${ROOT}/scripts/voxtell_whole_liver/train_adapt.py" \
            --config "${CONFIG}" --group "${group}" --base-group "${base_group}" \
            --physical-gpu "${gpu}" --lab-dir "${lab_dir}" >"${log_path}" 2>&1 || status=$?
    else
        CUDA_VISIBLE_DEVICES="${gpu}" run_in_env \
            "${ROOT}/scripts/voxtell_whole_liver/train_adapt.py" \
            --config "${CONFIG}" --group "${group}" --physical-gpu "${gpu}" \
            --lab-dir "${lab_dir}" >"${log_path}" 2>&1 || status=$?
    fi
    echo "finished group=${group} status=${status} lab_dir=${lab_dir}"
    return "${status}"
}

run_pair() {
    local first="$1" second="$2" first_gpu="$3" second_gpu="$4"
    local p1 p2 s1=0 s2=0
    run_if_needed "${first}" "${first_gpu}" & p1=$!
    run_if_needed "${second}" "${second_gpu}" & p2=$!
    wait "${p1}" || s1=$?
    wait "${p2}" || s2=$?
    if (( s1 != 0 || s2 != 0 )); then
        echo "pair failed: ${first}=${s1}, ${second}=${s2}" >&2
        return 1
    fi
}

run_if_needed() {
    local group="$1" gpu="$2" base_group="${3:-}"
    if compgen -G "${RUN_ROOT}/experiments/${group}/attempt-*/metrics_summary.json" >/dev/null; then
        echo "skip completed group=${group}"
        return 0
    fi
    run_group "${group}" "${gpu}" "${base_group}"
}

choose_best_stage2() {
    run_in_env - "${RUN_ROOT}" <<'PY'
import json
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
names = ("L2", "L3", "L3T", "L4")
rows = []
for name in names:
    attempts = sorted((root / "experiments" / name).glob("attempt-*/metrics_summary.json"))
    if not attempts:
        raise SystemExit(f"Stage-two group has no completed attempt: {name}")
    path = attempts[-1]
    data = json.loads(path.read_text())
    if data.get("status") != "complete":
        raise SystemExit(f"Stage-two group is incomplete: {path}")
    rows.append((float(data["best_validation_dice"]), name))
print(max(rows)[1])
PY
}

exec > >(tee -a "${RUN_ROOT}/logs/adaptation_scheduler.log") 2>&1
echo "adaptation scheduler start=$(date --iso-8601=seconds)"
echo "stable_source_commit=602f2a37908df57f294d883cefe31cd08ddabece; raw_initialization_only; Train101 unlabeled; Validation44 development"

# Historical anchor reproduction runs before the small screening stage.
run_if_needed "L1" "${GPU0}"

# Stage two varies one factor at a time where practical.
run_pair "L2" "L3" "${GPU0}" "${GPU1}"
run_pair "L3T" "L4" "${GPU0}" "${GPU1}"

best_group="$(choose_best_stage2)"
echo "best_stage2_group=${best_group}"
run_if_needed "L5" "${GPU0}" "${best_group}" & p5=$!
run_if_needed "L6" "${GPU1}" & p6=$!
s5=0; s6=0
wait "${p5}" || s5=$?
wait "${p6}" || s6=$?
if (( s5 != 0 || s6 != 0 )); then
    echo "stage-three pair failed: L5=${s5}, L6=${s6}" >&2
    exit 1
fi

run_in_env "${ROOT}/scripts/voxtell_whole_liver/summarize_adaptation.py" \
    --run-root "${RUN_ROOT}"
echo "adaptation scheduler complete=$(date --iso-8601=seconds)"
