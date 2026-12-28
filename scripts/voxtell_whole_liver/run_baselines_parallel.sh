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
if [[ ! -f "${CONFIG}" ]]; then
    echo "Configuration is missing: ${CONFIG}" >&2
    exit 2
fi
mkdir -p -- "${RUN_ROOT}/experiments" "${RUN_ROOT}/logs"
RUN_ROOT="$(realpath -m -- "${RUN_ROOT}")"
CONFIG="$(realpath -- "${CONFIG}")"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

for prompt in "liver" "whole liver" "entire liver" "complete liver" "hepatic organ"; do
    slug="${prompt// /_}"
    lab_dir="${RUN_ROOT}/experiments/ZS_${slug}/attempt-001"
    if [[ -e "${lab_dir}" || -L "${lab_dir}" ]]; then
        echo "Refusing to overwrite baseline LAB_DIR: ${lab_dir}" >&2
        exit 2
    fi
done

run_in_env() {
    if [[ "${USE_CONDA}" == "1" ]]; then
        conda run --no-capture-output -n "${CONDA_ENV}" "${PYTHON}" "$@"
    else
        "${PYTHON}" "$@"
    fi
}

launch_prompt() {
    local prompt="$1" physical_gpu="$2"
    local slug="${prompt// /_}"
    local lab_dir="${RUN_ROOT}/experiments/ZS_${slug}/attempt-001"
    local log_path="${RUN_ROOT}/logs/ZS_${slug}_${RUN_STAMP}.log"
    if [[ -e "${lab_dir}" || -L "${lab_dir}" ]]; then
        echo "Refusing to overwrite baseline LAB_DIR: ${lab_dir}" >&2
        return 2
    fi
    CUDA_VISIBLE_DEVICES="${physical_gpu}" run_in_env \
        "${ROOT}/scripts/voxtell_whole_liver/baseline_inference.py" \
        --config "${CONFIG}" --lab-dir "${lab_dir}" --prompt "${prompt}" \
        --visible-gpu 0 --physical-gpu "${physical_gpu}" >"${log_path}" 2>&1 &
    LAST_PID=$!
    echo "queued prompt=${prompt}; gpu=${physical_gpu}; lab_dir=${lab_dir}; pid=${LAST_PID}"
}

wait_pair() {
    local first="$1" second="$2" status_first=0 status_second=0
    wait "${first}" || status_first=$?
    wait "${second}" || status_second=$?
    if (( status_first != 0 || status_second != 0 )); then
        echo "baseline wave failed: first=${status_first}, second=${status_second}" >&2
        return 1
    fi
}

exec > >(tee -a "${RUN_ROOT}/logs/baseline_scheduler.log") 2>&1
echo "baseline scheduler start=$(date --iso-8601=seconds)"
echo "run_root=${RUN_ROOT}; prompts=liver|whole liver|entire liver|complete liver|hepatic organ"

launch_prompt "liver" "${GPU0}"; p0="${LAST_PID}"
launch_prompt "whole liver" "${GPU1}"; p1="${LAST_PID}"
wait_pair "${p0}" "${p1}"

launch_prompt "entire liver" "${GPU0}"; p0="${LAST_PID}"
launch_prompt "complete liver" "${GPU1}"; p1="${LAST_PID}"
wait_pair "${p0}" "${p1}"

launch_prompt "hepatic organ" "${GPU0}"; p0="${LAST_PID}"
wait "${p0}"

run_in_env "${ROOT}/scripts/voxtell_whole_liver/summarize_baselines.py" --run-root "${RUN_ROOT}"
echo "baseline scheduler complete=$(date --iso-8601=seconds)"
