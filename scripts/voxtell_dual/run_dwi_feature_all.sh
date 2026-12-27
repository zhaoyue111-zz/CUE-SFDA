#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-${ROOT}/configs/voxtell_dual/dwi_feature.yaml}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/voxtell_dwi_feature_20261228}"
CONDA_ENV="${CONDA_ENV:-voxtell}"
USE_CONDA="${USE_CONDA:-1}"
GPU_FEATURE="${GPU_FEATURE:-0}"
GPU_CONFLICT="${GPU_CONFLICT:-1}"
EVAL_GPU="${EVAL_GPU:-${GPU_FEATURE}}"

usage() {
    cat <<'EOF'
Run the complete DWI local-feature workflow from fresh group LAB_DIRs:
  feature cache -> Validation44 diagnostics -> two GPU training groups -> best reload/evaluation/report

Environment overrides:
  CONFIG, RUN_ROOT, CONDA_ENV, USE_CONDA (1 or 0), GPU_FEATURE, GPU_CONFLICT, EVAL_GPU
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if [[ $# -ne 0 ]]; then
    usage >&2
    exit 2
fi
if [[ "${USE_CONDA}" != "0" && "${USE_CONDA}" != "1" ]]; then
    echo "USE_CONDA must be 0 or 1" >&2
    exit 2
fi
if [[ "${CONFIG}" != /* ]]; then
    CONFIG="${ROOT}/${CONFIG}"
fi
if [[ "${RUN_ROOT}" != /* ]]; then
    RUN_ROOT="${ROOT}/${RUN_ROOT}"
fi
if [[ ! -f "${CONFIG}" ]]; then
    echo "config file not found: ${CONFIG}" >&2
    exit 2
fi
if [[ "${GPU_FEATURE}" == "${GPU_CONFLICT}" ]]; then
    echo "GPU_FEATURE and GPU_CONFLICT must name different physical GPUs" >&2
    exit 2
fi

run_in_env() {
    if [[ "${USE_CONDA}" == "1" ]]; then
        conda run --no-capture-output -n "${CONDA_ENV}" "$@"
    else
        "$@"
    fi
}

configured_run_root="$(run_in_env python -c 'import pathlib, sys, yaml; root = pathlib.Path(sys.argv[1]); config = yaml.safe_load(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")); value = pathlib.Path(config["experiment"]["run_root"]).expanduser(); print(value if value.is_absolute() else (root / value).resolve())' "${ROOT}" "${CONFIG}")"
if [[ "$(realpath -m -- "${RUN_ROOT}")" != "$(realpath -m -- "${configured_run_root}")" ]]; then
    echo "RUN_ROOT must match experiment.run_root from CONFIG: ${configured_run_root}" >&2
    echo "Use a config with the intended experiment.run_root for an isolated fresh run." >&2
    exit 2
fi
RUN_ROOT="$(realpath -m -- "${RUN_ROOT}")"

for group in DWI_Split_Feature DWI_Split_Feature_Conflict; do
    lab_dir="${RUN_ROOT}/experiments/${group}/attempt-001"
    if [[ -e "${lab_dir}" || -L "${lab_dir}" ]]; then
        echo "refusing to overwrite or resume existing LAB_DIR: ${lab_dir}" >&2
        echo "Choose a fresh RUN_ROOT for a from-scratch run. Use the resume script for an interrupted group." >&2
        exit 2
    fi
done

mkdir -p -- "${RUN_ROOT}/logs"
log_path="${RUN_ROOT}/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log_path}") 2>&1
CURRENT_STAGE="initialization"
trap 'status=$?; if (( status != 0 )); then echo "workflow failed: stage=${CURRENT_STAGE} exit=${status}"; fi' EXIT
export CONFIG RUN_ROOT GPU_FEATURE GPU_CONFLICT EVAL_GPU

echo "workflow start: $(date --iso-8601=seconds)"
echo "config=${CONFIG}"
echo "run_root=${RUN_ROOT}"
echo "feature_gpu=${GPU_FEATURE}; conflict_gpu=${GPU_CONFLICT}; evaluation_gpu=${EVAL_GPU}"
echo "workflow_log=${log_path}"

CURRENT_STAGE="feature cache build"
echo "[1/4] Build Train-only feature cache"
run_in_env python "${ROOT}/scripts/voxtell_dual/dwi_feature_assets.py" \
    --config "${CONFIG}" --gpu "${GPU_FEATURE}"

CURRENT_STAGE="Validation44 diagnostics"
echo "[2/4] Run frozen Validation44 diagnostics"
run_in_env python "${ROOT}/scripts/voxtell_dual/dwi_feature_diagnostics.py" \
    --config "${CONFIG}" --gpu "${GPU_FEATURE}"

CURRENT_STAGE="parallel feature-group training"
echo "[3/4] Train both groups in parallel and wait for both exit codes"
run_in_env bash "${ROOT}/scripts/voxtell_dual/run_dwi_feature_parallel.sh"

CURRENT_STAGE="best-checkpoint re-evaluation and report"
echo "[4/4] Independently reload both best checkpoints and write final report"
run_in_env bash "${ROOT}/scripts/voxtell_dual/evaluate_dwi_feature_best.sh"

echo "workflow complete: $(date --iso-8601=seconds)"
echo "report_dir=${RUN_ROOT}/report"
