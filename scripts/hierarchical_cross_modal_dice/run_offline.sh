#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
MODE="${1:-all}"
shift || true
CASES="${LIMIT_CASES:-}"
DEVICES="${GPU_DEVICES:-0 1}"
KERNELS="${KERNEL_SIZES:-3 5 7}"
BUDGET_MINUTES="${BUDGET_MINUTES:-60}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-1}"
START="$(date +%s)"
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

while (($#)); do
  case "$1" in
    --cases) CASES="$2"; shift 2 ;;
    --devices) DEVICES="${2//,/ }"; shift 2 ;;
    --kernels) KERNELS="${2//,/ }"; shift 2 ;;
    --budget-minutes) BUDGET_MINUTES="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --no-resume) RESUME=0; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case_arg=(); [[ -n "$CASES" ]] && case_arg=(--limit-cases "$CASES")
resume_arg=(); [[ "$RESUME" == 1 ]] && resume_arg=(--resume)
devices=(); for device in $DEVICES; do devices+=("$device"); done
if ((${#devices[@]} == 0)); then echo "At least one GPU is required" >&2; exit 2; fi

run_step() {
  local label="$1"; shift
  local elapsed=$(( $(date +%s) - START )); local budget=$(( BUDGET_MINUTES * 60 ))
  if ((elapsed >= budget)); then echo "Budget reached before $label; resume with: $0 $MODE --budget-minutes $BUDGET_MINUTES"; exit 0; fi
  printf '[%s] ' "$label"; printf '%q ' "$@"; printf '\n'
  if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi
}

pointwise_cmd=(python scripts/hierarchical_cross_modal_dice/run_pointwise.py --devices "${devices[@]}" "${case_arg[@]}" "${resume_arg[@]}")

case "$MODE" in
  theory-only)
    run_step theory python scripts/hierarchical_cross_modal_dice/run_theory.py
    ;;
  pointwise-only)
    run_step pointwise "${pointwise_cmd[@]}"
    run_step summarize python scripts/hierarchical_cross_modal_dice/summarize_results.py
    ;;
  local-only)
    for kernel in $KERNELS; do
      run_step "local-${kernel}" python scripts/hierarchical_cross_modal_dice/run_pointwise.py --devices "${devices[@]}" --kernel-size "$kernel" --out "analysis/hierarchical_cross_modal_dice/local_sum/k${kernel}" "${case_arg[@]}" "${resume_arg[@]}"
    done
    run_step local-summaries python scripts/hierarchical_cross_modal_dice/summarize_local.py
    ;;
  fusion-only)
    run_step fusion-summary python scripts/hierarchical_cross_modal_dice/summarize_results.py
    ;;
  visualization-only)
    run_step visualizations python scripts/hierarchical_cross_modal_dice/visualize_cases.py
    ;;
  region-audit-only)
    run_step reliability-coverage python scripts/hierarchical_cross_modal_dice/reliability_coverage.py --gpu-id "${devices[0]}" "${case_arg[@]}"
    run_step region-summaries python scripts/hierarchical_cross_modal_dice/summarize_results.py
    ;;
  all)
    run_step theory python scripts/hierarchical_cross_modal_dice/run_theory.py
    run_step pointwise "${pointwise_cmd[@]}"
    for kernel in $KERNELS; do
      run_step "local-${kernel}" python scripts/hierarchical_cross_modal_dice/run_pointwise.py --devices "${devices[@]}" --kernel-size "$kernel" --out "analysis/hierarchical_cross_modal_dice/local_sum/k${kernel}" "${case_arg[@]}" "${resume_arg[@]}"
    done
    run_step summarize python scripts/hierarchical_cross_modal_dice/summarize_results.py
    run_step local-summaries python scripts/hierarchical_cross_modal_dice/summarize_local.py
    run_step reliability-coverage python scripts/hierarchical_cross_modal_dice/reliability_coverage.py --gpu-id "${devices[0]}" "${case_arg[@]}"
    run_step visualizations python scripts/hierarchical_cross_modal_dice/visualize_cases.py
    ;;
  *) echo "Usage: $0 {all|theory-only|pointwise-only|local-only|fusion-only|visualization-only|region-audit-only} [--cases N] [--devices 0,1] [--kernels 3,5,7] [--budget-minutes N] [--dry-run] [--no-resume]" >&2; exit 2 ;;
esac
