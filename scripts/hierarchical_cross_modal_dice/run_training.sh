#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
MODE="${1:-dry-run}"
EXP="${2:-T1}"
GPU="${GPU_ID:-0}"

case "$EXP" in
  T0) METRIC=pe; K=1; LI=.5; LT=.5; LC=0; CACHE=analysis/hierarchical_cross_modal_dice/training_cache/T0_pe ;;
  T1) METRIC=pointwise_classaware_dice; K=1; LI=.2; LT=.6; LC=.2; CACHE=analysis/hierarchical_cross_modal_dice/training_cache/T1_pointwise_classaware ;;
  T2) METRIC=local_symmetric_dice; K=3; LI=0; LT=1; LC=0; CACHE=analysis/hierarchical_cross_modal_dice/training_cache/T2_local3_symmetric ;;
  T3) METRIC=pointwise_classaware_dice; K=1; LI=.2; LT=.4; LC=.4; CACHE=analysis/hierarchical_cross_modal_dice/training_cache/T3_cross_classaware ;;
  T4) echo "T4 is an optional future image-level-routing ablation and is intentionally disabled." >&2; exit 2 ;;
  *) echo "Unknown experiment: $EXP" >&2; exit 2 ;;
esac
CACHE_CMD=(python scripts/hierarchical_cross_modal_dice/prepare_training_cache.py --metric "$METRIC" --kernel-size "$K" --lambda-image "$LI" --lambda-prompt "$LT" --lambda-cross "$LC" --out "$CACHE" --gpu-id "$GPU" --resume)
STAGE1_CMD=(python scripts/run_otsu_ema_self_training.py --config "configs/hierarchical_cross_modal_dice/generated/${EXP}_stage1.yaml" --gt-path /data/hilab/datasets/WCH_MRI145/DWI/labels --gpu-id "$GPU")
BEST="outputs/hierarchical_cross_modal_dice/${EXP}/stage1/checkpoints/best.pt"
VIEWS="analysis/hierarchical_cross_modal_dice/${EXP}/refreshed_views"
CANDIDATES="analysis/hierarchical_cross_modal_dice/${EXP}/refreshed_candidates"
VIEWS_CMD=(python scripts/prepare_p3a_refreshed_views.py --config "configs/hierarchical_cross_modal_dice/generated/${EXP}_stage2.yaml" --checkpoint "$BEST" --output "$VIEWS" --expected-iteration '<iteration_from_best.pt>' --gpu-id "$GPU")
CANDIDATES_CMD=(python scripts/prepare_p3a_refreshed_candidates.py --config "configs/hierarchical_cross_modal_dice/generated/${EXP}_stage2.yaml" --views "$VIEWS" --source-mask-dir "outputs/hierarchical_cross_modal_dice/${EXP}/stage1/fixed_otsu_masks" --output "$CANDIDATES")
STAGE2_CMD=(python scripts/run_p3a_refreshed_supervision.py --config "configs/hierarchical_cross_modal_dice/generated/${EXP}_stage2.yaml" --method N1 --checkpoint "$BEST" --gpu-id "$GPU")
if [[ "$MODE" == "dry-run" ]]; then
  printf 'CACHE '; printf '%q ' "${CACHE_CMD[@]}"; printf '\n'
  printf 'STAGE1 '; printf '%q ' "${STAGE1_CMD[@]}"; printf '\n'
  printf 'VIEWS '; printf '%q ' "${VIEWS_CMD[@]}"; printf '\n'
  printf 'CANDIDATES '; printf '%q ' "${CANDIDATES_CMD[@]}"; printf '\n'
  printf 'STAGE2 '; printf '%q ' "${STAGE2_CMD[@]}"; printf '\n'
  echo "After Stage1, replace <iteration_from_best.pt> with the iteration stored in best.pt; Stage2 derives its global start from that checkpoint."
  exit 0
fi
if [[ "$MODE" == "prepare-cache" ]]; then exec "${CACHE_CMD[@]}"; fi
echo "Formal training is intentionally not auto-launched. The printed sequence is the reviewed, resumable manual execution recipe." >&2
exit 2
