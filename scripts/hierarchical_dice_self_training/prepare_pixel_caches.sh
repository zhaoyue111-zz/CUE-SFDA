#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CACHE=analysis/hierarchical_uncertainty/stage1_image_level/probabilities
OUT=analysis/hierarchical_dice_self_training/pixel_caches
python scripts/hierarchical_cross_modal_dice/prepare_training_cache.py --metric pe --pe-image-weight 0.5 --pe-prompt-weight 0.5 --lambda-image 0.2 --lambda-prompt 0.8 --lambda-cross 0 --cache "$CACHE" --out "$OUT/pe_equal" --gpu-id "${GPU_ID:-0}" --resume
python scripts/hierarchical_cross_modal_dice/prepare_training_cache.py --metric pe --pe-image-weight 0.2 --pe-prompt-weight 0.8 --lambda-image 0.2 --lambda-prompt 0.8 --lambda-cross 0 --cache "$CACHE" --out "$OUT/pe_82" --gpu-id "${GPU_ID:-0}" --resume
KERNELS="${LOCAL_KERNELS:-3,5}"
python scripts/hierarchical_cross_modal_dice/prepare_training_cache.py --metric local_classaware_dice --kernel-size "$KERNELS" --lambda-image 0.2 --lambda-prompt 0.8 --lambda-cross 0 --cache "$CACHE" --out "$OUT/local_selected" --gpu-id "${GPU_ID:-0}" --resume
