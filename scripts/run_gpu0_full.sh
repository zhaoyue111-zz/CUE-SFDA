#!/usr/bin/env bash
# Scheduler entry: original VoxTell -> P3a@300 -> fresh N1 caches -> reconstructed C2 B0.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
RUN_ID=${1:?usage: run_gpu0_full.sh UNIQUE_RUN_ID}
[[ "$RUN_ID" != */* ]] || { echo "RUN_ID must be one path component" >&2; exit 2; }
RUN="$ROOT/outputs/cue-sfda-dwi-liver-cancer/$RUN_ID"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
umask 077
python scripts/prepare_reconstructed_configs.py --run-dir "$RUN"
LAB_DIR="$RUN/raw_views" python scripts/run_image_level_benchmark.py \
  --config configs/response_routing_liver_cancer_E.yaml --output-dir "$RUN/raw_views" \
  --devices 0 --inference-only --fresh-prompts
LAB_DIR="$RUN/raw_pixel_pe" python scripts/prepare_hierarchical_pe_cache.py \
  --config "$RUN/p3a.yaml" --probability-dir "$RUN/raw_views/probabilities" \
  --output-dir "$RUN/raw_pixel_pe"
if [[ ! -f "$RUN/raw_quality_8_2.csv" ]]; then
  python scripts/build_reconstructed_c2_route.py --raw --config "$RUN/p3a.yaml" \
    --views "$RUN/raw_views" --output "$RUN/raw_quality_8_2.csv"
fi
LAB_DIR="$RUN/p3a_300" python scripts/run_otsu_ema_self_training.py \
  --config "$RUN/p3a.yaml" --gt-path /data/hilab/datasets/WCH_MRI145/DWI/labels \
  --gpu-id 0 --prompt-cache "$RUN/raw_views/prompt_cache_fp16"
LAB_DIR="$RUN/p3a_views" python scripts/prepare_p3a_refreshed_views.py \
  --config "$RUN/b0.yaml" --checkpoint "$RUN/p3a_300/checkpoints/latest.pt" \
  --output "$RUN/p3a_views" --prompt-cache "$RUN/raw_views/prompt_cache_fp16" \
  --source-config "$RUN/raw_views/resolved_config.json" --gpu-id 0
LAB_DIR="$RUN/p3a_validation_views" python scripts/prepare_p3a_refreshed_views.py \
  --config "$RUN/b0.yaml" --checkpoint "$RUN/p3a_300/checkpoints/latest.pt" \
  --output "$RUN/p3a_validation_views" --prompt-cache "$RUN/raw_views/prompt_cache_fp16" \
  --source-config "$RUN/raw_views/resolved_config.json" --gpu-id 0 --validation-only
if [[ ! -f "$RUN/c2_quality_8_2.csv" ]]; then
  python scripts/build_reconstructed_c2_route.py --config "$RUN/b0.yaml" \
    --views "$RUN/p3a_views" --output "$RUN/c2_quality_8_2.csv"
fi
if [[ ! -f "$RUN/validation_quality_8_2.csv" ]]; then
  python scripts/build_reconstructed_c2_route.py --config "$RUN/b0.yaml" \
    --views "$RUN/p3a_validation_views" --output "$RUN/validation_quality_8_2.csv" \
    --validation --train-route "$RUN/c2_quality_8_2.csv"
fi
LAB_DIR="$RUN/n1_supervision" python scripts/prepare_reconstructed_supervision.py --config "$RUN/b0.yaml"
LAB_DIR="$RUN/n1_candidates" python scripts/prepare_p3a_refreshed_candidates.py \
  --config "$RUN/b0.yaml" --views "$RUN/p3a_views" \
  --source-mask-dir "$RUN/p3a_300/fixed_otsu_masks" --output "$RUN/n1_candidates"
python scripts/smoke_reconstructed_c2.py --config "$RUN/b0.yaml" --gpu-id 0 \
  --prompt-cache "$RUN/raw_views/prompt_cache_fp16" --report "$RUN/smoke_results.json"
LAB_DIR="$RUN/b0" python scripts/run_reconstructed_c2.py --config "$RUN/b0.yaml" --gpu-id 0 --end-iteration 420
python scripts/audit_reconstructed_c2_120.py --run-dir "$RUN"
LAB_DIR="$RUN/b0" python scripts/run_reconstructed_c2.py --config "$RUN/b0.yaml" --gpu-id 0
