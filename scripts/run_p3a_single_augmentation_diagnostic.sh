#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="analysis/p3a_single_augmentation_20261201"
OLD_CACHE="analysis/hierarchical_uncertainty/stage1_image_level/probabilities"
GT_DIR="/data/hilab/datasets/WCH_MRI145/DWI/labels"
PYTHON="/home/ubuntu/anaconda3/envs/voxtell/bin/python"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUT"
PREDICTION_COUNT="$(find "$OUT/benchmark/probabilities" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l)"
if [[ "$PREDICTION_COUNT" -lt 101 ]]; then
  "$PYTHON" scripts/run_image_level_benchmark.py \
    --config configs/p3a_single_augmentation_diagnostic.yaml \
    --output-dir "$OUT/benchmark" \
    --gt-dir "$GT_DIR" \
    --reference-dir /home/ubuntu/zy/pythoncode/sfda/CUE-SFDA \
    --devices 0 1 \
    --reuse-cache-dir "$OLD_CACHE" \
    --recompute-image-views \
    --inference-only
fi

"$PYTHON" scripts/prepare_hierarchical_pe_cache.py \
  --config configs/otsu_p3a_pe.yaml \
  --probability-dir "$OUT/benchmark/probabilities" \
  --output-dir "$OUT/pixel_pe"

"$PYTHON" scripts/analyze_p3a_multiview_recovery.py \
  --config configs/otsu_p3a_pe.yaml \
  --benchmark-root "$OUT/benchmark" \
  --gt-dir "$GT_DIR" \
  --pixel-pe-cache-dir "$OUT/pixel_pe" \
  --historical-cache-dir "$OLD_CACHE" \
  --output-dir "$OUT/multiview_recovery"

if [[ ! -f "$OUT/rdf_recovery/consistency_audit.json" ]]; then
  # RDF is intentionally executed once and runs offline on CPU.
  "$PYTHON" scripts/analyze_p3a_rdf_recovery.py \
    --config configs/otsu_p3a_pe.yaml \
    --probability-dir "$OUT/benchmark/probabilities" \
    --p3a-mask-dir "$OUT/multiview_recovery/fixed_p3a_masks" \
    --gt-dir "$GT_DIR" \
    --output-dir "$OUT/rdf_recovery" \
    --reference-recovery-csv "$OUT/multiview_recovery/per_case_recovery.csv"
else
  "$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["match"]' \
    "$OUT/rdf_recovery/consistency_audit.json"
fi

"$PYTHON" scripts/compare_p3a_augmentation_diagnostics.py \
  --new-root "$OUT" \
  --old-multiview analysis/p3a_multiview_recovery \
  --old-rdf analysis/p3a_rdf_recovery_gpu0
