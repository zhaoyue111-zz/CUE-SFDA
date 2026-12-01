#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

/home/ubuntu/anaconda3/envs/voxtell/bin/python \
  scripts/analyze_p3a_rdf_recovery.py \
  --config configs/otsu_p3a_pe.yaml \
  --probability-dir analysis/hierarchical_uncertainty/stage1_image_level/probabilities \
  --p3a-mask-dir analysis/p3a_multiview_recovery/fixed_p3a_masks \
  --reference-recovery-csv analysis/p3a_multiview_recovery/per_case_recovery.csv \
  --gt-dir /data/hilab/datasets/WCH_MRI145/DWI/labels \
  --output-dir analysis/p3a_rdf_recovery_gpu1
