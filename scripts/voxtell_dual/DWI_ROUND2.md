# DWI recovery round two

Config: `configs/voxtell_dual/dwi_recovery_round2.yaml`.

The CPU preflight passed with Train101/Validation44, the original 23 cases, 24 regions and 90 effective region/prompt pairs. It verified the read-only raw cache and pair manifest hashes, J/R/P step-zero identity and the first 300 case/partner draws. Free disk at preflight was 189,247,938,560 bytes. No training or independent evaluation was started for this round.

The provenance directory contains the copied config, source snapshot, baseline-relative code diff and their SHA-256 manifest. The first round remains the read-only input.

## Preflight and archive

```bash
python scripts/voxtell_dual/dwi_round2_preflight.py \
  --config configs/voxtell_dual/dwi_recovery_round2.yaml
python scripts/voxtell_dual/archive_dwi_round2.py \
  --config configs/voxtell_dual/dwi_recovery_round2.yaml
```

## Two-GPU launch and resume

The scheduler builds and validates the Near supplement first, then assigns DWI_Anchor to physical GPU 0 and DWI_Near to physical GPU 1. It trains both groups, checks step-zero equality, independently reloads each best checkpoint, runs the P-best-volume Top-K analysis, and writes the round-two report. If all Near selections remain at their original strengths, the scheduler skips DWI_Near training.

```bash
VOXTELL_PYTHON=/home/ubuntu/anaconda3/envs/voxtell/bin/python \
python scripts/voxtell_dual/run_suite.py \
  --config configs/voxtell_dual/dwi_recovery_round2.yaml \
  --protocol dwi_round2 --gpu0 0 --gpu1 1
```

Run the same command after interruption. The scheduler reuses the verified Near cache and completed jobs; each group resumes from its own `latest.ckpt` in its own `LAB_DIR`.

## Independent review commands

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/evaluate_group_best.py \
  --config configs/voxtell_dual/dwi_recovery_round2.yaml \
  --lab-dir outputs/voxtell_dwi_recovery_round2_20261227/experiments/DWI_Anchor/attempt-001 \
  --gpu 0
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/evaluate_group_best.py \
  --config configs/voxtell_dual/dwi_recovery_round2.yaml \
  --lab-dir outputs/voxtell_dwi_recovery_round2_20261227/experiments/DWI_Near/attempt-001 \
  --gpu 0
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/dwi_topk_analysis.py \
  --config configs/voxtell_dual/dwi_recovery_round2.yaml --gpu 0
python scripts/voxtell_dual/report_dwi_round2.py \
  --config configs/voxtell_dual/dwi_recovery_round2.yaml
```

The scheduler runs those review phases itself. They can also be rerun individually after the corresponding training phase has completed.
