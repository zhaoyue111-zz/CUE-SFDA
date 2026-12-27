# DWI P dual-LoRA runs

The two jobs use the same frozen raw supervision and P pair cache. Their writable state is isolated under:

- `outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001`
- `outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Isolate/attempt-001`

Each job uses one GPU and the existing `train_group.py` latest checkpoint for resume. The trainer verifies step-zero Validation44 prediction hashes against historical DWI_P before its first optimizer update.

## Start both jobs on physical GPUs 0 and 1

```bash
bash scripts/voxtell_dual/run_dwi_dual_lora_parallel.sh
```

Logs are written to `outputs/voxtell_dwi_dual_lora_20261227/logs/DWI_P_Split.log` and `DWI_P_Isolate.log`. To map different physical GPUs:

```bash
GPU_SPLIT=1 GPU_ISOLATE=0 bash scripts/voxtell_dual/run_dwi_dual_lora_parallel.sh
```

## Resume one group

The command reloads `latest.ckpt` in that group’s LAB_DIR and verifies config, asset, RNG, optimizer, scheduler, scaler, EMA, paired-sample rotation, and best-checkpoint state.

```bash
bash scripts/voxtell_dual/resume_dwi_dual_lora.sh DWI_P_Split 0
bash scripts/voxtell_dual/resume_dwi_dual_lora.sh DWI_P_Isolate 1
```

## Independently reload each best model and summarize

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/evaluate_group_best.py \
  --config configs/voxtell_dual/dwi_dual_lora.yaml \
  --lab-dir outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001 --gpu 0
CUDA_VISIBLE_DEVICES=1 python scripts/voxtell_dual/evaluate_group_best.py \
  --config configs/voxtell_dual/dwi_dual_lora.yaml \
  --lab-dir outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Isolate/attempt-001 --gpu 0
python scripts/voxtell_dual/report_dwi_dual_lora.py \
  --config configs/voxtell_dual/dwi_dual_lora.yaml
```

The summary is written to `outputs/voxtell_dwi_dual_lora_20261227/report/dwi_dual_lora_results.json` and includes best-checkpoint subgroup Dice, TP/FP/FN, initial-empty hits, curves, and Base/Recovery gradient norms and actual parameter update sizes.

## Formal training-entry preflight

Before launching the full runs, the one-window preflight can exercise both groups through `LocalDiceExperiment.train_iteration` with the real four-prompt N1 objective, frozen multi-view caches, and one cached P pair. It also round-trips the trainer checkpoint and checks dual-LoRA, EMA, optimizer, and sampler state.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/dual_lora_training_entry_smoke.py \
  --config configs/voxtell_dual/dwi_dual_lora.yaml --gpu 0
```

The preflight result is written to `outputs/voxtell_dwi_dual_lora_20261227/preflight/dual_lora_training_entry_smoke.json`.
