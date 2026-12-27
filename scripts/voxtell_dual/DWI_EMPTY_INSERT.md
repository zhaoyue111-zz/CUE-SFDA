# DWI empty prediction Insert/Swap workflow

This round adds `DWI_Split_Insert` and `DWI_Split_Swap` under the isolated run root
`outputs/voxtell_dwi_empty_insert_20261227`. Each group writes to its own
`experiments/<group>/attempt-001` LAB_DIR. The old P pair cache and completed
Split/Isolate run are read-only inputs.

## Scheduler commands

Build the label-free Train101 supplement and run its CPU preflight:

```bash
bash scripts/voxtell_dual/prepare_dwi_empty_insert.sh
```

The asset builder uses the frozen raw model to score candidates. Run this command
through the experiment scheduler. It refuses to start a training run if the
supplement has no legal pair or the placebo filter is ambiguous.

Run the real-model entry smoke by itself if needed:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/dual_lora_training_entry_smoke.py \
  --config configs/voxtell_dual/dwi_empty_insert.yaml --gpu 0 \
  --groups DWI_P_Split DWI_Split_Insert DWI_Split_Swap
```

It first replays Split with the new auxiliary disabled, then covers the 192³
four-prompt main path over two windows and fixed P auxiliary
backward, one legal Insert/Swap pair, nonempty-case skip, branch gradients, and
latest checkpoint/RNG/pair-rotation restore. It writes only a smoke JSON under
the new run root.

Launch both groups on the assigned GPUs; the script runs preflight and smoke,
verifies or creates the old Split/Isolate independent best reloads, then starts
the two independent LAB_DIRs and performs best reload and reporting:

```bash
bash scripts/voxtell_dual/run_dwi_empty_insert_parallel.sh
```

Resume one group on a selected physical GPU:

```bash
bash scripts/voxtell_dual/resume_dwi_empty_insert.sh DWI_Split_Insert 0
bash scripts/voxtell_dual/resume_dwi_empty_insert.sh DWI_Split_Swap 1
```

Independently reload one completed best checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/evaluate_group_best.py \
  --config configs/voxtell_dual/dwi_empty_insert.yaml \
  --lab-dir outputs/voxtell_dwi_empty_insert_20261227/experiments/DWI_Split_Insert/attempt-001 --gpu 0
```

Run fixed P-best-volume Top-K analysis and produce JSON plus Markdown reports:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/voxtell_dual/dwi_topk_analysis.py \
  --config configs/voxtell_dual/dwi_empty_insert.yaml --gpu 0
python scripts/voxtell_dual/report_dwi_empty_insert.py \
  --config configs/voxtell_dual/dwi_empty_insert.yaml
```

## Artifacts

- Supplement and build diagnostics: `outputs/voxtell_dwi_empty_insert_20261227/assets/hcc/empty_insert_pairs/`
- Preflight and smoke records: `outputs/voxtell_dwi_empty_insert_20261227/preflight/`
- Per-group logs/checkpoints/metrics: `outputs/voxtell_dwi_empty_insert_20261227/experiments/<group>/attempt-001/`
- Fixed-volume Top-K and component FP analysis: `outputs/voxtell_dwi_empty_insert_20261227/report/p_best_volume_topk.json`
- Final report: `outputs/voxtell_dwi_empty_insert_20261227/report/dwi_empty_insert_results.json` and `.md`

## Checks completed in the code-edit session

- CPU unit checks cover A/B exchange symmetry, unchanged pixels outside edit
  footprints, the differentiable weak/control loss and common-shift-invariant
  difference term, no-pair skip, non-route-case skip, and cache identity/hash
  rejection.
- Python syntax compilation passed for the modified trainer, assets, preflight,
  smoke, evaluation/report, and LoRA route modules.
- No frozen-model asset build, CUDA smoke, independent model evaluation, or
  training was started in that session. The prepared commands above are for the
  scheduler to run.
