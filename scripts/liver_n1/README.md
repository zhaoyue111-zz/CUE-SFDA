# Liver P3a + N1 search

This package ports the existing P3a and N1 mechanisms to the full Liver mask with the fixed `liver` evaluation prompt. It keeps the fixed WCH-MRI145 Train101/Test44 split, 192³ tiles, 0.5 sliding-window step, threshold 0.5 and seed 42. The Liver labels are read from `/data/hilab/datasets/WCH_MRI145/DWI/liver` with evaluation label value 1. A local read-only sample check found only 0/1 values; the runner verifies all 145 image/label files before it does any work.

No cancer-specific probabilities, masks, candidate caches, or adapted checkpoints are read. The source cache uses the raw VoxTell checkpoint and prompt order `liver`, `whole liver`, `hepatic organ`, `liver organ`. P0 uncertainty views are source-only. Stage1 candidate/reliability masks are fixed from these P0 caches. Stage2 regenerates the 10 image and 4 prompt views with the selected Stage1 LoRA checkpoint and builds the historical N1 directional consensus only inside P0 U0. The GT audit is a separate offline report after candidate construction.

High/Low is evaluation-only: the runner computes P0 confidence from the two group entropies, excludes empty source predictions from High, and assigns 59 High plus 42 Low Train cases. Training still samples uniformly from Train101.

## Search spaces

### Stage1-A (13 trials)

Reference plus single-factor checks for LR `{1e-5, 5e-6, 1e-6}`, Balanced BCE `{true,false}`, linear LoRA targets `{text_projection + final_mask_projection, text_projection only, final_mask_projection only}`, BCE weight `{0.5,1,2}`, Dice weight `{0.5,1,2}`, and a few small combinations. All trials start from raw VoxTell. The decoder QKV LoRA remains the existing fixed module; `lora_linear_targets` selects the two additional projection families. Rank is 8 in Stage1-A.

### Stage1-B (up to 8 trials)

The top two Stage1-A configurations each seed three EMA checks (decay 0.999, interval 50, interval 200) and one alternate rank check. LoRA scaling is preserved as `alpha/rank=2` (`rank 8 -> alpha 16`, `rank 4 -> alpha 8`). Duplicate parameter dictionaries are discarded. Every trial is capped at 1000 iterations, evaluates iteration 0 and every 30 iterations, and stops after five evaluations without Test44 mean Dice improvement (`min_delta=0`). Best and last checkpoints are retained.

### Stage2 (14 trials)

All trials start from the same selected Stage1 best checkpoint at global iteration K. The set contains an original-N1 reference, 2 LR checks, 3 `low_loss_weight` checks, 2 FN direction weights, 2 FP direction weights, 1 EMA decay check, and 3 small combinations. Default `low_loss_weight=FN=FP=1` reproduces the existing separately normalized, equal mean over active FN/FP directions. The Stage2 cap is 1000 new iterations, evaluation starts at K and repeats every 30 updates, with independent patience 5 and `min_delta=0`.

Test44 Dice is explicitly a hyperparameter/model selection metric. It is not described as a blind test estimate. If no adapted checkpoint exceeds the iteration-0 source baseline, iteration 0 remains eligible and can be selected.

## Commands

Dry-run the plan and print Stage1-A commands without launching any model work:

```bash
bash scripts/liver_n1/run_search.sh --mode full --gpus 0 1 --dry-run
```

Run the full pipeline manually (this performs baseline inference, caches, training, candidate audit and summaries):

```bash
bash scripts/liver_n1/run_search.sh --mode full --gpus 0 1 --resume
```

Run only Stage1:

```bash
bash scripts/liver_n1/run_search.sh --mode stage1 --gpus 0 1 --resume
```

Continue with Stage2 using the selected checkpoint/config from Stage1:

```bash
bash scripts/liver_n1/run_search.sh --mode stage2 --gpus 0 1 --resume \
  --stage1-checkpoint outputs/liver_n1/best/stage1_best.pt \
  --stage1-config outputs/liver_n1/best/stage1_best.yaml
```

Limit a development schedule before launching it:

```bash
bash scripts/liver_n1/run_search.sh --mode stage1 --gpus 0 1 --max-experiments 2 --dry-run
```

Resume individual experiments with the same command/config/output. The scheduler allows one child process per listed GPU and records logs plus JSON state under `outputs/liver_n1/logs`. It does not mark failed experiments complete. The cache and model-selection contracts are immutable and reject mismatched checkpoint/config fingerprints.

## Outputs

- Configs: `configs/liver_n1/` and generated per-trial files under `configs/liver_n1/generated/`.
- Scripts: `scripts/liver_n1/`.
- P0 and refreshed caches: `analysis/liver_n1/`.
- Curves/checkpoints/logs/selection: `outputs/liver_n1/`.
- `REPORT.md`, all-iteration curves, stage rankings, final group comparison and candidate quality audit are written by `summarize.py` after the search.

Existing Liver expansion controls used `whole liver`, rank 8 / alpha 16, both text and final-mask projection LoRA targets, LR `1e-5`, BCE/Dice weights 1, Balanced BCE, 2,000 iterations, validation every 50, patience 10, and high/low routing 59/42; CSS plus Dynamic-hard was used. Those runs showed early Dice decline, lower precision, higher recall and foreground expansion, motivating this bounded P3a/N1 search. Their CSS objective and checkpoints are not reused.
