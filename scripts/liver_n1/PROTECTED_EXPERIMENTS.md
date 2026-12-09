# Liver foreground protection experiments

The protected runs use separate output paths under `outputs/liver_n1_protected/`.
They keep the historic zero-shot cache, P3a masks and existing experiment outputs
read-only. Checkpoint selection and early stopping use a deterministic Train101
holdout stratified by the fixed High/Low routing file (12 High + 8 Low cases,
seed 42). Test44 is still reported, but does not select checkpoints.

P3a foreground weighting changes the class-normalized BCE inside the existing
Otsu reliable mask. The optional reliable-background phase reweights the strict
source-consensus background voxels inside that same BCE by `1 + weight`; it does
not add another BCE term. Source view masks are generated from the cached
Original, ten historical Image views, and four ordered Prompt views. The map
fingerprint also binds the P3a reliable-mask geometry and hashes both source
probability and P3a mask files, so changed caches cannot be silently reused.

Volume protection uses the differentiable soft-probability ratio within each
sliding-window training patch. Padding is excluded through the valid-ROI mask.
This is a patch-local approximation because overlapping windows are trained
separately; it is not an exact whole-ROI volume integral. Patches with fewer
than 64 P0 foreground voxels are skipped, including empty/low-quality source
predictions. Spatial penalties use physical-mm dilation and are skipped under
the same small/empty source-prediction gate.

## Generate maps and P3a configs

```bash
python scripts/liver_n1/prepare_protected_maps.py \
  --config outputs/liver_n1/best/stage1_best.yaml

python scripts/liver_n1/run_protected_stage1.py --phase foreground
```

To run the six fixed foreground BCE ablations on both GPUs:

```bash
python scripts/liver_n1/run_protected_stage1.py \
  --phase foreground --gpus 0,1 --execute
```

After that phase completes, rank only its runs by internal validation Dice and
write the selected config/checkpoint references:

```bash
python scripts/liver_n1/summarize_protected.py --select-phase foreground
```

After a phase has a selected `best.pt`, run the fixed-region diagnostic once for
that selected model. It performs offline Train101 inference with saved masks and
does not feed results back into training:

```bash
python scripts/liver_n1/regional_audit.py \
  --config outputs/liver_n1_protected/foreground/fg1/resolved_config.json \
  --checkpoint outputs/liver_n1_protected/foreground/fg1/checkpoints/best.pt \
  --source-masks outputs/liver_n1_protected/foreground/fg1/fixed_otsu_masks \
  --output outputs/liver_n1_protected/foreground/fg1/regional_audit \
  --gpu-id 0
```

After a phase has a selected `best.pt`, run the fixed-region diagnostic once for
that selected model. It performs offline Train101 inference with saved masks and
does not feed results back into training:

```bash
python scripts/liver_n1/regional_audit.py \
  --config outputs/liver_n1_protected/foreground/fg1/resolved_config.json \
  --checkpoint outputs/liver_n1_protected/foreground/fg1/checkpoints/best.pt \
  --source-masks outputs/liver_n1_protected/foreground/fg1/fixed_otsu_masks \
  --output outputs/liver_n1_protected/foreground/fg1/regional_audit \
  --gpu-id 0
```

Use `outputs/liver_n1_protected/best/stage1_best_config.yaml` as the `--base-config`
for the next fixed phase. For example:

```bash
python scripts/liver_n1/run_protected_stage1.py \
  --phase volume \
  --base-config outputs/liver_n1_protected/best/stage1_best_config.yaml \
  --execute --gpus 0,1
python scripts/liver_n1/summarize_protected.py --select-phase volume
```

Run the `background` phase after choosing the preceding config. Run `spatial`
only if offline diagnostics still show remote false positives or substantial
foreground expansion.

## Continue with Stage2 N1

Pass the selected Stage1 experiment directory (not a Test44-ranked checkpoint)
to the helper, then run the paired view-cache/candidate/training pipeline:

```bash
python scripts/liver_n1/prepare_protected_n1_configs.py \
  --stage1-experiment outputs/liver_n1_protected/foreground/fg1
bash scripts/liver_n1/run_protected_n1.sh \
  outputs/liver_n1_protected/foreground/fg1
```

Choose the Stage1 experiment from `outputs/liver_n1_protected/best/selection.json`.
The Stage2 script regenerates Train101 adapted views and N1 candidates from its
Student LoRA checkpoint, then runs FP-only, FN-only, both, half-weight FN and
three-vote FN agreement. Each Stage2 experiment starts from that same selected
P3a checkpoint and uses the same internal validation split.

Summarize all curves and plots with:

```bash
python scripts/liver_n1/summarize_protected.py
```

The report labels Test44 as exploratory; its Dice must not be represented as an
independent blinded estimate.
