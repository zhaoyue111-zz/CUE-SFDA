# Whole Liver DWI experiment bundle

All outputs are for WCH_MRI145 DWI, with unlabeled Train101 adaptation and Validation44 development/model selection. Whole Liver ground truth is `DWI/liver`, foreground value 1. Every model-based group initializes from the raw VoxTell checkpoint with SHA256 `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470`.

## Main result

The best adapted group is L2: prompt `complete liver`, stable-combo LoRA, Dice loss, LR 1e-5, best step 30 and latest step 60. Its independently replayed Validation44 mean foreground Dice is 0.7410731146. The requested 0.76 target was not reached.

Best checkpoint: `experiments/L2/attempt-001/checkpoints/best.ckpt`  
Latest resumable checkpoint: `experiments/L2/attempt-001/checkpoints/latest.ckpt`

## Files

- `report/final_whole_liver_report.md`: experiment analysis, prompt baselines, group metrics and failure cases.
- `report/final_whole_liver_report.json`: machine-readable headline results.
- `report/baseline_prompt_sweep.csv` and `.json`: all five raw prompt results.
- `report/adaptation_summary_final.csv` and `.json`: all seven adaptation groups, selected best points and recovered failures.
- `report/per_case_all_adaptation_groups.csv`: per-case Dice and metrics for every adaptation group.
- `report/per_case_best_vs_raw_prompt.csv`: case-level deltas for the best adapted group.
- `report/training_curves.png`: validation Dice, volume, loss, gradient, LR and patch-volume plots.
- `report/diagnostic_case_overlays.png`: native-space diagnostic overlays, GT in green and prediction in red.
- `report/checkpoint_verification.json`: loadability, step/provenance checks, replay checks and SHA256 for best/latest weights.
- `report/execution_failures.json`: recovered launcher/cache/report errors and preserved log paths.
- `report/cleanup_audit.json` plus each attempt's `cleanup.jsonl`: scoped cleanup record.
- `experiments/ZS_*`: fixed 44-case raw-prompt predictions and per-case metrics.
- `experiments/M1_prompt_majority/attempt-001`: fixed three-of-five prompt majority-vote predictions and metrics.
- `experiments/L1` through `L6`: independent LAB_DIRs, configs, curves, validation records, logs, predictions, and best/latest checkpoints.

## Provenance

The stable CUE-SFDA implementation was copied from Git commit `602f2a37908df57f294d883cefe31cd08ddabece`, which produced the Liver Cancer Validation44 Dice 0.4011095845. No Liver Cancer adapted checkpoint was used for Whole Liver. `scripts/voxtell_whole_liver/stable_source_manifest.json` lists the copied source files and hashes.

The historical Whole Liver Anchor checkpoint/cache had been removed by earlier retention cleanup. L1 is a fresh single-prompt anchor run using the approved current prompt set, so it is a matched re-run rather than a bit-for-bit replay of the old multi-prompt cached experiment. Earlier failed attempts and their logs are preserved and marked as recovered/superseded in the adaptation summary.
