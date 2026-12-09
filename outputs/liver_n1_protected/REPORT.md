# Liver foreground protection experiments

Checkpoint selection uses the fixed Train101 internal High/Low-stratified validation split. Test44 is reported for diagnosis only and is not used for selection or early stopping.

Patch-local volume regularization is an approximation: each overlapping training patch computes its own Student/P0 soft-volume ratio; no whole-ROI volume guarantee is claimed.

## Protected P3a experiments

Completed metric runs: 26
Selection phase: all

Best internal-validation result:

```json
{
  "phase": "spatial",
  "experiment": "spatial_r10mm",
  "experiment_dir": "/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/liver_n1_protected/spatial/spatial_r10mm",
  "best_iteration_by_validation": 120,
  "validation_dice": 0.710551896909846,
  "validation_precision": 0.7408838326331639,
  "validation_recall": 0.7403782317625046,
  "validation_hd95": 38.62662370509936,
  "validation_asd": 9.335695887896923,
  "train_dice": 0.7569321684572997,
  "test_dice_at_validation_iteration": 0.7222750897005065,
  "all_dice": 0.7464155376621348,
  "predicted_volume_mm3": 1506813.7332633862,
  "final_iteration": 270,
  "successful_optimizer_steps": 263,
  "early_stop_reason": "validation_dice_patience",
  "selection_set": "Train101 internal validation"
}
```

## N1 Stage2 runs

| Variant | Best validation iter / Dice | Test Dice at best node* | Final iter | Final validation Dice | Final Test Dice* | Final All Dice | Successful steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| both | 120 / 0.710552 | 0.722275 | 270 | 0.588808 | 0.583553 | 0.608682 | 261 |
| fn_only | 120 / 0.710552 | 0.722275 | 270 | 0.403717 | 0.389322 | 0.403969 | 261 |
| fn_weight_0_5 | 120 / 0.710552 | 0.722275 | 270 | 0.634215 | 0.629929 | 0.657676 | 260 |
| fp_only | 120 / 0.710552 | 0.722275 | 270 | 0.641661 | 0.669409 | 0.684144 | 262 |
| strict_fn_agreement | 120 / 0.710552 | 0.722275 | 270 | 0.606057 | 0.595049 | 0.622930 | 261 |

* Test44 values are exploratory and were not used for checkpoint selection. All five variants retained the initial protected P3a checkpoint (iteration 120) as their best Train101 validation node; later nodes did not exceed its validation Dice.
The first N1 launch inherited the historic tumor-label path (`/DWI/labels`) while protected Stage1 used the liver-organ target (`/DWI/liver`). Those interrupted artifacts are retained under `*_wrong_gt_labels` and excluded. The reported N1 runs use the matching `/DWI/liver` evaluation target and their iteration-120 metrics match the protected Stage1 initialization.

## Outputs

- `all_evaluation_curves.csv`: complete recorded curves by group.
- `stage1_ranking.csv` and `stage2_ranking.csv`: separate rankings by internal validation Dice.
- `final_comparison.csv`: protected results and historical baselines.
- `regional_comparison.csv` and `candidate_quality_summary.csv`: offline audits when produced.
- `plots/`: Dice, precision, recall and predicted volume curves.

Test44 values are exploratory because this test set has already informed prior experiments. A higher Dice with worse precision/recall balance, HD95 or ASD should be interpreted as a tradeoff rather than an unqualified improvement.
