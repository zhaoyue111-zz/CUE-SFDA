# P3a multi-view foreground recovery upper-bound analysis

No training, threshold search, or model update was performed. Candidate regions use only cached frozen-source predictions; GT is read after candidate and P3a mask construction for offline evaluation.

- Cases: 101
- Supplemental inference cases: 0
- Binarization threshold: 0.5
- Image views: 10; Prompt views: 4

## All-101 headline results

| Aggregation | Original Dice | Image Union Dice | Prompt Union Dice | All Union Dice | Candidate Precision | FN Coverage | Oracle Recovery Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| case_macro | 0.338157 | 0.325992 | 0.369565 | 0.342701 | 0.223623 | 0.221148 | 0.402015 |
| voxel_micro | 0.627761 | 0.526129 | 0.638973 | 0.539083 | 0.118436 | 0.172967 | 0.673848 |

## Denominator-zero conventions

For empty GT and empty prediction, Dice/Precision/Recall are 1. If GT is nonempty and prediction is empty, Dice and Precision are 0. Recall is 1 when GT is empty. Candidate Precision and FN Coverage are NaN when their candidate or original-FN denominator is zero; macro averages exclude NaN and report finite/zero-denominator case counts in `summary_long.csv`. Micro values pool voxel counts before division.

## Outputs

- `per_case_recovery.csv`: complete per-case counts and metrics.
- `summary_long.csv`: macro and micro group summaries.
- `figures/`: union performance, recovery, and P3a split plots.
- `fixed_p3a_masks/`: fixed masks rebuilt from the existing source and PE caches.
- `union_masks/image_union/*.nii.gz`: Image-view union masks in original image space.
- `union_masks/prompt_union/*.nii.gz`: Prompt-view union masks in original image space.
- `union_masks/image_prompt_union/*.nii.gz`: Image+Prompt union masks in original image space.
