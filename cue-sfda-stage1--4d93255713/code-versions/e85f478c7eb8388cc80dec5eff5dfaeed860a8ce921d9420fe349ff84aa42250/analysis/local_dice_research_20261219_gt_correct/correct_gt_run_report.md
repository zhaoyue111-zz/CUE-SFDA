# Correct tumor-GT training results

Validation44; `DWI/labels`, label 1. All means are case macro averages.
`raw_voxtell_zero_update` is the frozen original model. `B0_zero_update` is W-best before B0 updates.
| Model | Stage step | Global step | Dice | Precision | Recall | Predicted volume (mm³) | Empty cases | Successful updates to best / total | Candidate-only patches to best / total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw_voxtell_zero_update | 0 | 0 | 0.283467 | 0.369360 | 0.336400 | 33201.9 | 13 | 0 / 0 | 0 / 0 |
| stage_w_best | 240 | 240 | 0.341754 | 0.360654 | 0.482962 | 59906.6 | 5 | 187 / 309 | 0 / 0 |
| B0_best | 30 | 270 | 0.344393 | 0.331944 | 0.517452 | 75096.3 | 2 | 28 / 176 | 22 / 113 |
| B0_zero_update | 0 | 240 | 0.341754 | 0.360654 | 0.482962 | 59906.6 | 5 | 0 / 0 | 0 / 0 |

## Otsu reliable-pixel retention

Rates use valid ROI voxels only; padding is excluded.
| Source | Cases | Foreground kept / valid | Foreground rate | Background kept / valid | Background rate |
|---|---:|---:|---:|---:|---:|
| raw_voxtell | 101 | 219455 / 290625 | 75.5114% (case macro 57.5644%) | 152042521 / 152398107 | 99.7667% (case macro 99.7690%) |
| W-best | 101 | 406840 / 519414 | 78.3267% (case macro 67.4940%) | 151543167 / 152169318 | 99.5885% (case macro 99.5997%) |
