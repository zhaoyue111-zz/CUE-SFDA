# DWI empty-prediction Insert/Swap results

Independent Validation44 best checkpoints and fixed P-best-volume Top-K analysis.

| Group | Best step | Macro Dice | High 23 | Low 21 | Empty hits / 13 | R_bg FP (low) |
|---|---:|---:|---:|---:|---:|---:|
| DWI_P_Split | 300 | 0.401082 | 0.527018 | 0.263151 | 8 / 13 | 48981 |
| DWI_Split_Insert | 270 | 0.389701 | 0.526949 | 0.239382 | 8 / 13 | 38024 |
| DWI_Split_Swap | 270 | 0.390067 | 0.528623 | 0.238314 | 8 / 13 | 36153 |

## Paired best-model comparisons

| Comparison | Mean Dice delta | 95% paired bootstrap CI | After removing largest gain |
|---|---:|---:|---:|
| DWI_P_Split_minus_DWI_P | 0.011715 | [-0.004022, 0.029465] | 0.006985 |
| DWI_P_Isolate_minus_DWI_P_Split | -0.010650 | [-0.031761, 0.006289] | -0.012961 |
| DWI_Split_Insert_minus_DWI_P_Split | -0.011381 | [-0.031398, 0.004481] | -0.013968 |
| DWI_Split_Swap_minus_DWI_Split_Insert | 0.000366 | [-0.006437, 0.006051] | -0.000673 |
| DWI_Split_Swap_minus_DWI_P_Split | -0.011015 | [-0.034920, 0.005612] | -0.012781 |

## Goal checks

- FAIL: `insert_macro_dice_at_least_0_410`
- FAIL: `swap_macro_dice_at_least_0_410`
- PASS: `insert_high_dice_at_least_0_526197`
- PASS: `swap_high_dice_at_least_0_526197`
- FAIL: `insert_low_not_below_split`
- FAIL: `swap_low_not_below_split`
- FAIL: `insert_empty_hits_at_least_8_and_mean_not_lower`
- FAIL: `swap_empty_hits_at_least_8_and_mean_not_lower`
- PASS: `insert_low_R_bg_fp_below_48981`
- PASS: `swap_low_R_bg_fp_below_48981`
- PASS: `swap_macro_dice_above_insert`

## Localization interpretation

Mechanism supported: **False**.
Swap net R_bg FP reduction on 13 low-quality Split hits: 5378.
Swap net R_bg FP reduction on 8 low-quality Split misses: 7450.

Connected-component FP counts and the full per-case evidence are in the JSON report.
