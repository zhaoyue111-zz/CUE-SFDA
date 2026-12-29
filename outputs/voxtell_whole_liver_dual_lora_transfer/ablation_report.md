# Paired ablation analysis

All comparisons use the same 44 Validation44 cases. The CI is a two-sided percentile bootstrap over paired Dice differences, 10,000 resamples with seed 42. Positive difference means the right-hand method improved.

| Comparison | Up / down / tie | Mean Δ | Median Δ | 95% CI | High mean Δ (n=21) | Low mean Δ (n=23) |
|---|---:|---:|---:|---:|---:|---:|
| B1 - B0 | 20 / 23 / 1 | +0.00001537 | -0.00000611 | [-0.00003673, +0.00007146] | -0.00005673 | +0.00008120 |
| B2 - B0 | 24 / 19 / 1 | -0.00024282 | +0.00053845 | [-0.00141569, +0.00088456] | +0.00074368 | -0.00114353 |
| B3 - B0 | 24 / 19 / 1 | -0.00022381 | +0.00052907 | [-0.00136044, +0.00086677] | +0.00071560 | -0.00108152 |
| B4 - B3 | 23 / 20 / 1 | -0.00013053 | +0.00036475 | [-0.00154326, +0.00126540] | +0.00079333 | -0.00097406 |

Every interval crosses zero. B1 changes are negligible. B2 and B3 have a small positive High-group difference and negative Low-group difference. B4 lowers the predicted/GT volume ratio and raises precision while reducing recall; its paired Dice interval against B3 crosses zero. The current evidence does not support a stable overall Dice improvement from the added modules.
