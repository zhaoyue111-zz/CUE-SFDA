# Paired hypothesis tests

Two-sided Monte Carlo sign-flip permutation tests of mean paired Dice differences use 100,000 resamples each; Holm correction covers the four prespecified comparisons. Bootstrap percentile intervals use 10,000 resamples with seed 42. All 44 Validation44 cases are retained.

| Comparison | Mean Δ | Median Δ | 95% bootstrap CI | Permutation p | Holm p | Decision |
|---|---:|---:|---:|---:|---:|---|
| B1 - B0 | +0.00001537 | -0.00000611 | [-0.00003673, +0.00007146] | 0.596814 | 1.000000 | not_rejected |
| B2 - B0 | -0.00024282 | +0.00053845 | [-0.00141569, +0.00088456] | 0.685913 | 1.000000 | not_rejected |
| B3 - B0 | -0.00022381 | +0.00052907 | [-0.00136044, +0.00086677] | 0.700243 | 1.000000 | not_rejected |
| B4 - B3 | -0.00013053 | +0.00036475 | [-0.00154326, +0.00126540] | 0.861331 | 1.000000 | not_rejected |

No comparison rejects the null after Holm correction. This single-seed validation evidence is exploratory; non-significance is not evidence of equivalence.
