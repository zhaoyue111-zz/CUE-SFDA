# Single augmentation P3a diagnostic: old vs new

The old results are `p3a_multiview_recovery` and `p3a_rdf_recovery_gpu0`; the new run uses independently regenerated Image predictions, copied historical Original and Prompt predictions, and new P3a PE masks.

## Candidate recovery

| Aggregation | Metric | Old | New | Delta |
|---|---|---:|---:|---:|
| case_macro | image_only_precision | 0.131981 | 0.120527 | -0.011454 |
| case_macro | image_only_fn_coverage | 0.200128 | 0.078279 | -0.121849 |
| case_macro | prompt_only_precision | 0.315765 | 0.333842 | +0.018077 |
| case_macro | prompt_only_fn_coverage | 0.039025 | 0.072793 | +0.033768 |
| case_macro | both_supported_precision | 0.326378 | 0.307805 | -0.018573 |
| case_macro | both_supported_fn_coverage | 0.103844 | 0.070076 | -0.033768 |
| case_macro | candidate_precision | 0.184196 | 0.223623 | +0.039428 |
| case_macro | fn_coverage | 0.342997 | 0.221148 | -0.121849 |
| case_macro | oracle_recovery_dice | 0.427883 | 0.402015 | -0.025868 |
| case_macro | image_union_dice | 0.294271 | 0.325992 | +0.031721 |
| case_macro | prompt_union_dice | 0.369565 | 0.369565 | +0.000000 |
| case_macro | all_union_dice | 0.309228 | 0.342701 | +0.033473 |
| voxel_micro | image_only_precision | 0.034186 | 0.045136 | +0.010950 |
| voxel_micro | image_only_fn_coverage | 0.094726 | 0.052897 | -0.041829 |
| voxel_micro | prompt_only_precision | 0.496722 | 0.579332 | +0.082609 |
| voxel_micro | prompt_only_fn_coverage | 0.057293 | 0.076487 | +0.019194 |
| voxel_micro | both_supported_precision | 0.362576 | 0.278560 | -0.084017 |
| voxel_micro | both_supported_fn_coverage | 0.062777 | 0.043582 | -0.019194 |
| voxel_micro | candidate_precision | 0.070208 | 0.118436 | +0.048227 |
| voxel_micro | fn_coverage | 0.214796 | 0.172967 | -0.041829 |
| voxel_micro | oracle_recovery_dice | 0.684532 | 0.673848 | -0.010684 |
| voxel_micro | image_union_dice | 0.433766 | 0.526129 | +0.092363 |
| voxel_micro | prompt_union_dice | 0.638973 | 0.638973 | +0.000000 |
| voxel_micro | all_union_dice | 0.442234 | 0.539083 | +0.096849 |

### New individual Image view quality

| View | Dice macro | Precision macro | Recall macro | Predicted foreground voxels macro |
|---:|---:|---:|---:|---:|
| 1 | 0.316466 | 0.342215 | 0.364110 | 2605.5 |
| 2 | 0.325223 | 0.354776 | 0.365380 | 2773.8 |
| 3 | 0.310184 | 0.339704 | 0.350474 | 2833.1 |
| 4 | 0.315278 | 0.356278 | 0.365448 | 2770.3 |
| 5 | 0.333231 | 0.350273 | 0.385907 | 2575.7 |
| 6 | 0.307315 | 0.337880 | 0.351069 | 2564.3 |
| 7 | 0.314048 | 0.333400 | 0.355348 | 2673.4 |
| 8 | 0.322078 | 0.353654 | 0.362886 | 2960.4 |
| 9 | 0.339785 | 0.357781 | 0.399910 | 2998.8 |
| 10 | 0.330096 | 0.338910 | 0.382495 | 2755.0 |

### P3a mask coverage of recoverable FN

| Aggregation | New coverage |
|---|---:|
| case_macro | 0.041805 |
| voxel_micro | 0.053997 |

## RDF method checks

| Aggregation | Measure | Old | New | Delta |
|---|---|---:|---:|---:|
| case_macro | R3 precision_at_candidate_recall_0.50 | 0.391768 | 0.445781 | +0.054013 |
| case_macro | R0-balanced precision_at_candidate_recall_0.50 | 0.410744 | 0.522324 | +0.111581 |
| case_macro | R3 precision_at_total_fn_recovery_recall_0.10 | 0.470234 | 0.493156 | +0.022922 |
| case_macro | R0-balanced precision_at_total_fn_recovery_recall_0.10 | 0.493283 | 0.581369 | +0.088085 |
| case_macro | R3 average_precision | 0.280299 | 0.307685 | +0.027386 |
| case_macro | R0-balanced average_precision | 0.288744 | 0.355544 | +0.066799 |
| voxel_micro | R3 precision_at_candidate_recall_0.50 | 0.144136 | 0.177166 | +0.033030 |
| voxel_micro | R0-balanced precision_at_candidate_recall_0.50 | 0.154361 | 0.289174 | +0.134813 |
| voxel_micro | R3 precision_at_total_fn_recovery_recall_0.10 | 0.145241 | 0.157853 | +0.012612 |
| voxel_micro | R0-balanced precision_at_total_fn_recovery_recall_0.10 | 0.188025 | 0.288052 | +0.100027 |
| voxel_micro | R3 average_precision | 0.162827 | 0.174230 | +0.011403 |
| voxel_micro | R0-balanced average_precision | 0.209113 | 0.300043 | +0.090929 |

### R3 minus R0-balanced at matched recall

| Aggregation | Operating point | Old difference | New difference |
|---|---|---:|---:|
| case_macro | candidate_recall_0.25 | -0.023537 | -0.095723 |
| case_macro | candidate_recall_0.50 | -0.018975 | -0.076543 |
| case_macro | candidate_recall_0.75 | +0.002374 | -0.042234 |
| case_macro | candidate_recall_0.90 | +0.013531 | -0.046696 |
| case_macro | total_fn_recovery_recall_0.05 | -0.014508 | -0.088099 |
| case_macro | total_fn_recovery_recall_0.10 | -0.023050 | -0.088213 |
| case_macro | total_fn_recovery_recall_0.15 | -0.014506 | -0.062519 |
| case_macro | total_fn_recovery_recall_0.20 | -0.020649 | -0.064003 |
| voxel_micro | candidate_recall_0.25 | -0.138018 | -0.269869 |
| voxel_micro | candidate_recall_0.50 | -0.010225 | -0.112008 |
| voxel_micro | candidate_recall_0.75 | +0.008393 | -0.069355 |
| voxel_micro | candidate_recall_0.90 | +0.006359 | -0.000574 |
| voxel_micro | total_fn_recovery_recall_0.05 | -0.138018 | -0.257926 |
| voxel_micro | total_fn_recovery_recall_0.10 | -0.042785 | -0.130199 |
| voxel_micro | total_fn_recovery_recall_0.15 | +0.002783 | -0.004694 |
| voxel_micro | total_fn_recovery_recall_0.20 | +0.005130 | +nan |

## Reliability and Diversity

| Predictor | Old within-region Spearman | New | Delta |
|---|---:|---:|---:|
| reliability | 0.336703 | 0.077702 | -0.259001 |
| diversity | 0.006777 | -0.156722 | -0.163499 |
| R0-balanced_weight | 0.406586 | 0.381884 | -0.024702 |
| R1_weight | 0.336703 | 0.077702 | -0.259001 |
| R2_weight | 0.006777 | -0.156722 | -0.163499 |
| R3_weight | 0.099310 | -0.119581 | -0.218891 |

## Enhancement sampling

- Cases: 101
- Per-view single-transform check: True
- Sample totals: {'gamma': 1472, 'brightness': 1539, 'gaussian_noise': 1469}
- Total sampled views / expected: 4480 / 4480
- Equal-probability chi-square p-value: 0.350329

`comparison_summary.csv` contains deltas for every RDF method at all requested fixed Candidate Recall and Total FN Recovery Recall points. `augmentation_sampling_counts.csv` has per-case counts.
