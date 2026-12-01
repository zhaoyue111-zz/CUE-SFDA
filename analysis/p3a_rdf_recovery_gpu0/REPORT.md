# P3a RDF multi-view foreground recovery diagnostic (revised)

This run is a frozen-cache offline diagnostic. All candidate regions, local references, Reliability, Diversity and method scores were generated for all 101 cases before GT was loaded for spatial audit and evaluation. No training, threshold search, EMA change or GT-assisted weighting was performed.

## Locked method contract

- Candidate: `All Union - Original`, with probability threshold 0.5.
- Components: 26-connected 3-D components on All Union.
- Local reference: component dilated outward by exactly five voxels with 26-connectivity, clipped to the cropped ROI; C is excluded.
- R0, R1, R2 and R3 retain their original formulas.
- R0-balanced assigns total weight 0.5 to the ten Image views and 0.5 to the four Prompt views.
- R3-active normalizes only active-view `r*d` but multiplies by active Reliability coverage, so unsupported views are not silently discarded and renormalized away.

## Consistency audit

| Quantity | Expected | Observed | Match |
|---|---:|---:|---:|
| candidate_voxels | 368191 | 368191 | 1 |
| true_candidate_voxels | 25850 | 25850 | 1 |
| original_fn_voxels | 120347 | 120347 | 1 |

Cache auditing verifies NPZ and metadata case IDs, probability finiteness/range, original and view shapes, source-derived crop bbox and ROI shape, padded shape, roi_slicer, spacing, P3a geometry, and source/GT raw shape, affine and orientation alignment. The historical probability cache does not contain crop-bbox, affine or orientation fields; those cache-to-source checks are explicitly marked `unverifiable_cache_field_missing` rather than reported as verified. Candidate, true-candidate and original-FN counts are also matched case-by-case against the previous recovery CSV before aggregate metrics are produced.

## Evaluation convention

AUROC is defined only for mixed positive/negative candidates. AP is NaN for empty candidates, 1 for all-positive candidates, 0 for all-negative candidates, and standard average precision for mixed candidates. Exact PR operating points use every distinct score as a `score >= threshold` decision. Fixed-Recall is an offline Best Precision at Recall >= r statistic: among actually attainable points meeting the target Recall, it chooses maximum Precision and then the highest threshold; the GT-derived threshold is evaluation-only and must never be reused for training or model selection. Unattainable targets remain NaN. Candidate Recall uses 25/50/75/90% and divides by positives inside that candidate subset. Total FN Recovery Recall uses 5/10/15/20% and divides by all original FN voxels in the corresponding cases.

## All-candidate results

| Method | Macro AUROC | Macro AP | Micro AUROC | Micro AP | Micro P@CandidateR=0.50 | Micro P@TotalFNR=0.10 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.649912 | 0.242489 | 0.715801 | 0.174247 | 0.211506 | 0.220490 |
| R0 | 0.583221 | 0.255351 | 0.609931 | 0.119577 | 0.096027 | 0.096886 |
| R0-balanced | 0.642932 | 0.288744 | 0.708374 | 0.209113 | 0.154361 | 0.188025 |
| R1 | 0.619987 | 0.274772 | 0.682252 | 0.158026 | 0.130090 | 0.133535 |
| R2 | 0.600458 | 0.255702 | 0.627203 | 0.115965 | 0.117462 | 0.121852 |
| R3 | 0.637675 | 0.280299 | 0.700515 | 0.162827 | 0.144136 | 0.145241 |
| R3-active | 0.626654 | 0.276850 | 0.682255 | 0.156210 | 0.125031 | 0.128348 |

## Reliability reference coverage

| Mode | Regions | Region fraction | Candidate voxels | Candidate fraction |
|---|---:|---:|---:|---:|
| local | 115 | 0.263158 | 223566 | 0.607201 |
| case_fallback | 249 | 0.569794 | 91878 | 0.249539 |
| unestimable | 73 | 0.167048 | 52747 | 0.143260 |

## Within-region correlations

| Predictor | Aggregation | Spearman | Valid regions | Invalid regions | Valid cases |
|---|---|---:|---:|---:|---:|
| R0-balanced_weight | region_macro | 0.406586 | 62 | 375 | 62 |
| R0-balanced_weight | case_macro_of_region_correlations | 0.406586 | 62 | 375 | 62 |
| R0_weight | region_macro | nan | 0 | 437 | 0 |
| R0_weight | case_macro_of_region_correlations | nan | 0 | 437 | 0 |
| R1_weight | region_macro | 0.336703 | 63 | 374 | 63 |
| R1_weight | case_macro_of_region_correlations | 0.336703 | 63 | 374 | 63 |
| R2_weight | region_macro | 0.006777 | 66 | 371 | 66 |
| R2_weight | case_macro_of_region_correlations | 0.006777 | 66 | 371 | 66 |
| R3-active_weight | region_macro | 0.099310 | 66 | 371 | 66 |
| R3-active_weight | case_macro_of_region_correlations | 0.099310 | 66 | 371 | 66 |
| R3_weight | region_macro | 0.099310 | 66 | 371 | 66 |
| R3_weight | case_macro_of_region_correlations | 0.099310 | 66 | 371 | 66 |
| diversity | region_macro | 0.006777 | 66 | 371 | 66 |
| diversity | case_macro_of_region_correlations | 0.006777 | 66 | 371 | 66 |
| reliability | region_macro | 0.336703 | 63 | 374 | 63 |
| reliability | case_macro_of_region_correlations | 0.336703 | 63 | 374 | 63 |

## Outputs

- `cache_spatial_audit.csv`, `candidate_consistency_audit.csv`, `consistency_audit.json`
- `per_case_metrics.csv`, `per_region_metrics.csv`, `per_region_view_metrics.csv`
- `summary_metrics.csv`, `pr_operating_points.csv.gz`
- `reliability_distribution_summary.csv`, `r_bg_discrimination_summary.csv`, `reference_fallback_summary.csv`
- `global_correlations.csv`, `within_region_correlations.csv`, `within_region_correlation_summary.csv`
- `figures/` and `analysis_contract.json`
