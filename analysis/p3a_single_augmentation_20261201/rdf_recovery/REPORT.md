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

| Quantity | New multiview CSV | RDF observed | Match |
|---|---:|---:|---:|
| candidate_voxels | 175758 | 175758 | 1 |
| true_candidate_voxels | 20816 | 20816 | 1 |
| original_fn_voxels | 120347 | 120347 | 1 |

Cache auditing verifies NPZ and metadata case IDs, probability finiteness/range, original and view shapes, source-derived crop bbox and ROI shape, padded shape, roi_slicer, spacing, P3a geometry, and source/GT raw shape, affine and orientation alignment. The historical probability cache does not contain crop-bbox, affine or orientation fields; those cache-to-source checks are explicitly marked `unverifiable_cache_field_missing` rather than reported as verified. Candidate, true-candidate and original-FN counts are also matched case-by-case against the previous recovery CSV before aggregate metrics are produced.

## Evaluation convention

AUROC is defined only for mixed positive/negative candidates. AP is NaN for empty candidates, 1 for all-positive candidates, 0 for all-negative candidates, and standard average precision for mixed candidates. Exact PR operating points use every distinct score as a `score >= threshold` decision. Fixed-Recall is an offline Best Precision at Recall >= r statistic: among actually attainable points meeting the target Recall, it chooses maximum Precision and then the highest threshold; the GT-derived threshold is evaluation-only and must never be reused for training or model selection. Unattainable targets remain NaN. Candidate Recall uses 25/50/75/90% and divides by positives inside that candidate subset. Total FN Recovery Recall uses 5/10/15/20% and divides by all original FN voxels in the corresponding cases.

## All-candidate results

| Method | Macro AUROC | Macro AP | Micro AUROC | Micro AP | Micro P@CandidateR=0.50 | Micro P@TotalFNR=0.10 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.564314 | 0.260758 | 0.645655 | 0.194358 | 0.218619 | 0.204244 |
| R0 | 0.611565 | 0.302342 | 0.617285 | 0.165405 | 0.182090 | 0.179605 |
| R0-balanced | 0.693623 | 0.355544 | 0.735572 | 0.300043 | 0.289174 | 0.288052 |
| R1 | 0.635735 | 0.308536 | 0.667250 | 0.184325 | 0.211330 | 0.194170 |
| R2 | 0.592315 | 0.296040 | 0.558108 | 0.143102 | 0.140148 | 0.136858 |
| R3 | 0.617352 | 0.307685 | 0.627272 | 0.174230 | 0.177166 | 0.157853 |
| R3-active | 0.616953 | 0.307265 | 0.636466 | 0.173522 | 0.193301 | 0.176042 |

## Reliability reference coverage

| Mode | Regions | Region fraction | Candidate voxels | Candidate fraction |
|---|---:|---:|---:|---:|
| local | 122 | 0.401316 | 146238 | 0.832042 |
| case_fallback | 156 | 0.513158 | 18406 | 0.104724 |
| unestimable | 26 | 0.085526 | 11114 | 0.063235 |

## Within-region correlations

| Predictor | Aggregation | Spearman | Valid regions | Invalid regions | Valid cases |
|---|---|---:|---:|---:|---:|
| R0-balanced_weight | region_macro | 0.381884 | 60 | 244 | 60 |
| R0-balanced_weight | case_macro_of_region_correlations | 0.381884 | 60 | 244 | 60 |
| R0_weight | region_macro | nan | 0 | 304 | 0 |
| R0_weight | case_macro_of_region_correlations | nan | 0 | 304 | 0 |
| R1_weight | region_macro | 0.077702 | 59 | 245 | 59 |
| R1_weight | case_macro_of_region_correlations | 0.077702 | 59 | 245 | 59 |
| R2_weight | region_macro | -0.156722 | 60 | 244 | 60 |
| R2_weight | case_macro_of_region_correlations | -0.156722 | 60 | 244 | 60 |
| R3-active_weight | region_macro | -0.119581 | 60 | 244 | 60 |
| R3-active_weight | case_macro_of_region_correlations | -0.119581 | 60 | 244 | 60 |
| R3_weight | region_macro | -0.119581 | 60 | 244 | 60 |
| R3_weight | case_macro_of_region_correlations | -0.119581 | 60 | 244 | 60 |
| diversity | region_macro | -0.156722 | 60 | 244 | 60 |
| diversity | case_macro_of_region_correlations | -0.156722 | 60 | 244 | 60 |
| reliability | region_macro | 0.077702 | 59 | 245 | 59 |
| reliability | case_macro_of_region_correlations | 0.077702 | 59 | 245 | 59 |

## Outputs

- `cache_spatial_audit.csv`, `candidate_consistency_audit.csv`, `consistency_audit.json`
- `per_case_metrics.csv`, `per_region_metrics.csv`, `per_region_view_metrics.csv`
- `summary_metrics.csv`, `pr_operating_points.csv.gz`
- `reliability_distribution_summary.csv`, `r_bg_discrimination_summary.csv`, `reference_fallback_summary.csv`
- `global_correlations.csv`, `within_region_correlations.csv`, `within_region_correlation_summary.csv`
- `figures/` and `analysis_contract.json`
