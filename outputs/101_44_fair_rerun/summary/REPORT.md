# 101/44 fair rerun report

Fixed comparisons use global iteration 450 for C0/C1/C1a/C2 and migrated N1 Stage2; migrated Stage1 candidates use fixed global iteration 180. The legacy Test44 maximum is reported separately and is test-selected, never described as held-out performance. Migrated Stage2 used no early stopping or checkpoint selection; it logged periodic 145-case diagnostics during training and reports the fixed iteration-450 result.

## Core questions

1. C0 reproduces historical N1 within ±0.01 at fixed iteration 450: yes (C0 Test44 Dice=0.37748304178597925; historical=0.377420).
2. C1 > C0: False.
3. C1 > C1a: True.
4. C2 > C1: False.
5. C2 > C1 > C0: False.

## Core legacy Test44 maxima

These maxima search the saved student Test44 evaluations at iterations 300–600 in 30-iteration steps. Selection uses Test44, so these are test-selected exploratory metrics, not held-out performance. Iteration 300 is the shared initialization checkpoint.

| Experiment | Best Test44 Dice | Iteration | Checkpoint |
|---|---:|---:|---|
| C0 | 0.377483 | 450 | `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/101_44_fair_rerun/C0_N1_PE_REPRO/checkpoints/iteration_000450.pt` |
| C1 | 0.374331 | 450 | `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/101_44_fair_rerun/C1_NEW_PIXEL_N1/checkpoints/iteration_000450.pt` |
| C1a | 0.352465 | 300 | `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/101_44_fair_rerun/C1a_NEW_PIXEL_HIGH_ONLY/checkpoints/iteration_000300.pt` |
| C2 | 0.383058 | 480 | `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/101_44_fair_rerun/C2_NEW_PIXEL_IMAGE_N1/checkpoints/iteration_000480.pt` |

Full legacy metrics are in `summary/legacy_best_core.csv`; `summary/all_results.csv` includes both fixed-step and legacy-selection fields.

## Migrated positive candidates

See `migrated_positive/comparison_101_44.csv` and `summary/legacy_candidate_screening.csv` for fixed-step metrics and the legacy screening basis.

## Paired core case analysis

See `summary/paired_test44_statistics.csv` and `summary/paired_test44_case_deltas.csv` for per-case baseline/adapted Dice, mean/median/std delta and improved/degraded counts.

## Run table

See `summary/all_results.csv` for config dimensions, checkpoint, iteration, seed, status and deltas.
