# S1 directional / R1 residual code audit

## Scope

Implemented the five methods in `1.md` without launching model training, full data inference, or Test44 gate generation. The existing P3a checkpoint is used as the sole stage-two starting point:

`outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt`

## Changes and findings

- S1-FP and S1-FN reuse the existing S1 trainer and the audited shared supervision masks. The only training-objective change is enabling one candidate direction. Reliable BCE/Dice, reliable-foreground patch gate, augmentation, sampling, optimizer/scaler restore, and EMA remain on the existing path. Single-direction BCE uses the existing mean-of-present-directions behavior, so its scale may differ from two-direction S1.
- R1 uses a frozen P3a@300 runtime and a zero-initialized 42→32→1 per-voxel head (1,409 trainable parameters). It gathers only candidate D5 coordinates and refuses channel or spatial-grid mismatches. A straight-through signed projection provides nonzero initial output-layer gradients while enforcing FP≤0 / FN≥0 residuals.
- R1 inference fuses residuals on the input tile grid and applies the full-volume candidate gate after Gaussian fusion. Test gate masks now preserve the training cache's `[1,D,H,W]` geometry and are validated on load. R-Direct now thresholds `sigmoid(logit)` consistently with the configured probability threshold.
- R1 evaluation resume now persists the initial node immediately and repairs a missing evaluation at the latest saved node before continuing. Checkpoint and curve iteration counts must agree.
- The shared train gate manifest was read and checked: 101 rows, 8,974 FN candidates, 11,265 FP candidates. The P3a@300 checkpoint exists and is 11,427,635 bytes. Source probability and Pixel PE caches each contain 101 files; Test44 gates are absent and were not generated.

## Checks performed

- `py_compile` passed for the changed engine, new scripts, and test module.
- `bash -n` passed for both GPU queue scripts.
- All five YAML configs parsed and passed `validate_config`; their existing data/model/training fields match the historical S1 config, except for the intended output directory and S1 direction.
- `PYTHONPATH=.:src pytest -q tests/test_p3a_directional_residual.py tests/test_p3a_stage2.py tests/test_p3a_rdf_recovery.py`: **33 passed**.
- `git diff --check` passed.

The first combined pytest invocation omitted the repository root from `PYTHONPATH` and failed during collection of an existing `scripts.*` import. Rerunning with the repository's required `PYTHONPATH=.:src` passed all tests.

## Not run by design

- No real-data training iterations or GPU smoke tests.
- No Test44 gate-cache generation.
- No full Train101/Test44/All145 evaluation or direct-correction inference.
- No final experiment training.

These checks require future execution using the commands in [METHOD_p3a_directional_residual.md](METHOD_p3a_directional_residual.md). Runtime GPU peak memory, real D5 tensor shape, and end-to-end medical-volume alignment therefore remain unverified until those commands are explicitly run.

## Follow-up review of commit `2b797a246a00c2af438972de0f8037d3080b2eee`

- Fixed runtime ROI handling to use the `slice` tuple returned by `TargetVolumeStore`; metadata integer pairs are handled only as serialized metadata. Added a unit test for the runtime interface.
- Corrected historical view-config resolution to repository-root `parents[3]`; missing files now fail immediately, and the absolute path is stored in the test-cache manifest and case metadata.
- Replaced the earlier one-step stub with a real single-case integration Smoke Test. It restores P3a@300, runs one R1 update, compares zero-residual probabilities and binary output with `predict_volume`, calls full sliding-window `predict_residual_case` for R1 and R-Direct, and checks D5 shape, gradient, signed direction, gate/R/padding invariance. The command writes under `outputs/smoke_p3a_directional_residual/`.
- Unified startup checks for S1-FP/FN and R1-FP/FN/Both. The validator reads each of 101 actual NPZ mask sets and checks manifest counts, exact totals, ROI/padding geometry, UF/UB membership, reliable-region exclusion and GT-free metadata. It validates the historical Prompt order and float32 P0/PE convention, and recomputes PE from the 10/4 views for a representative cache case. Historical training arrays and test candidate evidence are float32; the old S1 candidate cache was not rebuilt.
- Added schema-v2 Test44 gate fingerprints for source-model SHA256, historical view-config SHA256/absolute path, Prompt order, PE/Otsu version, case ID, geometry, and spacing. Loader validation rejects duplicate/out-of-ROI coordinates, direction-mask disagreement, incorrect counts, reliable/padding overlap, stale fingerprints and geometry mismatch. Per-case SHA256-derived RNG seeds make interrupted generation deterministic.
- Removed repeated coordinate-array conversion in per-step unique-coordinate accounting. Hardened R1 resume validation across checkpoint filename/payload, contiguous training rows and evaluation nodes. GPU queue scripts capture pipeline status without toggling `set -e`, so failed status is written before exit.
- Replaced the summary script with complete curves, peak/final values, paired differences, regional/candidate audits, resources and zero-residual consistency outputs. It raises if saved R1 results show any gate-outside change. Corrected the overlap test to use two distinct patch slicers.

Follow-up verification:

- The full local S1 cache audit passed: **101/101 cases, 8,974 FN and 11,265 FP**. The historical resolved view config exists at `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/analysis/hierarchical_uncertainty/stage1_image_level/resolved_config.json`.
- `PYTHONPATH=.:src pytest -q tests/test_p3a_directional_residual.py tests/test_p3a_stage2.py tests/test_p3a_rdf_recovery.py`: **37 passed**.
- `py_compile`, `bash -n`, five config validations, and a failure-pipeline exit-code check passed.
- The summarizer was exercised against existing historical CSVs with output directed to `/tmp`; it generated the curve/summary CSV set and reported the not-yet-run directional/R1/direct methods as missing.
- The real-data Smoke Test, Test44 gate generation, training and full inference remain unexecuted as requested.
