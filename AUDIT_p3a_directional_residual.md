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
