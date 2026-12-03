# P3a@300 refreshed supervision implementation audit

## Scope and controls

This change adds N1–N4 as separate methods initialized from the existing P3a@300 checkpoint. S0–S4 continue through their original branches. The shared `predict_group` change defaults to the historical source-only behavior (`disable_lora=True`); the refreshed view builder opts into the restored P3a LoRA explicitly. N1 retains the historical R0/U0 masks and patch gate, while N2–N4 use the new fixed P3a@300 regions. N4 alone can admit a patch through a low-confidence candidate when the original high-confidence gate is false.

No model training, full dataset inference, complete cache build, GT candidate audit, or experiment queue was run in this implementation turn. The single-case smoke command below is provided for the user to run when desired.

## New files

- `src/cue_sfda/engine/p3a_refreshed_supervision.py`: PE300, region partition, historical S1 consensus reuse, N1–N4 candidate assembly, N3 masks, N4 gate modes and cache fingerprint helpers.
- `scripts/prepare_p3a_refreshed_views.py`: resumable Train101 P3a@300 inference, case-local RNG, LoRA enabled, atomic per-case writes, shared manifest lock and two-process sharding.
- `scripts/prepare_p3a_refreshed_candidates.py`: label-free immutable N1–N4 mask generation from the shared views and historical R0/U0 cache.
- `scripts/audit_p3a_refreshed_candidates.py`: separate GT-only candidate audit including P3a residual-error precision/coverage and overlap with historical S1 candidates.
- `scripts/run_p3a_refreshed_supervision.py`: independent N1–N4 training entry point.
- `scripts/smoke_p3a_refreshed_case.py`: optional one-case real-data inference/geometry smoke command; not executed.
- `scripts/summarize_p3a_refreshed_supervision.py`: complete curves, post-hoc peaks, relative differences, candidate quality, per-case, update and resource summaries.
- `scripts/run_p3a_refreshed_gpu0.sh`, `scripts/run_p3a_refreshed_gpu1.sh`: cache-gated sequential queues with tee logs, failure status and completed-run skip.
- `configs/p3a_stage2_n1.yaml` through `configs/p3a_stage2_n4.yaml`.
- `tests/test_p3a_refreshed_supervision.py`.

## Cache contract

The existing historical probability cache was inspected read-only: `original`, 10 Image views and 4 Prompt views are all `float32`; prompt order is liver cancer, liver tumor, HCC, hepatocellular carcinoma; its geometry uses 192³ patches, 0.5 tile step and stores `roi_slicer`, `padded_shape`, `roi_shape`, and spacing. The historical PE builder uses normalized `log2` binary entropy with `1e-6` clipping and computes the two group means separately. The new helper follows that formula. P3a Otsu masks retain PE at or below each class threshold; empty regions remain empty and constant regions are wholly retained as in the historical implementation.

The cache fingerprint records the P3a checkpoint SHA256, historical resolved-config SHA256 and view-settings hash, prompt order, schema and LoRA-enabled state. Each case stores its geometry, Otsu thresholds/statuses, checkpoint fingerprint and reproducible seed derived from `SHA256(global_seed:case_id)`. Image view generation is resumable by case and atomically written. Two processes use deterministic modulo sharding. N1–N4 share the resulting immutable cache. Candidate construction and training do not import or open GT labels; the audit is a separate command.

## Validation performed

- `py_compile`: passed for all touched Python files after fixing one syntax typo found during the first compile.
- `pytest`: the final combined run passed all 53 refreshed logic, LoRA, checkpoint, legacy P3a Stage2, directional and RDF tests, including runtime-slice versus JSON-bound handling and N1–N3 versus N4 gate behavior. The first collection attempt omitted `PYTHONPATH`; the successful run used `PYTHONPATH=src:.`.
- `bash -n`: passed for both queue scripts.
- YAML parse and contract assertions: all four N1–N4 configs passed, each points to P3a@300 and its separate output directory.
- Existing cache/checkpoint metadata inspection was read-only. No generation, training or evaluation was launched.

The GPU inference path, actual Train101 completion, P3a checkpoint compatibility at runtime, and GPU/CPU peak resource use remain to be checked by the user's later manual smoke/cache runs. The generated probability tensors are ROI-sized float32 arrays (10 Image + 4 Prompt + P300 + PE); disk usage will therefore be substantial, though there is no 192³ high-dimensional feature tensor in this workflow.

## Commands for manual execution

From the repository root, generate the shared cache on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/prepare_p3a_refreshed_views.py --gpu-id 0 --devices 0  --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt
```

Or split the cases across two GPUs (run both commands in the same shell/session):

```bash
mkdir -p outputs/p3a_refreshed_views
CUDA_VISIBLE_DEVICES=0,1 python scripts/prepare_p3a_refreshed_views.py --gpu-id 0 --devices 0 1 --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt > outputs/p3a_refreshed_views/gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=0,1 python scripts/prepare_p3a_refreshed_views.py --gpu-id 1 --devices 0 1 --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt > outputs/p3a_refreshed_views/gpu1.log 2>&1 &
wait
```

Build candidates, then run the explicitly separate GT audit:

```bash
python scripts/prepare_p3a_refreshed_candidates.py
python scripts/audit_p3a_refreshed_candidates.py
```

Independent training commands (all start from P3a@300):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_p3a_refreshed_supervision.py --config configs/p3a_stage2_n1.yaml --method N1 --gpu-id 0 --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt
CUDA_VISIBLE_DEVICES=0 python scripts/run_p3a_refreshed_supervision.py --config configs/p3a_stage2_n2.yaml --method N2 --gpu-id 0 --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt
CUDA_VISIBLE_DEVICES=0 python scripts/run_p3a_refreshed_supervision.py --config configs/p3a_stage2_n3.yaml --method N3 --gpu-id 0 --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt
CUDA_VISIBLE_DEVICES=0 python scripts/run_p3a_refreshed_supervision.py --config configs/p3a_stage2_n4.yaml --method N4 --gpu-id 0 --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt
```

For queued execution after the candidate manifest is complete:

```bash
bash scripts/run_p3a_refreshed_gpu0.sh  # N1 → N3 on physical GPU 0
bash scripts/run_p3a_refreshed_gpu1.sh  # N2 → N4 on physical GPU 1
```

Optional one-case smoke (case is from Train101; this command was not run):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_p3a_refreshed_case.py --gpu-id 0 --case-id 0006410698 --checkpoint outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt
```

After experiments complete:

```bash
python scripts/summarize_p3a_refreshed_supervision.py
PYTHONPATH=src:. pytest -q tests/test_p3a_refreshed_supervision.py tests/test_p3a_stage2.py tests/test_p3a_directional_residual.py tests/test_p3a_rdf_recovery.py tests/test_lora.py tests/test_checkpoint.py
```
