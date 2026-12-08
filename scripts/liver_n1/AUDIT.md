# Liver N1 implementation audit

## Scope and execution boundary

Implemented Liver adaptation, bounded Stage1/Stage2 search, cache preparation, resume-aware runners and result summaries. No Stage1/Stage2 training, model inference, full cache generation or experiment queue was started in this code task. The `--dry-run` validation only printed commands and checked the static data environment.

## Historical review

The existing P3a reference uses 192³ patches, sliding-window step 0.5, threshold 0.5, seed 42, 10 Image views and 4 Prompt views. The Stage2 N1 method keeps the old fixed reliable mask and direction-consensus/Otsu candidate construction; it only takes P0 U0 from the Liver cache and determines direction from P_best.

The inspected Liver expansion-control configs use `whole liver` or `liver`, LoRA rank 8 / alpha 16, text-projection plus final-mask-projection linear adapters, learning rate 1e-5, balanced BCE, BCE/Dice weights 1, validation every 50, patience 10, and a 2,000-iteration budget. Those runs used CSS semantic-subspace High selection and Dynamic-hard Low supervision, not P3a+N1. Their documented outcome was early Dice decline with precision loss, recall increase and foreground expansion. Their algorithm, task caches and checkpoints are not imported here. The new bounded search therefore concentrates on the P3a BCE balance/weights, LR, LoRA target modules and EMA controls, then N1 Low/FN/FP weights.

## Liver data verification

- Split JSON: `/data/hilab/datasets/WCH_MRI145/DWI/split.json`, with Train101 and Test44.
- Images: `/data/hilab/datasets/WCH_MRI145/DWI/images`.
- Liver GT: `/data/hilab/datasets/WCH_MRI145/DWI/liver`; a sample mask contains labels 0 and 1, and the configured evaluation label is 1.
- The dry-run environment check verified all 145 image/GT filenames and hashed the original VoxTell checkpoint.
- `nvidia-smi` reported two GPUs with 11,264 MiB each (7 MiB and 369 MiB used at the final dry-run check). Training peak memory was not measured.

## Method and controls

- Each Stage1 trial starts from the same raw VoxTell source checkpoint. LoRA alpha/rank stays 2; rank 4 uses alpha 8 and rank 8 uses alpha 16. Existing decoder QKV LoRA remains fixed; the target ablation changes the two linear projection families.
- `balance_high_bce`, BCE/Dice weights, learning rate, LoRA target modules/rank, EMA decay and successful-step EMA interval are consumed by the actual P3a runtime/loss path. Default P3a Balanced BCE behavior remains unchanged when the config does not opt into the Liver search path.
- The 59/42 partition is derived from P0 Liver view confidence and empty-prediction gating and is used only to label evaluation groups. Training still samples uniformly over Train101.
- Stage2 P_best views are generated with the restored selected LoRA enabled. Their contract records checkpoint SHA256 and iteration, prompt order, view config and PE/Otsu versions. N1 uses P0 R0/U0 with P_best direction and the existing directional consensus/Otsu algorithm.
- Candidate GT auditing and R0/UF0/UB0 error-change auditing are offline steps after masks/checkpoints have been fixed. They are not imported by training.
- Test44 drives checkpoint selection and early stopping; resulting Test44 values are model-selection scores, not blind-test estimates.

## Validation performed

- `python -m py_compile` passed for the modified engines, cache tools, search scripts and new tests.
- `bash -n scripts/liver_n1/run_search.sh` passed.
- `PYTHONPATH=src pytest -q tests/test_p3a_refreshed_supervision.py tests/test_p3a_stage2.py tests/test_losses.py tests/test_liver_n1_search.py`: **28 passed**.
- Dry-run expanded 13 Stage1-A configs, printed independent per-GPU commands, checked the Train101/Test44 image and GT files, and reported the raw checkpoint hash. Configuration validation loaded 28 base/generated configs through `load_config`; `source_views.yaml` was separately YAML-parsed and its prompt order checked because the image benchmark consumes that file directly rather than through `load_config`. Fourteen Stage2 trial configs were confirmed.
- Dry-run GPU query confirmed the two visible devices and did not allocate model memory.

## Remaining verification and risk

- Real P3a/N1 forward/backward, end-to-end checkpoint resume, GPU peak memory and full-volume distance metrics remain unverified because the task prohibited model execution.
- The target is a 4B text encoder plus a 192³ 3D model on 11 GiB GPUs. The scheduler uses no more than one training process per GPU, but actual peak training memory must be checked when manually starting a trial.
- Stage2 view generation and the selected-model regional report each perform full Train101 inference when the user runs the pipeline. They are implemented but intentionally not executed here.

## Follow-up startup fixes

- `prepare_partition.py` now inserts the repository `src/` directory into `sys.path` before importing `cue_sfda`, so it works when launched directly by the search orchestrator's selected Python executable.
- Stage2 now checks the supplied Stage1 checkpoint/configuration paths, or the full-search Stage1 selection and copied best files, before loading a checkpoint. Missing Stage1 outputs produce an actionable error instead of a lower-level `torch.load` failure.
- Validation after these fixes: `prepare_partition.py --help` imports successfully, Python compilation and `bash -n` pass, the focused pytest suite remains **28 passed**, and a no-model Stage2 invocation with a deliberately missing checkpoint fails early with the expected Stage1 checkpoint message. No training, inference, or cache generation was started.
- Candidate audit follow-up: `audit_candidates.py` originally indexed the 3D padded `n1_fn`/`n1_fp` cache as if it had a leading channel axis. The audit now validates candidate/P0 ROI metadata and padded dimensions, then crops with the ROI slices. Re-running the offline Train101 GT audit completed successfully and wrote 202 rows (101 cases × FN/FP); no model inference or training ran.
- Stage2 invocation follow-up: the explicit `--mode stage2` path now copies the iteration loaded from the selected Stage1 checkpoint into the selection record consumed by config generation, and checks any recorded iteration against the checkpoint. Stage2 `--dry-run` with the current best checkpoint successfully planned all 14 configurations at K=30 without starting inference or training.
