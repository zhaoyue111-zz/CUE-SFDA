# Correct tumor GT run

## Scope

The previous run remains intact as an issue record. This new run evaluates Validation44 against `/data/hilab/datasets/WCH_MRI145/DWI/labels`, `label_value: 1`. No E1, B1, or B2 training is scheduled.

## GT verification

Cases 0032500938 and 0033330770 were read through both the historical correct P3a evaluation configuration and the new Local Dice configuration. Both use `DWI/labels`, label 1, and the same reoriented geometry as the image. The cases have respectively 10,270 and 140 tumor voxels; their `DWI/liver` masks have 69,577 and 44,506 voxels. The two masks are not interchangeable.

The per-case comparison is recorded in `gt_contract.json`.

## Retained checkpoint reevaluation

The new correct-GT table is in `legacy_reevaluation_report/legacy_reevaluation_report.md`; the CSVs contain 15 model/checkpoint rows and 660 per-case rows. The original VoxTell result is mean Dice 0.283467, precision 0.369360, recall 0.336400, mean predicted volume 33,201.9 mm³, and 13 empty predictions.

All retained W, B0, E1, B1-control, and B1 best/latest checkpoints were rescored. These checkpoints were selected under the wrong organ-mask GT, so rescored `best` rows are not correct-GT-selected best checkpoints. Only `best.pt` and `latest.pt` remain; a full correct-GT validation curve cannot be recovered. The old B1 results also carry the feature-pooling implementation defect and are not route evidence.

## Code and protocol changes

- `configs/local_dice_research/base.yaml` uses explicit tumor GT and a new output root.
- `train.py` rejects missing GT configuration, initializes `latest.pt` at step 0 for recoverability, uses Validation44 tumor Dice for selection, and records whether stopping followed patience or the iteration limit.
- New raw reliability assets are bound to per-case generation metadata and written under this directory. The 101 existing raw probability files were checked against Train101 and the recorded VoxTell checkpoint path, size, and modification time.
- W-best views and R/U/candidates are restricted to Train101. Their reliability blend is checked against the actual input manifest; the specified image/prompt/cross weights are 0.2/0.8/0.
- Stage W retains its reliable-foreground gate. B0 allows legal FN/FP candidates to contribute when reliable foreground is absent and skips only patches with neither source of supervision. Its reliable-region loss is constructed once, avoiding the previous duplicate unused loss graph.
- Reference and query feature pooling now preserve channels and average only across masked spatial positions.
- `run_provenance.json` records the current source hashes and bindings; `stage_w_source_snapshot.json` preserves the code and cache hashes used by the running Stage W process. The final provenance will be refreshed after B0.

## Checks

`tests/test_local_dice_gt_fixes.py` and `tests/test_p3a_refreshed_supervision.py`: 18 passed. Python compilation checks passed. Two-case GT geometry and label checks passed. The 44 per-case records from Stage W step 0 match the independent raw-model reevaluation exactly. Restore-only checks on W latest at step390 and B0 latest at step180 passed for student LoRA, EMA, optimizer, scaler, all RNGs, and iteration; see `stage_w_restore_smoke.json` and `B0_restore_smoke.json`. Raw Local Dice reliability retains 75.5114% of foreground and 99.7667% of background valid ROI voxels when pooled across Train101; case-macro rates are 57.5644% and 99.7690%. W-best reliability retains 78.3267% of foreground and 99.5885% of background voxels when pooled; case-macro rates are 67.4940% and 99.5997%. These rates use valid ROI only; padding is excluded.

## Queue status

`w_b0_queue.json` completed raw assets → Stage W → W-best Train101 assets → B0. Stage W used at most 1,000 steps and stopped by patience at step 390. W-best was step 240, Dice 0.341754; latest was step 390, Dice 0.320706. There were 309 successful optimizer updates, 81 skipped iterations with no valid reliable-foreground patch, and no candidate-only updates. The step-0 per-case metrics matched raw VoxTell for all 44 cases; mean Dice was 0.283467. W-best Train101 views, Local Dice reliability and shared caches passed the source/configuration checks in `wbest_cache_validation.json`. B0 started from W-best with a fresh optimizer, used at most 700 steps, and stopped by patience at step 180. B0-best was step 30, Dice 0.344393; latest was step 180, Dice 0.210704. It had 176 successful optimizer updates, 4 skipped steps, and 113 candidate-only effective patches. No E1/B1/B2 training ran; legacy E1/B1 checkpoints were rescored only. The new per-case and summary results are in `correct_gt_run_per_case.csv` and `correct_gt_run_summary.csv`. The old checkpoint rescoring table remains separate under `legacy_reevaluation_report/`. `run_provenance.json` records config, split, code, cache, and checkpoint hashes.
