# Liver prompt transfer on historical Validation44 (exploratory)

> This cohort is not an independent test set. The configured `test_cases` are the historical Validation44 and were used for development/model selection. Results below are exploratory.

## Frozen inference setup

- Cases: 44 from `split.json:test_cases` (historical Validation44).
- Prompt: exactly one text prompt, `liver`; no prompt fusion.
- Threshold: 0.5; no test-time tuning or postprocessing search.
- Selected checkpoint: `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001/checkpoints/best.ckpt` (step 300, recorded Validation44 Dice 0.401109584).
- Checkpoint SHA256: `348d115d3a86a0aac771fed06fec1ec31129745b345d941b1c470f214c11a243`.
- Raw VoxTell base checkpoint: `/home/ubuntu/zy/pythoncode/sfda/VoxTell_from_disk/model/checkpoint_final.pth`.
- Base SHA256: `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470`.
- Complete dual-LoRA state loaded: Base tensors 80, Recovery tensors 80; per-case frozen quality route is preserved.
- Liver GT preflight: 44 present, label encoding [0, 1], image/GT geometry matched for all cases.
- Predictions use the project sliding-window, normalization, crop/pad, sigmoid and native-grid restoration path. The prompt/output contract enforces one batch and one foreground prompt channel.
- Metrics were computed only after inference from independently reloaded NIfTI prediction masks. They did not affect model, threshold, or postprocessing choices.

## Adapted model metrics

- Mean Dice: 0.741670; median Dice: 0.747518.
- Mean mIoU: 0.789919; mean precision: 0.773693; mean recall: 0.763698.
- Mean HD95: 38.76211743992719 mm (44 defined, 0 undefined).
- Mean ASD: 9.809671131088207 mm (44 defined, 0 undefined).
- Empty predictions: 0/44; volume over/under-segmentation cases: 24/20.
- Pooled predicted/GT liver volume ratio: 1.144482; extrahepatic FP voxels: 1195892; missed liver voxels: 712940.

## Raw VoxTell comparison

- Raw mean Dice: 0.732767; adapted minus raw: 0.008903.
- Raw mean recall: 0.739780; adapted minus raw: 0.023918.
- Raw mean precision: 0.770762; adapted minus raw: 0.002931.
- Both predictions used the same 44 images, `liver` prompt, preprocessing, sliding-window settings, threshold, native-space writer and GT evaluation.
- These paired numbers describe transfer on the reused Validation44 cohort and do not establish independent generalization.

## Per-case inspection

- Best Dice: `0032500938.nii.gz` (0.936484).
- Lowest Dice: `0017078538.nii.gz` (0.290584).
- Visualizations show GT contours in green, adapted prediction contours in red and raw VoxTell contours in blue, with physical aspect ratios from image spacing. Selected roles: `0017078538.nii.gz`: undersegmentation, lowest_dice; `0021111082.nii.gz`: oversegmentation; `0032500938.nii.gz`: best_dice.
- Red contours outside green are extrahepatic false positives; green contours without red are missed liver. Review the saved overlays for contour integrity and localized misses.

## Outputs

- `config_snapshot.yaml`, `test_case_list.json`, `metrics_per_case.csv`, `metrics_summary.json`.
- Adapted masks: `prediction/`; raw baseline masks: `baseline_raw/prediction/`.
- Overlays: `visualizations/`; full log: `logs/inference.log`.
- Reload verification record: `metrics_summary.json` (`prediction_reload_verified=true`).
