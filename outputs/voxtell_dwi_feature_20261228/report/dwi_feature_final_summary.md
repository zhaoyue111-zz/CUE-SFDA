# DWI local relative-feature final summary

Best checkpoints were selected only by their own Validation44 trajectory and then independently reloaded.
Feature scores are ranking evidence, not probabilities.

| Group | Step | All Dice | High 23 | Low 21 | Empty 13 | Low nonempty | Top-K Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| DWI_Split_Feature | 210 | 0.3835 | 0.5338 | 0.2190 | 0.1311 | 0.3618 | 0.3238 |
| DWI_Split_Feature_Conflict | 210 | 0.3834 | 0.5338 | 0.2187 | 0.1306 | 0.3619 | 0.3238 |

- Feature score AUROC/AUPRC macro: 0.8701651894176619 / 0.29775959008488784
- Split-best missed low case IDs: 0000661245.nii.gz, 0001547059.nii.gz, 0014578613.nii.gz, 0018104483.nii.gz, 0018430796.nii.gz, 0018900524.nii.gz, 0021111082.nii.gz, 0032854647.nii.gz
- Report JSON: `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/voxtell_dwi_feature_20261228/report/dwi_feature_final_summary.json`
