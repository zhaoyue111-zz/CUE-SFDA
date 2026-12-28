# DWI local relative-feature diagnostics

Validation44 was opened only after the Train101 case-held-out head and thresholds were sealed.
Feature scores are ranking evidence, not probabilities.

- Feature cache SHA256: `bae623a34c351829af4e4e1d5a158dc98603e6393f5a0d80ebbffce66d408392`
- AUROC (macro): 0.8701651894176619
- AUPRC (macro): 0.29775959008488784
- Fixed historical Split-best low hit/missed groups: 13/8
- Candidate-coverage preflight: `{"candidate_cases_in_reference_sequence": ["0000503556.nii.gz", "0001439686.nii.gz", "0001679853.nii.gz", "0002265234.nii.gz", "0002453066.nii.gz", "0004918328.nii.gz", "0006410698.nii.gz", "0007059954.nii.gz", "0009011272.nii.gz", "0009772348.nii.gz", "0009818705.nii.gz", "0010325750.nii.gz", "0011024068.nii.gz", "0011295982.nii.gz", "0014186880.nii.gz", "0015743530.nii.gz", "0015978449.nii.gz", "0016011685.nii.gz", "0017174204.nii.gz", "0017224470.nii.gz", "0017405680.nii.gz", "0017452826.nii.gz", "0018022330.nii.gz", "0018199637.nii.gz", "0018289026.nii.gz", "0018290394.nii.gz", "0018689853.nii.gz", "0018806748.nii.gz", "0019218185.nii.gz", "0019227930.nii.gz", "0019873347.nii.gz", "0032229283.nii.gz", "0032540537.nii.gz", "0032710370.nii.gz", "0033235247.nii.gz", "0033655986.nii.gz", "0033923781.nii.gz"], "expected_auxiliary_calls_with_historical_optimizer_step": 131, "expected_auxiliary_update_calls": 131, "expected_conflict_screening_calls": 118, "expected_positive_auxiliary_calls": 125, "initial_empty_negative_candidate_case_count": 0, "initial_empty_negative_candidate_voxels": 0, "initial_empty_positive_candidate_case_count": 8, "initial_empty_positive_candidate_voxels": 203, "initial_empty_uncertain_voxels": 1193508, "initial_empty_validation_case_count": 13, "low_quality_train_case_count": 42, "low_quality_train_negative_candidate_case_count": 15, "low_quality_train_negative_candidate_voxels": 1697, "low_quality_train_positive_candidate_case_count": 36, "low_quality_train_positive_candidate_voxels": 1112, "low_quality_train_positive_reliable_background_overlap_voxels": 633, "low_quality_train_uncertain_voxels": 3136228, "reference_sampling_sequence_rows": 330}`

## Full valid space

| Group | n | Positive candidate cases | Positive candidate recall | Top-K raw Dice | Top-K Split Dice | Top-K feature Dice |
|---|---:|---:|---:|---:|---:|---:|
| all | 44 | 35 | 0.0043 | 0.2765 | 0.4011 | 0.1692 |
| high_quality | 23 | 20 | 0.0057 | 0.4570 | 0.5272 | 0.2665 |
| low_quality | 21 | 15 | 0.0027 | 0.0789 | 0.2630 | 0.0627 |
| initial_empty_13 | 13 | 8 | 0.0010 | 0.0050 | 0.2100 | 0.0223 |
| low_initially_nonempty | 8 | 7 | 0.0056 | 0.1989 | 0.3491 | 0.1283 |
| split_best_fixed_missed_8 | 8 | 4 | 0.0000 | 0.0003 | 0.0000 | 0.0084 |
| split_best_fixed_hit_13 | 13 | 11 | 0.0044 | 0.1272 | 0.4248 | 0.0961 |
## Predicted liver space

| Group | n | Positive candidate cases | Positive candidate recall | Top-K raw Dice | Top-K Split Dice | Top-K feature Dice |
|---|---:|---:|---:|---:|---:|---:|
| all | 44 | 35 | 0.0107 | 0.2833 | 0.3289 | 0.2337 |
| high_quality | 23 | 20 | 0.0093 | 0.4673 | 0.4875 | 0.3667 |
| low_quality | 21 | 15 | 0.0122 | 0.0818 | 0.1552 | 0.0881 |
| initial_empty_13 | 13 | 8 | 0.0157 | 0.0060 | 0.0928 | 0.0476 |
| low_initially_nonempty | 8 | 7 | 0.0065 | 0.2050 | 0.2565 | 0.1538 |
| split_best_fixed_missed_8 | 8 | 4 | 0.0000 | 0.0000 | 0.0000 | 0.0031 |
| split_best_fixed_hit_13 | 13 | 11 | 0.0197 | 0.1321 | 0.2507 | 0.1404 |
