# Retained-model reevaluation under tumor GT

Evaluation: Validation44, `DWI/labels`, label 1. Old CSVs were not read or reused.
Legacy checkpoints were originally selected against the organ mask `DWI/liver`; rescored rows below are not correct-GT-selected best checkpoints.
Only retained `best.pt` and `latest.pt` files were available, so a full correct-GT selection curve cannot be reconstructed.
Legacy B1 rows also contain the feature-pooling implementation defect and are retained for issue documentation, not as a final route conclusion.

| Model/checkpoint | Saved step | Dice | Precision | Recall | Predicted volume (mm³) | Empty predictions |
|---|---:|---:|---:|---:|---:|---:|
| raw_voxtell | — | 0.283467 | 0.369360 | 0.336400 | 33201.9 | 13 |
| legacy_wrong_gt_stage_w_best_rescored | 390 | 0.320586 | 0.284103 | 0.577288 | 158903.7 | 0 |
| legacy_wrong_gt_stage_w_latest_rescored | 540 | 0.340573 | 0.302770 | 0.579661 | 139487.4 | 0 |
| legacy_wrong_gt_B0_best_rescored | 60 | 0.231723 | 0.191132 | 0.746999 | 455308.1 | 0 |
| legacy_wrong_gt_B0_latest_rescored | 210 | 0.198953 | 0.165570 | 0.742855 | 522058.7 | 0 |
| legacy_wrong_gt_E1_best_rescored | 60 | 0.231519 | 0.190899 | 0.747329 | 456084.7 | 0 |
| legacy_wrong_gt_E1_latest_rescored | 180 | 0.203073 | 0.169538 | 0.742396 | 536033.6 | 0 |
| legacy_wrong_gt_B1_control_005_best_rescored | 60 | 0.232927 | 0.192182 | 0.747028 | 453947.9 | 0 |
| legacy_wrong_gt_B1_control_005_latest_rescored | 180 | 0.206980 | 0.173517 | 0.737553 | 516960.1 | 0 |
| legacy_wrong_gt_B1_005_best_rescored | 60 | 0.237743 | 0.197097 | 0.743156 | 438869.9 | 0 |
| legacy_wrong_gt_B1_005_latest_rescored | 180 | 0.214268 | 0.178392 | 0.735057 | 488404.2 | 0 |
| legacy_wrong_gt_B1_control_010_best_rescored | 60 | 0.235094 | 0.194395 | 0.744797 | 447335.9 | 0 |
| legacy_wrong_gt_B1_control_010_latest_rescored | 180 | 0.209515 | 0.176151 | 0.733030 | 502765.2 | 0 |
| legacy_wrong_gt_B1_010_best_rescored | 60 | 0.237742 | 0.197108 | 0.743169 | 438996.3 | 0 |
| legacy_wrong_gt_B1_010_latest_rescored | 180 | 0.213818 | 0.177992 | 0.735502 | 490817.0 | 0 |
