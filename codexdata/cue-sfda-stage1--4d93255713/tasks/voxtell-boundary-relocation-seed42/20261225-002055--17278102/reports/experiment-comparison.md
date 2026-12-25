# Experiment comparison

Aggregate validation metrics exported by the Agent.

| Experiment | Method | Variant | Seed | Status | Dice | asd_valid_cases | best_iteration | best_validation_dice | empty_ground_truth_cases | empty_prediction_cases | fn | fp | hd95_valid_cases | mean_dice | mean_iou | mean_miou | mean_precision | mean_recall | nonempty_tp_zero_cases | num_cases | tp |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| br0-d3-d4-d5 | BR0 | boundary_relocation_v1 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| br0-d3-d4-d5 | BR0 | boundary_relocation_v1_retry1 | 42 | succeeded | 0.34065737068790064 | 39.0 | 240 | 0.34065737068790064 | 0.0 | 5.0 | 76151.0 | 71310.0 | 39.0 | 0.34065737068790064 | 0.26299982008262984 | 0.6302298798674751 | 0.35409835259525085 | 0.49257902676502324 | 10.0 | 44.0 | 97730.0 |
| br1 | BR1 | boundary_relocation_v2_overlap | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| br1 | BR1 | boundary_relocation_v2_overlap_retry1 | 42 | succeeded | 0.34060304983091333 | 39.0 | 180 | 0.34060304983091333 | 0.0 | 5.0 | 76153.0 | 71309.0 | 39.0 | 0.34060304983091333 | 0.26292235714607737 | 0.6301912494751044 | 0.35402469782044527 | 0.4925779629196337 | 10.0 | 44.0 | 97728.0 |
| br1-d3-d4 | BR1 | boundary_relocation_v1 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| br1-d3-d4 | BR1 | boundary_relocation_v1_retry1 | 42 | succeeded | 0.34060334221914973 | 39.0 | 210 | 0.34060334221914973 | 0.0 | 5.0 | 76152.0 | 71309.0 | 39.0 | 0.34060334221914973 | 0.26292268833638754 | 0.6301914208579862 | 0.35402476821047046 | 0.4925783191911525 | 10.0 | 44.0 | 97729.0 |
