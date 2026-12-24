# Experiment comparison

Aggregate validation metrics exported by the Agent.

| Experiment | Method | Variant | Seed | Status | Dice | asd_valid_cases | best_iteration | best_validation_dice | empty_ground_truth_cases | empty_prediction_cases | fn | fp | hd95_valid_cases | mean_dice | mean_iou | mean_miou | mean_precision | mean_recall | nonempty_tp_zero_cases | num_cases | tp |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a0-lora-seed-42 | A0 | cross_modal_consensus_v1 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| a0-lora-seed-42-retry1 | A0 | single_dice_v1_retry1 | 42 | succeeded | 0.3416187655581098 | 43.0 | 20 | 0.3416187655581098 | 0.0 | 1.0 | 67265.0 | 112421.0 | 43.0 | 0.3416187655581098 | 0.26520210694990376 | 0.6310891244885038 | 0.32658885019793416 | 0.5254436489338493 | 13.0 | 44.0 | 106616.0 |
| a1-w-seed-42 | A1 | cross_modal_consensus_v1 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| a1-w-seed-42-retry1 | A1 | single_dice_v1_retry1 | 42 | succeeded | 0.3425195281206311 | 43.0 | 10 | 0.3425195281206311 | 0.0 | 1.0 | 61368.0 | 105978.0 | 43.0 | 0.3425195281206311 | 0.2657960220088545 | 0.6314700733104064 | 0.3304578088646035 | 0.5366730812161196 | 12.0 | 44.0 | 112513.0 |
| a2-seed-42 | A2 | single_dice_v1_retry1 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| a2-seed-42-oom | A2 | single_dice_v1_retry2 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| a3-seed-42 | A3 | single_dice_v1_retry1 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| a3-seed-42-oom | A3 | single_dice_v1_retry2 | 42 | succeeded | 0.34199188181010026 | 43.0 | 10 | 0.34199188181010026 | 0.0 | 1.0 | 61805.0 | 105603.0 | 43.0 | 0.34199188181010026 | 0.26520973273033377 | 0.6311791449264651 | 0.3312426437207493 | 0.5349020313468859 | 12.0 | 44.0 | 112076.0 |
