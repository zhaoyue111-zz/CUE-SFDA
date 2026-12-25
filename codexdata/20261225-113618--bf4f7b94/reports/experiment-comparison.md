# Experiment comparison

Aggregate validation metrics exported by the Agent.

| Experiment | Method | Variant | Seed | Status | Dice | FN | FP | Precision | Recall | T2_W_Dice | T2_topk_Dice | TP | actual_switches | candidate_regions | case_count | changed_voxels | eligible_candidate_regions | empty_prediction | micro_Precision | micro_Recall | nonempty_zero_overlap | switched_regions_negative_gain | switched_regions_positive_gain | switched_regions_zero_gain |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| region42-s0 | cross-modal-consensus-reconstruction | region42_s0_preflight | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| region42-s0-1 | cross-modal-consensus-reconstruction | region42_s0_preflight_retry1 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| region42-s0-2 | cross-modal-consensus-reconstruction | region42_s0_preflight_retry2 | 42 | failed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| region42-s1-seed42 | cross-modal-consensus-reconstruction | region42_s1_local_switch | 42 | succeeded | 0.4057513981304881 | 75093 | 193643 | 0.39124690519667277 | 0.6161131398722275 | 0.4057513981304881 | 0.4057513981304881 | 98788 | 0 | 10615 | 44 | 0 | 5826 | 0 | 0.3378164421692639 | 0.5681356789988555 | 7 | 0 | 0 | 0 |
| region42-s2-seed42 | cross-modal-consensus-reconstruction | region42_s2_cross_modal_switch | 42 | succeeded | 0.4057513981304881 | 75093 | 193643 | 0.39124690519667277 | 0.6161131398722275 | 0.4057513981304881 | 0.4057513981304881 | 98788 | 0 | 10615 | 44 | 0 | 5826 | 0 | 0.3378164421692639 | 0.5681356789988555 | 7 | 0 | 0 | 0 |
