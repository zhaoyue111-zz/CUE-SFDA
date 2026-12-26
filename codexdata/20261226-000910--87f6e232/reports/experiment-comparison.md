# Experiment comparison

Aggregate validation metrics exported by the Agent.

| Experiment | Method | Variant | Seed | Status | best_iteration | best_validation_dice | empty_prediction_cases | fn | fp | mean_asd | mean_dice | mean_foreground_iou | mean_hd95 | mean_iou | mean_miou | mean_precision | mean_predicted_volume_mm3 | mean_recall | nonempty_tp_zero_cases | num_cases | predicted_voxels | tp |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ld-joint-1 | cross_modal_consensus_reconstruction | LD-Joint | 42 | succeeded | 240 | 0.35343670009873845 | 2 | 76034 | 76487 |  | 0.35343670009873845 | 0.27535314356169016 |  | 0.27535314356169016 | 0.6363593483543999 | 0.3643506097417247 | 65720.87849844346 | 0.49869264107279765 | 12 | 44 | 174334 | 97847 |
| ld-staged-211 | cross_modal_consensus_reconstruction | LD-Staged | 42 | succeeded | 300 | 0.3543692663630143 | 0 | 63057 | 133083 | 46.88256761158343 | 0.3543692663630143 | 0.27035733063712314 | 98.44377016853981 | 0.27035733063712314 | 0.6335010976885209 | 0.327347400735901 | 101475.19035831344 | 0.5674684016901538 | 10 | 44 | 243907 | 110824 |
