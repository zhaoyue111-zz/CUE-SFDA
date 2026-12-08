# Liver P3a + N1 hyperparameter search report

Test44 is used for hyperparameter selection and early stopping. Reported Test44 scores are model-selection results, not blind-test estimates.

## Search results

Stage1 experiments ranked: 21
Stage2 experiments ranked: 14

Stage1 best: {"method": "stage1", "config_id": "bce05_dice05_ema999", "experiment_dir": "/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/liver_n1/stage1_search/stage1b/bce05_dice05_ema999", "best_iteration": 30, "dice": 0.7335160601742481, "mIoU": 0.6038130791836269, "HD95": 37.797443904118055, "ASD": 9.540335304167288, "Precision": 0.7647496377085901, "Recall": 0.7475520456457705, "PredictedVolume_mm3": 1221943.4824387014, "EarlyStopReason": "test_dice_patience", "best_checkpoint": "/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/liver_n1/stage1_search/stage1b/bce05_dice05_ema999/checkpoints/best.pt", "PredictedVolumeChange_mm3": 29074.295184746617}

Stage2 best: {"method": "stage2", "config_id": "fn025", "experiment_dir": "/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/liver_n1/stage2_search/fn025", "best_iteration": 30, "dice": 0.7335160601742481, "mIoU": 0.6038130791836269, "HD95": 37.797443904118055, "ASD": 9.540335304167288, "Precision": 0.7647496377085901, "Recall": 0.7475520456457705, "PredictedVolume_mm3": 1221943.4824387014, "EarlyStopReason": "test_dice_patience", "best_checkpoint": "/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/liver_n1/stage2_search/fn025/checkpoints/best.pt", "PredictedVolumeChange_mm3": 29074.295184746617}

## Files

- `all_evaluation_curves.csv`: every recorded iteration and Train/Test/All/High/Low metrics.
- `stage1_ranking.csv` and `stage2_ranking.csv`: ranked configurations.
- `final_comparison.csv`: selected checkpoint metrics by group.
- `candidate_quality_summary.csv`: offline GT candidate audit when generated.
- `regional_comparison.csv`: selected-model changes in fixed P0 R0/UF0/UB0 regions when the optional Train101 regional audit has run.

The selection criterion is Test44 mean Dice; ties use finite HD95, ASD and absolute predicted-volume change from Zero-shot as secondary ordering. Candidate audit and regional diagnosis use GT only after predictions/candidates have been fixed.
