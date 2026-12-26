# Research report

Incomplete contract: ablation, evaluation, export, export:ablation, export:failure_analysis, export:final_report, export:hypothesis_testing, failure_analysis, final_report, hypothesis:H_LD_LOW_BRANCH_TIMING, hypothesis_evidence:H_LD_LOW_BRANCH_TIMING, hypothesis_testing, matrix, training_execution

Negative results and failed attempts are retained; mechanisms remain unverified without evidence.

## cross_modal_consensus_reconstruction_LD-Joint_seed42
Status: failed
Attempt 1: failed
{"error": "code_bug"}
{}

## cross_modal_consensus_reconstruction_LD-Staged_seed42
Status: failed
Attempt 1: failed
{"error": "code_bug"}
{}

## Hypothesis decisions
{"H_LD_LOW_BRANCH_TIMING": {"id": "H_LD_LOW_BRANCH_TIMING", "statement": "在其他训练条件固定时，从第 1 次病例迭代启用低置信 N1 纠错分支，相较于前 210 次仅训练可靠区，可能改变预测扩张轨迹及各自最佳 Validation44 Dice。", "comparison": "LD-Joint versus LD-Staged", "selection_split": "validation", "status": "unverified", "evidence": ["scripts/voxtell_dual/train_group.py", "src/cue_sfda/engine/local_dice_training.py", "experiments/ld-joint-1--5d89ab8bfc9db202/attempt-001/diagnostics.json", "experiments/ld-staged-211--02e09a6e4210ddff/attempt-001/diagnostics.json"]}}
