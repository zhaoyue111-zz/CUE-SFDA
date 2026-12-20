# Research report

Incomplete contract: ablation, evaluation, export, export:ablation, export:failure_analysis, export:final_report, export:hypothesis_testing, failure_analysis, final_report, hypothesis:H_candidate_interval_directional_abstention, hypothesis:H_prompt_leave_one_out_uniform, hypothesis_testing, matrix, training_execution

Negative results and failed attempts are retained; mechanisms remain unverified without evidence.

## local_dice_mechanisms_P0_cross_prompt_uniform_seed42
Status: failed
Attempt 1: failed
{"error": "code_bug", "codes": {"train": 1}}
{"missing": ["actual_config", "curve", "validation", "checkpoints", "sample_metrics", "actual_budget", "diagnostics"], "facts": [], "unresolved": ["configuration mismatch: method", "configuration mismatch: seed", "configuration mismatch: dataset_split_hash", "configuration mismatch: initialization_hash", "configuration mismatch: training_budget", "full training curve missing", "effective optimizer steps below planned budget", "formal training stage did not complete successfully", "no real optimizer update was evidenced", "independent evaluation evidence is missing"], "post_initialization_peak": null, "evidence": "analysis.json", "causal_claims": [], "hypothesis_status": "unverified", "execution_evidence": {"formal_training_completed": false, "optimizer_updates": 0, "optimizer_update_evidenced": false, "independent_evaluation_completed": false, "stage_codes": {"train": 1}, "stages": ["train", "evaluate"], "validation_path": "/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/task/20261219-234401--40b559ab/experiments/p0-teacher--69cdad5208593b4c/attempt-001/validation.json", "validation": null, "evidence_file": "/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/task/20261219-234401--40b559ab/experiments/p0-teacher--69cdad5208593b4c/attempt-001/execution_evidence.json"}, "summary": {"metric": "Dice", "direction": "max", "evidence": [], "curve_complete": false}}

## local_dice_mechanisms_I1_interval_seed42
Status: failed
Attempt 1: failed
{"error": "code_bug", "codes": {"train": 1}}
{"missing": ["actual_config", "curve", "validation", "checkpoints", "sample_metrics", "actual_budget", "diagnostics"], "facts": [], "unresolved": ["configuration mismatch: method", "configuration mismatch: seed", "configuration mismatch: dataset_split_hash", "configuration mismatch: initialization_hash", "configuration mismatch: training_budget", "full training curve missing", "effective optimizer steps below planned budget", "formal training stage did not complete successfully", "no real optimizer update was evidenced", "independent evaluation evidence is missing"], "post_initialization_peak": null, "evidence": "analysis.json", "causal_claims": [], "hypothesis_status": "unverified", "execution_evidence": {"formal_training_completed": false, "optimizer_updates": 0, "optimizer_update_evidenced": false, "independent_evaluation_completed": false, "stage_codes": {"train": 1}, "stages": ["train", "evaluate"], "validation_path": "/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/task/20261219-234401--40b559ab/experiments/i1--9007beace893ee45/attempt-001/validation.json", "validation": null, "evidence_file": "/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/task/20261219-234401--40b559ab/experiments/i1--9007beace893ee45/attempt-001/execution_evidence.json"}, "summary": {"metric": "Dice", "direction": "max", "evidence": [], "curve_complete": false}}

## Hypothesis decisions
{}
