# Execution failure report

Accepted B0-B4 groups completed training and independent Validation44 best-checkpoint replay with train/evaluate codes 0/0. No OOM was recorded. B0 initial and retry1 failed before optimizer updates because `cue_sfda.data` was unavailable to the entry/assets process. Retry2 failed before updates because the EarlyStop best path escaped canonical LAB_DIR. Retry3 completed 110 updates with zero process codes, but null HD95/ASD fields failed the scheduler finite-value contract. B0_retry4 passed. The retry3 aggregate is exported separately as a failed attempt, not a sixth group.

The configured mail recipient had no conflict, but credential lookup returned `unavailable:Error` and the dispatcher was not running. No task-specific email send was confirmed. See `notification_status.json`.
