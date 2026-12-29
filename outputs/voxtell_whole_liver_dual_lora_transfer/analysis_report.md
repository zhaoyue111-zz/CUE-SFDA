# Whole Liver DWI: final experiment report

## Execution and provenance

All five groups completed training and independent Validation44 replay with train/evaluate exit codes 0. Every successful group recorded 100 or 110 optimizer updates, a complete validation curve, and distinct verified best/latest checkpoints. All used conda_env=voxtell, seed 42, the same Train101/Validation44 split (SHA-256 `1e56b0567b66779827427f4b74b3424c28e9e722d0a4f11081ea4114898f4d6f`), raw VoxTell initialization (SHA-256 `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470`), learning rate 1e-5, maximum 600 updates, and full Validation44 checks every 10 updates. GT was DWI/liver with foreground label 1. Training assets were label-free; selection and replay used only the predefined Validation44 development split. No independent test data were accessed.

## Results

| Group | Best step | Updates | Mean Dice | Median Dice | mIoU | Precision | Recall | Mean HD95 | Mean ASD | TP | FP | FN | Mean pred/GT volume | High21 Dice | Low23 Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 30 | 110 | 0.733352909 | 0.744991437 | 0.786709723 | 0.753824501 | 0.757778619 | 38.6078 | 9.7310 | 2639433 | 1229482 | 703202 | 1.057714 | 0.838157 | 0.637663 |
| B1 | 30 | 110 | 0.733368279 | 0.744954032 | 0.786711436 | 0.753637303 | 0.758015373 | 38.6362 | 9.7352 | 2640244 | 1231294 | 702391 | 1.058431 | 0.838100 | 0.637744 |
| B2 | 30 | 110 | 0.733110090 | 0.746431068 | 0.786795972 | 0.759370640 | 0.751431834 | 38.3013 | 9.6568 | 2616204 | 1172239 | 726431 | 1.037753 | 0.838900 | 0.636519 |
| B3 | 30 | 110 | 0.733129101 | 0.746420431 | 0.786801369 | 0.759169799 | 0.751696650 | 38.3259 | 9.6612 | 2617234 | 1174312 | 725401 | 1.038525 | 0.838872 | 0.636581 |
| B4 | 20 | 100 | 0.732998567 | 0.750716507 | 0.786956400 | 0.764795838 | 0.745790029 | 37.7865 | 9.5381 | 2597894 | 1123953 | 744741 | 1.018918 | 0.839665 | 0.635607 |

All groups had one empty prediction among the 44 cases. Mean HD95/ASD above are calculated from the 44 finite per-case values; the scheduler-facing validation.json intentionally keeps only finite aggregate scalar fields.

## Interpretation

The historical DWI_P_Split core transferred successfully as a runnable Dual-LoRA method, but its B0 best Dice (0.73335) is below the supplied Whole Liver zero-shot reference (0.740529) and current reference result (0.741073). The 0.76 research goal was not reached. B1's paired change is effectively zero. B2 lowers the predicted volume ratio and improves precision at the cost of recall, without stable Dice gain. B3 does not show complementary benefit. B4 lowers the volume ratio further and improves precision, but reduces recall and does not improve paired Dice reliably. High-quality cases have small positive mean differences for B2-B4, while Low23 decline; high- and low-quality cases do not improve together.

No added module has a stable overall Dice benefit in the current single-seed validation evidence. Keep B0 as the simplest transfer reference. B2/B4 can be retained only as documented precision/volume-control tradeoffs if that objective is explicitly preferred; do not describe them as Dice improvements.

## Stopping and failure record

The best point was early in every curve: step 30 for B0-B3 and step 20 for B4. Scheduler early stopping ended the runs at 100-110 updates; late-step Dice fell to 0.7123 (B0), 0.7123 (B1), 0.7182 (B2), 0.7181 (B3), and 0.7216 (B4). B0's initial attempts included missing `cue_sfda.data` (zero updates), an EarlyStop best-path contract failure (zero updates), and a legacy validation numeric contract rejection after 110 updates. The entry/compatibility and validation contracts were repaired; B0_retry4 passed. B1-B4 completed without stage errors. No OOM was recorded.

The historic Liver Cancer run-specific resolved configuration, checkpoint, and logs were not available for verification; the migration audit documents that limit. All group logs report the same `voxtell` environment. Scheduler commands used GPU 0 for their model subprocesses; the record does not establish two-GPU concurrent execution, and this report makes no GPU-utilization claim.

## Checkpoints and files

Best and latest checkpoint paths and SHA-256 hashes are in `checkpoint_verification.json`; every best checkpoint was reloaded and independently evaluated on all 44 Validation44 cases. Detailed per-case rows are in `per_case_comparison.csv` and `case_diagnostics/`; these are local research diagnostics and are excluded from the public aggregate artifact map.

This report and aggregate files are under `outputs/voxtell_whole_liver_dual_lora_transfer/`. Notification and Git push outcomes are recorded separately in `notification_status.json` and the repository history.

## Statistical and notification status

The four prespecified paired comparisons were also tested with two-sided Monte Carlo sign-flip permutation tests (100,000 draws per comparison; Holm correction across four). None rejected a zero mean paired difference at familywise alpha 0.05; all bootstrap intervals cross zero. This single-seed Validation44 evidence is exploratory and does not establish equivalence. See `hypothesis_testing.md` and `.json`.

The detailed task completion report was submitted through the existing Codex Lab SMTP/keyring module and accepted by the SMTP server at 2026-12-29 04:42:49 UTC. The scheduler terminal notice was also accepted at 04:37:10 UTC. SMTP acceptance confirms server acceptance, not inbox delivery or reading. `notification_status.json` records both event IDs without storing the recipient address or credential.

## GitHub publication

The code and aggregate results were pushed to `cross-modal-consensus-reconstruction` at commit `378f574e`: https://github.com/zhaoyue111-zz/CUE-SFDA/commit/378f574e.
