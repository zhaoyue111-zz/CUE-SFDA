# Hierarchical uncertainty stability improvement

Source plan: `../../task_old.md` (updated 2026-11-27). New arms independently initialize from the frozen VoxTell source checkpoint and use the 101/44 split, seed42, 192³ patches, LoRA rank8, M3-discount objective, cases-per-optimizer-step=2, fixed version-0 consensus, fixed PE, initial image confidence, no dynamic refresh and a 2,000-iteration budget. GT is used only by the existing validation pipeline.

## Phase A1: learning-rate stability

To isolate learning rate, first run a no-refresh LR=1e-5 control and LR=5e-6 concurrently. LR=1e-6 follows when a GPU is free. Both have validation/checkpoint cadence 50 and patience-based early stopping disabled. Their version-0 cache arrays are hard-linked to the immutable M3-discount frozen-source cache; output roots and mutable metadata are isolated. Review consecutive Dice, foreground volume, Precision/Recall, effective optimizer updates and gradient contributions. Do not stop on one isolated validation decline.

| Arm | LR | GPU | Status |
|---|---:|---:|---|
| A1 no-refresh control | 1e-5 | 0 | stopped at 600: sustained expansion |
| A1 reduced LR | 5e-6 | 1 | training (900; latest validation 900) |
| A1 reduced LR | 1e-6 | 0 | training (250; latest validation 250) |

Prior results remain in `analysis/hierarchical_dynamic/REPORT.md`.


## Execution log

- 2026-11-27 13:43 Asia/Shanghai: started LR=1e-5 no-refresh control on physical GPU0 (PID 3424799, session 67465) and LR=5e-6 on physical GPU1 (PID 3424798, session 15295).
- Both loaded the same 101-case version-0 cache and source model; zero-shot validation is running. GPU utilization after model load was 78% / 70% with ~6.1 / 6.5 GiB used.


### Iteration 50

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.285705 | 0.219443 | 2270.2 | 13 | 0.3670 | 0.3411 | 19 | 6 | 11/0 | 1024 |
| A1_lr5e-6 | 0.284413 | 0.218401 | 2246.2 | 13 | 0.3680 | 0.3386 | 19 | 6 | 11/0 | 1024 |

Both arms match the common zero-shot baseline at Dice=0.283467. Lowering LR from 1e-5 to 5e-6 changes Dice by -0.001292 at iteration50 and reduces predicted volume by only 24 voxels; this checkpoint does not yet distinguish stability. Non-finite High gradients reached 11 in both arms, with GradScaler reduced to 1024; training continues because this is an early checkpoint and no sustained post-refresh collapse has been observed.


### Iteration 100

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.291327 | 0.223780 | 2390.8 | 12 | 0.3593 | 0.3533 | 42 | 8 | 12/0 | 512 |
| A1_lr5e-6 | 0.286505 | 0.220058 | 2287.8 | 13 | 0.3622 | 0.3428 | 42 | 8 | 12/0 | 512 |

At iteration100, LR=1e-5 control Dice=0.291327 and mean predicted volume=2390.8; LR=5e-6 Dice=0.286505 and volume=2287.8. Both are above zero-shot Dice 0.283467, while the lower LR gives slightly lower volume but 0.00482 lower Dice. Both have 42 optimizer steps/100, 8 AMP-skipped accumulation batches, 12 High non-finite gradients, and scaler=512. No LR selection is made from this early point; continue reviewing longer trajectories.


### Iteration 150

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.301541 | 0.230222 | 2513.9 | 11 | 0.3740 | 0.3662 | 66 | 9 | 13/0 | 256 |
| A1_lr5e-6 | 0.288964 | 0.221887 | 2340.1 | 12 | 0.3596 | 0.3477 | 67 | 8 | 12/0 | 512 |

At iteration150, the LR=1e-5 control Dice is 0.301541, while LR=5e-6 is 0.288964. The smaller LR has lower mean volume (2340 vs 2514), but lower Precision and Recall as well; this is not evidence that it has solved drift. Optimizer steps are 66 vs 67 and GradScaler scales are 256 for LR=1e-5 and 512 for LR=5e-6. Continue through several later validation points.


### Iteration 200

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.308105 | 0.234410 | 2588.9 | 11 | 0.3734 | 0.3744 | 89 | 11 | 13/0 | 256 |
| A1_lr5e-6 | 0.290035 | 0.222762 | 2379.1 | 12 | 0.3591 | 0.3507 | 90 | 10 | 12/0 | 512 |

At iteration200, LR=1e-5 Dice=0.308105, mean volume=2588.9; LR=5e-6 Dice=0.290035, volume=2379.1. The lower LR has 1 fewer non-finite High-gradient event (12 vs 13) and slightly lower volume but Dice is lower by 0.01807. Both remain above the shared zero-shot Dice; continue monitoring without early stopping on this isolated difference.


### Iteration 250

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.312851 | 0.237436 | 2671.8 | 9 | 0.3696 | 0.3804 | 114 | 11 | 13/0 | 256 |
| A1_lr5e-6 | 0.291511 | 0.223653 | 2432.8 | 11 | 0.3710 | 0.3544 | 115 | 10 | 12/0 | 512 |

At iteration250, LR=1e-5 yields Dice=0.312851 and volume=2671.8; LR=5e-6 yields Dice=0.291511 and volume=2432.8. Reducing LR lowers mean volume by about 9% but also lowers Dice by 0.02134; High non-finite counts are 13 vs 12. This does not establish an effective stability improvement. Continue the preplanned A1 trajectories and run the 1e-6 arm when compute frees.


### Iteration 300

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.315807 | 0.239161 | 2765.7 | 8 | 0.3657 | 0.3863 | 139 | 11 | 13/0 | 256 |
| A1_lr5e-6 | 0.295641 | 0.226062 | 2491.7 | 11 | 0.3689 | 0.3600 | 139 | 11 | 13/0 | 256 |

At iteration300, the LR=1e-5 control Dice=0.315807, volume=2765.7; LR=5e-6 Dice=0.295641, volume=2491.7. Both have 139 optimizer steps, 11 AMP-skipped batches, 13 High non-finite gradient events, and scaler=256. Lower LR continues to restrain volume slightly but loses 0.02017 Dice; neither arm has yet entered clear post-refresh collapse because refresh is disabled. Continue to assess longer-term drift.


### Iteration 350

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.321696 | 0.242812 | 2975.8 | 6 | 0.3542 | 0.4039 | 164 | 11 | 13/0 | 256 |
| A1_lr5e-6 | 0.302180 | 0.230050 | 2561.5 | 11 | 0.3713 | 0.3669 | 164 | 11 | 13/0 | 256 |

At iteration350, the LR=1e-5 control reaches Dice=0.321696 and mean volume=2975.8; LR=5e-6 is at Dice=0.302180 and volume=2561.5. The lower LR reduces volume by ~14% but Dice by 0.01952. Both have 164 optimizer steps, 11 AMP skips, 13 High non-finite events, and scaler=256. This suggests slower foreground growth but not a better quality/stability tradeoff yet; both continue.


### Iteration 400

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.319672 | 0.242791 | 3247.3 | 4 | 0.3596 | 0.4212 | 188 | 12 | 13/0 | 256 |
| A1_lr5e-6 | 0.305778 | 0.232565 | 2601.4 | 11 | 0.3711 | 0.3713 | 188 | 12 | 13/0 | 256 |

At iteration400, LR=1e-5 gives Dice=0.319672, volume=3247.3, empty=4; LR=5e-6 gives Dice=0.305778, volume=2601.4, empty=11. Lower LR keeps foreground volume ~20% lower and Precision slightly higher, while Recall is lower; both have 188 optimizer steps, 12 AMP skips, 13 High non-finite events, and scaler=256. The reduced LR has not improved Dice or the numerical warning count. Continue long-run validation before choosing the stability configuration.


### Iteration 450

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.314117 | 0.238799 | 3688.2 | 3 | 0.3459 | 0.4219 | 212 | 13 | 13/0 | 256 |
| A1_lr5e-6 | 0.306258 | 0.232619 | 2609.6 | 11 | 0.3707 | 0.3716 | 211 | 14 | 13/1 | 128 |

At iteration450, LR=1e-5 control Dice=0.314117, mean volume=3688.2, Precision=0.3459, Recall=0.4219; LR=5e-6 Dice=0.306258, volume=2609.6, Precision=0.3707, Recall=0.3716. The reduced LR has restrained foreground expansion but at a Recall/Dice cost; it also has one Low non-finite event and scaler=128, versus control High/Low=13/0 and scaler=256. This is the first post-early-phase numerical difference, so continue observation through consecutive checkpoints.


### Iteration 500

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite | AMP scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.312170 | 0.237160 | 4778.3 | 1 | 0.3240 | 0.4344 | 237 | 13 | 13/0 | 256 |
| A1_lr5e-6 | 0.305173 | 0.231706 | 2602.3 | 11 | 0.3691 | 0.3699 | 236 | 14 | 13/1 | 128 |

At a matched iteration, the control's mean predicted volume rose from 3688 at iteration450 to 4778, while Dice declined from 0.3141 to 0.3122, Precision fell to 0.324, and only one prediction remained empty. The 5e-6 arm remains less expanded (2602 voxels) and has higher Precision, but Dice is 0.0070 lower and Recall is 0.0645 lower. This is an emerging foreground-expansion warning for the control across consecutive checkpoints, not yet enough to terminate; both runs continue to the planned later checkpoints. Effective optimizer steps are nearly matched (237 vs 236), so the difference is not due to fewer updates.

The 1e-6 configuration has been prepared in `configs/hierarchical_A1_lr1e-6.yaml` and queued for the first GPU that becomes free.


### Iteration 550 (control)

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.323489 | 0.247948 | 7338.3 | 1 | 0.3082 | 0.5060 | 260 | 15 | 13/0 |

Dice rebounded at iteration550, but the mean predicted foreground volume rose 54% from iteration500 and nearly doubled from iteration450; Precision continued down while Recall increased. This repeated volume/Precision pattern indicates foreground expansion, although Dice is not collapsing monotonically. Per the stopping rule the control remains active, and the next checks must examine whether expansion and precision loss persist.


### Iteration 550 (reduced LR)

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr5e-6 | 0.306904 | 0.232797 | 2628.4 | 11 | 0.3683 | 0.3720 | 259 | 16 | 13/1 |

Across iterations 450–550, LR=5e-6 holds foreground volume near 2,610–2,630, with Precision around 0.369–0.371 and Recall around 0.372; Dice remains near 0.306–0.307. It is more stable against expansion than LR=1e-5, but has not improved Dice past its 450 peak. The comparison is still short of the planned 2,000 iterations and 1e-6 arm.


### Persistent queue handoff

A detached queue watcher (`analysis/hierarchical_stability/auto_launch_lr1e-6.py`) is running as PID 3492159. When either A1 process exits, it resumes that run from `latest.pt` if it stopped before 2,000 iterations; after a completed run it launches the queued 1e-6 arm on the first physically idle GPU. The watcher logs to `analysis/hierarchical_stability/auto_launch_lr1e-6.log`. Current training processes are detached from the conversation and continue across turn/quota boundaries.


### Implementation progress

Created the requested working branch `hierarchical-stable-sfda`. Added no-behavior-change LoRA parameter telemetry to the trainer: each completed optimizer step records actual parameter delta L2 norm, cumulative update path length, and source-relative parameter drift; checkpoint state restores these values. An optional `parameter_update.max_step_norm` applies a post-AdamW trust-region cap for A3, and remains `null` in A1 so LR comparisons retain their original optimizer behavior. The already-running 1e-5 and 5e-6 processes imported the prior trainer code, so telemetry begins with the next queued fresh/resumed process.


### Iteration 600: stop control for sustained expansion

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr1e-5_control | 0.309020 | 0.234675 | 13285.0 | 0 | 0.2755 | 0.5827 | 285 | 15 |

The control was stopped at iteration600 after four consecutive validation nodes confirmed sustained foreground expansion: mean volume was 3688, 4778, 7338, and 13285 at iterations450, 500, 550, and 600; Precision fell 0.346, 0.324, 0.308, and 0.275; Recall rose 0.422, 0.434, 0.506, and 0.583. Dice also fell from its 550 value of 0.323489 to 0.309020. This meets the plan's multi-node collapse review, so stopping avoids spending the remaining budget on the failed control. Latest checkpoint is saved at iteration600. The freed card is assigned to queued A1_lr1e-6; A1_lr5e-6 remains active.


The 1e-6 run started on freed physical GPU0 at 2026-11-27 15:24 CST. New parameter telemetry is active: at iteration20, the last actual optimizer update L2 norm was 3.8210e-4, source-relative LoRA drift was 1.8981e-3, and cumulative update path length was 2.6031e-3. No update cap is active (`parameter_update.max_step_norm: null`). These early measurements will inform the A3 step-cap setting after longer observations.


### A1 5e-6 at iteration 650

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | AMP skips | High/Low non-finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr5e-6 | 0.312995 | 0.237343 | 2707.9 | 9 | 0.3651 | 0.3799 | 307 | 18 | 13/1 |

The 5e-6 arm remains volume-stable near 2.6–2.7k voxels and has recovered to Dice 0.3130, above its earlier peak at 450. It remains below the 1e-5 control's best checkpoint (0.3235), but unlike that control it has not entered a sustained volume/precision collapse. Continue to 2,000 iterations. The 1e-6 arm has reached iteration30; telemetry reports actual updates and source-relative drift.


A1_lr5e-6's iteration600 metrics were Dice 0.309425, Precision 0.3656, Recall 0.3750, mean volume 2674.0 voxels, and 9 empty predictions (285 optimizer steps; 15 skipped batches). The 550→600→650 sequence shows recovery in Dice (0.3069→0.3094→0.3130) without meaningful volume expansion (2628→2674→2708), supporting continued training of this arm.


### Iteration 700 / initial 1e-6 validation

The 5e-6 arm reached Dice 0.314184 at iteration700 (mIoU 0.238273, Precision 0.3631, Recall 0.3831, mean volume 2746.2 voxels, 8 empty predictions; 331 optimizer steps and 19 skipped batches). Its 650→700 Dice/volume trajectory is 0.3130→0.3142 and 2708→2746 voxels, still no expansion collapse.

The 1e-6 arm's iteration50 validation is Dice 0.283595 versus the shared 0.283467 zero-shot start, with mean volume 2228.0, 13 empty predictions, Precision 0.3694, and Recall 0.3366 (19 optimizer steps, 6 skipped). At 50, the last actual update norm was 4.8984e-4, source-relative drift 6.1612e-3, and cumulative update path 8.4678e-3. This is an early near-baseline result; both active runs continue.


### A3 queue prepared

Queued `A3_lr1e-5_stepcap5e-4` as an independent, frozen-source M3-discount arm with the same fixed v0 cache protocol and no dynamic refresh. It applies a 5e-4 global LoRA update-norm cap after AdamW, and logs actual update norms plus cumulative/source-relative drift. The cap is anchored to the measured 1e-6 update scale (roughly 3.8e-4–4.9e-4 in the first 50 iterations), not a sweep. A detached watcher (PID 3513537) will start it on the first GPU released by a completed reduced-LR A1 run, then resume it if it exits before 2,000 iterations.


### A1_lr1e-6 at iteration 100

Validation Dice is 0.283912 (mIoU 0.217871), nearly the shared zero-shot 0.283467. Mean predicted volume is 2234 voxels with 13 empty predictions; Precision 0.3688 and Recall 0.3372. There are 42 optimizer steps and 8 skipped batches. At the latest update, parameter delta norm is 4.5045e-4; source-relative drift is 1.6103e-2 and cumulative update path is 1.9674e-2. Volume and quality remain near baseline at this early stage; continue.


### A1_lr5e-6 at iteration 750

Dice decreased from 0.314184 at 700 to 0.311075, while predicted volume remained close (2746→2775 voxels), Precision changed 0.3631→0.3566, Recall 0.3831→0.3806, and empty predictions remained 8. This is an isolated Dice dip without the expansion pattern that triggered stopping the 1e-5 control, so training continues. The run has 356 optimizer steps and 19 skipped batches.


At iteration130 in the 1e-6 arm, the most recent LoRA parameter update norm was 5.3753e-4, source-relative drift 2.3445e-2, and cumulative update path 2.7626e-2. This remains near the proposed 5e-4 A3 cap scale, which will restrain larger steps at the 1e-5 learning rate. The detached queue and A3 watchers have both been verified alive after 70 seconds; both GPUs remain occupied by formal runs.


The 1e-6 run has 15 logged optimizer-step measurements through iteration140. Logged update norms have median 4.8984e-4, 90th percentile 5.3753e-4, maximum 6.4555e-4, with 5/15 (33%) exceeding the queued 5e-4 cap despite the lower learning rate. This supports the A3 cap as a meaningful intervention rather than a null setting. At iteration140, source-relative drift is 2.6085e-2 and cumulative update path is 3.0471e-2.


### B2 local PE strategy implementation and queue

Added an optional B2 path, disabled in existing A1/A3 configurations. The High branch retains PE reliability weighting. In the Low branch, the PE uncertainty map is combined with aligned multi-view agreement and frozen Dynamic-hard voxel confidence; that weight gates balanced KL consistency and Dynamic-hard BCE. Originally source-empty cases do not receive an all-background local anchor: Low consistency is restricted to foreground supported by the current multi-view prototype, while direct Dynamic-hard BCE remains disabled for those cases. Per-patch weighted fraction and support fraction are aggregated in the training summary. Config `configs/hierarchical_B2_local_pe_strategy_lr5e-6.yaml` is queued at LR=5e-6 with the same fixed-cache protocol, no refresh and no step cap. A detached watcher will start it once A3 has started and another GPU is idle, then resume from latest.pt after early exits.


### A1_lr5e-6 at iteration 800

Dice is 0.311786 (mIoU 0.235491), mean volume 2858.1 voxels, 6 empty predictions, Precision 0.3500, Recall 0.3861 (381 optimizer steps, 19 skipped). From 750 to 800, volume rose about 3% and Dice changed -0.00071; this remains a mild fluctuation without the runaway expansion pattern. Continue under the planned multi-node rule. The 1e-6 arm reached iteration160; its latest update norm is 3.9917e-4, source-relative drift 3.0048e-2, cumulative path 3.4911e-2.


At iteration170, A1_lr1e-6 reports last update norm 4.8293e-4, source-relative drift 3.1859e-2, and cumulative path 3.6870e-2. Both reduced-LR runs remain active (A1_lr5e-6 at 810; A1_lr1e-6 at 170); queue watchers for A1, A3, and B2 were confirmed live.


At iteration190, A1_lr1e-6 has 20 logged update measurements: median 4.9119e-4, 90th percentile 5.6160e-4, maximum 6.4555e-4; 8/20 (40%) exceed the proposed A3 cap. Latest update norm is 5.6160e-4, source-relative drift 3.6773e-2, cumulative path 4.2134e-2. This continues to support 5e-4 as a materially active cap. Current training steps: A1_lr5e-6=820; A1_lr1e-6=190.


### A1_lr1e-6 at iteration 200

Dice is 0.284398 (mIoU 0.218413), mean predicted volume 2247.3 voxels, 13 empty predictions, Precision 0.3679, Recall 0.3386. The latest batch had no applied optimizer step (last update norm 0), with 89 successful steps and 11 skipped batches overall. Source-relative drift is 3.9113e-2 and cumulative update path is 4.4669e-2. Among 21 logged update measurements, 8 exceed 5e-4. This LR remains close to zero-shot (Dice 0.283467) without runaway expansion; continue beyond 200 before deciding whether it offers enough improvement.


### A1_lr5e-6 at iteration 850

Dice recovered to 0.313670 (mIoU 0.236930), with mean predicted volume 3000.0 voxels, 6 empty cases, Precision 0.3436, Recall 0.3985 (406 optimizer steps, 19 skipped). Volume has risen moderately from 2746 at 700 to 3000 at 850, with Dice still above 0.31. This is not the rapid multi-node collapse seen at LR=1e-5; continue monitoring volume and Precision/Recall. A1_lr1e-6 reached iteration210; update norm 5.2075e-4, drift 4.1869e-2, cumulative path 4.7632e-2.


Through iteration210, 22 sampled update norms are logged for A1_lr1e-6; 9 (40.9%) exceed 5e-4, median remains 4.9119e-4, maximum 6.4555e-4. The queued A3 cap therefore remains justified by observed update magnitudes.


### A1_lr5e-6 at iteration 900 / A1_lr1e-6 at 250

At 900, LR=5e-6 Dice is 0.306371, mean predicted volume 3147.3, 4 empty cases, Precision 0.3537, Recall 0.3994 (430 optimizer steps, 20 skipped). Dice fell from 0.313670 at 850, but volume rose only 4.9%, while Precision/Recall stayed near 0.35/0.40. Across 700–900, volume rose 2746→3147 gradually; continue without a single-point stop.

At 250, LR=1e-6 Dice is 0.284188, mean volume 2255.4, 13 empty predictions, Precision 0.3671, Recall 0.3391 (114 optimizer steps, 11 skipped), still close to source baseline. Source-relative parameter drift is 5.4993e-2; cumulative update path 6.1534e-2; latest update norm 6.9517e-4. Across 26 sampled update norms through this checkpoint, 13 exceed 5e-4 (median 5.0141e-04, max 7.8760e-04).


### A2 accumulation queue

Queued `A2_cases4_lr5e-6` with 4 cases per optimizer step, 2,000 case visits, LR 5e-6, fixed version-0 consensus/PE, independent source initialization, and no refresh or update cap. Checkpoint/validation cadence is configured as 50, but the trainer validates/saves only on complete accumulation batches, so actual points occur every 100 iterations. The queue records successful optimizer steps and attempted case visits for comparison. A detached watcher starts it after B2 has started/completed and a GPU is free.

## Current queue state (2026-11-27 16:04 CST)

| Experiment | State | Last iteration | Latest validation |
|---|---|---:|---:|
| A1 LR=1e-5 control | stopped by sustained expansion gate | 600 | Dice 0.30902 |
| A1 LR=5e-6 | training | 900 | Dice 0.30637 |
| A1 LR=1e-6 | training | 250 | Dice 0.28419 |
| A3 step cap | queued after an A1 GPU frees | — | — |
| B2 local PE allocation | queued after A3 starts and a GPU frees | — | — |
| A2 batch 4 | queued after B2 starts and a GPU frees | — | — |

The A1, A3, B2, and A2 detached queue watchers are tracked in `experiment_queue.json`; they use separate sessions so quota/turn boundaries do not stop training processes.


Live training heartbeat at 2026-11-27 16:05 CST: A1_lr5e-6 iteration910, A1_lr1e-6 iteration260. The latter's latest update norm is 6.0353e-4, source-relative drift 5.8200e-2, cumulative update path 6.4916e-2. Both GPUs remain busy and all four watchers are alive.


Live heartbeat at 2026-11-27 16:07 CST: A1_lr5e-6=920, A1_lr1e-6=270. Latest 1e-6 update norm is 5.2502e-4, drift 6.0532e-2, cumulative path 6.7415e-2. All five active training/queue processes remain alive.


### Case-gradient utilization audit

The LR=5e-6 checkpoint at 900 sampled 101 cases 900 times, but 165 visits had zero image-level discount and 183 sampled visits were not credited with an optimizer step; the run executed 430/450 attempted optimizer batches (20 AMP skips). The LR=1e-6 checkpoint at 250 sampled 96 unique cases 250 times, with 47 zero-discount visits and 62 visits without a contributing optimizer step; 114/125 batches applied (11 AMP skips). This confirms that both lower-LR A1 arms preserve the existing M3 discount rule, and a substantial subset of cases gets no direct discounted update. B2's source-empty handling and A3's cap are intended to address different failure modes without using GT for training.


### Fixed PE support audit for B2

A CPU-only audit of the existing 101-case PE cache (152.7M ROI voxels; no inference or GT) found mean reliability 0.99822 and median 0.99998. Only 0.594% of voxels have reliability below 0.99, 0.491% below 0.95, and 0.443% below 0.90. The B2 Low path will therefore focus on a small uncertain region while the High path retains broad PE-reliable supervision. The weighted denominator normalizes within supported voxels; recorded support fraction/weight mean will show whether the local consistency signal is too sparse or overly concentrated.


Live heartbeat at 2026-11-27 16:09 CST: A1_lr5e-6=940; A1_lr1e-6=280. Latest 1e-6 update norm 5.5301e-4, drift 6.2871e-2, cumulative path 6.9925e-2.


Live heartbeat at 2026-11-27 16:10 CST: A1_lr5e-6=940, A1_lr1e-6=290. The 1e-6 arm has 30 sampled update norms through 290; 17 exceed 5e-4 (maximum 7.876e-4). Latest update norm 6.6314e-4, source-relative drift 6.5611e-2, cumulative path 7.2846e-2.


### Live validation update at iteration 950 / 300

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | Attempted batches / AMP skips | Zero-discount visits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr5e-6 (950) | 0.308096 | 0.233191 | 3336.7 | 3 | 0.3488 | 0.4078 | 452 | 475 / 23 | 180 |
| A1_lr1e-6 (300) | 0.284684 | 0.218544 | 2264.0 | 13 | 0.3667 | 0.3399 | 139 | 150 / 11 | 52 |

The 5e-6 arm's validation at 950 is down 0.00628 Dice from 900, while mean foreground volume rose 6.0% (3147.3→3336.7), Precision fell 0.0049 and Recall rose 0.0084. This is a warning trend but does not yet satisfy the multi-node collapse gate; continue the preplanned run and inspect the next checkpoints. The 1e-6 arm remains close to source zero-shot Dice 0.283467 (+0.00122 at 300), with stable mean foreground volume and 13 empty predictions. Its parameter telemetry at 300 reports last update norm 5.7569e-4, cumulative update path 0.07587, and source-relative drift 0.06849. Both formal runs remain active on separate GPUs; each uses about 8.7 GiB of 11 GiB, so a second process on either card risks OOM and would not increase useful experiment throughput.


### Live validation update at iteration 1000 / 350

| Arm | Dice | mIoU | Mean foreground voxels | Empty | Precision | Recall | Optimizer steps | Attempted batches / AMP skips | Zero-discount visits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_lr5e-6 (1000) | 0.311667 | 0.236652 | 3746.3 | 3 | 0.3412 | 0.4226 | 476 | 500 / 24 | 188 |
| A1_lr1e-6 (350) | 0.284981 | 0.218751 | 2275.6 | 13 | 0.3665 | 0.3407 | 164 | 175 / 11 | 63 |

At LR=5e-6, Dice recovered +0.00357 from 950 to 1000 while volume rose another 12.3% (3336.7→3746.3), Precision fell 0.0075 and Recall rose 0.0149. The three consecutive 900/950/1000 nodes show continued expansion and Precision loss, but this does not yet meet the four-node sustained-collapse gate, and Dice improved at 1000; continue to the next planned checkpoint while tracking foreground volume and Precision/Recall. LR=1e-6 remains close to baseline at 350. Its latest actual update norm is 5.5903e-4, source-relative drift 0.08257 and cumulative update path 0.09080.


Live heartbeat at 2026-11-27 16:21 CST: A1_lr5e-6=1020 and A1_lr1e-6=360; both workers and all four queue watchers are alive. Both RTX 2080 Ti cards report 93% utilization; memory use is 8.7/11.0 GiB on GPU0 and 9.1/11.0 GiB on GPU1. The 1e-6 log at 360 reports update norm 6.3961e-4, source-relative drift 0.08546, and cumulative update path 0.09387.


Live process check at 2026-11-27 16:23 CST confirms forward progress: A1_lr5e-6 reached iteration1030 and A1_lr1e-6 reached iteration374; both Python workers are runnable and both GPUs remain busy (GPU utilization 97%/78%; memory 8.7/9.1 GiB). The four queue watchers remain in place for A3, B2, A2 and unexpected A1 exits. No new validation checkpoint has been produced since 1000/350.


### A1_lr5e-6 stopped at the sustained expansion gate

At the 1050 validation, mean Dice is 0.306693 (mIoU 0.232187), mean predicted foreground volume 4339.0 voxels, one empty case, Precision 0.3268 and Recall 0.4192. Across four consecutive validation nodes (900/950/1000/1050), mean volume rose 3147.3→3336.7→3746.3→4339.0 and Precision fell 0.3537→0.3488→0.3412→0.3268. Dice rebounded at 1000 but then fell to 0.3067 at 1050. This meets the plan's multi-node expansion gate, so the run was stopped after preserving `latest.pt` at iteration1050; its process had reached 1080 when stopped. The run completed 500 optimizer steps from 525 attempted batches (25 AMP skips) and recorded 196 zero-discount visits by the 1050 checkpoint. The A1 1e-6 arm remains active. A3's detached queue watcher is being restarted with the updated rule that accepts an A1 arm stopped at this gate as a freed-GPU trigger.


### A1_lr1e-6 at iteration 400

Validation Dice is 0.285875 (mIoU 0.219537), mean foreground volume 2286.3 voxels, 13 empty predictions, Precision 0.3622 and Recall 0.3420. The run has 188 successful optimizer steps from 200 attempted batches (12 AMP skips) and 68 zero-discount case visits. Parameter diagnostics report the last actual update norm 6.6334e-4, cumulative update path 0.10475 and source-relative drift 0.09575. This remains a small improvement over the shared zero-shot Dice 0.283467, with no corresponding volume expansion.

### B1 unified-sampling single-strategy arms prepared

Added optional `strategy_ablation` routing (`both`, `high_only`, `low_only`) while retaining uniform all-case sampling, M3 per-case gradient discount/accumulation, fixed PE and version-0 Dynamic-hard cache, LR 5e-6 and independent source initialization. High-only runs the original High-style source/affinity-refined supervision on every sampled case; Low-only runs the existing multi-view/Dynamic-hard Low objective on every sampled case. Two 2,000-visit configs and a detached sequential queue watcher are prepared. The watcher waits until A2 has started and a physical GPU becomes idle, then runs High-only followed by Low-only, resuming from `latest.pt` after unexpected exits. No B1 training has started yet.


### Recovery after detached workers exited

At 18:54 CST a fresh process check found all training and queue-watcher PIDs absent and both GPUs idle; the queue JSON still held stale PIDs. A1_lr1e-6 had a valid `latest.pt` checkpoint at 400 and was resumed on GPU0. A3 had no checkpoint after its earlier repeated startup attempts and was restarted once from the source initialization on GPU1. The A3 watcher has been updated with a 60-second retry backoff to prevent rapid respawn loops. All five detached watchers have now been relaunched with current PIDs. At the first live check, A1 resumed from iteration400 and A3 finished model initialization and began its initial 44-case validation; both cards are allocated to the two active runs. The earlier A3 startup episode had no Python traceback or kernel OOM record available, so its precise failure cause is not established.


### Queue liveness fix and live recovery status

The earlier repeated A3 starts were caused by a concrete scheduler bug: Linux exposes `/proc/<pid>/cmdline` arguments separated by NUL bytes, while A3/B2/A2/B1 watchers searched for a space-separated command string. The false-negative made the watcher treat a live child as dead; repeated retries created duplicate model initializations and likely contributed to the later disappearance of detached workers. All four watchers now normalize NUL separators before matching, and A3 has a 60-second retry backoff. After restart, there is exactly one A1 resume worker and one A3 worker; both remain alive with GPUs at 94%/94% utilization and about 8.6/9.1 GiB allocated. A1 resumed from checkpoint400 and reached iteration430. A3 completed its baseline evaluation at iteration0 (Dice 0.283467) and reached iteration10; its measured update norm is exactly the configured cap 5e-4. The downstream B2, A2 and B1 watchers are alive and waiting for a GPU.


Live heartbeat at 2026-11-27 19:02 CST: resumed A1_lr1e-6 reached iteration450, while A3 reached iteration30. A3's three logged optimizer updates are all capped at 5e-4; source-relative drift is 0.00384 and cumulative update path 0.00550. Both GPU workers and all five watchers remain alive; the corrected A3 watcher now recognizes the live child process.


### A1_lr1e-6 at iteration 450 after resume

Validation Dice reached 0.286137 (mIoU 0.219782), with mean predicted volume 2298.9 voxels, 13 empty cases, Precision 0.3617 and Recall 0.3429. This is +0.00267 Dice over zero-shot and +0.00026 from iteration400, without a material volume increase. The checkpoint records 212 successful optimizer steps from 225 attempts (13 AMP skips), 78 zero-discount case visits, last update norm 5.6285e-4, cumulative update path 0.11903 and source-relative drift 0.10920. Continue the 1e-6 trajectory. A3 has reached iteration40; each measured update remains capped at 5e-4, with source-relative drift 0.00540 and cumulative update path 0.00750.


### A3 step-cap arm at iteration 50

A3's first checkpoint has Dice 0.283564 (mIoU 0.217667), mean predicted volume 2228.7, 13 empty cases, Precision 0.3693 and Recall 0.3366, essentially matching the zero-shot start (Dice 0.283467). It attempted 25 optimizer batches, completed 19, and had 6 AMP skips; 10 cases had zero-discount visits. All 19 actual parameter updates were capped at 5e-4; cumulative update path is 0.00950 and source-relative drift 0.00697. High-branch gradients were non-finite in 11 attempts, the same early numerical pattern observed in the LR=1e-5 control; Low-branch count is zero. Continue beyond this early checkpoint to judge whether the cap can prevent later foreground expansion.


### A1_lr1e-6 at iteration 500

Validation Dice is 0.286276 (mIoU 0.219893), mean predicted volume 2307.7 voxels, 13 empty cases, Precision 0.3580 and Recall 0.3436. From iteration450, Dice is essentially unchanged (+0.00014); volume rose 0.4% and Precision fell 0.0036. This remains a small gain over zero-shot (+0.00281 Dice) without a foreground expansion signal. The run has 237 successful optimizer steps from 250 attempts (13 AMP skips), 89 zero-discount visits, latest update norm 3.9220e-4, cumulative path 0.13114 and source-relative drift 0.12049. Continue to 2,000 unless later multi-node evidence changes the stability assessment. A3 reached iteration90 with all updates capped at 5e-4; its 100-iteration validation is next.


### A3 step-cap arm at iteration 100

Dice is 0.283930 (mIoU 0.217888), mean predicted volume 2235.3 voxels, 13 empty cases, Precision 0.3687 and Recall 0.3373. This remains effectively at zero-shot baseline after 100 visits, with stable volume and no early expansion. The run has 42 successful optimizer steps from 50 attempts (8 AMP skips), 22 zero-discount visits, 12 non-finite High gradient events and zero Low events. All actual updates remain capped at 5e-4; cumulative update path is 0.02100 and source-relative drift 0.01712. The 1e-6 arm reached 510 after its iteration500 validation and continues.


Live heartbeat at 2026-11-27 19:13 CST: A1_lr1e-6 advanced to iteration520 after the 500 validation; A3 remains active at iteration100 after its checkpoint. The worker PIDs and all five queue watchers are alive. GPU utilization is 94%/80% with 8.6/9.1 GiB allocated. No new validation node has completed since the metrics above.


Live heartbeat at 2026-11-27 19:15 CST: A1_lr1e-6 advanced to 530 and A3 to 120. Both training processes and all five watchers are still present; GPU utilization is 92%/95% with 8.6/9.1 GiB allocated. A3's latest update is 5e-4; drift/path are 0.02125/0.02550. No validation checkpoint newer than A1=500 or A3=100 has completed.


### A1_lr1e-6 at iteration 550

Validation Dice is 0.286304 (mIoU 0.219946), mean predicted volume 2317.7 voxels, 13 empty cases, Precision 0.3573 and Recall 0.3441. Across 450/500/550, Dice is nearly flat (0.28614/0.28628/0.28630) and volume remains near 2.3k; the 500→550 volume increase is 0.4%, with Precision/Recall essentially unchanged. This is a small, stable gain over zero-shot (+0.00284 Dice), so continue the planned run. The checkpoint records 260 optimizer steps from 275 attempts (15 AMP skips), 98 zero-discount visits, last update norm 3.6549e-4, cumulative path 0.14174 and source-relative drift 0.13027. A3 has advanced to iteration140 with updates still capped at 5e-4; its iteration150 validation is pending.


### A3 step-cap arm at iteration 150

Dice is 0.284315 (mIoU 0.218304), mean predicted volume 2240.9, 13 empty cases, Precision 0.3683 and Recall 0.3382. The change from its 100 checkpoint is +0.000385 Dice with effectively unchanged volume, still close to the 0.283467 source baseline. It has 66 optimizer steps from 75 attempts (9 AMP skips), 30 zero-discount visits and 13 non-finite High gradient events; all applied updates remain at the 5e-4 cap, with cumulative path 0.0330 and source-relative drift 0.02809. No expansion trend is present yet; continue the planned trajectory. A1_lr1e-6 has advanced to iteration560 after its stable 550 validation.


Live heartbeat at 2026-11-27 19:22 CST: A1_lr1e-6 reached iteration570 and A3 reached iteration160. Both workers and five queue watchers are alive; GPU memory remains 8.6/9.1 GiB. A3's latest update is capped at 5e-4, with drift 0.03029 and update path 0.03550.


Live heartbeat at 2026-11-27 19:25 CST: A1_lr1e-6 reached iteration590 and A3 reached iteration180; both remain alive and both cards are allocated. A3's actual updates remain at 5e-4 with cumulative path 0.04000 and drift 0.03445. A1 iteration600 and A3 iteration200 validations are pending.


### A1_lr1e-6 at iteration 600

Validation Dice is 0.286270 (mIoU 0.219888), mean predicted volume 2325.3 voxels, 12 empty cases, Precision 0.3568 and Recall 0.3446. Dice is unchanged from 550 within 0.00004; mean volume rose 0.3%, with Precision/Recall almost flat. The 450/500/550/600 trajectory remains near 0.286 with volume about 2.3k and no sustained expansion. The checkpoint has 285 optimizer steps from 300 attempts (15 AMP skips), 111 zero-discount visits, latest update norm 6.1554e-4, cumulative path 0.15440 and source-relative drift 0.14136. Continue the 1e-6 arm toward the full budget. A3 has reached iteration200; its validation is pending.


### A3 step-cap arm at iteration 200

Dice is 0.284396 (mIoU 0.218405), mean predicted volume 2247.4, 13 empty cases, Precision 0.3679 and Recall 0.3387. From 150 to 200, Dice changed +0.00008 and volume +0.3%; the run remains stable but close to zero-shot. It records 89 successful optimizer steps from 100 attempts (11 AMP skips), 39 zero-discount visits, 13 non-finite High gradients and zero Low gradients. The last case had no parameter update; cumulative update path remains 0.04450 and source-relative drift 0.03862, with applied updates capped at 5e-4. Continue through longer training before assessing the cap. A1_lr1e-6 has advanced to 610 after its 600 validation.


Live heartbeat at 2026-11-27 19:29 CST confirms A1_lr1e-6=620 and A3=210. Both training processes and all five watchers remain alive. A3 continues to cap actual updates at 5e-4; current source drift/path are 0.04094/0.04700. The next scheduled validation nodes are A1=650 and A3=250.


Live heartbeat at 2026-11-27 19:32 CST: A1_lr1e-6=640, A3=220. Both jobs and queue monitors remain alive on the two GPUs. A3's latest update remains 5e-4, with drift 0.04325 and cumulative path 0.04950.


Live heartbeat at 2026-11-27 19:33 CST: A1_lr1e-6 remains active after iteration640; A3 reached iteration230. GPUs show about 8.6/9.1 GiB allocated and 95%/87% utilization. A3's capped update remains 5e-4 with drift/path 0.04558/0.05200.


### A1_lr1e-6 at iteration 650

Validation Dice is 0.287979 (mIoU 0.221086), mean predicted volume 2300.7 voxels, 12 empty predictions, Precision 0.3593 and Recall 0.3467. Relative to iteration600, Dice increased by 0.00171 while volume decreased slightly; no foreground expansion is present. The checkpoint records 308 optimizer steps from 325 attempted batches (17 AMP skips), 122 zero-discount cases, last update norm 5.6503e-4, cumulative path 0.16869 and source-relative drift 0.15478. This is a modest improvement over source Dice 0.283467; continue toward the planned budget.

Live heartbeat at 2026-11-27 19:34 CST: A1_lr1e-6 completed validation at iteration650 and A3 reached iteration240. The two training workers and five queue watchers remain alive; GPU 0/1 are each using about 8.6/9.1 GiB. A3 remains under the 5e-4 applied-update cap, with drift 0.04796 and cumulative path 0.05450.


### A3 step-cap arm at iteration 250

Validation Dice is 0.284226 (mIoU 0.218278), mean predicted volume 2254.0 voxels, 13 empty predictions, Precision 0.3672 and Recall 0.3389. From iteration200, Dice changed by -0.000170; the prediction remains near the source baseline (0.283467) without foreground expansion. The trajectory is still short for judging whether the update cap provides durable adaptation, so continue.

Live heartbeat at 2026-11-27 19:37 CST: A1_lr1e-6 advanced to iteration670 after its 650 validation, while A3 completed iteration250 validation. Both workers and all five downstream watchers remain alive. A3 latest parameter update is 0.00050000, source-relative drift 0.05032, cumulative path 0.05700. GPU memory remains approximately 8.6/9.1 GiB.


Live heartbeat at 2026-11-27 19:39 CST: A1_lr1e-6 reached iteration690 and A3 reached iteration260. Both training processes and all five watchers remain alive; the two cards are each above 80% GPU utilization with about 8.6/9.1 GiB allocated. The most recent completed validation nodes remain A1=650 and A3=250.


### A1_lr1e-6 at iteration 700

Validation Dice is 0.288368 (mIoU 0.221495), mean predicted volume 2348.0 voxels, 12 empty predictions, Precision 0.3589 and Recall 0.3476. From iteration650, Dice increased 0.000389 and predicted volume rose 2.1%; the operating point remains stable without the expansion pattern seen at higher learning rates. It remains a modest gain over source Dice 0.283467. The run records 332 optimizer steps from 350 attempted case batches (18 AMP skips), 131 zero-discount cases, last update 0.000431723, cumulative path 0.17982, and source-relative drift 0.16512. Continue the planned training.

Live heartbeat at 2026-11-27 19:41 CST: A1_lr1e-6 completed validation at 700; A3 advanced to 280. Both jobs and all five queue watchers remain alive. Current GPU use is about 8.6/9.1 GiB; the last measured utilization was 94%/79%. A3 updates remain capped at 5e-4.


### A3 step-cap arm at iteration 300

Validation Dice is 0.284688 (mIoU 0.218552), mean predicted volume 2260.3 voxels, 13 empty predictions, Precision 0.3668 and Recall 0.3398. Relative to iteration250, Dice rose 0.000462 and predicted volume rose 0.3%, with no foreground expansion pattern. This remains only a small change near the source Dice 0.283467; continue rather than infer a durable benefit from this early checkpoint. The run has 139 optimizer steps from 150 case visits (11 skipped), 52 zero-discount cases, last update 0.0005, cumulative update path 0.06950, source-relative drift 0.06204; all applied updates remain capped at 5e-4.

Live heartbeat at 2026-11-27 19:45 CST: A3 completed validation at 300; A1_lr1e-6 reached 720 after completing validation at 700. Both jobs and all five watchers remain active on the two GPUs.


Queue maintenance at 2026-11-27 19:45 CST: restarted only the detached A1 watcher (new PID 3700794) after fixing its terminal-state process lookup; A1 and A3 training workers were not interrupted. The queue manifest now records the new watcher PID.


Live heartbeat at 2026-11-27 19:48 CST: A1_lr1e-6 advanced to iteration740 and A3 to iteration320 after their last validations (700 and 300). Both workers and all five queue watchers, including the restarted A1 watcher PID 3700794, are alive. The 2-GPU jobs are still actively computing.


### A1_lr1e-6 at iteration 750

Validation Dice is 0.288393 (mIoU 0.221496), mean predicted volume 2358.1 voxels, 12 empty predictions, Precision 0.3583 and Recall 0.3481. Relative to iteration700, Dice is essentially flat (+0.000026) and volume rose 0.4%; the run remains free of sustained foreground expansion. This is still a small improvement over source Dice 0.283467. The checkpoint records 357 optimizer steps from 375 attempts (18 skipped), 137 zero-discount cases, last update norm 0.000534763, cumulative path 0.19074, and source-relative drift 0.17519. Continue toward the fixed budget.

Live heartbeat at 2026-11-27 19:49 CST: A1_lr1e-6 completed its best validation so far at iteration750 (Dice 0.288393); A3 progressed to iteration330 after its iteration300 validation. Both workers and all five queue monitors remain alive.


Live heartbeat at 2026-11-27 19:50 CST: A1_lr1e-6 reached iteration760 and A3 reached iteration340. Both continue normal per-case updates; no new validation node since A1=750 and A3=300. All seven tracked processes (two trainers and five watchers) are alive; both cards remain above 80% utilization.


### A3 step-cap arm at iteration 350

Validation Dice is 0.284810 (mIoU 0.218634), mean predicted volume 2269.4 voxels, 13 empty predictions, Precision 0.3666 and Recall 0.3403. From iteration300, Dice rose 0.000122 and predicted volume rose 0.4%. Across iterations200–350, results remain close to source Dice 0.283467 with stable volume and no evidence of expansion. This is not yet a meaningful quality gain; continue the pre-registered 2,000-visit budget. The checkpoint has 164 optimizer steps from 175 case visits (11 skipped), 63 zero-discount visits, last update 0.0005, cumulative path 0.08200, source-relative drift 0.07382; the configured 5e-4 step cap remains active.

Live heartbeat at 2026-11-27 19:52 CST: A3 completed validation at 350; A1 advanced through iteration780 after its 750 validation. Both trainers and all five queue watchers remain live on the two GPUs.


Live heartbeat at 2026-11-27 19:54 CST: A1_lr1e-6 progressed to iteration790 and A3 to iteration360. Both trainers remain active with per-case parameter updates; the last completed validation nodes are A1=750 and A3=350. The five detached queue watchers are alive.


### A3 step-cap arm at iteration 400

Validation Dice is 0.285339 (mIoU 0.219080), mean predicted volume 2278.6 voxels, 13 empty predictions, Precision 0.3621 and Recall 0.3412. Dice improved 0.000528 from iteration350, with volume +0.4%. It is the best A3 checkpoint so far and +0.00187 over the 0.283467 source score, while remaining far below the project target; this is an early checkpoint, not evidence of a durable solution. No expansion is apparent. There are 188 optimizer steps from 200 visits (12 skipped), 68 zero-discount visits, last update 0.0005, cumulative path 0.09400, source drift 0.08514; the 5e-4 cap remains active.

Live heartbeat at 2026-11-27 20:01 CST: A3 completed its best validation at iteration400. A1_lr1e-6 reached iteration830 after validation at 800. Both training processes and all five queue watchers remain active.


Live heartbeat at 2026-11-27 20:03 CST: A1_lr1e-6 reached iteration840 and A3 reached iteration420. The trainers continue on both GPUs; all five detached queue watchers remain alive. The latest validation checkpoints remain A1=800 and A3=400.


### A1_lr1e-6 at iteration 850

Validation Dice is 0.288774 (mIoU 0.221842), mean predicted volume 2380.1 voxels, 11 empty predictions, Precision 0.3798 and Recall 0.3495. From iteration800, Dice increased by 0.000480, volume by 0.5%, and Precision improved while Recall stayed nearly flat. The curve remains stable, with no sustained foreground expansion through 850. This is a +0.00531 gain from source Dice 0.283467, but still far short of the project target. It records 407 optimizer steps from 425 attempts (18 skipped), 152 zero-discount visits, last update norm 0.000382067, cumulative path 0.21554, source drift 0.19750. Continue the planned run.

Live heartbeat at 2026-11-27 20:05 CST: A1_lr1e-6 completed validation at 850 and A3 reached iteration430 after validation at 400. Both trainers and all five detached queue watchers remain alive on the two GPUs.


### A3 step-cap arm at iteration 450

Validation Dice is 0.285903 (mIoU 0.219561), mean predicted volume 2289.1 voxels, 13 empty predictions, Precision 0.3621 and Recall 0.3422. Dice increased by 0.000564 from iteration400, making this the best checkpoint so far (+0.00244 over source 0.283467). Mean volume rose 0.5%, with no sustained expansion observed. The gain remains modest and should be judged only after longer training. There are 212 successful optimizer steps from 225 visits (13 skipped), 78 zero-discount visits; last update 0.0005, path 0.10600, source-relative drift 0.09644. All updates are at the configured 5e-4 cap.

Live heartbeat at 2026-11-27 20:08 CST: A3 completed validation at iteration450; A1 advanced to iteration880 after its iteration850 validation. Both trainers and all five queue watchers remain active.


### A1_lr1e-6 at iteration 900

Validation Dice is 0.289004 (mIoU 0.222007), mean predicted volume 2388.7 voxels, 11 empty predictions, Precision 0.3795 and Recall 0.3501. From iteration850, Dice rose 0.000230 and volume rose 0.4%; Precision and Recall remain stable, with no sustained foreground expansion through 900. This is +0.00554 over the source Dice 0.283467 but below the project target. The run records 431 successful optimizer steps from 450 attempted case visits (19 skipped), 165 zero-discount visits, last update 0.000347396, cumulative path 0.22394, and source-relative drift 0.20494. Continue the planned budget.

Live heartbeat at 2026-11-27 20:11 CST: A1_lr1e-6 completed validation at 900; A3 reached iteration470 after its iteration450 validation. Both jobs and all five queue monitors remain active on the two GPUs.


### A3 step-cap arm at iteration 500

Validation Dice is 0.286099 (mIoU 0.219753), mean predicted volume 2298.4 voxels, 13 empty predictions, Precision 0.3617 and Recall 0.3428. Dice rose 0.000196 from iteration450; this is the current best, +0.00263 versus source Dice 0.283467. Volume increased 0.4% and remains near 2.3k, with no expansion trend. Despite stable updates, the improvement remains small and early; continue to the planned budget. The checkpoint records 237 optimizer steps from 250 visits (13 skipped), 89 zero-discount cases, last update 0.0005, cumulative path 0.11850, source-relative drift 0.10811.

Live heartbeat at 2026-11-27 20:15 CST: A3 completed validation at 500; A1 advanced to iteration930 after validation at 900. Both workers and all five queue monitors remain alive.


Live heartbeat at 2026-11-27 20:16 CST: A1_lr1e-6 reached iteration940 and A3 reached iteration510 after its validation at 500. Both remain active; no new checkpoint since A1=900/A3=500. The two GPU workers and five queue watchers remain live.


### A1_lr1e-6 at iteration 950

Validation Dice is 0.289604 (mIoU 0.222446), mean predicted volume 2397.5 voxels, 11 empty predictions, Precision 0.3799 and Recall 0.3511. Relative to iteration900, Dice increased 0.000600 and volume increased 0.4%; Precision/Recall remain steady and there is still no sustained expansion pattern. This is +0.00614 over the source Dice 0.283467, still below the >0.38 project goal. The checkpoint has 453 optimizer steps from 475 attempted case visits (22 skipped), 180 zero-discount visits, last update 0.000352569, cumulative path 0.23262, source-relative drift 0.21236. Continue the full trajectory.

Live heartbeat at 2026-11-27 20:18 CST: A1_lr1e-6 completed validation at 950; A3 advanced to iteration520 after validation at 500. Both trainers and all five queue monitors remain alive.


Live heartbeat at 2026-11-27 20:19 CST: A1_lr1e-6 remains active after validation950; A3 advanced to iteration530. Both jobs and all five watchers continue running.


### A3 step-cap arm at iteration 550

Validation Dice is 0.286319 (mIoU 0.219922), mean predicted volume 2308.1 voxels, 13 empty predictions, Precision 0.3580 and Recall 0.3436. Dice increased 0.000220 from iteration500 and volume rose 0.4%; no expansion trend is present. This remains the best A3 result so far, about +0.00285 from source 0.283467, but improvement is small and still early. The checkpoint records 260 successful optimizer steps from 275 visits (15 skipped), 98 zero-discount visits, last update 0.0005, cumulative path 0.13000, source-relative drift 0.11873; all updates remain capped at 5e-4.

Live heartbeat at 2026-11-27 20:23 CST: A3 completed validation at iteration550; A1_lr1e-6 advanced to iteration990 after its iteration950 validation. Both trainers and all five queue watchers remain alive.


### A1_lr1e-6 at iteration 1000

Validation Dice is 0.289940 (mIoU 0.222580), mean predicted volume 2405.6 voxels, 11 empty predictions, Precision 0.3766 and Recall 0.3517. From iteration950, Dice rose 0.000336, volume 0.3%; precision eased slightly while recall was nearly unchanged. The 800–1000 trajectory is stable, without sustained expansion. This is +0.00647 over source Dice 0.283467 but still far from the >0.38 project target. The run has 477 successful optimizer steps from 500 attempted case visits (23 skipped), 188 zero-discount visits; last update norm 0.000402503, cumulative path 0.24098, source-relative drift 0.21905. Continue the planned run.

Live heartbeat at 2026-11-27 20:25 CST: A1_lr1e-6 completed validation at 1,000; A3 advanced to iteration570 after validation at 550. Both trainers and all five queue monitors remain alive.


Live heartbeat at 2026-11-27 20:26 CST: A1_lr1e-6 reached iteration1010 and A3 reached iteration570. The last validated points are A1=1,000 and A3=550; both training processes and all five queue watchers remain active.


Live heartbeat at 2026-11-27 20:28 CST: A1_lr1e-6 advanced to iteration1030 and A3 to 590; both still compute normally. Next validation targets are A1=1,050 and A3=600. All five queue watchers are alive.


### A3 step-cap arm at iteration 600

Validation Dice is 0.286276 (mIoU 0.219931), mean predicted volume 2316.8 voxels, 13 empty predictions, Precision 0.3575 and Recall 0.3441. Relative to iteration550, Dice decreased 0.000042 while volume rose 0.4%; predictions remain stable, without the expansion pattern. The best A3 Dice remains 0.286319 at 550, only +0.00285 vs source 0.283467. There are 285 optimizer steps from 300 visits (15 skipped), 111 zero-discount visits, last update 0.0005, cumulative path 0.14250, source drift 0.12975. This shows the cap contains updates but has not yet delivered a meaningful quality gain; continue the planned budget.

Live heartbeat at 2026-11-27 20:31 CST: A3 completed validation at iteration600; A1 advanced to iteration1040 after iteration1000 validation. Both jobs and all five queue monitors remain alive on the two GPUs.


### A1_lr1e-6 at iteration 1050

Validation Dice is 0.290308 (mIoU 0.222795), mean predicted volume 2412.2 voxels, 11 empty predictions, Precision 0.3712 and Recall 0.3522. From iteration1000, Dice increased 0.000368 and volume 0.3%; precision dipped slightly and recall was stable. The longer trajectory has no sustained expansion, and Dice is +0.00684 versus source 0.283467, still well below the >0.38 target. The run records 501 successful optimizer steps from 525 case visits (24 skipped), 196 zero-discount visits; last update 0.000475341, cumulative path 0.25013, source-relative drift 0.22615. Continue toward 2,000.

Live heartbeat at 2026-11-27 20:33 CST: A1_lr1e-6 completed validation at 1,050; A3 advanced to iteration610 after its validation at 600. Both workers and all five queue monitors remain alive on the two cards.


Live heartbeat at 2026-11-27 20:34 CST: A1_lr1e-6 reached iteration1060 and A3 reached iteration620. Both continue normal optimization; latest completed validation points are A1=1,050 and A3=600.


Live heartbeat at 2026-11-27 20:36 CST: A1_lr1e-6 resumed normal progress through iteration1070; A3 reached iteration640. Both per-case training processes are active and GPU utilization is above 90% on each card. Last validation nodes are A1=1,050 and A3=600.


### A3 step-cap arm at iteration 650

Validation Dice is 0.286388 (mIoU 0.220000), mean predicted volume 2325.4 voxels, 12 empty predictions, Precision 0.3569 and Recall 0.3447. Relative to iteration600, Dice increased 0.000112 and volume 0.4%; no expansion trend has emerged. This is the best A3 checkpoint so far, but only +0.00292 over source Dice 0.283467. There are 308 optimizer steps from 325 visits (17 skipped), 122 zero-discount visits; actual update cap 5e-4 remains active, with cumulative path 0.15400 and source-relative drift 0.14055. The quality gain remains modest, so continue.

Live heartbeat at 2026-11-27 20:39 CST: A3 completed validation at 650; A1_lr1e-6 remained active after its validation at 1,050 and was last observed at iteration1080.


Live heartbeat at 2026-11-27 20:40 CST: A1_lr1e-6 advanced to iteration1090 and A3 to 660 after the latest A3=650 validation. Both GPU workers and all five queue monitors remain active; no new validation since A1=1,050/A3=650.


### A1_lr1e-6 at iteration 1100

Validation Dice is 0.290325 (mIoU 0.222786), mean predicted volume 2422.3 voxels, 11 empty predictions, Precision 0.3686 and Recall 0.3526. It is nearly flat from iteration1050 (-0.000017 Dice, +0.4% volume), consistent with a slow plateau rather than collapse. The 900–1100 checkpoints remain near 0.289–0.290 without foreground expansion. Gain over source Dice 0.283467 is +0.00686, far below the target. The run records 524 successful optimizer steps / 550 visits (26 skipped), 206 zero-discount cases, last update 0.000436547, cumulative path 0.26047, source drift 0.23529. Continue to the planned 2,000 visits before assessing the plateau.

Live heartbeat at 2026-11-27 20:43 CST: A1_lr1e-6 completed validation at 1,100; A3 reached iteration680 after validation at 650. Both remain active with all five queue watchers.


Live heartbeat at 2026-11-27 20:44 CST: A1_lr1e-6 advanced to iteration1110 and A3 to iteration690. The latest validations are A1=1,100 and A3=650; both trainers and all five queue watchers remain active.


### A3 step-cap arm at iteration 700

Validation Dice is 0.288133 (mIoU 0.221224), mean predicted volume 2337.6 voxels, 12 empty predictions, Precision 0.3594 and Recall 0.3468. Dice increased 0.001745 from iteration650, making this a new best checkpoint (+0.00467 over source Dice 0.283467). Volume rose only 0.5%, with no expansion pattern. This stronger gain is encouraging but still below the project target and must be confirmed at later checkpoints. The run has 332 successful optimizer steps from 350 visits (18 skipped), 131 zero-discount cases; applied update cap is 5e-4, path 0.16600, source drift 0.15172.

Live heartbeat at 2026-11-27 20:47 CST: A3 completed its best validation so far at 700; A1_lr1e-6 advanced to 1,120 after validation at 1,100. Both workers and all five queue watchers remain alive.


Live heartbeat at 2026-11-27 20:47 CST: A1_lr1e-6 reached iteration1130 and A3 reached iteration710. Both training processes remain active; all five watchers remain alive.


Live heartbeat at 2026-11-27 20:49 CST: A1_lr1e-6 reached iteration1140 and A3 reached iteration720 after the 700 validation. Both active workers and all five queue watchers remain alive.


### A1_lr1e-6 at iteration 1150

Validation Dice is 0.290993 (mIoU 0.223230), mean predicted volume 2431.8 voxels, 11 empty predictions, Precision 0.3682 and Recall 0.3534. Compared with iteration1100, Dice rose 0.000668 and volume rose 0.4%; this is a small gain with no expansion. It is +0.00753 over the source score 0.283467, still far short of the >0.38 target. The run has 547 optimizer steps from 575 case visits (28 skipped), 217 zero-discount visits, last update 0.000345027, cumulative path 0.27002, source drift 0.24391. Continue to the fixed budget.

Live heartbeat at 2026-11-27 20:50 CST: A1 completed validation at1,150; A3 remained active after its validation700 and was last observed at720.


Live heartbeat at 2026-11-27 20:51 CST: A1_lr1e-6 reached iteration1160; A3 reached iteration730. Both continue training normally on their allocated GPUs; last validation checkpoints are A1=1,150 and A3=700.


Live heartbeat at 2026-11-27 20:52 CST: A1_lr1e-6 advanced to iteration1170 and A3 to iteration740. The jobs remain active and both GPUs are allocated; no new validations since A1=1,150/A3=700.


### A3 step-cap arm at iteration 750

Validation Dice is 0.288385 (mIoU 0.221506), mean predicted volume 2348.3 voxels, 12 empty predictions, Precision 0.3589 and Recall 0.3476. Relative to iteration700, Dice rose 0.000252 and volume 0.5%. The improvement largely holds, with no expansion trend. Best remains 0.288385, +0.00492 versus source Dice 0.283467; it is promising but remains below the project target and needs longer confirmation. There are 357 optimizer steps from 375 visits (18 skipped), 137 zero-discount visits, with 5e-4 step cap, cumulative path 0.17850 and source-relative drift 0.16333.

Live heartbeat at 2026-11-27 20:54 CST: A3 completed validation at 750; A1_lr1e-6 reached iteration1170 after validation at 1,150. Both workers and all five queue watchers remain active.


Live heartbeat at 2026-11-27 20:55 CST: A1_lr1e-6 reached iteration1180; A3 reached iteration760 after validation at750. Both workers remain active, with all five queue watchers alive.


Live heartbeat at 2026-11-27 20:56 CST: A1_lr1e-6 reached iteration1190 and A3 reached iteration770. Both processes remain active; latest validations are A1=1,150 and A3=750.


### A1_lr1e-6 at iteration 1200

Validation Dice is 0.291274 (mIoU 0.223336), mean predicted volume 2437.2 voxels, 11 empty predictions, Precision 0.3680 and Recall 0.3539. Compared with iteration1150, Dice rose 0.000281 and volume +0.2%; this remains a slow, stable gain with no expansion trend. The improvement over source Dice 0.283467 is +0.00781, well below target >0.38. It has 570 successful optimizer steps from 600 visits (30 skipped), 227 zero-discount visits; last update 0.000321515, cumulative path 0.27659, source drift 0.24916. Continue the fixed budget.

Live heartbeat at 2026-11-27 20:59 CST: A1 completed validation at1,200; A3 advanced to iteration790 after validation at750. Both trainers and all five watchers remain active.


Live heartbeat at 2026-11-27 21:00 CST: A1_lr1e-6 reached iteration1220 and A3 iteration790. Both continue optimizing; next validation points are A1=1,250 and A3=800.


### A3 step-cap arm at iteration 800

Validation Dice is 0.288261 (mIoU 0.221373), mean predicted volume 2358.3 voxels, 12 empty predictions, Precision 0.3583 and Recall 0.3479. Relative to iteration750, Dice fell 0.000124 and volume rose 0.4%; the 700–800 performance is effectively stable, without expansion. Best remains 0.288385 at 750 (+0.00492 over source 0.283467), below the project target. The run has 382 optimizer steps from 400 visits (18 skipped), 142 zero-discount visits; 5e-4 step cap active, path 0.19100, source drift 0.17429. Continue to 2,000 visits.

Live heartbeat at 2026-11-27 21:03 CST: A3 completed validation at 800; A1_lr1e-6 advanced to iteration1240 after iteration1200 validation. Both workers and all five watchers remain active.


### A1_lr1e-6 at iteration 1250

Validation Dice is 0.292182 (mIoU 0.223919), mean predicted volume 2447.4 voxels, 11 empty predictions, Precision 0.3690 and Recall 0.3551. From iteration1200, Dice rose 0.000907 and volume 0.4%; no sustained expansion observed. This is +0.00871 over source Dice 0.283467. The gain is growing slowly but remains far below target >0.38. The checkpoint has 594 optimizer steps from 625 visits (31 skipped), 238 zero-discount visits; last update 0.000409164, cumulative path 0.28547, source drift 0.25680. Continue the 2,000-visit run.

Live heartbeat at 2026-11-27 21:05 CST: A1 completed validation at1,250; A3 advanced to iteration820 after validation800. Both trainers and all five queue watchers remain active.


Live heartbeat at 2026-11-27 21:06 CST: A1_lr1e-6 advanced to iteration1260; A3 reached iteration830. Both trainers remain active, with latest validations at A1=1,250/A3=800 and all five watchers alive.


Live heartbeat at 2026-11-27 21:08 CST: A1_lr1e-6 advanced to iteration1280 and A3 to840 after a temporary slow interval. Both workers remain compute-active; latest validations remain A1=1,250 and A3=800.


### A3 step-cap arm at iteration 850

Validation Dice is 0.288303 (mIoU 0.221390), mean predicted volume 2370.5 voxels, 12 empty predictions, Precision 0.3576 and Recall 0.3486. Relative to iteration800, Dice decreased 0.000042 and volume rose 0.5%; it is essentially stable. Best remains 0.288385 at iteration750, +0.00492 over source Dice 0.283467; no expansion trend. The run records 407 successful optimizer steps from 425 visits (18 skipped), 152 zero-discount cases, with applied updates capped at 5e-4, cumulative path 0.20350 and source drift 0.18576. Continue to the planned budget.

Live heartbeat at 2026-11-27 21:10 CST: A3 completed validation at 850; A1_lr1e-6 was last observed at iteration1290 after validation1250. Both jobs and all five queue monitors remain active.


### A1_lr1e-6 at iteration 1300

Validation Dice is 0.292537 (mIoU 0.224149), mean predicted volume 2455.0 voxels, 11 empty predictions, Precision 0.3687 and Recall 0.3557. Relative to iteration1250, Dice rose 0.000355 and volume 0.3%; prediction quality continues a slow rise without expansion. Gain is +0.00907 over source Dice 0.283467, well below target >0.38. This checkpoint records 617 optimizer steps from 650 visits (33 skipped), 250 zero-discount visits; last applied update norm 0, cumulative path 0.29171, source-relative drift 0.26158. Continue the planned budget.

Live heartbeat at 2026-11-27 21:12 CST: A1 completed validation at1,300; A3 advanced to iteration860 after validation850. Both trainers and all five watchers remain active.


Live heartbeat at 2026-11-27 21:13 CST: A1_lr1e-6 advanced to iteration1310 and A3 to880. Both trainers remain active and all five queue monitors are alive.


Live heartbeat at 2026-11-27 21:14 CST: A1_lr1e-6 reached iteration1320 and A3 reached890. Both still active; latest checkpoints are A1=1,300, A3=850.


### A3 step-cap arm at iteration 900

Validation Dice is 0.288870 (mIoU 0.221900), mean predicted volume 2383.4 voxels, 11 empty predictions, Precision 0.3797 and Recall 0.3498. From iteration850, Dice rose 0.000567 and volume 0.5%, with no expansion trend. This is the best A3 checkpoint so far, +0.00540 over source Dice 0.283467. The continued gain is encouraging but still below the >0.38 objective and needs further confirmation. The checkpoint has 431 optimizer steps from 450 visits (19 skipped), 165 zero-discount visits; updates capped at 5e-4, cumulative path 0.21550, source-relative drift 0.19620.

Live heartbeat at 2026-11-27 21:17 CST: A3 completed its best validation at900; A1 advanced to iteration1340 after validation1300. Both trainers and all five queue watchers remain alive.


Live heartbeat at 2026-11-27 21:18 CST: A1_lr1e-6 remained active at iteration1340; A3 reached iteration910 after validation900. Both training processes and five queue monitors remain alive.


### A1_lr1e-6 at iteration 1350

Validation Dice is 0.292674 (mIoU 0.224210), mean predicted volume 2459.5 voxels, 11 empty predictions, Precision 0.3689 and Recall 0.3561. From iteration1300, Dice rose 0.000138 and volume 0.2%; the trajectory remains slow but stable. Gain over source Dice 0.283467 is +0.00921, still far below the >0.38 goal. This run has 642 optimizer steps / 675 case visits (33 skipped), 261 zero-discount visits; last update 0.000262801, cumulative path 0.29886, source drift 0.26702. Continue to 2,000 visits.

Live heartbeat at 2026-11-27 21:19 CST: A1 completed validation at1,350; A3 reached iteration920 after validation900. Both jobs and all five watchers remain active.


Live heartbeat at 2026-11-27 21:20 CST: A1_lr1e-6 remains active after its iteration1350 validation; A3 advanced to iteration930. The two workers and five queue watchers remain alive.


Live heartbeat at 2026-11-27 21:21 CST: A1_lr1e-6 is at iteration 1,360 (latest validation 1,350: Dice 0.292674); A3 step-cap is at iteration 940 (latest validation 900: Dice 0.288870). Both workers remain active on separate physical GPUs; usage is approximately 8.6 GB/74% and 8.7 GB/98%, respectively. Five queue watchers are alive. Verified queue validation values against run.log and best-checkpoint names.


### A3 step-cap arm at iteration 950

Validation Dice is 0.289511 (mIoU 0.222353), a +0.000641 change from iteration 900. The best checkpoint is now iteration 950, +0.006044 over source Dice 0.283467. The trajectory remains stable with the per-step norm at 5e-4; no sustained expansion is evident in this validation. Continue toward 2,000 visits.

Live heartbeat at 2026-11-27 21:25 CST: A1_lr1e-6 reached iteration 1,400 and is validating; its latest completed validation is 1,350 (Dice 0.292674). A3 reached iteration 960 after its iteration-950 validation. Both workers and all five queue watchers remain active; GPU utilization is about 83–100% and 93%, with roughly 8.6/9.1 GB allocated.


### A1_lr1e-6 at iteration 1400

Validation Dice is 0.292803 (mIoU 0.224279), up 0.000129 from iteration 1350 and +0.009336 over the source score 0.283467. This is a small gain and remains far below the >0.38 objective. Validation output confirms the checkpoint; per-case precision/recall and volume summaries are not emitted by this run configuration, so no values are inferred here. Continue to the planned 2,000 case visits.

The prior 21:25 heartbeat was written while validation was completing; it is superseded by this verified result. At 21:26, A1 has completed validation at 1,400 and advanced into training; A3 is active at iteration 960 after its 950 validation (Dice 0.289511). Both cards remain allocated to these formal runs.


Live heartbeat at 2026-11-27 21:26 CST: A1_lr1e-6 remains active and has advanced to iteration 1,410 after validation 1,400 (Dice 0.292803). A3 reached iteration 970; its latest validation is 950 (Dice 0.289511). Both workers remain alive; both GPUs report 93–98% utilization. The queue now reflects these observed iterations and latest validation values.


### A3 step-cap arm at iteration 1000

Validation Dice is 0.289924 (mIoU 0.222629), a +0.000413 change from iteration 950. This is the best A3 checkpoint so far and +0.006457 over the source Dice 0.283467. The 5e-4 update cap remains active; there is no evidence of a recent sudden metric collapse. Continue to the fixed 2,000-visit budget.

Live heartbeat at 2026-11-27 21:30 CST: A1_lr1e-6 is at iteration 1,430, latest validation 1,400 (Dice 0.292803); A3 is at iteration 1,000, validated at 1,000 (Dice 0.289924). Both training processes are alive and compute-active; GPU memory use remains about 8.6/9.1 GB.


### A1_lr1e-6 at iteration 1450

Validation Dice is 0.293196 (mIoU 0.224560), up 0.000393 from iteration 1400 and +0.009729 over source Dice 0.283467. The slow gain continues without a stopping signal, but remains well below the >0.38 objective. Continue the planned 2,000 visits.

Live heartbeat at 2026-11-27 21:32 CST: A1_lr1e-6 completed validation at 1,450 and continues training; A3 is at iteration 1,010 with latest validation at 1,000 (Dice 0.289924). Both processes remain active on separate cards.


### A3 step-cap arm at iteration 1050

Validation Dice is 0.290420 (mIoU 0.222901), +0.000496 from iteration 1000. The best A3 checkpoint improved to 0.290420, +0.006953 vs source 0.283467. The slow gain continues under the 5e-4 update cap without a sudden drop. Continue to 2,000 case visits.

Live heartbeat at 2026-11-27 21:38 CST: A1_lr1e-6 reached iteration 1,490 (latest validation 1,450 Dice 0.293196); A3 reached and validated iteration 1,050 (Dice 0.290420). Both workers remain active and both GPUs are allocated to training.


### A1_lr1e-6 at iteration 1500

Validation Dice is 0.293662 (mIoU 0.224842), +0.000466 from iteration 1450 and +0.010195 over source Dice 0.283467. This remains a modest but sustained improvement and is below the >0.38 project target. No collapse signal has emerged; continue through the fixed budget.

Live heartbeat at 2026-11-27 21:39 CST: A1 completed validation at 1,500 and continues; A3 is at iteration 1,060, latest validation 1,050 Dice 0.290420. Both workers remain active.


Live heartbeat at 2026-11-27 21:45 CST: A1_lr1e-6 reached iteration 1,550 (latest validation 1,500 Dice 0.293662); A3 reached iteration 1,090 (latest validation 1,050 Dice 0.290420). Both workers remain live and occupy their separate GPUs at 82% and 96% utilization. No new validation result is available yet.


### A1_lr1e-6 at iteration 1550

Validation Dice is 0.294296 (mIoU 0.225174), up 0.000634 from iteration 1500 and +0.010829 over source Dice 0.283467. The gradual improvement persists with no detected collapse signal; it remains short of the >0.38 target. Continue through the planned 2,000 visits.

Correction to the 21:45 heartbeat: the 1,550 validation completed at 21:45:28 immediately after that heartbeat was appended. The queue is now synchronized to that verified validation and checkpoint.


### A3 step-cap arm at iteration 1100

Validation Dice is 0.290616 (mIoU 0.223056), +0.000196 from iteration 1050. The best A3 checkpoint now exceeds source Dice 0.283467 by 0.007149. Performance remains near its gradual plateau, with no sustained decline or expansion trigger; continue as planned.

Live heartbeat at 2026-11-27 21:49 CST: A1_lr1e-6 reached iteration 1,580 (latest validation 1,550 Dice 0.294296); A3 completed validation at iteration 1,100 (Dice 0.290616). Both workers remain active on separate GPUs.


### A1_lr1e-6 at iteration 1600

Validation Dice is 0.294718 (mIoU 0.225407), +0.000422 from iteration 1550 and +0.011251 vs source Dice 0.283467. The gain is still incremental; continue because there is no sustained collapse and the fixed 2,000-visit budget is not complete.

Live heartbeat at 2026-11-27 21:54 CST: A1_lr1e-6 is at iteration 1,610 after its iteration-1,600 validation (Dice 0.294718); A3 is at iteration 1,130 with latest validation at 1,100 (Dice 0.290616). Both training processes remain active.


### A3 step-cap arm at iteration 1150

Validation Dice is 0.291478 (mIoU 0.223507), +0.000862 from iteration 1100. The best checkpoint improves to +0.008011 over source Dice 0.283467, still below the >0.38 objective. The gradual stable trajectory continues under the step cap; complete the planned budget.

Live heartbeat at 2026-11-27 21:57 CST: A1_lr1e-6 reached iteration 1,640 (latest validation 1,600 Dice 0.294718); A3 validated iteration 1,150 (Dice 0.291478) and is active. Both GPUs remain allocated to these runs.


### A1_lr1e-6 at iteration 1650

Validation Dice is 0.295510 (mIoU 0.225854), up 0.000792 from iteration 1600 and +0.012043 over source Dice 0.283467. The steady gain continues; this is still far below target, but no collapse criterion has been met, so continue.

Live heartbeat at 2026-11-27 21:59 CST: A1 completed validation at 1,650 (Dice 0.295510); A3 reached iteration 1,170 with latest validation at 1,150 (Dice 0.291478). Both runs remain active.


### A1_lr1e-6 at iteration 1700

Validation Dice is 0.297226 (mIoU 0.226890), a +0.001716 increase from iteration 1650. This is the largest recent incremental gain and +0.013759 vs source Dice 0.283467. It remains below the >0.38 goal; continue to 2,000 visits.

### A3 step-cap arm at iteration 1200

Validation Dice is 0.292126 (mIoU 0.223905), +0.000648 from iteration 1150 and +0.008659 vs source. Both trajectories continue improving without the sustained expansion/collapse gate; neither has reached its fixed budget.

Live heartbeat at 2026-11-27 22:05 CST: A1 and A3 completed validations at iterations 1,700 and 1,200 respectively; both trainers remain active on their assigned GPUs.


### A1_lr1e-6 at iteration 1750

Validation Dice is 0.299142 (mIoU 0.228039), +0.001916 from iteration 1700 and +0.015675 vs source Dice 0.283467. This is a notable gain while the run remains stable; it is still below the >0.38 goal and has 250 visits remaining. Continue to the fixed budget.

### A3 step-cap arm at iteration 1250

Validation Dice is 0.292430 (mIoU 0.224037), +0.000304 from iteration 1200. The run has a steady but smaller gain under 5e-4 updates; continue to 2,000 visits.

Live heartbeat at 2026-11-27 22:14 CST: A1 is at iteration 1,770 following its 1,750 validation; A3 is at iteration 1,270 following its 1,250 validation. Both processes remain active on their respective GPUs.


### A1_lr1e-6 at iteration 1800

Validation Dice is 0.299426 (mIoU 0.228157), +0.000284 from iteration 1750. It remains +0.015959 over source Dice 0.283467; recent performance is near-flat but stable, with 200 case visits left.

### A3 step-cap arm at iteration 1300

Validation Dice is 0.293006 (mIoU 0.224397), +0.000576 from iteration 1250 and +0.009539 vs source. Both arms remain below the project target but have no persistent deterioration triggering the collapse stop rule.

Live heartbeat at 2026-11-27 22:19 CST: A1 and A3 have completed validation at iterations 1,800 and 1,300; both remain active.


### A1_lr1e-6 at iteration 1850

Validation Dice is 0.299555 (mIoU 0.228203), +0.000129 from iteration 1800. It is nearly flat at this node but remains +0.016088 vs source Dice 0.283467. The run is within 150 visits of its budget and has not met the multi-node collapse gate.

### A3 step-cap arm at iteration 1350

Validation Dice is 0.293526 (mIoU 0.224765), +0.000520 from iteration 1300 and +0.010059 vs source. Continue the fixed training budget.

Live heartbeat at 2026-11-27 22:30 CST: A1 reached iteration 1,870 after validation at 1,850; A3 reached 1,380 after validation at 1,350. Both trainers and five downstream watchers are active.


### A3 step-cap arm at iteration 1400

Validation Dice is 0.294191 (mIoU 0.225117), +0.000665 from iteration 1350 and +0.010724 vs source Dice 0.283467. The gradual improvement continues with capped updates.

Live heartbeat at 2026-11-27 22:34 CST: A1_lr1e-6 remains active near iteration 1,890, latest completed validation 1,850 (Dice 0.299555); A3 completed validation at 1,400 (Dice 0.294191) and continues. Both GPUs remain allocated.


### A1_lr1e-6 at iteration 1900

Validation Dice is 0.299673 (mIoU 0.228192), +0.000118 from iteration 1850. Its trajectory is near a plateau but has not triggered sustained collapse; 100 case visits remain.

Live heartbeat at 2026-11-27 22:35 CST: A1 validated at 1,900 and remains active; A3 is at iteration 1,410, latest validation 1,400 Dice 0.294191. Both workers remain active.


### A3 step-cap arm at iteration 1450

Validation Dice is 0.294791 (mIoU 0.225431), +0.000600 from iteration 1400 and +0.011324 vs source Dice 0.283467. Performance continues a stable incremental rise under the applied step cap.

Live heartbeat at 2026-11-27 22:41 CST: A1 reached iteration 1,950 and is approaching its final 2,000-visit validation; latest completed result is iteration 1,900 Dice 0.299673. A3 validated iteration 1,450 Dice 0.294791. Both workers remain active.


### A1_lr1e-6 at iteration 1950

Validation Dice is 0.300594 (mIoU 0.228799), +0.000921 from iteration 1900 and +0.017127 vs source Dice 0.283467. This is a modest recovery from the near-flat prior nodes; 50 visits remain before the budget endpoint.


### A1_lr1e-6 fixed budget complete

The run completed 2,000 case visits and validated Dice 0.301177 (mIoU 0.229205), +0.000583 from iteration 1950 and +0.017710 over source Dice 0.283467. The best checkpoint is the 2,000-visit result unless later checkpoint inventory indicates otherwise. It completed 953 optimizer steps from 1,000 attempted case-gradient batches, with 47 skipped; this distinction is important for update-budget interpretation. It did not reach the >0.38 target.

Live queue transition at 2026-11-27 22:49 CST: A1 has ended. The persistent watcher launched B2 local PE on physical GPU0 (PID 3844019); A3 step-cap remains active on GPU1 at approximately iteration 1,490. A2 and B1 remain queued, and all detached watchers remain alive.


A1 checkpoint verification: the final best artifact is `best_iteration_002000_dice_0.301177.pt`; the 2,000-visit checkpoint is also the best.

### A3 step-cap arm at iteration 1500

Validation Dice is 0.296720 (mIoU 0.226631), improving +0.001929 from iteration 1450 and +0.013253 vs source Dice 0.283467. The rise is larger than recent increments but remains below the project target. Continue to 2,000 visits.

Queue verification at 2026-11-27 22:49 CST: B2 local-PE is confirmed running on GPU0 (PID 3844019); A3 remains on GPU1 at iteration 1,510. A1 has completed at 2,000 visits with its final best checkpoint recorded. A2 and B1 remain queued for free-GPU triggers.


Live heartbeat at 2026-11-27 22:51 CST: A3 step-cap is at iteration 1,520 (latest validation 1,500 Dice 0.296720); B2 local-PE began with source validation Dice 0.283467 and has reached iteration 10. Both GPU0 and GPU1 are running formal jobs at high utilization. A2 and B1 are still queued.


### A3 step-cap arm at iteration 1550

Validation Dice is 0.297926 (mIoU 0.227294), +0.001206 from iteration 1500 and +0.014459 vs source Dice 0.283467. The gradual improvement remains stable under the cap; continue the remaining 450 visits.

Live heartbeat at 2026-11-27 22:54 CST: A3 validated at iteration 1,550 and is active; B2 local-PE has reached iteration 40 after its source validation. Both GPUs remain assigned to formal runs.


### B2 local-PE strategy at iteration 50

Validation Dice is 0.284365 (mIoU 0.218387), +0.000898 from the source validation Dice 0.283467. This is an early point and does not support an outcome claim yet. Continue the 2,000-visit run.

Live heartbeat at 2026-11-27 22:57 CST: A3 reached iteration 1,580 (latest validation 1,550 Dice 0.297926); B2 has validated iteration 50 Dice 0.284365. Both jobs remain active.


### A3 step-cap arm at iteration 1600

Validation Dice is 0.298897 (mIoU 0.227848), +0.000971 from iteration 1550 and +0.015430 vs source Dice 0.283467. The best score continues to improve under the update cap. There are 400 visits left.

Live heartbeat at 2026-11-27 23:01 CST: A3 validated iteration 1,600 Dice 0.298897 and continues; B2 local-PE reached iteration 80 after its latest validation at 50 (Dice 0.284365).


### B2 local-PE strategy at iteration 100

Validation Dice is 0.286366 (mIoU 0.219948), +0.002001 vs iteration 50 and +0.002899 over source. This early improvement is encouraging but not yet evidence of stable gains; continue.

Live heartbeat at 2026-11-27 23:03 CST: A3 step-cap reached iteration 1,620 (last validation 1,600 Dice 0.298897); B2 local-PE completed validation at 100 (Dice 0.286366). Both jobs remain active.


### A3 step-cap arm at iteration 1650

Validation Dice is 0.299778 (mIoU 0.228278), +0.000881 from iteration 1600 and +0.016311 vs source Dice 0.283467. The trajectory remains gradually positive under the cap. Continue the remaining 350 visits.

Live heartbeat at 2026-11-27 23:08 CST: A3 validated iteration 1,650 (Dice 0.299778); B2 local-PE is at iteration 130 with validation at 100 (Dice 0.286366). Both processes remain active.


### B2 local-PE strategy at iteration 150

Validation Dice is 0.289292 (mIoU 0.222207), +0.002926 from iteration 100 and +0.005825 over source. This is an early positive trend; no stability conclusion yet. Continue the 2,000-visit budget.

Live heartbeat at 2026-11-27 23:12 CST: A3 reached iteration 1,680 (latest validation 1,650 Dice 0.299778); B2 validated iteration 150 Dice 0.289292 and reached iteration 160. Both jobs remain active.


### A3 step-cap arm at iteration 1700

Validation Dice is 0.301175 (mIoU 0.229242), +0.001397 from iteration 1650 and +0.017708 over source Dice 0.283467. The stable upward trend continues; 300 visits remain.

### B2 local-PE strategy at iteration 200

Validation Dice is 0.289787 (mIoU 0.222558), +0.000495 from iteration 150 and +0.006320 vs source. The early improvement is holding; this remains exploratory until later validations.

Live heartbeat at 2026-11-27 23:19 CST: A3 completed validation at 1,700 and reached iteration 1,730; B2 completed validation at 200 and remains active. Both cards are allocated to formal experiments.


### A3 step-cap arm at iteration 1750

Validation Dice is 0.302601 (mIoU 0.230190), +0.001426 from iteration 1700 and +0.019134 vs source Dice 0.283467. The continued improvement suggests the run is still benefiting from updates; 250 visits remain.

Live heartbeat at 2026-11-27 23:22 CST: A3 validated iteration 1,750 (Dice 0.302601), B2 local-PE is at iteration 210 after its iteration-200 validation (Dice 0.289787). Both runs remain active.


### A3 step-cap arm at iteration 1800

Validation Dice is 0.302786 (mIoU 0.230322), +0.000185 from iteration 1750 and +0.019319 vs source. The curve is nearly flat at this node, yet remains stable and has 200 visits left.

### B2 local-PE strategy at iteration 250

Validation Dice is 0.291001 (mIoU 0.223356), +0.001214 from iteration 200 and +0.007534 vs source. The early gains persist, but this remains a partial trajectory.

Live heartbeat at 2026-11-27 23:28 CST: A3 is at iteration 1,800 after validation; B2 validated iteration 250 and is active. Both GPUs remain busy with formal jobs.


### B2 local-PE strategy at iteration 300

Validation Dice is 0.294496 (mIoU 0.225397), +0.003495 from iteration 250 and +0.011029 over source Dice. This is a strong interim gain; continue to determine whether it holds.

Live heartbeat at 2026-11-27 23:35 CST: A3 step-cap remains active at iteration 1,840 (latest validation 1,800 Dice 0.302786); B2 has validated iteration 300 Dice 0.294496. Both processes are compute-active on separate cards.


### A3 step-cap arm at iteration 1850

Validation Dice is 0.302867 (mIoU 0.230284), nearly flat from iteration 1800 (+0.000081), while remaining +0.019400 vs source. There are 150 visits left; no collapse gate is triggered.

Live heartbeat at 2026-11-27 23:37 CST: A3 validated at 1,850; B2 is at iteration 310 with latest validation 300 Dice 0.294496. Both workers continue.


### B2 local-PE strategy at iteration 350

Validation Dice is 0.301087 (mIoU 0.229394), a +0.006591 jump from iteration 300 and +0.017620 over source. This is a strong interim result but must be confirmed across subsequent nodes and the full budget.

Live heartbeat at 2026-11-27 23:43 CST: A3 is at iteration 1,890 (latest validation 1,850 Dice 0.302867); B2 validated iteration 350 Dice 0.301087. Both workers remain active.


### A3 step-cap arm at iteration 1900

Validation Dice is 0.302899 (mIoU 0.230233), only +0.000032 from iteration 1850. The run is essentially plateaued near 0.303, +0.019432 vs source, with 100 visits remaining.

Live heartbeat at 2026-11-27 23:46 CST: A3 validated iteration 1,900; B2 reached iteration 370 after its iteration-350 validation (Dice 0.301087). Both jobs remain active.


### B2 local-PE strategy at iteration 400

Validation Dice is 0.304648 (mIoU 0.231824), +0.003561 from iteration 350 and +0.021181 over source. This is an encouraging interim result; continue to test stability at the remaining nodes and fixed budget.

Live heartbeat at 2026-11-27 23:51 CST: A3 reached iteration 1,950 (latest validation at 1,900 Dice 0.302899); B2 completed validation at iteration 400 Dice 0.304648. Both processes remain active.


### A3 step-cap arm at iteration 1950

Validation Dice is 0.303671 (mIoU 0.230735), +0.000772 from iteration 1900. The trajectory remains stable and continues to edge up; 50 visits remain.

Live heartbeat at 2026-11-27 23:52 CST: A3 validated at iteration 1,950 and remains active; B2 is at iteration 410 after validation at 400 Dice 0.304648.


### A3 step-cap arm fixed budget complete

A3 completed 2,000 case visits and validation Dice 0.304014 (mIoU 0.230840), +0.000343 from iteration 1950 and +0.020547 vs source Dice 0.283467. The final score is below the >0.38 goal but stable. Best checkpoint is `best_iteration_002000_dice_0.304014.pt`. It completed 953 optimizer steps from 1,000 case visits with 47 skipped; each applied update was capped at 5e-4, cumulative path 0.4765, source-relative drift 0.40682.

Queue transition at 2026-11-28 00:00 CST: A3 ended on GPU1. The A2 cases-4 experiment started there (PID 3925745) while B2 local-PE continues on GPU0 (PID 3844019). B1 remains queued; both GPUs are again assigned to formal work.


Live heartbeat at 2026-11-28 00:04 CST: B2 local-PE reached iteration 500 (latest validation 450 Dice 0.305409); A2 cases-4 reached iteration 20 with source validation at 0 (Dice 0.283467). Both workers remain active on separate GPUs.


### B2 local-PE strategy at iteration 500

Validation Dice is 0.303753 (mIoU 0.230792), -0.001656 from iteration 450 but still +0.020286 vs source. This shows short-term variation after the 400–450 gain; continue without selecting on this single node.

Live heartbeat at 2026-11-28 00:05 CST: B2 validated iteration 500; A2 is at iteration 30 with source validation at 0. Both runs continue on separate GPUs.


### B2 local-PE strategy at iteration 550

Validation Dice is 0.307613 (mIoU 0.233565), +0.003860 from iteration 500 and +0.024146 vs source. The upward trend is strengthening, though the run is still below its full budget.

### A2 cases-4 at iteration 100

Validation Dice is 0.284485 (mIoU 0.218472), +0.001018 vs source. This is an early baseline point for the 4-case accumulation arm; later comparisons must include successful optimizer steps and case visits.

Live heartbeat at 2026-11-28 00:14 CST: B2 validated at iteration 550 (Dice 0.307613); A2 validated at iteration 100 (Dice 0.284485). Both remain active on separate GPUs.


### B2 local-PE strategy at iteration 600

Validation Dice is 0.310713 (mIoU 0.235631), +0.006960 from iteration 550 and +0.027246 vs source. This is a sizeable interim gain; it still requires confirmation over the longer run.

Live heartbeat at 2026-11-28 00:20 CST: B2 validated at iteration 600 (Dice 0.310713); A2 is at iteration 140 with latest validation at 100 (Dice 0.284485). Both jobs remain active on separate GPUs.


### B2 local-PE strategy at iteration 650

Validation Dice is 0.313921 (mIoU 0.238100), +0.003208 from iteration 600 and +0.030454 vs source. The gain has persisted across several consecutive validation nodes, though a full-budget result is still needed.

Live heartbeat at 2026-11-28 00:28 CST: B2 validated at 650 (Dice 0.313921); A2 has reached iteration 190 with latest validation at 100 (Dice 0.284485). Both remain active.


### A2 cases-4 at iteration 200

Validation Dice is 0.286415 (mIoU 0.219991), +0.001930 from iteration 100 and +0.002948 vs source. The early rise is small; continue, recording the effective optimizer step count at later checkpoints.

Live heartbeat at 2026-11-28 00:29 CST: A2 validated at 200; B2 is at iteration 660 after validation 650 Dice 0.313921. Both jobs remain active.


### B2 local-PE strategy at iteration 700

Validation Dice is 0.314974 (mIoU 0.238700), +0.001053 from iteration 650 and +0.031507 vs source. The trajectory has slowed but remains near its current high; continue the full budget.

Live heartbeat at 2026-11-28 00:34 CST: B2 validated at 700 (Dice 0.314974); A2 reached iteration 230 after validation at 200 Dice 0.286415. Both continue on their assigned GPUs.


### B2 local-PE strategy at iteration 750

Validation Dice is 0.311514 (mIoU 0.235604), -0.003460 from iteration 700 but still +0.028047 vs source. This confirms meaningful short-term variability; retain the full-budget trajectory before judging the strategy.

Live heartbeat at 2026-11-28 00:44 CST: B2 is at iteration 760 (validation 750 Dice 0.311514); A2 cases-4 reached iteration 300 with latest validation at 200 (Dice 0.286415). Both remain active on separate GPUs.


### A2 cases-4 at iteration 300

Validation Dice is 0.289464 (mIoU 0.222427), +0.003049 from iteration 200 and +0.005997 vs source. The modest increase is encouraging, but the accumulation arm still needs a longer trajectory and optimizer-step accounting.

Live heartbeat at 2026-11-28 00:45 CST: A2 validated at 300 (Dice 0.289464); B2 is at iteration 780 after its iteration-750 validation (Dice 0.311514). Both are active.


### B2 local-PE strategy at iteration 800

Validation Dice is 0.312554 (mIoU 0.236149), +0.001040 from iteration 750 and +0.029087 vs source. The strategy remains above 0.31 but varies across nodes. Continue for a full-budget assessment.

Live heartbeat at 2026-11-28 00:50 CST: B2 validated at iteration 800 (Dice 0.312554); A2 reached iteration 340 with latest validation 300 Dice 0.289464.


### B2 local-PE strategy at iteration 850

Validation Dice is 0.312357 (mIoU 0.235586), only -0.000197 from iteration 800, and +0.028890 vs source. It has held near 0.31 for several nodes after its rise.

Live heartbeat at 2026-11-28 00:58 CST: B2 validated at 850; A2 is at iteration 390 with latest validation 300 Dice 0.289464. Both remain active.


### A2 cases-4 at iteration 400

Validation Dice is 0.293890 (mIoU 0.225322), +0.004426 from iteration 300 and +0.010423 vs source. This is a stronger interim improvement than the prior interval; continue and compare optimizer steps to the two-case baseline.

Live heartbeat at 2026-11-28 01:00 CST: A2 validated at iteration 400; B2 is at iteration 870 after validation at 850 Dice 0.312357. Both jobs remain active.


### B2 local-PE strategy at iteration 900

Validation Dice is 0.311646 (mIoU 0.234752), -0.000711 from iteration 850 and +0.028179 vs source. Performance remains around 0.312 with modest oscillation.

Live heartbeat at 2026-11-28 01:04 CST: B2 validated at 900 (Dice 0.311646); A2 reached iteration 440 after validation at 400 Dice 0.293890. Both jobs remain active.


### B2 local-PE strategy at iteration 950

Validation Dice is 0.311156 (mIoU 0.235132), -0.000490 from iteration 900 and +0.027689 vs source. B2 remains near 0.31 with small oscillation.

Live heartbeat at 2026-11-28 01:12 CST: B2 validated at 950; A2 reached iteration 490 after validation 400 Dice 0.293890. Both jobs remain active.


### A2 cases-4 at iteration 500

Validation Dice is 0.298603 (mIoU 0.228158), +0.004713 from iteration 400 and +0.015136 vs source. This arm shows a clearer early gain; assess later nodes alongside its lower optimizer-step count.

Live heartbeat at 2026-11-28 01:13 CST: A2 validated at 500 (Dice 0.298603); B2 reached iteration 960 after validation at 950 Dice 0.311156. Both remain active.


### B2 local-PE strategy at iteration 1000

Validation Dice is 0.312937 (mIoU 0.237086), +0.001781 from iteration 950 and +0.029470 vs source. The improvement remains near the high plateau; half the planned visit budget remains.

Live heartbeat at 2026-11-28 01:18 CST: B2 validated iteration 1,000; A2 reached iteration 540 after iteration-500 validation Dice 0.298603. Both continue on separate GPUs.


### B2 local-PE strategy at iteration 1050

Validation Dice is 0.308352 (mIoU 0.233213), -0.004585 from iteration 1000 but still +0.024885 vs source. This is the largest decline in the recent sequence; treat the previous high as provisional and continue monitoring for repeated drops.

Live heartbeat at 2026-11-28 01:26 CST: B2 validated at 1,050; A2 reached iteration 590 after validation 500 Dice 0.298603. Both jobs remain active.


### A2 cases-4 at iteration 600

Validation Dice is 0.303838 (mIoU 0.231335), +0.005235 from iteration 500 and +0.020371 vs source. This is a solid interim gain; continue and track optimizer steps (case accumulation changes the effective update budget).

Live heartbeat at 2026-11-28 01:29 CST: A2 validated iteration 600 (Dice 0.303838); B2 remains active at iteration 1,060 with latest validation at 1,050 Dice 0.308352. Both jobs remain alive.


Live heartbeat at 2026-11-28 01:33 CST: B2 local-PE is at iteration 1090 (latest validation 1050, Dice 0.308352); A2 cases-4 is at iteration 630 (latest validation 600, Dice 0.303838). Both formal jobs are active on separate physical GPUs with approximately 8.7–9.1 GiB allocated each.


### B2 PE-allocation validity audit (2026-11-28 01:37 CST)

The fixed pixel-confidence cache stores reliability `1-U_pixel` only in the valid ROI and leaves padded/outside-ROI voxels at zero. B2 computes its local low-strategy weight as `(1 - PE_reliability) * view_agreement * Dynamic-hard confidence`; the Dynamic-hard confidence cache is approximately one outside the ROI. For case `0019971803`, ROI voxels have mean PE reliability 0.999792, mean Dynamic-hard confidence 0.999662, and mean `(1-PE reliability)*confidence` 0.000143. Outside the ROI, the corresponding means are 0, 1, and 1. Thus the current B2 calculation gives the padded region high low-strategy weight, and its logged mean low-strategy weight 0.7253 at iteration 1,050 is not a measure of valid-ROI uncertainty support. The run remains unchanged and should complete under its registered config, but it is not a clean test of PE-local allocation without an ROI mask. After completion, decide whether a corrected masked follow-up can be queued without displacing stronger experiments.


### Corrected B2 follow-up queued

Added `B2_roi_masked_local_pe_lr5e-6` as an independent 2,000-visit follow-up. Its local low-strategy weight is explicitly multiplied by the cached valid-ROI mask from Dynamic-hard geometry, so padded voxels cannot receive uncertainty-driven weight merely because the PE map is undefined there. This is a targeted protocol correction based on the audit above, not a change to the active B2 run. A detached watcher waits until both B1 single-strategy arms finish and then launches the corrected arm on an idle GPU, resuming from `latest.pt` if it exits early.


Live heartbeat at 2026-11-28 01:45 CST: B2 local-PE reached validation iteration 1,150 Dice 0.316571 / mIoU 0.240996 (+0.006609 from 1,100; +0.033104 vs source). A2 cases-4 reached validation iteration 700 Dice 0.307855 / mIoU 0.234217 (+0.004017 from 600; +0.024388 vs source). Both remain active. B2's recent rebound is retained, but the padding audit still limits mechanism attribution; the separately queued ROI-masked follow-up will test that issue.


### Metric and update check at iterations 1,150 / 700

At B2 iteration 1,150 the validation set (44 cases) has Precision 0.3140, Recall 0.4724, HD95 86.92 mm, and ASD 50.83 mm; there is no current distance-metric infinity. Its latest completed summary at 1,150 records 547 optimizer steps, cumulative update norm 1.3210, and source-relative parameter drift 1.1569. At A2 iteration 700, Precision and Recall are 0.3720 and 0.3728; HD95/ASD are infinite because at least one prediction/label surface is empty. The latest summary records 167 optimizer steps, cumulative update norm 0.4032, and source-relative drift 0.3609. These are interim and use the existing 44-case validation set.


Live heartbeat at 2026-11-28 01:49 CST: B2 remains active at iteration 1190 after validation 1,150 (Dice 0.316571); A2 remains active at iteration 740 after validation 700 (Dice 0.307855). No new validation node completed during this check. Both GPUs remain occupied by these formal jobs; queue watchers are alive.


### B2 iteration 1,200: modest Dice increase with expansion signal

Validation Dice is 0.317988 / mIoU 0.242189, +0.001417 from iteration 1,150 and +0.034521 vs source. Precision declined from 0.3140 to 0.3032 while Recall rose from 0.4724 to 0.5110. Mean predicted foreground volume increased from 5,639 to 7,580 voxels (+34.4%); HD95/ASD are 90.56/52.43 mm. This is one concerning interval, not yet a stop gate. Keep the run active and review subsequent volume, Precision/Recall, and Dice nodes. The latest summary records 571 optimizer steps, cumulative update norm 1.4198, source-relative drift 1.2485, and mean local low-strategy weight 0.7236, consistent with the previously noted padding contamination.


Live heartbeat at 2026-11-28 01:54 CST: B2 is active at iteration 1230 (validated 1,200, Dice 0.317988); A2 is active at iteration 790 (validated 700, Dice 0.307855). Each occupies its own GPU; both validation records and checkpoints are retained. No additional validation node was present at this review.


### A2 cases-4 at iteration 800

Validation Dice is 0.309617 / mIoU 0.235069, up 0.001762 from iteration700. Precision 0.3692 and Recall 0.3748 remain balanced; mean predicted foreground volume is 2,612 voxels vs 2,580 at 700, with 11 empty predictions at both nodes. HD95/ASD remain infinite due empty surfaces. The latest summary records 192 optimizer steps from 800 case visits, cumulative update norm 0.4652, and source-relative drift 0.4145. This arm is improving gradually without a current volume-expansion signal; continue to the planned budget.


### B2 stopped at the sustained foreground-expansion gate (iteration 1,250)

B2 was stopped after its iteration-1,250 checkpoint. The five consecutive validation nodes 1,050–1,250 show mean predicted volume 3,717 → 4,373 → 5,639 → 7,580 → 9,888 voxels; Precision 0.3376 → 0.3297 → 0.3140 → 0.3032 → 0.2848; and Recall 0.4213 → 0.4359 → 0.4724 → 0.5110 → 0.5284. Dice fell to 0.306028 at 1,250 from 0.317988 at 1,200. This satisfies the planned multi-node collapse review and avoids extending a run whose PE allocation is also contaminated by padded voxels. Best checkpoint is iteration 1,200 Dice 0.317988; latest checkpoint at 1,250 and logs remain. The queue watcher now treats `stopped_collapse_gate` as terminal, so it cannot restart this arm. GPU0 is released for B1 High-only while A2 continues on GPU1. A separate valid-ROI-masked B2 follow-up remains queued after both B1 arms.


### GPU0 handoff to B1 High-only (2026-11-28 02:05 CST)

After B2 hit its sustained-expansion gate at iteration 1,250, the queued B1 High-only arm started on GPU0 (PID 4017576); A2 continues on GPU1. B1 has reached iteration90 and its first validation at 50 is Dice 0.284493 / mIoU 0.218464, near the shared source baseline; this is only an early node. A2 has reached iteration850 after its iteration800 validation of Dice 0.309617. Both formal runs are active; the B1 watcher is set to launch Low-only after High-only completes.


Live heartbeat at 2026-11-28 02:06 CST: A2 cases-4 is active at iteration 860 (latest validation 800, Dice 0.309617). B1 High-only is active on GPU0 at iteration 110 after iteration-100 validation Dice 0.286308. Both GPUs remain assigned to formal jobs; the persistent watcher will sequence B1 Low-only and then the ROI-masked B2 follow-up.


Live heartbeat at 2026-11-28 02:08 CST: A2 is active on GPU1 at iteration 880 (latest validation 800, Dice 0.309617); B1 High-only is active on GPU0 at iteration 150 (latest validation 100, Dice 0.286308). No new validation checkpoint has completed since the preceding review.


### B1 High-only early node

B1 High-only validation at iteration150 is Dice 0.289816 / mIoU 0.222658, up 0.003508 from iteration100 and close to the source baseline. Precision/Recall are 0.3601/0.3486; HD95/ASD are infinite because an empty surface remains. It is too early to conclude single-strategy effectiveness; continue the arm. A2 remains active at iteration 890 after iteration800 Dice 0.309617. Review timestamp 2026-11-28 02:09 CST.


### A2 cases-4 at iteration 900

A2 validation Dice is 0.310814 / mIoU 0.235665, +0.001198 from iteration800. Precision/Recall are 0.3669/0.3765; predicted foreground volume is 2,652 voxels (vs 2,612 at 800), with 9 empty predictions (down from 11). These nodes continue the gradual improvement without a volume-expansion trend. HD95/ASD remain infinite because some predictions have empty surfaces. The latest summary records 217 optimizer steps from 900 case visits, cumulative update norm 0.5290, and source-relative drift 0.4709. Continue the full budget.


### B1 High-only at iteration 200

Validation Dice is 0.291268 / mIoU 0.223788, up 0.001452 from iteration150 and +0.007801 vs source. Precision/Recall are 0.3586/0.3537; mean predicted volume 2,405 voxels and 12 empty predictions, close to the source baseline. HD95/ASD remain infinite due empty surfaces. The arm is still early and has no expansion signal; continue to planned budget. A2 is active at iteration910 after iteration900 validation Dice 0.310814.


Live heartbeat at 2026-11-28 02:14 CST: A2 cases-4 is active at iteration 930 after validation 900 Dice 0.310814; B1 High-only is active at iteration 250 after validation 200 Dice 0.291268. Both continue on separate GPUs.


### B1 High-only at iteration 250

B1 High-only has improved to Dice 0.295923 / mIoU 0.226890, +0.004655 from iteration200 and +0.012456 vs source. Precision/Recall are 0.3706/0.3615; mean predicted volume is 2,492 voxels, with 11 empty predictions. The modest gain is not yet a full-budget result; keep training. A2 is active at iteration 940 after iteration900 Dice 0.310814.


Live heartbeat at 2026-11-28 02:18 CST: A2 cases-4 is active at iteration 950 (latest validation 900 Dice 0.310814); B1 High-only is active at iteration 300 (latest validation 250 Dice 0.295923). Both GPUs are busy with formal experiments; the next B1 validation will be reviewed at iteration300.


### B1 High-only at iteration 300

Dice is 0.298946 / mIoU 0.228789, +0.003022 from iteration250. Precision/Recall are 0.3683/0.3667; predicted foreground volume is 2,558 voxels with 11 empty cases. The trajectory remains close to source volume and continues a gradual Dice rise without a current overexpansion signal. HD95/ASD remain infinite due empty surfaces. Continue. A2 is active at iteration 960 after iteration900 validation Dice 0.310814. Review time: 2026-11-28 02:19 CST.


### B1 High-only at iteration 350

Validation Dice is 0.298371 / mIoU 0.227740, down 0.000575 from iteration300. Precision/Recall are 0.3669/0.3660. Mean predicted volume continues near-stable: 2,492 → 2,558 → 2,590 voxels over iterations250/300/350; 11 predictions remain empty. There is no sustained expansion or collapse signal, so continue to the fixed budget. A2 remains active at iteration 990 with latest validation at 900 Dice 0.310814. Review 2026-11-28 02:22 CST.


### A2 cases-4 at iteration 1,000

A2 reached Dice 0.313180 / mIoU 0.237370, +0.002365 from iteration900 and +0.029713 vs source. Precision/Recall are 0.3649/0.3808. Mean predicted volume rose modestly from 2,652 to 2,698 voxels; empty predictions remain 9. No expansion pattern is present. HD95/ASD are infinite due empty surfaces. The run has 242 optimizer steps for 1,000 case visits, cumulative update norm 0.5905, and source-relative drift 0.5243. This is the best A2 validation so far; continue to 2,000 visits.


### B1 High-only at iteration 400

Validation Dice is 0.300242 / mIoU 0.228718, +0.001296 from iteration350. Precision/Recall are 0.3680/0.3672. Mean predicted volume is 2,603 voxels, continuing the stable trajectory (2,558 at 300; 2,590 at 350); empty predictions remain 11. The High-only arm has not shown sustained foreground expansion through 400, so continue. A2 remains active at iteration 1010 after its iteration1000 Dice 0.313180. Review 2026-11-28 02:26 CST.


### B1 High-only at iteration 450

Validation Dice is 0.298193 / mIoU 0.227449, down 0.002049 from 400. Precision/Recall are 0.3667/0.3641; mean predicted foreground volume is 2,582 voxels with 11 empty cases. Across 300–450 Dice stays near 0.298–0.300 and volume near 2.56–2.60k, without an expansion trend. Continue to the planned budget. A2 remains active at iteration 1020 after validation at 1,000 Dice 0.313180. Review 2026-11-28 02:28 CST.


### B1 High-only at iteration 500

Validation Dice is 0.295281 / mIoU 0.225383, down 0.002912 from iteration450. Precision/Recall are 0.3653/0.3607. Mean predicted volume remains stable at 2,575 voxels with 11 empty predictions; across 350–500 it stayed in a narrow 2,575–2,603 range while Dice varied from 0.295–0.300. There is no persistent collapse or expansion gate; continue to 2,000. A2 is active at iteration 1040 after iteration1000 Dice 0.313180. Review 2026-11-28 02:31 CST.


### B1 High-only at iteration 550

Validation Dice is 0.298213 / mIoU 0.227223, +0.002932 from iteration500. Precision/Recall are 0.3660/0.3643; mean predicted volume is 2,613 voxels with 11 empty cases. Across iterations400–550, volume remains 2.58–2.61k and Precision/Recall stay near 0.365–0.368, with modest Dice oscillation and no collapse signal. Continue to the fixed budget. A2 remains active at iteration 1060 after validation1000 Dice 0.313180. Review 2026-11-28 02:34 CST.


Live heartbeat at 2026-11-28 02:34 CST: A2 cases-4 remains active at iteration 1070 (validation1000 Dice 0.313180); B1 High-only remains active at iteration 570 (validation550 Dice 0.298213). No newer validation nodes were present at this review. Both GPUs remain assigned to formal experiments; B1 Low-only and ROI-masked B2 are still queued.


### B1 High-only at iteration 600

Dice is 0.298152 / mIoU 0.226981, essentially unchanged from 550. Precision/Recall are 0.3630/0.3650; mean predicted foreground volume is 2,639 voxels with 11 empty cases. The 400–600 trajectory remains volume-stable (2.58–2.64k) and has not crossed a collapse gate. Continue to full budget. A2 remains active at iteration 1080 after validation1000 Dice 0.313180. Review 2026-11-28 02:37 CST.


### B1 High-only at iteration 650

Validation Dice is 0.300102 / mIoU 0.228317, +0.001950 from iteration600. Precision/Recall are 0.3621/0.3680; mean predicted volume is 2,677 voxels, with 11 empty predictions. Volume has risen slightly but remains near the baseline scale and without the rapid multi-node expansion seen in failed runs. Continue to the full budget. A2 is active at iteration 1100 after iteration1000 Dice 0.313180. Review 2026-11-28 02:40 CST.


### A2 cases-4 at iteration 1,100

Validation Dice is 0.315891 / mIoU 0.239416, +0.002711 from iteration1,000. Precision/Recall are 0.3597/0.3876; mean predicted foreground volume is 2,782 voxels and empty predictions decreased from 9 to 8. This is gradual volume growth rather than the rapid expansion pattern seen in failed runs. The latest summary records 267 optimizer steps across 1,100 visits, cumulative update norm 0.6655, and source-relative drift 0.5931. It is the current A2 best; continue to 2,000 visits. B1 High-only remains active at iteration 700 after validation650 Dice 0.300102.


### B1 High-only at iteration 700

Validation Dice is 0.300295 / mIoU 0.228459, +0.000193 from iteration650. Precision/Recall are 0.3613/0.3689; mean predicted volume is 2,698 voxels and 11 cases remain empty. The volume has increased gradually from 2,575 at 500 to 2,698 at 700, without the sharp expansion associated with collapse. Keep the arm running to full budget. A2 reached validation1100 Dice 0.315891 and remains active at iteration 1110. Review 2026-11-28 02:43 CST.


Live heartbeat at 2026-11-28 02:43 CST: A2 cases-4 is active at iteration 1110 (validation1100 Dice 0.315891); B1 High-only is active at iteration 710 (validation700 Dice 0.300295). Both GPU workers and persistent queue watchers remain alive.


### B1 High-only at iteration 750

Validation Dice is 0.302304 / mIoU 0.229626, +0.002009 from iteration700. Precision/Recall are 0.3604/0.3732; mean predicted volume is 2,765 voxels with 11 empty cases. Volume continues a moderate increase from 2,613 at 550 to 2,765 at 750, without abrupt expansion; Dice is improving. Continue to full budget and keep monitoring. A2 remains active at iteration 1130 after validation1100 Dice 0.315891. Review 2026-11-28 02:46 CST.


Live heartbeat at 2026-11-28 02:47 CST: A2 cases-4 is at iteration 1130 (validation1100 Dice 0.315891); B1 High-only is at iteration 770 (validation750 Dice 0.302304). Both training workers are live on separate GPUs; B1 Low-only and ROI-masked B2 remain queued behind B1 completion.


### B1 High-only at iteration 800

Validation Dice is 0.301075 / mIoU 0.228464, down 0.001229 from iteration750 but still +0.017608 vs source. Precision/Recall are 0.3563/0.3714; mean predicted volume is 2,790 voxels and empty predictions decreased to 10. Across 650–800 the volume rose gradually from 2,677 to 2,790; no rapid expansion or sustained Dice collapse is present. Continue the fixed-budget arm. A2 is active at iteration 1150 after validation1100 Dice 0.315891. Review 2026-11-28 02:49 CST.


Live heartbeat at 2026-11-28 02:50 CST: A2 is active at iteration 1160 (latest validation1100 Dice 0.315891); B1 High-only is active at iteration 820 (latest validation800 Dice 0.301075). Both live processes remain assigned to separate GPUs, with the existing queue watchers ready for B1 Low-only and ROI-masked B2.


### B1 High-only at iteration 850

Dice is 0.301165 / mIoU 0.228108, essentially flat vs 800. Precision/Recall are 0.3543/0.3730; mean predicted volume is 2,866 voxels and 10 predictions remain empty. Across 650–850 volume grew gradually from 2,677 to 2,866 (about 7%), while Dice remains near 0.300–0.302; this is not the rapid expansion pattern that triggered B2's stop gate. Continue and review subsequent nodes. A2 is active at iteration 1180 after validation1100 Dice 0.315891. Review 2026-11-28 02:53 CST.


### Live audit at 2026-11-28 02:59 CST

Both formal workers are alive on separate physical cards (A2 on GPU 1, B1 High-only on GPU 0), each using about 8.7–9.1 GiB and sustaining high utilization. A2 cases-4 reached 1,200 case visits; validation Dice/mIoU are 0.318989/0.241309, mean predicted volume 2,910 voxels, and 6 empty predictions. It has 291 optimizer steps, cumulative update norm 0.7538, and source-relative drift 0.6766. Dice improved from 0.315891 at 1,100; predicted volume rose gradually from 2,782 at 1,100, without rapid expansion.

B1 High-only reached 950 visits; validation Dice/mIoU are 0.303511/0.229938, mean predicted volume 2,921 voxels, and 9 empty predictions. It has 452 optimizer steps. Volume increased moderately from 2,866 at 850 and remains far below the severe expansion trajectory that stopped the original B2 arm; continue to the planned 2,000 visits. B1 Low-only and ROI-masked B2 remain queued behind the existing persistent supervisors. Queue metadata has been refreshed from current output summaries.


### B1 High-only at iteration 1,000

B1 High-only reached validation Dice 0.307003 / mIoU 0.232615, up 0.003491 from iteration950. Precision/Recall are 0.3523/0.3855, mean predicted foreground volume is 2,994 voxels, and 9 predictions are empty. The recent volume change (2,866 at 850, 2,921 at 950, 2,994 at 1,000) remains gradual, while Dice improves; continue to 2,000. It has 476 optimizer steps for 1,000 case visits. A2 remains active on the other physical GPU at 1,200 visits, validation Dice 0.318989. Both GPUs are still sustaining >90% utilization with formal training processes. Queue status was synchronized at 03:01 CST.


### B1 High-only at iteration 1,050

Validation Dice is 0.310498 / mIoU 0.235342, up 0.003495 from iteration1,000. Precision/Recall are 0.3500/0.3956; mean predicted foreground volume is 3,118 voxels, with 8 empty predictions. Volume continues to rise gradually from 2,994 at 1,000 (+4.1%), alongside a Dice gain; no collapse gate is indicated. The arm has 500 optimizer steps for 1,050 visits, cumulative update norm 0.881 (from the latest live summary), and source-relative drift 0.681. Continue to 2,000. A2 is still progressing through visits after the iteration1,200 validation Dice 0.318989. Queue and report updated at 03:04 CST.


Live heartbeat at 2026-11-28 03:05 CST: both detached workers remain active on separate physical GPUs. A2 has advanced through case visit 1,260 (latest complete validation at 1,200, Dice 0.318989); B1 High-only is at 1,070 (latest complete validation at 1,050, Dice 0.310498). The validation summaries lag the live visit logs by design and remain the authoritative metric checkpoints. GPU utilization is 98% / 95%, with roughly 8.7 / 9.1 GiB in use. Queue iteration fields were refreshed from the live logs; persistent supervisors for A2, both B1 arms, and ROI-masked B2 remain present.

Live heartbeat at 2026-11-28 03:06 CST: A2 remains active at visit 1,270 and B1 High-only at visit 1,090; both have ongoing per-iteration log updates and no error termination. Latest completed validation checkpoints remain A2=1,200 (Dice 0.318989) and B1=1,050 (Dice 0.310498). Physical GPUs 0 and 1 both report 98% utilization. Updated live iteration metadata in the queue.


### B1 High-only at iteration 1,100

Validation Dice is 0.312179 / mIoU 0.236566, up 0.001681 from 1,050. Latest per-case summary and live training record continue the moderate improvement trajectory; B1 remains well short of its 2,000-visit budget, so continue. A2 has progressed to visit 1,290, with latest completed validation at 1,200 Dice 0.318989. Both physical cards remain at high utilization. The queue was refreshed from live logs and latest validation files at 03:08 CST.


### A2 / B1 validation review at 2026-11-28 03:11 CST

A2 cases-4 reached 1,300 visits with Dice/mIoU 0.314732/0.238128 (down 0.004257 from 1,200); Precision/Recall are 0.3444/0.4016, mean predicted volume 3,002 voxels, and 6 empty cases. It recorded 316 optimizer steps and source-relative LoRA drift 0.7475. The decline is one validation step and volume did not jump; keep the run alive and examine the next node as required by the multi-node gate.

B1 High-only reached 1,150 visits with Dice/mIoU 0.310567/0.235278 (down 0.001612 from 1,100); Precision/Recall are 0.3432/0.4020, mean predicted volume 3,280 voxels, and 8 empty cases. It recorded 546 optimizer steps and source-relative drift 0.7891. Dice is still near its recent plateau; volume growth is moderate, so continue and compare subsequent nodes. Both live workers are still present on separate GPUs (98% and 100% utilization). These trends are not sufficient evidence for a sustained collapse stop. Queue metadata has been synchronized to validation1,300 / 1,150 and current live iteration logs.


### B1 High-only at iteration 1,200

Dice/mIoU are 0.311114/0.235960 (up 0.000548 from 1,150); Precision/Recall are 0.3413/0.4036. Mean predicted volume is 3,318 voxels with 8 empty predictions. Volume growth from 3,118 at 1,050 is gradual across 150 visits and Dice is broadly stable, so continue to 2,000. A2 is progressing at visit 1,330; its latest validation remains 1,300 Dice 0.314732 after a single-node decline from 1,200. Neither trajectory meets the multi-node collapse gate. Both GPU workers remain live; latest queue state synchronized at 03:14 CST.


### B1 High-only at iteration 1,300

Validation Dice/mIoU improved to 0.313280/0.236625 (+0.002166 from 1,200). Precision/Recall are 0.3347/0.4194, mean predicted volume is 3,533 voxels, and 6 predictions are empty. The 1,200–1,300 volume increase is 6.5% and the Dice improved, so it does not meet the sustained collapse criterion; keep running while watching precision and volume. B1 has 616 optimizer steps through 1,300 visits and source-relative drift 0.903. A2 is still active around visit 1,380; its latest validation at 1,300 is 0.314732. Both cards sustain high utilization; queue updated at 03:21 CST.


### A2 and B1 validation review at 2026-11-28 03:24 CST

A2 cases-4 reached its 1,400 validation with Dice/mIoU 0.311802/0.236528 (down 0.002929 from 1,300). Precision recovered from 0.3444 to 0.3560, Recall is 0.4079, mean predicted volume is 3,212 (up 7.0% from 1,300), and empty predictions decreased from 6 to 4. Across 1,200–1,400 Dice has declined at two nodes while volume increased gradually and Precision recovered; this is not a sustained overexpansion pattern. Continue to the next validation and full budget absent stronger collapse evidence.

B1 High-only at validation1,350 has Dice/mIoU 0.313077/0.236423; Precision/Recall 0.3318/0.4251, mean predicted volume 3,615, and 5 empty cases. This remains a plateau near its best despite volume growth. Both formal processes remain live on separate GPUs at 98–99% utilization; queue state updated at 03:24 CST.


### B1 High-only at iteration 1,450

Validation Dice/mIoU are 0.313854/0.237314, up 0.000777 from 1,350. Precision/Recall are 0.3471/0.4424, mean predicted volume 3,872 voxels, with 3 empty predictions. The volume increased 7.1% from 1,350 while Dice improved; this warrants continued observation but does not satisfy the multi-node collapse gate. The run has reached 1,460 live visits and recorded source-relative drift around 1.01; A2 is live at visit 1,430 with latest validation1,400 Dice 0.311802. Both continue to full planned budgets while monitoring volume, Precision/Recall, and subsequent Dice. Updated queue state at 03:29 CST.


### B1 High-only at iteration 1,500

Validation Dice/mIoU are 0.314742/0.238011, a 0.000888 gain from 1,450. Precision/Recall are 0.3469/0.4460; predicted volume is 3,926 voxels with 3 empty cases. Volume increased only 1.4% since 1,450, and Precision recovered slightly. The recent trajectory does not show a sustained collapse, so continue to the 2,000-visit budget. The live worker is at visit 1,510; A2 is at 1,460 and awaits its 1,500-node validation. Queue updated at 03:31 CST.


### B1 High-only at iteration 1,550

Validation Dice/mIoU rose to 0.315944/0.239098 (+0.001202 from 1,500). Precision/Recall are 0.3446/0.4540, predicted volume 4,045 voxels, and 3 empty predictions. Volume rose about 3.0% from 1,500 while Dice improved. Keep running; this is still below the >0.38 project target and remains far from full budget. A2 is live at visit 1,480, with latest completed validation at 1,400 (Dice 0.311802). Updated queue at 03:34 CST.


### B1 High-only at iteration 1,600

Validation Dice/mIoU are 0.313768/0.236865, down 0.002176 from 1,550. Precision/Recall are 0.3416/0.4551; mean predicted volume is 4,097 voxels (+1.3%) with 3 empty predictions. This is a single-node decline with near-stable volume and recall; continue to the budget while monitoring the next nodes. The summary records 761 optimizer steps over 1,600 visits and source-relative LoRA drift 1.082. A2 is live at visit 1,500 and awaits its validation node. Both GPUs remain in use; queue metadata synchronized at 03:37 CST.


### A2 at 1,500 and B1 High-only at 1,650

A2 validation Dice/mIoU recovered to 0.315495/0.239723 at 1,500 (+0.003693 vs 1,400); Precision/Recall are 0.3478/0.4234, volume 3,532 voxels, with 3 empty predictions. Volume increased 10.0% from 1,400, so continue monitoring; the Dice rebound and concurrent Precision recovery mean there is no sustained collapse signal yet. The run is at live visit 1,510.

B1 High-only at 1,650 is Dice 0.314449 / mIoU 0.237633, Precision/Recall 0.3415/0.4589, volume 4,130 voxels, and 4 empty predictions. It is down 0.001495 from its 1,550 local best while volume rose only 0.8% since 1,600; continue to 2,000. Both GPUs remain in use with high utilization. Queue synced at 03:39 CST.


### B1 High-only at iteration 1,700

Dice/mIoU improved to 0.318451/0.240705 (+0.004002 from 1,650); Precision/Recall are 0.3415/0.4704. Mean predicted volume is 4,242 voxels (+2.7%) and 4 predictions are empty. This is a strong node-level gain with gradual volume growth, not collapse; continue to the planned budget. A2 is at visit 1,540 with latest validation1,500 Dice 0.315495. Both GPUs remain busy. Queue synchronized at 03:42 CST.


### B1 High-only at iteration 1,750

Validation Dice/mIoU increased to 0.319745/0.241892 (+0.001294 from 1,700). Precision/Recall are 0.3400/0.4786; predicted volume is 4,323 (+1.9%) voxels with 4 empty predictions. The run is improving at this point and volume growth remains gradual. Continue to the fixed budget. It is at visit 1,750, while A2 cases-4 is at visit 1,560 with latest completed validation at 1,500 Dice 0.315495. Both GPUs are active; queue and report updated at 03:45 CST.


### B1 High-only at iteration 1,800

Validation Dice/mIoU declined to 0.313448/0.236101 (−0.006297 from 1,750). Precision/Recall are 0.3336/0.4720, mean predicted volume 4,397 voxels (+1.7%) and 4 empty predictions. Both Precision and Recall fell slightly, and volume remained nearly stable. This single lower validation is not evidence of the sustained expansion pattern required for early stopping; keep the arm running to the next node and fixed budget, retaining its best checkpoint at 1,750 (Dice 0.319745). A2 is at visit 1,590 with latest validation1,500 Dice 0.315495. Both workers remain live and the queue has been synchronized. Review 03:48 CST.


### A2 cases-4 at iteration 1,600

Dice/mIoU improved to 0.317517/0.241528 (+0.002021 from 1,500). Precision/Recall are 0.3350/0.4387, mean predicted volume 4,072 voxels (+15.3%) and 2 empty cases. The volume and Recall are rising faster, so monitor the next nodes closely; the Dice has not declined and thus the registered sustained-collapse gate is not met. Continue the planned budget unless the multi-node volume/Precision/Dice pattern changes. The live process is around visit 1,600. B1 High-only is validating around 1,850 after its 1,800-node decline; its latest complete validation remains Dice 0.313448. Queue and report synchronized at 03:50 CST.


### B1 High-only at iteration 1,850

Validation Dice/mIoU are 0.314367/0.237010, modestly above 1,800 (+0.000919) but below the 1,750 best. Precision/Recall are 0.3249/0.4882; mean predicted volume is 4,741 voxels (+7.8% since 1,800), with 3 empty cases. Since 1,750, volume has risen about 9.7% and Precision has fallen while Recall rose, but Dice has not declined across both recent nodes (it recovered slightly at 1,850). This is a warning trend, not yet a clear sustained collapse; keep to the next checkpoint near 1,900 and reassess. The B1 worker is live at visit1,860, best checkpoint remains iteration1,750. A2 is at visit1,620; its latest validation at 1,600 Dice 0.317517. Queue updated at 03:52 CST.


### B1 High-only collapse gate at iteration 1,900

Stopped the B1 High-only arm after validation1,900 and retained its iteration1,750 Best (Dice 0.319745) and latest iteration1,900 checkpoint. The decision uses the combined multi-node trend after iteration1,750: mean predicted volume increased 4,323→4,397→4,741→5,052 (+16.9%); Precision fell 0.3400→0.3336→0.3249→0.3149; Recall stayed high/increased from 0.4786 to 0.4904; Dice fell from 0.319745 to 0.308624, with only a small rebound at 1,850 before a new decline at 1,900. This matches sustained overexpansion rather than a single noisy Dice point. The B1 supervisor was updated to treat this registered terminal status as complete for the arm and proceed to B1 Low-only when GPU0 is released; it must not resume the stopped High-only run. A2 remains live on GPU1.


### B1 Low-only started

The old B1 watcher had already resumed High-only from the 1,900 checkpoint just before it loaded the collapse-gated queue state. I stopped that accidental resume (no new validation was run), marked High-only terminal with the collapse-gate reason, stopped the stale watcher, and restarted the patched watcher. The patched watcher correctly treated High-only as terminal and launched B1 Low-only from an independent copy of the immutable source cache on GPU0 at 03:57 CST. The Low-only worker is PID 4109171; A2 continues on GPU1. B1 High-only's Best (1,750) and 1,900 latest checkpoint remain preserved.


### B1 Low-only startup at 2026-11-28 03:59 CST

The Low-only arm has completed its initial validation at iteration0 (Dice 0.283467 / mIoU 0.217583), matching the common source baseline, and began training at visit1. Its process is live on GPU0 and the A2 cases-4 process remains live on GPU1 at visit1,620 (latest A2 validation1,600 Dice 0.317517). GPU utilization recovered to approximately 92–94%, with 8.7–9.1 GiB used. The High-only collapse-gate status is terminal and its supervisor no longer restarts it; the patched B1 supervisor is keeping the Low-only arm. Queue updated.


### Live status at 2026-11-28 04:02 CST

A2 is at visit 1,700 (last validation1,600 Dice 0.317517). B1 Low-only is at visit30 after baseline validation0=0.283467. Its early log shows four distinct non-finite low-gradient warnings among the first 30 visits; the trainer skipped/handled these case gradients and continued updating (nonzero cumulative parameter drift is recorded). This early warning rate is being tracked through the next validation rather than treated as a standalone stop signal. Both processes remain active on separate GPUs at high utilization. Queue updated.


### B1 Low-only at iteration 50

Validation Dice/mIoU are 0.283862/0.217863, effectively matching the source baseline at this early point. Precision/Recall are 0.3687/0.3372, mean predicted volume 2,235 voxels, and 13 empty predictions. The training summary records 50 case visits, 21 optimizer steps, 4 skipped case-gradient batches (all 4 attributable to non-finite Low gradients), source-relative drift 0.0308, and cumulative update norm 0.0405. The initial warning rate is material, but there is no validation or volume collapse at this node; continue monitoring and track whether non-finite gradients persist. A2 is at visit1,720 with last validation1,600 Dice 0.317517. Queue synchronized at 04:04 CST.


### B1 Low-only at iteration 100

Dice/mIoU are 0.283982/0.218114; Precision/Recall 0.3680/0.3382; mean predicted volume 2,246 voxels; 13 empty predictions. This is effectively source-level performance after 100 visits, with no volume expansion. It has 39 optimizer steps, 11 skipped case batches, 6 low non-finite gradient cases, source-relative drift 0.0577, and cumulative update norm 0.0718. There were 11 skipped case batches total, 6 tagged as Low non-finite gradient cases. The non-finite count rose from 4 by visit50 to 6 by visit100 (2 new cases in the second 50-visit interval). Continue, since the arm remains stable so far and the recent non-finite rate is lower. A2 is at visit1,760 with last validation1,700 pending, Dice at1,600=0.317517. Queue synced 04:10 CST.


### B1 Low-only at iteration 150

Validation Dice/mIoU improved slightly to 0.284425/0.218384; Precision/Recall are 0.3623/0.3395, mean predicted volume 2,261 voxels, and 13 empty predictions. This is stable near source performance. The run has 62 optimizer steps over 150 case visits, 13 skipped case batches (6 non-finite Low-gradient cases), source-relative drift 0.0888, and cumulative update norm 0.1087. No additional non-finite low-gradient cases appeared after visit100. Continue. A2 is at visit1,790 with latest completed validation at 1,700 pending. Both cards have active runs. Queue updated 04:14 CST.


### A2 cases-4 collapse gate at iteration 1,800

A2 was stopped at validation1,800 after observing the complete multi-node trend 1,400–1,800. Mean predicted volume grew 3,212→3,532→4,072→4,962→6,105; Precision fell 0.3560→0.3478→0.3350→0.3220→0.3130; Recall rose 0.4079→0.4234→0.4387→0.4571→0.4673. Dice peaked at 0.319566 at iteration1,700 and fell to 0.316493 at 1,800, with no empty predictions at the last node. This is a sustained overexpansion pattern and meets the registered gate. Best iteration1,700 and Latest iteration1,800 checkpoints are preserved; final metrics include 441 optimizer steps for 1,800 case visits, cumulative update norm1.2611, and source-relative drift1.1493. The A2 worker and its old watcher were stopped; the A2 watcher now treats this status as terminal and cannot restart it.

The ROI-masked B2 watcher was updated and restarted to consider `stopped_collapse_gate` a terminal B1-arm status. It was then adjusted to launch corrected B2 concurrently with an active B1 Low-only arm when an otherwise idle GPU is available; both experiments are independent source-initialized arms.


### ROI-masked B2 launched in parallel

A2 stopped at its sustained collapse gate, freeing GPU1 while B1 Low-only remained active on GPU0. Since the corrected ROI-masked B2 arm is an independent source-initialized experiment and does not depend on B1 Low-only results, its watcher was updated to use an idle GPU as soon as B1 High-only became terminal and B1 Low-only was active. It cloned independent metadata over the immutable source cache and launched B2 on physical GPU1 at 04:17 CST (PID 4125106). B1 Low-only continues on physical GPU0. Both arms use the original training budget and no dummy memory allocations.


### B2 ROI-masked startup errors corrected

Two startup failures occurred before any nonzero training iteration. First the padding mask referenced nonexistent `dynamic_hard_memory`; then the correct cache-memory mapping had no ROI slicer because version-0 cache metadata predates ROI geometry. The trainer now uses the live `case_geometry` returned by the volume store for the ROI slicer (with a cache-metadata fallback) and supports the stored slice representation. The restarted process passed validation0 at baseline Dice0.283467 and entered iteration1. Its first patch had zero weighted loss/gradient, consistent with a patch outside the valid ROI under the new padding exclusion. Failed-attempt logs remain in `run.log` for audit; the current worker PID is 4131070 and no second exception has occurred since the corrected launch.

B1 Low-only reached validation250 with Dice0.285129, continuing a stable near-source trajectory. Training summary at this point records its step/skipped/gradient diagnostics; both Low-only and corrected B2 are live on separate GPUs.


Live heartbeat at 2026-11-28 04:30 CST: B1 Low-only is at visit290 on GPU0; corrected ROI-masked B2 is at visit20 on GPU1. B2 has advanced past the prior runtime-error location without recurrence. Both formal processes and detached supervisors are alive; GPU utilization is 92% / 98%. Queue live-iteration fields updated.


### B1 Low-only at iteration 300

Validation Dice/mIoU rose to 0.286177/0.219507; Precision/Recall are 0.3590/0.3438, mean predicted volume 2,330 voxels, and 12 empty predictions. This remains a small stable gain over source and does not show expansion. It has 130 optimizer steps, 20 skipped case-gradient batches, 6 non-finite low-gradient cases total (no increase since visit100), cumulative update norm0.2509, and source-relative drift0.2148. Continue to planned budget. ROI-masked B2 has progressed to visit40 on GPU1 after the corrected geometry path; no new geometry exception. Queue synced 04:32 CST.


### ROI-masked B2 at iteration 50

After the runtime fixes, B2 reached validation50 with Dice/mIoU 0.283678/0.217824, Precision/Recall 0.3688/0.3371, mean predicted volume 2,231 voxels, and 13 empty cases—near the common source baseline at this early node. It has 19 optimizer steps over 50 visits, 6 skipped case-gradient batches (8 High and 3 Low non-finite gradient cases), cumulative update norm0.0379 and source-relative drift0.0247. The computed local PE/agreement/consensus weight averaged 0.000144 across voxels, with only 0.000539 of voxels above the 0.05 support threshold. This low support fraction is a mechanism warning to inspect at later nodes; training continues because validation/volume remain stable. It is at visit50 on GPU1; Low-only is around visit320 on GPU0. Both cards are active.


### B1 Low-only at iteration 350

Validation Dice/mIoU improved to 0.288414/0.220858 (+0.002237 from 300); Precision/Recall are 0.3688/0.3465, mean predicted volume 2,360 voxels (+1.3%), and 11 empty predictions. It remains volume-stable with a gradual quality gain. It has 153 optimizer steps over 350 visits, 22 skipped batches, the same 6 non-finite low-gradient cases seen by visit150, cumulative update norm0.3056 and source-relative drift0.2654. Continue. B2 is at visit80 on GPU1 with no recurrence of the geometry exception; latest completed validation at50 was Dice0.283678. Both GPUs remain under separate formal runs; queue updated 04:37 CST.


### ROI-masked B2 at iteration 100

Validation Dice/mIoU are 0.284282/0.218374; Precision/Recall 0.3667/0.3397, mean predicted volume2,259 voxels, and 13 empty predictions. The trajectory remains close to source with no expansion signal. It has 42 optimizer steps, 8 skipped batches, 9 non-finite High and 3 non-finite Low gradient counts, source-relative drift0.0671 and cumulative update norm0.0891. Local weight mean remains 0.000153 and support fraction0.000554, so PE/agreement/consensus allocation is sparse; keep running to see whether supported locations suffice for improvement. No padding geometry errors occurred after the corrected launch. B1 Low-only is live around visit370 with last validation350 Dice0.288414.


### B1 Low-only at iteration 400

Dice/mIoU are 0.290556/0.221934 (+0.002142 from 350); Precision/Recall 0.3674/0.3476, mean predicted volume2,371 voxels, and 11 empty predictions. Volume remains close to source while Dice improves steadily. It has 177 optimizer steps, 23 skipped case batches, 6 non-finite low-gradient cases total, cumulative update norm0.3639, and source-relative drift0.3176. Continue to full budget. The corrected B2 worker is live at visit110 with no new non-finite warnings after its first 100 visits; latest validation100 remains Dice0.284282.


### B1 Low-only at iteration 450

Validation Dice/mIoU are 0.290466/0.221153, effectively flat vs 400 (−0.000090). Precision/Recall are 0.3678/0.3459, mean predicted volume2,368 voxels, and 11 empty predictions. Volume is stable. The run records 200 optimizer steps, 25 skipped batches, 6 non-finite Low-gradient cases total (unchanged), cumulative update norm0.4076 and source-relative drift0.3537. Continue. ROI-masked B2 is at visit140 with no new geometry exception; its most recent validation100 is Dice0.284282 and no additional non-finite warning has been logged beyond the initial ~12 cases.


### B1 Low-only at iteration 500

Validation Dice/mIoU are 0.290885/0.220844, Precision/Recall 0.3675/0.3447. Mean predicted volume2,356 voxels and 11 empty cases remain stable; Dice is essentially flat vs 450 (+0.000419). It has 222 optimizer steps, 28 skipped batches, 6 non-finite low-gradient cases total, source-relative drift0.3917 and cumulative update norm0.4509. Continue. B2 is around visit180 with latest validation100 Dice0.284282; it continues without geometry errors and has not added non-finite-gradient warnings since the initial 100 visits.


### ROI-masked B2 at iteration 200

Validation Dice/mIoU improved to 0.285970/0.219757, Precision/Recall 0.3614/0.3427, mean predicted volume2,293 voxels and 12 empty predictions. It remains stable and near the source baseline, with a small gain over iteration100. It recorded 90 optimizer steps across 200 visits, 10 skipped batches, 9 non-finite High and 3 non-finite Low gradient counts (unchanged since visit100), cumulative update norm0.1819 and source-relative drift0.1406. Local support fraction rose to0.000664; it remains sparse but its volume/quality trajectory is stable. Continue. B1 Low-only remains active around visit540, latest validation500 Dice0.290885.


### Live progress at 2026-11-28 04:59 CST

B1 Low-only reached validation iteration550: mean Dice/mIoU 0.293127/0.222109, Precision 0.3658, Recall 0.3452. Compared with iteration500, Dice rose 0.002242 with stable foreground volume behavior in the per-case outputs. It has 244 optimizer steps across 275 attempted case-gradient batches, 31 skipped batches, six total non-finite Low-gradient cases, cumulative update norm 0.5072 and source-relative drift 0.4426. This is a gradual near-source improvement, not yet a robust high-quality result; continue to the registered collapse review and budget.

The corrected ROI-masked B2 is active at visit210; validation200 remains Dice/mIoU 0.285970/0.219757. At visit200 it had 90 optimizer steps from 100 attempted case-gradient batches, 10 skipped batches, cumulative update norm 0.1819 and source-relative drift 0.1406. The local PE/agreement/consensus weight remains sparse (mean 0.0001768; support fraction 0.0006635), so later checkpoints will determine whether its supported regions affect quality. Both GPUs have an independent formal run. The queue now records B1 validation550 and B2 live visit210.


### B1 Low-only at iteration 600

Validation Dice/mIoU are 0.298997/0.226238, Precision/Recall 0.3615/0.3528, mean predicted volume 2,411.9 voxels, and 9 empty cases. Dice improved by 0.005870 from iteration550 and is now +0.015530 over the source baseline (0.283467); predicted volume rose only 2.4% and precision/recall remain balanced, so there is no expansion collapse signal. This is the new best checkpoint. The run has 268 optimizer steps across 300 attempted case-gradient batches, 32 skipped batches, 6 total non-finite Low-gradient cases, cumulative update norm0.5828 and source-relative drift0.5130. Continue toward 2,000 visits while monitoring multiple validation nodes. Corrected ROI-masked B2 is live around visit250; its last validated iteration200 Dice is 0.285970. Both physical GPUs remain assigned to formal training.


### ROI-masked B2 at iteration 250

Validation Dice/mIoU are 0.285246/0.219172, Precision/Recall 0.3604/0.3425, mean predicted volume 2,300.6 voxels, and 12 empty cases. The Dice is down 0.000724 from iteration200 and remains close to source baseline; volume is stable with no expansion signal. It records 115 optimizer steps from 125 case-gradient batches, 10 skipped batches, 9 non-finite High and 3 non-finite Low gradient cases (unchanged), cumulative update norm0.2300 and source-relative drift0.1798. The ROI-local PE/agreement/consensus weight mean is0.0001807 and its supported fraction0.0006811, still very sparse. Continue for a later-node evaluation.


### B1 Low-only at iteration 650

Validation Dice/mIoU are 0.298843/0.225612, Precision/Recall 0.3594/0.3517, mean predicted volume 2,413.5 voxels, and 7 empty cases. Dice changed -0.000154 from iteration600; volume rose only 0.1%, with Precision/Recall nearly stable. This is ordinary small validation variation around the new best@600, not a collapse pattern. The run has 291 optimizer steps, 34 skipped case batches, six total non-finite Low-gradient cases, cumulative update norm0.6524 and source-relative drift0.5772. Continue while monitoring subsequent nodes. B2 remains active at visit280; its last validated Dice@250 is0.285246.


### ROI-masked B2 at iteration 300

Validation Dice/mIoU are 0.285762/0.219569, Precision/Recall 0.3791/0.3435, mean predicted volume 2,320.7 voxels, and 11 empty cases. Dice rose 0.000515 from iteration250 and remains 0.002295 above the source baseline; volume rose 0.9% and no sustained expansion is present. The run records 139 optimizer steps from 150 attempted case-gradient batches, 11 skipped batches, 10 non-finite High and 3 non-finite Low gradients, cumulative update norm0.2843 and source-relative drift0.2282. The ROI-local Low weight support fraction is0.000721, still sparse. Continue toward later checkpoints.


### B1 Low-only at iteration 700

Validation Dice/mIoU are 0.294445/0.221953, Precision/Recall 0.3537/0.3469, mean predicted volume 2,401.4 voxels, and 7 empty cases. Dice declined 0.004398 from iteration650, but mean volume decreased slightly and both Precision and Recall moved down modestly; this is not the multi-node foreground expansion signature used for collapse gating. The best remains iteration600 Dice0.298997. Training has 313 optimizer steps from 350 attempted case-gradient batches, 37 skipped batches, six total non-finite Low-gradient cases, cumulative update norm0.7099 and source-relative drift0.6285. Continue through the next validation node to assess whether this decline persists.


### B1 Low-only at iteration 750

Validation Dice/mIoU fell to 0.285044/0.213522; Precision/Recall are0.3446/0.3356, mean predicted volume2,346.7 voxels, and 6 empty cases. Dice declined0.009401 from iteration700, but predicted volume also fell 2.3% and there is no expansion/Recall-rise pattern; this remains an unexplained validation/quality regression rather than the registered overexpansion stop gate. Preserve Best@600=0.298997 and continue to the next validation for confirmation. At750, the run has338 optimizer steps,37 skipped batches, six non-finite Low-gradient cases, cumulative update norm0.7874 and source-relative drift0.7000.


### ROI-masked B2 at iteration 350

Validation Dice/mIoU are0.286303/0.219776, Precision/Recall0.3697/0.3437, mean predicted volume2,324.8 voxels, and11 empty cases. Dice improved0.000541 from iteration300; this is a small near-source gain without a volume expansion signal. It has164 optimizer steps from175 attempted case-gradient batches,11 skipped,10 non-finite High and3 non-finite Low gradients, cumulative update norm0.3347 and source-relative drift0.2705. Local allocation remains very sparse (weight support fraction0.000730). Continue.


### B1 Low-only at iteration 800

Validation Dice/mIoU are0.274461/0.204767, Precision/Recall0.3575/0.3287, mean predicted volume2,409.0 voxels, and5 empty cases. Dice declined0.010583 from iteration750 and0.024536 from the iteration600 best. Across 700–800 the trajectory shows a sustained quality regression, but predicted volume has stayed in a narrow 2,347–2,409 range rather than expanding, and Recall has declined rather than risen. This does not meet the registered overexpansion collapse gate; preserve Best@600 and continue toward the full budget while reviewing each validation. At800 there are363 optimizer steps,37 skipped batches, six non-finite Low-gradient cases, cumulative update norm0.8630 and source-relative drift0.7698.

### Offline per-case review of B1 Low-only regression (validation 600 to 800)

The mean Dice change is -0.02454 across 44 validation cases; 13 cases declined by more than 0.02 and 5 improved by more than 0.02. The regression is heterogeneous rather than global volume expansion. The largest decline is case0013586010 (Dice0.4056→0.0392, predicted foreground +1,092 voxels); case0002452267 fell0.4975→0.3523 with +882 predicted voxels. Other large declines occurred alongside smaller or lower predicted volumes, including case0032340293 (Dice0.3448→0.2528; -2,080 voxels) and case0013211509 (0.6061→0.4148; -108 voxels). The leading gain was case0017078538 (0.2115→0.3596; +617 voxels). This supports tracking case-specific target/noise drift; the aggregate volume/Recall collapse gate still does not apply. GT is used only for this offline validation review.


### ROI-masked B2 at iteration 400

Validation Dice/mIoU are0.287068/0.220193, Precision/Recall0.3674/0.3432, mean predicted volume2,309.2 voxels, and11 empty cases. Dice improved0.000765 over iteration350 and remains0.003601 above source baseline. Volume decreased0.7%, so no expansion signal. The arm records187 optimizer steps from200 case-gradient batches,13 skipped,11 non-finite High and3 non-finite Low gradients; cumulative update norm0.3797 and source-relative drift0.3080. Local allocation support fraction remains0.000716. Continue.


### B1 Low-only at iteration 850

Validation Dice/mIoU are0.270033/0.200551, Precision/Recall0.3463/0.3249, mean predicted volume2,521.9 voxels, and3 empty cases. Dice declined0.004428 from iteration800 and is now below the source baseline. Mean predicted volume rose4.7%, but Recall also fell and Precision decreased only slightly; this does not match the predeclared sustained overexpansion signature. The repeated quality regression warrants close review at the next node; do not stop from Dice alone. Best remains@600=0.298997. At850 the run records388 optimizer steps,37 skipped batches, six non-finite Low gradients, cumulative update norm0.9357 and source-relative drift0.8359.


### ROI-masked B2 at iteration 450

Validation Dice/mIoU declined to0.285572/0.218995, Precision/Recall0.3674/0.3404, mean predicted volume2,276.5 voxels,11 empty cases. Dice fell0.001496 from iteration400, while volume fell1.4%; no expansion pattern. This remains near source performance with small fluctuations. The arm has211 optimizer steps from225 case-gradient batches,14 skipped, cumulative update norm0.4184 and source-relative drift0.3340. Local weight support fraction0.000689. Continue.


### B1 Low-only stopped at the multi-node collapse gate (@900)

Stopped after validation nodes700–900 confirmed a sustained quality regression with false-positive expansion. Dice fell0.294445→0.257345, mean predicted volume rose2,401→2,715 voxels (+13.0%), and Precision fell0.3537→0.3279. Offline per-case review found10/44 cases declined by >0.05 and only2 improved by >0.05; two empty-GT cases gained5,055 and5,003 predicted voxels, respectively, while other cases also lost Recall. This is a persistent volume/Precision/Dice deterioration across multiple nodes, not a single Dice drop. Stopped parameter updates at visit900; preserved Best@600 Dice0.298997 and Latest@900. GPU0 is assigned to a source-consensus remote-background constraint follow-up; B2 continues on GPU1.


### C3 remote-consensus guard launched

The C3 follow-up is an independent frozen-source run using the B1 Low-only fixed-cache protocol (LR5e-6, M3-discount, 2 cases per optimizer step, 2,000 visits, no refresh). It adds a spatially conservative false-positive penalty: frozen image-prompt consensus locations above0.5 define candidate regions; only low-consensus voxels (<=0.1) more than15mm from candidates qualify as remote background, and the penalty is applied only where the Student probability exceeds0.1. Cases with no consensus candidate receive no remote-background mask, avoiding an all-background anchor on source-empty cases. The mechanism and boundaries are recorded in `configs/C3_remote_consensus_guard_lr5e-6.yaml`; no GT enters mask construction or training. The detached supervisor PID4189310 launched worker PID4189315 on GPU0 and resumes from `latest.pt` after unexpected exits. ROI-masked B2 remains on GPU1. The startup validation and first training summary are pending.

C3 startup validation at iteration0 reproduces the common zero-shot reference (mean Dice0.283467/mIoU0.217583). Training reached visit10 on GPU0 after the first remote-mask path was invoked; no geometry or mask-construction exception has occurred. The first visits show Low-gradient non-finite warnings, also present in the B1 Low-only base; monitor whether they plateau. The first checkpointed remote-background loss/support summaries are expected at validation50.


### ROI-masked B2 at iteration 500

Validation Dice/mIoU are0.284988/0.218216, Precision/Recall0.3677/0.3380, mean predicted volume2,242.7 voxels, and11 empty cases. Dice declined0.000583 from iteration450 while volume fell1.5%; this is stable near-source behavior with no expansion signature. The run records236 optimizer steps from250 attempted case-gradient batches,14 skipped, cumulative update norm0.4678 and source-relative drift0.3763. Local weight support fraction remains0.000674. Continue. C3 remote-consensus guard is live on GPU0 at visit30 with no runtime error after invoking its mask path; common-source validation at iteration0 was reproduced.


### C3 at iteration 50

Validation Dice/mIoU are0.282363/0.216689, Precision/Recall0.3466/0.3348, mean predicted volume2,208.0 voxels, and14 empty cases. This is near the source baseline (Dice0.283467) and slightly lower at this early node; volume is slightly below source, so no expansion is present. The guard is active: remote-background BCE mean1.1403, but voxels violating the remote consensus guard (Student p>0.1) occupy only0.000232 of patch voxels. The first 50 visits record18 optimizer steps/25 attempted batches,7 skipped,9 non-finite Low gradients, cumulative update norm0.0373 and source-relative drift0.0289. Continue to later nodes before assessing stability or benefit.


### ROI-masked B2 at iteration 550

Validation Dice/mIoU rose to0.288945/0.221075, Precision/Recall0.3701/0.3416, mean predicted volume2,244.4 voxels,11 empty cases. This is the best checkpoint so far and +0.00548 vs source baseline, with volume essentially unchanged. It records259 optimizer steps from275 attempted case-gradient batches,16 skipped, cumulative update norm0.5056 and source-relative drift0.4078. Local strategy support remains0.000674. Continue to assess durability; C3 is at visit80 with validation50=0.282363.


### ROI-masked B2 at iteration 600

Validation Dice/mIoU are0.292597/0.223253, Precision/Recall0.3744/0.3433, mean predicted volume2,216.9 voxels, and11 empty cases. This improves0.003652 from iteration550 and is the new best, still a modest +0.00913 over source. Volume fell1.2%, no expansion signal. It has284 optimizer steps from300 attempted case-gradient batches,16 skipped,11 non-finite High/3 Low gradients, cumulative update norm0.5580 and source-relative drift0.4548. The local-weight support remains sparse.


### C3 remote-consensus guard at iteration 150

C3 validation Dice/mIoU are0.276770/0.211918, Precision/Recall0.3469/0.3263, mean predicted volume2,139.8 voxels,14 empty cases; Dice fell0.003077 from iteration100 (0.279847), and is below the common source Dice0.283467. The remote guard is active: mean remote-background loss0.9264 and violating support fraction0.000210. At150, it records60 optimizer steps from75 attempted case batches,15 skipped,10 non-finite Low gradients, cumulative update norm0.1158 and source-relative drift0.0971. Its reduced volume shows no expansion, but this early score is not an improvement. Continue multiple nodes to determine whether the guard controls the B1 late false-positive drift or simply suppresses useful lesions.


### C3 at iteration 200

Validation Dice/mIoU declined to0.272022/0.208290, Precision/Recall0.3250/0.3200, mean predicted volume2,085.1 voxels and15 empty cases. This is below the source baseline and lower than @150; the guard is reducing overall predicted volume, but there is not enough evidence yet to tell whether it suppresses remote false positives selectively or also weakens lesion recovery. Remote-background BCE mean0.8089, violation support fraction0.000180. The arm has78 optimizer steps from100 attempted batches,22 skipped,10 non-finite Low gradients (unchanged since150), cumulative update norm0.1609 and source-relative drift0.1383. There is no expansion collapse signature. Continue to @300 for another node before considering a gate.


### ROI-masked B2 at iteration 650

Validation Dice/mIoU are0.295384/0.225352, Precision/Recall0.3752/0.3445, mean predicted volume2,190.2 voxels,11 empty cases. It is a new best and improved0.002787 from iteration600, with volume down1.2% and no expansion. The arm records307 optimizer steps from325 attempted case-gradient batches,18 skipped, cumulative update norm0.6109 and source-relative drift0.5029. Local weight support fraction remains sparse at0.000646. Continue to later checkpoints for durability.


### ROI-masked B2 at iteration 700

Validation Dice/mIoU are0.296214/0.225975, Precision/Recall0.3755/0.3438, mean predicted volume2,155.3 voxels,11 empty cases. Dice improved0.000830 over iteration650; volume fell1.6%, no expansion signal. This is a new best and a gradual improvement over source (+0.01275), though still below the historical M0/CSS references and the >0.38 target. It records331 optimizer steps from350 attempts,19 skipped; source-relative drift0.5391. Continue.


### C3 soft remote-consensus guard stopped for sustained undersegmentation (@250)

Stopped this weight version after six consecutive validations0–250 decreased monotonically from Dice0.283467 to0.267078 (intermediate@50=0.282363,@100=0.279847,@150=0.276770,@200=0.272022). At@250, Precision/Recall were0.3255/0.3129, mean volume2,011.2 voxels and15 empty cases. Mean volume declined from2,226.7 at source; the remote guard had mean BCE0.8227 and active violation fraction0.000175, so it was operating, but did not yield selective quality gains. Paired offline per-case review (source→250) showed11/44 cases declining by >0.02 versus3 improving by >0.02; the largest declines included Dice0.3629→0.1371 and0.5532→0.3385 with predicted volumes reduced, consistent with suppressing useful predictions. This is a multi-node mechanism failure, not a single-score stop. Stopped updates at visit290, preserved Latest@250 and Best@0. The next version changes only the remote violation threshold from0.1 to0.5 so uncertain remote activation is allowed and only hard remote foreground is penalized.


### C3 hard-foreground remote guard launched

The narrowed follow-up is an independent source-initialized run on GPU0 with the same 15mm consensus exclusion zone, probability_max0.1, weight0.5, fixed cache, LR5e-6 and Low-only M3-discount base. The only mechanism change from stopped soft-C3 is `violation_threshold=0.5` (vs0.1), so uncertain remote activations are not penalized; only already hard foreground predictions unsupported by frozen consensus receive the spatial penalty. Detached supervisor PID22934 launched worker PID23728 from iteration0 and will resume from latest.pt. B2 continues on GPU1.


### ROI-masked B2 at iteration 750

Validation Dice/mIoU are0.297212/0.226546, Precision/Recall0.3738/0.3439, mean predicted volume2,150.3 voxels, and10 empty cases. Dice improved0.000999 from iteration700, volume decreased0.2%, and this is the new best; it is still a gradual, modest gain vs source. The run has356 optimizer steps from375 attempts,19 skipped, cumulative update norm0.6969 and source-relative drift0.5757. PE-local support fraction is0.000641. Continue. C3 hard-remote follow-up has passed initial source validation and is training on GPU0.


### C3 hard-foreground guard at iteration 50

The narrowed guard reproduces source validation at iteration0 and reaches validation50 Dice/mIoU0.282345/0.216680, Precision/Recall0.3465/0.3349, mean predicted volume2,209.2 voxels and14 empty cases. This is effectively the same early quality level as soft-C3@50 and the source baseline. Remote guard mean BCE1.2466; hard remote violations occupy0.000208 of patch voxels. It has17 optimizer steps from25 attempted,8 skipped and10 non-finite Low-gradient cases, cumulative update norm0.0354 and source-relative drift0.0275. The narrower threshold has not shown a benefit at this early node; continue toward100+ to compare with soft-C3 trajectory.


### ROI-masked B2 at iteration 800

Validation Dice/mIoU are0.296494/0.225381, Precision/Recall0.3719/0.3407, mean predicted volume2,122.6 voxels,10 empty cases. Dice changed-0.000718 from@750 and volume fell1.3%; this is a small fluctuation around the best@750=0.297212, with no expansion. It records381 optimizer steps from400 attempts,19 skipped; cumulative update norm0.7548, source-relative drift0.6273, PE-local support fraction0.000653. Continue. C3 hard guard is at validation100 Dice0.279782, mirroring the soft-threshold run at its 100-node; no mechanism benefit is apparent yet.


### C3 hard-foreground guard at iteration 150

Validation Dice/mIoU decreased to0.276427/0.211627; Precision/Recall0.3463/0.3262, mean volume2,143.3 voxels,14 empty cases. It is down0.003355 from@100 and below source baseline; volume is still reduced. The hard-only remote penalty remains active (mean BCE1.0170, violation support0.000187), but this has not stopped the early quality decline. There are60 optimizer steps from75 attempted batches,15 skipped,10 non-finite Low-gradient cases (same cumulative count since@50), cumulative update norm0.1151 and source-relative drift0.0967. Continue a few more nodes to determine whether this early decline persists.


### ROI-masked B2 at iteration 850

Validation Dice/mIoU are0.294155/0.223332, Precision/Recall0.3707/0.3372, mean predicted volume2,105.6 voxels and10 empty cases. Dice declined0.002339 from iteration800, but volume fell0.8%, with no foreground expansion. Best remains@750=0.297212. It has406 optimizer steps from425 attempts,19 skipped, cumulative update norm0.8013 and source-relative drift0.6673. Continue to the next validation.


### C3 hard-foreground guard at iteration 200

Validation Dice/mIoU are0.272235/0.208500, Precision/Recall0.3245/0.3204, mean volume2,090.1 voxels,15 empty cases. Dice fell0.004193 from@150; the trend is closely matching the stopped soft guard and remains below source, with reduced predicted volume. Remote loss mean0.8883 and violating support0.000161 indicate the hard-foreground guard remains active but does not restore quality. The arm has78 optimizer steps from100 attempts,22 skipped,10 non-finite Low gradients, cumulative update norm0.1581 and source-relative drift0.1359. Continue to@250 for a matched multi-node ineffectiveness review.


### ROI-masked B2 at iteration 900

Validation Dice/mIoU recovered slightly to0.294985/0.224185, Precision/Recall0.3694/0.3364, mean predicted volume2,072.7 voxels,9 empty cases. Dice improved0.000829 from@850 but remains below best@750=0.297212; volume decreased1.6% and no expansion is present. It has430 optimizer steps from450 attempts,20 skipped; cumulative update norm0.8457 and source-relative drift0.7055. Continue to later nodes.


### C3 hard-foreground guard stopped for sustained undersegmentation (@250)

Like soft-C3, the hard-only follow-up declined monotonically at all validations0–250:0.283467→0.282345→0.279782→0.276427→0.272235→0.267860. At@250 mean volume was2,023.5 voxels and empty predictions15, below source Dice and volume. The narrowed penalty therefore did not resolve the mechanism failure; it remains an undersegmentation/quality regression. Stopped at visit250 with latest checkpoint@250 and Best@0 preserved; GPU0 is reassigned to C2 Source-anchored consistency.


### ROI-masked B2 at iteration 1000

Validation Dice/mIoU reached0.302723/0.230358, Precision/Recall0.3696/0.3468. This is a new best, up0.007738 from@950 and0.01926 over the common source baseline; it is the strongest B2 validation so far. The previous node@950 was0.299354. Continue because the run is still within budget and the latest improvement does not yet establish a stable plateau. B2 occupies GPU1 while C2 source-anchor has started on GPU0.

At iteration1050, B2 improved again to Dice/mIoU0.304165/0.231517, Precision/Recall0.3682/0.3508. This is +0.001442 from@1000 and remains the new best, with no collapse criterion triggered. Continue toward the next validation nodes.

Case-level validation metrics show mean predicted volume2,108 voxels at@1050 versus2,227 at source (−5.3%), and empty predictions fell13→7. Precision remains near source (0.3694→0.3682) while Recall rose0.3364→0.3508. The Dice gain therefore coincides with better recall and reduced volume, rather than the runaway foreground expansion seen in prior collapsed arms.

At iteration1100, B2 Dice/mIoU increased to0.308102/0.234216, Precision/Recall0.3698/0.3587, mean predicted volume2,153 and7 empty predictions. This is +0.003936 from@1050 and +0.02464 vs source. The modest volume increase from@1050 is paired with higher Recall and stable Precision, so no collapse gate is indicated; continue.


### C2 source-anchor experiment launched

C2 is an independent source-initialized LR5e-6 run using the fixed image-prompt consensus and the B1 Low-only base. It adds a confidence-weighted balanced Bernoulli KL anchor (weight0.1) on consensus voxels with confidence>=0.9; source-empty cases are restricted to supported consensus foreground, so the source teacher's all-background predictions do not suppress possible lesion recovery. The detached supervisor PID53418 launched worker PID53423 on GPU0. Initial validation at iteration0 reproduces the shared source baseline (Dice0.283467/mIoU0.217583). Training has begun and is using the cloned per-run fixed cache. No C2 training validation beyond the baseline is available yet.


### C2 source-anchor at iteration 50

Validation Dice/mIoU are0.283926/0.217901, essentially at the source baseline (+0.000459). The added anchor is active: mean source-anchor KL over supported patches is0.9260 and mean support fraction0.8656. Training reports21 optimizer steps from25 attempted case batches,4 skipped; 4 Low-gradient non-finite cases have occurred, consistent with the known Low-only base behavior. This single early node is not enough to judge the mechanism; continue. ROI-masked B2 is concurrently at/after validation1000 Dice0.302723 on GPU1.

At iteration100, C2 validation Dice/mIoU are0.284429/0.218349 (+0.000962 vs source); this remains near baseline and does not meet an efficacy gate. Continue to gather later nodes because the intended source anchor is active and training remains early.

At iteration150, C2 Dice/mIoU reached0.285415/0.219109 (+0.001948 vs source), Precision/Recall0.3622/0.3413, mean predicted volume2,273 and13 empty predictions. The anchor support fraction is0.8485 with mean KL0.9078. It has62 optimizer steps from75 attempted case batches,13 skipped,6 cumulative non-finite Low-gradient cases, cumulative update norm0.1175 and source-relative drift0.0955. No sustained foreground expansion is visible, but the gain remains small; continue.

At iteration200, C2 Dice/mIoU are0.286582/0.219970 (+0.003115 vs source), mean predicted volume2,291 and13 empty predictions. The anchor remains active (support fraction0.8300, mean KL0.8184); 82 optimizer steps were completed from100 attempted batches,18 skipped, with6 non-finite Low-gradient cases total and source-relative drift0.1232. Continue; the improvement is still modest.

At iteration250, C2 Dice/mIoU improved to0.287943/0.221087 (+0.004477 vs source), Precision/Recall0.3604/0.3458, mean volume2,318 and13 empty predictions. Anchor support fraction is0.8358 (mean KL0.8986); 106 optimizer steps from125 attempted batches,19 skipped,6 non-finite Low gradients, cumulative update norm0.2030 and source-relative drift0.1699. The gain is small but continues across nodes, without an expansion collapse signature; keep running.

At iteration300, C2 reached Dice/mIoU0.288867/0.221517 (+0.005400 vs source), Precision/Recall0.3784/0.3477, mean volume2,353 and11 empty predictions. Anchor support fraction0.8538 with mean KL1.0226; 130 optimizer steps from150 attempted batches,20 skipped,6 non-finite Low gradients, cumulative update norm0.2608 and source-relative drift0.2227. Quality remains mildly improved and volume is controlled; continue to the next nodes.

At iteration350, C2 improved to Dice/mIoU0.292700/0.223707 (+0.009234 vs source), Precision/Recall0.3675/0.3526, mean volume2,396 and11 empty predictions. Anchor support fraction0.8546 with mean KL1.0138; 153 optimizer steps from175 attempts,22 skipped,6 non-finite Low-gradient cases, cumulative update norm0.3185 and source-relative drift0.2760. The gain has strengthened across recent nodes without an expansion signature; continue.

At iteration400, C2 reached Dice/mIoU0.299269/0.227838 (+0.015803 vs source), Precision/Recall0.3726/0.3579, mean volume2,427 and11 empty predictions. Anchor support fraction0.8666 with mean KL0.9541; 177 optimizer steps from200 attempted batches,23 skipped,6 non-finite Low gradients, cumulative update norm0.3792 and source-relative drift0.3312. It improved0.006569 from@350; continue to confirm this trajectory over subsequent nodes.

At iteration450, C2 Dice/mIoU increased to0.300740/0.228535 (+0.017274 vs source), Precision/Recall0.3699/0.3594, mean volume2,440 and11 empty predictions. Anchor support fraction0.8589 with mean KL0.9868; 199 optimizer steps from225 attempts,26 skipped,7 non-finite Low gradients, cumulative update norm0.4259 and source-relative drift0.3711. The gain continues with Precision stable; continue.

At iteration500, C2 improved to Dice/mIoU0.302195/0.229360 (+0.018729 vs source), Precision/Recall0.3681/0.3609, mean volume2,448 and11 empty predictions. Anchor support fraction0.8550 with mean KL0.9836; 221 optimizer steps from250 attempts,29 skipped,7 cumulative non-finite Low gradients, cumulative update norm0.4695 and source-relative drift0.4091. The gain continues gradually without a volume/Precision collapse signature.

At iteration550, C2 rose to Dice/mIoU0.305573/0.231603 (+0.022107 vs source), Precision/Recall0.3674/0.3639, mean volume2,460 and10 empty predictions. Anchor support fraction0.8493 with mean KL1.0071; 243 optimizer steps from275 attempted batches,32 skipped,7 non-finite Low-gradient cases, cumulative update norm0.5299 and source-relative drift0.4633. This is another improvement with Precision and volume stable; continue.

At iteration600, C2 reached Dice/mIoU0.311167/0.235760 (+0.027700 vs source), Precision/Recall0.3651/0.3723, mean volume2,536 and9 empty predictions. Anchor support fraction0.8434 with mean KL0.9745; 267 optimizer steps from300 attempts,33 skipped,7 non-finite Low gradients, cumulative update norm0.6087 and source-relative drift0.5371. This is now comparable to B2's current best@1150 while maintaining controlled volume; continue to full budget.

At iteration650, C2 peaked at Dice/mIoU0.312309/0.236078; @700 dipped slightly to0.310736/0.234200 (−0.001572). At@700 Precision/Recall were0.3575/0.3751, mean volume2,584 and7 empty predictions. Anchor support fraction0.8372, mean KL0.9517, 312 optimizer steps/350 attempts,38 skipped,7 cumulative non-finite Low gradients, source-relative drift0.6495. This small one-node decline is not a stop signal; continue.

At iteration750, C2 declined to Dice/mIoU0.296194/0.222305, Precision/Recall0.3431/0.3664, mean volume2,598 and6 empty cases. The aggregate volume changed little, but per-case review found a new single-node expansion in tiny-lesion case0013586010 (predicted221→956 voxels, Dice0.400→0.123, Precision0.335→0.071 from@700), and four cases declined>0.05 with none improving>0.05. High-quality case0015575075 has also eroded gradually from Dice0.832@600 to0.752@750 as predicted volume rose1,345→1,590. This is an early warning consistent with Low-branch expansion; continue one or more nodes to assess persistence before stopping.

### C2 source-anchor stopped at multi-node collapse gate (@800)

After the warning at@750, validation@800 declined again to Dice/mIoU0.292635/0.219173, Precision/Recall0.3529/0.3676. Dice decreased four consecutive nodes from best@650=0.312309 (then@700=0.310736,@750=0.296194,@800=0.292635). The per-case expansion continued: case0013586010 grew from221 predicted voxels/Dice0.400@700 to956/Dice0.123@750 and3,038/Dice0.045@800; Precision fell0.335→0.071→0.023. High-quality case0015575075 fell Dice0.783→0.752→0.699 over@700–800 as its prediction grew1,492→1,792 and Precision declined0.654→0.545. Previously zero-Dice false-positive cases also continued to grow. The source-anchor (weight0.1) did not prevent this drift. Stopped updates at@800; preserved Best@650 and Latest@800, terminated supervisor/worker to prevent resume. This outcome motivates testing the combination of the source anchor with ROI-masked B2; that separate arm is active on GPU1.


### ROI-masked B2 at iteration 1150

Validation Dice/mIoU rose to0.311162/0.236517, Precision/Recall0.3692/0.3658, mean predicted volume2,187 and6 empty predictions. It improved0.003061 from@1100 and is +0.02770 over source. Volume remains slightly below source while Recall improves and Precision stays stable; no expansion warning. Continue to the planned budget.


### ROI-masked B2 at iteration 1200

Validation Dice/mIoU dipped one node to0.310342/0.235741 (−0.000820), while Precision/Recall were0.3895/0.3678, mean volume2,217 and4 empty cases. This single fluctuation remains +0.02688 vs source and improves Precision/Recall; volume is nearly the source level. No collapse gate; continue.

At iteration1250, B2 had a larger one-node Dice decline to0.289888/0.219068 (−0.02045 from@1200), with Precision/Recall0.3788/0.3441, mean volume2,106 and3 empty cases. Predicted volume fell and Precision stayed high; this does not match the prior foreground-expansion collapse signature, and a single node is insufficient to stop. Continue to check whether the decline persists.

At iteration1300, B2 recovered to Dice/mIoU0.298626/0.226180 (+0.008738 from@1250), Precision/Recall0.3788/0.3639, mean volume2,352 and3 empty predictions. Volume and Recall rebounded together while Precision remained stable, so the @1250 decline did not persist. The best remains@1150=0.311162; continue to assess later durability.

At iteration1350, B2 validation improved to Dice/mIoU0.306378/0.232054, Precision/Recall0.3741/0.3860, mean predicted volume2,726 and2 empty predictions. Dice recovered+0.007752 from@1300 and remains above source by0.02291; volume and Recall increased together. This is not yet a sustained Precision/Dice decline, so continue while checking the next nodes for persistent expansion.

At iteration1400, B2 rose again to Dice/mIoU0.307654/0.232679, Precision/Recall0.3622/0.3970, mean predicted volume3,127 and2 empty cases. Volume has risen for three consecutive nodes and Precision is declining as Recall rises, so monitor expansion carefully; however, mean Ground Truth volume is3,952 voxels, current predictions remain below it, and Dice is still increasing. This is not yet a quality-collapse gate; continue to the next validation and examine case-level changes.

### ROI-masked B2 stopped at per-case expansion collapse gate (@1450)

The aggregate score recovered to Dice/mIoU0.312241/0.236448, but detailed case-level review at nodes1200–1450 showed sustained failure in small-lesion and previously high-quality cases. Case0013586010 fell from Dice0.388/predicted191 voxels at@1200 to Dice0.065/predicted3,536 at@1450; Precision fell0.346→0.034 while predicted volume rose on every node from@1200 to@1450. Case0015575075 fell from Dice0.826 to0.580 while its predicted volume rose1,338→2,359 and Precision fell0.723→0.413 (Recall remained near0.97). Two zero-Dice cases,0018900524 and0018430796, grew from zero predictions to15,945 and13,393 voxels, respectively; other tiny-lesion zero-Dice cases also expanded. Aggregate predicted volume increased2,106@1250→2,352@1300→2,726@1350→3,127@1400→3,782@1450 and Precision declined after@1300, with Recall rising. Although the mean prediction is still below mean GT volume, the multi-node per-case collapses and false-positive explosions meet the stop gate. Parameter updates stopped at@1450; Best@1150 Dice0.311162 and Latest@1450 are preserved. The detached B2 supervisor and worker were stopped to prevent auto-resume; GPU1 is available for a targeted follow-up.


### Targeted B2 + C2 source-anchor follow-up launched

To address the specific small-lesion and false-positive drift while retaining B2's average gain, an independent source-initialized run combines ROI-masked B2 local PE allocation with the already active C2 confidence-weighted source-anchor KL (weight0.1, confidence>=0.9; originally empty source cases anchor only consensus-supported foreground). All other B2 settings, including fixed cache, LR5e-6, M3-discount, and 2-case gradient accumulation, are retained. This directly tests whether the source anchor prevents B2's multi-case expansion while preserving recovery. The detached supervisor PID112461 launched worker PID112465 on GPU1; it will resume from latest.pt after an unexpected exit. Startup validation and actual anchor-support metrics are pending. C2 source-anchor alone continues on GPU0.

The combined arm's validation at iteration0 reproduces the shared source baseline (Dice0.283467/mIoU0.217583). Training started on GPU1 with the new fixed-cache copy; first anchor-support and training statistics are pending.

The combined arm reached validation@50 Dice0.283745/mIoU0.217874 and@100 Dice0.284791/mIoU0.218651. Training remains close to source early. An audit found that the hierarchical `both` branch logged the High patch metrics but dropped Low-branch diagnostic keys; this hid the source-anchor support/loss even though the configured anchor is applied in the Low loss. Logging now preserves source-anchor and remote-guard metrics without changing either loss or gradient. The worker resumed from the saved@100 checkpoint so subsequent summaries expose the mechanism activity.

At@150, the combined B2+anchor arm reached Dice/mIoU0.286210/0.219860 (+0.002743 vs source). Source-anchor KL is active (mean0.8341, support fraction0.8623); local-PE support remains sparse at0.000631. There are67 optimizer steps from75 attempted batches,8 skipped, cumulative update norm0.1477 and source-relative drift0.1173. Continue to test whether the anchor contains the B2 small-lesion expansion after more visits.


### C4 continuous-confidence semantic validation launched

The C4 follow-up adds semantic update validation to the B2+source-anchor base. It uses top-ranked continuous source image-level confidence cases as references, excludes the candidate case before selecting references, and validates both D5 pre-head subspace support and cross-case gradient agreement before accepting high-confidence candidate updates. All other cases and the combined High/Low local-PE plus source-anchor losses remain in the same unified training stream. This follows 1.md's semantic-subspace direction while avoiding a fixed reference membership set. The reference selector's default behavior remains unchanged for existing arms; C4 opts into `reference_selection: continuous_top`. The code change only exposes source-anchor diagnostics in the active combined arm and adds this configurable reference-selection mode. Detached supervisor PID127453 launched C4 worker PID127457 on GPU0. Iteration0 validation and first semantic reference-cache build are pending; GPU1 continues C2+B2.

### C2+B2+source-anchor at iteration 200

Validation Dice/mIoU are0.286039/0.219802, a small one-node decline from@150 (−0.000171) and still +0.002573 over the source baseline. Mean Precision/Recall are0.3611/0.3431; mean prediction volume2,299 voxels versus mean GT3,952, with12 empty predictions. Tiny-lesion case0013586010 remains near its prior result (Dice0.3908, 112 predicted voxels at@200 versus Dice0.3953, 109@150); high-quality case0015575075 remains stable (Dice0.8675, 1,239 voxels vs0.8671, 1,240). No zero-Dice false-positive predictions have nonzero volume at this node. This is not a collapse signal; continue.

### C4 deferred-gradient gate integration audit and correction

The first C4 process was stopped at its preserved validation/checkpoint@100 (Dice0.284791; 42 optimizer steps) after a code-path audit found that semantic-update validation was never invoked: M3 deferred per-case gradient accumulation returned from `_train_step` before the existing immediate-optimizer High-selection gate. Its selection state had0 attempts and an empty reference bank, so this run is retained only as a B2+anchor trajectory diagnostic and is not counted as a C4 result. The source-anchor/B2 mechanism was active.

The trainer now evaluates the semantic and cross-case update gate on each unscaled, confidence-discounted per-case gradient before adding that case to the two-case optimizer batch. Rejected candidates contribute a zero gradient; gate decisions are logged when their optimizer batch completes. This preserves the existing case-gradient accumulation schedule and does not alter the B2/anchor losses. A corrected, independent source-initialized C4 run is queued on GPU0 under `C4_semantic_update_validation_deferred_gate_B2_anchor_lr5e-6`; it has a separate output directory and independent fixed-cache metadata. Initial validation and actual gate-attempt/reference-bank diagnostics remain pending.

### C4 gate-scope correction

The first deferred-gate implementation evaluated the combined per-case gradient, so repeated C4 candidates were rejected together with their Low local-PE contribution; the first ten decisions were all rejects and the run completed zero optimizer steps. That run is preserved as an implementation diagnostic only. The trainer now accumulates High and Low gradients separately for the C4 path, evaluates the unscaled discounted High component alone, and retains the Low component when High is rejected. This is the intended C4 scope and leaves the regular B2/C2+B2 paths unchanged. A fresh run was started from the same source checkpoint on GPU0 under `C4_semantic_update_validation_high_only_gate_B2_anchor_lr5e-6`; baseline validation and gate/cache diagnostics are pending. The previous deferred-gate run reached the source-equivalent iteration0 validation (Dice0.283467) before stop, and its first reference bank did build from eight continuous top-confidence cases excluding the candidate.

At@250, C2+B2+source-anchor Dice/mIoU were0.285783/0.219624 (−0.000257 vs@200, +0.002316 vs source). Mean Precision/Recall were0.3572/0.3435, mean predicted volume2,307 voxels and12 empty predictions. Case0013586010 remained stable at Dice0.3954 and114 predicted voxels; case0015575075 remained at Dice0.8675 and1,239 predicted voxels. There were no zero-Dice cases with nonempty predictions. The slight aggregate decline is not accompanied by the per-case expansion seen in the failed B2-only and C2-only arms; continue.

At@300, C2+B2+source-anchor reached Dice/mIoU0.286612/0.220190 (+0.000829 from@250; +0.003145 vs source). Precision/Recall were0.3733/0.3449, mean predicted volume2,331, and11 empty cases; no zero-Dice nonempty predictions. Case0013586010 was Dice0.3925 with116 voxels; case0015575075 was Dice0.8671 with1,240 voxels. Anchor KL/support remain active (mean KL1.0585, support0.8593); 140 optimizer steps have completed from150 visits, with cumulative update norm0.2878 and source-relative drift0.2335. This remains a small aggregate gain with stable monitored cases; continue.

The high-only C4 gate is now operating before the deferred two-case optimizer step. By visit24, its first12 nonzero High candidates were all rejected by the cross-case update test, while semantic subspace accepted all12; the per-decision rows show the Low component remains available and six optimizer batches had occurred. This is an early mechanism diagnostic, not yet a basis to stop: monitor the first scheduled validation and subsequent acceptance/precision trajectory. The first reference bank uses eight top-confidence cases with candidate exclusion and has no semantic cache error.

### Correctly scoped C4 high-only gate at iteration 50

The fresh high-only-gated run reproduced the source baseline at@0 (Dice0.283467/mIoU0.217583). At@50 it measured Dice/mIoU0.283497/0.217604, effectively unchanged; Precision/Recall0.3694/0.3364, mean predicted volume2,223,13 empty predictions, and no zero-Dice nonempty predictions. It completed19 optimizer steps from25 case visits; cumulative update norm0.03394 and source-relative drift0.02144. The monitored cases were stable at this early node (0013586010 Dice0.3682/90 voxels;0015575075 Dice0.8693/1,232 voxels).

The semantic subspace accepted34/36 candidate feature sets, while the cross-case update test accepted0/36 High gradients. High updates have therefore been withheld so far, but Low B2+anchor updates remain active, as confirmed by nonzero parameter updates and optimizer steps. This small sample does not yet establish the gate's utility; continue to@100 and review validation and reference-refresh behavior.

At@350, C2+B2+source-anchor improved to Dice/mIoU0.287979/0.220894 (+0.001367 from@300; +0.004512 vs source). Precision/Recall0.3676/0.3455, mean prediction volume2,336 voxels,11 empty cases, and no zero-Dice nonempty predictions. Case0015575075 stayed at Dice0.8671/1,240 voxels; small-lesion case0013586010 remained Dice0.3895/118 voxels. Anchor support fraction0.8594 and mean KL1.0429; 165 optimizer steps completed from175 visits with source-relative drift0.2765. The aggregate gain remains gradual while monitored volumes are stable; continue.

### C4 high-only semantic-plus-update gate stopped as ineffective at iteration 100

Validation Dice/mIoU were0.283497/0.217604@50 and0.283113/0.217295@100, both near the source baseline and declining at the second node; the matched C2+B2+anchor arm measured0.284791 at@100. At@100 Precision/Recall were0.3695/0.3359, mean predicted volume2,220,13 empty predictions and no zero-Dice nonempty predictions, so there was no foreground-expansion collapse. The mechanism diagnostic was decisive: 69 nonzero High candidate gradients were evaluated, 63 had semantic-subspace support, but none passed cross-case update validation. This gate therefore withheld every High update and did not improve quality over two validation nodes. Stop as ineffective (not collapsed); preserve Best@50 and Latest@100.

A fresh C4 semantic-subspace-only arm is now launched from the source checkpoint on GPU0. It retains candidate-excluded continuous top-confidence references, but permits High contributions when their D5 pre-head features fall within the robust cross-case semantic subspace; the cross-case gradient significance gate is removed because it rejected all candidates. Low local-PE plus source-anchor gradients remain active and are not gated. This follows the historical CSS signal and directly tests whether semantic support alone can filter unstable High updates.

At@400, C2+B2+source-anchor measured Dice/mIoU0.287902/0.220806 (−0.000077 vs@350; +0.004435 vs source). Precision/Recall were0.3678/0.3442, mean predicted volume2,315,11 empty cases and no zero-Dice nonempty predictions. Case0013586010 was Dice0.3939/115 voxels; case0015575075 was Dice0.8706/1,231 voxels. There are188 optimizer steps from200 visits; cumulative update norm0.3807 and source-relative drift0.3082. This is a one-node plateau after steady gains, without monitored-case expansion; continue.

At@450, C2+B2+source-anchor declined to Dice/mIoU0.286306/0.219469 (−0.001596 vs@400; still +0.002840 vs source). Precision/Recall were0.3676/0.3412, mean predicted volume2,279,11 empty cases and no zero-Dice nonempty predictions. Monitored high-quality case0015575075 remained Dice0.8715/1,224 voxels; small-lesion case0013586010 slipped to Dice0.3825/102 voxels as Recall fell to0.3221, with no volume expansion. Anchor KL/support remained active (1.0101/0.8635); 212 optimizer steps from225 visits, source-relative drift0.3339. This is a second consecutive aggregate dip but volume is contracting and Precision/false-positive behavior remain stable, so the prior expansion stop gate is not met. Continue one or more nodes to determine if the trajectory reverses or becomes persistently ineffective.

The new semantic-subspace-only run has reached its initial source-equivalent validation@0. Its first five candidate high gradients are all inside the semantic subspace (5/5 accepted; no semantic-cache errors); this early count is only a startup check, and validation at@50 is pending.

### C4 semantic-subspace-only gate at iteration 50

The independent semantic-only arm reproduced source Dice0.283467/mIoU0.217583 at@0 and reached Dice/mIoU0.283787/0.217902 at@50. Mean Precision/Recall were0.3687/0.3373, mean predicted volume2,232,13 empty cases and no zero-Dice nonempty predictions. It completed19 optimizer steps and source-relative drift0.02166. Across36 High candidate decisions,34 were supported and accepted;2 identical out-of-subspace cases were rejected (relative residual0.3971 vs threshold0.1684). This early trajectory closely matches ungated C2+B2+anchor at@50 and has no collapse signature; continue to@100 to see whether the semantic outlier filter changes durability.

At@500, C2+B2+source-anchor declined to Dice/mIoU0.285635/0.218678 (−0.000671 vs@450; +0.002168 vs source), continuing a four-node drift from its best@350. Precision stayed0.3679 while Recall fell to0.3388; mean predicted volume contracted to2,248,11 empty cases and no zero-Dice nonempty predictions. The small-lesion case0013586010 continued to lose coverage (Dice0.3525,95 voxels vs0.3825,102@450); high-quality case0015575075 remained strong (Dice0.8708,1,219 voxels). This is a gradual recall/volume contraction rather than foreground expansion; continue to@550 for another node before deciding whether the adaptation is becoming ineffective/undersegmenting. Anchor remains active (KL1.0038/support0.8582), with237 optimizer steps and source-relative drift0.3756.

At@500, C2+B2+source-anchor Dice/mIoU0.285635/0.218678 confirmed the gradual decline; Precision remained0.3679, Recall0.3388, prediction volume2,248,11 empty cases and zero zero-Dice nonempty predictions. Small-lesion case0013586010 reached Dice0.3525/95 voxels; high-quality case0015575075 stayed Dice0.8708/1,219 voxels. Since the trajectory contracts rather than expands and no false positives emerge, continue one validation to@550 to distinguish temporary low-quality undercoverage from a persistent decline.

### C4 semantic-subspace-only gate at iteration 100

Validation Dice/mIoU improved from0.283787/0.217902@50 to0.284358/0.218410@100 (source+0.000891). Precision/Recall were0.3669/0.3395, mean predicted volume2,256,13 empty cases and no zero-Dice nonempty predictions. There were41 optimizer steps, cumulative update norm0.08585 and source-relative drift0.06126. The semantic gate accepted63/69 candidate High gradients and rejected6 out-of-subspace cases (all recorded with no cache errors). Tiny-lesion case0013586010 remained at Dice0.3614/100 voxels; high-quality case0015575075 at Dice0.8685/1,234 voxels. The trajectory is modestly above source but still slightly behind ungated C2+B2+anchor at@100 (0.284791); continue to@150 to assess whether the small gain persists.

At@550, the C2+B2+source-anchor trajectory rebounded to a new best Dice/mIoU0.289821/0.221461 (+0.004186 from@500; +0.006355 vs source). Precision/Recall were0.3719/0.3425; mean prediction volume2,250,11 empty cases and no zero-Dice nonempty predictions. The small-lesion case0013586010 recovered to Dice0.3858/105 voxels from0.3525/95@500, while high-quality case0015575075 remained Dice0.8718/1,221 voxels. This resolves the prior short decline without an expansion signature. Anchor support/KL remained0.8510/1.0342; 260 optimizer steps from275 visits, cumulative update norm0.5063 and source-relative drift0.4078. Continue toward the full budget.

### C4 semantic-subspace-only gate at iteration 150

Validation Dice/mIoU reached0.286152/0.219823 (+0.001794 vs@100; +0.002686 vs source), close to matched C2+B2+anchor@150 Dice0.286210. Precision/Recall were0.3624/0.3421, mean predicted volume2,281,13 empty cases and no zero-Dice nonempty predictions. Monitored cases remained stable:0013586010 Dice0.3922/106 voxels,0015575075 Dice0.8682/1,237 voxels. It completed66 optimizer steps from75 visits; source-relative drift0.1099. The semantic filter accepted99/109 candidates and rejected10; there were no semantic cache errors. Its adaptation has recovered modest improvement without an expansion signature; continue.

At@600, C2+B2+source-anchor set another best Dice/mIoU0.293516/0.224030 (+0.003695 vs@550; +0.010049 vs source). Precision/Recall were0.3742/0.3446, mean prediction volume2,227,11 empty cases and no zero-Dice nonempty predictions. Case0013586010 remained Dice0.3889/103 voxels; case0015575075 remained Dice0.8717/1,219 voxels. Anchor KL/support0.9983/0.8439,285 optimizer steps from300 visits, cumulative update norm0.5573 and source-relative drift0.4529. Performance and monitored-case volumes are stable while the aggregate gain strengthens; continue.

At@200, the C4 semantic-only arm measured Dice/mIoU0.285875/0.219626 (−0.000278 vs@150; +0.002408 vs source). Precision/Recall0.3618/0.3423, mean prediction volume2,286,13 empty cases and no zero-Dice nonempty predictions. Case0013586010 remained Dice0.3906/107 voxels and0015575075 Dice0.8690/1,235 voxels. It completed89 optimizer steps; source-relative drift0.1371. The semantic gate accepted137/152 High candidates and rejected15 with no cache errors. The metric is essentially flat around0.286 across@150–200, without collapse; continue to@250 to assess durability.

At@650, C2+B2+source-anchor reached Dice/mIoU0.296737/0.226527 (+0.003221 vs@600; +0.013270 vs source). Precision/Recall0.3735/0.3466, mean predicted volume2,209,11 empty cases and no zero-Dice nonempty predictions. Tiny-lesion case0013586010 recovered to Dice0.4094/105 voxels; high-quality case0015575075 remained Dice0.8712/1,218 voxels. Source-anchor KL/support0.9862/0.8382;308 optimizer steps from325 visits, cumulative update norm0.6099 and source-relative drift0.5004. The previous @450–500 recall dip has recovered; continue toward the planned budget.

At@700, C2+B2+source-anchor advanced to Dice/mIoU0.298277/0.227621 (+0.001540 vs@650; +0.014810 vs source). Precision/Recall0.3746/0.3467, mean predicted volume2,175,11 empty cases and no zero-Dice nonempty predictions. Case0013586010 was Dice0.4032/99 voxels; case0015575075 Dice0.8734/1,210 voxels. Anchor KL/support0.9764/0.8368,332 optimizer steps from350 visits, source-relative drift0.5375. Precision is stable and both monitored cases remain high; continue.

### C4 semantic-subspace-only gate at iteration 250

Dice/mIoU were0.285356/0.219238 (−0.000519 vs@200; +0.001889 vs source). Precision/Recall0.3575/0.3425, mean prediction volume2,296,12 empty cases and no zero-Dice nonempty predictions. Case0013586010 was Dice0.3876/109 voxels; case0015575075 remained Dice0.8682/1,237 voxels. There were113 optimizer steps and source-relative drift0.1775. The gate accepted174/193 candidates and rejected19 with no cache errors. This is a modest plateau near the source-level improvement, not a collapse; continue to@300 for a further node.


### C2+B2+source-anchor at iteration 750

The validation set a new best Dice/mIoU of0.298355/0.227517 (+0.000079 vs@700; +0.014888 vs the source baseline). Mean Precision/Recall were0.3727/0.3462, with 2,166 mean predicted voxels,10 empty predictions, and7 near-zero-Dice (<1e-8) nonempty predictions. The tiny-lesion case0013586010 declined from Dice0.4032/99 voxels@700 to0.3673/96@750, while case0015575075 remained strong at Dice0.8718/1,214 voxels. This is an aggregate improvement with a localized small-lesion regression; monitor that case together with volume and recall at@800. The run completed357 optimizer steps from375 visits; the last update norm was0.00239, cumulative update norm0.6970, and source-relative drift0.5745. Source-anchor loss/support remain active (mean loss0.9934; support fraction0.8391).

### C4 semantic-subspace-only gate at iteration 300

The semantic-only arm reached Dice/mIoU0.286493/0.220155 at@300 (+0.000617 vs@250; +0.003026 vs source), still below matched C2+B2+source-anchor@300 (0.286612, effectively tied). Precision/Recall were0.3795/0.3445, with 2,320 mean predicted voxels,11 empty predictions and6 near-zero-Dice (<1e-8) nonempty predictions. Case0013586010 improved to Dice0.3939/115 voxels from0.3876/109@250; case0015575075 remained Dice0.8679/1,238 voxels. The run completed137 optimizer steps from150 visits, with source-relative drift0.2293. Semantic subspace accepted215/235 High candidate decisions (91.5%), rejecting20; the gate had no cache errors. This remains a modest gain with a stable prediction-volume profile; continue toward the full budget.


### Metric audit: effectively-zero Dice values

A per-case audit found that the metric implementation adds a tiny epsilon, so completely missed tumors with large nonempty false-positive masks are stored as Dice values near1e-11 rather than exactly0. Earlier statements that there were “no zero-Dice nonempty predictions” counted exact numeric zeros only and were inaccurate; this correction supersedes those phrases. Using Dice<1e-8, C2+B2+anchor has6 nonempty near-zero cases at source initialization,6 at@700,7 at@750 and7 at@800; C4 semantic-only has6 at source and6 at@300. Six recurrent C2 cases already appear at source, and their false-positive mask volumes generally grow over training (for example, case0014578613 goes from3,454 voxels at source to3,531@800; case0018830835 from1,975 to2,211; case0001547059 from59 to652). A seventh case appears as a tiny1-voxel prediction at@750, growing to6 voxels@800. At the same time, total mean predicted volume falls from2,227 at source to2,143@800, aggregate Dice plateaus near0.298, and mean Precision/Recall remain0.370/0.344; this is localized persistent false-positive growth rather than global foreground-volume collapse. Continue for the next node while explicitly monitoring these cases; if the count or volume growth broadens alongside declining precision, use the existing collapse review before continuing the full budget.

At@800, C2 Dice reached0.298443 (+0.000088 vs@750), but mIoU fell to0.226988 from0.227517. Precision/Recall were0.3701/0.3438. The small-lesion case0013586010 contracted further to Dice0.3493/80 voxels, while case0015575075 stayed at Dice0.8713/1,213 voxels. There were382 optimizer steps from400 visits; source-relative drift0.6273. The slight Dice peak and worsening tiny-lesion coverage do not yet show global collapse, but they reduce confidence in continued benefit.


At@350, the C4 semantic-only arm improved to Dice/mIoU0.288219/0.221165 (+0.001726 vs@300; +0.004752 vs source). Precision/Recall were0.3697/0.3453, mean prediction volume2,323 voxels,11 empty cases and6 near-zero-Dice nonempty cases. The monitored small-lesion case0013586010 recovered to Dice0.3969/113 voxels; case0015575075 stayed Dice0.8682/1,237 voxels. It completed162 optimizer steps from175 visits; source-relative drift0.2717. The semantic gate accepted251/274 candidates (91.6%) and rejected23; cache errors remained zero. The improvement is larger than C2’s @300 but both remain far below the 0.38 project target, and near-zero cases still show localized false-positive volume growth; continue while tracking those cases.


### C2+B2+source-anchor at iteration 850

C2 fell from Dice/mIoU0.298443/0.226988@800 to0.297951/0.226368@850 (−0.000493/−0.000620). Precision/Recall were0.3707/0.3421, mean predicted volume2,131 voxels,10 empty predictions and8 near-zero-Dice (<1e-8) nonempty cases. The monitored small-lesion case0013586010 contracted further to Dice0.3318/68 voxels; case0015575075 remained Dice0.8713/1,213 voxels. The run completed407 optimizer steps from425 visits, cumulative update norm0.8040 and source-relative drift0.6688; anchor KL/support stayed active (1.0080/0.8407). This is a second consecutive node below the @700 best, with continued recall and tiny-lesion coverage loss, while global mean volume is contracting rather than expanding. Keep one more validation to determine whether the decline persists; do not describe the current trajectory as unambiguously stable.


At@400, C4 semantic-subspace-only measured Dice/mIoU0.289246/0.221815 (+0.001027 vs@350; +0.005779 vs source). Precision/Recall were0.3711/0.3453, mean prediction volume2,312,11 empty cases and6 near-zero-Dice nonempty cases (the same recurrent cases seen at source). Case0013586010 remained stable at Dice0.3954/114 voxels; case0015575075 was Dice0.8717/1,228 voxels. It completed185 optimizer steps from200 visits; cumulative update norm0.3836 and source-relative drift0.3114. The semantic gate accepted290/316 candidate High decisions (91.8%), rejected26 and had no cache errors. One additional non-finite High gradient was recorded (11 cumulative vs10@350), while optimizer updates and validation continued; Low non-finite count remained3. This is a gradual improvement over source but still below the parallel C2 arm’s best and far from the0.38 target; continue toward the next node.


### Evaluation-only initial-Dice subgroup audit

Using source-model Dice to define groups (GT used only to compute evaluation metrics, never for training or adaptation), the44 cases split into22 initially<0.1,10 initially0.1–0.5, and12 initially>0.5. At C2@850, group means moved from0.00182/0.33086/0.76033 to0.03661/0.32652/0.75327, respectively: the gain is concentrated in the initially poor group, while the medium and high groups are slightly below source. At C4@400, means were0.00938/0.33061/0.76787: the improvement in initially poor cases is smaller, the medium group is essentially preserved, and the high group is modestly above source. These descriptive subgroup results are based on the repeatedly inspected44-case evaluation set and are not independent test evidence.


### C2+B2+source-anchor at iteration 900

After the @850 dip, C2 rebounded to a new best Dice/mIoU0.300248/0.228554 (+0.002298/+0.002185 vs@850; +0.016782 Dice vs source). Precision/Recall were0.3697/0.3440; mean predicted volume2,116,10 empty cases; near-zero-Dice nonempty cases returned to7. The recurrent error cases remain localized, while total volume continues to contract. Small-lesion case0013586010 stayed undercovered at Dice0.3333/67 voxels; case0015575075 was stable at Dice0.8721/1,211 voxels. There were431 optimizer steps from450 visits; cumulative update norm0.8521, source-relative drift0.7103; anchor loss/support1.0166/0.8352. The rebound and recall recovery argue against stopping on the single preceding decline, but the tiny-lesion deficit remains.

At@900, source-Dice-defined evaluation groups (GT used only for evaluation) had means: initial<0.1,22 cases,0.03877; initial0.1–0.5,10 cases,0.32921; initial>0.5,12 cases,0.75549. Relative to source initialization, changes are approximately+0.0370,−0.0017, and−0.0048.


At@450, C4 semantic-only dipped to Dice/mIoU0.287426/0.220316 (−0.001820/−0.001499 vs@400). Precision/Recall were0.3687/0.3422; mean prediction volume2,285,11 empty cases and6 near-zero-Dice nonempty cases. Case0013586010 was Dice0.3828/107 voxels and case0015575075 remained Dice0.8724/1,224 voxels. The run completed209 optimizer steps from225 visits, source-relative drift0.3418; the semantic filter accepted324/356 decisions (91.0%) with no cache errors. This is one-node degradation with overall volume contraction and stable monitored volumes, so continue one node rather than stop.


### C2+B2+source-anchor at iteration 950

C2 improved to a new best Dice/mIoU0.303492/0.231143 (+0.003244/+0.002590 vs@900; +0.020025 Dice vs source). Precision/Recall were0.3702/0.3481, mean predicted volume2,108,8 empty predictions and9 near-zero-Dice (<1e-8) nonempty cases. The small-lesion case0013586010 recovered from0.3333/67 voxels@900 to0.3565/81; case0015575075 remained Dice0.8686/1,220 voxels. Thus aggregate Dice and recall improved while localized near-zero false-positive cases increased; this remains a mixed, rather than globally collapsed, trajectory. There were453 optimizer steps from475 visits; cumulative update norm0.9027, source-relative drift0.7552; anchor KL/support0.9988/0.8282. Continue while watching whether the extra false-positive cases persist or disappear at the next node.

The evaluation-only initial-Dice group means at@950 were: initially<0.1 (22 cases),0.04214; initially0.1–0.5 (10),0.33675; initially>0.5 (12),0.75492. Relative to source, changes are+0.04033/ +0.00588/−0.00541, respectively.


### C4 semantic-subspace-only gate at iteration 500

C4 declined a second consecutive node to Dice/mIoU0.286964/0.219753 (−0.000462/−0.000563 vs@450; −0.002282 vs its@400 best, but still +0.003497 vs source). Precision/Recall were0.3689/0.3400, mean prediction volume2,252,11 empty cases and6 near-zero-Dice nonempty cases. Small-lesion case0013586010 fell to Dice0.3471/93 voxels; case0015575075 stayed Dice0.8712/1,218 voxels. It completed234 optimizer steps from250 visits; cumulative update norm0.4729, source-relative drift0.3835. The semantic gate accepted357/394 candidate updates (90.6%) with no cache errors; non-finite gradient counts were unchanged at11 High/3 Low. This is a repeated quality/recall decline and worsening small-lesion coverage without global prediction expansion or below-source Dice. Continue one node to@550 to resolve whether the C4 gain is persisting or eroding.


### C2+B2+source-anchor at iteration 1000

C2 made a clear step up to Dice/mIoU0.307761/0.234093 (+0.004269/+0.002950 vs@950; +0.024294 Dice vs source). Precision/Recall were0.3717/0.3553. Mean predicted volume was2,135,7 empty cases. The tiny-lesion case0013586010 recovered to Dice0.4235/106 voxels; high-quality case0015575075 remained strong at Dice0.8627/1,242 voxels. There were477 optimizer steps from500 visits; cumulative update norm0.9499, source-relative drift0.7952; anchor KL/support1.0125/0.8285.

Near-zero-Dice (<1e-8) nonempty cases rose to10, but three are isolated1-voxel predictions; their combined foreground volume is10,950 versus8,077 at source (+2,873), while the six recurrent false-positive cases remain. This makes near-zero count alone sensitive to tiny specks, so the audit will report both count and total predicted volume for these cases. The global mean volume has nevertheless contracted from2,227 to2,135. Initial-source-Dice group means were computed for evaluation only: initially<0.1,22 cases,0.04561; initially0.1–0.5,10 cases,0.34814; initially>0.5,12 cases,0.75471. Changes from source are+0.04380/+0.01728/−0.00562, respectively; the low group remains very low in absolute Dice.


### C4 semantic-subspace-only gate at iteration 550

C4 rebounded to a new best Dice/mIoU0.291270/0.222553 (+0.004306/+0.002801 vs@500; +0.007804 vs source). Precision/Recall were0.3738/0.3429, mean prediction volume2,239,11 empty predictions. The near-zero-Dice nonempty group stayed at6 cases with8,740 total predicted voxels, modestly above source8,077 and well below C2@1000’s10,950. Small-lesion case0013586010 recovered to Dice0.3840/101 voxels; case0015575075 remained Dice0.8722/1,220 voxels. It completed256 optimizer steps from275 visits; cumulative update norm0.5112, source-relative drift0.4162. Semantic support accepted393/435 candidates (90.3%) with no cache errors; non-finite gradient counts remained11 High/3 Low. This rebound resolves the two-node short decline; continue.

Evaluation-only source-Dice group means at@550 were: initial<0.1,22 cases,0.01664; initial0.1–0.5,10 cases,0.32599; initial>0.5,12 cases,0.76583. Changes from source are+0.01482/−0.00488/+0.00550. GT was used for evaluation grouping only, never for adaptation.


### C2+B2+source-anchor at iteration 1050

C2 improved again to Dice/mIoU0.308851/0.234827 (+0.001090/+0.000734 vs@1000; +0.025384 Dice vs source). Precision/Recall were0.3713/0.3579; mean prediction volume2,152,7 empty cases. Near-zero-Dice nonempty cases remained10 and their total predicted volume rose to11,338. Small-lesion case0013586010 reached Dice0.4247/110 voxels; case0015575075 dipped to Dice0.8574/1,256 voxels. The run completed501 optimizer steps from525 visits, cumulative update norm0.9978 and source-relative drift0.8338. Anchor KL/support remained active (0.9895/0.8270). This is a second consecutive best validation with improved recall and small-lesion coverage, alongside increasing localized false-positive volume; continue while tracking both effects.

Initial-source-Dice evaluation-only group means at@1050: <0.1 (22 cases),0.04662;0.1–0.5 (10),0.35117;>0.5 (12),0.75434. Relative to source, changes are+0.04481/+0.02030/−0.00599.


### C4 semantic-subspace-only gate at iteration 600

C4 reached a new best Dice/mIoU0.293241/0.223705 (+0.001971/+0.001152 vs@550; +0.009775 vs source). Precision/Recall were0.3748/0.3430, mean prediction volume2,208,11 empty cases. Six near-zero-Dice nonempty cases totaled8,795 voxels, still only modestly above source8,077 and below the C2 arm’s current 11,338 at@1050. Case0013586010 was Dice0.3689/95 voxels; case0015575075 stayed Dice0.8714/1,215 voxels. There were281 optimizer steps from300 visits; cumulative update norm0.5639 and source-relative drift0.4635. The semantic gate accepted429/472 decisions (90.9%), with43 rejects and no cache errors. This recovers the @450–500 dip and continues gradual gains without the same false-positive-volume growth seen in ungated C2; continue.


### C2+B2+source-anchor at iteration 1100

C2 reached a new best Dice/mIoU0.311147/0.236333 (+0.002296/+0.002240 vs@1050; +0.027680 Dice vs source). Precision/Recall were0.3701/0.3644; mean predicted volume2,200,6 empty cases. The small-lesion case0013586010 improved to Dice0.4539/133 voxels, while high-quality case0015575075 fell to Dice0.8468/1,289 voxels, showing a high-case precision/volume tradeoff. Near-zero-Dice cases remained10, but their combined predicted volume fell from11,338@1050 to9,591; global mean volume remains slightly below source. The run completed524 optimizer steps from550 visits; cumulative update norm1.0535, source-relative drift0.8822; anchor KL/support0.9726/0.8288.

Evaluation-only source-Dice groups at@1100: initial<0.1 (22),0.04826; initial0.1–0.5 (10),0.35813; initial>0.5 (12),0.75396. Relative to source, changes are+0.04644/+0.02727/−0.00637.


### C4 semantic-subspace-only gate at iteration 650

C4 improved to a new best Dice/mIoU0.297278/0.226932 (+0.004037/+0.003227 vs@600; +0.013811 vs source). Precision/Recall were0.3737/0.3462, mean prediction volume2,202,11 empty predictions. Six near-zero-Dice nonempty cases totaled8,974 predicted voxels. Case0013586010 was Dice0.3936/100 voxels and case0015575075 Dice0.8718/1,214 voxels. It completed304 optimizer steps from325 visits; cumulative update norm0.6190 and source-relative drift0.5136. Semantic support accepted465/511 decisions (91.0%), rejecting46 with no cache errors. This is a renewed gain with lower localized false-positive volume than the C2 arm; continue toward2000.


### C2+B2+source-anchor at iteration 1150

C2 reached a new best Dice/mIoU0.313437/0.237993 (+0.002290/+0.001660 vs@1100; +0.029970 Dice vs source). Precision/Recall rose to0.3928/0.3698; mean predicted volume2,207 with4 empty predictions. The tiny-lesion case0013586010 was Dice0.4403/169 voxels, while case0015575075 declined to Dice0.8340/1,324 voxels and HD95 increased to52.07, indicating a substantial high-case boundary/false-positive regression at this node. Near-zero-Dice nonempty cases numbered11 with10,017 total predicted voxels. It completed547 optimizer steps from575 visits; cumulative update norm1.1185, source-relative drift0.9420; anchor KL/support0.9530/0.8278. The aggregate gain is meaningful but high-quality case erosion now needs close review; continue one node and check if this boundary degradation persists.

Evaluation-only initial-source-Dice group means at@1150 were0.05183/0.36128/0.75318 for groups<0.1 (22 cases),0.1–0.5 (10),>0.5 (12), respectively.


### C4 semantic-subspace-only gate at iteration 700

C4 advanced to a new best Dice/mIoU0.298868/0.228122 (+0.001591/+0.001190 vs@650; +0.015402 vs source). Precision/Recall were0.3739/0.3469, mean prediction volume2,182,11 empty cases. The six near-zero-Dice cases totaled9,176 predicted voxels. Case0013586010 was Dice0.3740/97 voxels; case0015575075 recovered to Dice0.8734/1,210 voxels. There were328 optimizer steps from350 visits; cumulative update norm0.6623 and source-relative drift0.5513. Semantic support accepted500/552 decisions (90.6%) with no cache errors. Compared with C2’s growing low-group improvement, C4 currently keeps near-zero-case volume much closer to source; continue to@750 and compare matched nodes.


### C2+B2+source-anchor expansion warning at iteration 1200

C2 dropped from Dice/mIoU0.313437/0.237993@1150 to0.307478/0.233853@1200 (−0.005959/−0.004140). Precision fell to0.3829 while Recall rose to0.3749; mean predicted volume increased to2,315 and empty predictions fell to3. The small-lesion case0013586010 abruptly expanded from169 predicted voxels@1150 to1,278 (GT149), with Dice0.1079, Precision0.0603 and HD95233.17. Case0015575075 also degraded to Dice0.8051/1,410 voxels and HD9557.67. Near-zero-Dice cases were12 with11,242 total voxels; 571 optimizer steps from600 visits, cumulative update norm1.1759 and source-relative drift0.9931; anchor remains active (KL0.9545/support0.8254). This node combines aggregate decline, volume growth, lower Precision, higher Recall and severe per-case expansion. Preserve @1200 and continue only through the immediate confirmation@1250 under collapse review; stop this arm if the abnormal expansion persists or worsens.

Evaluation-only initial-source-Dice groups at@1200: <0.1 (22),0.05378;0.1–0.5 (10),0.33290;>0.5 (12),0.75139. Relative to source, changes are+0.05197/+0.00204/−0.00894.


### C4 semantic-subspace-only gate at iteration 750

C4 was essentially flat at Dice/mIoU0.298647/0.227852 (−0.000221/−0.000270 vs@700; still +0.015181 vs source). Precision/Recall were0.3721/0.3460; mean prediction volume2,170,10 empty cases. Near-zero-Dice nonempty cases rose to7 with9,451 combined voxels. Case0013586010 was Dice0.3554/93 voxels, while case0015575075 remained Dice0.8709/1,214 voxels. It completed353 optimizer steps from375 visits; cumulative update norm0.7069, source-relative drift0.5881; semantic support accepted538/595 decisions (90.4%), with no cache errors. This is a one-node plateau and modest FP-volume increase; continue to@800.


### C2+B2+source-anchor stopped after confirmed expansion collapse at iteration 1250

The confirmation node worsened the @1200 event: Dice/mIoU fell further to0.292824/0.221106, Precision/Recall0.3778/0.3532, mean predicted volume2,272 and only3 empty predictions. Case0013586010 expanded again from1,278 to1,920 voxels (GT149), with Dice0.0599, Precision0.0323 and HD95233.22. Case0015575075 fell to Dice0.7977/1,430 voxels, HD9558.95. Near-zero-Dice nonempty cases totaled12 with15,340 predicted voxels. This is a second consecutive severe expansion node with worsening aggregate quality, small-lesion false foreground, high-case boundary regression, and contraction in empty predictions; stop this arm at@1250. Preserve the best checkpoint at@1150 (Dice0.313437) and the latest checkpoint at@1250. The planned2000 visits were not completed because the explicit sustained-collapse criterion was met.

The next independent source-initialized experiment was launched on GPU1 with source-anchor weight0.2 (vs0.1), all other C2+B2 settings held fixed. Its initial validation reproduced source Dice0.283467/mIoU0.217583; training has started from visit0. This targeted escalation tests whether stronger confidence-weighted source anchoring suppresses confirmed drift without changing the local PE mechanism. C4 semantic-subspace-only continues on GPU0.


### C4 semantic-subspace-only gate at iteration 800

C4 declined to Dice/mIoU0.298096/0.226742 (−0.000552/−0.001110 vs@750; −0.000773 from best@700, but +0.014629 vs source). Precision/Recall were0.3701/0.3427; mean prediction volume2,143,10 empty cases. Seven near-zero-Dice nonempty cases totaled9,652 voxels. Case0013586010 dropped to Dice0.3318/74 voxels; case0015575075 stayed at Dice0.8716/1,210 voxels. There were378 optimizer steps from400 visits; cumulative update norm0.7645, source-relative drift0.6395. Semantic support accepted580/640 decisions (90.6%), with no cache errors. This is a second consecutive dip and tiny-lesion undercoverage, but no global expansion signature; inspect @850 before judging persistence.


### C2+B2+source-anchor weight0.2 at iteration 50

The new independent run reproduced the source baseline at@0 and measured Dice/mIoU0.283735/0.217870@50 (source+0.000268). Precision/Recall were0.3686/0.3373; mean predicted volume2,233,13 empty cases. Near-zero-Dice nonempty predictions remained6 with8,129 total voxels, close to source8,077. It completed19 optimizer steps from25 visits; cumulative update norm0.00833 and source-relative drift0.00605; anchor KL/support0.9238/0.8656. This is an expected early stability node; continue to@100.


### C4 semantic-subspace-only gate at iteration 850

C4 declined for the fourth node from its@700 best to Dice/mIoU0.297847/0.226373 (−0.000249/−0.000369 vs@800; +0.014380 vs source). Precision/Recall were0.3704/0.3418; mean volume2,137,9 empty cases. Near-zero-Dice nonempty cases rose to8 with9,950 combined voxels. Small-lesion case0013586010 contracted to Dice0.3148/67 voxels; case0015575075 remained Dice0.8704/1,213 voxels. It completed402 optimizer steps from425 visits, source-relative drift0.6768; semantic gate accepted617/680 decisions (90.7%) with no cache errors. The cumulative decline and loss of tiny-lesion coverage warrant close review, but Dice remains above source and global volume is below source, so continue one more node rather than apply a collapse stop.


### C2+B2+source-anchor weight0.2 at iteration 100

The run remained close to source with Dice/mIoU0.284769/0.218638 (+0.001302/+0.001055 vs source). Precision/Recall were0.3667/0.3401; mean prediction volume2,261,13 empty cases. The six near-zero-Dice nonempty cases totaled8,293 predicted voxels, near source8,077. Small-lesion case0013586010 was Dice0.3665/102 voxels; case0015575075 Dice0.8677/1,236 voxels. It completed42 optimizer steps from50 visits; cumulative update norm0.08994 and source-relative drift0.06804. Anchor KL/support0.9548/0.8404. These early results do not show the late false-positive event yet; continue.


### C4 semantic-subspace-only gate at iteration 900

C4 rebounded to a new best Dice/mIoU0.299973/0.228251 (+0.002126/+0.001878 vs@850; +0.016506 vs source), ending the four-node dip. Precision/Recall were0.3695/0.3432; mean prediction volume2,117,8 empty cases. Nine near-zero-Dice nonempty cases totaled10,106 voxels. Case0013586010 remained undercovered at Dice0.3163/66 voxels; case0015575075 was Dice0.8686/1,213 voxels. It completed426 optimizer steps from450 visits; cumulative update norm0.8577, source-relative drift0.7198. Semantic support accepted650/716 decisions (90.8%) with no cache errors. The aggregate rebound and lower global volume do not indicate collapse; continue toward the planned budget.


### C2+B2+source-anchor weight0.2 at iteration 150

C2 with doubled anchor weight measured Dice/mIoU0.286125/0.219790 (+0.002658/+0.001907 vs source). Precision/Recall were0.3617/0.3427; mean predicted volume2,294,13 empty cases. Near-zero-Dice nonempty cases fell to5 totaling8,269 predicted voxels, below the six cases/8,077 voxels at source; this is an early indication the stronger anchor may restrain FP drift. Case0013586010 improved to Dice0.3908/112 voxels and case0015575075 stayed at Dice0.8671/1,240 voxels. There were67 optimizer steps from75 visits; source-relative drift0.1194; anchor KL/support0.9100/0.8485. Continue, since only three validation points are available and the late collapse window remains untested.


### C4 semantic-subspace-only gate at iteration 950

C4 improved to a new best Dice/mIoU0.302226/0.229834 (+0.002253/+0.001583 vs@900; +0.018759 vs source). Precision/Recall were0.3709/0.3454; mean prediction volume2,089,8 empty cases. Near-zero-Dice nonempty cases numbered9, totaling10,335 voxels. Case0013586010 was Dice0.3514/73 voxels; case0015575075 Dice0.8656/1,223 voxels. There were447 optimizer steps from475 visits; cumulative update norm0.9081, source-relative drift0.7653. Semantic support accepted679/750 candidates (90.5%), with71 rejects and no cache errors. This is another gain, with the low-lesion case still undercovered; continue.


### C2+B2+source-anchor weight0.2 at iteration 200

The stronger-anchor arm measured Dice/mIoU0.286268/0.219994 (+0.002802/+0.002411 vs source; nearly flat vs@150). Precision/Recall were0.3577/0.3436; mean prediction volume2,304,12 empty cases. Six near-zero-Dice cases totaled8,329 voxels, close to source8,077. Case0013586010 remained Dice0.3939/115 voxels; case0015575075 Dice0.8675/1,239 voxels. It completed90 optimizer steps from100 visits; cumulative update norm0.1867 and source-relative drift0.1478; anchor KL/support0.8201/0.8300. The early FP-volume control signal persists without aggregate collapse; continue to@250.


### C4 semantic-subspace-only gate at iteration 1000

C4 improved again to a new best Dice/mIoU0.303750/0.230723 (+0.001524/+0.000890 vs@950; +0.020283 vs source). Precision/Recall were0.3704/0.3487; mean prediction volume2,110,7 empty cases. Ten near-zero-Dice nonempty cases totaled10,725 voxels. Case0013586010 was Dice0.3574/86 voxels; case0015575075 Dice0.8607/1,238 voxels. It completed470 optimizer steps from500 visits, cumulative update norm0.9542 and source-relative drift0.8046. Semantic support accepted716/791 decisions (90.5%), rejecting75 without cache errors. This remains a gradual aggregate improvement with persistent localized errors; continue.


### C2+B2+source-anchor weight0.2 at iteration 250

Dice/mIoU were0.285989/0.219795 (−0.000280/−0.000199 vs@200; +0.002522 vs source). Precision/Recall were0.3570/0.3439, mean predicted volume2,314,12 empty cases. Six near-zero-Dice cases totaled8,438 voxels, still close to source8,077. Case0013586010 was Dice0.3925/116 voxels; case0015575075 Dice0.8671/1,240 voxels. It completed115 optimizer steps from125 visits; cumulative update norm0.2352 and source-relative drift0.1879; anchor KL/support0.9017/0.8358. This is an early plateau with controlled false-positive volume; continue to@300.


### C4 semantic-subspace-only gate at iteration 1050

C4 advanced to another new best Dice/mIoU0.305319/0.231783 (+0.001570/+0.001059 vs@1000; +0.021852 vs source). Precision/Recall were0.3692/0.3528; mean prediction volume2,149,7 empty cases. Ten near-zero-Dice nonempty cases totaled11,252 voxels. Case0013586010 improved to Dice0.3659/97 voxels; case0015575075 declined to Dice0.8519/1,266 voxels. It completed494 optimizer steps from525 visits; cumulative update norm1.0011, source-relative drift0.8420. Semantic support accepted753/833 candidates (90.4%), with80 rejects and no cache errors. Aggregate quality and recall continue to rise, while high-quality case precision and localized false-positive volume erode; continue.


### C2+B2+source-anchor weight0.2 at iteration 300

The arm reached Dice/mIoU0.287735/0.220868 (+0.001747/+0.000874 vs@250; +0.004269 vs source). Precision/Recall were0.3772/0.3458; mean prediction volume2,335,11 empty cases. Six near-zero-Dice nonempty cases totaled8,619 voxels, still near source8,077. Case0013586010 improved to Dice0.3970/118 voxels; case0015575075 was Dice0.8671/1,240 voxels. There were139 optimizer steps from150 visits; cumulative update norm0.2882, source-relative drift0.2349; anchor KL/support1.0278/0.8538. The short plateau has recovered without the prior widening of near-zero FP volume; continue beyond the old collapse window.


### C4 semantic-subspace-only gate at iteration 1100

C4 reached a new best Dice/mIoU0.310115/0.235232 (+0.004795/+0.003449 vs@1050; +0.026648 vs source). Precision/Recall were0.3711/0.3626; mean predicted volume2,216,6 empty cases. Ten near-zero-Dice nonempty cases totaled9,661 voxels. Small-lesion case0013586010 improved to Dice0.4176/124 voxels. High-quality case0015575075 regressed to Dice0.8368/1,314 voxels with HD9551.41, a substantial localized boundary/false-positive warning. There were517 optimizer steps from550 visits; cumulative update norm1.0574, source-relative drift0.8912. Semantic support accepted789/873 candidates (90.4%), with no cache errors. The global volume remains below source and near-zero FP volume declined, but retain close review of the high-quality case at@1150.


### C2+B2+source-anchor weight0.2 at iteration 350

Dice/mIoU improved to0.288968/0.221601 (+0.001233/+0.000733 vs@300; +0.005501 vs source). Precision/Recall were0.3692/0.3466, mean prediction volume2,341,11 empty cases. Six near-zero-Dice cases totaled8,792 voxels, still close to source8,077. Small-lesion case0013586010 was Dice0.3985/122 voxels; case0015575075 Dice0.8667/1,241 voxels. The run completed164 optimizer steps from175 visits, cumulative update norm0.3391 and source-relative drift0.2781; anchor KL/support1.0202/0.8546. This early gain persists without the false-positive-volume growth seen in the stopped weight-0.1 arm; continue beyond@350.


### C2+B2+source-anchor weight0.2 at iteration 400

Dice/mIoU were0.288952/0.221424 (+0.000016/+0.000177 vs@350; +0.005485 vs source). Precision/Recall0.3701/0.3456; mean predicted volume2,322,11 empty cases. Six near-zero-Dice cases totaled8,836 voxels. Case0013586010 was Dice0.3910/117 voxels; case0015575075 Dice0.8690/1,235 voxels. It completed187 optimizer steps; source-relative drift0.3112; anchor KL/support0.9626/0.8666. This is a plateau near@350 without renewed FP expansion; continue.

### C4 semantic-subspace-only gate at iteration 1150: per-case expansion warning

C4 rose to a new best Dice/mIoU0.311809/0.236551 (+0.001695/+0.000787 vs@1100; +0.028342 vs source). Precision/Recall increased to0.3899/0.3698, but mean predicted volume also rose to2,255 with4 empty cases. Eleven near-zero-Dice cases totaled10,222 voxels. Case0013586010 expanded to214 predicted voxels (GT149), with Dice0.3747, Precision0.3178, Recall0.4564 and HD95206.42; case0015575075 worsened to Dice0.8169/1,368 voxels, HD9556.07. It completed540 optimizer steps from575 visits; cumulative update norm1.1242 and source-relative drift0.9523; semantic gate accepted824/911 decisions (90.5%) without cache errors. This is a mixed node: aggregate metrics improve, while two monitored cases show substantial false-positive/boundary deterioration and global volume begins exceeding source. Preserve@1150 and continue to@1200 for confirmation; stop only if the expansion/quality regression persists.

### C4 semantic-subspace-only gate stopped at iteration 1200 after confirmed expansion collapse

The @1150 expansion warning persisted and worsened at @1200: mean Dice/mIoU fell from0.311809/0.236551 to0.306535/0.233055, while mean precision/recall were0.3814/0.3752. Mean predicted volume expanded to2,451 voxels and empty predictions fell to3. Twelve near-zero-Dice nonempty cases totaled13,852 predicted voxels. Case0013586010 expanded to2,019 voxels for149 GT (Dice0.06642, Precision0.03566, Recall0.48322, HD95233.19); case0015575075 regressed to Dice0.77787 at1,492 voxels (GT1,002), HD9560.22. This confirms the two-node localized false-foreground/boundary decline alongside a global Dice reversal. Stop C4 at@1200 under the sustained-collapse gate; preserve best@1150 (Dice0.311809) and latest@1200. The run completed564 optimizer steps from600 visits; source-relative parameter drift was1.0063 and CSS accepted860/949 candidates (90.6%). GPU0 is freed for the next controlled experiment; C2+B2 with anchor weight0.2 continues independently on GPU1.

### C2+B2+source-anchor weight0.2 at iteration 450

Dice/mIoU fell to0.287118/0.220050 (−0.001834/−0.001374 vs@400; still +0.003651/+0.002467 vs source). Precision/Recall were0.3689/0.3422; mean predicted volume2,287 with11 empty predictions. Six near-zero-Dice nonempty cases totaled8,776 voxels, nearly unchanged from@400. Case0013586010 was Dice0.3813/108 voxels and case0015575075 remained Dice0.8716/1,226 voxels. This is one modest aggregate dip without FP-volume expansion; continue to@500 and reassess the trajectory.

### C2+B2+source-anchor weight0.2 at iteration 500

Dice/mIoU recovered slightly to0.287238/0.219735 (+0.000120/−0.000315 vs@450; +0.003772/+0.002152 vs source). Precision/Recall were0.3686/0.3404. Mean predicted volume was2,256,11 predictions empty; six near-zero-Dice nonempty cases totaled8,834 voxels. This is consistent with@400 and does not show the former weight-0.1 expansion pattern. Continue through later nodes, especially the old collapse interval.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 50

The independent source-initialized arm reproduced baseline Dice/mIoU0.283467/0.217583 at@0, then reached0.283806/0.217921 at@50. Mean predicted volume was2,232,13 empty predictions; six near-zero-Dice nonempty cases totaled8,112 voxels. Case0013586010 was Dice0.3682/90 voxels and case0015575075 Dice0.8689/1,233 voxels, both near source behavior. Early stability is expected; continue.

### C2+B2+source-anchor weight0.2 at iteration 550

Dice/mIoU improved to0.291470/0.222571 (+0.004232/+0.002836 vs@500; +0.008003/+0.004988 vs source). Precision/Recall were0.3727/0.3439. Mean predicted volume was2,258 with11 empty predictions; six near-zero-Dice nonempty cases totaled8,984 voxels. Case0013586010 was Dice0.3843/106 voxels and case0015575075 Dice0.8718/1,221 voxels. The aggregate gain comes without the previous FP-volume blow-up signal; continue toward@600 and retain per-case monitoring.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 100

The second validation reached Dice/mIoU0.284324/0.218387 (+0.000518/+0.000466 vs@50; +0.000857/+0.000804 vs source). Precision/Recall were0.3669/0.3395. Mean predicted volume was2,257 with13 empty predictions; six near-zero-Dice nonempty cases totaled8,259 voxels. Case0013586010 was Dice0.3614/100 voxels and case0015575075 Dice0.8685/1,234 voxels. Early behavior remains close to source with no expansion signature; continue.

### C2+B2+source-anchor weight0.2 at iteration 600

Dice/mIoU improved to0.295093/0.225168 (+0.003623/+0.002597 vs@550; +0.011627/+0.007585 vs source). Precision/Recall were0.3744/0.3463. Mean predicted volume was2,240 with11 empty predictions; six near-zero-Dice nonempty cases totaled9,052 voxels. Case0013586010 reached Dice0.4000/106 voxels and case0015575075 stayed at Dice0.8717/1,219 voxels. Overall and monitored-case trajectories remain positive without the prior rapid FP expansion; proceed beyond@600.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 150

Dice/mIoU rose to0.286287/0.219909 (+0.001963/+0.001522 vs@100; +0.002820/+0.002326 vs source). Precision/Recall were0.3623/0.3424. Mean predicted volume was2,284 with13 empty predictions; five near-zero-Dice nonempty cases totaled8,188 voxels. Case0013586010 improved to Dice0.3969/108 voxels and case0015575075 remained Dice0.8675/1,239 voxels. The stronger-anchor semantic arm is improving while retaining near-source false-positive volume; continue.

### C2+B2+source-anchor weight0.2 at iteration 650

Dice/mIoU improved to0.299447/0.228562 (+0.004354/+0.003394 vs@600; +0.0160/+0.010979 vs source). Precision/Recall were0.3727/0.3502. Mean predicted volume was2,242 with11 empty predictions; six near-zero-Dice nonempty cases totaled9,259 voxels. Case0013586010 improved to Dice0.4198/113 voxels, while case0015575075 remained Dice0.8708/1,219 voxels. This is a sixth consecutive validation with near-source FP volume and increasing aggregate Dice; continue through the old collapse window.

### C2+B2+source-anchor weight0.2 at iteration 700

Dice/mIoU improved again to0.301296/0.229954 (+0.002849/+0.001392 vs@650; +0.017830/+0.012371 vs source). Precision/Recall were0.3739/0.3505. Mean predicted volume fell to2,210,11 empty predictions; six near-zero-Dice nonempty cases totaled9,368 voxels. Case0013586010 was Dice0.4202/108 voxels and case0015575075 Dice0.8731/1,213 voxels. Stronger anchoring continues to restrain false-positive growth as aggregate quality rises; proceed to@750.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 200

Dice/mIoU were0.286107/0.219837 (−0.000180/−0.000072 vs@150; +0.002641/+0.002254 vs source). Precision/Recall were0.3616/0.3428. Mean predicted volume was2,291 with13 empty predictions; five near-zero-Dice nonempty cases totaled8,210 voxels. Case0013586010 was Dice0.3938/110 voxels and case0015575075 Dice0.8675/1,239 voxels. This is a one-node plateau within a narrow near-source volume range; continue to@250.

### C2+B2+source-anchor weight0.2 at iteration 750

Dice/mIoU dipped modestly to0.300270/0.229038 (−0.001026/−0.000916 vs@700; +0.017? vs source). Precision/Recall were0.3711/0.3488. Mean predicted volume declined to2,197, with10 empty predictions; near-zero-Dice nonempty cases rose from6 to7 and totaled9,650 voxels, a small-volume increase that needs follow-up. Case0013586010 was Dice0.3984/102 voxels and case0015575075 Dice0.8703/1,218 voxels. This single dip is not sustained collapse; continue to@800 and inspect volume trajectory.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 250

Dice/mIoU were0.285965/0.219774 (−0.000142/−0.000063 vs@200; +0.002499/+0.002191 vs source). Precision/Recall were0.3576/0.3434. Mean predicted volume was2,302 with12 empty predictions; six near-zero-Dice nonempty cases totaled8,334 voxels. Case0013586010 was Dice0.3985/112 voxels and case0015575075 Dice0.8675/1,239 voxels. This is a second near-flat node, while prediction volume remains near baseline and monitored cases remain stable; continue to@300.

### C2+B2+source-anchor weight0.2 at iteration 800

Dice/mIoU were0.299977/0.228274 (−0.000293/−0.000764 vs@750; +0.016510/+0.010691 vs source). Precision/Recall were0.3689/0.3466. Mean predicted volume declined to2,177 with10 empty predictions. Seven near-zero-Dice nonempty cases totaled9,899 voxels, a slight rise from@750 despite the lower total volume. Case0013586010 fell to Dice0.3629/88 voxels; case0015575075 was Dice0.8690/1,219 voxels. This remains a small single-node dip without global expansion; continue to@850 and watch the small-lesion case.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 300

Dice/mIoU rebounded to0.287362/0.220605 (+0.001396/+0.000832 vs@250; +0.003895/+0.003022 vs source). Precision/Recall were0.3765/0.3451. Mean predicted volume was2,325 with11 empty predictions; six near-zero-Dice nonempty cases totaled8,500 voxels. Case0013586010 was Dice0.3925/116 voxels and case0015575075 Dice0.8671/1,240 voxels. The prior plateau ended with a new best and stable monitored cases; continue.

### C2+B2+source-anchor weight0.2 at iteration 850

Dice/mIoU declined modestly to0.298785/0.226961 (−0.001192/−0.001312 vs@800; +0.015319/+0.009379 vs source). Precision/Recall were0.3691/0.3442. Mean predicted volume declined again to2,170, but empty predictions fell from10 to9 and near-zero-Dice nonempty cases rose from7 to9, totaling10,305 voxels. Case0013586010 contracted to Dice0.3333/73 voxels; case0015575075 remained Dice0.8686/1,220 voxels. This is a localized false-positive count warning concurrent with shrinking overall volume; assess @900 for persistence before any stop decision.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 350

Dice/mIoU rose to0.288592/0.221382 (+0.001230/+0.000776 vs@300; +0.005126/+0.003799 vs source). Precision/Recall were0.3689/0.3459. Mean predicted volume was2,328 with11 empty predictions; six near-zero-Dice nonempty cases totaled8,633 voxels. Case0013586010 was Dice0.3970/118 voxels and case0015575075 Dice0.8671/1,240 voxels. The controlled C4 arm continues gradual gains without substantial false-positive expansion; proceed.

### C2+B2+source-anchor weight0.2 at iteration 900

Dice/mIoU recovered to0.301395/0.229365 (+0.002610/+0.002404 vs@850; +0.017929/+0.011782 vs source). Precision/Recall were0.3695/0.3458. Mean predicted volume declined further to2,145, with8 empty predictions; near-zero-Dice nonempty cases remained9, totaling10,298 voxels. Case0013586010 remained low at Dice0.3408/74 voxels; case0015575075 was Dice0.8702/1,216 voxels. The aggregate rebound and decreasing volume argue against global foreground expansion; retain attention to increasing near-zero cases and continue to@950.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 400

Dice/mIoU improved to0.289656/0.222001 (+0.001063/+0.000620 vs@350; +0.006189/+0.004418 vs source). Precision/Recall were0.3708/0.3459. Mean predicted volume was2,317 with11 empty predictions; six near-zero-Dice nonempty cases totaled8,729 voxels. Case0013586010 was Dice0.3939/115 voxels and case0015575075 Dice0.8698/1,233 voxels. C4+anchor0.2 has improved at four consecutive validations with monitored false-positive volumes remaining stable; continue.

### C2+B2+source-anchor weight0.2 at iteration 950

The run reached a new best Dice/mIoU0.306607/0.233456 (+0.005212/+0.004091 vs@900; +0.023140/+0.015873 vs source). Precision/Recall were0.3717/0.3526. Mean predicted volume remained low at2,146 with8 empty predictions. Nine near-zero-Dice nonempty cases totaled10,674 voxels, increasing modestly as the mean volume fell. Case0013586010 recovered to Dice0.4033/94 voxels (Precision0.5213, Recall0.3289, HD9560.15); case0015575075 was Dice0.8652/1,231 voxels with HD953.50. The high-quality case's boundary returned close to source and aggregate Dice rose; continue with the localized FP count under observation.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 450

Dice/mIoU dipped to0.288881/0.221249 (−0.000775/−0.000132 vs@400; +0.005414/+0.003666 vs source). Precision/Recall were0.3704/0.3434. Mean predicted volume fell to2,291 with11 empty predictions; six near-zero-Dice nonempty cases totaled8,764 voxels. Case0013586010 was Dice0.3861/110 voxels and case0015575075 Dice0.8721/1,227 voxels. A modest one-node dip without expansion or case collapse; continue to@500.

### C2+B2+source-anchor weight0.2 at iteration 1000

Dice/mIoU reached a new best0.308978/0.234942 (+0.002372/+0.001486 vs@950; +0.025512/+0.017359 vs source). Precision/Recall were0.3712/0.3579. Mean predicted volume rose slightly to2,169, with7 empty predictions. Near-zero-Dice nonempty cases rose to10 totaling11,044 voxels, the clearest localized FP trend so far; however overall volume remains far below the failed anchor0.1 arm's collapse range. Case0013586010 improved to Dice0.4324/110 voxels (Precision0.5091, Recall0.3758); case0015575075 was Dice0.8602/1,251 voxels with HD954.24. Continue past@1000 while auditing whether the near-zero cases represent tiny specks or growing false components.

### Per-case false-positive audit at iterations 0–1000: localized expansion is accumulating

The aggregate trend masks growth in several source near-zero cases. For the six repeatedly false-positive cases (0014578613,0018830835,0021111082,0001547059,0000661245,0032558055), C2 anchor0.2 predicted voxels changed from source/@0 `[3454,1975,1835,59,0,555]` to @500 `[3580,2192,2048,176,220,618]`, @750 `[3618,2204,2107,548,496,676]`, @850 `[3661,2255,2150,808,634,698]`, @950 `[3714,2268,2180,1024,729,732]`, and @1000 `[3792,2316,2191,1164,772,762]`. The sum rose from7,878 to10,997 voxels, with particularly rapid late growth in the 65-voxel-GT case0001547059 and the 33-voxel-GT case0000661245. Mean predicted volume nonetheless declined because other cases contracted, so global volume alone hides the issue.

The C4 semantic-subspace + anchor0.2 arm shows slower but similar creep in these cases: their summed volume was7,878 at source,8,188 at@200,8,500 at@300,8,633 at@350,8,729 at@400, and8,764 at@450. This is materially slower than C2 alone but not zero growth. Extend both arms with this per-case audit; do not describe anchor0.2 as fully preventing false positives. No stop is applied at this node because aggregate quality remains above source and the stronger-anchor C2 run just set a best Dice, but persistent case-level growth will be weighed with further checkpoints.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 500

Dice/mIoU reached another best0.289306/0.221285 (+0.000426/+0.000036 vs@450; +0.005840/+0.003702 vs source). Precision/Recall were0.3713/0.3420. Mean predicted volume was2,259 with11 empty predictions; six near-zero-Dice nonempty cases totaled8,774 voxels. Case0013586010 was Dice0.3840/101 voxels and case0015575075 Dice0.8713/1,220 voxels. The six tracked source-FP cases summed8,774 voxels (+11% from their7,878 source volume), versus C2 anchor-only's10,674 at@950; semantic selection slows but has not eliminated localized creep.

### C2+B2+source-anchor weight0.2 at iteration 1050

Dice/mIoU were0.309985/0.235500 (−0.001622/−0.001486 vs@1000; +0.026518/+0.017917 vs source). Precision/Recall were0.3707/0.3609; mean predicted volume was2,193 with7 empty predictions. Near-zero-Dice nonempty cases fell from10 to9 and their voxel sum to9,130. However, the six tracked source-FP cases grew again to11,396 voxels total (+45% over source), with case0001547059 reaching1,300 voxels and case0000661245 reaching813; their changes are not reflected by the falling total near-zero count because Dice values can cross the threshold and other cases shrink. The small lesion recovered to Dice0.4377/116 voxels; the high-quality case was Dice0.8510/1,273 voxels. Continue to@1100 for another localized-volume confirmation; this is a real, persistent case-level tradeoff despite aggregate improvement.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 550

Dice/mIoU reached a new best0.292862/0.223527 (+0.003555/+0.002242 vs@500; +0.009395/+0.005944 vs source). Precision/Recall were0.3743/0.3444. Mean predicted volume was2,246 with11 empty predictions; six near-zero-Dice nonempty cases totaled8,793 voxels. The six tracked source-FP cases summed8,793, nearly flat vs@500 8,774. Case0013586010 was Dice0.3889/103 voxels and case0015575075 Dice0.8722/1,220 voxels. This is encouraging: a substantial aggregate gain without further tracked FP growth. Continue to@600.

### C2+B2+source-anchor weight0.2 at iteration 1100: aggregate new best, per-case expansion persists

Dice/mIoU reached another best0.311317/0.236188 (+0.001332/+0.000688 vs@1050; +0.027850/+0.018605 vs source). Precision/Recall were0.3681/0.3666; mean predicted volume rose to2,241 and empty predictions fell to6. Near-zero-Dice nonempty cases were10, totaling9,761 voxels. The six tracked source-FP cases rose to11,958 voxels, +581 vs@1050 and +52% over source. Case0013586010 expanded to141 voxels (GT149; Dice0.4414), while high-quality case0015575075 declined to Dice0.8358/1,319 voxels with HD9550.60 and Precision0.7354. The aggregate best masks continuing localized FP growth and a boundary regression in a strong baseline case. Continue one node to@1150 for confirmation; if both signals persist, apply the collapse gate despite the mean Dice gain.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 600

Dice/mIoU reached a new best0.295065/0.225125 (+0.002204/+0.001598 vs@550; +0.011599/+0.007542 vs source). Precision/Recall were0.3751/0.3449. Mean predicted volume was2,217,11 predictions empty; six near-zero-Dice nonempty cases totaled8,823 voxels. The six tracked source-FP cases summed8,823, essentially flat vs@550 8,793, and remain much lower than C2 anchor-only. Case0013586010 was Dice0.3920/101 voxels; case0015575075 Dice0.8707/1,217 voxels. The C4 combination has now held localized FP volume steady through multiple nodes while improving aggregate Dice; continue.

### C2+B2+source-anchor weight0.2 stopped after confirmed sustained collapse at iteration 1150

The confirmation node worsened across all monitored failure indicators. Dice/mIoU fell to0.310194/0.235443 from the @1100 best0.311317/0.236188. Mean predicted volume rose to2,266 and empty predictions fell to4. Eleven near-zero-Dice nonempty cases totaled10,362 voxels. The six tracked source-FP cases expanded further to12,269 voxels (+311 vs@1100; +56% vs source). Case0013586010 abruptly grew from141 predicted voxels at@1100 to415 for149 GT (Dice0.2589, Precision0.1759, Recall0.4899, HD95215.62). Case0015575075 declined to Dice0.8193/1,366 voxels with HD9556.03. Training reached1,150 visits and546 optimizer steps; cumulative update norm1.1330 and source-relative drift0.9589. This meets the sustained-collapse gate despite the high Dice peak at@1100. Stop the arm; preserve best@1100 and latest@1150. C4 semantic-subspace + anchor0.2 continues on GPU0.

### C2+B2+source-anchor weight0.3 initialized

The new independent run reproduced source Dice/mIoU0.283467/0.217583 at@0 and began training from source weights on GPU1. This is a focused dose escalation after the weight-0.2 arm showed persistent growth in source false-positive cases. All other configuration fields are held fixed; continue checkpointed training with per-case FP volume monitoring.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 650

Dice/mIoU reached a new best0.299310/0.228553 (+0.004245/+0.003427 vs@600; +0.015843/+0.010970 vs source). Precision/Recall were0.3735/0.3488. Mean predicted volume was2,219,11 predictions empty; six near-zero-Dice cases totaled9,042 voxels. The six tracked source-FP cases summed9,042 (+219 vs@600), still much lower growth than anchor-only C2. Case0013586010 improved to Dice0.4186/109 voxels; case0015575075 was Dice0.8712/1,218 voxels. The combined arm's aggregate gain remains accompanied by only gradual localized growth; continue.

### C2+B2+source-anchor weight0.3 at iteration 50

The new arm measured Dice/mIoU0.284069/0.218050 (+0.000602/+0.000467 vs source). Precision/Recall were0.3686/0.3375. Mean predicted volume was2,233 with13 empty predictions; six near-zero-Dice nonempty cases totaled8,126 voxels. The six tracked source-FP cases summed7,921, close to source7,878, consistent with the increased anchor's intended early effect. This is an early node; continue.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 700

Dice/mIoU reached a new best0.300841/0.229626 (+0.001532/+0.001073 vs@650; +0.017375/+0.012043 vs source). Precision/Recall were0.3743/0.3493. Mean predicted volume fell to2,190 with11 empty predictions; six near-zero-Dice cases totaled9,193 voxels. The six tracked source-FP cases summed9,193 (+151 vs@650); case0013586010 stayed at Dice0.4190/104 voxels and case0015575075 at Dice0.8714/1,215 voxels. Aggregate gain and stable monitored lesion metrics continue, with slow localized FP creep to monitor.

### C2+B2+source-anchor weight0.3 at iteration 100

Dice/mIoU improved to0.284784/0.218635 (+0.001317/+0.001052 vs source). Precision/Recall were0.3667/0.3401. Mean predicted volume was2,261,13 empty predictions; six near-zero-Dice nonempty cases totaled8,295 voxels. The six tracked source-FP cases summed8,081, only +203 from source, with monitored lesion cases near source. This early controlled node supports the stronger-anchor hypothesis; continue.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 750

Dice/mIoU dipped to0.299130/0.228173 (−0.001711/−0.001453 vs@700; +0.015664/+0.010590 vs source). Precision/Recall were0.3708/0.3469. Mean predicted volume fell to2,174, empty predictions to10; near-zero-Dice nonempty cases rose to7 totaling9,477 voxels. The six tracked source-FP cases summed9,476 (+283 vs@700). Case0013586010 was Dice0.3673/96 voxels and case0015575075 remained Dice0.8707/1,217 voxels. This is one aggregate dip and localized FP increase with declining total volume; continue to@800 before determining whether creep persists.

### C2+B2+source-anchor weight0.3 at iteration 150

Dice/mIoU improved to0.286330/0.219979 (+0.002261/+0.001930 vs@100; +0.002864/+0.002396 vs source). Precision/Recall were0.3614/0.3432. Mean predicted volume was2,297,13 empty predictions; five near-zero-Dice nonempty cases totaled8,281 voxels. The six tracked source-FP cases summed8,281 (+203 vs source, nearly unchanged from@100). Case0013586010 was Dice0.3954/114 voxels and case0015575075 Dice0.8659/1,243 voxels. The anchor0.3 dose arm continues early gains while preserving near-source tracked FP volume.

### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 800

Dice/mIoU were0.298588/0.227191 (−0.000542/−0.000981 vs@750; +0.015122/+0.009608 vs source). Precision/Recall were0.3691/0.3439. Mean predicted volume declined to2,148 with10 empty predictions; seven near-zero-Dice nonempty cases totaled9,671 voxels. The six tracked source-FP cases grew to9,665 (+189 vs@750). Case0013586010 contracted to Dice0.3319/80 voxels; case0015575075 remained Dice0.8690/1,219. Two consecutive mild dips and repeated local FP growth merit another confirmation at@850; no stop yet because global volume is falling and this remains above source.

### C2+B2+source-anchor weight0.3 at iteration 200

Dice/mIoU improved slightly to0.286390/0.220108 (+0.000060/+0.000129 vs@150; +0.002924/+0.002525 vs source). Precision/Recall were0.3578/0.3438. Mean predicted volume was2,307 with12 empty predictions; six near-zero-Dice nonempty cases totaled8,348 voxels. The tracked six-case FP sum was8,348, +470 vs source and above its@150 value8,281; still far below the more rapid anchor0.2 trajectory at the same stage. Case0013586010 was Dice0.3939/115 voxels and case0015575075 Dice0.8675/1,239 voxels. Continue, since the early changes are modest and no localized blow-up is present.


### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 850

Dice/mIoU were 0.298453/0.226797 (−0.000135/−0.000394 vs@800; +0.0150/+0.0092 vs source). Precision/Recall were 0.3694/0.3425. Mean predicted volume was 2,141.4 with 9 empty predictions; eight near-zero-Dice nonempty cases totaled 9,977 voxels. The six tracked source-FP cases summed 9,967 (+302 vs@800, +26.5% vs source). Case0013586010 declined to Dice0.3379/70 predicted voxels; case0015575075 remained Dice0.8698/1,217 voxels. This is a third consecutive small aggregate dip after the @700 peak, with ongoing tracked-case expansion but falling overall predicted volume and one monitored lesion stable. It is a warning, not yet a confirmed collapse; continue to @900 for confirmation and retain the per-case gate. Training reached 850 visits and 402 optimizer steps; cumulative update norm was 0.8055 and source-relative drift 0.6737.


### C2+B2+source-anchor weight0.3 at iteration 250

Dice/mIoU were 0.285984/0.219730 (−0.000406/−0.000378 vs@200; +0.002517/+0.002147 vs source). Precision/Recall were 0.3566/0.3442. Mean predicted volume was 2,320.1 with 12 empty predictions; six near-zero-Dice nonempty cases totaled 8,475 voxels. The six tracked source-FP cases summed 8,475 (+127 vs@200 and +597 vs source), still far below the late C2 anchor0.2 expansion trajectory. Case0013586010 was Dice0.3910/117 voxels and case0015575075 Dice0.8671/1,240 voxels. This is a small one-node decline with no collapse signature. Training reached 250 visits and 115 optimizer steps; cumulative update norm was 0.2377 and source-relative drift 0.1915. Continue to @300.


### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 900

Dice/mIoU rebounded to 0.300694/0.228722 (+0.002241/+0.001925 vs@850; +0.017227/+0.011139 vs source), ending the three-node dip. Precision/Recall were 0.3702/0.3442. Mean predicted volume declined to 2,123.2 with 8 empty predictions; nine near-zero-Dice nonempty cases totaled 10,112 voxels. The six tracked source-FP cases summed 10,096 (+421 vs@850, +28.2% vs source). Case0013586010 stayed at Dice0.3379/70 voxels and case0015575075 was Dice0.8678/1,222 voxels. The aggregate recovery and stable monitored cases do not meet the collapse gate, but the local false-positive trajectory keeps worsening while global volume shrinks. Continue to @950 with per-case review. Training reached 900 visits and 426 optimizer steps; cumulative update norm was 0.8538 and source-relative drift 0.7159.


### C2+B2+source-anchor weight0.3 at iteration 300

Dice/mIoU improved to 0.288270/0.221219 (+0.002285/+0.001489 vs@250; +0.004803/+0.003636 vs source). Precision/Recall were 0.3717/0.3467. Mean predicted volume was 2,342.3 with 11 empty predictions; six near-zero-Dice nonempty cases totaled 8,671 voxels. The tracked six source-FP cases also summed 8,671 (+196 vs@250, +793 vs source), still controlled relative to the late anchor0.2 arm. Case0013586010 improved to Dice0.4000/126 voxels; case0015575075 was Dice0.8667/1,241 voxels. This is an early rebound with stable monitored lesions; continue to @350.


### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 950

Dice/mIoU recovered to 0.304006/0.231198 (+0.003312/+0.002475 vs@900; +0.020539/+0.013615 vs source), exceeding the previous @700 Dice best. Precision/Recall were 0.3716/0.3483. Mean predicted volume declined to 2,108.9 with 8 empty predictions; nine near-zero-Dice nonempty cases totaled 10,410 voxels. The six tracked source-FP cases summed 10,386 (+290 vs@900, +31.8% vs source). Case0013586010 improved to Dice0.3605/84 voxels; case0015575075 was Dice0.8646/1,228 voxels. Aggregate quality rebounded while local source-FP volumes continue a gradual rise. The collapse gate is not met; continue to @1000, prioritizing the six-case trend and small-lesion stability.


### C2+B2+source-anchor weight0.3 at iteration 350

Dice/mIoU rose to 0.289818/0.222207 (+0.001548/+0.000988 vs@300; +0.006351/+0.004624 vs source). Precision/Recall were 0.3695/0.3478. Mean predicted volume was 2,348.2 with 11 empty predictions; six near-zero-Dice nonempty cases totaled 8,849 voxels. The tracked six source-FP cases also summed 8,849 (+178 vs@300, +971 vs source), a gradual early increase. Case0013586010 improved to Dice0.4071/131 voxels; case0015575075 was Dice0.8667/1,241 voxels. No collapse condition is present; continue to @400.


### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 1000

Dice/mIoU increased to 0.305662/0.232238 (+0.001656/+0.001040 vs@950; +0.022195/+0.014655 vs source). Precision/Recall were 0.3711/0.3515. Mean predicted volume remained controlled at 2,126.7 with 8 empty predictions; nine near-zero-Dice nonempty cases totaled 10,799 voxels. The six tracked source-FP cases summed 10,762 (+376 vs@950, +36.6% vs source). Case0013586010 improved to Dice0.3852/95 voxels; case0015575075 was Dice0.8608/1,247 voxels, a gradual decrease from earlier checkpoints. Aggregate quality continues to improve, but tracked FP growth and high-quality-case degradation warrant continued review; no collapse gate yet. Continue to @1050.


### C2+B2+source-anchor weight0.3 at iteration 400

Dice/mIoU were 0.289767/0.221960 (−0.000051/−0.000247 vs@350; +0.006300/+0.004377 vs source). Precision/Recall were 0.3701/0.3467. Mean predicted volume was 2,328.2 with 11 empty predictions; six near-zero-Dice nonempty cases totaled 8,876 voxels. The tracked six source-FP cases also summed 8,876 (+27 vs@350, +998 vs source). Case0013586010 was Dice0.4059/122 voxels and case0015575075 Dice0.8682/1,237 voxels. This is effectively a plateau with stable tracked volumes and monitored lesions; continue to @450.


### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 1050

Dice/mIoU improved again to 0.306948/0.232901 (+0.001286/+0.000662 vs@1000; +0.023481/+0.015318 vs source). Precision/Recall were 0.3708/0.3556. Mean predicted volume was 2,161.9 with 7 empty predictions; ten near-zero-Dice nonempty cases totaled 11,308 voxels. The six tracked source-FP cases summed 11,210 (+448 vs@1000, +42.3% vs source). Case0013586010 was Dice0.3953/104 voxels; case0015575075 declined to Dice0.8515/1,274 voxels. The aggregate trend is still upward and monitored lesions remain present, though this is the steepest five-node growth in tracked FP volume. Continue one node to @1100 while checking whether the strong case and FP expansion regress further.


### C2+B2+source-anchor weight0.3 at iteration 450

Dice/mIoU dipped to 0.287973/0.220538 (−0.001794/−0.001422 vs@400; +0.004506/+0.002955 vs source). Precision/Recall were 0.3697/0.3430. Mean predicted volume declined to 2,291.7 with 11 empty predictions; six near-zero-Dice nonempty cases totaled 8,806 voxels. The tracked six source-FP cases summed 8,806 (−70 vs@400, +928 vs source). Case0013586010 was Dice0.3876/109 voxels and case0015575075 Dice0.8710/1,230 voxels. This is a one-node dip with reduced localized FP volume and stable monitored lesions; continue to @500.


### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 at iteration 1100

Dice/mIoU reached a new best 0.311806/0.236432 (+0.004858/+0.003532 vs@1050; +0.028339/+0.019249 vs source). Precision/Recall were 0.3704/0.3657. Mean predicted volume rose to 2,238.5 with 6 empty predictions; ten near-zero-Dice nonempty cases totaled 9,766 voxels. The six tracked source-FP cases rose to 11,874 (+664 vs@1050, +50.7% vs source). Case0013586010 improved to Dice0.4476/137 voxels, but case0015575075 dropped to Dice0.8328/1,325 voxels and HD95 51.62 (from 0.8515/HD95 4.70 at@1050). This abrupt boundary regression plus continuing false-positive growth triggers a high-priority confirmation; since Dice is at a new best and the small lesion improved, continue only to @1150 before applying the sustained-collapse gate.

### C2+B2+source-anchor weight0.3 at iteration 500

Dice/mIoU were 0.288200/0.220312 (+0.000227/−0.000226 vs@450; +0.004733/+0.002729 vs source). Precision/Recall were 0.3701/0.3414. Mean predicted volume was 2,257.9 with 11 empty predictions; six near-zero-Dice nonempty cases totaled 8,821 voxels. The tracked six source-FP cases also summed 8,821 (+15 vs@450, +943 vs source). Case0013586010 was Dice0.3840/101 voxels and case0015575075 was Dice0.8718/1,221 voxels. This is a one-node near-plateau with controlled tracked volume and stable monitored cases; continue to @550.


### C2+B2+source-anchor weight0.3 at iteration 550

Dice/mIoU improved to 0.292949/0.223643 (+0.004749/+0.003331 vs@500; +0.009482/+0.006060 vs source). Precision/Recall were 0.3736/0.3452. Mean predicted volume declined to 2,260.5 with 11 empty predictions; six near-zero-Dice nonempty cases totaled 8,970 voxels. The tracked six source-FP cases summed 8,970 (+149 vs@500, +1,092 vs source). Case0013586010 was Dice0.3969/108 voxels and case0015575075 Dice0.8714/1,222 voxels. The aggregate gain and stable monitored cases support continued training; localized FP creep remains modest. Continue to @600.


### C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.2 stopped after confirmed collapse at iteration 1150

The @1150 node confirmed the @1100 failure signals. Dice/mIoU reached 0.313034/0.237383 (+0.001228/+0.000951 vs@1100; +0.029567/+0.020200 vs source), but the case-level safety indicators worsened: mean predicted volume rose to 2,277.3, empty predictions fell to4, and tracked six source-FP cases reached12,123 (+249 vs@1100; +53.9% vs source). Near-zero-Dice nonempty cases numbered11 (10,339 voxels). Tiny-lesion case0013586010 expanded from137 to237 predicted voxels (GT149), reducing Dice from0.4476 to0.3679 and raising HD95 to207.87. High-quality case0015575075 deteriorated from Dice0.8328/HD95 51.62 at@1100 to Dice0.8134/HD95 56.32. These sustained local expansions and boundary regressions meet the collapse gate despite the aggregate Dice peak. Stop the arm. Preserve best checkpoint `best_iteration_001150_dice_0.313034.pt` and latest checkpoint `latest.pt`; training reached1,150 visits/540 optimizer steps, cumulative update norm1.1207, source-relative drift0.9488.


### Next experiment queued: C4 semantic-subspace + ROI-masked B2 + source-anchor weight0.3

C4 anchor0.2 stopped at@1150 after localized FP expansion and boundary regression despite a Dice peak. C2 anchor0.3 remains comparatively stable through@550 with tracked six-case FP volume only 1,092 voxels above source. The next independent transfer tests whether anchor0.3's evidence-based restraint combines with C4's aggregate quality improvements. Only anchor weight changes from C4 anchor0.2; initialization is again the frozen VoxTell source checkpoint, with the same fixed caches, semantic subspace, ROI-masked B2, LR and evaluation protocol. Launch on the free physical GPU0, and monitor the six tracked false-positive cases plus the same tiny/high-quality lesions.


### C2+B2+source-anchor weight0.3 at iteration 600

Dice/mIoU rose to 0.295747/0.225641 (+0.002799/+0.001998 vs@550; +0.012280/+0.008058 vs source). Precision/Recall were 0.3749/0.3468. Mean predicted volume declined to 2,239.4 with 11 empty predictions; six near-zero-Dice nonempty cases totaled 9,034 voxels. The tracked six source-FP cases also summed 9,034 (+64 vs@550, +1,156 vs source). Case0013586010 improved to Dice0.4063/107 voxels; case0015575075 remained strong at Dice0.8717/1,219 voxels. Continued early aggregate improvement with only gradual local FP creep; continue to @650.

### C4 semantic-subspace + source-anchor weight0.3: independent initialization

Started a new source-initialized C4 transfer on physical GPU0 after C4 anchor0.2 met its sustained collapse gate at@1150. Startup validation reproduced the shared source baseline Dice/mIoU0.283467/0.217583 (Precision/Recall0.3694/0.3364), confirming independent initialization. Training is in progress with the sole planned mechanism change from C4 anchor0.2 being source-anchor weight0.3, motivated by C2 weight0.3's controlled early FP trajectory.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 50

The independent run improved slightly over the source baseline: Dice/mIoU0.283803/0.217923 (Δ+0.000336/+0.000340). Precision/Recall were0.3686/0.3373, mean predicted volume2,232.1 with13 empty predictions. Six near-zero-Dice cases totaled8,121 voxels; the six tracked source-FP cases summed7,917, close to source7,878. Case0013586010 was Dice0.3682/90 voxels and case0015575075 Dice0.8689/1,233 voxels. This early checkpoint is stable and near source; continue.


### C2+B2+source-anchor weight0.3 at iteration 650

Dice/mIoU reached a new best0.300534/0.229303 (+0.004787/+0.003663 vs@600; +0.017068/+0.011721 vs source). Precision/Recall were0.3738/0.3515. Mean predicted volume was2,245.7 with11 empty predictions; six near-zero-Dice cases totaled9,237 voxels. The six tracked source-FP cases also summed9,237 (+203 vs@600, +1,359 vs source). Case0013586010 improved to Dice0.4403/119 voxels; case0015575075 remained Dice0.8696/1,222 voxels. This is a substantive aggregate gain with mild monotonic local FP creep; continue and monitor.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 100

Dice/mIoU increased to0.284362/0.218414 (+0.000895/+0.000832 vs source). Precision/Recall were0.3669/0.3395, mean predicted volume2,256.5 with13 empty cases. Six near-zero-Dice nonempty cases totaled8,265 voxels; tracked six source-FP cases summed8,051 (+173 vs source). Case0013586010 was Dice0.3614/100 voxels; case0015575075 Dice0.8685/1,234 voxels. This is a small early improvement with controlled false-positive volume, consistent with the transfer hypothesis so far. Continue.


### C2+B2+source-anchor weight0.3 at iteration 700

Dice/mIoU reached another best0.302024/0.230384 (+0.001489/+0.001080 vs@650; +0.018557/+0.012801 vs source). Precision/Recall were0.3746/0.3516. Mean predicted volume declined to2,214.7 with11 empty predictions; six near-zero-Dice nonempty cases totaled9,366 voxels. The six tracked source-FP cases also summed9,366 (+129 vs@650, +1,488 vs source). Case0013586010 was Dice0.4368/112 voxels and case0015575075 Dice0.8704/1,220 voxels. The stronger anchor has sustained aggregate improvement through@700 while keeping the FP trajectory gradual; continue.


### C2+B2+source-anchor weight0.3 at iteration 750

Dice/mIoU improved to0.301365/0.229808 (+0.000830/+0.000505 vs@700; +0.017898/+0.012226 vs source). Precision/Recall were0.3730/0.3500. Mean predicted volume fell to2,199 with10 empty predictions; seven near-zero-Dice nonempty cases totaled9,663 voxels. The tracked six source-FP cases summed9,662 (+296 vs@700, +1,784 vs source). Case0013586010 was Dice0.4202/108 voxels; case0015575075 Dice0.8696/1,222 voxels. Aggregate improvement is sustained, while localized FP creep is now accelerating; continue to@800 and compare with C4 transfer.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 200

Dice/mIoU improved to0.286232/0.219958 (+0.002766/+0.002375 vs source). Precision/Recall were0.3584/0.3431. Mean predicted volume2,293.7, 12 empty predictions; six near-zero-Dice nonempty cases summed8,233 voxels. Tracked six source-FP cases summed8,233 (+355 vs source). Case0013586010 was Dice0.3969/113 voxels; case0015575075 Dice0.8675/1,239 voxels. The increase is modest but consistent with early lesion improvement and remains a much smaller FP shift than C4 anchor0.2 at comparable visits. Continue.


### C2+B2+source-anchor weight0.3 at iteration 800

Dice/mIoU were0.301333/0.229205 (−0.000032/−0.000603 vs@750; +0.017866/+0.011623 vs source), a near-plateau. Precision/Recall were0.3704/0.3483. Mean predicted volume declined to2,180.4 with10 empty predictions; seven near-zero-Dice cases totaled9,923 voxels. Tracked six source-FP cases summed9,917 (+255 vs@750, +2,039 vs source). Case0013586010 was Dice0.3868/94 voxels; case0015575075 remained Dice0.8679/1,224 voxels. The localized drift continues while global volume falls; no clear collapse yet. Continue to@850 and review whether the small-lesion contraction repeats.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 250

Dice/mIoU were0.286076/0.219861 (+0.002609/+0.002279 vs source). Precision/Recall were0.3575/0.3437. Mean predicted volume2,304.95 with12 empty cases; six near-zero-Dice nonempty cases totaled8,357 voxels. The tracked six source-FP cases also summed8,357 (+479 vs source), essentially matching the anchor0.2 C4 trajectory at the same visit. Case0013586010 was Dice0.3939/115 voxels; case0015575075 Dice0.8675/1,239 voxels. This transfer has not yet shown early FP suppression over C4 anchor0.2, though monitored cases remain stable. Continue to assess whether the stronger anchor diverges at later visits.

### C2+B2+source-anchor weight0.3 at iteration 850

Dice/mIoU dipped to0.299554/0.227662 (−0.001779/−0.001543 vs@800; +0.016087/+0.010080 vs source). Precision/Recall were0.3671/0.3457. Mean predicted volume declined to2,181.2 with9 empty predictions; eight near-zero-Dice cases totaled10,264 voxels. The tracked six source-FP cases summed10,253 (+336 vs@800, +2,375 vs source). Case0013586010 fell to Dice0.3276/83 voxels; case0015575075 was Dice0.8674/1,223 voxels. This is a warning node with a small-lesion contraction, but overall volume is down and the high-quality case stable; continue to@900 for confirmation.


### C2+B2+source-anchor weight0.3 at iteration 900

Dice/mIoU set a new best0.302517/0.230337 (+0.0030/+0.0027 vs@850; +0.019050/+0.012755 vs source). Precision/Recall were0.3690/0.3479. Mean predicted volume declined to2,158.3 with8 empty predictions; nine near-zero-Dice nonempty cases totaled10,332 voxels. The tracked six source-FP cases summed10,315 (+62 vs@850, +2,437 vs source). Case0013586010 declined to Dice0.3478/81 voxels, while case0015575075 remained Dice0.8678/1,222 voxels. Aggregate gains persist but the small lesion continues losing coverage; this is not the FP expansion stop condition. Continue to@950 and track both opposing local trends.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 300

Dice/mIoU improved to0.288598/0.221450 (+0.005132/+0.003868 vs source). Precision/Recall were0.3738/0.3464; mean predicted volume2,331.1 with11 empty predictions. Six near-zero-Dice cases totaled8,545 voxels, matching the six tracked source-FP cases (+667 vs source). Case0013586010 was Dice0.4089/120 voxels; case0015575075 Dice0.8671/1,240. This is continued early gain with a controlled but persistent FP increase. At matched visits, C4 anchor0.3 has not yet suppressed the trajectory relative to anchor0.2 (8545 vs8500 at@300). Continue to@350 before evaluating the transfer.


### C2+B2+source-anchor weight0.3 at iteration 950

Dice/mIoU recovered to0.308580/0.234914 (+0.006063/+0.004576 vs@900; +0.025113/+0.017331 vs source), a new best. Precision/Recall were0.3729/0.3559. Mean predicted volume remained2,165.4 with8 empty cases; nine near-zero-Dice cases totaled10,747 voxels. Tracked six source-FP cases summed10,720 (+405 vs@900, +2,842 vs source). Case0013586010 recovered to Dice0.4190/104 voxels; case0015575075 was Dice0.8622/1,241 voxels with slight boundary worsening. The prior small-lesion decline reversed; continue to@1000 while tracking FP growth.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 350

Dice/mIoU improved to0.289963/0.222283 (+0.006497/+0.004700 vs source). Precision/Recall were0.3713/0.3474; mean predicted volume2,335.0 with11 empty cases. Six near-zero-Dice nonempty cases totaled8,689 voxels; tracked six source-FP cases also summed8,689 (+144 vs@300, +811 vs source). Case0013586010 was Dice0.4044/123 voxels; case0015575075 Dice0.8675/1,239 voxels. The trajectory remains near the C4 anchor0.2 control at matched visits (8,689 vs8,633 at@350). Continue while seeking a later divergence and preserving the lesion/FP gate.


### C2+B2+source-anchor weight0.3 at iteration 1000

Dice/mIoU reached a new best0.310727/0.236365 (+0.002148/+0.001451 vs@950; +0.027261/+0.018782 vs source). Precision/Recall were0.3724/0.3605. Mean predicted volume was2,184 with7 empty predictions; ten near-zero-Dice nonempty cases totaled11,139 voxels. The tracked six source-FP cases summed11,091 (+371 vs@950, +3,213 vs source). Case0013586010 recovered to Dice0.4545/115 voxels; case0015575075 was Dice0.8580/1,259 voxels with mild boundary degradation. The higher anchor retains strong aggregate gains and continued small-lesion recovery, but localized FP creep is now substantial. Continue one node to@1050 to assess whether these opposing trends persist.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 400

Dice/mIoU were0.289907/0.222180 (−0.000056/−0.000103 vs@350; +0.006441/+0.004598 vs source). Precision/Recall were0.3709/0.3464. Mean predicted volume2,317.8, 11 empty cases; six near-zero-Dice nonempty cases totaled8,732 voxels, equal to the tracked six source-FP cases (+43 vs@350, +854 vs source). Case0013586010 remained Dice0.4089/120 voxels; case0015575075 was Dice0.8690/1,235 voxels. A one-node plateau with almost no local FP growth; no stop condition. Continue.


### C2+B2+source-anchor weight0.3 at iteration 1050

Dice/mIoU were0.311013/0.236265 (−0.000286/−0.000100 vs@1000; +0.027547/+0.018683 vs source), effectively a plateau. Precision/Recall were0.3720/0.3624. Mean predicted volume2,202.6 with7 empty predictions; nine near-zero-Dice cases totaled9,178 voxels. The tracked six source-FP cases rose to11,445 (+354 vs@1000, +45.3% vs source). Small lesion0013586010 improved slightly to Dice0.4593/121 voxels, but high-quality case0015575075 declined for a third node to Dice0.8494/1,282 voxels and HD95 4.95. This is a mixed warning (strong-case boundary regression plus localized FP growth) without tiny-lesion expansion; continue one confirmation to@1100 before deciding on a stop gate.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 450

Dice/mIoU dipped to0.288914/0.221249 (−0.000993/−0.000931 vs@400; +0.005447/+0.003666 vs source). Precision/Recall were0.3700/0.3437. Mean predicted volume fell to2,290.9 with11 empty cases; six near-zero-Dice cases totaled8,741 voxels, only+9 vs@400. Case0013586010 was Dice0.3969/113 voxels; case0015575075 improved to Dice0.8710/1,230 voxels. This is a modest dip, essentially flat tracked FP volume and a recovered strong case; no stop gate. Continue to@500.


### C2+B2+source-anchor weight0.3 stopped after confirmed collapse at iteration 1100

The @1100 confirmation met the same localized failure gate despite new aggregate best Dice/mIoU0.312064/0.236695 (+0.001051/+0.000429 vs@1050; +0.028598/+0.019112 vs source). Precision/Recall were0.3679/0.3681. Mean predicted volume rose to2,248.8 and empty predictions fell to6; ten near-zero-Dice cases totaled9,791 voxels. The six tracked source-FP cases surged to11,990 (+545 in one node; +52.2% vs source). Tiny-lesion case0013586010 expanded from121 to148 predicted voxels (GT149; Dice0.4512), and high-quality case0015575075 collapsed from Dice0.8494/HD95 4.95 at@1050 to Dice0.8315/HD95 51.77 at@1100. These repeated local FP expansion, decreasing empty count, and abrupt boundary regression confirm collapse; stop the arm despite its aggregate peak. Preserve `best_iteration_001100_dice_0.312064.pt` and `latest.pt`. Training reached1,100 visits/523 optimizer steps, cumulative update norm1.0620 and source-relative drift0.8922.


### B3 supervision-target fusion implemented and queued

The C2 anchor0.3 arm was stopped at@1100 after the strong reference case boundary collapsed and tracked source-FP volume exceeded source by52.2%; C4 anchor0.3 remains active but is still near the earlier C4 anchor0.2 trajectory by@450. The next experiment addresses target reliability directly rather than increasing anchor weights further. A new optional B3 path now fuses three local targets: frozen-source affinity random-walk output, mean aligned current-model augmented views, and Dynamic-hard image-prompt consensus. Per-voxel reliability is based on source confidence (source background downweighted; fully suppressed for originally empty cases), Dynamic-hard confidence, and current-view confidence/agreement. Targets are confidence-weighted; weighted disagreement continuously lowers the fused confidence. The fused target/confidence drives local consistency, Dynamic-hard BCE, and the existing source-anchor term. This asymmetry explicitly avoids treating stable source-empty/background predictions as definitive evidence against missed small lesions. Config is `configs/C4_B3_target_consensus_fusion_anchor_w0p3_lr5e-6.yaml`; only the B3 fusion switch/weights and output/cache paths differ from the active C4 anchor0.3 setup. Trainer syntax compiled successfully; no tests were run. Queue this independent source-initialized arm on the newly freed GPU1.


### C4 semantic-subspace + source-anchor weight0.3 at iteration 500

Dice/mIoU were0.289619/0.221459 (−0.000294/+0.000210 vs@450; +0.006152/+0.003876 vs source). Precision/Recall were0.3720/0.3423. Mean predicted volume2,257.3 with11 empty cases; six near-zero-Dice nonempty cases totaled8,760 voxels, only+19 vs@450. Case0013586010 was Dice0.3840/101 voxels and case0015575075 Dice0.8723/1,222 voxels. This remains a controlled plateau; compared to anchor0.2 at matched@500, aggregate and FP volumes are closely similar, so weight0.3 has not yet established a benefit. Continue to@550 for a later-stage comparison.

### C4+B3 target-fusion arm launched on GPU1

The new B3 experiment reproduced source initialization at@0 (Dice/mIoU0.283467/0.217583; Precision/Recall0.3694/0.3364). It uses the same C4 semantic-subspace, ROI-masked B2, anchor0.3 and fixed source cache as C4 anchor0.3, with the optional continuous target-fusion mechanism enabled. Fusion diagnostics (source/consensus/current reliability, fused confidence, agreement) are recorded per patch for later review. Startup has entered validation; no training metrics yet.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 550

Dice/mIoU reached 0.292691/0.223444 (+0.003072/+0.001985 vs @500; +0.009224/+0.005862 vs source). Precision/Recall were 0.3740/0.3445. Mean predicted volume was 2,246.2 with 11 empty predictions. The six zero-Dice nonempty cases totaled 8,790 voxels (+30 vs @500), indicating a near-flat localized FP node. Case 0013586010 was Dice 0.3874/104 predicted voxels; case 0015575075 was Dice 0.8718/1,221 voxels. The small lesion recovered slightly in volume/Dice versus @500, while the strong case remained stable. This is a modest aggregate gain and no sustained collapse signal; continue to @600. At this checkpoint the run has 257 optimizer steps, cumulative update norm 0.5142 and source-relative drift 0.4217.

### C4+B3 target-consensus fusion at iteration 50

The B3 arm slightly exceeded its own source-initialized result: Dice/mIoU 0.284297/0.218242 (+0.000831/+0.000659). Precision/Recall were 0.3683/0.3381; mean predicted volume was 2,239 with 13 empty cases. The six zero-Dice nonempty cases totaled 8,159 voxels. Tiny-lesion case 0013586010 remained near baseline at Dice 0.3667/91 voxels; strong case 0015575075 was Dice 0.8689/1,233 voxels. At 50 visits the aggregate and per-case profile are close to source, with no evidence yet that fusion improves over the matched C4 control.

Fusion diagnostics show mean reliability 0.2164 for source, 0.9996 for Dynamic-hard consensus, and 0.9993 for current augmented views; mean inter-target agreement was 0.9995 and fused confidence 0.5716. Thus the early fused target is numerically dominated by the current/Dynamic-hard targets, with source contributing less. The local low-strategy weight remains very sparse (mean 7.6e-5; support fraction 0.00045), so the target fusion currently acts through a restricted portion of the image. This is only an early mechanism check, not grounds to stop; continue to later nodes and compare target diagnostics/quality trajectories.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 600

Dice/mIoU increased to 0.294893/0.224996 (+0.002202/+0.001552 vs @550; +0.011426/+0.007414 vs source), a new aggregate best. Precision/Recall were 0.3750/0.3449. Mean predicted volume declined to 2,214.6 with 11 empty cases. The six zero-Dice nonempty cases totaled 8,813 voxels (+53 vs @550), a small increase while global volume fell. Case 0013586010 improved to Dice 0.3920/101 voxels; case 0015575075 remained stable at Dice 0.8717/1,219 voxels (HD95 3.13). This is gradual aggregate progress with stable monitored cases and no multi-node collapse signal; continue. Training has completed 600 visits; parameter drift remains finite (cumulative update norm 0.5656, source-relative 0.4677).

### B3 @100 implementation audit and corrected restart

The original B3 run reached @100 with Dice/mIoU 0.285791/0.219458, Precision/Recall 0.3624/0.3416, mean predicted volume 2,273.5, 13 empty predictions, and five zero-Dice nonempty cases totaling 8,145 voxels. Case 0013586010 was Dice 0.3922/106 voxels; case 0015575075 was Dice 0.8666/1,239 voxels. However, its configured source-anchor did not execute: fused confidence averaged 0.5695 while the anchor threshold was 0.9, and both `source_anchor_loss` and support fraction were exactly zero at @50 and @100. This is a configuration/implementation validity failure, not evidence against B3 or a quality-collapse stop. The run was stopped at @100 after preserving its latest/best checkpoint.

The trainer now snapshots the original Dynamic-hard target and confidence before the B3 fusion and uses that separate signal for the source-anchor loss; the fused target/confidence continues to control B3 local consistency and consensus supervision. An independent corrected source-initialized arm, `C4_B3_target_consensus_fusion_anchor_preserved_w0p3_lr5e-6`, has been launched on GPU1. The original invalid run and its outputs remain preserved for audit. This correction keeps the intended anchor weight active without raising its threshold or changing fusion reliability weights.

The corrected B3 arm reproduced the independent source baseline exactly at @0 (Dice/mIoU 0.283467/0.217583), confirming that the code correction did not alter inference or initialization. It is now training from this source state on GPU1.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 650

Dice/mIoU reached 0.299245/0.228512 (+0.004353/+0.003516 vs @600; +0.015779/+0.010930 vs source), a new best. Precision/Recall were 0.3734/0.3489; mean predicted volume was 2,218.7 with 11 empty predictions. The six zero-Dice nonempty cases totaled 9,031 voxels (+218 vs @600). Tiny-lesion case 0013586010 improved to Dice 0.4186/109 voxels; high-quality case 0015575075 held at Dice 0.8708/1,219 voxels (HD95 3.13). Aggregate gains are continuing and local FP growth is a single modest node; continue to @700. The run has 305 optimizer steps, cumulative update norm 0.6175 and source-relative drift 0.5134.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 700

Dice/mIoU reached 0.301203/0.229837 (+0.001957/+0.001325 vs @650; +0.017736/+0.012254 vs source). Precision/Recall were 0.3753/0.3498. Mean predicted volume decreased again to 2,192.5 with 11 empty cases. Six zero-Dice nonempty cases totaled 9,202 voxels (+171 vs @650). Case 0013586010 held at Dice 0.4202/108 voxels; case 0015575075 held at Dice 0.8720/1,216 voxels (HD95 3.13). This is a sixth increasing aggregate node from @400 onward while global predicted volume remains controlled; localized false positives are slowly accumulating, so continue with the established multi-node collapse gate. The checkpoint has 328 optimizer steps, cumulative update norm 0.6581 and source-relative drift 0.5480.

### Corrected C4+B3 at iteration 50

The corrected arm measured Dice/mIoU 0.284280/0.218235 (+0.000813/+0.000652 vs its exact @0 baseline), Precision/Recall 0.3682/0.3381, mean predicted volume 2,239.5 and 13 empty predictions. Six zero-Dice nonempty cases totaled 8,163 voxels. Case 0013586010 was Dice 0.3651/92 voxels; case 0015575075 was Dice 0.8689/1,233 voxels. Crucially, the preserved Dynamic-hard anchor is now active (mean support fraction 0.8656; source-anchor loss 0.9237) while fused confidence remains 0.5716; this validates the fix. The first node is close to the source and the unanchored/invalid B3 node, so continue to assess whether the mechanism changes later trajectory.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 750

Dice/mIoU were 0.300456/0.229051 (−0.000747/−0.000785 vs @700; still +0.0170/+0.01147 vs source). Precision/Recall were 0.3734/0.3484; mean predicted volume fell to 2,173.9, while empty predictions decreased from 11 to 10. Seven zero-Dice nonempty cases totaled 9,463 voxels (+261 vs @700); one newly nonempty case contributed just one voxel, while the other six added 260. Case 0013586010 dipped to Dice 0.3904/102 voxels; case 0015575075 was 0.8699/1,219 voxels (HD95 3.13). This is one mixed node with falling global volume and modest local FP growth, not a sustained collapse; continue to @800. At this node the run has 353 optimizer steps and source-relative drift 0.5828.

### Corrected C4+B3 at iteration 100

Dice/mIoU improved to 0.285820/0.219482 (+0.002353/+0.001899 vs @0; +0.001540/+0.001247 vs @50). Precision/Recall were 0.3624/0.3417; mean predicted volume was 2,274.5 with 13 empty cases. Five zero-Dice nonempty cases totaled 8,149 voxels. The anchor remained active (support fraction 0.8404, loss 0.9546); fusion means remained source reliability 0.2101, consensus 0.9997, current-view reliability 0.9992, fused confidence 0.5695, agreement 0.9994. Tiny-lesion case 0013586010 was Dice 0.3922/106 voxels; case 0015575075 was Dice 0.8667/1,241 voxels. Early performance remains close to source with no collapse; continue.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 800

Dice/mIoU were 0.299468/0.227789 (−0.000988/−0.001263 vs @750; +0.016001/+0.010206 vs source). Precision/Recall were 0.3709/0.3452 and mean predicted volume fell to 2,147.4 with 10 empty cases. Seven zero-Dice nonempty cases totaled 9,655 voxels (+192 vs @750; one remains a tiny 5-voxel prediction). Case 0013586010 declined to Dice 0.3559/87 voxels; case 0015575075 remained near Dice 0.8698/1,217 voxels (HD95 3.13). This is a second modest aggregate dip with a localized small-lesion contraction; overall predicted volume continues to fall, and the strong reference case remains stable. Continue one confirmation to @850 while reviewing the per-case trajectory; this does not yet meet the sustained collapse gate. Current optimizer steps are 378 and source-relative parameter drift is 0.6330.

### Corrected C4+B3 at iteration 150

Dice/mIoU rose to 0.288755/0.221679 (+0.005288/+0.004097 vs @0; +0.002935/+0.002197 vs @100). Precision/Recall were 0.3605/0.3466; mean predicted volume 2,321.5 with 12 empty cases. Six zero-Dice nonempty cases totaled 8,414 voxels. Case 0013586010 improved to Dice 0.4291/126 voxels, while 0015575075 was Dice 0.8651/1,252 voxels (HD95 3.50). The separate source-anchor remains active (support fraction 0.8485; loss 0.9087). Fusion reliabilities remain heavily weighted toward consensus/current views (source 0.2121, consensus 0.9997, current 0.9992; agreement 0.9994, fused confidence 0.5701). This early increase is accompanied by some local lesion-volume expansion but no broader collapse; continue.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 850

Dice/mIoU were 0.299303/0.227439 (−0.000164/−0.000349 vs @800; +0.015837/+0.009857 vs source). Precision/Recall were 0.3694/0.3441; mean predicted volume was 2,150.2 with 9 empty cases. Eight zero-Dice nonempty cases totaled 9,990 voxels (+335 vs @800; two newly nonempty cases contribute 10 voxels). The six original tracked cases continue growing moderately. Tiny-lesion case 0013586010 declined again to Dice 0.3378/76 voxels, while high-quality case 0015575075 remained stable at Dice 0.8682/1,221 voxels (HD95 3.50). This is the third consecutive aggregate decline from the @700 local peak, with controlled overall volume and a progressive tiny-lesion contraction rather than foreground expansion. The aggregate lift over source remains +0.0158; continue one review node to @900, while treating the small-lesion trajectory as a warning and not claiming robust improvement.

### Corrected C4+B3 at iteration 200

Dice/mIoU reached 0.290030/0.222768 (+0.006563/+0.005186 vs @0; +0.001275/+0.001089 vs @150). Precision/Recall were 0.3825/0.3497, mean predicted volume 2,357.2, and 11 empty predictions. Six zero-Dice nonempty cases totaled 8,605 voxels (+191 vs @150). Tiny-lesion case 0013586010 was Dice 0.4247/143 voxels (near its 149-voxel GT); case 0015575075 was Dice 0.8636/1,256 voxels. The source-anchor remains active (support 0.8300; loss 0.8177), while fused confidence stays 0.5686 and source reliability 0.2075. The aggregate/precision gains are encouraging at this early node, but the local FP sum and global prediction volume both increased; continue to @250 and monitor whether that becomes persistent.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 900

Dice/mIoU recovered to a new best 0.301740/0.229657 (+0.002437/+0.002218 vs @850; +0.018273/+0.012074 vs source). Precision/Recall were 0.3707/0.3459. Mean predicted volume continued downward to 2,128.8; empty predictions fell to 8. Nine zero-Dice nonempty cases totaled 10,101 voxels (+111 vs @850), including two new 1-voxel predictions. Tiny-lesion case 0013586010 remained Dice 0.3514/73 voxels; high-quality case 0015575075 remained Dice 0.8674/1,223 voxels (HD95 3.50). The aggregate rebound shows the prior downturn was not sustained. Localized source-FP accumulation and tiny-lesion contraction remain concerns, but there is no overall foreground-volume expansion; continue to @1,000.

### Corrected C4+B3 at iteration 250

Dice/mIoU reached 0.292575/0.224373 (+0.002546/+0.001605 vs @200; +0.009109/+0.006791 vs source), a new best. Precision/Recall were 0.3702/0.3544; mean predicted volume rose to 2,406.6 with 11 empty cases. The six zero-Dice nonempty cases totaled 8,928 voxels (+323 vs @200). Tiny-lesion case 0013586010 expanded to 166 predicted voxels (GT 149; Dice 0.4254), while high-quality case 0015575075 was Dice 0.8617/1,261 voxels. Source-anchor remained active (support 0.8358; loss 0.8993). This is one node of local/global foreground expansion accompanying an aggregate gain; continue to @300 to see whether expansion persists. Fusion reliability remains source-light (0.209) versus consensus/current near 1.0 each.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 950

Dice/mIoU rebounded to 0.305916/0.232685 (+0.004176/+0.003028 vs @900), the new best; Precision/Recall were 0.3738/0.3506. Mean predicted volume fell again to 2,117.1 with 8 empty predictions. Nine zero-Dice nonempty cases totaled 10,413 voxels (+312 vs @900). Tiny-lesion case 0013586010 recovered to Dice 0.3797/88 voxels; case 0015575075 was Dice 0.8631/1,234 voxels (HD95 3.50). The validation rebound and declining global volume do not indicate sustained collapse, though six source-FP cases keep expanding gradually. Continue to @1,000. Optimizer steps are 447; source-relative parameter drift is 0.7622.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 1,000

Dice/mIoU reached 0.307304/0.233485 (+0.001389/+0.000800 vs @950; +0.023838/+0.015903 vs source), a new best. Precision/Recall were 0.3725/0.3539. Mean predicted volume remained controlled at 2,132.4 with 8 empty predictions; nine zero-Dice nonempty cases totaled 10,804 voxels (+391 vs @950). Tiny-lesion case 0013586010 recovered to Dice 0.4143/102 voxels, and case 0015575075 remained Dice 0.8602/1,251 voxels (HD95 3.50). Aggregate quality continues to improve despite gradual accumulation of localized false positives; the small lesion recovered, and there is no sustained global expansion. Continue to @1,100. Training has 470 optimizer steps; source-relative drift is 0.8031.

### Corrected C4+B3 at iteration 300

Dice/mIoU rose to 0.299431/0.228443 (+0.006855/+0.005675 vs @250; +0.015964/+0.010860 vs source). Precision/Recall were 0.3720/0.3617; mean predicted volume increased to 2,470.3 with 11 empty cases. Six zero-Dice nonempty cases totaled 9,392 voxels (+464 vs @250). Tiny-lesion case 0013586010 grew to 182 predicted voxels (GT149; Dice0.4290), the third successive expansion node, while case0015575075 remained Dice0.8595/1,269 voxels. The global Dice/precision improved and source-anchor remains active (support0.8538; loss1.0239), so this is a warning rather than a collapse stop; continue to @350 to test whether the localized expansion persists. Fusion confidence/agreement remain around0.571/0.999.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 1,050

Dice/mIoU improved to 0.308591/0.234115 (+0.001287/+0.000630 vs @1,000), a new best. Precision/Recall were 0.3716/0.3579; mean predicted volume rose modestly to 2,168.0 with 7 empty cases. Ten zero-Dice nonempty cases totaled 11,310 voxels (+506 vs @1,000). Tiny-lesion case 0013586010 recovered to Dice 0.4186/109 voxels; case 0015575075 declined to Dice 0.8496/1,279 voxels (HD95 4.95). Global metrics continue to improve and the tiny lesion recovered, but near-zero false-positive volume is accumulating and the strong case has a second boundary warning. This mixed node does not yet confirm collapse; continue one checkpoint to @1,100 to judge persistence. Training has 494 optimizer steps and source-relative drift 0.8419.

### Corrected C4+B3 at iteration 350

Dice/mIoU rose to 0.306124/0.232929 (+0.006693/+0.004487 vs @300; +0.022657/+0.015347 vs source), a new best. Precision/Recall were 0.3731/0.3694; mean predicted volume rose to 2,535.2. Six zero-Dice nonempty cases totaled 9,923 voxels (+531 vs @300). Tiny-lesion case 0013586010 expanded again to 199 voxels (GT149; Dice0.4368); the strong case 0015575075 was Dice0.8545/1,287 voxels. Source-anchor remained active (support0.8546; loss1.0134). This confirms a persistent local foreground expansion pattern over @200–350, although mean Dice and precision continue improving and the small lesion overlap remains high. Treat as an emerging warning, not yet broad collapse; continue to @400 for confirmation while checking whether precision and strong-case quality deteriorate.

### C4 semantic-subspace + source-anchor weight0.3 at iteration 1,100

Dice/mIoU reached a new best 0.311763/0.236391 (+0.003172/+0.002277 vs @1,050; +0.028297/+0.018809 vs source). Precision/Recall were 0.3697/0.3659. Mean predicted volume increased to 2,235.6; empty predictions fell to 6. Ten zero-Dice nonempty cases totaled 9,724 voxels (down 1,586 vs @1,050). Tiny-lesion case 0013586010 improved to Dice0.4460/138 voxels. However, high-quality case 0015575075 abruptly declined to Dice0.8305 with HD95 52.77 (from Dice0.8496/HD95 4.95 at @1,050); its predicted volume rose to1,334. This is a severe per-case boundary warning despite the aggregate best and lower tracked zero-Dice volume. Continue one confirmation at @1,150 before applying a stop gate. Training reached517 optimizer steps and source-relative drift0.8907.

### Corrected C4+B3 at iteration 400

Dice/mIoU rose to 0.309119/0.234907 (+0.002995/+0.001978 vs @350; +0.025652/+0.017325 vs source), a new best. Precision/Recall were 0.3723/0.3723; mean predicted volume was 2,558.8 with 11 empty cases. Six zero-Dice nonempty cases totaled 10,280 voxels (+357 vs @350). Tiny-lesion case 0013586010 remained expanded at 200 voxels (GT149; Dice0.4413), while the strong case 0015575075 held at Dice0.8501/1,299 voxels (HD95 4.43). Source-anchor remains active (support0.8666; loss0.9546); source reliability is0.2167 while consensus/current remain about1.0. Global quality and precision are still improving, with persistent but gradual local foreground growth; continue to @450 and watch the tiny-lesion and strong-case trends.

### C4 semantic-subspace + source-anchor weight0.3 stopped at iteration 1,150

The @1,150 confirmation met the localized collapse gate after the severe warning at @1,100. Aggregate Dice/mIoU were 0.311048/0.236002 (−0.000716/−0.000389 vs @1,100, while still +0.027581/+0.018420 vs source); Precision/Recall rose to 0.3867/0.3726 and mean predicted volume to 2,270.5, with only 4 empty cases. But tiny-lesion case 0013586010 expanded from138 predicted voxels/Dice0.4460 at@1,100 to381/Dice0.2679 at@1,150, with HD95 215.57. High-quality case0015575075 also declined from Dice0.8305/HD95 52.77 to0.8093/56.96, with predicted volume rising1,334→1,395. Zero-Dice nonempty cases increased from10 to11 and their volume from9,724 to10,343. This multi-node local expansion and boundary collapse outweigh the aggregate peak. Stop the arm and preserve `best_iteration_001100_dice_0.311763.pt` and `latest.pt` at @1,150. Final run budget reached1,150 visits/540 optimizer steps, cumulative update norm1.1222 and source-relative drift0.9526. GPU0 is released for the next queued independent arm.

### B3 source-reliability multiplier follow-up queued

Corrected B3 @400 reached Dice0.309119 versus0.289907 for C4 without fusion at the same400 visits, a +0.0192 matched-visit difference. Its source reliability remains about0.217 versus roughly1.0 for each consensus/current view, while small-lesion and zero-Dice FP volumes rise. To test whether the underweighted frozen-source target can suppress that drift without broad search, launch one source-initialized one-factor follow-up with only `source_weight` increased1.0→3.0; retain source-background downweight, source-empty protection, corrected independent anchor, and all other B3 settings. GPU0 is assigned to this new comparison while corrected B3 continues on GPU1.

### Corrected C4+B3 at iteration 450

Dice/mIoU improved to0.310458/0.235803 (+0.001339/+0.000895 vs @400; +0.026991/+0.018220 vs source), a new best. Precision/Recall were0.3722/0.3731; mean predicted volume edged down to2,553.9 with10 empty cases. Seven zero-Dice nonempty cases totaled10,488 voxels (+208 vs @400). Tiny-lesion case0013586010 was Dice0.4431/194 voxels, slightly below the @400 volume200; case0015575075 was Dice0.8482/1,304 voxels (HD95 4.43). The small-lesion expansion has paused for one node, the strong reference case is near-flat, and aggregate scores continue improving. Source-anchor remains active (support0.8589; loss0.9875). Continue to @500 before assessing stability.

### B3 source-weight3 initialization

The new one-factor source-weight3 arm reproduced the common source baseline exactly at @0 (Dice/mIoU0.283467/0.217583). It is training independently on GPU0; corrected B3 source-weight1 remains active on GPU1.

### Corrected C4+B3 at iteration 500

Dice/mIoU were0.309164/0.234950 (−0.001294/−0.000853 vs @450, still +0.025697/+0.017367 vs source). Precision/Recall were0.3706/0.3709, mean predicted volume2,530.7 with9 empty cases. Eight zero-Dice nonempty cases totaled10,487 voxels (essentially flat vs @450). Tiny-lesion case0013586010 contracted slightly to179 voxels/Dice0.4390; case0015575075 remained Dice0.8492/1,299 voxels (HD95 4.43). Anchor support remained0.8550 with loss0.9833. This is a small plateau/dip with stable volume, flat FP burden and no sustained lesion expansion; continue to @550.

### B3 source-weight3 at iteration 50

The new one-factor arm measured Dice/mIoU0.284319/0.218320 (+0.000852/+0.000738 vs its exact @0 baseline), Precision/Recall0.3679/0.3384, mean prediction2,242.6 voxels,13 empty predictions, and six zero-Dice nonempty cases totaling8,184 voxels. Tiny-lesion case0013586010 was Dice0.3636/93 voxels; case0015575075 was0.8681/1,235 voxels. Anchor remains active (support0.8656; loss0.9237). Raising source weight increased mean fused confidence from the prior B3 ~0.572 to0.7156 at this node, while the first quality metrics are effectively unchanged from weight1; continue before judging the multiplier.

### Corrected C4+B3 at iteration 550

Dice/mIoU rose to0.311342/0.236433 (+0.002178/+0.001483 vs @500), a new best and +0.027875/+0.018851 vs source. Precision/Recall were0.3693/0.3741; mean predicted volume2,564.8 with9 empty cases. Eight zero-Dice nonempty cases totaled10,957 voxels (+470 vs @500). Tiny-lesion case0013586010 was Dice0.4350/182 voxels; case0015575075 was0.8449/1,313 voxels (HD95 4.43). Anchor support was0.8493 (loss1.0068); source reliability0.2123, consensus/current0.9996/0.9991, fused confidence0.5702. At the matched550 visits this is +0.01865 Dice over C4 anchor0.3 without fusion (0.292691), suggesting the fusion path may help aggregate quality, alongside higher localized FP volume and some strong-case decline. Continue to @600 to assess stability.

### B3 source-weight3 at iteration 100

Dice/mIoU reached0.286091/0.219678 (+0.002624/+0.002095 vs @0), Precision/Recall0.3622/0.3422, mean prediction2,281.4 with13 empty cases, and five zero-Dice nonempty cases totaling8,187 voxels. Tiny-lesion case0013586010 was Dice0.3969/108 voxels; case0015575075 was0.8655/1,244 voxels. Anchor support0.8404 and loss0.9545 confirm the corrected anchor is active. Fused confidence is0.7092 versus ~0.57 at source-weight1; quality is still near source and this is too early to decide whether the stronger source signal controls later growth.

### B3 source-weight3 at iteration 150

Dice/mIoU were0.288774/0.221681 (+0.005308/+0.004098 vs @0; +0.002683/+0.002003 vs @100), essentially matching source-weight1 corrected B3 at the same150 visits (0.288755/0.221679). Precision/Recall were0.3602/0.3470; mean predicted volume2,326.1 with13 empty cases; five zero-Dice nonempty predictions totaled8,433 voxels. Tiny-lesion case0013586010 was Dice0.4317/129 voxels; high-quality case0015575075 was0.8636/1,256 voxels. Anchor support remains0.8485/loss0.9081. The source-weight multiplier raised fused confidence (~0.711) without a visible early quality difference; continue for later-stage matched comparisons.

### Corrected C4+B3 at iteration 600

Dice/mIoU rose to0.312300/0.236964 (+0.000958/+0.000531 vs @550), a new best. Precision/Recall were0.3660/0.3762, mean predicted volume2,591.9 with9 empty cases. Seven zero-Dice nonempty cases totaled8,917 voxels (down2,040 vs @550), as one tracked zero-Dice case became empty and several predictions shrank. Tiny-lesion case0013586010 held at Dice0.4364/181 voxels; case0015575075 declined slightly to0.8370/1,335 voxels (HD95 4.70). Anchor support remained0.8434 (loss0.9711). Aggregate and case-level false-positive burden improved relative to the prior node, while the strong case has a small regression; no sustained collapse is present. Continue to @650. At matched600 visits, this exceeds the no-fusion C4 run stopped after collapse (Dice0.294893 at @600) by0.0174, but the comparison is exploratory and the B3 run remains underway.

### B3 source-weight3 at iteration 200

Dice/mIoU were0.290353/0.222961 (+0.006887/+0.005379 vs @0); at matched200 visits this is nearly identical to source-weight1 B3 (Dice0.290030). Precision/Recall were0.3825/0.3502, mean volume2,364 with11 empty cases, and six zero-Dice nonempty cases totaled8,651 voxels. Tiny-lesion case0013586010 was Dice0.4261/142 voxels; case0015575075 was0.8628/1,258 voxels. Anchor support0.8300 and loss0.8162 remain active. Fused confidence is0.7066, but no measurable quality advantage over source-weight1 appears yet; continue to @300 for the matched comparison.

### Corrected C4+B3 at iteration 650

Dice/mIoU rose to0.314699/0.238704 (+0.002399/+0.001741 vs @600; +0.031232/+0.021122 vs source), a new best. Precision/Recall were0.3626/0.3815; mean predicted volume2,635.3 with8 empty cases. Eight zero-Dice nonempty cases totaled9,328 voxels (+411 vs @600). Tiny-lesion case0013586010 remained stable at Dice0.4392/188 voxels, while strong case0015575075 declined to Dice0.8276/1,364 voxels (HD95 6.82). Anchor remained active (support0.8385; loss0.9615); fused confidence0.5692. The aggregate continues improving and the small lesion is stable, but Precision erosion and continued strong-case boundary decline are warnings; continue one node to @700 before deciding on stop.

### B3 source-weight3 at iteration 250

Dice/mIoU were0.293512/0.224796 (+0.003159/+0.002135 vs @200), nearly identical to source-weight1 B3 at the same visit (0.292575). Precision/Recall were0.3702/0.3555; mean prediction2,418.7 with11 empty cases; six zero-Dice nonempty cases totaled8,983 voxels. Tiny-lesion case0013586010 was Dice0.4214/169 voxels; case0015575075 was0.8610/1,265 voxels. Anchor support0.8358/loss0.8980 remained active. Fused confidence is0.7080, but the higher multiplier still shows no clear early benefit over weight1; continue to @300 for later trajectory.

### Corrected C4+B3 at iteration 700

Dice/mIoU rose to0.315588/0.239063 (+0.000889/+0.000359 vs @650; +0.032121/+0.021481 vs source), a new aggregate best. Precision/Recall were0.3591/0.3851; mean predicted volume2,679.8 with8 empty cases. Eight zero-Dice nonempty cases totaled9,783 voxels (+455 vs @650). Tiny-lesion case0013586010 remained at Dice0.4241/200 voxels; however, strong case0015575075 abruptly declined to Dice0.8136/1,407 voxels with HD95 51.74 (from0.8276/6.82 at @650). Anchor remained active (support0.8372; loss0.9498). This is a severe strong-case boundary warning alongside growing recall and falling precision. Continue one confirmation at @750 before stopping; do not rely on the aggregate best alone.

### Corrected C4+B3 source-anchor0.3 stopped at iteration 750

The @750 node confirmed the severe strong-case warning. Aggregate Dice/mIoU rose to a new best0.316126/0.238863 (+0.000538/+0.000359 vs @700), but Precision fell0.3531 while Recall rose0.3905; mean prediction reached2,750.1 with6 empty cases. Ten zero-Dice nonempty cases totaled10,397 voxels (+614 vs @700). Tiny-lesion case0013586010 remained overlapping at Dice0.4011/220 voxels, but high-quality case0015575075 fell again to Dice0.7908 with HD95 56.08 and predicted volume1,479 (from1,364 @650 and1,407 @700). Across three nodes, the strong case degrades while expanding, precision declines, empty predictions fall and false-positive burden rises. Stop despite the aggregate peak; preserve `best_iteration_000700_dice_0.315588.pt` and latest @750. Training reached750 visits/378 optimizer steps, cumulative update norm0.8494 and source-relative drift0.7508. GPU1 is assigned to a targeted independent anchor-weight0.5 follow-up; only that anchor weight changes from the corrected B3 source-weight1 setup.

### B3 source-weight3 at iteration 300

Dice/mIoU reached0.301092/0.229627 (+0.007625/+0.012044 vs its exact source baseline), with Precision/Recall0.3725/0.3640. At the matched300-visit node, it is +0.001661 Dice vs corrected B3 source-weight1 (0.299431); paired per-case Dice improved in16/44 and declined in16/44 cases, so this small aggregate lead is not yet a consistent case-level gain. A paired bootstrap over these 44 reused validation cases gives mean Dice difference +0.00166 (95% CI +0.00025 to +0.00350; 20,000 resamples, fixed seed 260128); the effect is small and should be treated as exploratory because this set has been reused during method selection. Source-weight3's anchor support remained0.8538/loss1.0267; fused confidence0.7124, source reliability0.2135, and consensus/current reliabilities0.9996/0.9991. Tiny-lesion case0013586010 was Dice0.4379/189 voxels vs0.4290/182 for source-weight1; strong case0015575075 was0.8580/1,273 vs0.8595/1,269. Precision is nearly flat against weight1 while recall is +0.00236 on average, so continue to later matched nodes and monitor expansion.

### B3 source-anchor weight0.5 follow-up started

After corrected source-anchor0.3 B3 was stopped at750 for sustained strong-case boundary collapse, an independent follow-up was launched on GPU1 from source initialization. It retains B3 source/consensus/current fusion weights1/1/0.5 and changes only Dynamic-hard source-anchor loss weight0.3→0.5. The experiment config and queue metadata now agree on weight0.5. The initial source validation and first training checkpoint are pending; judge the arm only after its matched validation nodes, with particular attention to strong-case Dice/HD95, precision/recall, predicted volume and false-positive burden.

### B3 source-weight3 at iteration 350

Dice/mIoU improved to0.308404/0.234428 (+0.006163/+0.004801 vs @300), a new best. At matched350 visits it is +0.002280 Dice over source-weight1 B3 (0.306124); paired per-case Dice was higher in16/44 cases, tied in18 and lower in10. Mean per-case recall was +0.00345 and mean precision −0.00022; mean prediction volume was +29 voxels/case, so the lead accompanies a small recall/volume increase rather than a precision gain. Tiny-lesion case0013586010 was Dice0.4538/208 voxels vs0.4368/199; strong case0015575075 was0.8509/1,299 vs0.8545/1,287. Anchor support0.8546; source reliability0.2137, consensus/current0.9996/0.9991, fused confidence0.7126. Source-weight3 remains directionally promising for the aggregate and small lesion but has not improved the strong reference case; continue to @400 and monitor foreground expansion.

### B3 source-anchor weight0.5 at iteration 50

The source-initialized anchor0.5 follow-up reproduced the corrected B3 anchor0.3 @50 result to within 0.000045 mean Dice (0.284324 vs0.284280), with 34/44 per-case Dice ties; precision, recall and mean per-case predicted volume differed by less than0.00003 Dice-scale or0.12 voxels/case. The two tracked cases were exactly matched at this node. Anchor support is active at0.8656; fused confidence0.5716 and source reliability0.2164. There is no early evidence of an anchor-weight effect, which is unsurprising at this short horizon; continue to @100 and beyond before judging whether stronger anchoring slows B3's later expansion.

### B3 source-weight3 at iteration 400

Dice/mIoU improved to0.311639/0.236794 (+0.003235/+0.002366 vs @350), remaining a new best. Against matched source-weight1 B3 @400 (0.309119), the paired Dice lead is +0.002521; case Dice was higher in17/44, tied in16 and lower in11. Mean recall was +0.00472 and mean precision +0.00048, while mean foreground volume was +41 voxels/case. The tiny tracked lesion was0.4451/215 voxels vs0.4413/200; the strong case was0.8458/1,313 vs0.8501/1,299 (HD95 4.43 in both). No paired evaluation case was zero-Dice with nonempty prediction at this node. Anchor support0.8666 remains active; fused confidence0.7156. This is a modest continued aggregate improvement with an emerging but small strong-case decline and continued volume growth; continue to @450 rather than applying a stop gate on this single node.

### B3 source-anchor weight0.5 at iteration 100

Dice/mIoU were0.285666/0.219381, essentially matching anchor0.3 at the same100 visits (0.285820/0.219482; paired Dice difference−0.000154; 28/44 cases tied, 7 higher and9 lower). Precision differed by only+0.00004 and mean predicted volume by+0.02 voxels/case; the tiny and strong reference cases were within0.001 Dice and2 voxels of the anchor0.3 run. Anchor support remained0.8404 and fused confidence0.5695. The stronger anchor has not produced an observable early quality or volume shift; continue through later checkpoints to test whether it changes the strong-case collapse trajectory.

### B3 source-weight3 at iteration 450

Dice/mIoU reached0.313494/0.238219 (+0.001855/+0.001425 vs @400); matched source-weight1 @450 is0.310458/0.235803, so the paired Dice difference is +0.003037 (17/44 higher,16 tied,11 lower). However, mean precision is −0.00143, recall +0.00698 and mean prediction volume +67 voxels/case. Tiny-lesion case0013586010 remains overlapping (Dice0.4528/222 voxels vs0.4431/194), while strong case0015575075 slips to0.8422/1,323 vs0.8482/1,304 (HD95 4.54 vs4.43). Anchor support is0.8589; fused confidence0.7137. The aggregate and small-lesion advantage persists, but expansion and strong-case degradation are now clearer; continue one node to @500 for trend confirmation while tracking precision and the strong reference.

### B3 source-anchor weight0.5 at iteration 150

The anchor0.5 arm reached Dice/mIoU0.288741/0.221661, virtually identical to anchor0.3 B3 at @150 (0.288755/0.221679; paired Dice −0.000014, with35/44 cases tied). Mean precision/recall differed by at most0.00002; mean prediction volume differed by0.39 voxels/case. The tiny lesion matched at Dice0.4291/126 voxels; the strong case was0.8648 vs0.8651. Anchor support remained0.8485 and fused confidence0.5701. This controlled increase in anchor weight still has no measurable early effect; preserve the comparison through later nodes where the weight0.3 arm began showing strong-case deterioration.

### B3 source-weight3 at iteration 500

Dice/mIoU were0.313307/0.237966 (−0.000187/−0.000253 vs @450, so a near-flat node). At matched500, source-weight1 was0.309164; source-weight3 retains +0.004142 Dice (16 cases higher,16 tied,12 lower), but its precision is−0.00087, recall+0.00821 and mean foreground volume+80 voxels/case. Against its own @450 node, mean prediction volume contracted slightly by11 voxels/case and the tiny lesion receded222→209 voxels while remaining Dice0.4469. Strong case0015575075 was essentially flat at Dice0.8425/1,322 vs0.8422/1,323 (HD95≈4.55). Anchor support0.8550; fused confidence0.7128; source-relative drift0.4828. The one-node aggregate dip is small, and volume/strong-case trends are stable from @450; continue to @550 and retain the multi-node stop rule.

### B3 source-anchor weight0.5 at iteration 200

Dice/mIoU were0.290073/0.222996, within +0.000043/+0.000035 of anchor0.3 at the matched200 node. Paired per-case Dice tied in33/44 cases; average precision/recall differences were under0.00008 and mean predicted volume differed by1.16 voxels/case. The two tracked lesion cases matched exactly (small lesion Dice0.4247/143 voxels; strong case0.8636/1,256). Anchor support0.8300 remained active. Through200 visits, increasing the anchor multiplier still produces no material change in quality or foreground volume; retain the run to test the later B3 failure mode, rather than concluding efficacy from these identical early trajectories.

### B3 source-weight3 at iteration 550

Dice/mIoU rose to a new best0.315611/0.239915 (+0.002304/+0.001949 vs @500). At matched550, source-weight1 B3 was0.311342/0.236433, giving paired Dice +0.004270 (16/44 higher,16 tied,12 lower). The lead is paired with mean recall+0.00940, mean precision−0.00296, and +97 predicted voxels/case. The small lesion improved to Dice0.4586/213 voxels vs0.4350/182; the strong reference case declined to0.8309/1,357 vs0.8449/1,313 (HD95 4.95 vs4.43). Anchor support0.8493; fused confidence0.7113; source-relative drift0.5370. This node strengthens both the aggregate lead and the expansion/strong-case warning. Since this is the first sharp strong-case drop and aggregate Dice remains rising, continue one confirmation to @600, applying the multi-node collapse gate if boundary decline, precision erosion and volume growth persist.

### B3 source-anchor weight0.5 at iteration 250

Dice/mIoU were0.292882/0.224538, +0.000307/+0.000165 versus anchor0.3 B3 @250; paired Dice tied in29/44 cases (9 higher,6 lower). Mean precision/recall differences were+0.00069/+0.00018 and mean prediction volume differed by0.48 voxels/case. Tiny and strong reference cases were exactly matched (Dice0.4254 and0.8617, respectively). Anchor support0.8358 was active. The two anchor weights remain practically indistinguishable through250 visits, so retain the later-run comparison for the planned strong-case stability check.

### B3 source-weight3 stopped at iteration 600

The @600 node confirmed the source-weight3 expansion warning across multiple validations. Aggregate Dice/mIoU reached a new best0.316845/0.239837 (+0.001234/+0.001617 vs @550), but mean Precision fell again to0.36281 while recall rose to0.38736 and mean predicted volume expanded to2,710 voxels/case (+48 vs @550). Precision had declined monotonically over five validation nodes @400–600 (0.37276→0.37080→0.36976→0.36638→0.36281). Strong case0015575075 declined for three nodes from Dice0.8422/HD95 4.54 @450 to0.8309/4.95 @550 and0.8230/7.04 @600; its predicted volume expanded1,323→1,357→1,382. The tiny case remained overlapping but contracted slightly from Dice0.4586/213 voxels @550 to0.4486/221 voxels @600. This sustained strong-case boundary decline plus five-node precision erosion and continued recall/volume expansion meets the multi-node collapse gate despite the aggregate best. Stop at @600 and preserve `best_iteration_000600_dice_0.316845.pt` and `latest.pt`; training reached600 visits/283 optimizer steps, cumulative update norm0.6728 and source-relative drift0.5948. Nine of the 44 validation cases were zero-Dice but nonempty at this node (combined predicted volume recorded in the queue).

### B3 source-weight3 × anchor-weight0.5 interaction follow-up

The stopped source-weight3 arm showed the strongest aggregate Dice so far but faster precision and strong-case degradation; the independent source-weight1/anchor0.5 arm is still in progress and is almost indistinguishable from anchor0.3 through250 visits. To test the targeted mechanism interaction, an independent source-initialized GPU0 arm has started with source reliability weight3 and anchor loss weight0.5. This changes only the anchor weight relative to the stopped source-weight3 arm and is directly comparable with the active source-weight1/anchor0.5 arm. No dynamic refresh or training-time GT use was introduced.

### B3 source-anchor weight0.5 at iteration 300

Dice/mIoU reached0.299763/0.228535 versus0.299431/0.228443 for anchor0.3 B3 at the matched node (paired Dice +0.000333; 12/44 higher,25 tied,7 lower). Mean precision differed by0.00001, recall by+0.00027 and foreground volume by+1.89 voxels/case. The tiny and strong cases were nearly identical (Dice0.4290 and0.8599 vs0.4290 and0.8595). Anchor support0.8538 remained active. The stronger anchor has not materially changed early behavior; continue to matched longer nodes to test whether it prevents the strong-case expansion seen in source-anchor0.3 B3.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 50

The interaction arm reproduced the source baseline exactly at @0 (Dice0.283467) and reached Dice0.284421 at @50, +0.000102 over source-weight3/anchor0.3 @50 (0.284319). The anchor is active (support0.8656; mean source-anchor loss0.9235); fused confidence0.7156. This initial node shows no material interaction effect and is far too early to assess expansion stability. Continue the paired weight3/anchor0.5 and weight1/anchor0.5 runs at matched visits.

### B3 source-anchor weight0.5 at iteration 350

Dice/mIoU were0.306679/0.233462 versus0.306124/0.232929 for anchor0.3 at the matched node (paired Dice +0.000555; 15/44 higher,25 tied,4 lower). Mean precision was −0.00005, recall +0.00078 and foreground volume +3.2 voxels/case. Tiny and strong cases were nearly unchanged (Dice0.4375 vs0.4368;0.8541 vs0.8545). Through350 visits, anchor0.5 has not materially changed quality, recall/precision balance or volume. Keep the arm running to assess the later collapse regime, especially against the sourceweight3/anchor0.5 interaction.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 100

Dice/mIoU were0.286065/0.219659, within−0.000026/−0.000019 of the matched source-weight3/anchor0.3 arm (0.286091/0.219678); paired per-case Dice tied in28/44 cases (8 higher,8 lower). Precision/recall differences were under0.00002 and mean foreground volume was0.8 voxels/case lower. Tiny and strong reference cases were effectively identical; anchor support0.8404 was active. The interaction has not altered the early trajectory. Continue to later matched validations before deciding whether stronger anchoring suppresses the source-weight3 expansion mode.

### B3 source-anchor weight0.5 at iteration 400

Dice/mIoU reached0.310287/0.235775, +0.001169/+0.000868 vs matched anchor0.3 B3 @400 (0.309119/0.234907). Paired case Dice was higher in14/44, tied in23, lower in7. Mean precision/recall were +0.00068/+0.00138 and prediction volume +6.7 voxels/case. Tiny case0013586010 improved slightly (Dice0.4476/204 voxels vs0.4413/200); strong case0015575075 stayed nearly identical (0.8497/1,300 vs0.8501/1,299, HD95 4.43). Anchor support0.8666 is active. This is the first modest separation from anchor0.3, with gains in both precision and recall and little volume change; continue to @450+ to see if it persists and whether the strong-case collapse is delayed.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 150

Dice/mIoU were0.288757/0.221668, essentially matching source-weight3/anchor0.3 @150 (0.288774/0.221681; paired Dice−0.000017,31/44 cases tied). Mean precision/recall differed by less than0.00003 and foreground volume by0.27 voxels/case. The two tracked lesions matched exactly; anchor support0.8485 remained active. No early interaction effect is measurable; continue the matched comparison.

### B3 source-anchor weight0.5 at iteration 450

Dice/mIoU were0.311305/0.236247, +0.000847/+0.000444 over anchor0.3 @450. Paired case Dice favored anchor0.5 in15/44, tied21 and lower8. Mean precision/recall were +0.00016/+0.00131 and mean foreground volume +6.3 voxels/case. Tiny-lesion Dice improved0.4496 vs0.4431 at nearly equal volume; strong-case Dice remained essentially flat0.8475 vs0.8482, with equal HD95 4.43. Anchor support0.8589 was active. This is a small positive separation with stable strong-case quality so far; continue to @500 and watch whether the divergence grows.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 200

Dice/mIoU were0.290253/0.222890, effectively matched to source-weight3/anchor0.3 @200 (0.290353/0.222961; paired Dice−0.000100 with32/44 cases tied). Precision/recall differed by less than0.00006 and mean foreground volume by−0.77 voxels/case. Both tracked lesions matched exactly; anchor support0.8300 remained active. The interaction still has no detectable early effect; continue as a long-horizon test of the previously observed expansion gate.

### B3 source-anchor weight0.5 at iteration 500

Dice/mIoU were0.310472/0.235982 (−0.000833/−0.000265 vs its @450 node), a modest one-node dip. At matched500, anchor0.3 B3 was0.309164/0.234950, so anchor0.5 remains +0.001308 Dice; paired Dice was higher in17/44, tied20 and lower7. Precision and recall were +0.00115/+0.00135 vs anchor0.3. Against its own @450, mean predicted volume contracted25 voxels/case and recall declined0.0021; strong case0015575075 stayed essentially flat (0.8481 vs0.8475, HD95 4.43), while tiny-lesion Dice contracted0.4496→0.4398. This isolated dip does not confirm collapse; continue to @550 and assess whether contraction persists.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 250

Dice/mIoU were0.293639/0.224982, +0.000127/+0.000186 versus source-weight3/anchor0.3 @250. Paired case Dice was higher in9/44, tied29, lower6; precision/recall differed by less than0.00021 and mean foreground volume was0.68 voxels/case lower. The tiny lesion was marginally better (0.4250/171 vs0.4214/169) and the strong case effectively matched (0.8607 vs0.8610). Anchor support0.8358 was active. The sourceweight3×anchor0.5 interaction remains indistinguishable from anchor0.3 at this horizon; continue.

### B3 source-anchor weight0.5 at iteration 550

Dice/mIoU reached0.312024/0.236923, +0.001552/+0.000941 vs its @500 dip. At matched550, anchor0.3 B3 was0.311342/0.236433; anchor0.5 remains +0.000682 Dice (16/44 cases higher,21 tied,7 lower). Mean recall is +0.00081 but precision is−0.00033, and mean volume is +4.8 voxels/case vs anchor0.3. Against its own @500 node, mean volume rose34 voxels/case while precision fell0.00278 and recall rose0.00269; strong case0015575075 declined slightly to0.8442/1,315 voxels (HD95 4.43), from0.8481/1,302 @500. The small lesion is near-flat at Dice0.4358/186 voxels. Anchor support0.8493 remains active. This mirrors the early recall/volume tradeoff, but the strong-case decline is modest and only one node; continue to @600 to test whether stronger anchoring changes the collapse timing.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 300

Dice/mIoU reached0.301794/0.229884, +0.000702/+0.000257 versus source-weight3/anchor0.3 @300 (0.301092/0.229627). Paired Dice was higher in15/44, tied25 and lower4. Mean precision/recall were both about+0.0007, with volume only+1.5 voxels/case. The tiny lesion improved slightly (0.4471/191 vs0.4379/189) and strong case was near-flat (0.8573 vs0.8580). Anchor support0.8538 remains active. This small matched improvement is not yet evidence of delayed expansion; continue beyond the source-weight3/anchor0.3 collapse horizon and monitor cases and volume.

### B3 source-anchor weight0.5 at iteration 600

Dice/mIoU reached0.312854/0.237395, +0.000830/+0.000472 vs @550 and a new best. At matched600, anchor0.3 B3 was0.312300/0.236964; anchor0.5 is +0.000554 Dice with21/44 cases higher,20 tied and3 lower. Mean Precision/Recall are +0.00047/+0.00094 vs anchor0.3. However, against its own @550 node, Precision fell0.00251, Recall rose0.00213 and mean volume expanded23 voxels/case. Strong case0015575075 declined0.8442→0.8377 (HD95 4.43→4.70; volume1,315→1,333), closely tracking anchor0.3 @600 (Dice0.8370/HD95 4.70); the small lesion remained near-flat at0.4377. Anchor support0.8434 remains active. The aggregate improvement is modest and the strong-case decline has begun; continue to @650 as a confirmation, while noting weight0.5 has not yet delayed the first strong-case warning.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 350

Dice/mIoU were0.308667/0.234621, only +0.000263/+0.000193 vs source-weight3/anchor0.3 @350. Paired Dice tied in24/44 cases (14 higher,6 lower); precision was−0.00007, recall+0.00037, and volume+3.2 voxels/case. Tiny and strong reference cases were essentially unchanged. Anchor support0.8546 remained active. The interaction has not produced a meaningful trajectory shift through350 visits; continue to the later sourceweight3 collapse horizon.

### B3 source-anchor weight0.5 stopped at iteration 650

The @650 confirmation showed the same collapse timing as source-anchor0.3. Aggregate Dice/mIoU reached a best0.315039/0.239146, but Precision fell to0.36250 while Recall rose0.38230 and predicted foreground volume reached2,636 voxels/case. Precision declined monotonically over five nodes @450–650 (0.37239→0.37178→0.36900→0.36650→0.36250). Strong case0015575075 deteriorated across three nodes, from Dice0.8481/HD95 4.43 @500 to0.8442/4.43 @550,0.8377/4.70 @600 and0.8271/6.82 @650, while predicted volume expanded1,302→1,315→1,333→1,363. The tiny lesion remained at Dice0.4399/192 voxels. This matches the anchor0.3 collapse onset at @650 and shows no delay from weight0.5. Stop and preserve `best_iteration_000650_dice_0.315039.pt` and `latest.pt`; training reached650 visits/307 optimizer steps, cumulative update norm0.7250 and source-relative drift0.6369. GPU1 is released.

### B3 hard remote-guard follow-up started

GPU1 now runs an independent source-initialized B3 arm with source/consensus/current fusion weights1/1/0.5 and source-anchor0.5, plus a narrowly gated remote false-positive penalty. The mask comes only from fixed frozen Dynamic-hard consensus: voxels above0.5 are candidate support; penalties apply only beyond15mm where consensus probability is<=0.1 and Student probability is>0.5. The penalty weight is0.1, below the weight0.5 C3 guards that caused undersegmentation when used with Low-only supervision. The base differs from the in-progress sourceweight3×anchor0.5 arm only by source fusion weight and this new guard; the principal comparison is to the stopped sourceweight1×anchor0.5 run. This is a targeted C3×B3 interaction, with no GT in mask construction or training.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 400

Dice/mIoU were0.311788/0.236913, only +0.000149/+0.000119 over source-weight3/anchor0.3 @400. Paired Dice tied in23/44 cases; precision was−0.00042, recall+0.00054, and mean foreground volume+3.9 voxels/case. Strong case0015575075 matched exactly at Dice0.8458/1,313 voxels; tiny case was slightly lower at0.4414/218 vs0.4451/215. Anchor support0.8666 remains active. The interaction has not meaningfully changed the source-weight3 trajectory through400 visits; continue to assess whether it delays later expansion.

### B3 hard remote guard at iteration 50

The B3+anchor0.5+guard arm reproduced the source baseline at @0 (Dice0.283467) and reached Dice0.283575 at @50 versus0.284324 for the matched B3+anchor0.5 base (paired difference−0.000750; 24/44 cases tied). Mean Precision is +0.00084, Recall−0.00148 and volume−16 voxels/case; the strong reference case matched exactly at0.8689/1,233 voxels, and the tiny case was0.3682 vs0.3651. The guard is active on0.000206 of patch voxels, with mean raw remote BCE1.2201 (weighted by0.1 in the objective); source-anchor support0.8656. This first node shows the intended selective volume/precision shift but a small Dice/Recall tradeoff. Continue through later nodes to test whether it curbs late expansion without suppressing useful lesions.

### B3 source-weight3 × anchor-weight0.5 interaction at iteration 450

Dice/mIoU reached0.314691/0.238797 (+0.002903/+0.001884 vs @400). At matched450, source-weight3/anchor0.3 was0.313494/0.238219; interaction Dice is +0.001197, with18/44 cases higher,23 tied and3 lower. Mean precision/recall are +0.00073/+0.00163 and volume +3.5 voxels/case vs anchor0.3. The tiny case improved to0.4628/227 voxels; strong case0015575075 exactly matched anchor0.3 at0.8422/1,323 voxels (HD95 4.54). Against its own @400 node, Dice rose0.00290 but precision fell0.00080 and volume grew21 voxels/case. This modest aggregate and small-lesion gain leaves the strong-case warning unchanged; continue to @500.

### B3 source-weight3 × anchor-weight0.5 at iteration 500

Iteration500 validation completed with mean Dice0.314224 and mIoU0.238524. Against the matched source-weight3/anchor0.3 control at the same iteration (Dice0.313307), the paired mean difference is+0.000917 across44 cases:14 higher,20 tied,10 lower. Mean precision/recall/volume differ by+0.000696/+0.001168/+2.5 voxels per case. The tiny reference case0013586010 improved from Dice0.446927/209 predicted voxels to0.459834/212; the strong reference0015575075 is slightly lower at0.841788/1,324 vs0.842513/1,322, with HD95 4.70 vs4.55. This is a modest aggregate gain with near-identical strong-lesion behavior; the increased anchor weight has not yet established a delayed collapse or durable benefit. Continue through at least @550 and reassess the strong case, precision and volume trajectory.


### B3 source-weight3 × anchor-weight0.5 at iteration 550

At @550 the arm reached mean Dice0.316697/mIoU0.240203 (its current best). Against source-weight3/anchor0.3 at the same node (Dice0.315611), paired ΔDice is+0.001086:21/44 cases higher,17 tied,6 lower. Mean Precision/Recall/volume deltas are+0.000835/+0.001243/+1.43 voxels. The strong reference case0015575075 is trending down from Dice0.841788/HD95 4.70 at @500 to0.830157/5.61 at @550 while predicted volume expands1,324→1,359; the tiny reference remains around0.462 Dice (0.4615, 215 voxels). This is an early directional warning, not yet a collapse gate; continue to @600 to test whether the increase is sustained.

### B3 + hard remote guard (weight0.1) at iteration 150

The guard reached Dice0.285094/mIoU0.218821. Versus the matched B3/anchor0.5 baseline at @150 (Dice0.288741), the paired mean difference is−0.003648:7 cases higher,20 tied,17 lower. Mean Precision improves+0.006764, while Recall drops−0.006632 and predicted volume falls by72.7 voxels per case. Strong case0015575075 remains high at0.8654/1,242 voxels; tiny case0013586010 falls to0.3745/102 voxels. The intervention is suppressing volume, but currently at a measurable Dice/Recall cost, including a small lesion. Continue cautiously to @200 to assess whether the targeted remote penalty reduces false positives selectively or mostly removes useful foreground.

The @200 paired comparison for the weight0.1 guard (mean Dice0.285958 vs0.290073; Δ−0.004115; Precision−0.02013, Recall−0.00794, volume−96.3 voxels/case) confirmed an ineffective intervention after four consecutive negative Dice nodes (@50–200). The arm was stopped after its @200 checkpoint (worker terminated at visit210); `best_iteration_000200` and `latest.pt` are retained. The guard reduced useful foreground without stable Precision gain. To test the narrower hypothesis that its weight was simply too strong, a single fourfold weaker follow-up (weight0.025) was queued and launched on GPU1 with all other settings held fixed; it will be judged against the same B3/anchor0.5 baseline at each validation node.

### B3 source-weight3 × anchor-weight0.5 at iteration 600 — stop gate

Mean Dice rose to0.317948/mIoU0.240840, the run's aggregate best. Against source-weight3/anchor0.3 at @600, paired ΔDice is+0.001103 (18 higher,18 tied,8 lower); mean Precision/Recall/volume differ by+0.000143/+0.001509/+4.1 voxels. Yet the strong reference case0015575075 has degraded from Dice0.8458/HD95 4.43 and1,313 predicted voxels @400 to0.8220/7.83 and1,385 voxels @600. Across @400–600, mean Precision falls at every node0.37233→0.36295, while Recall rises0.37754→0.38886 and mean prediction volume increases2,603→2,715. Cumulative update norm is0.6702 and source-relative drift0.5922 at @600. The multi-node boundary/volume pattern meets the collapse gate despite aggregate gains. Stop after six hundred visits; preserve Best@600 and Latest@600.

### Follow-up arms launched after the @600 C4 stop

Two independent GPU runs are now active. GPU0: `C4_B3_anchor_w0p5_target_fusion_sourceweight1_lr1e-6` holds the strongest stable lower-LR A1 regime (`1e-6`) while restoring the corrected B3 target fusion and anchor0.5 setup; it tests whether reduced update strength delays the recurring @600–650 expansion onset. Matched comparator is the existing sourceweight1/anchor0.5 run at `5e-6`, with A1_lr1e-6 as an update-rate reference. GPU1: `C4_B3_hard_remote_guard_w0p025_anchorw0p5_lr5e-6` tests whether reducing the guard coefficient fourfold avoids the recall/precision loss seen at weight0.1. Each run starts from an independent frozen VoxTell initialization with fixed cache and no GT use in optimization.

At the first post-source validation @50, reduced-LR B3/anchor0.5 measured Dice0.283555 vs0.284324 for the matched lr5e-6 control (paired Δ−0.000770;10 higher,23 tied,11 lower). Mean precision is+0.000987, recall−0.001542, and predicted volume−12.1 voxels/case. It completed19 optimizer steps; cumulative update norm0.00786 and source-relative drift0.00547, versus approximately0.031? update norm and0.02? source-relative drift for the matched lr5e-6 @50 control in its queue/checkpoint summary (verify from the exact training summary before interpreting). This is only an early node; continue to assess whether reduced update scale delays the known late boundary expansion.

The reduced-weight remote guard @50 measured paired ΔDice−0.000219 vs the anchor0.5 baseline (7 higher,27 tied,10 lower), with Precision+0.000601, Recall−0.000825 and−10.5 predicted voxels/case. Its weaker effect than guard0.1 is consistent with the magnitude hypothesis, but not evidence of useful benefit yet.

At @100, the weight0.025 guard measured Dice0.284473 vs0.285666 for the matched B3/anchor0.5 control (paired Δ−0.001193;8 higher,22 tied,14 lower). Mean Precision is+0.004716, Recall−0.002091 and predicted volume−24.5 voxels/case. The strong reference is effectively unchanged (Dice0.86696 vs0.86631, 1,238 vs1,242 voxels), while the tiny lesion is lower (Dice0.36145/100 vs0.39216/106 voxels). This is directionally less disruptive than weight0.1 at the same node (paired Δ−0.001537), with a clearer Precision gain, but still a small aggregate loss and a concerning small-lesion tradeoff. Continue to @150 and @200 before judging the lower-weight mechanism.

At @100, the reduced-LR arm measured Dice0.283895 vs0.285666 for the matched lr5e-6 control (paired Δ−0.001770;10 higher,19 tied,15 lower). Mean Precision is+0.006444, Recall−0.004322 and predicted volume−41.9 voxels/case. Strong case0015575075 is slightly better at Dice0.86929/1,232 voxels (control0.86890/1,233); tiny case0013586010 is also slightly better at0.36820/90 vs0.36515/92. The early tradeoff is reduced volume/recall for better precision while retaining these reference lesions. At @100, cumulative update norm is0.01906 and source-relative drift0.01526, each about20% of the matched control at the same visit (0.09532 and0.07572). Continue: the proposed value is delaying late expansion, not improving the first two aggregate nodes.

At @150, guard weight0.025 measured Dice0.286695 vs0.288741 for the matched base (paired Δ−0.002046;9 higher,20 tied,15 lower), with Precision+0.001831, Recall−0.003453 and volume−38.3 voxels/case. Strong reference behavior is almost unchanged (0.86501/1,250 vs0.86475/1,253), but tiny lesion Dice is0.40458/113 vs0.42909/126. Compared with weight0.1 at @150, the aggregate deficit is smaller (−0.00205 vs−0.00365) and precision is positive rather than relying on lower-volume precision changes, but the recurrent small-lesion cost persists. Continue to @200 for the last planned confirmation before deciding whether the low-weight guard is worth any longer budget.

At @150, reduced-LR B3/anchor0.5 measured Dice0.284005 vs0.288741 for the matched lr5e-6 control (paired Δ−0.004736;9 higher,18 tied,17 lower). Mean Precision is+0.007820, Recall−0.008961 and volume−83.3 voxels/case. The strong case improves modestly (Dice0.86890/1,233 vs0.86475/1,253), but the tiny case declines to0.36667/91 vs0.42909/126 voxels. The lower rate restrains early volume expansion but has not retained small-lesion coverage. Continue at least through @200 before evaluating if this tradeoff narrows or persists.

At @200, reduced remote-guard weight0.025 produced Dice0.288892 vs0.290073 for the matched base (paired Δ−0.001181;10 higher,21 tied,13 lower). Mean Precision was−0.021727, Recall−0.003173 and predicted volume−47.5 voxels/case. Strong case0015575075 matched exactly at0.86360/1,256 voxels; tiny case0013586010 improved to0.43636/126 vs0.42466/143. Despite partial recovery in Dice and the tiny case, Precision reversed sharply, and all four paired nodes @50–200 remained below the matched base. Stop at @200 on the repeated ineffective gate; Best@200 and Latest@200 are retained. The guard reductions are therefore not supported for continuation.

After the reduced guard met its @200 ineffective gate, GPU1 was reassigned to `C4_B3_sourceweight3_anchorw0p5_lr1e-6`, the targeted source-weight3 × reduced-LR interaction. This is intended to retain the paired aggregate gain previously observed with source weight3 while slowing the parameter drift that preceded strong-case expansion. The matched sourceweight3/anchor0.5 lr5e-6 and sourceweight1/anchor0.5 lr1e-6 controls are retained for interpretation. The GPU0 reduced-LR sourceweight1 arm remains active.

At @200, the sourceweight1 reduced-LR arm measured Dice0.284392 vs0.290073 for the matched lr5e-6 B3/anchor0.5 control (paired Δ−0.005681;9 higher,17 tied,18 lower); mean Precision/Recall/volume are−0.014455/−0.011313/−115 voxels per case. The strong reference remains slightly better at0.86852/1,234 vs0.86360/1,256 voxels, but tiny case0013586010 is0.36515/92 vs0.42466/143 voxels. The lower-LR arm is clearly updating less (source-relative drift0.0153 at @100, compared with0.0757 for the matched control), with corresponding early foreground undercoverage and no aggregate gain. Because this arm tests delay of the known late expansion rather than early Dice maximization, continue through additional nodes while checking if smaller lesions recover; stop only if the undercoverage remains sustained and further updates are clearly ineffective.

At @250, sourceweight1/anchor0.5/lr1e-6 measured mean Dice0.284209 versus0.292882 for the matched lr5e-6 arm (paired Δ−0.008673;9 higher,18 tied,17 lower), with Precision−0.003590, Recall−0.015588 and volume−154.8 voxels/case. Its strong case remains0.86813/1,235 voxels versus0.86169/1,261 at lr5e-6, while the tiny case remains undercovered at0.35918/96 versus0.42540/166. However, it is nearly identical to the completed A1 lr1e-6 run at the same node: paired ΔDice+0.000021 (7 higher,29 tied,8 lower), mean precision+0.000235, recall−0.000097, volume−3.0. Since A1 lr1e-6 later improved gradually to best Dice0.299 at @1,750 without collapse, continue this B3/anchor arm rather than reject it based on early underfitting; judge it against the same low-LR trajectory and long-run boundary stability.

At @50, the sourceweight3/lr1e-6 interaction measured Dice0.283538, essentially matching sourceweight1/anchor0.5/lr1e-6 (paired Δ−0.000017;4 higher,32 tied,8 lower; precision−0.000081, recall+0.000026, volume−0.14 voxels). Against the sourceweight3/lr5e-6 arm, it was−0.000883 Dice (10 higher,22 tied,12 lower), with Precision+0.001151, Recall−0.001893 and−15.2 voxels/case. Both tracked lesions exactly match the sourceweight1 low-LR arm at this node. The sourceweight multiplier has not yet changed early predictions under the slower optimizer; continue to assess its cumulative effect.

At @300, sourceweight1/anchor0.5/lr1e-6 measured Dice0.284649, effectively matching A1_lr1e-6 at the same visit (paired Δ−0.000035;8 higher,27 tied,9 lower; mean precision/recall/volume Δ+0.00015/−0.00015/−3.8). It remains far below the matched B3/anchor0.5/lr5e-6 run at @300 (Dice0.299763; paired Δ−0.015114, mean Recall−0.02216 and volume−211.9 voxels/case). The lower update rate is reproducing the slow A1 trajectory, not providing an early B3-specific quality gain. Continue because A1 low-LR’s prior best occurred late and no late collapse has appeared in this arm.

The sourceweight3/lr1e-6 interaction reached @100 with Dice0.283914, nearly identical to sourceweight1/anchor0.5/lr1e-6 (paired Δ+0.000019;8 higher,30 tied,6 lower). Against sourceweight3/anchor0.5/lr5e-6 at @100 it is−0.002151 Dice (11 higher,18 tied,15 lower), with Precision+0.00663, Recall−0.00497 and volume−47.4 voxels/case. Strong/tiny predictions remain essentially the same as sourceweight1 low-LR at this early node. Continue to test whether the sourceweight3 interaction emerges after more cumulative updates.

At @350, sourceweight1/anchor0.5/lr1e-6 measured Dice0.284946, almost identical to A1_lr1e-6 at the same visit (paired Δ−0.000034;10 higher,28 tied,6 lower; Precision+0.000105, Recall−0.000185, volume−6.5). Relative to the matched B3/anchor0.5/lr5e-6 control, paired ΔDice is−0.021732 (11 higher,17 tied,16 lower), with Precision−0.006414, Recall−0.029669 and−269.2 voxels/case. Strong/tiny cases remain overlapping (0.86696/1,238;0.37302/103), but the large recall/volume deficit confirms this is following the slow A1 trajectory, not preserving the faster B3 gains at current visits.

At @150, sourceweight3/anchor0.5/lr1e-6 measured Dice0.284173, paired +0.000168 vs sourceweight1/anchor0.5/lr1e-6 (8 higher,29 tied,7 lower), with negligible mean Precision/Recall/volume changes. Against sourceweight3/anchor0.5/lr5e-6 it is−0.004584 Dice, with Precision+0.008231, Recall−0.009044 and−86.8 voxels/case. Strong/tiny lesion metrics match sourceweight1/lr1e-6 at0.86852/1,234 and0.36820/90. As expected, the source multiplier has not yet overcome slower early updates; continue to assess later nodes.

At @200, the sourceweight3/lr1e-6 interaction measured Dice0.284400. It remains indistinguishable from sourceweight1/anchor0.5/lr1e-6 (paired Δ+0.000008;7 higher,31 tied,6 lower; mean Precision−0.000044, Recall+0.000130, volume+1.25 voxels). Compared with sourceweight3/lr5e-6, it is−0.005853 Dice (9 higher,18 tied,17 lower), with Precision−0.014461, Recall−0.011603 and−118.6 voxels/case. The strong/tiny cases are identical to the sourceweight1 low-LR arm (Dice0.86813/0.36515). Thus the higher source reliability multiplier still has negligible measurable effect at low-LR visits200; retain the run to test whether effects accumulate.

At @400, sourceweight1/anchor0.5/lr1e-6 measured Dice0.285120 vs0.310287 for the matched lr5e-6 B3 run (paired Δ−0.025167;12 higher,17 tied,15 lower; mean Precision−0.01101, Recall−0.03266, volume−287.8). It also slightly trails A1_lr1e-6 at the same node (paired Δ−0.000755;6 higher,23 tied,15 lower; precision−0.00020, recall−0.00100, volume−8.7). Strong/tiny lesion Dice remains0.86619/0.37945 at this node. This remains a low-update A1-like trajectory, with substantial lag relative to faster B3; no early gain yet.

At @450, sourceweight1/anchor0.5/lr1e-6 measured Dice0.285665 vs0.311305 for matched B3/anchor0.5/lr5e-6 (paired Δ−0.025639;12 higher,17 tied,15 lower), with mean Precision−0.01043, Recall−0.03248 and−276.0 predicted voxels/case. It trails A1_lr1e-6 modestly (paired Δ−0.000472;12 higher,22 tied,10 lower; Precision+0.000269, Recall−0.000971, volume−14.7). Strong/tiny lesion Dice are0.86592/0.39063, so the tiny case has partially recovered from its @250 dip. This remains an A1-like stable but slow path; continue to @500 before interpreting the recovery and the post-expansion comparison.

At @250, sourceweight3/anchor0.5/lr1e-6 measured Dice0.284264, essentially identical to both sourceweight1/anchor0.5/lr1e-6 (paired Δ+0.000054;11 higher,27 tied,6 lower) and A1_lr1e-6 (+0.000076;10 higher,27 tied,7 lower). Against sourceweight3/anchor0.5/lr5e-6, it trails by0.009376 Dice (10 higher,17 tied,17 lower), with mean Precision−0.002883, Recall−0.016655 and−164.7 predicted voxels/case. Strong case is0.86774/1,236 and tiny case0.36066/95. Source-weight3 has not yet improved the low-LR trajectory at250; keep running to test later effects.

At @500, sourceweight1/anchor0.5/lr1e-6 measured Dice0.285883 vs0.310472 for the matched B3/anchor0.5/lr5e-6 control (paired Δ−0.024589;13 higher,17 tied,14 lower), with mean Precision−0.009850, Recall−0.029945 and−245.2 predicted voxels/case. It remains close to A1_lr1e-6 (paired Δ−0.000393;14 higher,20 tied,10 lower; Precision+0.003887, Recall−0.001231, volume−17.5). Strong case Dice is0.86592/1,243 voxels; tiny case recovered to0.39689/108. The reduced-rate B3 arm remains stable but progresses like A1 and substantially lags high-rate B3 at matched visits; continue to later visits to test whether the slower path catches up without boundary collapse.

At @300, sourceweight3/anchor0.5/lr1e-6 remained indistinguishable from its sourceweight1/lr1e-6 counterpart (paired ΔDice−0.000020;7 higher,29 tied,8 lower; Precision−0.000149, Recall+0.000058, volume+1.36). It also matches A1_lr1e-6 (Δ−0.000055;6 higher,30 tied,8 lower). Against sourceweight3/anchor0.5/lr5e-6, paired Dice is−0.017165 (11 higher,17 tied,16 lower), Precision−0.006642, Recall−0.024845 and volume−228.7 voxels/case. Strong/tiny Dice are0.86696/0.36000. Both low-LR B3 arms closely track A1, with no measurable benefit from increasing the source reliability multiplier through @300.

At @550, sourceweight1/anchor0.5/lr1e-6 reached Dice0.286042. It remains near A1_lr1e-6 (paired Δ−0.000262;10 higher,21 tied,13 lower; Precision+0.000908, Recall−0.001036, volume−18.3), and trails the matched B3/lr5e-6 arm by0.025982 Dice (13 higher,17 tied,14 lower; Precision−0.010787, Recall−0.031866, volume−270.3). Strong case is0.86438/1,247 and tiny case0.40000/111. This slow arm has not yet delivered the higher-rate B3 gains; its trajectory remains stable and small-lesion coverage is gradually approaching0.4. Continue to @600 as the prior high-rate collapse boundary.

At @350, sourceweight3/anchor0.5/lr1e-6 measured Dice0.284921, virtually identical to sourceweight1/anchor0.5/lr1e-6 (paired Δ−0.000025;6 higher,30 tied,8 lower) and A1_lr1e-6 (−0.000059;9 higher,27 tied,8 lower). Mean Precision trails by about0.0046; Recall and volume are nearly unchanged. Versus sourceweight3/anchor0.5/lr5e-6, it remains−0.023746 Dice with−0.03264 mean Recall and−295 voxels/case. Strong/tiny metrics0.86619/1,240 and0.37302/103. The sourceweight3 interaction still adds no benefit over the lower-rate control after350 visits.

At @600, sourceweight1/anchor0.5/lr1e-6 measured Dice0.286050, continuing its A1-like stable trajectory. It is near A1_lr1e-6 (paired Δ−0.000220;12 higher,22 tied,10 lower; Precision+0.000888, Recall−0.001090, volume−16.9). Relative to the matched B3/anchor0.5/lr5e-6 arm it is−0.026804 Dice (12 higher,16 tied,16 lower), with Precision−0.008780, Recall−0.033583 and−284.5 voxels/case. Strong lesion remains0.86501/1,250; tiny lesion0.39695/113. The high-rate counterpart was already in its known expansion/collapse regime by @600, whereas this arm has retained boundaries and small-lesion overlap; continue to @750+ to test whether it can accumulate meaningful quality gains.

At @400, sourceweight3/anchor0.5/lr1e-6 measured Dice0.285347. It is slightly above sourceweight1/anchor0.5/lr1e-6 (paired Δ+0.000227;9 higher,28 tied,7 lower; Precision−0.000129, Recall+0.000417, volume+3.1), but below A1_lr1e-6 (Δ−0.000528;6 higher,24 tied,14 lower). Against sourceweight3/anchor0.5/lr5e-6 it is−0.026440 Dice (11 higher,16 tied,17 lower; Precision−0.01051, Recall−0.03612, volume−322.7). Strong/tiny metrics0.86554/1,244 and0.38583/105. This is the first small paired advantage from sourceweight3 over sourceweight1 under lr1e-6, but its magnitude is tiny; continue to see if it persists.

At @650, sourceweight1/anchor0.5/lr1e-6 measured Dice0.286453, its current best. It trails A1_lr1e-6 by0.001526 paired Dice (7 higher,23 tied,14 lower; mean Precision−0.001273, Recall−0.002069, volume−18.0), and the matched lr5e-6 B3 arm by0.028586 (12 higher,16 tied,16 lower; Precision−0.004520, Recall−0.037671, volume−316.1). Strong lesion remains Dice0.86513/1,252 voxels and tiny lesion0.39700/118. The slower arm continues to avoid the expansion pattern but has not exceeded the stable A1 baseline. Keep it active toward later checkpoints to determine whether it improves beyond A1 without the higher-rate collapse.

At @450, sourceweight3/anchor0.5/lr1e-6 measured Dice0.285794, almost equal to sourceweight1/anchor0.5/lr1e-6 (paired Δ+0.000129;12 higher,24 tied,8 lower; Precision−0.000094, Recall+0.000363, volume+4.7). It trails A1_lr1e-6 by0.000343 and the matched sourceweight3/lr5e-6 run by0.028897 Dice (12 higher,16 tied,16 lower; Precision−0.009669, Recall−0.039408, volume−335.8). Strong/tiny lesion Dice are0.86477/0.39689. No meaningful sourceweight3 advantage has emerged under lr1e-6 through450 visits.

At @700, sourceweight1/anchor0.5/lr1e-6 improved to Dice0.287953 (new best, +0.001500 vs @650), Precision0.359499, Recall0.346465 and mean volume2,331.7. It is still close to A1_lr1e-6 (paired Δ−0.000415;7 higher,26 tied,11 lower; Precision+0.000622, Recall−0.001138, volume−16.3). The strong case remains0.86513/1,252 voxels and the tiny lesion has recovered to0.41606/125. This confirms gradual adaptation beyond @650 without the earlier expansion warning. Continue.

At @500, sourceweight3/anchor0.5/lr1e-6 measured Dice0.285830, essentially the same as sourceweight1/anchor0.5/lr1e-6 (paired Δ−0.000053;9 higher,23 tied,12 lower; Precision−0.003397, Recall+0.000269, volume+5.7). It trailed A1_lr1e-6 by0.000446 and sourceweight3/anchor0.5/lr5e-6 by0.028394. Across five matched nodes @300–500, the sourceweight3-vs-sourceweight1 paired differences remained within ±0.00023 and showed no stable per-case or aggregate advantage. Stop on the ineffective gate after500 visits and preserve Best@500/Latest@500. This indicates the higher source-reliability coefficient adds no measurable benefit at the lower update rate.

### Dynamic-refresh follow-up planned after fixed-cache stability

GPU1 is reassigned to a one-cycle Student-snapshot Dynamic-hard refresh on top of the best stable update-rate baseline: sourceweight1, anchor0.5, lr1e-6, all other C4/B3 settings fixed, with `dynamic_hard.max_refresh_cycles=1`. The current low-LR fixed-cache run on GPU0 has remained stable through @700 and gradually improved. The new run starts independently from the same frozen VoxTell source initialization and will refresh only after full training-case coverage (observed at about visit374 in the fixed-cache run), then use that snapshot for the remainder of training. This follows the staged refresh direction in1.md and will test for quality improvement versus feedback-loop expansion.

At @750, sourceweight1/anchor0.5/lr1e-6 measured Dice0.288278, close to A1_lr1e-6 (paired Δ−0.000116;12 higher,23 tied,9 lower; Precision+0.001090, Recall−0.000939, volume−17.8). Strong case remains0.86436/1,254; the tiny lesion improves to0.42599/128 vs0.41379/141 for A1. Mean Dice increased0.000325 from @700 and no boundary expansion is evident. It has not yet surpassed A1 aggregate performance; continue into the later gradual-improvement regime.

The one-refresh dynamic arm completed its first post-source validation @50 at Dice0.283555/mIoU0.217651, exactly matching the fixed-cache sourceweight1/anchor0.5/lr1e-6 arm’s @50 predictions and metrics. It completed19 optimizer steps; refresh has not yet occurred because the training cases are not all covered. This is the expected pre-refresh control node; continue to the planned one-cycle cache update.

At @800, sourceweight1/anchor0.5/lr1e-6 measured Dice0.288394, slightly above A1_lr1e-6 (paired Δ+0.000101;11 higher,22 tied,11 lower; Precision+0.000416, Recall−0.000358, volume−15.1). Strong lesion is0.86398/1,255 and tiny lesion0.42105/136 versus0.41237/142 for A1. Mean Dice improved only0.000116 from @750. It is now essentially tied with A1, with slightly better tiny-lesion coverage; continue monitoring for meaningful sustained gains and stable boundaries.

At @100, the one-refresh arm remains exactly matched to the fixed-cache B3/anchor0.5/lr1e-6 control: all44 validation cases are tied, paired ΔDice0, and mean Precision/Recall/volume differences are0.0. `refresh_history` is still empty; training-case coverage has not yet met the refresh trigger. This confirms the pre-refresh equivalence; the next informative phase begins after all101 training cases are covered and the Student snapshot is built.

At @150, the dynamic-refresh arm remains exactly equal to the fixed-cache control: all44 cases tied, paired ΔDice0, no differences in mean Precision/Recall/volume or tracked lesion predictions. Only82/101 training cases have been covered since initialization; no Student snapshot refresh has been triggered. The refresh gate correctly waits for complete coverage. Continue until the scheduled refresh and evaluate afterward.

At @900, sourceweight1/anchor0.5/lr1e-6 measured Dice0.289126 and mIoU0.222162, a new best. Against A1_lr1e-6 it has a small paired advantage (+0.000122;10 higher,26 tied,8 lower), with mean Precision+0.000576, Recall−0.000349 and volume−16.2. Strong lesion is identical at0.86360/1,256; tiny lesion improves to0.40816/145 vs0.40000/151. This is a modest late gain over A1, with no strong-case deterioration; continue toward the 2,000-visit budget.


At @200, the one-refresh Student-snapshot arm is still in the pre-refresh phase (90/101 unique training cases covered; refresh history remains empty). Its validation predictions exactly match the fixed-cache sourceweight1/anchor0.5/lr1e-6 control at the same node across all44 cases: Dice, Precision, Recall and predicted voxel counts are identical (max absolute paired difference0). This confirms the matched implementation remains controlled through @200; post-refresh validations are still required before drawing conclusions about dynamic refresh.


At @950, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches a new best mean Dice0.289613 (mIoU0.222435), improving+0.000488 from @900. Against A1/lr1e-6 at the matched @950 node, paired ΔDice is+0.000010 (13 higher,19 tied,12 lower); mean Precision is+0.000305, Recall−0.000349 and predicted volume−16.3 voxels/case. Strong case0015575075 is exactly matched at Dice0.86245/1,259 voxels; tiny case0013586010 improves to0.41611/149 vs0.40523/157. This is a near-tie aggregate result with a small-lesion gain and stable volume; continue toward the 2,000-visit budget.


At @1,000, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured mean Dice0.289482/mIoU0.222248. Against A1/lr1e-6 at the matched node, paired ΔDice is−0.000458 (6 higher,23 tied,15 lower); mean Precision/Recall are−0.001251/−0.000934 and predicted volume is−20.0 voxels/case. Strong reference0015575075 is identical at Dice0.86093/1,263 voxels; tiny reference0013586010 remains modestly better at0.41333/151 vs0.40260/159. The aggregate result is essentially tied/slightly lower, with a small-lesion benefit but no clear overall superiority; continue the planned 2,000-visit run.

At @250, the one-refresh Student-snapshot arm remains exactly equal to the fixed-cache control across all44 validation cases (Dice, Precision, Recall, predicted voxel count; zero paired Dice difference). Cache coverage is96/101 training cases and refresh history is still empty. This is the final pre-refresh matched node so far; wait for full coverage and evaluate only after the snapshot update.


At @1,050, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.289444/mIoU0.222059. Against A1/lr1e-6 at the same node, paired ΔDice is−0.000864 (5 higher,16 tied,23 lower); Precision is+0.000701, Recall−0.001203 and predicted volume−21.8 voxels/case. The strong case is nearly matched (0.86055 vs0.86093 Dice;1,264 vs1,263 voxels), while the tiny lesion improves to0.41472/150 vs0.40129/160. This further supports stable low-volume behavior and small-lesion coverage but not aggregate superiority over A1; continue toward the fixed 2,000-visit budget.

At @300, the Student-snapshot arm still exactly matches the fixed-cache control across all44 validation cases. It has covered100/101 unique training cases since initialization and has not refreshed. This confirms pre-refresh equivalence through300; the final uncovered training case must be visited before the one scheduled refresh.


The Student-snapshot arm has not refreshed at @300 because coverage is intentionally measured under ordinary training sampling (`coverage_mode=false`), not forced into an unseen-case sweep. Its routing summary places all101 training cases in the High pool (Low=0), so the configured high-sampling probability falls back to uniform sampling over all cases with replacement. At @300, only `0006150559.nii.gz` remains unseen. Preserve this original sampling protocol; refresh will occur when that case is naturally selected and the complete-coverage gate fires.


At @350, the one-refresh Student-snapshot arm remains exactly matched to the fixed-cache control over all44 validation cases (Dice, Precision, Recall and predicted voxel counts identical). Coverage remains100/101; `0006150559.nii.gz` is the sole unseen case, so no refresh has occurred. This extends the pre-refresh matched control to350 visits; the next comparison becomes informative only after the full-coverage refresh.


At @1,100, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches Dice0.289741/mIoU0.222245. Against matched A1/lr1e-6, paired ΔDice is−0.000584 (9 higher,17 tied,18 lower); Precision is+0.001491, Recall−0.001192, and volume−25.3 voxels/case. The strong reference is slightly better at0.86017/1,265 vs0.85979/1,266, and the tiny lesion remains better at0.41060/153 vs0.39744/163. This remains a close aggregate comparison with restrained volume and improved reference-lesion behavior, without a stable mean-Dice win; continue toward @2,000.


The Student-snapshot arm reached complete training-case coverage at iteration374 (101/101) and began its single scheduled refresh using `teacher=student_snapshot`. Version1 cache construction is in progress; the refresh event is logged with the coverage trigger and is separate from validation. No post-refresh quality conclusion is available until the cache build finishes and later validation checkpoints are produced.


At @1,150, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.290313/mIoU0.222588. Against matched A1/lr1e-6, paired ΔDice is−0.000681 (6 higher,21 tied,17 lower); Precision/Recall differ by−0.000170/−0.001293 and predicted volume by−24.8 voxels/case. Strong case0015575075 is exactly matched at0.85979/1,266 voxels; tiny case0013586010 improves to0.40924/154 vs0.39617/164. Aggregate Dice remains close but lower than A1; volume and tiny-lesion behavior remain favorable, without an overall stable gain. Continue toward @2,000.


At @1,200, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.291222/mIoU0.223218. It is essentially tied with A1/lr1e-6 at the same node (paired ΔDice−0.000052;11 higher,17 tied,16 lower). Mean Precision/Recall differ by−0.001455/−0.000515 and predicted volume is−21.2 voxels/case. Strong case0015575075 is exactly matched (0.85979/1,266 voxels); the tiny lesion improves to0.41935/161 vs0.39490/165. This is the closest aggregate match so far with a clear tiny-lesion gain; continue to @2,000 for the fixed-budget conclusion.


At @1,250, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.291623/mIoU0.223496. Against matched A1/lr1e-6, paired ΔDice is−0.000558 (7 higher,20 tied,17 lower); Precision/Recall differ by−0.002210/−0.001242 and predicted volume by−28.3 voxels/case. Strong case0015575075 is exactly matched at0.86029/1,267 voxels, while tiny case0013586010 improves to0.42444/162 vs0.40752/170. The aggregate remains slightly below A1, with a persistent small-lesion benefit. Continue to @2,000 for final fixed-budget assessment.


At @1,300, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reached a new best Dice0.291879/mIoU0.223609. Against matched A1/lr1e-6, paired ΔDice is−0.000657 (8 higher,19 tied,17 lower); Precision/Recall differ by−0.001358/−0.001416 and predicted volume by−30.0 voxels/case. Strong case0015575075 is exactly matched at0.85991/1,268 voxels; tiny case0013586010 improves to0.42308/163 vs0.40994/173. Mean Dice remains slightly lower than A1 despite gradual improvement and consistent tiny-lesion gain; continue to fixed budget.


The one-cycle Student-snapshot refresh completed successfully at iteration374. Version1 metadata confirms `teacher_type=student_snapshot`, cache_version1, and101 cases; `refresh_history.json` records cycle1, trigger_iteration374, covered_cases101, and resets seen-case coverage for the post-refresh phase. The arm has resumed training with the refreshed cache. Compare its @400 and later validations to the fixed-cache control before judging refresh quality.


The first post-refresh validation at @400 is nearly unchanged from the matched fixed-cache arm: Student-snapshot mean Dice0.285025 vs0.285120, paired Δ−0.000095 (5 higher,31 tied,8 lower); mean Precision/Recall differences are−0.000127/−0.000108 and volume−0.32 voxels/case. The refresh occurred at @374, so this node is only26 training visits after the new cache became active; continue multiple post-refresh nodes before judging efficacy.

At @1,350, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.292089/mIoU0.223782. Against matched A1/lr1e-6, paired ΔDice is−0.000585 (7 higher,19 tied,18 lower); Precision/Recall differ by−0.002152/−0.001401 and predicted volume by−27.9 voxels/case. Strong case0015575075 remains exactly matched (0.85991/1,268 voxels); tiny case0013586010 improves to0.42038/165 vs0.40615/176. Mean Dice is slightly lower while the reference small lesion continues to benefit. Continue toward @2,000.


At @450, 76 visits after the Student-snapshot cache refresh at @374, the dynamic arm remains nearly identical to fixed cache: mean Dice0.285655 vs0.285665, paired Δ−0.000010 (5 higher,32 tied,7 lower); Precision/Recall differences are+0.000050/−0.000030 and prediction volume−0.02 voxels/case. Two post-refresh nodes (@400 and @450) show no meaningful aggregate shift or immediate instability; continue to later nodes to assess whether the refreshed targets produce delayed effects.


At @1,400, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.292694/mIoU0.224120. Against A1/lr1e-6, paired ΔDice is−0.000110 (9 higher,18 tied,17 lower); Precision/Recall differ by−0.000139/−0.001146 and predicted volume by−27.9 voxels/case. Strong case0015575075 is matched at0.85991/1,268 voxels; tiny case0013586010 improves to0.42540/166 vs0.40491/177. Overall performance is effectively tied at this node, with a strong small-lesion difference.


At @500,126 visits after Student-snapshot refresh, the dynamic arm is still almost identical to fixed cache: mean Dice0.285836 vs0.285883, paired Δ−0.000047 (4 higher,33 tied,7 lower); mean Precision/Recall differ by−0.000044/−0.000035 and predicted volume by−0.61 voxels/case. Together with @400/@450, three early post-refresh nodes show no practically meaningful change or degradation so far. Continue to later matched nodes and the fixed budget before concluding whether the single refresh is beneficial.


At @1,450, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.293020/mIoU0.224257. Against matched A1/lr1e-6, paired ΔDice is−0.000177 (9 higher,18 tied,17 lower); Precision/Recall differ by−0.000918/−0.001410 and predicted volume by−30.2 voxels/case. Strong case0015575075 remains identical at0.85991/1,268 voxels; tiny case0013586010 improves to0.42271/168 vs0.40729/180. Aggregate Dice is nearly tied and slightly lower; small-lesion gain persists.


At @550,176 visits after refresh, the Student-snapshot arm remains nearly matched to fixed cache: Dice0.285974 vs0.286042, paired Δ−0.000068 (3 higher,31 tied,10 lower); Precision/Recall differ by−0.000058/−0.000080 and volume+0.02 voxels/case. The single refresh has not produced a meaningful aggregate shift through three post-refresh validations.

At @1,500, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches Dice0.293998/mIoU0.224778 and, for the first time, modestly exceeds matched A1/lr1e-6 (paired Δ+0.000336;8 higher,18 tied,18 lower). Precision is+0.000391, Recall−0.000913, and volume−29.8 voxels/case. The strong reference is identical at0.85953/1,269 voxels, while tiny case0013586010 improves to0.42138/169 vs0.40606/181. Continue to @2,000 to determine whether the aggregate gain persists.


At @1,550, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 measured Dice0.294957/mIoU0.225332 and now exceeds matched A1/lr1e-6 by paired+0.000661 (8 higher,18 tied,18 lower). Precision/Recall differences are−0.000831/−0.000507 and predicted volume−28.6 voxels/case. Strong reference0015575075 remains identical at0.85953/1,269 voxels; tiny reference0013586010 improves to0.41615/173 vs0.40361/183. This is the second consecutive positive aggregate node after @1,500; continue toward @2,000 to test persistence.


At @600,226 visits after the refresh, the Student-snapshot arm has a small positive paired difference vs fixed cache: Dice0.286161 vs0.286050, Δ+0.000111 (6 higher,32 tied,6 lower); Precision/Recall differ by+0.000066/+0.000126 and volume−0.25 voxels/case. The magnitude is small and follows near-zero differences at @400/@450/@500/@550; continue subsequent nodes before deciding whether this is a stable refresh benefit.


At @1,600, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reached a new best Dice0.295864/mIoU0.225879 and is +0.001145 above matched A1/lr1e-6 (9 higher,16 tied,19 lower). Precision/Recall differ by−0.000076/−0.000328, and predicted volume is−29.6 voxels/case. The strong case is slightly better at0.85953/1,269 vs0.85915/1,270; tiny case0013586010 improves to0.41975/175 vs0.40120/185. This is the third consecutive matched validation node above A1 (@1,500–1,600); continue to the fixed2,000 budget to test if the gain holds.

At @650, 276 training visits after the single Student-snapshot refresh at @374, the dynamic arm remains nearly equal to the fixed-cache control: mean Dice0.286359 vs0.286453, paired Δ−0.000094 (6 higher,28 tied,10 lower); mean IoU differs by−0.000054, Precision by+0.000132, Recall by−0.000236, and predicted volume by−1.34 voxels/case. This is the fifth post-refresh matched node and remains a practically negligible shift; no stable refresh benefit is evident through @650. Continue the planned dynamic arm and fixed-cache run toward their 2,000-visit budgets.

At @1,650, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches mean Dice0.297069/mIoU0.226521. Against matched A1/lr1e-6 it has paired ΔDice+0.001559 (8 higher,16 tied,20 lower); Precision is+0.001188, Recall−0.000098, and predicted volume−28.1 voxels/case. The aggregate gain has now persisted for four consecutive nodes (@1,500–1,650), with restrained predicted volume and nearly unchanged recall. This is the clearest sustained positive signal so far, though the per-case wins remain fewer than losses and the mean gain is modest; continue to @2,000 before deciding.

At @700,326 visits after the Student-snapshot refresh, the dynamic arm remains close to the fixed-cache control: mean Dice0.287660 vs0.287953, paired Δ−0.000293 (3 higher,29 tied,12 lower); mean IoU differs by−0.000274, Precision by−0.000097, Recall by−0.000290, and predicted volume by−0.86 voxels/case. Across seven post-refresh matched nodes (@400–700), differences remain very small and have not shown a persistent positive direction. No measurable refresh benefit is established so far.

At @1,700, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches mean Dice0.298431/mIoU0.227403. Against matched A1/lr1e-6, paired ΔDice is+0.001205 (8 higher,16 tied,20 lower); mean Precision/Recall differ by−0.000123/−0.000219 and predicted volume by−29.6 voxels/case. The aggregate advantage remains positive for five consecutive nodes (@1,500–1,700), but continues to reflect a modest mean difference with fewer per-case wins than losses. Retain the run through @2,000 for the planned fixed-budget comparison.

At @1,750, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches mean Dice0.299609/mIoU0.228165. Against matched A1/lr1e-6, paired ΔDice remains positive but narrows to+0.000467 (8 higher,17 tied,19 lower); Precision is+0.000269, Recall−0.000784 and predicted volume−35.0 voxels/case. The run has now stayed above A1 for six consecutive nodes (@1,500–1,750), although the node-wise advantage is small and per-case wins remain fewer than losses.

At @750,376 visits after the Student-snapshot refresh, the dynamic arm remains practically equal to fixed cache: mean Dice0.288224 vs0.288278, paired Δ−0.000054 (4 higher,29 tied,11 lower); mean IoU differs by−0.000049, Precision by−0.000077, Recall by+0.000006, and predicted volume by+0.50 voxels/case. Across eight post-refresh matched nodes (@400–750), there is still no measurable benefit from the single refresh.

At @1,800, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches mean Dice0.299937/mIoU0.228374. Against matched A1/lr1e-6, paired ΔDice is+0.000511 (9 higher,15 tied,20 lower); Precision differs by+0.000029, Recall by−0.000733 and predicted volume by−35.1 voxels/case. This is the seventh consecutive positive aggregate node from @1,500 through @1,800; the gain remains modest, with slightly lower recall and restrained volume.

At @800,426 visits after the Student-snapshot refresh, the dynamic arm remains effectively indistinguishable from fixed cache: mean Dice0.288353 vs0.288394, paired Δ−0.000041 (7 higher,28 tied,9 lower); mean IoU differs by−0.000024, Precision by−0.000073, Recall by+0.000040, and predicted volume by+0.52 voxels/case. Across nine post-refresh nodes (@400–800), the single refresh continues to show no measurable effect.

At @1,850, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches mean Dice0.300604/mIoU0.228822. Against matched A1/lr1e-6, paired ΔDice is+0.001049 (9 higher,15 tied,20 lower); Precision/Recall differ by−0.000859/−0.000272 and predicted volume by−35.3 voxels/case. This is the eighth consecutive positive aggregate node (@1,500–1,850), with restrained volume; precision and recall are slightly below A1 at this node.

At @850,476 visits after the Student-snapshot refresh, the dynamic arm has a tiny positive difference from fixed cache: mean Dice0.288752 vs0.288647, paired Δ+0.000106 (9 higher,28 tied,7 lower); mean IoU differs by+0.000108, Precision by−0.000021, Recall by+0.000158 and predicted volume by+1.20 voxels/case. This isolated small positive node follows eight near-zero nodes and does not establish a stable refresh benefit.

At @900,526 visits after the Student-snapshot refresh, the dynamic arm again has a small positive paired difference vs fixed cache: mean Dice0.289314 vs0.289126, Δ+0.000189 (9 higher,30 tied,5 lower); mean IoU differs by+0.000172, Precision by−0.000069, Recall by+0.000340 and predicted volume by+1.30 voxels/case. Two consecutive positive nodes (@850/@900) follow nine mostly near-zero nodes; this remains too small and too short a sequence to establish a stable refresh effect.

At @1,900, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches mean Dice0.301424/mIoU0.229305. Against matched A1/lr1e-6, paired ΔDice is+0.001750 (10 higher,17 tied,17 lower); Precision/Recall differ by−0.000130/+0.000405 and predicted volume by−32.3 voxels/case. This is the ninth consecutive positive aggregate node (@1,500–1,900), and the largest of this late sequence; retain the fixed-budget endpoint for confirmation.

At @1,950, fixed-cache B3/sourceweight1/anchor0.5/lr1e-6 reaches mean Dice0.302087/mIoU0.229707. Against matched A1/lr1e-6, paired ΔDice is+0.001494 (10 higher,14 tied,20 lower); Precision/Recall differ by−0.000574/+0.000168 and predicted volume by−34.1 voxels/case. This is the tenth consecutive positive aggregate node (@1,500–1,950), with a modest aggregate gain and slightly lower volume. The @2,000 result remains the scheduled fixed-budget decision point.

At @950,576 visits after the Student-snapshot refresh, the dynamic arm is nearly tied with fixed cache: mean Dice0.289671 vs0.289613, paired Δ+0.000057 (11 higher,25 tied,8 lower); mean IoU differs by+0.000044, Precision by−0.004701, Recall by+0.000129, and predicted volume by+2.09 voxels/case. The effect is negligible in Dice and comes with lower Precision; it does not establish refresh utility.

### Fixed-cache C4/B3 final budget result

The fixed-cache sourceweight1/anchor0.5/lr1e-6 arm completed the full2,000 case visits and940 optimizer steps. Its final and best checkpoint is @2,000: mean Dice0.302224, mIoU0.229825, Precision0.369208, Recall0.364206, mean predicted volume2,500.9 voxels/case and11/44 empty predictions. The last parameter update norm is0.000451, cumulative update norm0.449, and source-relative parameter drift0.401. It completed without a collapse gate and achieved gradual late improvement, but remains well below the1.md engineering target Dice>0.38.

Against independently initialized A1/lr1e-6 at the matched @2,000 budget (953 optimizer steps), paired mean Dice is+0.001047 (10 cases higher,15 tied,19 lower); mIoU is+0.000620, Precision−0.001201, Recall−0.000473, and predicted volume−40.2 voxels/case. Both arms have11 empty predictions. The aggregate improvement is small and comes with slightly lower Precision/Recall; it should be treated as a modest stable-training result, not a clear broad quality improvement.

By initial Dice strata on the44-case evaluation cohort, C4/B3 vs A1 changes paired mean Dice by+0.003075 in the initial<0.1 group (22 cases;4 higher,13 tied,5 lower),+0.000142 in the0.1–0.5 group (10;3 higher,2 tied,5 lower), and−0.001915 in the>0.5 group (12;3 higher,0 tied,9 lower). Thus the small overall gain is concentrated in initially poor cases, while initially strong cases lose a small amount on average. These repeated comparisons remain exploratory on the historical cohort, not an independent test.

For the matched @2,000 C4/B3-vs-A1 per-case Dice differences, a paired case bootstrap (100,000 resamples, seed42) gives mean Δ+0.001047 with95% percentile CI[−0.002109,+0.004878]. The interval includes zero, so the modest point estimate does not establish a reliable quality improvement on the44-case cohort.

### A2 low-rate batch-4 follow-up

After the original A2 batch-4/lr5e-6 arm reached a best mean Dice0.319566 at @1,700 but showed a collapse-gate trajectory by @1,800, a mechanism-focused stability follow-up was launched on GPU0: keep the A2 M3-discount, four-cases-per-optimizer-step accumulation, sampling, losses, fixed version0 source cache, and 2,000 case-visit budget unchanged; reduce only the learning rate to1e-6, already shown to complete the full budget without collapse in A1 and C4/B3. It starts from an independent VoxTell initialization and uses a hard-linked copy of the completed A1/lr1e-6 frozen-source cache with independent metadata. The detached supervisor resumes from `latest.pt` after unexpected worker exit. At this report update it has reached @40; no post-start validation result is available yet. Compare both at the same2,000 case visits and at a matched optimizer-step budget because batch-4 reduces optimizer steps.

At @1,000, the refreshed arm is again only slightly above fixed cache: mean Dice0.289672 vs0.289482, paired Δ+0.000190 (9 higher,30 tied,5 lower); mean IoU/Precision/Recall differ by+0.000142/+0.001274/+0.000197 and predicted volume by+0.66 voxels/case.

At @1,050, the difference narrows to Dice0.289517 vs0.289444, paired Δ+0.000073 (8 higher,26 tied,10 lower); mean IoU differs by+0.000125, Precision by−0.001865, Recall by−0.000074 and predicted volume by−1.00 voxel/case. From @850 through @1,050, four consecutive nodes have small positive Dice differences (roughly+0.00006 to+0.00019), still negligible relative to per-case variability and not a practical refresh gain.

At @1,100, the refreshed arm and fixed-cache control are effectively tied: mean Dice0.289738 vs0.289741, paired Δ−0.000003 (7 higher,28 tied,9 lower); mean IoU/Precision/Recall differ by−0.000011/−0.002348/−0.000029 and predicted volume by+0.20 voxels/case. Across all15 matched post-refresh nodes from @400 through @1,100, the mean of the node-level paired Dice differences is+0.0000014; six nodes are positive and nine negative. This supports the conclusion that one Student-snapshot refresh has no practical aggregate effect on this protocol.

The A2 low-rate follow-up has passed @200 with42 optimizer steps; mean Dice is0.284104 and mIoU0.218043, Precision0.368748, Recall0.337537. At the same @200 case-visit node it is−0.000294 paired Dice vs A1/lr1e-6 (9 higher,24 tied,11 lower) and−0.002311 vs the earlier A2/lr5e-6 arm (14 higher,14 tied,16 lower). These early values are not a stopping signal; the planned test is whether the lower update rate and batch-4 gradient estimate remain stable and improve later without the A2 collapse trajectory.

At @1,200, the refreshed arm is slightly above fixed cache: mean Dice0.291502 vs0.291222, paired Δ+0.000280 (10 higher,25 tied,9 lower); mean IoU/Precision/Recall differ by+0.000165/+0.000401/+0.000258 and predicted volume by+0.41 voxels/case. Across all17 matched post-refresh nodes from @400–1,200, the node-level paired Dice differences average+0.000016; seven are positive and ten negative. Even with this small latest positive node, the cumulative effect remains practically negligible.

At @300, A2/batch4/lr1e-6 reaches mean Dice0.284343/mIoU0.218291, Precision0.368204, Recall0.338274, mean predicted volume2,245.3 voxels/case, and13/44 empty predictions after67 optimizer steps. It is−0.000341 paired Dice vs A1/lr1e-6 at the same case-visit node (12 higher,19 tied,13 lower) and−0.005121 vs the previous A2/lr5e-6 arm (15 higher,12 tied,17 lower). This is an early, restrained-volume checkpoint with no aggregate gain yet; continue toward later checkpoints and the fixed2,000-visit budget.

At @1,250, the refreshed arm remains close to fixed cache: mean Dice0.291783 vs0.291623, paired Δ+0.000160 (12 higher,26 tied,6 lower); mean IoU/Precision/Recall differ by+0.000104/+0.000396/+0.000125 and predicted volume by+0.52 voxels/case. Across18 matched post-refresh nodes through @1,250, the mean checkpoint-level Dice difference is+0.000024 (8 positive,10 negative), still negligible.

At @1,300, the refreshed arm is only+0.000111 above fixed cache in mean Dice (0.291990 vs0.291879;11 higher,26 tied,7 lower); mean IoU/Precision/Recall differ by+0.000085/−0.000339/+0.000066 and predicted volume by+0.09 voxels/case. Across19 matched post-refresh nodes through @1,300, the mean checkpoint-level Dice difference is+0.000029, with nine positive and ten negative nodes; the interpretation remains no practical refresh effect.

At @400, A2/batch4/lr1e-6 has mean Dice0.284227/mIoU0.218294, Precision0.367037, Recall0.339122,13/44 empty predictions and92 optimizer steps. Its paired Dice is−0.001648 vs A1/lr1e-6 and−0.009662 vs the earlier A2/lr5e-6 run at the same case-visit node. Mean predicted volume remains2,255.6 voxels/case. This early checkpoint is stable but below both references; keep the scheduled budget because the point of this follow-up is to test later stability under the reduced update rate.

At @1,350, the refreshed arm is+0.000191 in mean Dice vs fixed cache (0.292281 vs0.292089;8 higher,28 tied,8 lower); mean IoU/Precision/Recall differ by+0.000109/−0.000073/+0.000111 and predicted volume by+0.98 voxels/case. Across20 matched post-refresh nodes through @1,350, the mean checkpoint-level Dice difference is+0.000037 with ten positive and ten negative nodes, still a negligible and directionally balanced effect.

At @500, A2/batch4/lr1e-6 improves to mean Dice0.284776/mIoU0.218609, Precision0.366724, Recall0.340113, mean volume2,264.9 voxels/case,13 empty predictions, and117 optimizer steps. This is+0.000549 from @400, but still−0.001500 paired Dice vs A1/lr1e-6 (15 higher,16 tied,13 lower) and−0.013827 vs the old A2/lr5e-6 arm (16 higher,11 tied,17 lower) at matched visits. No collapse signal; continue.

At @1,400, the refreshed arm is+0.000171 in mean Dice vs fixed cache (0.292865 vs0.292694;8 higher,27 tied,9 lower); mean IoU/Precision/Recall differ by+0.000084/−0.001398/+0.000141 and predicted volume by+1.75 voxels/case. Across21 matched post-refresh nodes through @1,400, the mean checkpoint-level Dice difference is+0.000043 (11 positive,10 negative), still a negligible effect.

At @1,450, the refreshed arm has a small positive difference from fixed cache: mean Dice0.293542 vs0.293020, paired Δ+0.000523 (11 higher,22 tied,11 lower); mean IoU/Precision/Recall differ by+0.000212/+0.000443/+0.000607 and predicted volume by+3.05 voxels/case. Across22 post-refresh nodes through @1,450, mean checkpoint-level Dice difference is+0.000065 (12 positive,10 negative); even this larger node-level difference is small relative to per-case variation and is not a reliable quality gain.

At @600, A2/batch4/lr1e-6 improves to mean Dice0.285372/mIoU0.219106, Precision0.362139, Recall0.341155, mean volume2,276.8 voxels/case,13 empty predictions and142 optimizer steps. This is+0.000596 from @500, and remains−0.000898 paired Dice vs A1/lr1e-6 (18 higher,13 tied,13 lower) and−0.018466 vs the earlier A2/lr5e-6 run at matched visits; predicted volume is48.5 voxels/case below A1. The trajectory remains noncollapsed; continue to later budget nodes.

At @1,500, the refreshed arm is+0.000652 in mean Dice vs fixed cache (0.294651 vs0.293998;13 higher,21 tied,10 lower); mean IoU/Precision/Recall differ by+0.000333/+0.000389/+0.000588 and predicted volume by+4.27 voxels/case. Across23 matched post-refresh nodes through @1,500, the mean checkpoint-level Dice difference is+0.000091 (13 positive,10 negative). This remains a small, unstable difference and does not change the no-practical-benefit conclusion.

At @1,550, the refreshed arm reaches mean Dice0.296121 vs fixed cache0.294957, paired Δ+0.001164 (14 higher,20 tied,10 lower); mean IoU/Precision/Recall differ by+0.000700/+0.001403/+0.000956 and predicted volume by+5.73 voxels/case. Across24 matched post-refresh nodes, the checkpoint-level average Δ is+0.000135 (14 positive,10 negative). Four nodes since @1,400 have moved positive and the per-node differences are increasing, so retain the run through @2,000 to check whether this delayed small gain persists; it is not yet a stable or large practical benefit.

At @700, A2/batch4/lr1e-6 reaches mean Dice0.286002/mIoU0.219659, Precision0.361990, Recall0.342362, mean volume2,289.1 voxels/case,13 empty predictions and167 optimizer steps. It improves+0.000630 from @600, while remaining−0.002366 paired Dice vs A1/lr1e-6 (14 higher,13 tied,17 lower) and−0.021853 vs the earlier A2/lr5e-6 arm. The case-visit trajectory remains stable with no broad volume expansion; continue for later behavior.

At @1,600, the refreshed arm remains above fixed cache: mean Dice0.297037 vs0.295864, paired Δ+0.001174 (9 higher,23 tied,12 lower); mean IoU/Precision/Recall differ by+0.000631/+0.000795/+0.000898 and predicted volume by+5.34 voxels/case. The positive sequence has continued for five nodes (@1,400–1,600). Across25 post-refresh checkpoints, mean node-level ΔDice is+0.000177 (15 positive,10 negative). This is now a consistent but still small delayed effect; verify it through @2,000 before deciding whether it merits retention.

At @800, A2/batch4/lr1e-6 reaches mean Dice0.286138/mIoU0.219780, Precision0.358138, Recall0.343318, mean volume2,302.9 voxels/case,13 empty predictions and192 optimizer steps. It is+0.000136 from @700 but remains−0.002155 paired Dice vs A1/lr1e-6 (17 higher,12 tied,15 lower) and−0.023478 vs the earlier A2/lr5e-6 arm at the same visits. No collapse signal; continue.

At @1,650, the refreshed arm remains+0.001191 in mean Dice vs fixed cache (0.298260 vs0.297069;13 higher,23 tied,8 lower); mean IoU/Precision/Recall differ by+0.000817/+0.000596/+0.000946 and predicted volume by+4.16 voxels/case. This is six consecutive positive checkpoints from @1,400 through @1,650. Across26 matched post-refresh nodes, the mean checkpoint-level ΔDice is+0.000216 (16 positive,10 negative). The delayed gain is persistent but remains small; the fixed-budget endpoint is still needed.


At @1,700, the one-cycle Student-snapshot arm records mean Dice0.299132 vs0.298431 for matched fixed cache, paired Δ+0.000700 (15 higher,22 tied,7 lower). Mean IoU differs by+0.000438, Precision by+0.000166, Recall by+0.000703, and predicted volume by+3.80 voxels/case. After 27 post-refresh matched nodes (@400–1,700), the mean checkpoint-level paired Dice difference is+0.000234 (17 positive,10 negative). The latest advantage has narrowed from+0.001191 at @1,650; the delayed positive run remains modest and variable. Continue both arms to the planned @2,000 endpoint before assessing whether the effect warrants retention.


At @900, A2/batch4/lr1e-6 reaches mean Dice0.286327/mIoU0.219975, Precision0.357501, Recall0.344130, after217 optimizer steps; cumulative update norm is0.1374 and source-relative drift0.1303. Mean predicted volume is73.95 voxels/case below matched A1/lr1e-6. Paired Dice is−0.002676 vs A1 (12 higher,16 tied,16 lower), and−0.024487 vs the earlier A2/lr5e-6 arm (13 higher,16 tied,15 lower); volume is337.1 voxels/case lower than old A2/lr5e-6. This is a stable, volume-restrained but lower-performing intermediate point; keep the preplanned case-visit budget and report the reduced optimizer-step count separately.


At @1,750, the Student-snapshot arm has mean Dice0.300527 vs0.299609 for fixed cache, paired Δ+0.000918 (15 higher,22 tied,7 lower). Mean IoU differs by+0.000636, Precision by−0.000994, Recall by+0.001065, and predicted volume by+5.34 voxels/case. Across28 post-refresh checkpoints (@400–1,750), mean node-level paired Dice Δ is+0.000258 (18 positive,10 negative). The gain has risen again after narrowing at @1,700; precision is lower, while recall is higher. Effect remains modest, so retain the planned @2,000 endpoint.


At @1,800, the Student-snapshot arm measures Dice0.300653 vs0.299937 for fixed cache, paired Δ+0.000716 (13 higher,25 tied,6 lower). Mean IoU differs by+0.000502, Precision by−0.000869, Recall by+0.000827, and predicted volume by+5.25 voxels/case. Across29 post-refresh nodes (@400–1,800), mean node-level paired Dice Δ is+0.000274 (19 positive,10 negative). Aggregate Dice remains slightly positive while precision remains lower and recall higher; the effect is modest, so complete the remaining @1,850–2,000 validations.


At @1,000, A2/batch4/lr1e-6 improves to Dice0.287009/mIoU0.220532, Precision0.357079 and Recall0.345587 after242 optimizer steps. Cumulative update norm is0.1492 and source-relative drift0.1413. Paired Dice is−0.002931 vs A1/lr1e-6 (12 higher,16 tied,16 lower) and−0.026171 vs the old A2/lr5e-6 arm (15 higher,15 tied,14 lower); mean predicted volume is79.8 voxels/case below A1 and371.7 below old A2. This extends the stable but lower-performing, restrained-volume trajectory; continue to the planned2,000 visits, then compare at both equal case visits and approximately matched optimizer steps.


### Next queued mechanism: ROI-calibrated PE uncertainty support

The C4/B3 runs are stable but remain near Dice0.30. The training summary for B3 shows mean `low_strategy_supported_fraction` around0.00055, while the fixed PE audit found near-saturated reliability inside liver ROI. Thus the intended local Low strategy receives support on only about0.05% of voxels, despite the rest of B3 target fusion and source anchoring being active. The next formal arm is queued as `C5_B3_pe_rankcal_top10_lr1e-6`: it keeps the matched fixed-cache C4/B3/anchor0.5 configuration, independent VoxTell initialization, optimizer and losses; it transforms only fixed PE reliability within each ROI using the per-case 90th-percentile uncertainty cutoff; voxels strictly above the cutoff receive continuous weights up to one and exact ties at the cutoff remain zero. ROI bounds come from cache metadata; padding remains excluded; no GT is used. A CPU-only audit of all101 fixed maps finds positive calibrated support on2.17% of pooled ROI voxels (median0.44% per case, range0.003%–10.0%) because the PE maps contain many tied/saturated values. This is a threshold on the uncertainty distribution, not a guarantee that exactly10% of voxels receive nonzero support. A detached watcher waits for the current Student-snapshot arm to complete @2,000, then starts C5 on the freed GPU and resumes from `latest.pt` if needed. This is a mechanism-based test of uncertainty-map saturation, not a threshold sweep.


At @1,850, the Student-snapshot arm reaches Dice0.300869 vs0.300604 for fixed cache, paired Δ+0.000265 (10 higher,23 tied,11 lower). Mean IoU differs by+0.000154, Precision by−0.000121, Recall by+0.000389, and predicted volume by+3.43 voxels/case. Across30 post-refresh nodes (@400–1,850), mean checkpoint-level paired Dice Δ is+0.000274 (20 positive,10 negative). The latest difference is nearly tied despite a positive cumulative average; this supports only a small, inconsistent refresh effect pending the final @2,000 checkpoint. Against matched A1/lr1e-6 at @1,850, the refreshed arm is +0.001314 paired Dice (8 higher,19 tied,17 lower), with Precision−0.000981, Recall+0.000117 and mean volume−31.9 voxels/case; the matched fixed-cache control is +0.001049 vs A1, so most of the observed gain is already present without refreshing.


At @1,100, A2/batch4/lr1e-6 reaches Dice0.288406/mIoU0.221486, Precision0.359063, Recall0.347343, after267 optimizer steps. Cumulative update norm is0.1654 and source-relative drift0.1567. Paired Dice is−0.001919 vs matched A1/lr1e-6 (13 higher,17 tied,14 lower) and−0.027485 vs the old A2/lr5e-6 arm (15 higher,15 tied,14 lower); mean predicted volume remains80.9 voxels/case below A1. The slow positive trajectory has no collapse signal, but still trails the single-case-batch baseline; continue to the fixed budget and optimizer-step-matched comparison.


At @1,900, the Student-snapshot arm reaches mean Dice0.301762/mIoU0.229563. Against fixed cache, paired ΔDice is+0.000339 (12 higher,25 tied,7 lower); Precision differs by−0.000415, Recall by+0.000416 and predicted volume by+4.59 voxels/case. Across31 post-refresh nodes (@400–1,900), the mean node-level paired Dice Δ is+0.000276 (21 positive,10 negative). Against matched A1/lr1e-6, Dice is+0.002089 (9 higher,20 tied,15 lower), while Precision is−0.000545, Recall+0.000820 and volume−27.7 voxels/case. The fixed-cache control already provides most of that gain; retain the planned final checkpoint for the refresh-specific decision.


#### A2 versus A1 at a near-matched optimizer-step budget

Because four-case accumulation produces about half as many optimizer steps per case visit as the two-case A1 control, compare A2@800/900/1,000/1,100 with A1@400/450/500/550, respectively. The successful update counts are192/217/242/267 for A2 and188/212/237/260 for A1. Paired Dice differences on the same44 evaluation cases are+0.000263/+0.000190/+0.000733/+0.002102 (A2 higher/tied/lower counts:12/23/9,14/23/7,16/20/8,17/20/7). At the latest close-step node, mIoU/Precision/Recall differences are+0.001541/+0.001754/+0.003215 and predicted volume is+23.7 voxels/case. This near-matched-step comparison suggests the batch-4 arm's extra case exposure per update may help, even though it lags A1 at equal case visits. It remains exploratory: the A1 and A2 runs are separate training trajectories, not replicated seeds.


At @1,950, the Student-snapshot arm reaches Dice0.302433/mIoU0.229986. Against fixed cache, paired ΔDice is+0.000346 (11 higher,25 tied,8 lower), with Precision−0.000807, Recall+0.000430 and predicted volume+4.20 voxels/case. Across32 post-refresh nodes (@400–1,950), mean node-level paired Δ is+0.000278 (22 positive,10 negative). Against A1/lr1e-6, paired Dice is+0.001840 (9 higher,18 tied,17 lower); Precision is−0.001382 and volume−29.9 voxels/case. The refresh-specific difference remains far smaller than the full B3-vs-A1 difference; wait for the @2,000 endpoint and paired bootstrap before concluding.


At @1,200, A2/batch4/lr1e-6 measures Dice0.288750/mIoU0.221824, Precision0.358438, Recall0.348401 after291 optimizer steps; cumulative update norm0.1793 and source-relative drift0.1698. At equal case visits it is−0.002524 paired Dice vs A1/lr1e-6 (12 higher,18 tied,14 lower), but at a near-matched optimizer-step budget it is+0.002481 vs A1@600 (291 vs285 steps;18 higher,18 tied,8 lower), with Precision/Recall +0.001612/+0.003804 and volume+30.6 voxels/case. The emerging matched-step benefit persists through the fourth comparison node (@800–1,200), while more exposure is required to achieve the same case-visit budget.


### C4/B3 one-cycle Student-snapshot refresh: final @2,000 result

The refresh arm completed2,000 case visits with941 optimizer steps. Final Dice is0.302773, mIoU0.230227, Precision0.369116, Recall0.364821, mean predicted volume2,506.0 voxels/case and11/44 empty predictions. Cumulative update path is0.45198 and source-relative LoRA drift0.40460. One Student-snapshot cache refresh occurred at visit374 after all101 training cases had been covered; there was no GT involvement.

Against the matched fixed-cache C4/B3/anchor0.5/lr1e-6 control (also2,000 visits,940 steps), paired Dice improves by+0.000549 (12 higher,23 tied,9 lower); mIoU+0.000402, Precision−0.000093, Recall+0.000615 and volume+5.14 voxels/case. A paired case bootstrap over the44 historical evaluation cases (100,000 resamples, seed42) gives95% CI[+0.000067,+0.001233], excluding zero. The size is nevertheless very small and remains exploratory on the repeatedly examined cohort. Against A1/lr1e-6, paired Dice is+0.001596 (9 higher,19 tied,16 lower), with bootstrap95% CI[−0.001770,+0.005911], which includes zero. Initial-Dice strata versus A1 are+0.003941 for<0.1 (22 cases),+0.000542 for0.1–0.5 (10), and−0.001823 for>0.5 (12): improvements are concentrated in initially poor cases while strong cases remain slightly worse.

Across31 post-refresh validation nodes from @400 through @1,950, refresh-specific paired node differences averaged+0.000278; the final @2,000 case-bootstrap result confirms a small positive point estimate over fixed cache, but does not support a large practical effect. Retain the fixed-cache C4/B3 recipe as the simpler stable baseline and treat the one-refresh arm as a modest exploratory improvement. The next C5 PE calibration arm has now started on GPU1 after this endpoint. Its @0 predictions exactly match the fixed-cache C4/B3 control across all44 cases (Dice and predicted volume maximum paired differences both0), confirming that the changed weighting begins only during adaptation.


C5 initial state and first matched training visits: @0 predictions exactly equal the fixed-cache control. At @20, both runs reach the same sampled case; C5 reports high/low gradient norms5.201/0.000893 and update/drift norms0.000432/0.001685, versus fixed-cache control5.247/0.003156 and0.000434/0.001693 for that same case. The calibrated map has not increased effective Low-gradient magnitude at this first matched sample. C5 has logged four non-finite Low and six non-finite High gradient events through20 visits (duplicate log lines counted once); updates continue and parameter drift remains small. This early point is not a stop criterion; monitor the @50 support and metric node before judging the intervention.


At @1,300, A2/batch4/lr1e-6 reaches Dice0.288833/mIoU0.221897, Precision0.357561, Recall0.349382 after316 optimizer steps; cumulative update norm0.1900 and source-relative drift0.1792. Paired Dice at equal case visits is−0.003703 vs A1/lr1e-6 (12 higher,18 tied,14 lower), and−0.025898 vs old A2/lr5e-6 (15 higher,16 tied,13 lower); mean volume is87.6 voxels/case below A1 and634.9 below the old high-rate batch-4 arm. The batch-4/lr1e-6 run remains stable but its equal-visit quality is not catching A1 so far; preserve the full-budget comparison and avoid interpreting iteration count as optimizer-step equivalence.


At C5 @50, validation Dice is0.283577 versus0.283555 for fixed-cache C4/B3, paired Δ+0.000022 (5 higher,34 tied,5 lower); Precision/Recall differ by−0.000018/+0.000042 and predicted volume by−0.27 voxels/case. After19 optimizer steps, the training summary reports local Low support0.000455 and mean Low weight0.0000755, close to or below the raw-PE C4/B3 full-run levels (~0.000535 support, ~0.000086 mean weight), despite the cache-wide upper-tail calibration audit. The selected training patches may not overlap the calibrated uncertain voxels. Non-finite gradient counts through @50 are High7/Low4; update norm and drift remain small, with no collapse. This first node shows no practical gain; continue several planned validations to test support and quality before applying the ineffectiveness gate.


### PE map calibration audit and next transform

A CPU-only audit of all101 fixed maps in their metadata-defined ROIs shows the q90 calibration is nearly identity for this smooth, numerically saturated uncertainty distribution: raw PE uncertainty mean0.001783, calibrated mean0.001902 (+6.6%); raw voxel fraction with uncertainty>0.05 is0.4908%, versus0.4969% after q90 calibration. This explains why C5 @50 has not increased its measured effective Low support. The next queued arm, `C6_B3_pe_sqrt_roi_lr1e-6`, will apply `sqrt(U_PE)` inside ROI, retaining padding exclusion and all C4/B3 losses. On the same cache audit, this transform raises mean uncertainty to0.007733 (~4.34×) and fraction above0.05 to0.6980%; it remains concentrated and deterministic, with no GT. A watcher starts C6 on a freed GPU after A2 reaches its planned terminal budget; C5 remains active through multiple checks before any ineffectiveness stop decision.


At C5 @100, paired Dice vs fixed-cache C4/B3 is−0.000007 (6 higher,32 tied,6 lower); Precision/Recall differ by−0.000016/−0.000016 and volume by−0.05 voxels/case. After41 optimizer steps, low-weight mean is0.0000764 and logged `low_strategy_supported_fraction`0.000467. That diagnostic counts patch voxels with local weight>0.05 (not all positive voxels); it remains below the fixed-cache full-run average. The second matched node confirms the q90 calibration is not changing the sampled objective or metrics materially yet. Keep validation through additional nodes before applying the planned ineffectiveness gate.


At @1,400, A2/batch4/lr1e-6 measures Dice0.289492/mIoU0.222382, Precision0.380228, Recall0.350634 after341 optimizer steps; cumulative update norm0.2002 and source-relative drift0.1884. Paired Dice remains below equal-visit A1/lr1e-6 by−0.003312 (13 higher,17 tied,14 lower) and below old A2/lr5e-6 by−0.022311 (16 higher,14 tied,14 lower). Precision is+0.0131 vs A1, but Recall−0.0057 and mean predicted volume−84.2 voxels/case. This remains a stable, more conservative prediction profile rather than an equal-visit quality gain; retain the planned budget and near-step comparisons.


C5 ineffectiveness decision: after three validations (@50/@100/@150), all paired mean Dice differences vs fixed cache were within±0.000022, with 32–37/44 exact ties; the effective local Low support and mean weight remained at baseline. Together with the all-cache audit showing q90 remapping is nearly identity, C5 was stopped at @150 with its @150 latest/Best checkpoint retained. It did not collapse; the stop is explicitly for ineffectiveness. To avoid leaving GPU1 idle, C6 (`sqrt(U_PE)` within ROI) has started there while A2 continues on GPU0.


### C6 ROI square-root PE calibration: launch and @0 baseline

C6 started on GPU1 at 08:45 CST on 2026-11-29 after the C5 ineffectiveness stop; it uses the existing fixed-source cache and applies `sqrt(U_PE)` only inside each metadata-defined ROI. Its @0 validation exactly matches the paired fixed-cache C4/B3 control across the 44 evaluation cases: mean Dice0.283467, mIoU0.217583, Precision0.369360, Recall0.336400 (all summary metrics identical), confirming the transform does not alter inference before adaptation. Training is active with the planned 2,000 case visits and validation every50 visits. Initial non-finite High/Low gradient warnings are logged; updates continue, so judge stability at the scheduled validation nodes together with prediction volume and update diagnostics. GPU1 was at99% utilization and10.4/11.3 GiB allocated at the latest check. A2 remains active on GPU0 and had advanced beyond @1,480 in its run log; its latest completed validation remains @1,400 until the @1,450 checkpoint is written.


At @1,500, A2/batch4/lr1e-6 reaches mean Dice0.290098, mIoU0.222878, Precision0.380621 and Recall0.351690; mean predicted volume is2,393.1 voxels/case with11 empty predictions. It has366 successful optimizer steps, cumulative update norm0.2114 and source-relative drift0.1984. At equal case visits, paired Dice remains−0.003565 vs A1/lr1e-6 (20 higher,11 tied,13 lower); Precision is+0.0140, Recall−0.00584 and volume−87.4 voxels/case. It is−0.025398 paired Dice vs the former A2/lr5e-6 @1,500 (27 higher,3 tied,14 lower), with the mean difference dominated by a subset of larger losses. At the approximate optimizer-step neighborhood, A2@1,500 exceeds A1@750 by+0.001704 paired Dice (15/15/14 higher/tied/lower) and A1@800 by+0.001804 (15/15/14); these separate trajectories are only descriptive, while A2's exact successful-step count is366. From @1,400 to @1,500, Dice rises+0.000606 with no volume expansion. The run remains noncollapsed; retain the scheduled final500 visits, and report equal-visit and update-budget views separately.


C6 interim check: the live training log has reached @20/2,000 case visits. The latest logged case produced an update norm0.000428, parameter drift0.001685 and cumulative update norm0.002493. A few non-finite High/Low gradient warnings have been logged, but optimization continues; no post-adaptation validation is scheduled before @50. The @0 exact match to the C4/B3 control remains the baseline, and no quality or stability conclusion is drawn from this early point.


C6 @50 is effectively tied with the matched fixed-cache C4/B3 arm: Dice0.283621 vs0.283555, paired Δ+0.000066 (7 higher,28 tied,9 lower); mIoU+0.000073, Precision−0.000096, Recall+0.000138, and mean predicted volume+0.50 voxels/case. Both have13/44 empty predictions. C6 has19 successful optimizer steps, cumulative update norm0.008581 and source-relative drift0.006248. Its logged local Low mean weight is0.000431 and supported fraction0.000676, compared with the fixed-cache arm's full-run means0.0000863 and0.000537; this is a descriptive cross-window comparison, but indicates that `sqrt(U_PE)` is now affecting more patches while remaining spatially sparse. High/Low non-finite gradient counts through @50 are7/4 and updates continue. One near-zero matched metric node is insufficient to stop the intervention; retain at least the next two validations (@100/@150), while watching Low support, Precision/Recall, volume and update drift.


At @1,600, A2/batch4/lr1e-6 reaches mean Dice0.290710/mIoU0.223254, Precision0.380694, Recall0.352759, mean predicted volume2,404.1 voxels/case and11/44 empty predictions. It has391 optimizer steps, cumulative update norm0.22113 and source-relative drift0.20693. Against equal-visit A1/lr1e-6, paired Dice is−0.004009 (18 higher,11 tied,15 lower), Precision+0.01279, Recall−0.00593 and volume−90.3 voxels/case. Against the earlier high-rate A2@1,600, paired Dice is−0.026807 (26 higher,3 tied,15 lower); Precision is+0.04567, Recall−0.08596 and mean volume−1,668.2 voxels/case. Since @1,500, mean Dice rises+0.000612 without broad volume expansion. The reduced-rate batch-4 trajectory remains stable but trails both matched-visit references in Dice; complete the fixed @2,000 budget and retain the optimizer-step distinction.


C6 @100 remains indistinguishable from matched fixed-cache C4/B3: Dice0.283912 vs0.283895, paired Δ+0.000017 (7 higher,32 tied,5 lower); mIoU+0.000014, Precision−0.000029, Recall+0.000072, and mean predicted volume+1.45 voxels/case. Both arms still have13/44 empty predictions. After41 optimizer steps, C6 cumulative update norm is0.01996 and source-relative drift0.01636. Its Low-weight mean0.000424 and support0.000690 are stable relative to @50 (0.000431/0.000676), so the square-root remapping yields modestly broader local support but no detectable aggregate change after two matched nodes. High/Low non-finite gradient counts are8/4; training continues. Retain through @150 as the third preplanned node before deciding whether this calibration warrants a full 2,000-visit run.


At @1,700, A2/batch4/lr1e-6 records Dice0.291578/mIoU0.223865, Precision0.371363, Recall0.354411, mean predicted volume2,418.9 voxels/case and11/44 empty predictions. It has416 optimizer steps, cumulative update norm0.23297 and source-relative drift0.21770. Against equal-visit A1/lr1e-6, paired Dice is−0.005648 (20 higher,11 tied,13 lower), Precision+0.001550, Recall−0.006434 and mean predicted volume−88.5 voxels/case. Dice has risen+0.000869 since @1,600 while remaining clearly below the A1 matched-visit arm; continue the planned final300 visits.

C6 @150 yields a small positive paired difference vs fixed-cache C4/B3: Dice0.284268 vs0.284005, Δ+0.000262 (12 higher,25 tied,7 lower); mIoU+0.000285, Precision−0.000133, Recall+0.000537, mean predicted volume+1.98 voxels/case, and both have13/44 empty predictions. A paired 100,000-resample case bootstrap (seed192) gives95% CI[+0.000004,+0.000579] at this node; its lower bound is barely above zero and this repeatedly examined44-case cohort makes the estimate exploratory. The two earlier node deltas were+0.000066 and+0.000017. C6 used65 optimizer steps; cumulative update norm0.03383 and source-relative drift0.02936. Low-weight mean0.000447 and support0.000775 have increased from the baseline but remain below0.1% of sampled voxels; high/low non-finite counts are9/4. Since unlike q90 calibration this transform measurably changes local weighting and the third node is directionally positive, continue C6 toward the planned2,000 visits rather than stopping at @150. C7 remains queued to start after C6 reaches a terminal result.


A2 localized safety review @1,600→1,700: the aggregate Precision drop (0.38069→0.37136) is not accompanied by a large mean-volume jump (2,404.1→2,418.9; +14.8 voxels/case) or fewer empty predictions (11→11). Strong case0015575075 is essentially unchanged (Dice0.86169→0.86131, volume1,261→1,262, HD95 3.50), and tiny-lesion case0013586010 slightly improves (Dice0.4000→0.4074, volume166→175). The largest Dice decline is case0033330770 (0.37246→0.36474, volume499→518); continue to the next planned node and review per-case trends rather than triggering a global-collapse stop from this single decline.


C6 @200 is again very close to fixed-cache C4/B3: mean Dice0.284446 vs0.284392 (paired Δ+0.000054; 9 higher,28 tied,7 lower), mIoU+0.000022, Precision−0.000152, Recall+0.000374 and mean predicted volume+3.32 voxels/case; C6 has13/44 empty predictions. The paired case bootstrap (100,000 resamples, seed242) gives95% CI[−0.000087,+0.000204], crossing zero. Across @50/@100/@150/@200, point differences remain positive but range only+0.000017 to+0.000262, so no stable practical quality gain is established. The transform does raise local Low support to0.000822 (mean Low weight0.000450), still <0.1% support; after88 optimizer steps, cumulative update norm is0.04599 and source-relative drift0.04075. High/Low non-finite gradient counts are9/4. Continue C6 to the planned full budget because it is stable and changes the local weighting, but treat the observed quality effect as negligible and uncertain pending longer training. C7 remains queued until C6 has a completed or explicitly stopped result.


At @1,800, A2/batch4/lr1e-6 reaches Dice0.292372/mIoU0.224228, Precision0.369899 and Recall0.355475; mean predicted volume2,429.5 voxels/case with11/44 empty predictions. It has441 optimizer steps, cumulative update norm0.24326 and source-relative drift0.22651. Paired Dice remains below A1/lr1e-6 at the same case visits by−0.007054 (19 higher,11 tied,14 lower); Precision/Recall differ by−0.000272/−0.007332 and volume by−91.6 voxels/case. Versus the older high-rate batch-4 @1,800 model, Dice is−0.024121; Precision+0.05692, Recall−0.11185 and predicted volume−3,675.8. Compared with A2 @1,700, Dice rises+0.000793 and mean volume+10.6. Tiny case0013586010 improves slightly (Dice0.40741→0.41231, volume175→176); strong case0015575075 remains stable (0.86131→0.86055, volume1,262→1,264, HD95 3.50). The arm remains volume-restrained without a collapse signature, but its equal-visit quality gap versus A1 is widening; complete the final200 visits and retain the separate optimizer-step comparison.


C6 @250 versus fixed-cache C4/B3 shows a larger but still uncertain paired change: Dice0.284608 vs0.284209, Δ+0.000399 (12 higher,25 tied,7 lower); mIoU+0.000245, Precision−0.000170, Recall+0.000366 and mean predicted volume+2.52 voxels/case, with13/44 empty predictions. A paired 100,000-resample case bootstrap (seed292) gives95% CI[−0.000050,+0.001145], still crossing zero. Across nodes @50–250 the paired point difference is positive and increases at the latest two nodes, but the absolute gain remains small. C6 has112 optimizer steps, cumulative update norm0.06273, source-relative drift0.05668, local Low-weight mean0.000456 and support0.000838; High/Low non-finite counts remain9/4. The transform's extra local support has not caused broad volume expansion. Continue through the planned fixed budget, and do not treat this exploratory 44-case trend as a confirmed quality gain.


At @1,900, A2/batch4/lr1e-6 reaches Dice0.292878/mIoU0.224360, Precision0.370043 and Recall0.356064; mean volume2,436.1 voxels/case,11/44 empty predictions. It has466 optimizer steps, cumulative update norm0.25294 and source-relative drift0.23458. Dice improves+0.000506 from @1,800, while remaining−0.006796 vs matched A1/lr1e-6 @1,900 (19 higher,11 tied,14 lower); Precision/Recall differ by−0.000155/−0.006802 and volume by−85.8 voxels/case. Strong case0015575075 is unchanged at Dice0.86055/1,264 voxels; tiny case0013586010 slightly declines from0.41231 to0.40854 with volume176→179. No broad expansion or empty-case change is present; finish the final100 visits and then report the fixed-budget endpoint and optimizer-step comparison.


C6 @300 has Dice0.284873 vs fixed-cache C4/B3 0.284649, paired Δ+0.000224 (10 higher,28 tied,6 lower); mIoU+0.000156, Precision−0.000064, Recall+0.000333 and mean predicted volume+3.75 voxels/case. Both have13/44 empty predictions. Paired bootstrap over the44 cases (100,000 resamples, seed342) gives95% CI[+0.000006,+0.000528], narrowly excluding zero at this node. The point difference has stayed positive at all five matched nodes (@50–300), with small magnitude and previous intervals crossing zero, so this remains exploratory evidence rather than a confirmed gain on the repeatedly examined cohort. C6 has137 optimizer steps, cumulative update norm0.07877, source-relative drift0.07189, Low-weight mean0.000474 and support0.000878; high/low non-finite counts remain9/4. No broad expansion or increase in empty predictions is present. Continue toward2,000 visits; C7 remains scheduled after C6 terminates.


### A2 batch-4/lr1e-6 final @2,000 result

A2 completed the planned2,000 case visits with491 optimizer steps. Final mean Dice is0.293468, mIoU0.224786, Precision0.368427, Recall0.357082, mean predicted volume2,447.1 voxels/case and11/44 empty predictions. Cumulative update norm is0.26446 and source-relative drift0.24447. The Dice endpoint is the arm's final best checkpoint, with no collapse gate.

Against A1/lr1e-6 at the same2,000 case visits, A2 is−0.007709 paired Dice (19 higher,11 tied,14 lower), mIoU−0.004419, Precision−0.001982, Recall−0.007597 and predicted volume−94.0 voxels/case. Against the former high-rate A2/lr5e-6 arm's @1,800 checkpoint, A2 is−0.023025 Dice, while Precision is+0.05545, Recall−0.11024 and volume−3,658 voxels/case; the lower-rate arm remains stable and avoids that run's marked foreground expansion but does not match its aggregate Dice. This final A2 protocol is therefore not retained as a quality improvement over A1, though its volume-restrained trajectory and prior near-matched-step comparisons remain informative.

After A2 completed and released GPU0, C7 was promoted from its C6-dependent serialized wait and launched concurrently with C6 on GPU1. The obsolete C7 wait watcher was stopped to prevent a duplicate start. C7 retains the independent source initialization and fixed cache protocol; only its learning rate differs from the historical semantic-subspace/B2/anchor0.3 reference.


C6 @350 vs fixed-cache C4/B3: Dice0.285217 vs0.284946, paired Δ+0.000271 (11 higher,24 tied,9 lower); mIoU+0.000210, Precision−0.004556, Recall+0.000513, mean volume+6.61 voxels/case, and both have13/44 empty predictions. The paired 100,000-case-resample bootstrap (seed392) gives95% CI[−0.000066,+0.000685], which crosses zero. This node has the largest Precision decrease so far despite a small positive Dice difference. After162 optimizer steps, cumulative update norm0.09452 and source-relative drift0.08683; local Low-weight mean0.000473/support0.000881, high/low non-finite counts9/4. No broad volume expansion is evident, but no stable quality gain is established. Continue the preplanned fixed budget and monitor whether the precision loss persists.


### C7 reduced-rate semantic-subspace transfer started concurrently

C7 (`C4 semantic-subspace + ROI-masked B2 + anchor0.3`, learning rate1e-6) launched on GPU0 immediately after A2 completed, while C6 continues on GPU1. The independent @0 validation reproduces mean Dice/mIoU0.283467/0.217583 (44 cases), the same source baseline as the prior semantic-subspace arm; training then began at the planned2,000 visits. Initial High/Low non-finite gradient warnings occur in the shared trainer path, but optimization continues. The run differs from its historical semantic-subspace/B2/anchor0.3 reference only in learning rate; its cache is an independent metadata clone of that run's fixed-source cache and uses no GT. The old C7 wait watcher was terminated as part of promotion, and the active generic supervisor now handles GPU0 execution and resume. Evaluate the first @50 node with per-case small/strong lesion and volume checks; no conclusion is drawn from startup.

C6 @400 vs fixed-cache C4/B3: mean Dice0.285973 vs0.285120, paired Δ+0.000852 (15 higher,21 tied,8 lower); mIoU+0.000699, Precision+0.000135, Recall+0.001208 and mean predicted volume+7.80 voxels/case. Both arms have13/44 empty predictions. A paired 100,000-resample case bootstrap (seed442) gives95% CI[+0.000123,+0.001870]. This is the first C6 node after @150 with a CI clearly above zero; the repeatedly inspected44-case cohort and small absolute gain mean it remains exploratory evidence, not an independent confirmation. At @400, C6 has186 optimizer steps, cumulative update norm0.10864 and source-relative drift0.10008; Low-weight mean0.000474/support0.000863, with no broad foreground expansion. High/Low non-finite gradient counts remain9/4. Continue the planned fixed budget and check persistence at later nodes; do not promote the small local weighting change as a confirmed improvement yet.

C7 reduced-rate semantic-subspace/B2/anchor0.3 @50: mean Dice0.283542, mIoU0.217642, Precision0.369113, Recall0.336595, mean predicted volume2,227.0 voxels/case and13/44 empty predictions. The @0 baseline was Dice0.283467/mIoU0.217583. Against the historical same-mechanism lr5e-6 run at equal visits, paired Dice is−0.000261 (12 higher,23 tied,9 lower; 95% paired bootstrap CI[−0.001231,+0.000414], seed507), mIoU−0.000281, Precision+0.000470, Recall−0.000718 and volume−5.07 voxels/case. After19 optimizer steps, cumulative update norm0.007015 and source-relative drift0.004336. This early point is effectively tied with both the source baseline and the historical arm; there is no evidence yet that reducing the learning rate preserves or improves its former mid-run gain. Continue to later scheduled validations and review tiny/strong lesion cases before any decision.

C6 @450 vs fixed-cache C4/B3: mean Dice0.286230 vs0.285665, paired Δ+0.000565 (11 higher,20 tied,13 lower); mIoU+0.000487, Precision−0.003182, Recall+0.001058 and mean predicted volume+11.09 voxels/case. Both arms retain13/44 empty predictions. Paired 100,000-resample case bootstrap (seed492) gives95% CI[+0.000033,+0.001211]. Dice remains directionally positive at @400/@450, but its gain is under0.001 and Precision has turned negative at both @350 and @450; keep watching consecutive trends rather than interpreting either isolated precision change. At @450, C6 has209 optimizer steps, cumulative update norm0.12204 and source-relative drift0.11267; Low-weight mean0.000464/support0.000831, with no broad volume expansion. Continue the planned fixed budget unless later evidence meets the documented collapse or ineffectiveness gate.

C7 @100 vs historical semantic-subspace/B2/anchor0.3 lr5e-6 at equal visits: Dice0.283851 vs0.284362, paired Δ−0.000511 (12 higher,19 tied,13 lower); mIoU−0.000611, Precision+0.002031, Recall−0.002638 and mean predicted volume−26.93 voxels/case. Both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed557) gives95% CI[−0.002252,+0.001143], crossing zero. Relative to its own @0 source baseline Dice0.283467, C7 has gained+0.000384, but remains essentially at baseline and below the historical equal-visit arm. It has41 optimizer steps, cumulative update norm0.01719 and source-relative drift0.01243. No collapse or quality gain is established; proceed to later scheduled nodes to test whether the reduced-rate run can retain the prior semantic-subspace mid-run improvement.

C6 @500 vs fixed-cache C4/B3: mean Dice0.286340 vs0.285883, paired Δ+0.000457 (13 higher,19 tied,12 lower); mIoU+0.000397, Precision−0.003557, Recall+0.001142 and mean predicted volume+14.27 voxels/case. Both arms retain13/44 empty predictions. Paired bootstrap (100,000 resamples, seed542) gives95% CI[−0.000048,+0.001016], crossing zero. The Dice difference remains small and uncertain; Precision is now lower at both @450/@500, while Recall and volume rise modestly without a broad expansion signal. At @500 C6 has234 optimizer steps, cumulative update norm0.13371 and source-relative drift0.12325; Low-weight mean0.000460/support0.000816. Continue to the fixed2,000-visit budget and check whether the Precision trend persists across more nodes.

C7 @150 vs historical semantic-subspace/B2/anchor0.3 lr5e-6 at equal visits: Dice0.284000 vs0.286240, paired Δ−0.002240 (14 higher,14 tied,16 lower); mIoU−0.001923, Precision+0.006603, Recall−0.005104 and mean predicted volume−51.93 voxels/case. Both arms have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed607) gives95% CI[−0.005531,+0.001112], crossing zero. The reduced-rate trajectory remains closer to its source model and has lower volume, but is behind the historical arm in Dice at this node; higher Precision does not compensate for lower Recall. After65 optimizer steps, cumulative update norm0.02926 and source-relative drift0.02306. This is not a collapse signature; continue planned training and assess whether it develops the prior semantic benefit without the earlier expansion.

C7 @200 vs historical semantic-subspace/B2/anchor0.3 lr5e-6 at equal visits: Dice0.284103 vs0.286232, paired Δ−0.002129 (13 higher,14 tied,17 lower); mIoU−0.001863, Precision+0.010137, Recall−0.005452 and mean predicted volume−56.89 voxels/case. C7 has13 empty predictions versus12 in the historical arm. The paired bootstrap (100,000 resamples, seed657) gives95% CI[−0.005749,+0.001730], crossing zero. The pattern of higher precision but lower recall and volume persists, with no evidence of collapse; at88 optimizer steps cumulative update norm is0.03891 and source-relative drift0.03149. Since only200/2,000 visits are complete and the reduced learning rate implies slower adaptation, continue to the planned budget before evaluating whether it avoids the previous arm's later expansion while retaining semantic gains.

C6 @550 vs fixed-cache C4/B3: mean Dice0.286614 vs0.286042, paired Δ+0.000573 (14 higher,19 tied,11 lower); mIoU+0.000345, Precision+0.000238, Recall+0.001230 and mean predicted volume+14.48 voxels/case. Both arms have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed592) gives95% CI[−0.000105,+0.001413], crossing zero. The transient negative Precision differences at @450/@500 do not persist at @550; overall changes remain modest and there is no broad volume collapse or expansion. After256 optimizer steps, cumulative update norm0.14593 and source-relative drift0.13483; Low-weight mean0.000459/support0.000817. Continue toward the fixed2,000-visit endpoint.

C7 @250 vs historical semantic-subspace/B2/anchor0.3 lr5e-6 at equal visits: mean Dice0.284138 vs0.286076, paired Δ−0.001938 (15 higher,13 tied,16 lower); mIoU−0.001721, Precision+0.010706, Recall−0.005704 and mean predicted volume−62.20 voxels/case. C7 has13 empty predictions versus12 in the reference. Paired bootstrap (100,000 resamples, seed707) gives95% CI[−0.005984,+0.002358], crossing zero. The lower-rate arm continues its precision-volume tradeoff without collapse, but has not matched historical Dice through @250. It has112 optimizer steps, cumulative update norm0.05369 and source-relative drift0.04512. Continue through the planned budget; judge whether the extra stability yields retained quality only after later checkpoints.

C6 @600 vs fixed-cache C4/B3: mean Dice0.287932 vs0.286050, paired Δ+0.001882 (16 higher,18 tied,10 lower); mIoU+0.001295, Precision+0.002156, Recall+0.002522 and mean predicted volume+16.07 voxels/case. Both arms have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed642) gives95% CI[+0.000182,+0.004244]. This is the strongest C6 matched-node difference so far and both Precision/Recall move in the favorable direction, but the absolute gain is still small and the repeatedly examined44-case cohort is exploratory. C6 has281 optimizer steps, cumulative update norm0.15977 and source-relative drift0.14774; local Low-weight mean0.000454/support0.000799. No broad volume expansion is evident; continue through the planned budget to assess persistence.

C7 @300 vs historical semantic-subspace/B2/anchor0.3 lr5e-6 at equal visits: Dice0.283972 vs0.288598, paired Δ−0.004626 (16 higher,11 tied,17 lower); mIoU−0.003421, Precision−0.006150, Recall−0.008021 and mean predicted volume−83.07 voxels/case. C7 has13 empty predictions versus11 in the reference. Paired bootstrap (100,000 resamples, seed757) gives95% CI[−0.010367,+0.001061], crossing zero. This is a larger negative point difference than prior nodes, but both arms show lower C7 volume and there is no C7 self-collapse; after137 optimizer steps cumulative update norm is0.06775 and source-relative drift0.05823. The six equal-visit deltas to date all favor the historical high-rate arm, although the case-bootstrap intervals remain broad. Retain the prespecified full run to test the reduced-rate stability hypothesis through the reference arm's former late expansion window; do not characterize C7 as a quality gain based on current evidence.

C6 @650 vs fixed-cache C4/B3: mean Dice0.288427 vs0.286453, paired Δ+0.001974 (14 higher,17 tied,13 lower); mIoU+0.001541, Precision+0.001434, Recall+0.002607 and mean predicted volume+17.80 voxels/case. Both arms have12/44 empty predictions. Paired bootstrap (100,000 resamples, seed692) gives95% CI[+0.000312,+0.004075]. The two latest nodes (@600/@650) show similar small positive differences with intervals excluding zero, while C6 remains well below the overall quality target. After304 optimizer steps, cumulative update norm0.17395 and source-relative drift0.16127; Low-weight mean0.000448/support0.000776. There is no broad volume expansion; continue the fixed budget to establish whether this local calibration produces persistent rather than transient gains.

At C6 @650, stratifying cases by the shared @0 source Dice (<0.1, 0.1–0.5, >0.5) gives n=22/10/12. Against the matched C4/B3 control, C6 group mean Dice is0.005267 vs0.003975 (Δ+0.001292; 3 higher,16 tied,3 lower; 12 empty predictions in both arms) for initial<0.1; 0.335576 vs0.331928 (Δ+0.003649; 5/0/5) for initial0.1–0.5; and0.768262 vs0.766433 (Δ+0.001829; 6/1/5) for initial>0.5. The positive cohort-level difference is therefore spread across all three baseline strata but remains small; the lowest stratum mostly remains empty.

At C7 @300, using its @0 source Dice and historical same-mechanism control, strata n=22/10/12 have mean Dice0.002459 vs0.006939 (Δ−0.004480; 7/11/4 higher/tied/lower; empty13 vs11) for initial<0.1; 0.328974 vs0.334069 (Δ−0.005095; 4/0/6) for initial0.1–0.5; and0.762579 vs0.767081 (Δ−0.004502; 5/0/7) for initial>0.5. C7 is behind its reference across all baseline quality groups at this node, with no subgroup improvement established.

C7 @350 vs historical semantic-subspace/B2/anchor0.3 lr5e-6 at equal visits: mean Dice0.283962 vs0.289963, paired Δ−0.006001 (15 higher,11 tied,18 lower); mIoU−0.004243, Precision−0.004160, Recall−0.008716 and mean predicted volume−81.32 voxels/case. C7 has13 empty predictions versus11 in the reference. Paired bootstrap (100,000 resamples, seed807) gives95% CI[−0.012847,+0.000464], barely crosses zero. This is the largest negative equal-visit Dice difference so far; both precision and recall are now lower, alongside the smaller volume. It is not a collapse/expansion pattern in C7, but it weakens the reduced-rate arm's quality rationale. Continue through at least the historical late-expansion window so its stability hypothesis can be evaluated against the full matched trajectory; do not claim a quality gain.

C6 @700 vs fixed-cache C4/B3: mean Dice0.288520 vs0.287953, paired Δ+0.000567 (13 higher,16 tied,15 lower); mIoU+0.000474, Precision−0.000922, Recall+0.001680 and mean predicted volume+19.02 voxels/case. Both have12/44 empty predictions. Paired bootstrap (100,000 resamples, seed742) gives95% CI[−0.000228,+0.001479], crossing zero. Thus the @600/@650 positive intervals do not persist at @700; gains remain small and uncertain. At @700, strata by @0 source Dice (<0.1, 0.1–0.5, >0.5; n=22/10/12) show ΔDice+0.000048 (2/16/4 higher/tied/lower; empty12/12), +0.000942 (5/0/5), and +0.001207 (6/0/6), respectively. C6 has328 optimizer steps, cumulative update norm0.18686, source-relative drift0.17329, Low-weight mean0.000446 and support0.000772. No broad expansion or empty-count change; continue the fixed-budget comparison.

C7 @400 vs historical semantic-subspace/B2/anchor0.3 lr5e-6 at equal visits: Dice0.283762 vs0.289907, paired Δ−0.006145 (15 higher,11 tied,18 lower); mIoU−0.004238, Precision−0.004400, Recall−0.007490 and mean predicted volume−60.45 voxels/case. C7 has13 empty predictions versus11. Paired bootstrap (100,000 resamples, seed857) gives95% CI[−0.013442,+0.000617]. By @0 baseline Dice0.283467, C7 has gained only+0.000295 after400 visits. Baseline-stratified differences (initial Dice<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.007493 (6/11/5 higher/tied/lower; empty13 vs11),−0.005076 (4/0/6) and−0.004565 (5/0/7). Across the eight matched nodes @50–400, C7 has remained below its historical arm, with increasingly negative differences at later nodes and no meaningful gain over source. This meets the predeclared documented ineffectiveness gate (not a collapse gate): stop C7 at its validated @400 checkpoint to free GPU0. Preserve its checkpoint and full validation/log artifacts. The next trial is a direct stabilization follow-up to the strongest high-rate C4/B3 arm: keep its lr5e-6, source-weight3, anchor0.5, and fixed cache, adding only the existing global LoRA step cap5e-4 whose stable M3 precedent finished2,000 visits at Dice0.304014. This tests whether the high-rate arm's @600 Dice0.317948 can be retained without its large per-step updates and later expansion.

C7 ineffectiveness decision and GPU reallocation: after eight same-visit comparisons @50–400 all favored its historical high-rate semantic-subspace arm (latest paired ΔDice−0.006145 at @400), C7 improved only+0.000295 from its @0 source baseline. At @400, all three initial-Dice strata were lower and the low-baseline group had13 vs11 empty predictions. This is persistent lack of the hypothesized semantic quality gain, not a single-node decline or a C7 expansion collapse. C7 was stopped at @420 after retaining the verified @400 checkpoint, with its run log, all validations, and checkpoint preserved. GPU0 was immediately reassigned to C8.

### C8 bounded-step high-rate C4/B3 follow-up

C8 (`C4/B3 source-weight3 + source-anchor0.5`, lr5e-6, maximum LoRA update norm5e-4, cases-per-step2) launched on GPU0 from an independent VoxTell source initialization. Relative to the stopped high-rate reference, its sole method change is the global update cap; fixed v0 cache, PE, sampling, semantic subspace, and losses are retained. The cap value is anchored to the completed A3 M3 run, which completed2,000 visits at Dice0.304014 with stable training, while the uncapped matched B3 reference reached Dice0.317948 at @600 but was stopped after five consecutive validations with boundary regression, falling Precision and increasing volume. The C8 supervisor clones cache metadata independently, records queue state, and auto-resumes from latest.pt. Initial model loading has begun; assess exact @0 reproduction before interpreting adapted results.

C8 @0 exactly reproduces the common source baseline: mean Dice0.283467/mIoU0.217583, matching the matched reference and other independent source-initialized arms. At the latest live check, C8 had begun updates on GPU0; C6 remained active on GPU1. No post-adaptation C8 conclusion is drawn.

C6 @750 vs fixed-cache C4/B3: mean Dice0.288907 vs0.288278, paired Δ+0.000629 (12 higher,16 tied,16 lower); mIoU+0.000559, Precision−0.001077, Recall+0.001789 and mean predicted volume+21.45 voxels/case. Both retain12/44 empty predictions. Paired bootstrap (100,000 resamples, seed792) gives95% CI[−0.000542,+0.001989], crossing zero. Stratified by @0 Dice (<0.1,0.1–0.5,>0.5; n=22/10/12), the paired Dice differences are+0.000195 (2/16/4 higher/tied/lower; empty12/12),−0.000067 (4/0/6), and+0.002005 (6/0/6). The apparent benefit is concentrated in already-strong cases; low/middle strata remain near zero. At @750 C6 has353 optimizer steps, cumulative update norm0.19958 and source-relative drift0.18520; local Low-weight mean0.000446/support0.000769. No volume instability, but the modest gain is not reliably present across groups.

C8 early update diagnostic: after ten visits the global cap is active exactly as intended (logged parameter update norm0.00050000 at @10), with cumulative update norm0.00150000 and source-relative drift0.00107359. The update path is therefore distinct from the uncapped C4/B3 reference and functioning; an initial non-finite High-gradient warning also occurs in the shared trainer path, as in other arms. No post-baseline quality conclusion is available before @50.

C6 @800 vs fixed-cache C4/B3: Dice0.289381 vs0.288394, paired Δ+0.000987 (13 higher,16 tied,15 lower); mIoU+0.000831, Precision−0.000299, Recall+0.002222 and mean predicted volume+24.43 voxels/case; both arms have12/44 empty predictions. Paired bootstrap (100,000 resamples, seed842) gives95% CI[−0.000106,+0.002375], crossing zero. This is a small positive point difference, with the signal mainly in Recall; no broad expansion or collapse is present. C6 has378 optimizer steps, cumulative update norm0.21346 and source-relative drift0.19828. The local Low strategy remains sparse; continue as planned.

C8 @50 vs its uncapped high-rate C4/B3 sourceweight3/anchor0.5 reference: Dice0.283614 vs0.284421, paired Δ−0.000807 (11 higher,21 tied,12 lower); mIoU−0.000722, Precision+0.001147, Recall−0.001803 and mean predicted volume−14.55 voxels/case. Both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed907) gives95% CI[−0.002370,+0.000451], crossing zero. The cap is active: all10 logged nonzero update observations through @50 are at0.0005, and the checkpoint reports19 optimizer steps with cumulative update norm0.0095 and source-relative drift0.00724. This is an early, near-baseline node; continue while monitoring whether the cap preserves quality as the uncapped reference's volume/boundary regression emerged only at later visits.

C8 @50 baseline-stratum check (groups defined by its @0 Dice; n=22/10/12): versus the uncapped same-mechanism reference, initial<0.1 Dice is0.001815 vs0.002459 (Δ−0.000643; 2/19/1 higher/tied/lower;13 empty in each); initial0.1–0.5 is0.331289 vs0.330453 (Δ+0.000836;5/1/4); initial>0.5 is0.760517 vs0.762991 (Δ−0.002475;4/1/7). The early aggregate tie masks mixed subgroup differences; no group-level benefit is established yet.

C8 @100 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5 reference: Dice0.283911 vs0.286065, paired Δ−0.002154 (15 higher,14 tied,15 lower); mIoU−0.001782, Precision+0.006603, Recall−0.004953 and mean predicted volume−46.55 voxels/case. Both arms have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed1007) gives95% CI[−0.005169,+0.000663], crossing zero. The cap produces a conservative early profile with higher Precision and lower volume, but also lower Recall and Dice; it has not yet preserved the reference's early quality. After41 optimizer steps cumulative update norm is0.02050 and source-relative drift0.01710; every optimizer update through @100 is at the5e-4 cap (no uncapped overshoot). Continue toward later nodes before deciding whether lower drift prevents the reference's multi-node late boundary regression.

C6 @850 vs fixed-cache C4/B3: Dice0.289863 vs0.288647, paired Δ+0.001216 (14 higher,17 tied,13 lower); mIoU+0.000899, Precision+0.000360, Recall+0.002413 and mean predicted volume+25.82 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed892) gives95% CI[−0.000008,+0.002711], effectively touching zero. By @0 Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are+0.000913 (4/16/2 higher/tied/lower; empty11/11),+0.001008 (4/1/5), and+0.001944 (6/0/6). The positive point difference now appears across all three groups, but remains small and statistically borderline. C6 has402 optimizer steps, cumulative update norm0.22681 and source-relative drift0.21096; Low-weight mean0.000452/support0.000796. No broad volume expansion is present. Continue toward2,000 visits.

C6 @900 vs fixed-cache C4/B3: Dice0.290202 vs0.289126, paired Δ+0.001076 (14 higher,16 tied,14 lower); mIoU+0.000555, Precision−0.003197, Recall+0.002513 and mean predicted volume+29.09 voxels/case. Both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed942) gives95% CI[−0.000366,+0.002649], crossing zero. Baseline strata (<0.1,0.1–0.5,>0.5; n=22/10/12) show ΔDice+0.001465 (4/16/2 higher/tied/lower; empty11/11),+0.000554 (4/0/6), and+0.000799 (6/0/6). Small positive mean differences span all strata, but intervals/paired heterogeneity do not establish stable improvement. C6 has426 optimizer steps, cumulative update norm0.23776 and source-relative drift0.22101; no global collapse signature, though mean predicted volume is29 voxels above control.

C8 @150 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.284169 vs0.288757, paired Δ−0.004588 (15 higher,13 tied,16 lower); mIoU−0.003551, Precision+0.008169, Recall−0.009038 and mean predicted volume−86.82 voxels/case. Both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed1057) gives95% CI[−0.010245,+0.000701]. By C8 @0 Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), deltas are−0.002874 (6/13/3 higher/tied/lower; empty13/13),−0.007719 (5/0/5), and−0.005123 (4/0/8). After65 optimizer steps, cumulative update norm0.03250 and source-relative drift0.02823; the cap remains binding. Lower volume may indicate restraint, but the reduced Recall and all-strata Dice disadvantage mean the cap has not retained the high-rate reference's early quality through @150. Continue to test through the window when the uncapped arm began to show boundary expansion.

C8 step-cap magnitude contextualization at @200: C8 has88 successful optimizer steps and cumulative update norm0.0440, versus0.2097 in the uncapped matched C4/B3 reference's training log at the same visit. The reference's logged nonzero per-step update norms through @200 have median0.002399 (all18 logged updates exceed0.0015), while C8 caps every successful step at0.0005. Thus C8 has accumulated only21.0% of the reference's update norm by @200; its Dice lag is consistent with substantially slower effective adaptation, not yet proof that a bounded high-rate trajectory cannot preserve later quality. Keep the planned checkpoint window through at least @600 before making the cap's stability/quality decision.

C6 @1,000 vs fixed-cache C4/B3: Dice0.290800 vs0.289482, paired Δ+0.001318 (15 higher,15 tied,14 lower); mIoU+0.000879, Precision−0.007078, Recall+0.002859 and mean predicted volume+33.14 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1042) gives95% CI[+0.000011,+0.002764], only narrowly above zero. Compared with @950, the positive Dice point difference persists, while Precision remains lower and Recall higher; volume stays modestly above control without an empty-count change. After469 optimizer steps, cumulative update norm0.25650 and source-relative drift0.23710; Low-weight mean0.000442/support0.000773. Treat this as a small, exploratory gain; continue to the fixed budget and inspect the Precision/Recall balance.

C8 @250 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.284244 vs0.293639, paired Δ−0.009396 (16 higher,11 tied,17 lower); mIoU−0.006625, Precision−0.002839, Recall−0.016884 and mean predicted volume−167.11 voxels/case. C8 has13 empty predictions versus11. Paired bootstrap (100,000 resamples, seed1157) gives95% CI[−0.019191,−0.000202]. By @0 Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), deltas are−0.009855 (6/11/5 higher/tied/lower; empty13 vs11),−0.008463 (5/0/5), and−0.009331 (5/0/7). The C8 lag widened monotonically over @50/@100/@150/@200/@250, and at @250 every initial-quality group is lower. C8's112 optimizer steps produce cumulative update norm0.0560, only20.9% of the uncapped reference's0.26858 at the same visit; every C8 update is pinned at0.0005. This supports an ineffectiveness decision for the chosen cap, rather than evidence against update clipping itself. C8 was stopped at its validated @250 checkpoint, preserving its run, validation, and checkpoint artifacts.

### C9 moderate update cap follow-up

C9 repeats the same source-initialized high-rate C4/B3 sourceweight3/anchor0.5 protocol, changing only `parameter_update.max_step_norm` from0.0005 to0.0015. This threshold is about61% of the uncapped reference's median logged per-step update norm0.00245 through @600; it still caps extreme steps while allowing substantially more movement than C8. The follow-up is based on C8's measured20.9% cumulative-update ratio and monotonic quality lag. It is queued to start on GPU0 after C8's @250 stop, alongside ongoing C6 on GPU1.

C9 was started on GPU0 from an independent VoxTell source initialization after C8 released it; its cache is an independent metadata clone of the immutable C4/B3 v0 source cache. C6 remains active on GPU1. Wait for C9's @0 validation to confirm exact source reproduction, then inspect whether the0.0015 cap is less restrictive and whether its early quality trajectory improves versus both C8 and the uncapped reference.

C9's @0 validation exactly reproduces the shared source baseline (Dice0.283467/mIoU0.217583). Its independent source initialization and fixed-cache clone therefore pass the startup equivalence check; training has started on GPU0 alongside C6 on GPU1. No post-adaptation conclusion is available yet.

C9 early diagnostic at @10: the revised cap is binding at0.00150000; cumulative update norm0.00450000 and source-relative drift0.00320794 after two successful optimizer steps. This is three times the C8 cap and confirms the configured moderate cap reaches the intended range. C9 @0 remains an exact source-baseline match; await @50 before quality interpretation.

C6 @1,050 vs fixed-cache C4/B3: Dice0.291233 vs0.289444, paired Δ+0.001789 (14 higher,15 tied,15 lower); mIoU+0.001247, Precision−0.004867, Recall+0.003100 and mean predicted volume+35.70 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1092) gives95% CI[+0.000159,+0.003694]. Baseline strata (<0.1,0.1–0.5,>0.5; n=22/10/12) show ΔDice+0.002193 (4/14/4 higher/tied/lower; empty11/11),+0.000851 (5/0/5), and+0.001831 (5/1/6). The last three C6 nodes (@950–1,050) have positive point differences, with intervals excluding zero at @1,000/@1,050; aggregate gain remains under0.002. Precision is lower as Recall and volume increase, so continue to check whether this small gain remains volume-stable. C6 has493 optimizer steps, cumulative update norm0.26724 and source-relative drift0.24630.

C9 @50 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.284245 vs0.284421, paired Δ−0.000176 (11 higher,23 tied,10 lower); mIoU−0.000229, Precision+0.000571, Recall−0.000738 and mean predicted volume−5.86 voxels/case; both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed1207) gives95% CI[−0.000698,+0.000304]. C9 is also slightly above C8 at the same node: paired Dice Δ+0.000630 (11/24/9 higher/tied/lower; 95% CI[−0.000291,+0.001809], seed1217), Recall+0.001065, with volume+8.68 voxels/case. The cap is active (10 observed updates at0.0015, none above), with19 optimizer steps, cumulative update norm0.02850 and source-relative drift0.02161. Raising the cap from C8's0.0005 improves update magnitude and modestly recovers Dice without visible early volume inflation; differences remain uncertain at this first node.

C6 @1,100 vs fixed-cache C4/B3: Dice0.292009 vs0.289741, paired Δ+0.002268 (15 higher,15 tied,14 lower); mIoU+0.001475, Precision−0.002734, Recall+0.003511 and mean predicted volume+40.07 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1142) gives95% CI[+0.000236,+0.004936]. By baseline Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are+0.003110 (4/14/4 higher/tied/lower; empty11/11),+0.001566 (5/0/5), and+0.001311 (6/1/5). The modest positive difference now appears across all three strata and has a bootstrap interval above zero at this node, but the repeated 44-case exploration remains non-independent. C6 has516 optimizer steps, cumulative update norm0.27930 and source-relative drift0.25729; lower Precision and rising volume merit close monitoring.

C9 @100 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.284827 vs0.286065, paired Δ−0.001237 (12 higher,18 tied,14 lower); mIoU−0.001008, Precision+0.005023, Recall−0.002532 and mean predicted volume−25.39 voxels/case; both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed1307) gives95% CI[−0.003384,+0.000587]. Relative to C8 at the same node, C9 is+0.000916 Dice (13/19/12 higher/tied/lower; 95% CI[−0.000401,+0.002406], seed1317), suggesting the less restrictive cap improves the early trajectory, but uncertainty remains. C9 by-source-Dice strata has paired differences−0.000115 (4/16/2; empty13/13),−0.003387 (4/1/5), and−0.001504 (4/1/7). C9 has41 optimizer steps, cumulative update norm0.06150 and source-relative drift0.05121, with every effective update capped at0.0015. Continue into later visits; current overall quality remains near baseline.

C9 update-magnitude check: at @100 the moderate-cap run has cumulative update norm0.0615, about60.7% of the matched uncapped C4/B3 reference's0.1013; the overly restrictive C8 run at the same point had0.0205 (20.2%). C9 therefore allows materially more movement while retaining a hard per-step limit, though its @100 Dice remains slightly below the reference. This supports continuing the 0.0015 arm through the reference's later expansion window.

C9 @150 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.286111 vs0.288757, paired Δ−0.002646 (13 higher,15 tied,16 lower); mIoU−0.001993, Precision+0.002362, Recall−0.004941 and mean predicted volume−47.95 voxels/case. Both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed1357) gives95% CI[−0.005898,+0.000304]. Against C8 at the same visit, C9 is+0.001942 Dice (15/16/13 higher/tied/lower; 95% CI[−0.000473,+0.004490], seed1367), so the larger cap is moving the trajectory toward the uncapped reference, but still with lower Recall and volume. After65 optimizer steps, C9 cumulative update norm is0.0975 (61% of the uncapped reference's0.16006 at @150), source-relative drift0.08437, and each effective step remains capped at0.0015. Continue through the later reference expansion window; the cap's quality/restraint tradeoff remains unresolved.

C6 @1,150 vs fixed-cache C4/B3: Dice0.292852 vs0.290313, paired Δ+0.002539 (17 higher,15 tied,12 lower); mIoU+0.001665, Precision+0.000053, Recall+0.003945 and mean predicted volume+41.34 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1192) gives95% CI[+0.000663,+0.004814]. Baseline strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive: +0.003433 (5/14/3 higher/tied/lower; empty11/11),+0.001892 (5/0/5), and+0.001440 (7/1/4). This is the clearest C6 paired signal so far and is not driven by a Precision decrease; Recall improves across this node while predicted volume is41 voxels above control. C6 has539 optimizer steps, cumulative update norm0.29143 and source-relative drift0.26850. The absolute gain is still modest; continue to the fixed budget and monitor whether volume drift accelerates.

C9 @200 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.286988 vs0.290253, paired Δ−0.003265 (15 higher,11 tied,18 lower); mIoU−0.002434, Precision−0.022779, Recall−0.006320 and mean predicted volume−63.27 voxels/case. C9 has13 empty predictions versus11. Paired bootstrap (100,000 resamples, seed1407) gives95% CI[−0.007001,+0.000251]. Against C8 at the same node C9 is+0.002634 Dice (15/14/15 higher/tied/lower; 95% CI[−0.000637,+0.006016], seed1417), so the larger cap recovers some quality, but it remains below the uncapped arm. Baseline strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all negative:−0.002664 (6/11/5; empty13 vs11),−0.003806 (4/0/6), and−0.003916 (5/0/7). C9's88 optimizer steps yield cumulative update norm0.1320, about63% of the reference's0.2097 at @200; source-relative drift0.11570, cap1.5e-3 remains binding. The negative trend remains too early to assess the high-rate reference's later expansion window, so continue to at least @600 while monitoring C9's low empty-case subset and both Precision/Recall.

C6 @1,200 vs fixed-cache C4/B3: Dice0.293646 vs0.291222, paired Δ+0.002424 (16 higher,14 tied,14 lower); mIoU+0.001382, Precision+0.000592, Recall+0.003580 and mean predicted volume+42.36 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1242) gives95% CI[+0.000174,+0.005118]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive: +0.004086 (5/14/3 higher/tied/lower; empty11/11),+0.001136 (4/0/6), and+0.000450 (7/0/5). This is a second consecutive node @1,150/@1,200 with positive CI and broad subgroup direction; at @1,200 Precision and Recall are both slightly higher, with no empty-count change. The gain remains small and the mean volume is42 voxels above control, so continue to the fixed budget and monitor volume stability. C6 has562 optimizer steps, cumulative update norm0.30181 and source-relative drift0.27812.

C6 @1,250 vs fixed-cache C4/B3: Dice0.293951 vs0.291623, paired Δ+0.002328 (15 higher,15 tied,14 lower); mIoU+0.001347, Precision−0.000009, Recall+0.003483 and mean predicted volume+43.18 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1292) gives95% CI[+0.000008,+0.005037], barely excluding zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), deltas are+0.003904 (5/14/3 higher/tied/lower),+0.000708 (4/1/5), and+0.000789 (6/0/6). The modest gain persists without a Precision decline and with unchanged empty count; it remains small, with volume+43 voxels/case. C6 has586 optimizer steps, cumulative update norm0.31115 and source-relative drift0.28581. Continue to the planned2,000-visit budget.

C9 @250 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.288552 vs0.293639, paired Δ−0.005087 (17 higher,11 tied,16 lower); mIoU−0.003377, Precision−0.010389, Recall−0.008791 and mean predicted volume−89.34 voxels/case. C9 has12/44 empty predictions vs11/44. Paired bootstrap (100,000 resamples, seed1457) gives95% CI[−0.011100,+0.000288], crossing zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), deltas are−0.007030 (6/11/5 higher/tied/lower),−0.000512 (6/0/4), and−0.005338 (5/0/7). Relative to C8 at the same visit, C9 is+0.004308 Dice (16/12/16; CI[−0.000712,+0.009912], seed1467), with +0.003249 mIoU and+77.77 mean predicted voxels/case; C9 has12 empty cases versus13 for C8. The larger cap continues to recover quality compared with C8 but has not caught the uncapped trajectory; neither paired interval excludes zero. C9 has112 optimizer steps, cumulative update norm0.1680, source-relative drift0.14966, and remains capped at0.0015. Continue toward @600 as planned before a mechanism decision.

C6 @1,300 vs fixed-cache C4/B3: Dice0.294465 vs0.291879, paired Δ+0.002586 (15 higher,15 tied,14 lower); mIoU+0.001574, Precision−0.001075, Recall+0.003848 and mean predicted volume+43.45 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1342) gives95% CI[+0.000494,+0.005151]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), deltas are+0.003769 (5/14/3 higher/tied/lower),+0.002116 (4/1/5), and+0.000808 (6/0/6). Positive point differences continue in all three groups; the average Dice gain remains under0.003 with slightly lower Precision and a stable empty count. C6 has608 optimizer steps, cumulative update norm0.31858 and source-relative drift0.29206. Continue to2,000 visits.

C9 @300 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.289926 vs0.301794, paired Δ−0.011867 (17 higher,11 tied,16 lower); mIoU−0.007358, Precision+0.008908, Recall−0.014801 and mean predicted volume−126.70 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1507) gives95% CI[−0.026009,−0.001825], below zero at this node. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), deltas are−0.019241 (6/11/5 higher/tied/lower),−0.005734 (5/0/5), and−0.003460 (6/0/6). The moderate cap preserves Precision but is now substantially behind in Dice and Recall as the uncapped reference expands; this node is a stronger warning than @250, although the precommitted @600 window remains necessary to distinguish delayed adaptation from a poor fixed-budget tradeoff. C9 has137 optimizer steps, cumulative update norm0.20550 and source-relative drift0.18476, with every effective update capped at0.0015. C8 has no @300 checkpoint, so the same-node comparator is unavailable.

C6 @1,350 vs fixed-cache C4/B3: Dice0.295408 vs0.292089, paired Δ+0.003318 (15 higher,15 tied,14 lower); mIoU+0.002023, Precision−0.000273, Recall+0.004829 and mean predicted volume+45.25 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1392) gives95% CI[+0.000424,+0.006938]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are+0.005636 (5/14/3 higher/tied/lower),+0.002004 (4/1/5), and+0.000165 (6/0/6). The average gain remains modest but positive in all strata, with stable Precision and empty count; predicted volume is45 voxels above the reference. C6 has633 optimizer steps, cumulative update norm0.32815 and source-relative drift0.30050. Continue to the fixed2,000-visit budget.

C9 @350 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.291128 vs0.308667, paired Δ−0.017540 (18 higher,11 tied,15 lower); mIoU−0.011227, Precision−0.001098, Recall−0.020633 and mean predicted volume−169.36 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1557) gives95% CI[−0.037833,−0.003105], fully below zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.029411 (6/11/5 higher/tied/lower),−0.008352 (5/0/5), and−0.003432 (7/0/5). The cap still preserves slightly higher Precision, but suppressed Recall and declining predicted volume now accompany a repeated, widening Dice deficit. C9 has162 optimizer steps, cumulative update norm0.2430 and source-relative drift0.21786; the0.0015 cap remains binding. As planned, continue to @600 to evaluate the full reference expansion window before stopping or retaining this mechanism.

C6 @1,400 vs fixed-cache C4/B3: Dice0.296514 vs0.292694, paired Δ+0.003820 (15 higher,15 tied,14 lower); mIoU+0.002143, Precision+0.001464, Recall+0.004988 and mean predicted volume+50.95 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1442) gives95% CI[+0.000678,+0.007900]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), Dice differences are+0.006564,+0.002034,+0.000280. The small gain remains positive across all initial-quality groups, with Precision and Recall both above control at this node; the volume difference is51 voxels/case. C6 has658 optimizer steps, cumulative update norm0.33861 and source-relative drift0.30948. Continue to2,000 visits.

C9 @400 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.293482 vs0.311788, paired Δ−0.018306 (16 higher,11 tied,17 lower); mIoU−0.012089, Precision−0.002550, Recall−0.022044 and mean predicted volume−176.82 voxels/case. Both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1607) gives95% CI[−0.039469,−0.003285], below zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.030917,−0.009121,−0.002841. The cap's Dice deficit has persisted and widened through @400, now with lower Precision and Recall, while predicted volume is177 voxels/case lower. C9 has186 optimizer steps, cumulative update norm0.2790, source-relative drift0.25071, and the0.0015 cap is binding. Keep the planned comparison window through @600; this repeated evidence makes the cap unlikely to meet its quality-retention objective.

C6 @1,450 vs fixed-cache C4/B3: Dice0.298578 vs0.293020, paired Δ+0.005558 (15 higher,15 tied,14 lower); mIoU+0.003433, Precision+0.004311, Recall+0.006742 and mean predicted volume+57.09 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1492) gives95% CI[+0.001276,+0.011593]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are+0.009000,+0.003206,+0.001208. This is the largest C6 gain so far; all strata, Precision, and Recall are positive while empty count is unchanged. Predicted volume is57 voxels/case above control; inspect whether this modest drift persists. C6 has683 optimizer steps, cumulative update norm0.34869 and source-relative drift0.31838. Continue to2,000 visits.

C9 @450 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.295402 vs0.314691, paired Δ−0.019289 (18 higher,9 tied,17 lower); mIoU−0.012945, Precision−0.002130, Recall−0.023655 and mean predicted volume−172.98 voxels/case. C9 has11 empty cases vs9/44. Paired bootstrap (100,000 resamples, seed1657) gives95% CI[−0.040875,−0.003694], below zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.032717,−0.011432,−0.001220. The increasingly negative matched gap persists across all three source-quality groups, with both Recall and predicted volume lower; the cap is also associated with two additional empty predictions at this node. C9 has210 optimizer steps, cumulative update norm0.3150 and source-relative drift0.28255. Continue through the previously chosen @600 boundary, then decide whether to retain the experiment beyond that point.

C6 @1,500 vs fixed-cache C4/B3: Dice0.300057 vs0.293998, paired Δ+0.006058 (15 higher,14 tied,15 lower); mIoU+0.003890, Precision+0.003759, Recall+0.007226 and mean predicted volume+60.34 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1542) gives95% CI[+0.001429,+0.012891]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) show differences+0.009546,+0.003866,+0.001491. The gain remains positive across all groups, with Precision/Recall both higher; mean volume is60 voxels/case above control. C6 has705 optimizer steps, cumulative update norm0.35999 and source-relative drift0.32843. Continue to the 2,000-visit budget and monitor volume.

C9 @500 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.296905 vs0.314224, paired Δ−0.017319 (19 higher,9 tied,16 lower); mIoU−0.011873, Precision−0.000539, Recall−0.021399 and mean predicted volume−158.20 voxels/case. C9 has11 empty cases vs9/44. Paired bootstrap (100,000 resamples, seed1707) gives95% CI[−0.036838,−0.002898], below zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.029312,−0.010134,−0.001319. The deficit remains across all strata after @450; Recall remains lower by0.0214 and predicted volume by158 voxels/case. C9 has235 optimizer steps, cumulative update norm0.35140 and source-relative drift0.30999; the cap remains binding. Continue through @600 as planned, then make the C9 gate decision.

C6 @1,550 vs fixed-cache C4/B3: Dice0.302012 vs0.294957, paired Δ+0.007055 (16 higher,14 tied,14 lower); mIoU+0.004734, Precision+0.004419, Recall+0.008332 and mean predicted volume+63.75 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1592) gives95% CI[+0.001895,+0.014391]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are+0.010613,+0.004936,+0.002300. The trend remains positive across all groups, with both Precision/Recall higher and unchanged empty count. Volume is64 voxels/case above control, so keep monitoring stability. C6 has728 optimizer steps, cumulative update norm0.37035 and source-relative drift0.33790. Continue to2,000 visits.

C9 @550 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.299840 vs0.316697, paired Δ−0.016857 (19 higher,9 tied,16 lower); mIoU−0.011887, Precision+0.004189, Recall−0.022769 and mean predicted volume−179.18 voxels/case. C9 has11 empty cases vs9/44. Paired bootstrap (100,000 resamples, seed1757) gives95% CI[−0.034245,−0.002976], below zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.028312,−0.012075,+0.000158. The gap remains broadly negative and recall/volume are substantially lower, despite occasional higher Precision. C9 has257 optimizer steps, cumulative update norm0.38440 and source-relative drift0.33971; the cap remains binding. Complete the @600 comparison window before deciding to stop this ineffective cap.

C6 @1,600 vs fixed-cache C4/B3: Dice0.302660 vs0.295864, paired Δ+0.006796 (16 higher,14 tied,14 lower); mIoU+0.004502, Precision+0.003437, Recall+0.008372 and mean predicted volume+66.48 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1642) gives95% CI[+0.001799,+0.013441]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are+0.010459,+0.004468,+0.002021. Positive differences remain across every group; Precision and Recall are both higher, while volume is66 voxels/case above control. C6 has750 optimizer steps, cumulative update norm0.38106 and source-relative drift0.34731. Continue to2,000 visits.

C9 @600 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.301577 vs0.317948, paired Δ−0.016371 (19 higher,9 tied,16 lower); mIoU−0.011403, Precision+0.007144, Recall−0.024929 and mean predicted volume−210.07 voxels/case. C9 has11 empty predictions vs9/44. Paired bootstrap (100,000 resamples, seed1807) gives95% CI[−0.033300,−0.002133], fully below zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.027876 (7/9/6 higher/tied/lower),−0.014773 (4/0/6), and+0.003389 (8/0/4). The deficit is sustained from @300 through @600, concentrated in low/mid source-quality cases; recall is0.0249 lower, volume is210 voxels/case lower, and two additional cases are empty. C9 has282 optimizer steps, cumulative update norm0.42190 and source-relative drift0.37319, with the0.0015 cap binding. This meets the predefined ineffective gate: the bounded trajectory did not recover the uncapped reference's quality during its expansion window. Preserve the @600 checkpoint and stop C9; do not recommend this cap for the next phase.

C6 @1,650 vs fixed-cache C4/B3: Dice0.303637 vs0.297069, paired Δ+0.006568 (16 higher,13 tied,15 lower); mIoU+0.004609, Precision+0.002542, Recall+0.008778 and mean predicted volume+68.73 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1692) gives95% CI[+0.001782,+0.012744]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive: +0.009333,+0.004680,+0.003072. The relative gain remains stable, with unchanged empty count and slightly higher Precision/Recall; mean volume is69 voxels/case above control. C6 has774 optimizer steps, cumulative update norm0.39044 and source-relative drift0.35558. Continue to2,000 visits.

### C10 median-scale step cap follow-up

C10 was launched on GPU0 after C9 met its @600 ineffective gate. It changes only the update cap from0.0015 to0.0025, near the uncapped C4/B3 run's measured median update norm0.00245 through @600. C8/C9 had shown that caps well below typical updates restrict cumulative movement and produce a widening quality deficit. C10 tests whether clipping only larger-than-typical updates can preserve adaptation quality while controlling outliers. It uses the same source-initialized high-rate C4/B3 configuration and an independent metadata clone of the immutable fixed-source cache. Compare at @0 for exact source reproduction, then paired against the uncapped reference; continue at least through @600 before judging the cap.

C10 @0 validation reproduces the common source baseline exactly to stored metric precision across all44 cases: Dice0.28346655, mIoU0.21758254, Precision0.36935974 and Recall0.33639959. The independent initialization/cache startup equivalence check passes; adaptation is underway on GPU0 alongside C6 on GPU1.

C6 @1,700 vs fixed-cache C4/B3: Dice0.304656 vs0.298431, paired Δ+0.006225 (16 higher,12 tied,16 lower); mIoU+0.004434, Precision+0.000770, Recall+0.008827 and mean predicted volume+73.82 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1742) gives95% CI[+0.001542,+0.012036]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are+0.009014,+0.003673,+0.003237. C6 retains positive paired gain in all groups, slightly higher Precision/Recall, and unchanged empty count; volume is74 voxels/case above the control. It has799 optimizer steps, cumulative update norm0.40079 and source-relative drift0.36457. Continue to2,000 visits.

C10 @50 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.284418 vs0.284421, paired Δ−0.000003 (5 higher,32 tied,7 lower); mIoU+0.000001, Precision−0.000009, Recall+0.000004 and mean predicted volume+0.36 voxels/case; both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed2007) gives95% CI[−0.000048,+0.000046]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are effectively0,−0.000036,+0.000019. C10 has19 optimizer steps and cumulative update norm0.04312,96% of the uncapped reference's0.04392 at @50; its largest logged step is0.002497, just below the configured0.0025 cap. The early trajectory reproduces the control closely, unlike the lower-cap C9 @50 path. Continue validation through the next nodes; no quality advantage is established yet.

C6 @1,750 vs fixed-cache C4/B3: Dice0.306158 vs0.299609, paired Δ+0.006550 (16 higher,12 tied,16 lower); mIoU+0.004713, Precision+0.000806, Recall+0.009113 and mean predicted volume+74.11 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1792) gives95% CI[+0.001944,+0.012086]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are+0.009464,+0.003847,+0.003458. Gains remain positive across all strata with slight Precision/Recall increases and unchanged empty count; volume is74 voxels/case above control. C6 has823 optimizer steps, cumulative update norm0.41106 and source-relative drift0.37356. Continue to2,000 visits.

C10 @100 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.285993 vs0.286065, paired Δ−0.000072 (5 higher,28 tied,11 lower); mIoU−0.000057, Precision+0.000014, Recall−0.000143 and mean predicted volume−1.80 voxels/case; both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed2057) gives95% CI[−0.000169,+0.000008]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), deltas are−0.000017,−0.000236,−0.000037. C10 has41 optimizer steps and cumulative update norm0.09730,96% of the uncapped reference's0.1013; its @100 update is capped at0.0025. This remains near-equivalent to the reference and materially closer than C9's −0.001237 @100 difference. Continue into the later expansion window; no improvement is established yet.

C6 @1,800 vs fixed-cache C4/B3: Dice0.306299 vs0.299937, paired Δ+0.006362 (16 higher,12 tied,16 lower); mIoU+0.004462, Precision+0.000487, Recall+0.008896 and mean predicted volume+76.57 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1842) gives95% CI[+0.001857,+0.011806]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are+0.009473,+0.003741,+0.002843. Gains remain positive with slight Precision/Recall improvements and unchanged empty count; volume difference is77 voxels/case. C6 has845 optimizer steps, cumulative update norm0.42143 and source-relative drift0.38262. Continue to2,000 visits.

C6 @1,850 vs fixed-cache C4/B3: Dice0.306838 vs0.300604, paired Δ+0.006234 (16 higher,12 tied,16 lower); mIoU+0.004352, Precision+0.001092, Recall+0.008986 and mean predicted volume+82.43 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1892) gives95% CI[+0.001735,+0.011586]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) remain positive at+0.009259,+0.003723,+0.002782. The mean Dice gain is sustained across groups with higher Precision/Recall and stable empty count; predicted volume is82 voxels/case above control. C6 has868 optimizer steps, cumulative update norm0.43313 and source-relative drift0.39283. Continue to2,000 visits.

C10 @200 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.290167 vs0.290253, paired Δ−0.000086 (11 higher,22 tied,11 lower); mIoU−0.000010, Precision+0.000106, Recall−0.000194 and mean predicted volume−2.89 voxels/case; both have11/44 empty predictions. Paired bootstrap (100,000 resamples, seed2157) gives95% CI[−0.000332,+0.000155]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.000065,−0.000298,+0.000052. C10 has89 optimizer steps and cumulative update norm0.20568,98% of the uncapped reference's0.2097; the cap has not materially changed the trajectory through @200. Continue toward @600 for the planned quality/expansion assessment.

C6 @1,900 vs fixed-cache C4/B3: Dice0.307484 vs0.301424, paired Δ+0.006061 (16 higher,12 tied,16 lower); mIoU+0.004217, Precision−0.000042, Recall+0.009355 and mean predicted volume+87.07 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1942) gives95% CI[+0.001634,+0.011233]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are+0.008770,+0.004344,+0.002524. The gain persists across strata, driven alongside increased Recall; Precision is essentially flat and empty count unchanged. Volume is87 voxels/case above control. C6 has893 optimizer steps, cumulative update norm0.44579 and source-relative drift0.40395. Continue to2,000 visits.

C10 @250 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.293032 vs0.293639, paired Δ−0.000607 (10 higher,22 tied,12 lower); mIoU−0.000364, Precision−0.000567, Recall−0.000652 and mean predicted volume−4.57 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed2207) gives95% CI[−0.001343,−0.000079]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.000857,−0.000900,+0.000095. C10 has113 optimizer steps and cumulative update norm0.26234; the 0.0025 cap is active at the latest update. This is a small but resolved negative difference at @250, much narrower than C9's −0.005087 at the same node. Continue through the planned @600 window to assess whether its higher update budget avoids C9's widening quality lag.

C6 @1,950 vs fixed-cache C4/B3: Dice0.308254 vs0.302087, paired Δ+0.006167 (15 higher,11 tied,18 lower); mIoU+0.004352, Precision+0.000047, Recall+0.009542 and mean predicted volume+93.05 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed1992) gives95% CI[+0.001625,+0.011412]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) remain positive: +0.009078,+0.003895,+0.002723. C6's advantage persists in all strata, with Recall higher by0.0095 while Precision and empty count are essentially unchanged; volume is93 voxels/case above control. It has917 optimizer steps, cumulative update norm0.45693 and source-relative drift0.41410. Finish the final @2,000 visit validation and inspect the modest volume increase.

C10 @300 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.299300 vs0.301794, paired Δ−0.002494 (13 higher,18 tied,13 lower); mIoU−0.001673, Precision−0.001522, Recall−0.002498 and mean predicted volume−14.55 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed2257) gives95% CI[−0.005481,−0.000546], below zero. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are−0.003898,−0.001609,−0.000657. C10 has138 optimizer steps and cumulative update norm0.32213; the cap remains near typical step magnitude. Its @300 loss is materially smaller than C9's −0.011867 matched gap, but the deficit is widening from @250. Continue through @600 to assess whether C10 converges back toward the uncapped quality curve.

C10 @350 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.306813 vs0.308667, paired Δ−0.001855 (12 higher,16 tied,16 lower); mIoU−0.001305, Precision+0.000635, Recall−0.002511 and mean predicted volume−23.05 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed2307) gives95% CI[−0.003862,−0.000302]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.002753,−0.001555,−0.000457. The negative gap narrows from @300 to @350 and is substantially smaller than C9's @350 deficit of−0.01754; Precision is modestly higher and predicted volume remains slightly lower. C10 has163 optimizer steps and cumulative update norm0.38340. Continue through @600 before gate decision.

C10 @400 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.310248 vs0.311788, paired Δ−0.001540 (15 higher,14 tied,15 lower); mIoU−0.001078, Precision+0.000823, Recall−0.002848 and mean predicted volume−25.59 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed2357) gives95% CI[−0.004083,+0.000469], crossing zero. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.003183,+0.000248,−0.000016. The paired point gap remains narrow and uncertain, with higher Precision but lower Recall; it remains far smaller than C9's−0.018306 at @400. C10 has186 optimizer steps and cumulative update norm0.43517; cap is not binding at the last update (0.00196). Continue to @600.

C10 @450 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.312917 vs0.314691, paired Δ−0.001774 (16 higher,13 tied,15 lower); mIoU−0.001201, Precision+0.001407, Recall−0.003003 and mean predicted volume−26.14 voxels/case; C10 has11 empty cases vs9/44. Paired bootstrap (100,000 resamples, seed2407) gives95% CI[−0.003520,−0.000233]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.002812,−0.002625,+0.000840. C10's deficit remains small compared with C9's−0.019289 at @450, though two extra empty cases appear versus the uncapped reference. C10 has210 optimizer steps and cumulative update norm0.48416; continue to @600 before a gate decision.

C10 @500 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.311811 vs0.314224, paired Δ−0.002413 (15 higher,13 tied,16 lower); mIoU−0.001729, Precision+0.001101, Recall−0.003756 and mean predicted volume−31.32 voxels/case; both have9/44 empty predictions. Paired bootstrap (100,000 resamples, seed2457) gives95% CI[−0.004358,−0.000693], below zero. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.003236,−0.003631,+0.000112. C10's deficit remains far smaller than C9's−0.017319 at @500, but it has not returned to the uncapped Dice/Recall trajectory. It has235 optimizer steps, cumulative update norm0.52645 and source-relative drift0.45992. Continue through @600 to complete the gate window.

C10 @550 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.314506 vs0.316697, paired Δ−0.002191 (15 higher,13 tied,16 lower); mIoU−0.001580, Precision+0.001428, Recall−0.003542 and mean predicted volume−34.39 voxels/case; both retain9/44 empty predictions. Paired bootstrap (100,000 resamples, seed2507) gives95% CI[−0.004332,−0.000304], below zero. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.003367,−0.002839,+0.000505. C10 remains about0.0022 below the reference, far closer than C9's−0.01686 at @550; Recall and volume are lower while Precision is higher. It has258 optimizer steps, cumulative update norm0.58183 and source-relative drift0.51037; cap remains active. Complete @600 before the final C10 gate decision.

C10 @600 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.315825 vs0.317948, paired Δ−0.002123 (20 higher,11 tied,13 lower); mIoU−0.001559, Precision+0.001734, Recall−0.004440 and mean predicted volume−41.91 voxels/case; both have9/44 empty predictions. Paired bootstrap (100,000 resamples, seed2557) gives95% CI[−0.004417,−0.000122], below zero. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.003305,−0.003150,+0.000902. The deficit stays small, while Precision increases and Recall/volume decrease; this is a modest quality/volume tradeoff, not C9's large adaptation shortfall. C10 has283 optimizer steps, cumulative update norm0.64001 and source-relative drift0.56395; the cap binds on some steps. No collapse or runaway expansion is evident, so keep C10 running to its full2,000-visit budget and evaluate whether the modest tradeoff persists.

C10 @700 (no uncapped reference validation exists at this node): mean Dice0.321065, mIoU0.242814, Precision0.357904, Recall0.397479 and mean predicted volume2,794.25 voxels/case; 8/44 cases are empty. Relative to its own @650 node, mean Dice rises+0.002366 and predicted volume+64.27 voxels/case. C10 has330 optimizer steps, cumulative update norm0.75057 and source-relative drift0.66483; the0.0025 cap is binding. Continue, tracking whether Recall/volume expansion stays controlled.

C10 @150 vs uncapped high-rate C4/B3 sourceweight3/anchor0.5: Dice0.288856 vs0.288757, paired Δ+0.000099 (9 higher,26 tied,9 lower); mIoU+0.000069, Precision+0.000390, Recall−0.000120 and mean predicted volume−3.02 voxels/case; both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed2107) gives95% CI[−0.000093,+0.000325]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are−0.000017,+0.000442,+0.000024. C10 has66 optimizer steps and cumulative update norm0.15551; the latest logged update norm0.002266 is below its0.0025 limit. The near-zero paired difference continues; the cap has not materially altered early quality or volume. Continue toward the expansion window.

C6 final @2,000 vs fixed-cache C4/B3: Dice0.308735 vs0.302224, paired Δ+0.006511 (15 higher,11 tied,18 lower); mIoU+0.004608, Precision+0.000706, Recall+0.010273 and mean predicted volume+99.09 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed2042) gives95% CI[+0.001431,+0.012479]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are+0.010173,+0.002654,+0.003011. C6 completes all2,000 case visits with940 optimizer steps, cumulative update norm0.46809 and source-relative drift0.42418. It gives a stable but modest paired gain; the volume increase remains under100 voxels/case with no change in empty count. Final Dice remains below the project's0.38 goal. C11, identical to C6 except for the LR increase from1e-6 to5e-6, has started on GPU1 to test whether this calibration supports faster effective updates.

C11 @0 validation reproduces the VoxTell source baseline exactly to stored metric precision: Dice0.28346655, mIoU0.21758254, Precision0.36935974 and Recall0.33639959. Its independent cache metadata clone passes the startup equivalence check; training continues on GPU1 alongside C10 on GPU0.

C11 @50 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.284527 vs0.284324, paired Δ+0.000203 (12 higher,24 tied,8 lower); mIoU+0.000237, Precision−0.000208, Recall+0.000675 and mean predicted volume+4.86 voxels/case; both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed3057) gives95% CI[−0.000097,+0.000540]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are essentially0,+0.000140,+0.000626. C11 has19 optimizer steps, cumulative update norm0.04357 and source-relative drift0.03151. This is a small, uncertain positive first-node difference with unchanged empty count; continue to see whether the calibrated local weighting moderates higher-rate expansion.

C11 @100 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.286245 vs0.285666, paired Δ+0.000579 (12 higher,23 tied,9 lower); mIoU+0.000505, Precision−0.000376, Recall+0.001018 and mean predicted volume+10.45 voxels/case; both have13/44 empty predictions. Paired bootstrap (100,000 resamples, seed3107) gives95% CI[+0.000023,+0.001243]. By source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12), differences are+0.000016,+0.001223,+0.001076. C11 has41 optimizer steps, cumulative update norm0.10051, nearly equal to the matched control's0.1013. This is a small positive difference across all three strata at @100, with Recall higher and empty count unchanged; continue to test later stability.

C11 @150 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.289218 vs0.288741, paired Δ+0.000477 (13 higher,19 tied,12 lower); mIoU+0.000412, Precision−0.000632, Recall+0.001373 and mean predicted volume+16.61 voxels/case; both have12/44 empty predictions. Paired bootstrap (100,000 resamples, seed3157) gives95% CI[−0.000316,+0.001391], crossing zero. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are+0.000163,+0.000031,+0.001424. C11 has66 optimizer steps, cumulative update norm0.16339 and source-relative drift0.14016. The early gain remains small and uncertain, with Recall higher, Precision lower, and identical empty count; continue through the next nodes.

C11 @200 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.291195 vs0.290073, paired Δ+0.001122 (15 higher,15 tied,14 lower); mIoU+0.000803, Precision−0.000075, Recall+0.002343 and mean predicted volume+22.82 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed3207) gives95% CI[+0.000090,+0.002311]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive: +0.000759,+0.001661,+0.001340. C11 has89 optimizer steps and cumulative update norm0.21466. This is a positive paired gain across all strata at @200 with higher Recall and unchanged empty count; continue while monitoring volume and stability.

C11 @250 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.295056 vs0.292882, paired Δ+0.002174 (15 higher,15 tied,14 lower); mIoU+0.001273, Precision−0.000890, Recall+0.003567 and mean predicted volume+35.23 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed3257) gives95% CI[+0.000352,+0.004486]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are positive: +0.003193,+0.002351,+0.000156. C11 has113 optimizer steps and cumulative update norm0.27322. This is the clearest high-rate C11 gain so far, spanning all initial-quality groups with higher Recall and unchanged empty count; continue through later validations to assess stability.

C11 @300 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.305259 vs0.299763, paired Δ+0.005495 (15 higher,14 tied,15 lower); mIoU+0.003895, Precision+0.002116, Recall+0.007666 and mean predicted volume+58.52 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed3307) gives95% CI[+0.001877,+0.009887]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive: +0.006935,+0.005556,+0.002804. C11 has138 optimizer steps, cumulative update norm0.34411 and source-relative drift0.30518. The improvement now spans all strata with both Precision and Recall higher and no empty-count change; volume is59 voxels/case above control. Continue through the full budget unless the trend reverses or instability develops.

C11 @350 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.312875 vs0.306679, paired Δ+0.006196 (16 higher,13 tied,15 lower); mIoU+0.004126, Precision+0.000714, Recall+0.010175 and mean predicted volume+83.59 voxels/case; both retain11/44 empty predictions. Paired bootstrap (100,000 resamples, seed3357) gives95% CI[+0.001942,+0.011102]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive: +0.008685,+0.007585,+0.000477. C11 has163 optimizer steps, cumulative update norm0.41400 and source-relative drift0.36981. The positive gain persists across every initial-quality stratum, with higher Precision/Recall and unchanged empty count; mean volume is84 voxels/case above control. Continue through the 2,000-visit budget while watching volume.

C11 @400 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.316347 vs0.310287, paired Δ+0.006059 (16 higher,10 tied,18 lower); mIoU+0.004303, Precision−0.000873, Recall+0.012253 and mean predicted volume+109.16 voxels/case; C11 has10 empty predictions vs11/44. Paired bootstrap (100,000 resamples, seed3407) gives95% CI[+0.001637,+0.011161]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive:+0.008381,+0.006223,+0.001667. C11 has186 optimizer steps, cumulative update norm0.47169 and source-relative drift0.42152. The advantage persists in all groups, with Recall higher and one fewer empty case; Precision is slightly lower and volume109 voxels/case higher. Continue monitoring volume during full-budget training.

C11 @450 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.319829 vs0.311305, paired Δ+0.008525 (16 higher,9 tied,19 lower); mIoU+0.006353, Precision−0.003122, Recall+0.017297 and mean predicted volume+151.50 voxels/case; C11 has9 empty cases vs10/44. Paired bootstrap (100,000 resamples, seed3457) gives95% CI[+0.002610,+0.015342]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are positive: +0.011047,+0.008895,+0.003591. C11 has210 optimizer steps, cumulative update norm0.52683 and source-relative drift0.46947. The paired gain grows across all strata and Recall is substantially higher, with one fewer empty case; Precision is lower and mean volume151.5 voxels/case above control. This is promising but volume growth merits continued monitoring.

C11 @500 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.319230 vs0.310472, paired Δ+0.008759 (16 higher,10 tied,18 lower); mIoU+0.006479, Precision−0.002973, Recall+0.017117 and mean predicted volume+159.11 voxels/case; both have9/44 empty predictions. Paired bootstrap (100,000 resamples, seed3507) gives95% CI[+0.002500,+0.015875]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive:+0.011704,+0.008638,+0.003459. C11 has235 optimizer steps, cumulative update norm0.57268 and source-relative drift0.50437. The gain remains substantial across groups and Recall is+0.0171, but Precision is lower and predicted volume is159 voxels/case higher; continue monitoring whether volume growth remains controlled.

C11 @550 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.320845 vs0.312024, paired Δ+0.008822 (16 higher,9 tied,19 lower); mIoU+0.006389, Precision−0.003789, Recall+0.018639 and mean predicted volume+168.05 voxels/case; both have9/44 empty predictions. Paired bootstrap (100,000 resamples, seed3557) gives95% CI[+0.002417,+0.016030]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are+0.011116,+0.011811,+0.002125. C11 has258 optimizer steps, cumulative update norm0.62870 and source-relative drift0.55505. The positive difference remains across all strata, with Recall+0.0186 and Precision−0.0038; volume is168 voxels/case above control. Continue monitoring the Precision/volume tradeoff through the later budget.

C11 @600 vs matched fixed-cache C4/B3 sourceweight1 LR5e-6: Dice0.325408 vs0.312854, paired Δ+0.012555 (16 higher,9 tied,19 lower); mIoU+0.009118, Precision−0.003960, Recall+0.025126 and mean predicted volume+213.20 voxels/case; C11 has8 empty cases vs9/44. Paired bootstrap (100,000 resamples, seed3607) gives95% CI[+0.002930,+0.023867]. Source-Dice strata (<0.1,0.1–0.5,>0.5; n=22/10/12) are all positive:+0.017338,+0.015854,+0.001036. C11 has283 optimizer steps, cumulative update norm0.69284 and source-relative drift0.61454. This is a strong paired gain across all strata with substantially higher Recall and one fewer empty case; Precision is lower and volume is213 voxels/case higher. Continue to the full budget while monitoring volume growth.

C10 @750 (no uncapped reference validation exists at this node): mean Dice0.319809, mIoU0.241327, Precision0.350670, Recall0.401019 and mean predicted volume2,871.39 voxels/case; 7/44 cases are empty. Relative to @700, mean Dice falls0.001255 and volume rises77.14 voxels/case. C10 has355 optimizer steps, cumulative update norm0.81253 and source-relative drift0.72106, with the0.0025 cap active. This is a small reversal accompanied by continued volume/Recall growth; continue tracking subsequent nodes.

C10 @800 (no uncapped reference validation exists at this node): mean Dice0.321193, mIoU0.242090, Precision0.344313, Recall0.410102 and mean predicted volume2,972.23 voxels/case; 6/44 cases are empty. Relative to @750, mean Dice rises+0.001384 and volume rises+100.84 voxels/case. C10 has380 optimizer steps, cumulative update norm0.87503 and source-relative drift0.77944; the0.0025 cap remains active. Dice recovers slightly while Recall and volume continue to grow; monitor Precision, empty count and volume at subsequent nodes.

C10 @850 (no uncapped reference validation exists at this node): mean Dice0.319119, mIoU0.240942, Precision0.347876, Recall0.419294 and mean predicted volume3,095.18 voxels/case; 4/44 cases are empty. Relative to @800, mean Dice falls0.002074 and volume rises122.95 voxels/case. C10 has405 optimizer steps, cumulative update norm0.93745 and source-relative drift0.83740; the latest step is0.002442 under the0.0025 limit. Recall and volume continue to rise as Precision falls, with fewer empty cases; keep monitoring whether the Dice reversal and expansion become sustained.

C10 @950 (no uncapped reference validation exists at this node): mean Dice0.318992, mIoU0.241826, Precision0.338254, Recall0.440261 and mean predicted volume3,511.70 voxels/case; 3/44 cases are empty. Relative to @900, mean Dice rises+0.003141 and volume rises+240.86 voxels/case. C10 has450 optimizer steps, cumulative update norm1.04314 and source-relative drift0.93334; the cap remains binding. Recall/volume are still increasing and Precision is declining; average predicted volume remains below average GT volume, so continue while monitoring for a sustained quality collapse.


C10 @1000（无高学习率未限步长参考组的对应验证点）：mean Dice0.316064、mIoU0.239179、Precision0.331554、Recall0.442027、HD95/ASD均值为inf；预测体积3,746.68 voxels/case，GT均值3,951.84，3/44为空预测。相对@950，Dice下降0.002928，Precision下降0.006700，Recall增加0.001766，预测体积增加234.98，空预测数不变；相对局部峰值@800，Dice低0.005129，而预测体积增加774.45。C10累计474个optimizer steps（@950为450），累计更新范数1.10314、相对源参数漂移0.98873，步长上限仍在本节点绑定；训练摘要记录High/Low非有限梯度计数分别8/5，训练过程仍继续产生有限参数更新。连续节点显示前景体积/Recall上升且Precision走低，Dice自@800总体偏弱，但当前体积尚略低于GT均值且没有出现多节点急剧崩塌；保留运行至下一验证门，重点复核Dice、Precision、体积比例与非有限梯度计数，不将单点下降单独作为停止依据。


C11 @650 vs matched fixed-cache C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.328465 vs0.315039，paired Δ+0.013426（17例更高、9平、18更低）；mIoU+0.009789，Precision−0.003798，Recall+0.028399，平均预测体积+237.66 voxels/case（C11绝对均值2,874.20，GT均值3,951.84），两组均8/44空预测。病例配对bootstrap（100,000次，seed3657）95% CI[+0.003008,+0.025833]，不跨零。按匹配源预测Dice分层（<0.1、0.1–0.5、>0.5；n=18/11/15）增益分别+0.001619、+0.035043、+0.011742，三个分层皆正，主要改善来自中间层。C11累计650 visits、306 optimizer steps，累计更新范数0.74933、相对源参数漂移0.66588，最新单步范数0.002617；High/Low非有限梯度计数仍为8/5（运行累计）。对照窗口至此结束；后续节点只做绝对趋势监测。配对增益持续且置信区间为正，Recall上升较大、Precision略降，预测体积增加但仍低于GT均值，故继续完整训练并关注前景扩张。


C10 @1050（无对应未限步长参考验证）：mean Dice0.314676、mIoU0.238049、Precision0.323415、Recall0.444840、预测体积4,074.55 voxels/case，高于GT均值3,951.84（+122.70，约+3.1%），仅2/44为空预测。相对@1000，Dice−0.001388（病例配对bootstrap 100,000次，seed41050，95% CI[−0.005637,+0.002786]，跨零；26例下降、5平、13上升），Precision−0.008139、Recall仅+0.002813、预测体积+327.86。相对@800局部最佳Dice节点，Dice−0.006517、预测体积+1,102.32（空预测从6降到2）；期间多个验证点表现为体积/Recall扩张、Precision走低，单节点配对区间虽不确定，但联合趋势显示扩张已超过GT均值而质量持续回落。C10累计1,050 visits、498 optimizer steps，累计更新范数1.16176、相对源参数漂移1.04152，步长上限仍频繁绑定；训练累计非有限梯度High/Low计数为8/5。依据计划的多验证节点+Precision/Recall/体积坍塌门，停止该臂，保留latest @1050及best @800（Dice0.321193）。C10说明0.0025单步限幅仍无法抵消sourceweight3配置下逐步前景扩张，后续不再沿该支路增加步数。


C12 已排入 GPU0：对 C11 B3 + ROI 内 sqrt(PE) + LR5e-6 做 seed43 独立随机复现，沿用 C6 固定、无GT伪标签/不确定性数组的只读源缓存，复制独立元数据；所有训练仍独立从冻结 VoxTell 源权重开始。设置与C11相同，唯一训练随机种子由42改为43。动机是区分C11截至@650的正向配对信号是否可复现，并复核其Recall/体积扩张风险。到@650前使用相同C4/B3/LR5e-6对照；之后仅作绝对趋势监测。


C11 @700（匹配控制仅到@650）：mean Dice0.328674、mIoU0.248412、Precision0.351623、Recall0.418202，预测体积2,979.89 voxels/case，GT均值3,951.84，6/44为空预测。相对@650，Dice+0.000210、Precision−0.007083、Recall+0.007504、体积+105.68，空预测少2；Dice基本持平，局部体积增幅约3.7%，仍低于GT均值约24.6%。累计700 visits、330 optimizer steps，更新范数累计0.81162、相对源漂移0.72351；High/Low非有限梯度计数8/5。首个无匹配控制节点未见质量崩落，但Precision下降和Recall/体积继续扩张，继续观察。


C11 @750（无同节点匹配控制）：mean Dice0.325405、mIoU0.245447、Precision0.364087、Recall0.423943，预测体积3,110.82 voxels/case，5/44为空预测。相对@700，Dice−0.003269、mIoU−0.002965，但Precision回升+0.012464、Recall+0.005741、体积+130.93，空预测少1；相对@650仍Dice−0.003059、体积+236.61。体积约为GT均值的78.7%，Precision并未延续下滑，单节点Dice回落不足以触发停止条件。累计750 visits、355 optimizer steps，累计更新范数0.88531、相对源漂移0.79144；非有限梯度累计计数High/Low=8/5。继续完整预算，监测Dice是否回升及体积的后续速度。


C12 seed43 @50 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.284099 vs0.284324，配对Δ−0.000225（14高、23平、7低），100,000次病例bootstrap（seed4357）95% CI[−0.001161,+0.000377]，跨零；mIoU−0.000239，Precision+0.000641、Recall−0.000672、预测体积−2.48 voxels/case，空预测均13/44。该早期节点符合无差异，尚不能评估C11中后期收益是否复现。C12 @0 Dice0.283467与C11/源模型基线一致；@50累计17 optimizer steps，累计更新范数0.03651、相对源漂移0.02659；High/Low非有限梯度计数7/4，均由现有训练逻辑跳过。继续至@650完成独立随机种子的配对复核。


C11 @800（该验证点已无匹配控制）：mean Dice0.321971、mIoU0.243393、Precision0.347903、Recall0.435778，预测体积3,292.66 voxels/case（GT均值3,951.84的83.3%），4/44为空预测。相对@750，Dice−0.003434、Precision−0.016184、Recall+0.011835、体积+181.84，空预测少1；病例配对bootstrap（100,000次，seed51550）95% CI[−0.015143,+0.005734]，跨零。相对@650 Dice−0.006494、体积+418.45、Recall+0.02508。@700→@750→@800 Dice连续回落，且体积扩大/Recall增加；但预测体积仍比GT均值低约16.7%，点间配对区间较宽，尚未达到类似C10的扩张越过GT均值门。C11已800 visits、380 optimizer steps，累计更新范数0.95830、源参数相对漂移0.85876。继续到下一节点复核质量回落是否持续以及扩张速度，暂不因单点结果或宽区间提前停止。


C12 seed43 @100 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.285826 vs0.285666，配对Δ+0.000160（17高、21平、6低），100,000次bootstrap（seed4407）95% CI[−0.000609,+0.000754]，跨零；mIoU+0.000221，Precision−0.000176、Recall+0.000147、预测体积+7.52 voxels/case，双方均13/44空预测。按源Dice分层（<0.1、0.1–0.5、>0.5；n=22/10/12）分别−0.000049、−0.000297、+0.000926，均是早期近零差异。C12累计100 visits、40 optimizer steps，累计更新范数0.09591、相对源漂移0.07835。相比C11在@100的+0.000579，此 seed43 复制臂同样没有可辨别的早期质量差异；后续中期节点才是复现判断窗口。


C11 @850（无同节点匹配控制）：mean Dice0.320741、mIoU0.243415、Precision0.336532、Recall0.448551，预测体积3,632.09 voxels/case（GT均值3,951.84的91.9%），3/44为空预测。相对@800，Dice−0.001230、Precision−0.011371、Recall+0.012773、体积+339.43，空预测少1；@800→@850配对Dice bootstrap（100,000次，seed52650）95% CI[−0.010125,+0.006676]跨零。更长趋势@700→@850中，Dice从0.328674降到0.320741，体积增加652.20，Precision−0.015091、Recall+0.030349、空预测减少3。C11累计850 visits、405 optimizer steps，累计更新范数1.03229、源参数相对漂移0.92788；非有限梯度累计High/Low为8/5。连续质量下降与前景扩张已明显，当前体积仍低于GT均值，因此在@900做最后一次停止门核验：若Dice/Precision继续下行且体积越过GT均值，则按持续扩张停止；若未同时满足，继续小步监测，不仅凭单点下降判停。


C12 seed43 @150 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.289073 vs0.288741，pairedΔ+0.000331（17高、18平、9低），100,000次bootstrap（seed4457）95% CI[−0.000437,+0.001072]跨零；mIoU+0.000365、Precision−0.000290、Recall+0.000725、预测体积+21.73 voxels/case，C12空预测13/44、对照12/44。按源Dice层（<0.1、0.1–0.5、>0.5；n=22/10/12）差值分别+0.000001、+0.000245、+0.001009，整体仍近零。累计150 visits、65 optimizer steps，累计更新范数0.16689、源相对漂移0.14392，累计非有限梯度High/Low=9/4。C12在@50、@100、@150尚无可辨别收益，继续预定匹配窗口至@650以检查C11中期提升能否复现。


C11 @900（无同节点匹配控制）：mean Dice0.321915、mIoU0.244569、Precision0.331178、Recall0.460871，预测体积4,014.89 voxels/case，略高于GT均值3,951.84（+63.05，+1.6%），3/44为空预测。相对@850，Dice反弹+0.001175（病例bootstrap 100,000次，seed53750，95% CI[−0.004986,+0.007465]跨零），Precision−0.005354、Recall+0.012320、预测体积+382.80。对比@700峰值，Dice仍低0.006759，Precision低0.020445、Recall高0.042669、体积高1,035.00，前景扩张和质量权衡持续；本节点刚越GT均值但Dice没有继续下跌，故不满足联合停止门，不能只因越线立即停。累计900 visits、429 optimizer steps，累计更新范数1.09646、源相对漂移0.98740，非有限梯度High/Low累计8/5。继续到@950重点观察Dice和Precision是否与持续体积扩张共同转坏；若质量稳定或改善则继续预算。


C12 seed43 @200 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.290645 vs0.290073，配对Δ+0.000572（13高、15平、16低），bootstrap100,000次（seed4507）95% CI[−0.001179,+0.002490]跨零；mIoU+0.000277、Precision−0.008737、Recall+0.001793、预测体积+51.09 voxels/case，空预测均11/44。源Dice分层差值（<0.1、0.1–0.5、>0.5；n=22/10/12）为+0.001227、−0.001151、+0.000806。累计200 visits、90 optimizer steps，更新范数累计0.23605、源相对漂移0.20806，High/Low非有限梯度累计9/4。该配对差异仍小且不确定，Precision略低；seed43截至@200尚未复现C11@200的显著小幅正差异，继续中期窗口。


C11 @950（无同节点匹配控制）：mean Dice0.325459、mIoU0.248099、Precision0.326751、Recall0.477117，预测体积4,549.43 voxels/case（GT均值3,951.84的115.1%），仅1/44为空预测。相对@900，Dice回升+0.003543、mIoU+0.003530，但Precision−0.004427、Recall+0.016246、体积+534.55，空预测少2；点间配对bootstrap（100,000次，seed53950）95% CI[−0.003067,+0.010455]跨零（16高、1平、27低），提升来自少数较大增幅个案。尽管体积已明显超过GT均值，Dice本节点回升，故不把单一体积阈值作为停止条件。C11累计950 visits、450 optimizer steps，累计更新范数1.15288、源相对漂移1.03884，High/Low非有限梯度累计8/5。继续到@1000；若Dice持续改善可继续预算，若扩张继续而质量指标再次多节点回落则停止并保留最佳@700（0.328674）及@950检查点。


C11 @1000（无匹配参考节点）：mean Dice0.323830、mIoU0.246839、Precision0.310438、Recall0.490997，预测体积5,517.91 voxels/case（GT均值3,951.84的139.6%），0/44为空预测。相对@950，Dice−0.001628（100,000次病例配对bootstrap，seed54000，95% CI[−0.007726,+0.004256]跨零；13升、31降），Precision−0.016313、Recall+0.013880、预测体积+968.48。体积自@700增加2,538.02（+85.2%），Precision从0.351623降至0.310438，Recall升0.072795；虽Dice仍高于源基线，但该多节点扩张持续且前景预测约为GT均值1.40倍，按计划停止门终止C11。保留latest@1000及best@700（Dice0.328674）。C11累计1,000 visits、474 optimizer steps，累计更新范数1.23290、源相对漂移1.11280，累计非有限梯度High/Low=8/5。此结果将C13的机制假设聚焦为：在相同B3与ROI sqrt(PE)机制上限制单次LoRA更新，测试能否延缓前景扩张。

C12 seed43 @250 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.294945 vs0.292882，pairedΔ+0.002062（11高、14平、19低），bootstrap100,000次（seed4557）95% CI[−0.000419,+0.004976]跨零；mIoU+0.001179、Precision−0.004217、Recall+0.003006、预测体积+67.98 voxels/case，空预测均11/44。源Dice三层（<0.1、0.1–0.5、>0.5；n=22/10/12）均正：+0.003641、+0.000419、+0.000539。累计250 visits、115 optimizer steps，累计更新范数0.29780、源相对漂移0.26411，High/Low非有限梯度累计9/4。seed43至@250出现跨层同向但不显著的小幅收益，保持复现臂继续到@650。

C13已排入物理GPU1：相对C11仅增加`max_step_norm=0.002`，其余方法设置与seed42相同，使用独立冻结源初始化和C6的只读固定缓存克隆。步长上限低于C11近期约0.0026–0.0040的实际单步更新，直接针对源相对漂移过1.1与体积139.6%GT均值问题；不把它视为已有效，需配对观察Dice保留程度和前景扩张速度。


C12 seed43 @300 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.302740 vs0.299763，pairedΔ+0.002977（13高、13平、18低），bootstrap100,000次（seed4657）95% CI[−0.000365,+0.007171]跨零；mIoU+0.001563、Precision−0.001413、Recall+0.004763、预测体积+82.73 voxels/case，双方均11/44空预测。源Dice分层差（<0.1、0.1–0.5、>0.5；n=22/10/12）为+0.006081、+0.000472、−0.000625，改善集中于低基线层，高基线层略负。累计300 visits、140 optimizer steps，累计更新范数0.35619、源相对漂移0.31675，High/Low非有限梯度累计9/4。较@250正差扩大，但CI仍跨零且并非所有分层同向；需要后续验证判断复现稳健性。

C13 @0通过基线复核：mean Dice0.283467、mIoU0.217583，与源模型及其他臂一致；参数更新上限配置为0.002，正式训练已开始。


C13 @50（max_step_norm0.002）基线评估Dice0.284374、mIoU0.218376、Precision0.367978、Recall0.338482，与源模型@0 Dice0.283467接近。对同seed、无步长上限C11 @50，Dice差−0.000153（6高、27平、11低；bootstrap100,000次，seed5350，95% CI[−0.000400,+0.000040]跨零），Precision−0.000008、Recall−0.000309、预测体积−1.77，空预测同为13/44。相对固定C4对照，Dice差+0.000050（bootstrap seed5351 CI[−0.000155,+0.000303]），同样近零。累计50 visits、19 optimizer steps，单步上限实际绑定，累计更新范数0.03795、源相对漂移0.02841，非有限梯度High/Low累计7/4。首节点显示限步臂仍复现初期近零差异、更新漂移较小；尚无足够训练量判断其能否阻止中后期扩张，继续完整预算和配对观察。


C12 seed43 @350 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.307715 vs0.306679，pairedΔ+0.001036（14高、12平、18低），bootstrap100,000次（seed4707）95% CI[−0.002011,+0.004373]跨零；mIoU−0.000153、Precision−0.003742、Recall+0.003947、预测体积+80.98 voxels/case，空预测均11/44。分层差（<0.1、0.1–0.5、>0.5；n=22/10/12）为+0.004327、−0.000443、−0.003765，增益集中在低基线Dice，高基线层为负。累计350 visits、164 optimizer steps，累计更新范数0.41099、源相对漂移0.36614，High/Low非有限梯度累计9/4。seed43仍只有低基线层得到改善，未复现C11@350跨层正增益；当前证据提示收益对随机种子/高质量病例保留较敏感，继续到@650完成预设配对窗口。


C13 @100（max_step_norm0.002）mean Dice0.285744、mIoU0.219390、Precision0.362656、Recall0.341340，预测体积未见异常。与同seed无上限C11 @100相比，配对Dice差−0.000501（12高、20平、12低；bootstrap100,000次，seed5450，95% CI[−0.001298,+0.000222]跨零），Precision+0.000613、Recall−0.001165、体积−13.05 voxels/case，空预测均13/44。与固定C4对照的Dice差+0.000078（bootstrap seed5451，95% CI[−0.000135,+0.000338]），近零。相对固定对照的三个源Dice层（<0.1、0.1–0.5、>0.5；n=22/10/12）差值−0.000017、+0.000333、+0.000041，均很小。累计100 visits、41 optimizer steps，步长上限持续绑定；累计更新范数0.08195、源相对漂移0.06757，High/Low非有限梯度累计8/4。C11 @100曾有41 optimizer steps、累计更新范数0.10051，因此C13漂移路径约低18%，但当前质量仍未与C11区分；继续后续验证，重点看中程Dice和体积变化。


C12 seed43 @400 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.308331 vs0.310287，pairedΔ−0.001957（9高、13平、22低），bootstrap100,000次（seed4757）95% CI[−0.004672,+0.000631]跨零；mIoU−0.002176、Precision−0.005379、Recall+0.001665、预测体积+80.82 voxels/case，空预测均11/44。分层差（<0.1、0.1–0.5、>0.5；n=22/10/12）为−0.000131、−0.004936、−0.002819，三个分层均无正均值。累计400 visits、187 optimizer steps，更新范数累计0.45121、源相对漂移0.39853，High/Low非有限梯度累计9/4。其更新幅度与C11 @400接近（186 steps、累计更新0.47169），但质量明显不同；C12到@300的微弱收益已消失，C11的高LR PE校准收益存在随机种子敏感迹象。继续@450–@650判断该差距是否持续，再决定是否保留此机制。


C13 @150（max_step_norm0.002）：mean Dice0.287938、mIoU0.221162、Precision0.359523、Recall0.345495。对同seed无上限C11，paired Dice差−0.001280（14高、17平、13低；bootstrap100,000次，seed5550，95% CI[−0.003236,+0.000429]跨零），预测体积−27.39 voxels/case，空预测多1（13 vs12）；对固定C4对照的Dice差−0.000803（bootstrap seed5551，95% CI[−0.002385,+0.000417]），预测体积−10.77，Precision−0.000974、Recall−0.001090。相对固定对照源Dice分层差（<0.1、0.1–0.5、>0.5；n=22/10/12）全为小负值：−0.001309、−0.000174、−0.000400。累计150 visits、66 optimizer steps，单步限幅持续绑定；累计更新范数0.13195、源相对漂移0.11394，较C11@150更新范数0.16339低约19%。限幅带来更小体积和参数漂移，但早期Dice略低；效应尚小且不显著。继续到中期节点，验证是否能以较低过扩张换取稳定质量。


C12 seed43 @450 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice0.310492 vs0.311305，pairedΔ−0.000813（10高、11平、23低），bootstrap100,000次（seed4857）95% CI[−0.004750,+0.003152]跨零；mIoU−0.001638、Precision−0.006594、Recall+0.005230、预测体积+148.43 voxels/case，空预测9/44 vs10/44。分层差（<0.1、0.1–0.5、>0.5；n=22/10/12）为+0.001440、−0.001398、−0.004456，仍主要只改善低基线Dice，中高层为负。累计450 visits、212 optimizer steps，累计更新范数0.50571、源相对漂移0.44666，非有限梯度High/Low累计9/4。相对@400，绝对Dice回升约0.00216，但配对差仍略负且不确定，尚未见体积/空预测爆发；继续预定窗口至@650以形成最终复现判断。

C12 seed43 @500 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice 0.316203 vs 0.310472, paired Δ+0.005731 (15 higher,10 tied,19 lower); 100,000-case paired bootstrap (seed4907) 95% CI [−0.001447,+0.013349], crossing zero. mIoU +0.003092, Precision −0.008959, Recall +0.019274, mean predicted volume +284.93 voxels/case; both have 9/44 empty predictions. By initial source-Dice strata (<0.1, 0.1–0.5, >0.5; n=22/10/12), Dice differences are +0.009489, +0.006121, and −0.001483. Compared with @450, the average paired gap turned from −0.000813 to +0.005731, but the interval remains wide and the increase accompanies lower Precision/higher Recall and volume; this is not yet a robust replication of C11. C12 has completed 500 visits; continue the preplanned matched window to @650.

C13 update cap 0.002 @200: mean Dice 0.289658, mIoU 0.222477, Precision 0.359855, Recall 0.348812, predicted volume 2,346.68 voxels/case, 12/44 empty. Versus same-seed uncapped C11 @200, paired Dice Δ−0.001537 (14 higher,14 tied,16 lower), bootstrap 100,000 (seed5600) 95% CI [−0.003572,+0.000201]; mIoU −0.001124, Precision −0.022611, Recall −0.003271, volume −34.48, with 12 vs 11 empty. Versus fixed C4 @200, Dice Δ−0.000415 (11 higher,19 tied,14 lower), seed5601 CI [−0.001371,+0.000495]; Precision −0.022685, Recall −0.000929, volume −11.66, with 12 vs 11 empty. By initial source-Dice strata (n=22/10/12), C13−C4 differences are −0.000583/+0.000535/−0.000899. The cap reduces volume only modestly and has no discernible Dice benefit at this early node; its Precision deficit is material enough to monitor. Continue to the planned next nodes rather than stopping on this single comparison.

C12 seed43 @550 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice 0.322588 vs 0.312024, paired Δ+0.010565 (15 higher,9 tied,20 lower); paired bootstrap 100,000 (seed4957) 95% CI [−0.000848,+0.022901], still crosses zero. mIoU +0.006373, Precision −0.010372, Recall +0.031054, mean predicted volume +380.50 voxels/case; empty predictions 8 vs9/44. By initial source-Dice strata (<0.1, 0.1–0.5, >0.5; n=22/10/12), paired differences are +0.016369, +0.015013, and −0.003782. The mean gap widened from +0.005731 at @500, but uncertainty remains large, the highest-baseline stratum is negative, and the increase is linked to Recall/volume expansion and lower Precision. Continue through @650 to finish the planned replication window and assess whether the expansion remains controlled.

C13 update cap 0.002 @250: mean Dice 0.291235, mIoU 0.223582, Precision 0.373680, Recall 0.352924, predicted volume 2,395.11 voxels/case, 11/44 empty. Versus same-seed uncapped C11 @250, paired Dice Δ−0.003821 (17 higher,12 tied,15 lower), 100,000-case bootstrap (seed5650) 95% CI [−0.008005,−0.000599], fully negative; mIoU −0.002229, Precision +0.003670, Recall −0.005194, volume −47.23, with equal empty counts. Versus fixed C4 @250, Δ−0.001647 (13 higher,15 tied,16 lower), seed5651 CI [−0.004733,+0.000391], crossing zero; mIoU −0.000956, Precision +0.002780, Recall −0.001627, volume −12.00, also 11 empty. By initial source-Dice strata against C4 (n=22/10/12), differences are −0.003074/−0.000172/−0.000260, so the deficit is concentrated in low-baseline cases. This is the third consecutive node with a negative C13–C11 mean Dice gap; at @250 its interval falls below zero, while the cap reduces average volume by only 47 voxels/case and does not change empty count. This weakens the cap's quality-retention case, but there is not yet a multi-node expansion trajectory to compare against. Continue to the next fixed nodes for a short additional assessment of whether the gap persists or closes; do not treat the cap as beneficial based on the smaller update drift alone.

C12 seed43 @600 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6: Dice 0.324260 vs 0.312854, paired Δ+0.011406 (14 higher,8 tied,22 lower); 100,000-case bootstrap (seed5057) 95% CI [−0.003249,+0.026882], crossing zero. mIoU +0.006853, Precision −0.014051, Recall +0.036934, mean predicted volume +468.02 voxels/case; 7 vs9/44 empty predictions. By initial source-Dice strata (<0.1, 0.1–0.5, >0.5; n=22/10/12), differences are +0.019467, +0.017581, and −0.008519. Relative to @550 the mean gap is similar, while the volume/recall expansion and Precision deficit grew; the high-baseline group remains negative. Continue to the preplanned @650 endpoint, but interpret any mean gain alongside these tradeoffs.

C13 update cap 0.002 @300: mean Dice 0.295641, mIoU 0.226303, Precision 0.370377, Recall 0.358915, predicted volume 2,450.43 voxels/case, 11/44 empty. Versus same-seed uncapped C11 @300, paired Dice Δ−0.009618 (16 higher,12 tied,16 lower); 100,000-case bootstrap (seed5700) 95% CI [−0.020562,−0.002133], fully negative; mIoU −0.006289, Precision −0.003786, Recall −0.010693, volume −80.23, empty count unchanged. Versus matched fixed C4 @300, Δ−0.004123 (13 higher,14 tied,17 lower), seed5701 95% CI [−0.011232,+0.000311], crossing zero; mIoU −0.002394, Precision −0.001671, Recall −0.003027, volume −21.70, 11 empties in each. This is a widening deficit from C11 at @150–@250; the cap's present volume reduction is small. Continue a bounded assessment through @500–@600 because the uncapped expansion phenotype arose later; stop earlier only if subsequent nodes sustain this quality deficit without a material stability gain.

C12 seed43 @650 vs matched C4/B3/sourceweight1/anchor0.5/LR5e-6 (end of preplanned matched replication window): Dice 0.325558 vs 0.315039, paired Δ+0.010520 (12 higher,7 tied,25 lower); 100,000-case bootstrap (seed5157) 95% CI [−0.005441,+0.027490], crossing zero. mIoU +0.006365, Precision −0.014485, Recall +0.037794, mean predicted volume +507.32 voxels/case; 6 vs8/44 empty. By initial source-Dice strata (<0.1, 0.1–0.5, >0.5; n=22/10/12), differences are +0.018503, +0.019899, and −0.011933. Thus seed43 did not reproduce C11's statistically supported matched gain: the mean improvement is uncertain, restricted to lower/mid initial quality, and accompanies lower Precision/greater volume while initially high-quality cases regress. The matched replication window is complete. Continue C12 toward the fixed 2,000-visit budget absent a multi-node expansion collapse gate, now monitoring absolute quality and predicted volume rather than attributing an unreplicated causal gain.

C13 update cap 0.002 @350: mean Dice 0.302144, mIoU 0.230438, Precision 0.374147, Recall 0.366285, predicted volume 2,508.25 voxels/case, 11/44 empty. Versus same-seed uncapped C11 @350, paired Dice Δ−0.010731 (15 higher,12 tied,17 lower); 100,000-case bootstrap (seed5750) 95% CI [−0.022930,−0.001936], fully negative. mIoU −0.007151, Precision +0.000401, Recall −0.014073, volume −113.66, empty unchanged. Versus fixed C4 @350, Δ−0.004535 (15 higher,14 tied,15 lower), seed5751 CI [−0.013234,+0.000977], crossing zero; mIoU −0.003025, Precision +0.001115, Recall −0.003898, volume −30.07, with 11 empties each. Relative to @250, the same-seed deficit persists/widens (−0.003821 to −0.009618 to −0.010731 from @250–@350), with bootstrap intervals below zero at all three nodes and only a modest volume reduction. Continue the bounded @500–@600 assessment already set in the queue to distinguish delayed adaptation from an ineffective cap before terminating the arm.

C12 seed43 @700 (post matched window; descriptive against independent-seed C11 @700, not a seed-matched causal contrast): mean Dice 0.326568, mIoU 0.246273, Precision 0.363243, Recall 0.432974, predicted volume 3,316.36 voxels/case, 5/44 empty. C11 @700 was Dice 0.328674, Precision 0.351623, Recall 0.418202, volume 2,979.89, 6 empty. Descriptive C12−C11 differences are Dice −0.002106, mIoU −0.002138, Precision +0.011620, Recall +0.014772, volume +336.48. C12's predicted volume is still below the GT mean (3,951.84; 83.9%), but the expanding volume and recall accompanied no absolute Dice advantage over C11 at this node. Continue fixed-budget absolute monitoring and apply the same multi-node expansion gate.

C13 update cap 0.002 @400: mean Dice 0.307036, mIoU 0.233603, Precision 0.374062, Recall 0.371925, predicted volume 2,553.80 voxels/case, 11/44 empty. Versus same-seed uncapped C11 @400, paired Dice Δ−0.009310 (18 higher,10 tied,16 lower), 100,000-case bootstrap (seed5800) 95% CI [−0.019764,−0.001193], fully negative; mIoU −0.006475, Precision +0.001977, Recall −0.013993, volume −120.82, with 11 vs10 empties. Versus fixed C4 @400, Δ−0.003251 (17 higher,14 tied,13 lower), seed5801 CI [−0.010718,+0.001988], crossing zero; mIoU −0.002172, Precision +0.001104, Recall −0.001740, volume −11.66, with 11 vs11 empties. The same-seed Dice gap remains about −0.009 after @300 and volume is only121 voxels/case lower; the bounded assessment continues to @500–@600 to test whether a later stability advantage emerges.

C12 seed43 @750 (post matched window; independent-seed C11 comparison is descriptive): mean Dice 0.319846, mIoU 0.241323, Precision 0.344773, Recall 0.439442, predicted volume 3,508.86 voxels/case (88.8% of GT mean), 4/44 empty. Relative to @700, Dice −0.006722, Precision −0.018470, Recall +0.006468, volume +192.50, and one fewer empty prediction. C11 @750 measured Dice 0.325405, Precision 0.364087, Recall 0.423943, volume 3,110.82, 5 empty; descriptive C12−C11 differences are Dice −0.005559, Precision −0.019314, Recall +0.015499, volume +398.05. The node shows quality decline coupled with increasing volume/recall, but volume remains below GT mean and this is a single post-window node; continue to the next validation and use the multi-node expansion gate.

C13 update cap 0.002 @450: mean Dice 0.309831, mIoU 0.235408, Precision 0.372956, Recall 0.376040, predicted volume 2,585.05 voxels/case, 11/44 empty. Versus same-seed uncapped C11 @450, paired Dice Δ−0.009998 (17 higher,9 tied,18 lower), bootstrap 100,000 (seed5850) 95% CI [−0.019384,−0.002104], fully negative; mIoU −0.007529, Precision +0.003692, Recall −0.015629, volume −126.59, and 11 vs9 empties. Versus fixed C4 @450, Δ−0.001473 (18 higher,13 tied,13 lower), seed5851 CI [−0.007556,+0.003442]; mIoU −0.001177, Precision +0.000570, Recall +0.001667, volume +24.91, with 11 vs10 empties. Thus the cap is near the fixed baseline but persistently about0.01 Dice below same-seed C11, while its volume reduction is modest and empty count is higher. Continue to @500–@600 as the decision window already set; no current evidence supports retaining the cap as a quality improvement.

C12 seed43 @800: mean Dice 0.317076, mIoU 0.239421, Precision 0.337034, Recall 0.443036, predicted volume 3,754.41 voxels/case (95.0% of GT mean 3,951.84), 3/44 empty. Across @700→@750→@800, Dice fell 0.326568→0.319846→0.317076, Precision 0.363243→0.344773→0.337034, Recall rose 0.432974→0.439442→0.443036, volume rose 3,316.36→3,508.86→3,754.41, and empty count fell 5→4→3. This is now a sustained adverse quality/foreground-expansion trajectory; volume remains just under the GT mean, so take one further @850 gate node. If Dice/Precision decline and volume continues past GT mean, stop C12 at that collapse gate while retaining best/latest checkpoints.

C13 update cap 0.002 @500: mean Dice 0.309713, mIoU 0.235286, Precision 0.372648, Recall 0.374041, predicted volume 2,564.57 voxels/case, 11/44 empty. Versus same-seed uncapped C11 @500, paired Dice Δ−0.009517 (20 higher,9 tied,15 lower), 100,000-case bootstrap (seed5900) 95% CI [−0.018405,−0.001757], fully negative; mIoU −0.007038, Precision +0.003841, Recall −0.015348, volume −129.98, with 11 vs9 empties. Versus fixed C4 @500, Δ−0.000758 (17 higher,12 tied,15 lower), seed5901 CI [−0.005790,+0.003538], crossing zero; mIoU −0.000559, Precision +0.000868, Recall +0.001769, volume +29.14, and 11 vs9 empties. The cap remains indistinguishable from the fixed baseline and about0.0095 Dice below uncapped C11; it has not yet shown a meaningful foreground-volume advantage over fixed C4. Continue through the final planned @550/@600 decision nodes, then terminate as ineffective if no later stability benefit emerges.

C12 seed43 @850 collapse gate: mean Dice 0.314746, mIoU 0.237623, Precision 0.331559, Recall 0.447446, predicted volume 4,124.61 voxels/case (104.4% of GT mean 3,951.84), 3/44 empty. Relative to @800, paired Dice Δ−0.002330 (12 higher,4 tied,28 lower); case bootstrap 100,000 (seed5857) 95% CI [−0.008380,+0.003548] crosses zero; mIoU −0.001797, Precision −0.005474, Recall +0.004410, volume +370.20, empty unchanged. The four-node @700→@850 trajectory has Dice 0.326568→0.319846→0.317076→0.314746; Precision 0.363243→0.344773→0.337034→0.331559; Recall 0.432974→0.439442→0.443036→0.447446; predicted volume 3,316→3,509→3,754→4,125; empty cases 5→4→3→3. This meets the predeclared multi-node expansion/quality-decline gate: volume crossed the GT mean while Dice and Precision kept falling. Stop C12 at @850. Preserve latest @850 and best @700 (Dice 0.326568). This seed43 replication did not provide a stable improvement over fixed C4/C11 and developed the same foreground-expansion failure mode; C11's matched @650 benefit is seed-sensitive.

C13 update cap 0.002 @550: mean Dice 0.311960, mIoU 0.236682, Precision 0.371501, Recall 0.377702, predicted volume 2,600.45 voxels/case, 10/44 empty. Versus same-seed uncapped C11 @550, paired Dice Δ−0.008885 (20 higher,9 tied,15 lower), bootstrap 100,000 (seed5950) 95% CI [−0.016883,−0.001793], fully negative; mIoU −0.006630, Precision +0.006286, Recall −0.015895, volume −137.18, and one more empty case. Versus fixed C4 @550, Δ−0.000063 (20 higher,11 tied,13 lower), seed5951 CI [−0.004875,+0.004319]; mIoU −0.000241, Precision +0.002497, Recall +0.002744, volume +30.86, with 10 vs9 empties. The cap tracks the fixed baseline almost exactly and remains about0.009 Dice behind the same-seed C11 arm; volume reduction is small. Complete the final @600 node before classifying the cap as ineffective.

C14 seed44 independent replication launched on GPU0 after C12 reached its @850 expansion gate. The config is an exact C12/C11-method copy with only experiment seed and unique output/cache paths changed; config comparison confirms all method/data/training fields match. It uses an independent frozen VoxTell source initialization, C6 immutable fixed-source arrays with isolated cache metadata, and the same-seed-free matched C4 control through @650. This is a third seed of the B3 + ROI sqrt(PE), LR5e-6 arm to determine whether C11's mid-course matched gain is reproducible beyond seed42; no gain is presumed. C13 continues separately on GPU1 through its final @600 cap decision node.

C14 seed44 @0 baseline check: mean Dice 0.283467 and mIoU 0.217583, exactly matching the common frozen-source initialization to stored precision. Independent training is underway on GPU0. The run logs one non-finite Low-gradient warning at startup, handled by existing training behavior; this is recorded and not a reason to alter the protocol.

C13 update-cap decision at @600: mean Dice 0.314385, mIoU 0.238464, Precision 0.370058, Recall 0.381452, predicted volume 2,633.18 voxels/case, 9/44 empty. Versus same-seed uncapped C11 @600, paired Dice Δ−0.011024 (20 higher,9 tied,15 lower), 100,000-case bootstrap (seed6000) 95% CI [−0.021684,−0.001581], fully negative; mIoU −0.008032, Precision +0.007523, Recall −0.020763, volume −172.95 and one more empty. Versus fixed C4 @600, Δ+0.001531 (20 higher,12 tied,12 lower), seed6001 CI [−0.003846,+0.006829], crossing zero; mIoU +0.001086, Precision +0.003563, Recall +0.004363, volume +40.25, empty count equal. Across @250–@600, the cap consistently remains near the fixed C4 trajectory, while same-seed Dice deficits versus C11 persist around0.009–0.011. The apparent volume reduction versus C11 is accompanied by suppressed Recall and does not translate into a volume reduction versus fixed C4. Stop C13 at @600 as ineffective for preserving C11's adaptation gain; retain latest@600 and best@600 (Dice0.314385).

C13 final decision: stop as ineffective at @600. The cap's @600 Dice was essentially the fixed C4 baseline (Δ+0.001531, CI crossing zero) while same-seed C11 remained +0.011 ahead. Volume was not reduced versus fixed C4; the 173-voxel reduction against C11 came with lower Recall and one more empty case. Retained latest@600 and best@600, both Dice 0.314385.

C14 seed44 @50: Dice 0.284407, mIoU 0.218415, Precision 0.368210, Recall 0.338320, volume 2,240.70 voxels/case, 13/44 empty. Versus matched fixed C4, paired Δ+0.000082 (11 higher,27 tied,6 lower), bootstrap 100,000 (seed6050) 95% CI [−0.000105,+0.000331]. Versus same-method C11 seed42 @50, Δ−0.000121 (9 higher,25 tied,10 lower), seed6051 CI [−0.000443,+0.000213]. This is the expected near-zero startup; C14 continues to the @650 replication endpoint.

C15 late-LR annealing launched on GPU1 with a new `train.learning_rate_schedule` mechanism in `trainer.py`: the C11 seed42 method/config runs at 5e-6 through iteration700 and switches to1e-6 at iteration701. Schedule milestones are applied before the update at that iteration, included in training summaries, and current LR is logged. The schedule is checkpoint-resume compatible because it is recomputed from the next iteration index. C15 otherwise copies C11 exactly (same seed, cache protocol, method, data, and budget) with only unique output/cache paths and the declared schedule. This follows the C11 @650–@700 gain window and C12/C11 later expansion trajectory; it tests whether late step-size reduction preserves the gained segmentation while limiting subsequent drift. No outcome is assumed.

C15 @0 baseline reproduces the common source model exactly: mean Dice0.283467, mIoU0.217583. The first logged training step confirms the scheduled LR is5e-6 before the @701 milestone; iteration701 is configured to switch to1e-6. C15 is training on GPU1 while C14 seed44 progresses on GPU0.

C14 seed44 @100: mean Dice 0.286125, mIoU 0.219751, Precision 0.362297, Recall 0.342141, predicted volume 2,278.07 voxels/case, 13/44 empty. Versus fixed C4 @100, paired Δ+0.000460 (13 higher,21 tied,10 lower), 100,000-case bootstrap (seed6100) 95% CI [+0.000013,+0.001041]; mIoU +0.000425, Precision −0.000122, Recall +0.000654, volume +3.55; empty count equal. Versus C11 seed42 @100, Δ−0.000120 (11 higher,22 tied,11 lower), seed6101 CI [−0.000683,+0.000334]; other metric differences are negligible. This is a small early gain with a borderline interval, not evidence yet of replicating C11's mid-course improvement; continue the fixed paired window to @650.

C15 same-seed check @50: C15 metrics are exactly identical to C11 seed42 at @50 (all 44 per-case Dice/IoU/Precision/Recall/volume values match), confirming no schedule effect before the @701 milestone and reproducing the seed-matched trajectory. Against fixed C4, paired Dice Δ+0.000203 (12 higher,24 tied,8 lower), bootstrap 100,000 (seed6151) 95% CI [−0.000101,+0.000537]; mIoU +0.000237, Precision −0.000208, Recall +0.000675, volume +4.86 voxels/case, both 13/44 empty. The validation summary records current LR5e-6 and the configured @701→1e-6 milestone. Continue same-seed comparison through @700, then evaluate annealing.

## C14/C15 update at @150/@100 (2026-11-29 20:25 CST)

C14 seed44 reached @150 with mean Dice 0.287252 and mIoU 0.220688; best is now @150. A paired per-case bootstrap (100,000 resamples, seed 6150) against fixed C4 @150 gives ΔDice −0.001505, 95% CI [−0.003618,+0.000066] (8 higher,20 tied,16 lower). Against C11 seed42 @150, ΔDice is −0.001966, CI [−0.003860,−0.000471] (8 higher,19 tied,17 lower; bootstrap seed 6151). This is a small but statistically negative early replication node against C11. It does not meet the multi-node collapse stop condition, so C14 remains active through the planned @650 paired window. At @150 the summary records 61 optimizer steps, 300 visited cases, cumulative update norm 0.149885, and source-relative drift norm 0.129110.

C15 reached @100 with mean Dice 0.286245 and mIoU 0.219831, exactly matching C11 seed42 per-case metrics at @100 because its schedule has not activated. The schedule remains 5e-6 through @700 and changes to 1e-6 starting at @701. C15 continues to @700 before evaluating annealing. Both workers remain active on separate physical GPUs, with approximately 93–94% GPU utilization and 10.0/10.4 GiB memory use at the latest observation.

C14 @200 reached mean Dice 0.289672 and mIoU 0.222491. Paired Dice Δ vs C4 @200 is −0.000581 (100,000 bootstrap resamples, seed 6200, 95% CI [−0.001887,+0.000734]; 9 higher,19 tied,16 lower); vs C11 seed42 is −0.001523 (seed 6201, CI [−0.002905,−0.000464]; 6 higher,19 tied,19 lower). The independent seed44 trajectory remains below same-method seed42 at this early node. Continue to the predeclared @650 comparison because this is not a multi-node collapse and single-node stopping is disallowed. At @200: 85 optimizer steps, 400 case visits, cumulative update norm 0.211202, source-relative drift 0.186276.

C15 @150 validated at mean Dice 0.289218 and mIoU 0.222074. Its 44 per-case Dice values are exactly identical to C11 seed42 @150 (maximum absolute difference 0), confirming the same trajectory before scheduled annealing. C15 remains at LR5e-6 through @700. Summary: 66 optimizer steps, 600 case visits, cumulative update norm 0.163386 and source-relative drift 0.140157. Continue the planned same-seed run.

C14 @250 improved to mean Dice 0.293256 and mIoU 0.224600. Paired Dice Δ vs C4 @250 is −0.000383 (100,000 bootstrap resamples, seed 6250, 95% CI [−0.001535,+0.000721]; 10 higher,18 tied,16 lower); vs C11 seed42 is −0.001799 (seed 6251, CI [−0.003444,−0.000465]; 6 higher,17 tied,21 lower). The gap to C11 narrowed from @200 but remains significantly negative. Continue the prespecified replication window without stopping at this single node.

C14 @300 validation: mean Dice 0.299930, mIoU 0.228756. Paired Dice Δ vs C4 @300 is −0.001864 (100,000 bootstrap resamples, seed 6300, 95% CI [−0.004151,+0.000107]; 7 higher,17 tied,20 lower); vs C11 seed42 is −0.005329 (seed 6301, CI [−0.009672,−0.002055]; 3 higher,17 tied,24 lower). C14 seed44 has now trailed C11 at @150, @200, @250, and @300, with the gap widening at @300. It has not met the multi-node collapse criteria, so continue the predeclared replication budget to @650 and retain volume/precision/recall monitoring. At @300: 132 optimizer steps, 600 case visits, cumulative update norm 0.332404, source-relative drift 0.298319.

C15 @200 validation is exactly identical to C11 seed42 across all 44 per-case Dice values (maximum absolute difference 0); mean Dice 0.291195, mIoU 0.223601. It has completed 89 optimizer steps and 800 case visits. The configured LR reduction begins at @701, so continue at 5e-6 to that milestone.

C15 @250 validation reached Dice 0.295056 and mIoU 0.225811. All 44 per-case Dice values exactly match C11 seed42 @250 (max absolute difference 0), as expected before the @701 LR change. At this checkpoint: 113 optimizer steps, 1,000 case visits, cumulative update norm 0.273218 and source-relative drift 0.239314.

C14 @350 mean Dice rose to 0.307025, mIoU 0.233495. Paired Dice Δ vs C4 @350 is −0.001642 (100,000 bootstrap resamples, seed 6350, 95% CI [−0.003822,+0.000257]; 10 higher,18 tied,16 lower); vs C11 seed42 is −0.005850 (seed 6351, CI [−0.010349,−0.002159]; 7 higher,17 tied,20 lower). Absolute quality improved, but the seed44 replication remains below C11 and is now significantly negative across repeated nodes. There is no evidence of a collapse threshold from the mean Dice trajectory alone; continue through @650 while monitoring per-case prediction behavior. At @350: 156 optimizer steps, 700 case visits, cumulative update norm 0.389318, source-relative drift 0.349579.

C15 @300 reaches mean Dice 0.305259 and mIoU 0.232592; all 44 per-case Dice values are exactly identical to C11 seed42 @300 (max abs difference 0). This confirms the same-seed path remains unchanged through the current @700 pre-anneal control window. Summary: 138 optimizer steps, 1,200 case visits, cumulative update norm 0.344107, source-relative drift 0.305179. LR remains 5e-6; the scheduled change is @701.

C14 @400: mean Dice 0.310990, mIoU 0.236050. Paired Dice Δ vs C4 is −0.000798 (100,000 bootstrap resamples, seed 6400, 95% CI [−0.002611,+0.000871]; 11 higher,17 tied,16 lower); vs C11 seed42 is −0.005357 (seed 6401, CI [−0.009566,−0.001821]; 8 higher,16 tied,20 lower). By baseline source Dice strata against C11, differences are −0.006462 for <0.1 (n=22), −0.009579 for 0.1–0.5 (n=10), and +0.000187 for >0.5 (n=12). Thus the seed44 trajectory preserves initially strong cases but is specifically behind C11 on low and medium baseline cases; this suggests the apparent gap is not a global collapse. At @400: 180 optimizer steps, 800 case visits, cumulative update norm 0.452660 and source-relative drift 0.407281. Continue the planned replication through @650 and inspect the low-quality case trajectory.

C14 @450 mean Dice 0.314048, mIoU 0.237901. Paired Dice Δ vs C4 is −0.000643 (100,000 resamples, seed 6450, 95% CI [−0.004020,+0.002186]; 11 higher,17 tied,16 lower); vs C11 seed42 is −0.005781 (seed 6451, CI [−0.009819,−0.002292]; 7 higher,16 tied,21 lower). The run is statistically indistinguishable from the fixed C4 control but remains below same-method C11. It is improving in absolute Dice, so continue to @650; current summary records 204 optimizer steps, 900 visits, cumulative update norm 0.508099 and source-relative drift 0.457827.

C14 @500 mean Dice is 0.317173, mIoU 0.240260. Paired Dice Δ vs C4 is +0.002949 (100,000 bootstrap resamples, seed 6500, 95% CI [−0.001636,+0.007634]; 14 higher,16 tied,14 lower); vs C11 seed42 is −0.002057 (seed 6501, CI [−0.004434,+0.000200]; 8 higher,16 tied,20 lower). Both intervals cross zero, and the same-method gap has narrowed markedly from −0.0058 at @450. Continue the replication to @650; no collapse criterion has triggered. Summary: 227 optimizer steps, 1,000 case visits, cumulative update norm 0.561989, source-relative drift 0.505055.

C15 @400 is exactly per-case identical to C11 seed42 (all 44 Dice values, max abs difference 0), mean Dice 0.316347, mIoU 0.240078. Summary records 186 optimizer steps and 1,600 case visits. Continue pre-anneal comparison through @700.

C14 @550 mean Dice 0.317156, mIoU 0.239504. Paired Dice Δ vs C4 is +0.000459 (100,000 bootstrap resamples, seed 6550, 95% CI [−0.005028,+0.005555]; 13 higher,16 tied,15 lower); vs C11 seed42 is −0.003689 (seed 6551, CI [−0.008226,+0.000146]; 9 higher,17 tied,18 lower). Both intervals now include zero. The seed44 replication has recovered from its @350–@450 deficit and is statistically indistinguishable from both comparators at @500–@550. Continue to the planned @650 comparison, which is essential for judging replication.

C15 @450 mean Dice 0.319829, mIoU 0.242937, and all 44 per-case values exactly match C11 seed42. It has 210 optimizer steps and 1,800 case visits. Keep LR5e-6 through @700; annealing starts @701.

C14 @600 mean Dice 0.321069, mIoU 0.242293. Paired Dice Δ vs C4 is +0.003122 (100,000 bootstrap resamples, seed 6600, 95% CI [−0.003640,+0.010016]; 14 higher,16 tied,14 lower); vs C11 seed42 is −0.004339 (seed 6601, CI [−0.009429,+0.000201]; 6 higher,16 tied,22 lower). Both intervals cross zero; at this node C14 is statistically indistinguishable from both comparators. It continues to the planned @650 replication endpoint. Summary: 274 optimizer steps, 1,200 case visits, cumulative update norm 0.691945 and source-relative drift 0.623334.

C15 @500 remains per-case identical to C11 seed42 for all 44 cases (mean Dice 0.319230, mIoU 0.242324). Summary: 235 optimizer steps and 2,000 case visits. Continue the exact same-seed arm through @700 before switching to LR1e-6 at @701.

C14 @650 reached mean Dice 0.325898 and mIoU 0.245729. Paired Dice Δ vs C11 seed42 is −0.002567 (100,000 bootstrap resamples, seed 6660, 95% CI [−0.009621,+0.003716]; 10 higher,16 tied,18 lower). Against independent seed43 C12 at @650 (Dice 0.325558), C14 is +0.000339 (seed 6661, CI [−0.003572,+0.004055]; 14 higher,18 tied,12 lower). Thus seed44 closely replicates seed43 but does not demonstrate the same-method improvement seen with seed42. Absolute Dice is still rising and no multi-node collapse gate has fired; continue beyond @650 toward 2,000, with @700 as the next expansion-risk checkpoint. At @650: 298 optimizer steps, 1,300 case visits, cumulative update norm 0.758582, source-relative drift 0.684439.

C14 @700 mean Dice is 0.325079, a slight dip from @650. Paired Dice Δ vs C11 seed42 is −0.003595 (100,000 bootstrap resamples, seed 6700, 95% CI [−0.011274,+0.003627]; 11 higher,16 tied,17 lower); vs C12 seed43 is −0.001489 (seed 6701, CI [−0.005378,+0.001999]; 14 higher,16 tied,14 lower). Both intervals cross zero and there is no multi-node collapse evidence. Continue toward the full budget with close checks at @750–@850, where C12 previously began its expansion phase. Summary: 322 optimizer steps, 1,400 visits, cumulative update norm 0.826976, source-relative drift 0.747697.

C15 @600 exactly matches C11 seed42 per-case Dice (all 44). Mean Dice 0.325408, mIoU 0.246496; 283 optimizer steps, 2,400 case visits. Continue to @700 at 5e-6, then verify the scheduled LR changes to 1e-6 starting at @701 in live logs.

C14 @750: mean Dice 0.320276, mIoU 0.241497, precision 0.346973, recall 0.432433, mean predicted foreground 3,347.84 voxels/case, 5/44 empty. From @700 to @750, Dice fell by 0.004804 while predicted volume rose 140.70 voxels/case and empty cases decreased from 6 to 5; precision and recall both rose. This is an expansion signal but not yet a confirmed collapse, and C11 and C12 also have lower Dice at @750 than @700. Relative to C11 @750, paired Dice Δ is −0.005130 (100,000 resamples, seed 6750, 95% CI [−0.017860,+0.004557]; 12 higher,7 tied,25 lower); relative to C12 it is +0.000430 (seed 6751, CI [−0.005013,+0.005953]; 22 higher,7 tied,15 lower). C14's volume is 237 voxels/case above C11 but 161 below C12. Continue through @800 before deciding whether this is persistent over-expansion.

C14 @800 mean Dice is 0.320699, essentially flat from @750, with mIoU 0.242673, precision 0.338015, recall 0.446358, mean predicted volume 3,648.75 voxels/case, and 3/44 empty. Between @750 and @800, predicted volume increased by 300.91 voxels/case, empty cases fell from 5 to 3, recall rose by 0.01393, and precision fell by 0.00896. This is a continued expansion signal, but mean predicted volume is still below mean GT volume (3,951.84), and Dice did not fall further. C11 and C12 also show the same direction of volume growth and precision/recall tradeoff. Paired bootstrap at @800 vs C11 gives ΔDice −0.001272 (seed 6800, 95% CI [−0.010518,+0.007434]; 13 higher,5 tied,26 lower); vs C12 gives +0.003623 (seed 6801, CI [−0.002079,+0.010455]; 22 higher,6 tied,16 lower). Continue to @850 to determine whether expansion becomes sustained collapse.

C15 schedule check: live training logs show iteration700 at LR5e-6 and iteration710 at LR1e-6. The @710 parameter update norm is 0.000510, about five times smaller than the preceding ~0.0025 scale, confirming the configured schedule is applied after @700. Continue to @750+ to assess resulting Dice and volume.

C14 @850 mean Dice recovered to 0.322118 (mIoU 0.244210), up from @750 and @800. Precision is 0.334262, recall 0.455045, mean predicted volume 3,904.14 voxels/case (GT mean 3,951.84), and 3/44 predictions are empty. Relative to @800, Dice is +0.001420, volume +255.39, recall +0.00869 and precision −0.00375. C14 remains slightly below the GT mean volume and has no @750–@850 multi-node Dice collapse; in comparison, C12 @850 reaches volume 4,124.61, exceeds GT mean, and declines to Dice 0.314746. C14 therefore continues toward 2,000 with continued expansion monitoring. At @850: 395 optimizer steps, 1,700 case visits, cumulative update norm 1.023818 and source-relative drift 0.928829.

C15 post-anneal @750 mean Dice is 0.328335 vs C11 seed42 @750 0.325405. Paired Δ is +0.002929 (100,000 bootstrap resamples, seed 6752, 95% CI [−0.001564,+0.007775]; 25 higher,7 tied,12 lower). C15's mean precision/recall are 0.349729/0.419377 vs C11's 0.364087/0.423943, mean volume is 3,004 vs 3,111 voxels/case, and empty count is 6 vs 5. This is an early uncertain positive Dice difference with slightly lower volume and both Precision/Recall; continue the annealed arm to assess stability. Summary: 355 optimizer steps, 3,000 case visits, update norm 0.000604 at @750, cumulative update norm 0.826187 and source-relative drift 0.736886.

C14 @900 mean Dice is 0.322249 and mIoU 0.244850. Paired Dice Δ vs C11 @900 is +0.000334 (100,000 bootstrap resamples, seed 6900, 95% CI [−0.007978,+0.008390]; 16 higher,4 tied,24 lower). Precision/recall are 0.328411/0.466126, mean predicted volume is 4,496.41 voxels/case (14% above GT mean 3,951.84), and only 1/44 predictions is empty. From @750 to @900, volume rose 1,148.57 voxels/case (3,347.84→4,496.41), precision fell 0.01856 (0.34697→0.32841), recall rose 0.03369 (0.43243→0.46613), and empty predictions fell 5→1, while Dice ended nearly unchanged. This is a sustained foreground expansion pattern even though mean Dice has not yet collapsed. Check @950/@1,000 to determine whether quality now degrades; use the multi-node stop gate if Dice falls as precision/volume continue to worsen.

C15 @800 post-anneal mean Dice is 0.328036 and mIoU 0.247871. Versus same-seed C11 @800, paired ΔDice is +0.006066 (100,000 resamples, seed 6802, 95% CI [−0.005907,+0.020554]; 27 higher,5 tied,12 lower). C15 precision/recall are 0.347781/0.421208 vs C11's 0.347903/0.435778; mean predicted volume is 3,029.93 vs 3,292.66 voxels/case, with 6 vs 4 empty predictions. Interval is wide; continue at LR1e-6.

C14 @950 mean Dice improved slightly to 0.323836 (mIoU 0.246926), but predicted volume continued rising to 5,404.43 voxels/case (37% above GT mean), precision fell to 0.312681, recall rose to 0.486402, and no predictions are empty. Versus C11 @950, paired ΔDice is −0.001623 (100,000 resamples, seed 6950, 95% CI [−0.009503,+0.005583]; 12 higher,1 tied,31 lower). From @700 to @950, Dice changes 0.325079→0.323836 while precision falls 0.340512→0.312681 and volume rises 3,207→5,404. This is a severe expansion signal, although the last five Dice validations are flat/rising after the @750 dip. Keep C14 through @1,000 for one final gate before deciding on stopping. At @950: 443 optimizer steps, 1,900 visits, cumulative update norm 1.177814, source-relative drift 1.071694.

C15 @850 post-anneal Dice is 0.328265 vs C11 seed42 @850 0.320741. Paired Δ is +0.007524 (100,000 resamples, seed 6852, 95% CI [−0.011029,+0.029549]; 28 higher,3 tied,13 lower). C15 precision/recall are 0.346232/0.423414, volume 3,053.77 voxels/case, and 6 empty predictions; C11 has 0.336532/0.448551, volume 3,632.09, and 3 empty predictions. This is a promising but highly uncertain point estimate with lower volume and recall. Continue annealed training. At @850: 405 optimizer steps, 3,400 visits, last step norm 0.000437, cumulative update norm 0.854053 and source-relative drift 0.762789.

C14 @1,000 collapse gate: mean Dice 0.320452 (mIoU 0.243894), precision 0.298130, recall 0.509731, predicted volume 6,803.20 voxels/case (1.72× GT mean), and 0/44 empty. Versus @950, Dice fell 0.003383, Precision fell 0.014551, Recall rose 0.023329, and predicted volume expanded by 1,398.77 voxels/case. The seven validation nodes @700–@1,000 show sustained expansion: mean volume 3,207→3,348→3,649→3,904→4,496→5,404→6,803; Precision .3405→.3470→.3380→.3343→.3284→.3127→.2981; Recall .4257→.4324→.4464→.4550→.4661→.4864→.5097; empties 6→5→3→3→1→0→0. Dice had the @750 dip, temporary recovery through @950, then fell at @1,000, without regaining the @700 level. Compared with same-method C11 @1,000, paired ΔDice is −0.003378 (100,000 bootstrap resamples, seed 7000, 95% CI [−0.011097,+0.004056]; 13 higher,0 tied,31 lower). This is sustained foreground expansion with quality decline, meeting the gate used for C12. Stop C14 at @1,000, preserve latest @1,000 and best @650 (Dice 0.325898), and free GPU0. Training completed 467 optimizer steps over 2,000 case visits; cumulative update norm 1.259566 and source-relative drift 1.147360.

C16 launched on GPU0 as the matched seed44 late-LR follow-up. It copies C14's training, method, data, and seed and adds only the LR schedule (5e-6 through @700, 1e-6 beginning @701) plus unique output/cache paths. It uses an independent metadata clone of the fixed C6 source cache. This directly tests whether late annealing can prevent the C14 expansion trajectory; C16 must match C14 per-case metrics through @700 before the scheduled change.

C15 @900 mean Dice 0.328315, mIoU 0.248035. Versus same-seed C11 @900, paired ΔDice is +0.006400 (100,000 resamples, seed 6902, 95% CI [−0.016495,+0.032346]; 28 higher,3 tied,13 lower). C15 precision/recall are 0.345030/0.424943, mean volume 3,073.66, and 6 empty; C11 has 0.331178/0.460871, volume 4,014.89, and 3 empty. The positive estimate persists after annealing, with less foreground volume and recall, but its interval remains wide. Continue C15 at LR1e-6.

C16 startup check @0 reproduces the common VoxTell source baseline: mean Dice 0.283467 and mIoU 0.217583, matching C14's @0 to stored precision. Iteration1 confirms LR5e-6 before the configured @701 milestone; the run is active on GPU0 alongside C15 on GPU1. The first step logged a non-finite gradient statistic, matching the pre-existing startup behavior seen in other runs; training continues under the existing finite-gradient handling.

C16 matched-source verification: at validation @0, all 44 cases exactly match C14 seed44 across Dice, IoU, Precision, Recall, and predicted voxel counts. This confirms the seed/cache/data setup reproduces C14 before schedule activation, supporting a direct matched comparison through @700.

C15 @950 post-anneal Dice is 0.328230 (mIoU 0.247952), nearly flat from @900. Against same-seed C11 @950, paired ΔDice is +0.002772 (100,000 bootstrap resamples, seed 6952, 95% CI [−0.025090,+0.032947]; 28 higher,2 tied,14 lower). C15 precision/recall are 0.343161/0.427317 vs C11's 0.326751/0.477117; predicted volume is 3,100.52 vs 4,549.43 voxels/case, and empty count is 6 vs1. The estimated gain is still positive and volume lower, but CI is very wide. Continue C15 under the scheduled LR1e-6 regime.

C15 @1,000: mean Dice 0.328001 (mIoU 0.247810), Precision 0.364756, Recall 0.428588, mean predicted volume 3,121.05 voxels/case, and 5/44 empty predictions. Relative to @950, Dice is essentially flat (−0.000229), with no foreground expansion signal; volume is lower than C11 @1,000 (3,121 vs 5,518) and recall is lower (0.429 vs 0.491) while precision is higher (0.365 vs 0.310). Paired Dice Δ vs C11 @1,000 is +0.004171 (100,000 bootstrap resamples, seed 7002, 95% CI [−0.027924,+0.038016]; 29 higher, 0 tied, 15 lower). The interval is wide and crosses zero; treat this as an uncertain positive point estimate. C15 completed 474 optimizer steps over 4,000 case visits; cumulative update norm 0.886415 and source-relative drift 0.792488. Continue the 2,000-iteration budget.

C16 matched-control check @50: all 44 per-case Dice, IoU, Precision, Recall, and predicted voxel counts exactly equal C14 seed44 (maximum absolute difference 0 for every field). C16 mean Dice is 0.284407 and LR remains 5e-6 as scheduled until after @700. Continue checking exact per-case equality at each pre-anneal validation node; the late-LR effect is not yet assessable.

C16 matched-control check @100: all 44 per-case Dice, IoU, Precision, Recall, and predicted voxel counts still exactly equal C14 seed44 (maximum absolute difference 0 for every field), confirming the pre-anneal training path remains matched. Mean Dice is 0.286125 and LR remains 5e-6. Continue exact-match checks through @700; C16 has not yet tested the LR reduction.

C15 post-anneal @1,050 mean Dice is 0.327766 (mIoU 0.247692), with Precision 0.364069, Recall 0.429310, mean predicted volume 3,133.05 voxels/case, and 5 empty predictions. Compared with @1,000, Dice decreases by 0.000235 and volume rises only 12 voxels/case, showing a stable trajectory with no expansion gate. The C11 run has no @1,050 validation artifact, so no paired comparison is reported at this node. Continue to @1,100 and the full budget.

C16 matched-control check @150: all 44 per-case metrics (Dice, IoU, Precision, Recall, predicted voxels) remain exactly equal to C14 seed44 (max absolute difference 0). Mean Dice 0.287252, LR 5e-6. This confirms matched pre-anneal execution through @150; continue toward @700.

C15 post-anneal @1,100 mean Dice is 0.327418 (mIoU 0.247521), slightly below @1,050 by 0.000348. Precision, recall, predicted volume, and empty predictions remain in the same stable range; no multi-node collapse gate is met. Continue toward @2,000. The same-seed C11 control ended at @1,000, so later comparisons are descriptive rather than paired.

C16 matched-control check @200: all 44 per-case Dice, IoU, Precision, Recall, and predicted voxel counts remain exactly equal to C14 seed44 (maximum absolute difference 0 for every field). Mean Dice 0.289672; LR remains 5e-6. Continue the matched pre-anneal window through @700.

C15 post-anneal @1,150 mean Dice is 0.325144 (mIoU 0.245989), down 0.002274 from @1,100. This single-node dip is not sufficient for stopping: continue per the multi-node gate while tracking foreground volume, Precision, Recall, and empty cases. Same-seed C11 has no validation at this iteration.

C16 matched-control check @250: all 44 per-case metrics still exactly match C14 seed44 (maximum absolute difference 0 across Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice is 0.295056; LR remains 5e-6. Continue the exact-match window through @700 before assessing annealing.

C15 post-anneal @1,200 mean Dice is 0.325056 (mIoU 0.246412), essentially unchanged from @1,150 (−0.000088). Precision/Recall and predicted volume remain in the stable operating range, with no sustained expansion; continue toward @2,000. This checkpoint is beyond the C11 control's completed budget, so no paired C11 inference is available here.

C16 matched-control check @300: all 44 per-case Dice, IoU, Precision, Recall, and predicted voxels remain exactly equal to C14 seed44 (maximum absolute difference 0). Mean Dice 0.299930 at LR 5e-6. Continue the same-seed control window toward @700.

C15 post-anneal @1,250 mean Dice is 0.323584 (mIoU 0.245389), down 0.001472 from @1,200. The current trajectory has two consecutive small decreases after @1,100; continue to the next validation node and apply the multi-node collapse gate using volume, Precision, Recall, and empty predictions before any stop decision. Same-seed C11 is not available beyond @1,000.

C16 matched-control check @350: all 44 per-case Dice, IoU, Precision, Recall, and predicted voxel counts remain exactly equal to C14 seed44 (max absolute difference 0). Mean Dice 0.307025 at LR 5e-6. Continue exact-match checks toward @700.

C15 post-anneal @1,300 mean Dice recovered slightly to 0.323837 (mIoU 0.245649), +0.000253 vs @1,250. Monitor the next nodes; the recent variation remains small and there is no sustained foreground expansion or confirmed collapse. Continue toward @2,000.

C16 matched-control check @400: all 44 per-case metrics still exactly equal to C14 seed44 (max absolute difference 0 for Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice is 0.310990 at LR 5e-6. Continue the matched pre-anneal run toward @700.

C15 post-anneal @1,350 mean Dice is 0.322882 (mIoU 0.245021), down 0.000955 from @1,300. Precision 0.349723, Recall 0.437574, predicted volume 3,311.84 voxels/case, with 4 empty predictions. The modest decline is paired with a gradual volume increase but does not meet a sustained collapse gate; continue at the next validation node and reassess.

C16 matched-control check @450: all 44 per-case metrics remain exactly equal to C14 seed44 (max absolute difference 0 for Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice 0.314048 at LR 5e-6. Continue the identical pre-anneal window toward @700.

C15 post-anneal @1,400 mean Dice is 0.322617 (mIoU 0.244846), down 0.000265 from @1,350. Precision/Recall and volume remain in the stable range; the small decline does not meet the collapse gate. Continue the prescribed budget and reassess at @1,450.

C16 matched-control check @500: all 44 per-case metrics continue to exactly match C14 seed44 (max absolute difference 0 across Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice 0.317173 at LR 5e-6. The matched pre-anneal comparison remains valid; continue toward @700.

C15 post-anneal @1,450 mean Dice is 0.322562 (mIoU 0.244897), effectively flat versus @1,400 (−0.000055). This supports a stable late trajectory despite lower Dice than the early best window; no collapse criterion is met. Continue toward @2,000.

C16 matched-control check @550: the 44 per-case outputs still match C14 seed44 exactly (max absolute difference 0 for Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice 0.317156 at LR 5e-6. Continue toward the scheduled transition after @700.

C15 post-anneal @1,500 mean Dice is 0.322378 (mIoU 0.244841), a small −0.000239 change from @1,450. Prediction volume and empty counts do not show sustained collapse; continue under the planned 2,000-iteration budget.

C16 matched-control check @600: all 44 per-case metrics still exactly match C14 seed44 (max absolute difference 0 for Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice 0.321069 at LR 5e-6. Continue to @700; the post-transition evaluation starts after the next scheduled iteration.

C15 post-anneal @1,550 mean Dice is 0.323124 (mIoU 0.245592), recovering +0.000746 from @1,500. The trajectory remains mildly variable but stable in volume; proceed toward @2,000.

C16 matched-control check @650: all 44 per-case metrics remain exactly equal to C14 seed44 (max absolute difference 0 across Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice 0.325898 at LR 5e-6, exactly reproducing C14's best checkpoint node. Confirm exact equality at @700; configured LR reduction begins at @701.

C15 post-anneal @1,600 mean Dice is 0.322243 (mIoU 0.244784), down only 0.000135 from @1,550. Prediction volume/empty counts remain stable enough to continue; no sustained expansion collapse is apparent. Continue toward the full budget.

C16 matched-control @700: all 44 case metrics exactly match C14 seed44 (max absolute difference 0 across Dice, IoU, Precision, Recall, predicted voxels), completing the same-LR comparison window. Mean Dice 0.325079. C16 now crosses to LR1e-6 starting at @701; evaluate parameter update norms and paired per-case trajectory after the switch.

C15 post-anneal @1,650 mean Dice is 0.322409 (mIoU 0.244954), effectively flat vs @1,600 (+0.000166). This is consistent with a stable, lower-drift trajectory. Continue to the 2,000 budget.

C16 learning-rate switch verification: @700 used LR5e-6, while @710 uses LR1e-6; the @710 parameter update norm is 0.000625, roughly 4.3× below the pre-switch ~0.0027 scale. C16 is now in the post-anneal comparison phase.

C16 post-anneal @750: mean Dice 0.324642 (mIoU 0.244408), Precision 0.361578, Recall 0.427418, predicted volume 3,230.95 voxels/case, 5 empty. Compared with matched C14 @750, paired ΔDice is +0.004366 (100,000 bootstrap resamples, seed 6754, 95% CI [−0.002514,+0.013664]; 27 higher, 7 tied, 10 lower). The estimate is positive but uncertain; volume is 117 voxels/case lower with similar empty count. Continue annealed training to test whether this persists.

C15 post-anneal @1,700 mean Dice is 0.323447 (mIoU 0.245874), up 0.001038 vs @1,650. Precision 0.337222, Recall 0.452571, volume 3,707.68 voxels/case, and 3 empty. Volume has risen gradually since @1,200, but mean Dice remains nearly flat and volume remains below GT mean; continue to the next checkpoints and apply the sustained-collapse gate.

C15 post-anneal @1,750 mean Dice is 0.323509 (mIoU 0.245966), up 0.000062 from @1,700 and near its post-anneal plateau. No collapse gate is met; continue toward the remaining 250 iterations.

C16 post-anneal @800: mean Dice 0.324798 (mIoU 0.247673), Precision 0.360204, Recall 0.430221, predicted volume 3,261.91 voxels/case, 5 empty. Versus matched C14 @800, paired ΔDice is +0.004100 (100,000 bootstrap resamples, seed 6804, 95% CI [−0.009324,+0.020122]; 28 higher, 3 tied, 13 lower). The estimate remains uncertain; predicted volume is 387 voxels/case lower, with 2 more empty predictions. Continue to test persistence.

C15 post-anneal @1,800 reached mean Dice 0.322777 (mIoU 0.245317), continuing the stable plateau. The run completed 1,800 iterations and continues toward @2,000; no multi-node collapse condition has triggered.

C16 post-anneal @850: mean Dice 0.324477 (mIoU 0.244537), Precision 0.351448, Recall 0.431928, volume 3,278.48 voxels/case, and 5 empty. Paired against C14 @850, ΔDice is +0.002359 (100,000 bootstrap resamples, seed 6854, 95% CI [−0.015614,+0.021849]; 28 higher, 3 tied, 13 lower). This remains statistically uncertain; predicted volume is about 626 voxels/case lower, with 2 additional empty predictions. Continue annealed training.

C15 @1,850 mean Dice is 0.323071 (mIoU 0.245620), Precision 0.334702, Recall 0.457256, mean volume 3,924.70 voxels/case, and 3 empty. It remains close to the GT mean volume (3,951.84) and Dice is flat; continue to @2,000.

C16 post-anneal @900: mean Dice 0.321955 (mIoU 0.242887), Precision 0.347769, Recall 0.432491, volume 3,309.91 voxels/case, 5 empty. Versus matched C14 @900, ΔDice is −0.000294 (100,000 bootstrap resamples, seed 6904, 95% CI [−0.022015,+0.021927]; 28 higher, 2 tied, 14 lower). No Dice improvement is evident yet; volume is substantially lower, consistent with slower expansion. Continue to distinguish stability from quality gain.

C15 @1,900 mean Dice is 0.323307 (mIoU 0.245832), Precision 0.333897, Recall 0.460089, volume 4,040 voxels/case, 3 empty; it remains on the stable plateau close to GT mean volume. Continue to @2,000.

C16 post-anneal @950: mean Dice 0.320560 (mIoU 0.241884), Precision 0.347193, Recall 0.433781, volume 3,345.61 voxels/case, 5 empty. Versus C14 @950, paired ΔDice is −0.003276 (100,000 bootstrap resamples, seed 6954, 95% CI [−0.029493,+0.022879]; 28 higher, 1 tied, 15 lower). The uncertain negative point estimate coincides with far lower predicted volume, higher precision, lower recall, and five empty predictions. Continue; assess whether the conservative trajectory stabilizes quality or under-segments.

C15 post-anneal @1,950 mean Dice is 0.323814 (mIoU 0.246391), up 0.000743 vs @1,900. The stable plateau persists; continue through the final @2,000 validation.

C16 post-anneal @1,000: mean Dice 0.318519 (mIoU 0.240209), Precision 0.344907, Recall 0.433740, volume 3,397.43 voxels/case, 4 empty. Versus C14 @1,000, paired ΔDice is −0.001933 (100,000 bootstrap resamples, seed 7004, 95% CI [−0.032308,+0.028402]; 29 higher, 0 tied, 15 lower). The estimate is uncertain and slightly negative; C16 volume is 3,406 voxels/case lower with higher Precision and lower Recall. Continue the annealed run and monitor whether this conservative balance retains Dice.

C15 completed the full 2,000-iteration budget on seed42. Final @2,000 metrics: mean Dice 0.323862, mIoU 0.246411, Precision 0.330989, Recall 0.466140; 44 cases. It completed 948 optimizer steps over 8,000 case visits; last update norm 0.000593, cumulative update norm 1.126051, source-relative drift 1.013401. Best checkpoint was @700 (Dice 0.328674). The final Dice is below the early best, but the @1,000–@2,000 trajectory remained near 0.322–0.324 without C14's runaway volume expansion. This supports late LR annealing as a stability mechanism; it does not establish >0.38 Dice or a robust quality improvement.

C17 was started on GPU1 as a third-seed (46) replication of C15/C16's late-LR annealing setup. Its config differs from C16 only by seed and unique output/cache paths; it uses the same independent fixed-source cache protocol. C16 remains active on GPU0. This replication is exploratory and has no same-seed no-anneal counterpart.

C16 post-anneal @1,050 mean Dice is 0.319401 (mIoU 0.241039), up 0.000882 from @1,000, Precision 0.343803, Recall 0.437820, volume 3,453.50 voxels/case, 4 empty. C14 has no @1,050 artifact after its @1,000 stop, so this node is descriptive only. No sustained collapse is established; continue.

C17 seed46 startup @0 reproduced the common source baseline (mean Dice 0.283467, mIoU 0.217583, 13 empty); LR is 5e-6 and the run is active on GPU1. A first low-gradient nonfinite warning at initialization is handled by the existing training guard, as in prior runs.

C17 seed46 @100 mean Dice is 0.285961 (mIoU 0.219580), Precision 0.361924, Recall 0.342425, predicted volume 2,290.27 voxels/case, and 13 empty. It has 41 optimizer steps over 400 case visits; startup finite-gradient handling recorded 10 high and 2 low nonfinite gradients, with 9 skipped case batches. Updates are proceeding; continue observing the scheduled checkpoints.

C16 post-anneal @1,200 mean Dice is 0.317480 (mIoU 0.239683), down 0.001920 vs @1,050. Precision 0.336023, Recall 0.440778, volume 3,651.32 voxels/case, 3 empty. This single decrease is not a collapse; continue the multi-node assessment.

C17 seed46 @150 mean Dice is 0.288477 (mIoU 0.221503), Precision 0.358659, Recall 0.347814, volume 2,350.84 voxels/case, 12 empty; it remains on the early adaptation trajectory at LR5e-6.

C16 post-anneal @1,250 mean Dice is 0.317816 (mIoU 0.239965), recovering +0.000335 vs @1,200. Precision 0.335048, Recall 0.442909, volume 3,713.11 voxels/case, 3 empty. The trajectory remains variable but without a confirmed multi-node collapse; continue.

C17 seed46 @200 mean Dice is 0.290044, Precision 0.374766, Recall 0.352824, volume 2,425.52 voxels/case, with 11 empty predictions. It has completed 90 optimizer steps over 800 case visits and remains at LR5e-6. The early trajectory is improving gradually; continue to @700 before its scheduled anneal.

C16 post-anneal @1,300 mean Dice is 0.317860 (mIoU 0.240098), essentially unchanged from @1,250. Precision 0.333842, Recall 0.444843, volume 3,777.36 voxels/case, 3 empty. This remains a stable but sub-0.33 trajectory; continue the planned budget.

C17 seed46 @250 mean Dice is 0.294289 (mIoU 0.225096), Precision 0.366064, Recall 0.358316, volume 2,481.82 voxels/case, 11 empty; 114 optimizer steps completed over 1,000 case visits. Continue at LR5e-6 toward @700.


C16 post-anneal @1,350 mean Dice is 0.317846 (mIoU 0.240068), Precision 0.332877, Recall 0.446577, predicted volume 3,829.39 voxels/case, and 3 empty predictions. Since @1,300, Dice is effectively flat (−0.000014) while mean volume increased by 52 voxels; this is not a multi-node collapse pattern. C16 has completed 638 optimizer steps over 5,400 case visits; last update norm 0.000482, cumulative update norm 1.000754, source-relative drift 0.908465. Best remains @850 (Dice 0.324477). Continue to full budget with volume and precision/recall monitoring.

C17 seed46 @300 mean Dice is 0.303674 (mIoU 0.231142), Precision 0.372004, Recall 0.369213, predicted volume 2,554.30 voxels/case, and 8 empty. It has completed 138 optimizer steps over 1,200 case visits; best is now @300, improving by 0.009385 over @250. LR remains 5e-6 until the planned transition after @700. Continue to @700 before assessing the annealed phase.


C16 post-anneal @1,400 mean Dice is 0.318440 (mIoU 0.240679), Precision 0.332531, Recall 0.448388, predicted volume 3,884.57 voxels/case (GT mean 3,951.84), and 3 empty predictions. Dice rose 0.000593 from @1,350 while predicted volume rose 55 voxels/case; the trajectory remains near the target volume without a sustained Dice collapse. It completed 662 optimizer steps over 5,600 case visits; last update norm 0.000523, cumulative update norm 1.013059, source-relative drift 0.919768. Correction to the previous queue note: the actual best checkpoint in C16 is @650 (Dice 0.325898); @850 is 0.324477. Continue toward @2,000.


C17 seed46 @350 mean Dice is 0.308799 (mIoU 0.234665), Precision 0.370666, Recall 0.376924, predicted volume 2,615.32 voxels/case, and 11 empty predictions. Dice improved +0.005125 vs @300; volume remains below the GT mean and there is no expansion signal. The run completed 161 optimizer steps over 1,400 case visits; last update norm 0.002019, cumulative update norm 0.412108, source-relative drift 0.371984. Best is @350; continue at LR5e-6 to @700.


C16 post-anneal @1,450 mean Dice is 0.319743 (mIoU 0.241972), Precision 0.332020, Recall 0.453230, predicted volume 3,975.41 voxels/case (GT mean 3,951.84), and 3 empty predictions. Dice rose +0.001303 vs @1,400; volume is now nearly equal to GT mean, with no confirmed decline/expansion collapse. It completed 687 optimizer steps over 5,800 case visits; last update norm 0.000451, cumulative update norm 1.025364, source-relative drift 0.930811. Best remains @650 (Dice 0.325898); continue.


C17 seed46 @400 mean Dice is 0.312885 (mIoU 0.237612), Precision 0.369879, Recall 0.382384, predicted volume 2,667.23 voxels/case, and 10 empty predictions. Dice improved +0.004086 vs @350; predicted volume remains well below the GT mean, with no expansion warning. It completed 185 optimizer steps over 1,600 case visits; last update norm 0.002452, cumulative update norm 0.473143, source-relative drift 0.426225. Best is @400; continue at LR5e-6 toward the scheduled @701 transition.


C16 post-anneal @1,500 mean Dice is 0.319363 (mIoU 0.241675), Precision 0.331123, Recall 0.454251, predicted volume 4,056.64 voxels/case (GT mean 3,951.84), and 3 empty predictions. Dice is essentially flat vs @1,450 (−0.000380); volume is only 2.7% above GT mean, with no sharp precision/recall collapse. It completed 712 optimizer steps over 6,000 case visits; last update norm 0.000457, cumulative update norm 1.037754, source-relative drift 0.942168. Best remains @650 (Dice 0.325898); continue.


C17 seed46 @450 mean Dice is 0.315850 (mIoU 0.239498), Precision 0.366451, Recall 0.388695, predicted volume 2,737.52 voxels/case, and 9 empty predictions. Dice improved +0.002965 vs @400; predicted volume remains below the GT mean. It completed 209 optimizer steps over 1,800 case visits; last update norm 0.002926, cumulative update norm 0.534681, source-relative drift 0.482090. Best is @450; continue at LR5e-6 toward @700.


C16 post-anneal @1,550 mean Dice is 0.318612 (mIoU 0.240977), Precision 0.329727, Recall 0.454669, predicted volume 4,131.86 voxels/case (4.6% above GT mean), and 3 empty predictions. Dice declined −0.000751 from @1,500, while Precision/Recall and volume changed gradually; this is not yet a multi-node collapse pattern. It completed 736 optimizer steps over 6,200 case visits; last update norm 0.000591, cumulative update norm 1.049287, source-relative drift 0.952650. Best remains @650 (Dice 0.325898); continue to later nodes.


C17 seed46 @500 mean Dice is 0.319217 (mIoU 0.241360), Precision 0.361010, Recall 0.397948, predicted volume 2,847.86 voxels/case, and 9 empty predictions. Dice improved +0.003367 vs @450; volume remains well below the GT mean, without a foreground-expansion signal. It completed 233 optimizer steps over 2,000 case visits; last update norm 0.002911, cumulative update norm 0.602305, source-relative drift 0.543305. Best is @500; continue through @700, then verify the scheduled LR reduction.


C16_B3_pe_sqrt_roi_lr_anneal_after700_seed44 @ 1600: mean Dice 0.318733 (mIoU 0.241156), Precision 0.328229, Recall 0.457807, predicted volume 4267.95 voxels/case, 2 empty predictions. The run completed 760 optimizer steps over 6,400 case visits; last update norm 0.000614, cumulative update norm 1.062923, source-relative drift 0.965348. Best checkpoint is @650 (Dice 0.325898). Continue under the planned budget.


C17_B3_pe_sqrt_roi_lr_anneal_after700_seed46 @ 550: mean Dice 0.319869 (mIoU 0.241530), Precision 0.356273, Recall 0.401644, predicted volume 2909.45 voxels/case, 8 empty predictions. The run completed 256 optimizer steps over 2,200 case visits; last update norm 0.001915, cumulative update norm 0.653301, source-relative drift 0.588912. Best checkpoint is @550 (Dice 0.319869). Continue under the planned budget.


C17 seed46 @600 mean Dice is 0.321539 (mIoU 0.242511), Precision 0.350216, Recall 0.408538, predicted volume 3,010.86 voxels/case, and 7 empty predictions. Dice increased +0.001670 vs @550; volume remains below the GT mean and no expansion gate is indicated. It completed 280 optimizer steps over 2,400 case visits; last update norm 0.003516, cumulative update norm 0.728558, source-relative drift 0.658752. Best is @600. Continue to @700; verify LR1e-6 after the scheduled switch.


C16 post-anneal @1,650 mean Dice is 0.319293 (mIoU 0.241807), Precision 0.327314, Recall 0.460957, predicted volume 4,412.36 voxels/case (11.7% above GT mean), with 0 empty predictions. Dice is nearly unchanged from @1,600 (+0.000561); expansion has continued gradually across recent nodes, but without a multi-node Dice decline and with a modest volume increase, so the specified collapse gate is not met. Continue while monitoring Precision/Recall/volume. It completed 784 optimizer steps over 6,600 case visits; last update norm 0.000586, cumulative update norm 1.077590, source-relative drift 0.978997. Best remains @650 (Dice 0.325898).


C17 seed46 @650 mean Dice is 0.319589 (mIoU 0.240363), Precision 0.341292, Recall 0.413238, predicted volume 3,111.68 voxels/case, and 6 empty predictions. Dice decreased −0.001950 vs @600 but remains close to its best; volume is below GT mean, without a collapse pattern. LR is still 5e-6 at @650; the planned 1e-6 schedule starts after @700. It completed 304 optimizer steps over 2,600 case visits; last update norm 0.002598, cumulative update norm 0.801014, source-relative drift 0.726521. Best remains @600 (Dice 0.321539); continue to @700.


C16 post-anneal @1,700 mean Dice is 0.318764 (mIoU 0.241377), Precision 0.325831, Recall 0.462523, predicted volume 4,535.45 voxels/case (14.8% above GT mean), and no empty predictions. Dice is essentially flat vs @1,650 (−0.000530); gradual expansion and declining Precision persist, though without a multi-node Dice decline. Continue to observe one or more nodes against the planned sustained-collapse gate. It completed 808 optimizer steps over 6,800 case visits; last update norm 0.000441, cumulative update norm 1.090481, source-relative drift 0.990725. Best remains @650 (Dice 0.325898).


C17 seed46 @700 mean Dice is 0.318434 (mIoU 0.239428), Precision 0.352900, Recall 0.417514, predicted volume 3,191.66 voxels/case, and 4 empty predictions. Dice decreased −0.001155 vs @650 and remains below its best @600 (0.321539); volume remains below GT mean. The @700 node is still at LR5e-6; verify the configured change to 1e-6 at @710. It completed 328 optimizer steps over 2,800 case visits; last update norm 0.003077, cumulative update norm 0.863366, source-relative drift 0.783164. Continue into the annealed phase.

C17 schedule check: @700 still used LR5e-6; @710 uses LR1e-6 as configured. The @710 update norm is 0.000604, substantially below the ~0.002–0.003 pre-transition updates. Continue annealed training.


C16 post-anneal @1,750 mean Dice is 0.318769 (mIoU 0.241438), Precision 0.323976, Recall 0.464297, predicted volume 4,636.91 voxels/case (17.3% above GT mean), and no empty predictions. Dice is essentially flat vs @1,700 (+0.000006); gradual expansion and lower Precision continue, but Dice has not shown a multi-node fall. Continue to @1,800 and reassess the planned collapse gate. It completed 833 optimizer steps over 7,000 case visits; last update norm 0.000414, cumulative update norm 1.102136, source-relative drift 1.001151. Best remains @650 (Dice 0.325898).


C17 seed46 post-anneal @750 mean Dice is 0.318401 (mIoU 0.239654), Precision 0.353452, Recall 0.420849, predicted volume 3,231.14 voxels/case, and 4 empty predictions. Dice is essentially unchanged from @700 (−0.000033); volume is below GT mean and the post-anneal trajectory appears stable so far. Best remains @600 (Dice 0.321539). It completed 352 optimizer steps over 3,000 case visits; @750 update norm 0.000685, cumulative update norm 0.878820, source-relative drift 0.797515. Continue the seed46 annealed arm.


C16 post-anneal @1,800 mean Dice is 0.319347 (mIoU 0.242042), Precision 0.322775, Recall 0.466639, predicted volume 4,742.91 voxels/case (20.0% above GT mean), and no empty predictions. Dice recovered +0.000578 vs @1,750; despite continued gradual volume expansion and lower Precision, there is no multi-node Dice collapse. Continue to @1,850/@1,900 and retain the collapse monitor. It completed 856 optimizer steps over 7,200 case visits; last update norm 0.000482, cumulative update norm 1.112239, source-relative drift 1.010029. Best remains @650 (Dice 0.325898).


C17 seed46 post-anneal @800 mean Dice is 0.316258 (mIoU 0.238237), Precision 0.350447, Recall 0.422823, predicted volume 3,286.02 voxels/case, and 4 empty predictions. Dice fell −0.002144 vs @750, while predicted volume remains below GT mean and Precision/Recall are stable; this single-node change does not establish collapse. Best remains @600 (Dice 0.321539). It completed 377 optimizer steps over 3,200 case visits; last update norm 0.000650, cumulative update norm 0.895633, source-relative drift 0.813288. Continue annealed training.


C16 post-anneal @1,850 mean Dice is 0.319891 (mIoU 0.242674), Precision 0.320203, Recall 0.469902, predicted volume 4,889.34 voxels/case (23.7% above GT mean), and no empty predictions. Dice increased +0.000543 vs @1,800; gradual over-expansion continues, but there is still no multi-node Dice decline and the planned collapse stop gate is not met. Continue to @1,900 with close volume/Precision monitoring. It completed 881 optimizer steps over 7,400 case visits; last update norm 0.000518, cumulative update norm 1.124714, source-relative drift 1.021541. Best remains @650 (Dice 0.325898).


C17 seed46 post-anneal @850 mean Dice is 0.315499 (mIoU 0.237795), Precision 0.346579, Recall 0.425011, predicted volume 3,344.32 voxels/case, and 3 empty predictions. Dice fell −0.000758 vs @800; predicted volume remains below GT mean and no expansion signal is present. Best remains @600 (Dice 0.321539). It completed 402 optimizer steps over 3,400 case visits; last update norm 0.000637, cumulative update norm 0.911243, source-relative drift 0.827933. Continue toward the planned full budget.


C16 post-anneal @1,900 mean Dice is 0.320253 (mIoU 0.243073), Precision 0.317713, Recall 0.472894, predicted volume 5,015.57 voxels/case (26.9% above GT mean), and no empty predictions. Dice increased +0.000906 vs @1,850, so the trajectory remains stable by the planned collapse criterion despite gradual foreground expansion. Complete through @2,000. It completed 902 optimizer steps over 7,600 case visits; last update norm 0.000535, cumulative update norm 1.135580, source-relative drift 1.031188. Best remains @650 (Dice 0.325898).


C17 seed46 post-anneal @900 mean Dice is 0.314918 (mIoU 0.237459), Precision 0.344420, Recall 0.426341, predicted volume 3,406.95 voxels/case, and 3 empty predictions. Dice fell −0.000582 vs @850, with no large volume or Precision/Recall shift. The post-anneal curve is stable but below the pre-anneal best @600 (0.321539); continue toward full budget. It completed 427 optimizer steps over 3,600 case visits; last update norm 0.000626, cumulative update norm 0.926117, source-relative drift 0.841839.


C16 post-anneal @1,950 mean Dice is 0.321014 (mIoU 0.243883), Precision 0.315207, Recall 0.476850, predicted volume 5,146.52 voxels/case (30.2% above GT mean), and no empty predictions. Dice rose +0.000761 vs @1,900; ongoing expansion has not caused a validation Dice fall. Proceed to final @2,000 and preserve the complete budget result. It completed 926 optimizer steps over 7,800 case visits; last update norm 0.000605, cumulative update norm 1.147706, source-relative drift 1.042061. Best remains @650 (Dice 0.325898).


C17 seed46 post-anneal @950 mean Dice is 0.314618 (mIoU 0.237238), Precision 0.342789, Recall 0.427953, predicted volume 3,461.95 voxels/case, and 3 empty predictions. Dice is nearly flat vs @900 (−0.000299); predicted volume remains below GT mean. Best remains @600 (Dice 0.321539). It completed 449 optimizer steps over 3,800 case visits; last update norm 0.000429, cumulative update norm 0.937888, source-relative drift 0.852744. Continue the planned budget.


C16 seed44 completed the full 2,000-iteration budget. Final @2,000 metrics: mean Dice 0.321649, mIoU 0.244571, Precision 0.313041, Recall 0.480339, predicted volume 5,311.68 voxels/case (34.4% above GT mean), no empty predictions. Best checkpoint was @650 (Dice 0.325898); late LR annealing kept Dice near 0.32 but did not prevent gradual foreground expansion by the final node. The full run used 951 optimizer steps over 8,000 case visits; last update norm 0.000543, cumulative update norm 1.161050, source-relative drift 1.054289. This seed44 arm does not meet the >0.38 target.

C16 completion freed GPU0. To keep both GPUs on formal work and test the observed late expansion directly, C18 seed44 was launched as an early-anneal timing arm. It follows the same source-initialized configuration/cache protocol as C16, with the LR reduction moved from after @700 to after @500. It should reproduce the C14/C16 seed44 per-case trajectory exactly through @500; verify that before interpreting the post-transition comparison. C18 is independently supervised and auto-resumes from latest.pt. C17 seed46 remains active on GPU1. This is a mechanism-driven single-schedule comparison, not a broad hyperparameter search.


C17 seed46 post-anneal @1,000 mean Dice is 0.316286 (mIoU 0.238579), Precision 0.341794, Recall 0.432236, predicted volume 3,527.70 voxels/case, and 3 empty predictions. It is +0.001369 vs @950; no collapse is indicated. Best remains @600 (Dice 0.321539). It completed 477 optimizer steps over 4,000 visits (summary checkpoint pending refresh). Continue.

C18 seed44 source baseline @0 exactly matches C14 seed44 on all 44 per-case Dice, IoU, Precision, Recall, and predicted voxels (maximum absolute difference 0 in every metric). C18 is now at the common initialization point; initial non-finite-gradient warnings use the existing gradient guard as in prior seed44 runs. Continue to @500 and verify full same-seed trajectory before interpreting earlier annealing.

C18 seed44 @50 is exactly equal to both C14 no-anneal and C16 anneal-after-700 on all 44 per-case Dice, IoU, Precision, Recall, and predicted voxels (all maximum absolute differences 0). This validates same-seed trajectory alignment through the first node. Mean Dice is 0.284407; 15 optimizer steps have completed. Continue exact-match checks through @500 before attributing any post-switch effect.


C17 seed46 post-anneal @1,050 mean Dice is 0.316331 (mIoU 0.238713), Precision 0.339842, Recall 0.435080, predicted volume 3,602.16 voxels/case, and 3 empty predictions. It is virtually unchanged vs @1,000 (+0.000045), below GT mean volume and stable. Best remains @600 (Dice 0.321539). It completed 499 optimizer steps over 4,200 visits; last update norm 0.000500, cumulative update norm 0.964345, source-relative drift 0.876764. Continue.

C18 seed44 @100 remains exactly equal to C14 no-anneal and C16 anneal-after-700 across all 44 per-case Dice, IoU, Precision, Recall, and predicted voxels (max absolute differences all 0). Mean Dice is 0.286125; 38 optimizer steps completed. Continue matching at @150–@500, before the earlier LR change at @501.


C17 seed46 post-anneal @1,100 mean Dice is 0.317539 (mIoU 0.239846), Precision 0.338895, Recall 0.438496, predicted volume 3,669.89 voxels/case, and 3 empty predictions. Dice recovered +0.001208 vs @1,050; the late-anneal trajectory remains near 0.315–0.318 with gradual volume growth. Best remains @600 (Dice 0.321539). It completed 523 optimizer steps over 4,400 visits; last update norm 0.000510, cumulative update norm 0.976846, source-relative drift 0.888005. Continue.

C18 seed44 @150 remains exactly equal to C14 no-anneal and C16 anneal-after-700 on all 44 per-case metrics (max absolute difference 0 for Dice, IoU, Precision, Recall, and predicted voxels). Mean Dice is 0.287252; 61 optimizer steps completed. Continue same-seed validation through @500.


C17 seed46 post-anneal @1,150 mean Dice is 0.317296 (mIoU 0.239673), Precision 0.337578, Recall 0.439810, predicted volume 3,739.86 voxels/case, and 3 empty predictions. Dice dipped −0.000243 vs @1,100 while volume remains below GT mean; the trajectory is stable near 0.315–0.318. Best remains @600 (Dice 0.321539). It completed 548 optimizer steps over 4,600 case visits; last update norm 0.000479, cumulative update norm 0.990374, source-relative drift 0.900335. Continue.

C18 seed44 @200 remains exactly equal to C14 no-anneal and C16 anneal-after-700 on all 44 per-case metrics (zero maximum absolute difference for each metric). Mean Dice is 0.289672; 85 optimizer steps completed. Continue checking exact replay through @500, where C18 changes LR after the checkpoint.


C17 seed46 post-anneal @1,200 mean Dice is 0.317806 (mIoU 0.240145), Precision 0.337175, Recall 0.442029, predicted volume 3,781.41 voxels/case, and 3 empty predictions. It improved +0.000510 vs @1,150; the stable plateau continues with volume still below GT mean. Best remains @600 (Dice 0.321539). It completed 571 optimizer steps over 4,800 visits; last update norm 0.000496, cumulative update norm 1.000347, source-relative drift 0.909325. Continue.

C18 seed44 @250 is still exactly equal to C14 no-anneal and C16 anneal-after-700 on all 44 per-case Dice, IoU, Precision, Recall, and predicted voxels (all max absolute differences 0). Mean Dice is 0.293256; 109 optimizer steps completed. Continue same-seed verification through @500.


C17 seed46 post-anneal @1,250 mean Dice is 0.318288 (mIoU 0.240621), Precision 0.336531, Recall 0.444562, predicted volume 3,840.25 voxels/case, and 3 empty predictions. Dice rose +0.000482 vs @1,200; the plateau persists. Best remains @600 (Dice 0.321539). It completed 593 optimizer steps over 5,000 visits; last update norm 0.000396, cumulative update norm 1.010464, source-relative drift 0.918385. Continue.

C18 seed44 @300 remains exactly equal to C14 no-anneal and C16 anneal-after-700 on all 44 per-case metrics. Mean Dice is 0.299930; 132 optimizer steps completed. This confirms the same-seed paths remain aligned before @500; continue.


C17 seed46 post-anneal @1,300 mean Dice is 0.318383 (mIoU 0.240757), Precision 0.335387, Recall 0.446769, predicted volume 3,934.45 voxels/case, and 3 empty predictions. It rose +0.000095 vs @1,250; the stable plateau persists. Best remains @600 (Dice 0.321539). It completed 618 optimizer steps over 5,200 visits; last update norm 0.000517, cumulative update norm 1.024641, source-relative drift 0.931640. Continue.

C18 seed44 @350 remains exactly equal to C14 no-anneal and C16 anneal-after-700 across all 44 per-case Dice, IoU, Precision, Recall, and predicted voxels. Mean Dice is 0.307025; 156 optimizer steps completed. Continue to @500 before earlier annealing begins.


C17 seed46 post-anneal @1,350 mean Dice is 0.317906 (mIoU 0.240378), Precision 0.334410, Recall 0.447208, predicted volume 4,010 voxels/case (near the GT mean), and 3 empty predictions. It is essentially unchanged vs @1,300 (+0.000477); the stable plateau continues. Best remains @600 (Dice 0.321539). It completed 643 optimizer steps over 5,400 visits; last update norm 0.000464, cumulative update norm 1.038251, source-relative drift 0.944203. Continue.

C18 seed44 @400 remains exactly equal to C14 no-anneal and C16 anneal-after-700 on all 44 per-case metrics. Mean Dice is 0.310990; 180 optimizer steps completed. The 5e-6 same-seed trajectory is confirmed through @400; verify @450/@500 and the transition at @501.


C17 seed46 post-anneal @1,400 mean Dice is 0.317983 (mIoU 0.240468), Precision 0.333713, Recall 0.448467, predicted volume 4,084.52 voxels/case, and 3 empty predictions. It is nearly unchanged vs @1,350 (+0.000077); the quality plateau remains. Best remains @600 (Dice 0.321539). It completed 666 optimizer steps over 5,600 visits; last update norm 0.000544, cumulative update norm 1.049860, source-relative drift 0.954666. Continue.

C18 seed44 @450 remains exactly equal to C14 no-anneal and C16 anneal-after-700 across all 44 per-case metrics (max absolute differences all 0). Mean Dice is 0.314048; 204 optimizer steps completed. Same-seed alignment is verified through @450; verify @500 and the LR transition at @501.

C18 seed44 @500 remains exactly equal to C14 no-anneal and C16 anneal-after-700 on all 44 per-case Dice, IoU, Precision, Recall, and predicted voxels (max absolute differences all 0). Mean Dice is 0.317173; 227 optimizer steps completed. This verifies identical pre-transition training through @500. The lower LR should begin at @501; compare @510 update norm and subsequent validations.

C18 LR transition verified: @500 used LR5e-6 and @510 used LR1e-6. The @510 parameter update norm is 0.000546, about five times smaller than the pre-transition scale; early annealing is active. Continue to @550+ for quality and volume effects.

C18 early-anneal post-switch @550: mean Dice 0.317286 (mIoU 0.240253), Precision 0.363919, Recall 0.391019, predicted volume 2,787.57 voxels/case, and 9 empty. Versus the exactly matched seed44 controls C14/C16 @550, paired mean ΔDice is +0.000130 (23 higher, 9 tied, 12 lower); Precision +0.004025, Recall −0.002413, and volume −50.66 voxels/case. This is an early conservative-volume signal with essentially unchanged mean Dice, but only the first post-switch node; continue before interpreting efficacy. C18 completed 249 optimizer steps over 2,200 case visits; best is @550 (Dice 0.317286), last update norm 0.000583, cumulative update norm 0.574144, source-relative drift 0.516098.


C17 seed46 post-anneal @1,500 mean Dice is 0.318873 (mIoU 0.241210), Precision 0.332177, Recall 0.453467, predicted volume 4,248.18 voxels/case, and 3 empty predictions. Dice improved +0.000890 vs @1,450; best remains @600 (0.321539). It completed 714 optimizer steps over 6,000 visits; last update norm 0.000591, cumulative update norm 1.072926, source-relative drift 0.975432. Continue the full budget.


C18 early-anneal @600 mean Dice is 0.317680 (mIoU 0.240406), Precision 0.362018, Recall 0.392839, predicted volume 2,803.91 voxels/case, and 9 empty predictions. Against same-seed C14/C16 at @600, paired mean ΔDice is −0.003389 (100,000 paired-bootstrap resamples, seed 851600, 95% CI [−0.010227,+0.002584]; 24 higher, 8 tied, 12 lower). Precision is +0.006274, Recall −0.008552, and predicted volume −114 voxels/case. This suggests earlier annealing restrains volume but may trade recall/Dice; the CI includes zero and this is only @600. Continue under the full-budget plan. It completed 274 optimizer steps over 2,400 visits; last update norm 0.000603, cumulative update norm 0.588086, source-relative drift 0.528860.


C17 seed46 post-anneal @1,550 mean Dice is 0.319085 (mIoU 0.241402), Precision 0.330771, Recall 0.455751, predicted volume 4,356.75 voxels/case, and 3 empty predictions. It improved +0.000212 vs @1,500; remains near the stable 0.318–0.319 range. Best remains @600 (Dice 0.321539). It completed 738 optimizer steps over 6,200 visits; last update norm 0.000676, cumulative update norm 1.086930, source-relative drift 0.988356. Continue.


C17 seed46 post-anneal @1,600 mean Dice is 0.319768 (mIoU 0.242187), Precision 0.327638, Recall 0.459980, predicted volume 4,522.73 voxels/case, and 1 empty prediction. Dice improved +0.000683 vs @1,550; stable trajectory near 0.32. Best remains @600 (Dice 0.321539). It completed 763 optimizer steps over 6,400 visits; last update norm 0.000593, cumulative update norm 1.102284, source-relative drift 1.002719. Continue.


C18 early-anneal @650 mean Dice is 0.318433 (mIoU 0.240950), Precision 0.361033, Recall 0.395093, predicted volume 2,828.48 voxels/case, and 9 empty predictions. Compared with C16 anneal-after-700 at @650, paired ΔDice is −0.007465 (100,000 paired-bootstrap resamples, seed 851650, 95% CI [−0.020224,+0.003902]; 25 higher, 6 tied, 13 lower). Precision is +0.011684, Recall −0.021722, and volume −235.34 voxels/case. The earlier schedule is more conservative, with a negative but uncertain Dice difference; retain the arm to its planned budget. C18 has 298 optimizer steps over 2,600 case visits; best is now @650 (0.318433), last update norm 0.000470, cumulative update norm 0.601768, source-relative drift 0.541606.


C17 seed46 post-anneal @1,650 mean Dice is 0.320731 (mIoU 0.243142), Precision 0.325774, Recall 0.463498, predicted volume 4,660.32 voxels/case, and 1 empty prediction. Dice rose +0.000963 vs @1,600, near the best @600 (0.321539); continued gradual volume expansion. It completed 786 optimizer steps over 6,600 visits; last update norm 0.000529, cumulative update norm 1.113143, source-relative drift 1.012629. Continue.


C18 early-anneal @700 mean Dice is 0.319095 (mIoU 0.241388), Precision 0.359994, Recall 0.396978, predicted volume 2,846.70 voxels/case, and 8 empty predictions. Compared with C16 anneal-after-700 at @700, paired ΔDice is −0.005984 (100,000 paired-bootstrap resamples, seed 851700, 95% CI [−0.023705,+0.010152]; 26 higher, 6 tied, 12 lower). Precision is +0.019482, Recall −0.028766, and predicted volume −360.43 voxels/case. Earlier annealing has substantially restrained volume and improved Precision but reduced Recall; Dice point estimate is negative with wide uncertainty. This confirms the intended tradeoff, not a quality gain. Continue to test longer-term behavior. C18 completed 322 optimizer steps over 2,800 visits; last update norm 0.000442, cumulative update norm 0.612906, source-relative drift 0.551745.


C17 seed46 post-anneal @1,700 mean Dice is 0.321915 (mIoU 0.244334), Precision 0.323263, Recall 0.468816, predicted volume 4,827.75 voxels/case (22% above GT mean), and no empty predictions. It improved +0.001184 vs @1,650 and is now a new best for seed46, though still below 0.38. Expansion remains gradual. It completed 809 optimizer steps over 6,800 visits; last update norm 0.000610, cumulative update norm 1.126192, source-relative drift 1.024605. Continue full budget.


C18 early-anneal @750 mean Dice is 0.319619 (mIoU 0.241818), Precision 0.359338, Recall 0.398140, predicted volume 2,861.25 voxels/case, and 8 empty predictions. Against C14 no-anneal seed44, paired ΔDice is −0.000657 (100,000 bootstrap, seed 851750, 95% CI [−0.024072,+0.022623]); Precision +0.012365, Recall −0.034293, volume −486.59. Against C16 anneal-after-700, ΔDice is −0.005023 (95% CI [−0.022898,+0.011546]); Precision −0.002240, Recall −0.029278, volume −369.70. Early annealing consistently reduces volume but has no demonstrated Dice benefit and lowers Recall; intervals remain broad. Continue the full budget to see if restrained expansion later preserves quality. C18 completed 345 optimizer steps over 3,000 visits; best @750, last update norm 0.000392, cumulative update norm 0.622875, source-relative drift 0.560796.


C17 seed46 post-anneal @1,750 mean Dice is 0.322602 (mIoU 0.245088), Precision 0.320566, Recall 0.472957, predicted volume 5,009.39 voxels/case (about 27% above GT mean), and no empty predictions. It improved +0.000687 vs @1,700 and is a new seed46 best, though expansion continues. Still below Dice 0.38. It completed 834 optimizer steps over 7,000 visits; last update norm 0.000524, cumulative update norm 1.140203, source-relative drift 1.037646. Continue.


C18 early-anneal @800 mean Dice is 0.320947 (mIoU 0.242669), Precision 0.359364, Recall 0.400196, predicted volume 2,879.02 voxels/case, and 8 empty predictions. Against C14 no-anneal, paired ΔDice is +0.000248 (100,000 bootstrap, seed 851800, 95% CI [−0.029857,+0.031001]); Precision +0.021348, Recall −0.046162, volume −769.73. Against C16 anneal-after-700, ΔDice is −0.003852 (95% CI [−0.021952,+0.012991]); Precision −0.000840, Recall −0.030025, volume −382.89. Early annealing maintains similar point Dice with much lower volume vs no annealing, but the paired uncertainty is very wide and recall is lower; it does not demonstrate quality gain. Best is now @800 (0.320947). It completed 370 optimizer steps; last update norm 0.000570, cumulative update norm 0.635792, source-relative drift 0.572635. Continue.


C17 seed46 post-anneal @1,800 mean Dice is 0.322998 (mIoU 0.245552), Precision 0.318572, Recall 0.475679, predicted volume 5,143.82 voxels/case (30% above GT mean), and no empty predictions. It rose +0.000396 vs @1,750 and is the current seed46 best. Precision/volume show gradual foreground expansion but Dice keeps edging upward; continue to @2,000. It completed 858 optimizer steps over 7,200 visits; last update norm 0.000623, cumulative update norm 1.153564, source-relative drift 1.049879.


C18 early-anneal @850 mean Dice is 0.321740 (mIoU 0.243111), Precision 0.359019, Recall 0.401628, predicted volume 2,891.18 voxels/case, and 8 empty predictions; it is a new C18 best. Against C14 no-anneal, paired ΔDice is −0.000378 (100,000 bootstrap, seed 851850, 95% CI [−0.034583,+0.034492]); Precision +0.024757, Recall −0.053418, volume −1,012.95. Against C16 anneal-after-700, ΔDice is −0.002737 (95% CI [−0.020704,+0.014144]); Precision +0.007571, Recall −0.030301, volume −387.30. C18 retains similar point Dice with far smaller predicted volume vs no annealing, but substantial Recall tradeoff and broad CIs. The training budget remains incomplete; continue. It completed 394 optimizer steps over 3,400 visits; last update norm 0.000500, cumulative update norm 0.646444, source-relative drift 0.582364.


C17 seed46 post-anneal @1,850 mean Dice is 0.323728 (mIoU 0.246424), Precision 0.316409, Recall 0.479969, predicted volume 5,336.11 voxels/case (35% above GT mean), and no empty predictions. It rose +0.000730 vs @1,800 and is a new best; expansion continues gradually while Dice edges upward. Still below 0.38. It completed 882 optimizer steps over 7,400 visits; last update norm 0.000537, cumulative update norm 1.167007, source-relative drift 1.062262. Continue to @2,000.


C18 early-anneal @900 mean Dice is 0.322528 (mIoU 0.243612), Precision 0.358055, Recall 0.403210, predicted volume 2,908.70 voxels/case, and 8 empty predictions; this is the best C18 node so far. Against C14 no-anneal, paired ΔDice is +0.000278 (100,000 bootstrap, seed 851900, 95% CI [−0.038782,+0.039981]); Precision +0.029644, Recall −0.062916, volume −1,587.70. Against C16 anneal-after-700, ΔDice is +0.000573 (95% CI [−0.018449,+0.019389]); Precision +0.010286, Recall −0.029281, volume −401.20. Earlier annealing has held mean Dice near controls while strongly limiting volume and raising Precision, at a substantial Recall tradeoff. CIs remain very wide; no statistically stable improvement is shown. C18 completed 418 optimizer steps; last update norm 0.000374, cumulative update norm 0.658625, source-relative drift 0.593709. Continue.


C17 seed46 post-anneal @1,900 mean Dice is 0.323251 (mIoU 0.246054), Precision 0.314086, Recall 0.481956, predicted volume 5,505.02 voxels/case (about 39% above GT mean), and no empty predictions. Dice fell −0.000477 vs @1,850; the best remains @1,850 (0.323728). Volume expansion continues, but no multi-node Dice collapse is evident; the result remains below the 0.38 goal. It completed 905 optimizer steps over 7,600 visits; last update norm 0.000576, cumulative update norm 1.180152, source-relative drift 1.074481. Continue to @2,000.


C18 early-anneal @950 mean Dice is 0.323401 (mIoU 0.244308), Precision 0.357370, Recall 0.405048, predicted volume 2,922.55 voxels/case, and 8 empty predictions; this is a new C18 best. Versus same-seed C14 no-anneal, paired ΔDice is −0.000435 (100,000 bootstrap, seed 852950, 95% CI [−0.044410,+0.044811]; 29 higher, 0 tied, 15 lower), with Precision +0.044689, Recall −0.081354, and volume −2,481.89. Versus same-seed C16 anneal-after-700, ΔDice is +0.002841 (95% CI [−0.017603,+0.023967]; 26 higher, 5 tied, 13 lower), with Precision +0.010177, Recall −0.028733, and volume −423.07. The early schedule retains a similar point Dice while strongly reducing volume versus no annealing, at a substantial Recall cost. Both paired intervals include zero, so there is no stable Dice improvement. It completed 442 optimizer steps over 3,800 case visits; last update norm 0.000455, cumulative update norm 0.670003, source-relative drift 0.604188. Continue to the full budget.


C17 seed46 post-anneal @1,950 mean Dice is 0.323107 (mIoU 0.246033), Precision 0.312371, Recall 0.484857, predicted volume 5,685.45 voxels/case (about 44% above GT mean), and no empty predictions. Dice slipped −0.000145 vs @1,900; the best remains @1,850 (0.323728). Expansion is still gradual, without a multi-node quality collapse. It completed 929 optimizer steps over 7,800 visits; last update norm 0.000511, cumulative update norm 1.192656, source-relative drift 1.085896. Continue to the final @2,000 validation.


C18 early-anneal @1,000 mean Dice is 0.323314 (mIoU 0.244107), Precision 0.355306, Recall 0.406092, predicted volume 2,940.82 voxels/case, and 8 empty predictions. Versus same-seed C14 no-anneal, paired ΔDice is +0.002862 (100,000 bootstrap, seed 853000, 95% CI [−0.045828,+0.052257]; 29 higher, 0 tied, 15 lower); Precision +0.057176, Recall −0.103639, volume −3,862.39. Versus C16 anneal-after-700, ΔDice is +0.004795 (95% CI [−0.016658,+0.027548]; 27 higher, 4 tied, 13 lower), Precision +0.010399, Recall −0.027648, volume −456.61. The earlier LR reduction continues to constrain foreground volume and raise Precision, while the matched Dice confidence intervals remain wide and cross zero; no stable gain has been established. C18 completed 466 optimizer steps over 4,000 visits; last update norm 0.000554, cumulative update norm 0.682773, source-relative drift 0.615979. Continue the full budget.


C17 seed46 late-anneal replication completed its full 2,000-visit budget. Final mean Dice is 0.323125 (mIoU 0.246057), Precision 0.310745, Recall 0.488237, HD95 85.40, ASD 50.86, predicted volume 5,888.45 voxels/case (49% above GT mean), and no empty predictions. Best was @1,850 at Dice 0.323728. Against C15 seed42 @2,000 (independent seed), paired cohort ΔDice is −0.000737 (100,000 bootstrap, seed 855000, 95% CI [−0.010600,+0.009120]; 11 higher, 0 tied, 33 lower); against C16 seed44 it is +0.001476 (95% CI [−0.002696,+0.005566]; 21 higher, 1 tied, 22 lower). These comparisons are descriptive across training seeds; both intervals include zero. C17 confirms that the late-anneal trajectory is stable but does not move the result toward the 0.38 target. Foreground volume continued expanding after annealing, so lowering LR alone does not solve the expansion/precision tradeoff. It completed 954 optimizer steps over 8,000 case visits; final last update norm 0.000584, cumulative update norm 1.205974, source-relative drift 1.098110.


C19 is launched on GPU1 as a focused C1 ablation. It copies C18's seed44 B3/ROI-sqrt-PE configuration and early LR schedule, changing only `train.balance_low_consistency` from true to false. The local PE Low channel has very sparse support (mean local weight about 0.0004 and only about 0.08% of voxels above weight 0.05), yet balanced KL equalizes foreground and background contributions within that region. The hypothesis is that this can amplify rare uncertain foreground errors. C19 retains confidence weighting and the independently balanced source anchor; unbalanced Low KL normalizes by total confidence weight. This tests the class-weighting mechanism without adding a blanket background penalty. The run uses an independent cache metadata clone over the same immutable fixed-source arrays and no GT in training. Compare paired per-case nodes against C18, first verifying the exact source/start validation, then track gradients, Dice, Precision/Recall, volume, and empty cases. It has just started; no outcome is available yet.

C19 @0 exactly reproduces C18's source validation across all 44 cases: max absolute differences are 0 for Dice, IoU, Precision, Recall, and predicted voxels. This confirms the comparison begins from the same frozen source model before the Low weighting change can affect updates.

C19 @50 gives Dice 0.284515 (mIoU 0.218495), Precision 0.368300, Recall 0.338437, predicted volume 2,243.32 voxels/case, and 13 empty predictions. At the matched C18 node, Dice is 0.284407, so paired ΔDice is +0.000108 (100,000 bootstrap, seed 855050, 95% CI [−0.000008,+0.000243]; 10 higher, 26 tied, 8 lower); Precision/Recall/volume differences are +0.000090/+0.000118/+2.61. This is effectively the same early quality. C19 recorded 15 optimizer steps by @50 and parameter drift 0.02526; the change is too early to judge. Continue with the matched full budget.


C19 @100 mean Dice is 0.286229 (mIoU 0.219904), Precision 0.362544, Recall 0.342110, predicted volume 2,277.89 voxels/case, and 13 empty predictions. Versus C18 at the same node, paired ΔDice is +0.000104 (100,000 bootstrap, seed 855100, 95% CI [−0.000225,+0.000406]; 16 higher, 20 tied, 8 lower); Precision/Recall/volume differences are +0.000247/−0.000031/−0.18. Quality and volume remain practically indistinguishable at this point. C19 completed 38 optimizer steps over 400 visits; cumulative update path is 0.08609 and source-relative drift 0.07380. Continue.


C19 @150 mean Dice is 0.288585 (mIoU 0.221914), Precision 0.359049, Recall 0.346733, predicted volume 2,325.25 voxels/case, and 13 empty predictions. Versus C18 at the same node, paired ΔDice is +0.001334 (100,000 bootstrap, seed 855150, 95% CI [+0.000358,+0.002612]; 22 higher, 17 tied, 5 lower); Precision/Recall/volume differences are +0.001042/+0.001096/−1.11. This early nominally positive node is small and follows repeated evaluation of the same cohort; treat it as preliminary, not a stable result. C19 completed 61 optimizer steps over 600 visits; last update norm 0.002410, cumulative update path 0.141244, source-relative drift 0.123543. Continue the full budget.


C19 @200 mean Dice is 0.290230 (mIoU 0.223202), Precision 0.359022, Recall 0.350977, predicted volume 2,379.95 voxels/case, and 12 empty predictions. Against C18 at @200, paired ΔDice is +0.000558 (100,000 bootstrap, seed 855200, 95% CI [−0.000248,+0.001364]; 24 higher, 13 tied, 7 lower). Precision is −0.021780, Recall +0.000046, predicted volume −9.68, with one more empty case. The point Dice remains slightly positive but uncertain; no consistent precision or volume gain is established. C19 has 85 optimizer steps over 800 visits; last update norm 0.002080, cumulative update path 0.194442, source-relative drift 0.172166. Continue.


C19 @250 mean Dice is 0.292187 (mIoU 0.224348), Precision 0.370798, Recall 0.355050, predicted volume 2,434.48 voxels/case, and 11 empty predictions. Against C18 at @250, paired ΔDice is −0.001069 (100,000 bootstrap, seed 855250, 95% CI [−0.003717,+0.000754]; 21 higher, 11 tied, 12 lower). Precision is +0.002646, Recall −0.001790, and volume −26.18. The modest precision/volume shift does not offset a small uncertain Dice deficit. C19 completed 109 optimizer steps over 1,000 visits; last update norm 0.001631, cumulative update path 0.243984, source-relative drift 0.215893. Continue.


C19 @300 mean Dice is 0.294677 (mIoU 0.225714), Precision 0.368307, Recall 0.358400, predicted volume 2,470.73 voxels/case, and 11 empty predictions. Versus C18 at @300, paired ΔDice is −0.005253 (100,000 bootstrap, seed 855300, 95% CI [−0.012443,−0.000337]; 19 higher, 11 tied, 14 lower). Precision is −0.002074, Recall −0.006303, and volume −63.84. This node nominally favors C18, with a small Dice deficit for C19 and modestly lower volume. It is one interim node on a repeatedly examined cohort, so do not stop on it alone; continue and check for persistence. C19 completed 132 optimizer steps over 1,200 visits; last update norm 0.001661, cumulative update path 0.280604, source-relative drift 0.245945.


C19 @350 mean Dice is 0.302010 (mIoU 0.230779), Precision 0.373485, Recall 0.366463, predicted volume 2,515.59 voxels/case, and 11 empty predictions. Versus C18 at @350, paired ΔDice is −0.005015 (100,000 bootstrap, seed 855350, 95% CI [−0.013184,+0.000648]; 20 higher, 11 tied, 13 lower). Precision is +0.002063, Recall −0.006568, and volume −78.52. The negative point difference has persisted for two nodes, though the @350 CI crosses zero; no consistent quality improvement from removing Low class balance is evident. Continue to longer checkpoints to assess whether this early adaptation lag recovers. C19 completed 156 optimizer steps over 1,400 visits; last update norm 0.001808, cumulative update path 0.330757, source-relative drift 0.289151.


C19 @400 mean Dice is 0.304995 (mIoU 0.232370), Precision 0.373017, Recall 0.369884, predicted volume 2,557.55 voxels/case, and 11 empty predictions. Versus C18 at @400, paired ΔDice is −0.005995 (100,000 bootstrap, seed 855400, 95% CI [−0.014178,+0.000248]; 20 higher, 10 tied, 14 lower). Precision is +0.003559, Recall −0.010529, volume −109.66, and C19 has one more empty prediction. The Dice deficit persists at the point-estimate level, while the interval still crosses zero; the same precision/recall and volume tradeoff continues. C19 completed 180 optimizer steps over 1,600 visits; last update norm 0.002069, cumulative update path 0.381739, source-relative drift 0.333027. Continue.


C19 @450 mean Dice is 0.305968 (mIoU 0.233025), Precision 0.372190, Recall 0.370414, predicted volume 2,575.16 voxels/case, and 11 empty predictions. Versus C18 at @450, paired ΔDice is −0.008080 (100,000 bootstrap, seed 855450, 95% CI [−0.017821,−0.000013]; 20 higher, 9 tied, 15 lower); Precision +0.004656, Recall −0.015120, volume −156.05, with two additional empty predictions. This is a larger negative point estimate and its interval narrowly excludes zero, following earlier negative nodes; it also retains lower predicted volume and Recall. Because this is a repeatedly reused cohort and the planned run is still early, continue through the next prespecified nodes before an effectiveness decision. C19 completed 204 optimizer steps over 1,800 visits; last update norm 0.001735, cumulative update path 0.422183, source-relative drift 0.365825.


C19 @500/@550/@600 confirms sustained inferiority versus matched C18. C19 Dice is 0.305471/0.305909/0.306926, compared with C18 0.317173/0.317286/0.317680. Paired ΔDice is −0.011702 (95% CI [−0.023109,−0.001793]), −0.011377 ([−0.022781,−0.001397]), and −0.010754 ([−0.022185,−0.000601]), each from 100,000 case-bootstrap resamples (seeds 855500/855550/855600). C19 has higher Precision by +0.005839/+0.006684/+0.008660, lower Recall by −0.022290/−0.022315/−0.022640, and lower predicted volume by 206.0/213.3/220.5 voxels/case; it has 11/11/10 empty predictions vs9/9/9 for C18. The lower volume and Recall did not preserve Dice. This is a consistent class-balance tradeoff with no quality gain, so the predefined sustained-ineffectiveness decision was applied after @600 rather than spending the remaining budget. C19 stopped with its latest and best checkpoint preserved at @600 (Dice 0.306926); 274 optimizer steps over 2,400 case visits, last update norm 0.000498, cumulative update path 0.490320, source-relative drift 0.419825. Keep its config, checkpoint, logs, and validation CSVs as formal failure evidence.


C20 is now queued/starting on GPU1. It copies C18's seed44 early-anneal B3/ROI-sqrt-PE setup and changes only `source_anchor.weight` from0.5 to0.3, preserving balanced KL and the confirmed balanced Low channel. The rationale is to test whether the stronger source anchor that restrains foreground volume in C18 also suppresses recall; a smaller anchor could restore adaptation while the LR schedule still limits updates. It uses a separate cache metadata clone over the fixed C6 arrays, with no GT in training. Compare paired cases to C18 at every matched validation node; this is exploratory on the reused cohort and does not presume improvement.

C20 has launched on GPU1. Its @0 validation exactly matches C18 on all44 cases: max absolute differences are zero for Dice, IoU, Precision, Recall, and predicted voxels. This verifies the same source initialization before the anchor-weight change affects training.

C20 @50 mean Dice is 0.284456 (mIoU 0.218456), Precision 0.368361, Recall 0.338319, predicted volume 2,240.27 voxels/case, and 13 empty predictions. Against matched C18, paired ΔDice is +0.000050 (100,000 bootstrap, seed 856050, 95% CI [−0.000013,+0.000137]; 10 higher, 29 tied, 5 lower); Precision/Recall/volume differences are +0.000151/approximately0/−0.43. The initial quality and volume are effectively identical. C20 recorded 15 optimizer steps over 200 visits; cumulative update path 0.030534, source-relative drift 0.023237. Continue.


C20 @100 mean Dice is 0.286103 (mIoU 0.219726), Precision 0.362252, Recall 0.342161, predicted volume 2,279.20 voxels/case, and 13 empty predictions. Against C18 at @100, paired ΔDice is −0.000022 (100,000 bootstrap, seed 856100, 95% CI [−0.000121,+0.000054]; 7 higher, 29 tied, 8 lower); Precision/Recall/volume differences are −0.000045/+0.000020/+1.14. The source-anchor reduction has not measurably changed early quality. C20 completed 38 optimizer steps over 400 visits; cumulative update path 0.092138 and source-relative drift 0.076798. Continue.


C20 @150 mean Dice is 0.288140 (mIoU 0.221364), Precision 0.359136, Recall 0.346499, predicted volume 2,327.61 voxels/case, and 13 empty predictions. Against matched C18, paired ΔDice is +0.000889 (100,000 bootstrap, seed 856150, 95% CI [+0.000038,+0.002016]; 10 higher, 24 tied, 10 lower); Precision/Recall/volume differences are +0.001130/+0.000862/+1.25. This is a small early point gain with a nominal interval excluding zero, but the repeatedly reused cohort and frequent interim tests make it preliminary. C20 completed 61 optimizer steps over 600 visits; last update norm 0.002651, cumulative update path 0.150791, source-relative drift 0.130074. Continue.


C20 @200 mean Dice is 0.289578 (mIoU 0.222354), Precision 0.380583, Recall 0.350973, predicted volume 2,391.41 voxels/case, and 11 empty predictions. Against C18 at @200, paired ΔDice is −0.000094 (100,000 bootstrap, seed 856200, 95% CI [−0.000261,+0.000017]; 5 higher, 22 tied, 17 lower); Precision/Recall/volume differences are −0.000219/+0.000043/+1.77. The anchor-weight reduction remains practically indistinguishable in quality, precision, recall, and volume at this node. C20 completed 85 optimizer steps over 800 visits; last update norm 0.002462, cumulative update path 0.212112, source-relative drift 0.187166. Continue.


C20 @250 mean Dice is 0.293313 (mIoU 0.224692), Precision 0.368216, Recall 0.356844, predicted volume 2,461.95 voxels/case, and 11 empty predictions. Against C18 at @250, paired ΔDice is +0.000057 (100,000 bootstrap, seed 856250, 95% CI [−0.000065,+0.000225]; 11 higher, 22 tied, 11 lower); Precision/Recall/volume differences are +0.000064/+0.000004/+1.30. The runs remain practically identical at this node. C20 completed 109 optimizer steps over 1,000 visits; last update norm 0.002738, cumulative update path 0.272260, source-relative drift 0.241761. Continue.

An early matched case visit (@30, case0000155006) shows Low KL scalar loss 1.6780 for C19 vs 4.1739 for C18, while the reported Low gradient norms are nearly equal (0.01026 vs 0.01014); High loss and Dynamic-hard BCE are also nearly identical. This indicates the class-balance switch changes the loss value and per-class allocation but does not automatically shrink the aggregate Low gradient at this example. It is too early to infer a training-quality effect; continue the matched run and inspect more visits/validation nodes.

The next matched case (@40, case0032929968) shows where the effect is strongest: Low loss fell from 1.6545 to 0.03164 and its reported gradient norm from 4.58095 to 0.01689, while High loss remained 0.5029 in both runs and Dynamic-hard BCE 0.00975. Across the first40 matched visits, C19 Low loss is lower at all four logged checkpoints; gradient norms are similar for visits20/30 but differ sharply at visit40. This is consistent with unbalanced weighting attenuating a low-mass uncertain region when its total weight is below the KL normalization floor. Sample size remains tiny; continue to validation nodes before judging quality or deciding whether the objective becomes ineffective.

Across the14 matched logged case visits through @150, mean Low gradient norm is 0.924 for C18 and 0.422 for C19 (54% lower), driven by a few large-gradient cases; the medians are nearly identical (0.00507 vs0.00513). Mean High gradient norm differs by only about3% (5.108 vs4.935). This supports selective attenuation of high-contribution Low cases rather than a uniform reduction. The estimate is based on sparse per-10-visit diagnostics and will be checked against longer-run optimizer steps, drift, and later validation trajectory on the same reused 44-case cohort.

Using all19 matched every-10-iteration diagnostics through @200, mean Low loss is 3.224 for C18 vs1.283 for C19 (−60%), and mean Low gradient norm is 0.761 vs0.368 (−52%). Median Low gradient is 0 in both, showing that the aggregate difference comes from a small number of active high-contribution cases. High loss is effectively unchanged (0.7632 vs0.7644) and High gradient norm is close (4.466 vs4.356). This confirms that C19 specifically reduces the sparse Low-channel tail, while aggregate update scale and validation quality still require longer-run comparison.


C18 early-anneal @1,050 mean Dice is 0.324065 (mIoU 0.244701), Precision 0.354257, Recall 0.408580, predicted volume 2,964.57 voxels/case, and 8 empty predictions. Against the same-seed C16 late-anneal arm at @1,050, paired ΔDice is +0.004664 (100,000 bootstrap, seed 855051, 95% CI [−0.017237,+0.028050]; 28 higher, 4 tied, 12 lower). Precision is +0.010454, Recall −0.029240, and volume −488.93 voxels/case. This small point Dice advantage remains uncertain and the early schedule keeps substantially lower volume with lower Recall. HD95 and ASD means are infinite because some cases have empty predictions. C18 completed 491 optimizer steps over 4,200 visits; last update norm 0.000427, cumulative update norm 0.694461, source-relative drift 0.626589. Continue toward @2,000.


C18 @1,100 mean Dice is 0.324212 (mIoU 0.244769), Precision 0.353264, Recall 0.409836, predicted volume 2,980.05 voxels/case, and 8 empty predictions. Versus C16 seed44 at the same node, paired ΔDice is +0.005167 (100,000 bootstrap, seed 855110, 95% CI [−0.017662,+0.029624]; 28 higher, 4 tied, 12 lower), with Precision +0.013128, Recall −0.030071 and volume −538.32. The point lead remains uncertain; the earlier schedule preserves its lower-volume / lower-Recall tradeoff. HD95 and ASD means are infinite due to empty predictions. C18 has 515 optimizer steps over 4,400 visits; last update norm 0.000671, cumulative update norm 0.706577, source-relative drift 0.637484. Continue.


C18 @1,150 mean Dice is 0.324846 (mIoU 0.245163), Precision 0.352660, Recall 0.411453, predicted volume 2,995.95 voxels/case, and 7 empty predictions. Against same-seed C16 at @1,150, paired ΔDice is +0.006325 (100,000 bootstrap, seed 855115, 95% CI [−0.017050,+0.031965]; 27 higher, 3 tied, 14 lower); Precision is +0.014730, Recall −0.029650, and volume −597.68. The early schedule is modestly ahead by point Dice, with wide uncertainty and the same Precision/Recall/volume tradeoff. HD95 and ASD mean remain infinite because of empty predictions. C18 completed 539 optimizer steps over 4,600 visits; last update norm 0.000656, cumulative update norm 0.721574, source-relative drift 0.651380. Continue.


C18 @1,200 mean Dice is 0.324452 (mIoU 0.244757), Precision 0.351834, Recall 0.411003, predicted volume 3,000.05 voxels/case, and 6 empty predictions. Versus same-seed C16 at @1,200, paired ΔDice is +0.006972 (100,000 bootstrap, seed 855120, 95% CI [−0.016955,+0.033215]; 28 higher, 3 tied, 13 lower); Precision +0.015812, Recall −0.029775, and volume −651.27. The point lead remains uncertain; volume remains lower and Recall lower. HD95/ASD means are infinite due to empty predictions. C18 completed 564 optimizer steps over 4,800 visits; last update norm 0.000552, cumulative update norm 0.735173, source-relative drift 0.663729. Continue.


C18 @1,250 mean Dice is 0.324567 (mIoU 0.244758), Precision 0.349854, Recall 0.413215, predicted volume 3,024.18 voxels/case, and 6 empty predictions. Against same-seed C16 at @1,250, paired ΔDice is +0.006751 (100,000 bootstrap, seed 855125, 95% CI [−0.017282,+0.033333]; 28 higher, 3 tied, 13 lower); Precision +0.014806, Recall −0.029694, volume −688.93. The Dice point advantage remains uncertain; early annealing continues to restrain foreground volume and Recall. HD95/ASD means are infinite due to empty predictions. C18 has 588 optimizer steps over 5,000 visits; last update norm 0.000362, cumulative update norm 0.747141, source-relative drift 0.674768. Continue.


C18 @1,300 mean Dice is 0.324990 (mIoU 0.244930), Precision 0.348672, Recall 0.415402, predicted volume 3,047.05 voxels/case, and 6 empty predictions. Against same-seed C16 at @1,300, paired ΔDice is +0.007130 (100,000 bootstrap, seed 855130, 95% CI [−0.016941,+0.033972]; 28 higher, 3 tied, 13 lower); Precision +0.014830, Recall −0.029440, volume −730.32. Point lead and lower volume persist, but the CI remains wide and crosses zero. HD95/ASD mean remain infinite due to empty predictions. C18 completed 611 optimizer steps over 5,200 visits; last update norm 0.000568, cumulative update norm 0.758802, source-relative drift 0.685382. Continue.


C18 @1,350 mean Dice is 0.324770 (mIoU 0.244827), Precision 0.347409, Recall 0.416084, predicted volume 3,058.34 voxels/case, and 6 empty predictions. Against same-seed C16 at @1,350, paired ΔDice is +0.006923 (100,000 bootstrap, seed 855135, 95% CI [−0.017124,+0.033732]; 28 higher, 3 tied, 13 lower); Precision +0.014532, Recall −0.030493, volume −771.05. The point lead remains uncertain; HD95/ASD averages remain infinite because of empty predictions. C18 has 636 optimizer steps over 5,400 visits; last update norm 0.000477, cumulative update norm 0.770944, source-relative drift 0.696445. Continue.


C18 @1,400 mean Dice is 0.324655 (mIoU 0.244694), Precision 0.345938, Recall 0.416986, predicted volume 3,069.55 voxels/case, and 6 empty predictions. Versus same-seed C16 at @1,400, paired ΔDice is +0.006215 (100,000 bootstrap, seed 855140, 95% CI [−0.018125,+0.033226]; 28 higher, 3 tied, 13 lower); Precision +0.013407, Recall −0.031402, and volume −815.02. The broad interval continues to include zero; earlier annealing retains the volume/Recall tradeoff without a demonstrated stable gain. HD95/ASD means remain infinite due to empty predictions. C18 completed 660 optimizer steps over 5,600 visits; last update norm 0.000421, cumulative update path 0.781690, source-relative drift 0.706291. Continue.


C18 @1,450 mean Dice is 0.325409 (mIoU 0.245155), Precision 0.345024, Recall 0.419579, predicted volume 3,098.30 voxels/case, and 6 empty predictions. Versus same-seed C16 at @1,450, paired ΔDice is +0.005666 (100,000 bootstrap, seed 855145, 95% CI [−0.018867,+0.032599]; 28 higher, 3 tied, 13 lower); Precision +0.013004, Recall −0.033651, volume −877.11. The earlier-anneal point lead and lower volume persist, but the confidence interval continues to include zero. HD95/ASD means remain infinite due to empty predictions. C18 completed 684 optimizer steps over 5,800 visits; last update norm 0.000423, cumulative update path 0.792801, source-relative drift 0.716444. Continue.


C18 @1,500 mean Dice is 0.325304 (mIoU 0.244983), Precision 0.343626, Recall 0.421245, predicted volume 3,120.64 voxels/case, and 6 empty predictions. Versus same-seed C16 at @1,500, paired ΔDice is +0.005942 (100,000 bootstrap, seed 855150, 95% CI [−0.018163,+0.032352]; 28 higher, 3 tied, 13 lower); Precision +0.012503, Recall −0.033006, volume −936.00. This is consistent with the earlier-anneal volume/Recall tradeoff and still does not establish a stable Dice gain. HD95/ASD means remain infinite due to empty predictions. C18 completed 708 optimizer steps over 6,000 visits; last update norm 0.000489, cumulative update path 0.804306, source-relative drift 0.726955. Continue.


C18 @1,550 mean Dice is 0.325413 (mIoU 0.245184), Precision 0.342428, Recall 0.423122, predicted volume 3,141.70 voxels/case, and 6 empty predictions; this is the new best. Against C16 @1,550, paired ΔDice is +0.006800 (100,000 bootstrap, seed 856550, 95% CI [−0.016997,+0.032733]; 27 higher, 3 tied, 14 lower); Precision +0.012701, Recall −0.031546, and volume −990.16. The point advantage is still uncertain, with lower volume and Recall. HD95/ASD means remain infinite. Continue.

C18 @1,600 mean Dice is 0.324875 (mIoU 0.244760), Precision 0.363339, Recall 0.424719, predicted volume 3,170.57 voxels/case, and 5 empty predictions. Against C16, paired ΔDice is +0.006142 (100,000 bootstrap, seed 856600, 95% CI [−0.017567,+0.031936]; 28 higher, 2 tied, 14 lower); Precision +0.035109, Recall −0.033088, volume −1,097.39. This node has a Precision recovery, but Dice uncertainty remains broad and Recall/volume remain lower. Continue.

C18 @1,650 mean Dice is 0.324336 (mIoU 0.244383), Precision 0.361293, Recall 0.426132, predicted volume 3,196.70 voxels/case, and 5 empty predictions. Against C16, paired ΔDice is +0.005043 (100,000 bootstrap, seed 856650, 95% CI [−0.019098,+0.030997]; 30 higher, 0 tied, 14 lower); Precision +0.033979, Recall −0.034825, and volume −1,215.66. C18 retains a similar point Dice and markedly smaller predicted volume; no stable Dice improvement is established. C18 has 780 optimizer steps over 6,600 visits; last update norm 0.000565, cumulative update path 0.841963, source-relative drift 0.761554. Continue.


C18 @1,700 mean Dice is 0.323702 (mIoU 0.243831), Precision 0.348631, Recall 0.428078, predicted volume 3,222.80 voxels/case, and 5 empty predictions. Versus same-seed C16 at @1,700, paired ΔDice is +0.004939 (100,000 bootstrap, seed 855170, 95% CI [−0.018530,+0.029854]; 30 higher, 0 tied, 14 lower); Precision +0.022800, Recall −0.034446, and volume −1,312.66. The point advantage is smaller and remains uncertain; the substantially lower volume and Recall persist. HD95/ASD means are infinite because of empty predictions. C18 completed 804 optimizer steps over 6,800 visits; last update norm 0.000341, cumulative update path 0.853858, source-relative drift 0.772547. Continue.


C18 @1,750 mean Dice is 0.322153 (mIoU 0.242884), Precision 0.349121, Recall 0.429536, predicted volume 3,254.61 voxels/case, and 5 empty predictions. Versus same-seed C16, paired ΔDice is +0.003384 (100,000 bootstrap, seed 855175, 95% CI [−0.019149,+0.026622]; 30 higher, 0 tied, 14 lower); Precision +0.025145, Recall −0.034762, and volume −1,382.30. This is a small point lead with broad uncertainty. HD95/ASD means remain infinite due to empty predictions. C18 completed 829 optimizer steps over 7,000 visits; last update norm 0.000480, cumulative update path 0.865424, source-relative drift 0.783091. Continue.


C18 @1,800 mean Dice is 0.320483 (mIoU 0.241734), Precision 0.348521, Recall 0.430663, predicted volume 3,292.18 voxels/case, and 5 empty predictions. Against same-seed C16, paired ΔDice is +0.001135 (100,000 bootstrap, seed 855180, 95% CI [−0.020521,+0.023470]; 30 higher, 0 tied, 14 lower); Precision +0.025746, Recall −0.035976, volume −1,450.73. The paired point lead has narrowed and remains highly uncertain; best stays @1,550 (Dice 0.325413). HD95/ASD mean is infinite due to empty predictions. C18 completed 852 optimizer steps over 7,200 visits; last update norm 0.000503, cumulative update path 0.876692, source-relative drift 0.793497. Continue to @2,000.


C18 @1,850 mean Dice is 0.320045 (mIoU 0.241623), Precision 0.347027, Recall 0.433082, predicted volume 3,343.82 voxels/case, and 4 empty predictions. Against C16, paired ΔDice is +0.000154 (100,000 bootstrap, seed 855185, 95% CI [−0.021323,+0.022201]; 30 higher, 0 tied, 14 lower); Precision +0.026823, Recall −0.036820, volume −1,545.52. The trajectories are now essentially tied in point Dice; the interval is broad. HD95/ASD mean remains infinite due to empty predictions. C18 completed 877 optimizer steps over 7,400 visits; last update norm 0.000468, cumulative update path 0.888973, source-relative drift 0.804889. Continue to @2,000.


C18 @1,900 mean Dice is 0.321035 (mIoU 0.242605), Precision 0.346979, Recall 0.436343, predicted volume 3,389.09 voxels/case, and 4 empty predictions. Versus same-seed C16, paired ΔDice is +0.000782 (100,000 bootstrap, seed 855190, 95% CI [−0.019756,+0.022270]; 30 higher, 0 tied, 14 lower); Precision +0.029267, Recall −0.036551, volume −1,626.48. The two runs remain effectively tied on Dice; C18 has lower volume and Recall. HD95/ASD mean remains infinite due to empty predictions. C18 completed 898 optimizer steps over 7,600 visits; last update norm 0.000549, cumulative update path 0.900523, source-relative drift 0.815528. Continue to @2,000.


C18 @1,950 mean Dice is 0.320708 (mIoU 0.242476), Precision 0.343861, Recall 0.439323, predicted volume 3,441.05 voxels/case, and 4 empty predictions. Versus same-seed C16, paired ΔDice is −0.000306 (100,000 bootstrap, seed 855195, 95% CI [−0.020892,+0.020676]; 30 higher, 0 tied, 14 lower); Precision +0.028653, Recall −0.037527, volume −1,705.48. The late trajectory remains indistinguishable in Dice; lower volume is still paired with lower Recall. HD95/ASD mean remains infinite because of empty predictions. C18 completed 922 optimizer steps over 7,800 visits; last update norm 0.000519, cumulative update path 0.912441, source-relative drift 0.826395. Continue to the final node.


C18 early-anneal @2,000 completed its full budget: Dice 0.320467 (mIoU 0.242348), Precision 0.341548, Recall 0.441398, HD95/ASD means infinite due to 4 empty predictions, and predicted volume 3,499.86 voxels/case vs GT mean 3,951.84. Best is @1,550 Dice 0.325413. Against same-seed C16 late-anneal @2,000, paired ΔDice is −0.001182 (100,000 bootstrap, seed 856000, 95% CI [−0.021801,+0.019770]; 30 higher, 0 tied, 14 lower); Precision +0.028507, Recall −0.038941, volume −1,811.82. Early annealing substantially restrained volume and improved Precision, but lowered Recall and did not improve Dice reliably; the best intermediate checkpoint did not persist to the fixed endpoint. It completed 947 optimizer steps over 8,000 visits; final last update norm 0.000517, cumulative update path 0.924995, source-relative drift 0.837931. This completes the C18 timing ablation.

## C21: one Student snapshot refresh on the C18 early-anneal base

C18 completed its 2,000-visit fixed-cache run, making it the same-seed reference for the staged return of dynamic uncertainty in Direction 4. C21 copies C18's seed, B3/ROI-sqrt allocation, LR schedule (5e-6 through visit 500, then 1e-6), source anchor, optimizer settings, and all other configuration. Its sole method change is `dynamic_hard.max_refresh_cycles: 0 -> 1`. The initial cache is an independent metadata clone over the immutable C6 source arrays. After initial complete case coverage, C21 performs one standard-protocol Student-snapshot refresh, then continues from the refreshed cache. Image-level confidence and pixel-level PE remain fixed, so this isolates the pseudo-label/cache refresh stage rather than claiming to restore all uncertainty layers. No GT is used for cache construction or training.

C21 was queued and launched on physical GPU0 on 2026-11-30 11:38 CST. Supervisor `auto_launch_C4_semantic_update_validation.py` is configured for automatic resume from `latest.pt`; the queue records the exact config hash and paired control. Compare all matched 50-visit validation nodes to C18 on the reused 44-case cohort. Interpret interim bootstrap intervals exploratorily because the cohort is repeatedly reused. At visit600, cache version was0 and coverage was 100/101; C21 exactly matched C18 across every case and all five saved validation metrics at all nodes @0 through @600. Its @600 Dice is 0.317680 and it completed 274 optimizer steps over 600 case visits. Full coverage was reached at iteration607; the one Student-snapshot refresh completed at iteration608 after building version1 cache arrays for all 101 cases. Post-refresh validation Dice is 0.318582 at @650, 0.319339 at @700, and 0.320397 at @750. Against same-seed C18, paired ΔDice is +0.000149 (95% CI [+0.000025,+0.000304]) at @650, +0.000244 (95% CI [−0.000022,+0.000546]) at @700, and +0.000778 (95% CI [−0.000148,+0.001955]) at @750, each from 100,000 bootstrap resamples. At @750, 15 cases improved, 13 tied, and 16 declined; Precision changed +0.000321, Recall +0.001441, and predicted volume +12.73 voxels/case. All post-refresh point deltas are positive, but the intervals at @700 and @750 include zero; this repeated-cohort evidence does not yet establish a stable gain. Continue to later nodes.

C21 matched-trajectory check: at every saved node @0–@400 (50-visit spacing), all 44 cases have exactly equal Dice, IoU, Precision, Recall, and predicted voxels to C18. The sole config difference (`max_refresh_cycles`) has not yet become active.


<!-- AUTO_C20_C21_START -->
## Automated matched-node analysis: matched controls

Paired bootstrap resamples 44 validation cases with replacement (100,000 draws, deterministic node-specific seeds). Each candidate is compared with the matched control named in the table. These repeated-cohort intervals are exploratory.

| Run vs control | Visit | Mean Dice | Δ Dice (95% CI) | Δ Precision | Δ Recall | Δ predicted voxels/case | Higher/tied/lower |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2 source-anchor weight 0.3 vs C18 | 0 | 0.283467 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| C2 source-anchor weight 0.3 vs C18 | 50 | 0.284456 | +0.000050 [-0.000013, +0.000137] | +0.000151 | -0.000000 | -0.4 | 10/29/5 |
| C2 source-anchor weight 0.3 vs C18 | 100 | 0.286103 | -0.000022 [-0.000122, +0.000053] | -0.000045 | +0.000020 | +1.1 | 7/29/8 |
| C2 source-anchor weight 0.3 vs C18 | 150 | 0.288140 | +0.000889 [+0.000036, +0.002018] | +0.001130 | +0.000862 | +1.2 | 10/24/10 |
| C2 source-anchor weight 0.3 vs C18 | 200 | 0.289578 | -0.000094 [-0.000262, +0.000016] | -0.000219 | +0.000043 | +1.8 | 5/22/17 |
| C2 source-anchor weight 0.3 vs C18 | 250 | 0.293313 | +0.000057 [-0.000065, +0.000226] | +0.000064 | +0.000004 | +1.3 | 11/22/11 |
| C2 source-anchor weight 0.3 vs C18 | 300 | 0.299586 | -0.000344 [-0.000730, -0.000061] | -0.000265 | -0.000290 | +0.7 | 6/22/16 |
| C2 source-anchor weight 0.3 vs C18 | 350 | 0.306729 | -0.000296 [-0.000698, -0.000036] | -0.000190 | -0.000415 | +1.7 | 4/22/18 |
| C2 source-anchor weight 0.3 vs C18 | 400 | 0.310645 | -0.000344 [-0.000833, +0.000029] | -0.000177 | -0.000679 | +0.9 | 8/17/19 |
| C2 source-anchor weight 0.3 vs C18 | 450 | 0.313515 | -0.000533 [-0.001186, -0.000034] | -0.000166 | -0.000630 | -1.1 | 9/16/19 |
| C2 source-anchor weight 0.3 vs C18 | 500 | 0.315718 | -0.001455 [-0.002536, -0.000559] | -0.000765 | -0.002086 | -1.6 | 6/17/21 |
| C2 source-anchor weight 0.3 vs C18 | 550 | 0.315955 | -0.001331 [-0.002337, -0.000488] | -0.000136 | -0.002020 | -2.8 | 9/15/20 |
| one Student-snapshot refresh vs C18 | 0 | 0.283467 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 50 | 0.284407 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 100 | 0.286125 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 150 | 0.287252 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 200 | 0.289672 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 250 | 0.293256 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 300 | 0.299930 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 350 | 0.307025 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 400 | 0.310990 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 450 | 0.314048 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 500 | 0.317173 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 550 | 0.317286 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 600 | 0.317680 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| one Student-snapshot refresh vs C18 | 650 | 0.318582 | +0.000149 [+0.000025, +0.000304] | +0.000026 | +0.000358 | +3.0 | 10/23/11 |
| one Student-snapshot refresh vs C18 | 700 | 0.319339 | +0.000244 [-0.000022, +0.000546] | +0.000069 | +0.000420 | +5.3 | 13/17/14 |
| one Student-snapshot refresh vs C18 | 750 | 0.320397 | +0.000778 [-0.000148, +0.001955] | +0.000321 | +0.001441 | +12.7 | 15/13/16 |
| one Student-snapshot refresh vs C18 | 800 | 0.321835 | +0.000889 [-0.000174, +0.002474] | +0.000147 | +0.001647 | +14.3 | 12/13/19 |
| one Student-snapshot refresh vs C18 | 850 | 0.322579 | +0.000839 [+0.000053, +0.001851] | -0.000700 | +0.002133 | +18.8 | 13/12/19 |
| one Student-snapshot refresh vs C18 | 900 | 0.323272 | +0.000744 [+0.000124, +0.001464] | -0.000612 | +0.002128 | +19.2 | 14/12/18 |
| one Student-snapshot refresh vs C18 | 950 | 0.323551 | +0.000151 [-0.000534, +0.000903] | -0.001377 | +0.001507 | +19.4 | 12/11/21 |
| one Student-snapshot refresh vs C18 | 1000 | 0.323861 | +0.000547 [-0.000425, +0.001628] | -0.000973 | +0.002363 | +26.0 | 12/12/20 |
| one Student-snapshot refresh vs C18 | 1050 | 0.325209 | +0.001144 [+0.000097, +0.002321] | -0.000476 | +0.003244 | +30.3 | 14/11/19 |
| one Student-snapshot refresh vs C18 | 1100 | 0.326602 | +0.002390 [+0.000370, +0.005003] | +0.000459 | +0.004583 | +38.0 | 15/10/19 |
| one Student-snapshot refresh vs C18 | 1150 | 0.326909 | +0.002063 [+0.000003, +0.004515] | -0.000206 | +0.004548 | +43.5 | 15/9/20 |
| one Student-snapshot refresh vs C18 | 1200 | 0.325796 | +0.001344 [-0.000320, +0.003271] | -0.001781 | +0.004855 | +49.2 | 13/8/23 |
| one Student-snapshot refresh vs C18 | 1250 | 0.325945 | +0.001378 [-0.000557, +0.003500] | -0.001253 | +0.004436 | +49.0 | 15/9/20 |
| one Student-snapshot refresh vs C18 | 1300 | 0.326024 | +0.001034 [-0.000893, +0.003049] | -0.001892 | +0.004305 | +51.2 | 13/8/23 |
| one Student-snapshot refresh vs C18 | 1350 | 0.326054 | +0.001284 [-0.001113, +0.003841] | -0.001804 | +0.004747 | +57.2 | 12/8/24 |
| one Student-snapshot refresh vs C18 | 1400 | 0.326273 | +0.001618 [-0.000956, +0.004509] | -0.001199 | +0.005066 | +56.5 | 13/6/25 |
| one Student-snapshot refresh vs C18 | 1450 | 0.326449 | +0.001041 [-0.001436, +0.003520] | -0.002128 | +0.005090 | +60.5 | 13/8/23 |
| one Student-snapshot refresh vs C18 | 1500 | 0.326438 | +0.001134 [-0.001082, +0.003425] | -0.002203 | +0.005456 | +64.8 | 13/6/25 |
| one Student-snapshot refresh vs C18 | 1550 | 0.326197 | +0.000785 [-0.001361, +0.003097] | +0.020395 | +0.005053 | +68.3 | 13/7/24 |
| one Student-snapshot refresh vs C18 | 1600 | 0.325884 | +0.001009 [-0.001270, +0.003465] | -0.002070 | +0.005712 | +71.2 | 14/8/22 |
| one Student-snapshot refresh vs C18 | 1650 | 0.326305 | +0.001969 [-0.000663, +0.004821] | -0.010629 | +0.007316 | +74.8 | 15/5/24 |
| one Student-snapshot refresh vs C18 | 1700 | 0.324826 | +0.001123 [-0.003031, +0.004989] | +0.000781 | +0.007180 | +83.1 | 13/6/25 |
| one Student-snapshot refresh vs C18 | 1750 | 0.323972 | +0.001819 [-0.002534, +0.006322] | -0.000036 | +0.008264 | +94.3 | 13/7/24 |
| one Student-snapshot refresh vs C18 | 1800 | 0.322810 | +0.002327 [-0.001224, +0.006354] | -0.001306 | +0.008909 | +103.7 | 15/4/25 |
| one Student-snapshot refresh vs C18 | 1850 | 0.321915 | +0.001870 [-0.001370, +0.005603] | -0.002680 | +0.008829 | +110.9 | 15/4/25 |
| one Student-snapshot refresh vs C18 | 1900 | 0.321748 | +0.000713 [-0.001899, +0.003434] | -0.004556 | +0.007644 | +116.2 | 13/4/27 |
| one Student-snapshot refresh vs C18 | 1950 | 0.321701 | +0.000993 [-0.001710, +0.003809] | -0.004780 | +0.007025 | +124.1 | 13/4/27 |
| one Student-snapshot refresh vs C18 | 2000 | 0.322061 | +0.001594 [-0.001500, +0.004784] | -0.003283 | +0.007901 | +131.4 | 15/3/26 |
| snapshot refresh + dynamic pixel PE vs C21 | 0 | 0.283467 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 50 | 0.284407 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 100 | 0.286125 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 150 | 0.287252 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 200 | 0.289672 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 250 | 0.293256 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 300 | 0.299930 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 350 | 0.307025 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 400 | 0.310990 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 450 | 0.314048 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 500 | 0.317173 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 550 | 0.317286 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 600 | 0.317680 | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.0 | 0/44/0 |
| snapshot refresh + dynamic pixel PE vs C21 | 650 | 0.318570 | -0.000012 [-0.000104, +0.000075] | +0.000121 | -0.000127 | -2.9 | 15/20/9 |
| snapshot refresh + dynamic pixel PE vs C21 | 700 | 0.319244 | -0.000096 [-0.000434, +0.000233] | +0.000185 | -0.000495 | -7.7 | 18/13/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 750 | 0.319632 | -0.000764 [-0.001927, +0.000190] | +0.000323 | -0.001887 | -19.8 | 19/11/14 |
| snapshot refresh + dynamic pixel PE vs C21 | 800 | 0.320526 | -0.001309 [-0.003958, +0.000497] | -0.000013 | -0.002501 | -24.8 | 20/13/11 |
| snapshot refresh + dynamic pixel PE vs C21 | 850 | 0.321237 | -0.001342 [-0.003919, +0.000501] | +0.000981 | -0.003418 | -33.3 | 24/10/10 |
| snapshot refresh + dynamic pixel PE vs C21 | 900 | 0.322132 | -0.001140 [-0.002480, +0.000104] | +0.001300 | -0.003401 | -35.9 | 20/11/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 950 | 0.322951 | -0.000601 [-0.001870, +0.000536] | +0.001806 | -0.003018 | -38.0 | 22/10/12 |
| snapshot refresh + dynamic pixel PE vs C21 | 1000 | 0.323289 | -0.000572 [-0.002523, +0.001268] | +0.003044 | -0.003990 | -53.5 | 23/10/11 |
| snapshot refresh + dynamic pixel PE vs C21 | 1050 | 0.323980 | -0.001229 [-0.003430, +0.000820] | +0.001864 | -0.005304 | -64.7 | 22/9/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 1100 | 0.324296 | -0.002306 [-0.005526, +0.000524] | +0.001217 | -0.006770 | -74.2 | 20/9/15 |
| snapshot refresh + dynamic pixel PE vs C21 | 1150 | 0.324458 | -0.002451 [-0.005884, +0.000583] | +0.001413 | -0.007619 | -84.3 | 23/8/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 1200 | 0.323878 | -0.001919 [-0.005473, +0.001398] | +0.002885 | -0.008275 | -93.6 | 24/7/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 1250 | 0.323439 | -0.002506 [-0.006569, +0.001228] | +0.003000 | -0.009542 | -105.1 | 24/8/12 |
| snapshot refresh + dynamic pixel PE vs C21 | 1300 | 0.324183 | -0.001841 [-0.005460, +0.001603] | +0.004172 | -0.009334 | -110.2 | 24/8/12 |
| snapshot refresh + dynamic pixel PE vs C21 | 1350 | 0.324049 | -0.002005 [-0.005891, +0.001669] | +0.004283 | -0.009776 | -117.5 | 23/8/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 1400 | 0.323885 | -0.002388 [-0.006660, +0.001573] | +0.003781 | -0.010399 | -121.9 | 25/6/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 1450 | 0.324565 | -0.001884 [-0.006598, +0.002502] | +0.005163 | -0.011228 | -138.0 | 26/6/12 |
| snapshot refresh + dynamic pixel PE vs C21 | 1500 | 0.324010 | -0.002428 [-0.007395, +0.002172] | +0.005288 | -0.012775 | -154.0 | 25/6/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 1550 | 0.324017 | -0.002180 [-0.007224, +0.002531] | -0.017435 | -0.012499 | -159.0 | 26/5/13 |
| snapshot refresh + dynamic pixel PE vs C21 | 1600 | 0.323239 | -0.002645 [-0.008044, +0.002390] | -0.017356 | -0.014337 | -172.9 | 23/6/15 |
| snapshot refresh + dynamic pixel PE vs C21 | 1650 | 0.323094 | -0.003211 [-0.008848, +0.002057] | +0.014332 | -0.015264 | -174.8 | 25/5/14 |
| snapshot refresh + dynamic pixel PE vs C21 | 1700 | 0.322225 | -0.002600 [-0.009368, +0.004213] | +0.014142 | -0.016470 | -192.1 | 25/5/14 |
| snapshot refresh + dynamic pixel PE vs C21 | 1750 | 0.320703 | -0.003269 [-0.010736, +0.004135] | +0.004799 | -0.017662 | -212.2 | 24/6/14 |
| snapshot refresh + dynamic pixel PE vs C21 | 1800 | 0.319019 | -0.003791 [-0.010472, +0.002406] | +0.004388 | -0.018073 | -222.0 | 26/4/14 |
| snapshot refresh + dynamic pixel PE vs C21 | 1850 | 0.318303 | -0.003612 [-0.010008, +0.002303] | +0.006983 | -0.018521 | -239.0 | 26/4/14 |

Updated 2026-11-30 19:02 CST from saved per-case validation CSVs; no inference was rerun.
<!-- AUTO_C20_C21_END -->

## C22 launched: add refreshed pixel uncertainty to the C21 snapshot-refresh control

Code-path audit shows that `M4` and `M3-discount` share the same fixed image-level confidence discount and case-gradient accumulation; after a Dynamic-hard refresh, `M4` additionally switches pixel reliability to the `pixel_weight` produced by the Student-snapshot cache builder. C22 therefore changes only `experiment.hierarchical_mode` from `M3-discount` to `M4` versus C21, with the same seed, LR schedule, one-refresh setting, source anchor, sampler, and cache arrays. The intended contrast isolates dynamic pixel PE after refresh while retaining fixed image-level confidence. No GT enters refresh or training.

C22 is prepared in `configs/C22_B4_pe_sqrt_roi_lr_anneal_after500_snapshot_refresh_once_seed44.yaml`, registered in the persistent queue, and launched from its independent source checkpoint on physical GPU1 after C20 stopped at @550. Its supervisor is configured to resume from `latest.pt`. C22's @0 through @600 validation predictions exactly match C21 case-by-case for all five saved metrics; these nodes precede C22's refresh. Its @550 Dice was 0.317286 (249 optimizer steps); @600 Dice was 0.317680. Full coverage was reached at iteration607; C22 has started building its one Student-snapshot version1 cache, with no post-refresh validation yet.

C20 was stopped after @550 under the ineffective-ablation gate, not a collapse gate. Three consecutive matched nodes (@450/@500/@550) all had paired 95% CIs below zero; Precision and Recall were lower at each node, and the reduced anchor did not restore Recall. Dice deltas were small (-0.000533/-0.001455/-0.001331), with volume differences only -1.09/-1.57/-2.84 voxels/case. Preserve `latest.pt` and the best @550 checkpoint (Dice 0.315955), 550 visits, and 226 optimizer steps. GPU1 now runs C22.

C22 matched-trajectory check: @0, @50, @100, and @150 exactly match C21 across all44 validation cases for Dice, IoU, Precision, Recall, and predicted voxels (maximum absolute difference0 for every field). This verifies the independent same-seed initialization and confirms that M4 does not alter the fixed-PE path before cache refresh.

Progress review at 2026-11-30 14:34 CST: C21 has validated @750 (mean Dice0.320397; paired bootstrap Δ vs C18 +0.000778, 95% CI [-0.000148,+0.001955]) and resumed training at @760. Its point estimate remains slightly positive, but the interval includes zero, so the refresh benefit is not yet stable. C22's version1 Student-snapshot cache is actively building on GPU1; 50/101 case arrays are present, while the trainer is at the post-coverage refresh stage. There is not yet a post-refresh C22 validation. Both trainers and their supervisors remain alive; GPU0/1 utilization was 97%/89% with 10046/10500 MiB allocated.

At 14:36 CST, C21 had reached @770; C22's refresh cache had 59/101 case arrays. Both jobs remained active. The C22 cache build is progressing, though slower than C21's earlier refresh; no post-refresh comparison is available yet.

At 14:39 CST, C21 had advanced to @790 and C22's cache to 68/101 cases. Both training processes and their supervisors remained alive. The C22 refresh is still in progress; do not interpret its unchanged @600 validation as post-refresh evidence.

C21 @800 update: mean Dice is 0.321835 (mIoU0.243259, Precision0.359511, Recall0.401843), with 370 optimizer steps. Against C18, paired ΔDice is +0.000889, but the 100,000-resample 95% CI is [−0.000174,+0.002474]; 12 cases improved, 13 tied, and 19 declined. Precision changed +0.000147, Recall +0.001647, and predicted volume +14.27 voxels/case. The @700, @750 and @800 intervals include zero, so the modest positive point estimate is not a stable demonstrated benefit. There is no sustained quality collapse signal at this node.

At 14:41 CST, C21 completed @800 and continued under its supervisor; C22's Student-snapshot cache had 73/101 case arrays and remained in refresh construction. C22 has not yet produced a post-refresh validation.

At 14:45 CST, C21 had resumed through @820 and C22's cache reached 80/101 cases. Both supervisors and training processes remained live, with GPU utilization sampled at 93% and 67%; C22 has no post-refresh validation yet.

At 14:47 CST, C21 had reached @830 and C22's version1 cache had 87/101 cases. Both runs remain active; C21's next paired assessment is @850 and C22 still awaits completion of its one-time refresh cache.

C21 @850 update: Dice0.322579, mIoU0.243671, Precision0.358319, Recall0.403761, and 394 optimizer steps. Paired vs C18, ΔDice is +0.000839 with 95% CI [+0.000053,+0.001851]; 13 cases improved, 12 tied, 19 declined. Precision changed −0.000700, Recall +0.002133, and predicted volume +18.80 voxels/case. The bootstrap interval is positive at this node after crossing zero at @700–@800; the effect remains small and inconsistent across nodes, so continue before judging stability.

At 14:51 CST, C22's cache had reached 96/101 cases; cache build and C21 training remained live. C22 has not yet completed the refresh or produced a post-refresh validation.

C22 refresh completion: its version1 cache now contains 101/101 case arrays, and the run log confirms `Dynamic-hard cache refresh complete cycle=1 iteration=608` with `teacher_type=student_snapshot`. Training resumed and reached @610; this confirms the M4 pixel-PE refresh stage is active. There is no post-refresh validation yet; the first scheduled comparison is @650. At 14:53 CST both GPUs were at 94% utilization with about 10 GB memory allocated per GPU. C21 had advanced to @860.

At 14:57 CST, both runs continued: C21 @880 and refreshed C22 @630. C22's first post-refresh paired validation is scheduled at @650; both GPUs remained heavily utilized (94%/90%).

C22's first post-refresh node @650 is now available: mean Dice0.318570 (mIoU0.241061, Precision0.361180, Recall0.395324; 298 optimizer steps). Against matched C21 @650, paired ΔDice is −0.000012 (95% CI [−0.000104,+0.000075]); 15 cases improved, 20 tied, 9 declined. Precision changed +0.000121, Recall −0.000127, and predicted volume −2.89 voxels/case. Dynamic pixel-PE refresh therefore has no measurable quality effect at this early node; continue to later nodes before deciding whether to retain it.

C21 @900: mean Dice0.323272 (mIoU0.244230, Precision0.357443, Recall0.405338; 418 optimizer steps). Against C18, paired ΔDice is +0.000744 (95% CI [+0.000124,+0.001464]); 14 cases improved, 12 tied, 18 declined. Precision changed −0.000612, Recall +0.002128, and predicted volume +19.25 voxels/case. This is the second consecutive positive-interval node (@850/@900), following three intervals crossing zero (@700–@800); evidence for refresh benefit has strengthened slightly but remains small and exploratory.

C22 @700 update: mean Dice0.319244 (mIoU0.241547, Precision0.360249, Recall0.396903; 322 optimizer steps). Paired vs C21 @700, ΔDice −0.000096 (95% CI [−0.000434,+0.000233]); 18 cases improved, 13 tied, 13 declined. Precision changed +0.000185, Recall −0.000495, and predicted volume −7.66 voxels/case. Along with the near-zero @650 difference, the refreshed pixel PE has not yet improved Dice at the first two post-refresh nodes.

C21 @950 update: mean Dice0.323551 (mIoU0.244360, Precision0.355993, Recall0.406555; 442 optimizer steps). Paired vs C18, ΔDice +0.000151 with 95% CI [−0.000534,+0.000903]; 12 cases improved, 11 tied, 21 declined. Precision changed −0.001377, Recall +0.001507, and predicted volume +19.39 voxels/case. The interval again crosses zero, so the positive @850/@900 intervals do not yet support a stable refresh benefit.

C22 @750 update: mean Dice0.319632 (mIoU0.241866, Precision0.359982, Recall0.397694; 345 optimizer steps). Paired vs C21 @750, ΔDice −0.000764 (95% CI [−0.001927,+0.000190]); 19 cases improved, 11 tied, 14 declined. Precision changed +0.000323, Recall −0.001887, and predicted volume −19.77 voxels/case. After near-zero @650 and @700 comparisons, the @750 point estimate is lower with a CI still crossing zero; dynamic pixel PE has not shown a reliable gain and may slightly suppress recall.

C21 @1000 update: mean Dice0.323861 (mIoU0.244533, Precision0.354332, Recall0.408455; 466 optimizer steps). Paired vs C18, ΔDice +0.000547 (95% CI [−0.000425,+0.001628]); 12 cases improved, 12 tied, 20 declined. Precision changed −0.000973, Recall +0.002363, and predicted volume +26.00 voxels/case. The interval crosses zero again; the small point improvement is not consistent enough to call stable.

Progress at 15:27 CST: C21 continued to @1040 and C22 to @780 after its refresh. Both processes and supervisors remain active; the next paired checkpoints are C22 @800 and C21 @1050.

C21 @1050 update: mean Dice0.325209 (mIoU0.245545, Precision0.353781, Recall0.411824; 491 optimizer steps), the highest C21 node so far. Paired vs C18, ΔDice +0.001144 with 95% CI [+0.000097,+0.002321]; 14 cases improved, 11 tied, 19 declined. Precision changed −0.000476, Recall +0.003244, and predicted volume +30.34 voxels/case. The node-level evidence is positive but small and still based on the repeatedly reused exploratory cohort; continue the run and monitor volume/precision.

C21 @1100 update: mean Dice0.326602 (mIoU0.246506, Precision0.353723, Recall0.414418; 515 optimizer steps), a new best. Paired vs C18, ΔDice +0.002390 (95% CI [+0.000370,+0.005003]); 15 cases improved, 10 tied, 19 declined. Precision changed +0.000459, Recall +0.004583, and predicted volume +37.95 voxels/case. This strengthens the one-refresh signal at @1100, though the cohort is exploratory and the gain remains below CSS's historical 0.3457 best; continue later nodes while monitoring volume.

C22 @800 update: mean Dice0.320526 (mIoU0.242434, Precision0.359498, Recall0.399342; 370 optimizer steps). Paired vs C21 @800, ΔDice −0.001309 (95% CI [−0.003958,+0.000497]); 20 cases improved, 13 tied, 11 declined. Precision changed −0.000013, Recall −0.002501, and predicted volume −24.82 voxels/case. The point difference is now more negative but remains statistically inconclusive; across @650–@800, dynamic pixel PE has not shown a gain and the recall trend is lower.

Progress at 15:35 CST: C21 reached @1080, C22 reached @820, and both GPU jobs remained active under their supervisors. The next validations are C21 @1100 and C22 @850; the current evidence still favors continuing the matched comparison, not stopping either arm.
