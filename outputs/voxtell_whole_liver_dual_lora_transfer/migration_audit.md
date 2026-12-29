# Whole Liver migration audit

Historical source inspected: commit `602f2a37908df57f294d883cefe31cd08ddabece`,
`scripts/voxtell_dual/train_group.py`, `src/cue_sfda/engine/local_dice_training.py`,
`src/cue_sfda/modeling/lora.py`, and `configs/voxtell_dual/dwi_dual_lora.yaml`.

| Component | Historical DWI_P_Split | Whole Liver job |
|---|---|---|
| Model | Raw VoxTell, rank-8 LoRA plus separately initialized Recovery LoRA | Same construction; each LAB_DIR verifies the pinned raw VoxTell SHA-256 |
| High/Low routing | Label-free reliability route, Train101 High59/Low42 | Same route builder, regenerated per LAB_DIR from raw Whole Liver predictions |
| Branch update | High uses base; Low uses base and Recovery; paired branch trains Recovery | Same DWI_P_Split branch routing and pair loss |
| Text | Four HCC prompts | Three fixed prompts: `liver`, `whole liver`, `complete liver` |
| Pseudo labels | Raw multi-prompt and multi-view reliability masks; no Train GT | Same label-free builder on Whole Liver prompts; Validation44 GT is only read for evaluation |
| Optimizer/checkpoints | AdamW, clipped gradients, EMA, resumable latest and strict-improvement best | Same trainer and selection rule; validation every 10 iterations and scheduler EarlyStop; canonical best/latest at top-level LAB_DIR |
| Task-specific change | HCC labels/prompts | Explicit `task=liver`, `DWI/liver`, label value 1; fixed cohort/GT preflight |

The old Whole Liver adaptation entry was single-LoRA and did not implement this core.
The job dispatcher now invokes the historical dual-LoRA trainer for B0. B1 adds a
continuous per-voxel Prompt disagreement weight to high and low pseudo-label losses.
B2 independently rebalances reliable foreground/background pseudo-label losses
from detached student/teacher agreement and downweights uncertain voxels. B3
combines both reliability weights, applying Prompt consensus inside the dynamic
foreground/background losses as well as the baseline high and low losses. B4
adds a parameter-free spatial reliability weight from the ten frozen image views
and local neighborhood support; it lowers supervision for unstable boundaries
and isolated pseudo-foreground candidates.
Each execution phase records its status and artifacts below LAB_DIR.
The nested trainer, injected EarlyStop callback, and independent best reload
share this one checkpoint pair. Latest is committed before replacing best;
retry may rebuild a failed best write from latest's committed best state.
Only registered checkpoint temporaries are eligible for top-level cleanup,
after acquiring the exclusive trainer lock; scheduler-owned files are not walked.
The scheduler-facing validation.json contains only finite aggregate numbers.
Split metadata, local artifact paths, and undefined distance metrics remain in
validation_details.json and analysis.json, with all 44 per-case rows retained.

The historical run-specific resolved config, checkpoint, and train/evaluate logs
were not present in the supplied project evidence, so exact runtime-only overrides
cannot be certified from this checkout. The checked-in historical config and code
are the migration reference; this job records its resolved config and identities.
