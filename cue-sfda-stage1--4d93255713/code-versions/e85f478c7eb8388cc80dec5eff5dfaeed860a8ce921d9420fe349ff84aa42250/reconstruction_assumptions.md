# Reconstructed C2 assumptions

The first 19 lines of `task.md` define the active P3a-300 → reconstructed C2/B0 → B1 anchor replay experiment. The later appended K/R matrix describes an older, incompatible study. The current launchers follow the former.

- P3a starts from the original VoxTell checkpoint, uses the existing P3a Otsu/EMA loss and uniform Train101 sampling, and stops at fixed iteration 300. Test44 is the validation set. Its `best.pt` and `latest.pt` are separate restorable files.
- C2 uses the N1 R0/U0, two-of-three alternative-prompt FN/FP vote, evidence/Otsu, directional BCE, High59/Low42, 0.75 high-case sampling probability, and low-loss weight 1.0. These are the available N1 values where the exact historical C2 setting is unavailable.
- The C2 training target and student prediction are the mean probability over `[liver cancer, liver tumor, HCC, hepatocellular carcinoma]`. Image quality is pairwise consistency across ten augmented views under the standard prompt. Text quality is pairwise consistency across the four fixed prompts. Case quality is `0.8 * image + 0.2 * text`; empty standard-prompt predictions are low quality.
- B0 and B1 start from the same P3a-300 state and sampling generator. B1 uses one fixed nonempty high-quality Train101 anchor patch per available case, cached from B0's best Test44 checkpoint. The cache holds half-precision four-prompt mean probabilities. The anchor loss is BCE plus soft Dice, applied only to low-quality updates.
- “Near 0.3774” means B0 best Test44 Dice at least 0.37 before B1 starts. The short B1 screen compares the best Test44 node through global iteration 480 against B0 through the same node. A precision drop above 0.02 rejects an arm unless recall gains at least 0.01. These screening thresholds were not recoverable from historical C2 and are fixed before B1.
- B0 and the selected B1 finish at global iteration 600, with Test44 validation every 30 steps. The first 120 C2 steps end at global iteration 420 and must pass `audit_reconstructed_c2_120.py` before continuation.
- Test44 checkpoint selection uses the standard `liver cancer` prediction, matching the historical Dice target. The training targets, image/prompt quality and anchor probabilities use all four prompts.

No new training or evaluation was executed while preparing these scripts. Results, checkpoint selection, and the final comparison with 0.38306 will exist only after the scheduler runs the scripts.
