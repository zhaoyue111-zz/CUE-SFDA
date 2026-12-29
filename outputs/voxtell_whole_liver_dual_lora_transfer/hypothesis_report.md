# Hypothesis evidence review

## H_B0_transfer_baseline
The migrated baseline reached best Validation44 Dice 0.73335291 at step 30 from the fixed raw VoxTell initialization (step 0 Dice 0.73276727). Its paired bootstrap interval against initialization was [-0.00368597, 0.00480019]. The observed increase is small and the interval crosses zero; evidence does not establish a stable benefit over initialization.

## H_B1_prompt_reliability
B1 versus B0 has a paired mean Dice change of +0.00001537; 20 cases improve, 23 decline, and one ties. The 95% interval crosses zero. The Prompt mean weight was about 0.9994, so the implemented weighting changed overall supervision only slightly. Stable gain is not supported.

## H_B2_dynamic_foreground_background
B2 versus B0 has mean paired change -0.00024282 and 95% CI [-0.00141569, 0.00088456]. Precision and mean predicted/GT volume ratio improved, while recall decreased. High21 mean change was +0.00074368 and Low23 was -0.00114353. This is a precision/recall tradeoff, not a stable overall Dice gain.

## H_B3_prompt_dynamic_complementarity
B3 versus B0 has mean paired change -0.00022381 and 95% CI [-0.00136044, 0.00086677]. High21 increased by +0.00071560 and Low23 decreased by -0.00108152. The combination did not show stable complementary benefit.

## H_B4_spatial_consistency
B4 versus B3 has mean paired change -0.00013053 and 95% CI [-0.00154326, 0.00126540]. High21 increased by +0.00079333 and Low23 decreased by -0.00097406. Mean spatial reliability weight was 0.96673 and 2.64% of counted valid voxels had weight below 0.5. The volume ratio decreased from 1.03853 to 1.01892, precision increased, and recall decreased. Stable overall Dice benefit is not supported.

All five best checkpoints were independently replayed on all 44 Validation44 cases. Each analysis is limited to this predefined development split; no independent test data were used.
