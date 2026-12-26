# 假设检验：低置信监督启用时间

## 预设假设

假设 `H_LD_LOW_BRANCH_TIMING`：从第 1 次病例迭代启用低置信分支会改变模型的扩张轨迹，并可能限制联合训练后期的 FP 崩溃；延后到第 211 次会改变最佳点及 Precision/Recall 平衡。

## 观察与判断

低分支参与证据明确：Joint 有 867 个低区有效 patch 和 230 个非零低分支梯度 patch；Staged 在 step211 之后有 391 个有效 patch和 100 个非零梯度 patch。Joint 最佳 Dice 0.353437@240，Staged 0.354369@300。Staged Recall 高 0.068776、Precision 低 0.037003、FP 多 56,596；逐例 Dice 的 Staged/Joint 配对高/平/低分别为 14/9/21。Joint 在 step300 触发扩张崩溃；Staged 在 step330 也触发同一动态规则。

**结论：inconclusive（方向性证据存在，不能推断稳定总体优胜）。** 延后低分支与更高召回、更多 FP 一致；提前组仍在 step240 达到几乎相同的峰值，随后快速扩张。最佳 Dice 差只有 0.000933，且固定单 seed 和单一划分限制了泛化结论。没有违反任务增加种子或补充调参。

证据：`experiments/ld-joint-1--5d89ab8bfc9db202/attempt-001/analysis_review.json`、`experiments/ld-staged-211--02e09a6e4210ddff/attempt-001/analysis_review.json`、两组 `validation.json`、`reports/ablation_report.md`。
