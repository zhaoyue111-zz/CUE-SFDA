# Liver Cancer 双层级 Dice SFDA 研究报告

## 摘要与结论

本轮以固定 Train101 内部划分 fit81/validation20 完成 U1–U6 离线邻域比较、Stage1 E_ref/E0–E3、Stage2 S0–S4/S_ref 及一次锁定后的 Test44 推理。P0 图像质量引导确实进入了病例采样。离线 Local Dice 以 fit81 的平衡可靠性指标选出 U6（前景 1³、背景 5³），但相同 Uniform 条件下 E1 没有稳定优于 PE 控制 E0。Image-level 引导在 E2 相对 E0 的验证与测试 Dice 均为正；E3 相对 E1 也为正，但 E3 未超过 E2。N1 在 E3 后带来小幅整体收益，增加 Low 组采样至 50% 的 Test44 差异很小，且验证结果低于 75:25 配置。

本轮最高主提示 Test44 Dice 为 S2 的 `0.35045`，但按内部 validation 选择的 Stage2 最终候选是 S1（validation Dice `0.46794`，Test Dice `0.35008`）。这两个结果均未超过历史 Test Dice `0.3774`。最佳 checkpoint 在 fit81 上的病例均值 Dice 约为 `0.351–0.355`（E2/E3/S1），也低于历史 Train Dice `0.4091`；但该数值是在本轮 81 例 fit 子集上计算，与历史训练集范围不同，不能当作严格同口径对比。没有根据 Test44 调整模型、参数或选择提示。单 split、单 seed 结果支持进一步检验病例级引导和 N1，但不足以证明双层级机制具有稳定、可泛化的协同收益。

## 实验协议

- 数据：仅 Liver Cancer；固定 Train101/Test44。Train101 按 P0 quality 和 seed 42 分层，fit81、validation20（12 High/8 Low）。Test44 不参与训练、验证或参数选择。
- P0 case quality：`Qcase = 0.2*C_II + 0.8*C_PP`，Global Pairwise Foreground Soft Dice，epsilon `1e-6`；原始标准提示预测为空的病例排在最低质量。全 Train101 冻结分组 High59/Low42，fit81 中 47 High/34 Low。
- 融合权重固定 Image `0.2`、Prompt `0.8`、Cross `0`。Local Dice 前景/背景按标准提示预测类别编码；选择 U6 为 `1³/5³`，其余基本 Otsu 和 Patch Gate 逻辑保持原机制。
- Stage1 使用 fit81 训练，validation20 仅用于评估、early stopping 和最佳 checkpoint 选择；每 30 iterations 验证，patience 5。Stage2 从对应 Stage1 best 起步，保留训练前固定区域和 N1 directional supervision。采样 partner 仍均匀来自 fit81。
- Validation 使用了目标域标签进行模型选择，因此这不是完全无标签的 checkpoint 选择协议。Test44 在所有配置、checkpoint 和主提示锁定后只评估一次。
- Dice 为逐例二值 foreground Dice 的 Test44 算术平均；表中的 mIoU 是逐例 foreground/background 两类 IoU 的均值再对病例取平均。HD95/ASD 若预测和 GT 恰有一方为空记为 `+∞`；同时报告有限距离病例均值和有效病例数。空预测数单列。表格中的平均预测体积为病例平均 mm³。
- Stage1 的 `regional_gt_summary.csv` 是在模型选择完成后，对五个 best checkpoint 在 fit81 上逐例推理得到的真实 R/UF/UB/U 区域混淆统计（每个区域 × 指标均覆盖81例）。GT 仅用于该后验描述性审计；该审计不参与训练、checkpoint 选择或 Test44 分析。Stage2 区域统计保留其逐评估节点记录。

## Test44 主提示结果

| 模型 | Dice | 两类 mIoU | Precision | Recall | HD95 有限均值 (n/44) | ASD 有限均值 (n/44) | 预测体积 mm³ | 空预测 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot | 0.28343 | 0.60747 | 0.36919 | 0.33642 | 52.98 (31) | 29.38 (31) | 33,227 | 13 |
| E_ref | 0.34064 | 0.62988 | 0.36334 | 0.47840 | 66.85 (40) | 41.62 (40) | 59,374 | 4 |
| E0 | 0.34122 | 0.63040 | 0.36519 | 0.47452 | 66.20 (40) | 41.46 (40) | 58,035 | 4 |
| E1 | 0.34146 | 0.63071 | 0.36105 | 0.47992 | 65.98 (40) | 41.48 (40) | 60,073 | 4 |
| E2 | 0.34820 | 0.63340 | 0.34797 | 0.47638 | 63.54 (38) | 38.55 (38) | 56,253 | 6 |
| E3 | 0.34587 | 0.63174 | 0.35195 | 0.46715 | 59.92 (37) | 36.60 (37) | 54,344 | 7 |
| S0 (E3 reliable-only) | 0.34587 | 0.63174 | 0.35195 | 0.46715 | 59.92 (37) | 36.60 (37) | 54,344 | 7 |
| S1 (E3→N1, H75/L25) | 0.35008 | 0.63439 | 0.36791 | 0.48818 | 62.00 (39) | 38.04 (39) | 59,230 | 5 |
| S2 (E3→N1, H50/L50) | **0.35045** | **0.63480** | **0.36865** | 0.48592 | 61.94 (39) | 37.96 (39) | 58,802 | 5 |
| S3 (E1→N1, uniform) | 0.34146 | 0.63071 | 0.36105 | 0.47992 | 65.98 (40) | 41.48 (40) | 60,073 | 4 |
| S4 (E0→N1, uniform) | 0.32278 | 0.62153 | 0.30815 | 0.55553 | 117.64 (44) | 62.65 (44) | 130,693 | 0 |
| S_ref (E_ref→N1, uniform) | 0.32715 | 0.62439 | 0.31674 | 0.53519 | 110.84 (44) | 60.71 (44) | 96,425 | 0 |

`+∞` all-case HD95/ASD means are present for models with empty predictions against positive GT; finite-only means above must be read with the valid count. Full per-case metrics and counts are in `final_test/per_case_test44.csv` and `final_test/summary_test44.csv`.

## Training and internal validation

| Experiment | Best global iteration | Best validation Dice | Stop iteration | Successful optimizer updates in this stage | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| E_ref | 180 | 0.451840 | 330 | 278 | 3,628 |
| E0 | 180 | 0.446878 | 330 | 281 | 3,708 |
| E1 | 180 | 0.440679 | 330 | 282 | 3,644 |
| E2 | 150 | 0.459894 | 300 | 270 | 3,470 |
| E3 | 150 | 0.460947 | 300 | 270 | 3,463 |
| S0 | 150 (Stage1 start) | 0.460836 | 300 | 137 | 1,211 |
| S1 | 180 | **0.467937** | 330 | 163 | 1,313 |
| S2 | 180 | 0.461630 | 330 | 145 | 1,298 |
| S3 | 180 (Stage2 start) | 0.440554 | 330 | 131 | 1,091 |
| S4 | 300 | 0.453921 | 450 | 232 | 1,880 |
| S_ref | 270 | 0.454751 | 420 | 200 | 1,704 |

Iteration-0 evaluations were retained. Stage2 bests are allowed to remain at the starting Stage1 checkpoint. Stage2 update counts above are relative to each Stage2 run, counted from its `optimizer_step_executed` rows; `training_summary.json` also stores the inherited cumulative checkpoint counter. Several runs deteriorated after their best point; curves and best-checkpoint selection are preserved rather than reporting only the endpoint.

按 `../../task_old.md` 允许的可选分支，另补做了 E2-best→N1、High75/Low25 的 S5（`S5_E2_N1_H75`）。它在 global iteration 150 起点评估为 `.459694`，在 180–300 的后续评估未超过起点，最终按 patience 5 在 iteration 300 early-stop；best 仍为 iteration 150，较 E2 Stage1 validation Dice `.459894` 低 `.000200`。本 Stage2 运行有 137 次成功 optimizer updates（High 112/112，Low 25/38 次访问）和 370 个有效 patches；checkpoint 中累计 optimizer 计数为 270。运行 1,110 秒，无 AMP overflow skip。S5 的 Train101 内部曲线、区域统计和指标已并入 `stage2_comparison.csv`、Fig.4–6；其参数与模型未加入已锁定 Test44，因此不报告 S5 的 Test 指标，也没有复测 Test44。

## 对 1.md 中 14 个问题的回答

1. **Class-aware Local Dice 是否比 PE 更适合筛选可靠体素？** 离线 U6 在 fit81 的预先固定平衡分数上排名第一，可靠前景 accuracy `0.62952`、TP retention `0.73326`、FP→UF `0.32473`、FN→UB `0.21578`。但候选区分上它没有全面胜出：全 Train101 的 H_classaware 与 PE FN candidate micro precision 分别 `0.5523/0.5537`，FP 分别 `0.9089/0.9040`。E1 对 E0 的 Test44 Dice 仅 `+0.00024`，validation 反而 `−0.00620`。因此离线可靠区域折衷略有依据，但没有证明 Local Dice 单独提升最终分割。
2. **不同前景/背景邻域是否有效？** fit81 平衡分数选择出 `1³/5³`；U6 分数 `0.47582`，高于 `3³/7³` U5 的 `0.46428`、`1³/1³` U1 的 `0.45330` 和同大小 `3³/5³` U4 的 `0.45113`。这说明对本轮离线错误区域/保留目标，前景与背景分开取邻域更平衡；它仍是 fit81 的离线结论，不能直接推成测试分割收益。
3. **Image-level 引导是否真正参与训练？** 是。E2/E3 实际从 High/Low 组抽病例；E3 的训练访问数为 High232、Low68，实际成功更新数 High232、Low38；E2 为 232/68 次访问和 231/39 次更新。每次采样仍在对应组内均匀抽取，Low 并未丢弃。Stage2 S1 访问 135/45、成功更新 134/29；S2 访问 91/89、更新 91/54。
4. **E1 相比 E0 是否有效？** 没有明确证据。validation `−0.00620`，Test44 `+0.00024`，且病例差异方向接近均分；局部指标作为单独因素未显示稳健收益。
5. **E2 相比 E0 是否有效？** 本次结果支持有正向信号：validation `+0.01302`，Test44 `+0.00697`。E2 低于 E0 的病例 9 例，高于的 19 例（绝对差不超过 `1e-6` 的 16 例视作近似持平）。单次 split/seed 仍不足以证明泛化。
6. **E3 相比 E1、E2 是否有额外收益？** 相比 E1，E3 validation `+0.02027`、Test44 `+0.00440`；相比 E2，E3 validation `+0.00105` 但 Test44 `−0.00233`。所以 Image routing 与 Local 的组合比 Local+Uniform 更好，但没有在测试上超过 PE+Quality routing。
7. **两个层级是否互补？** Validation factorial interaction `E3−E1−E2+E0=+0.00725`，Test44 interaction `−0.00257`。一个 split 的交互方向不稳定；当前不能断言有可复现互补收益。
8. **Stage2 低置信纠错仍有效吗？** 在 E3 路径中，S1/S2 相对同一 E3 起点的 Test44 Dice 分别 `+0.00421/+0.00459`，S1 validation `+0.00710`；S0 reliable-only 的 best 保留起点。该收益依赖起始分支：S3 N1 未超过 E1 起点，S4/S_ref 出现明显前景膨胀、Precision 降至 `0.308/0.317`，所以 N1 不是普遍有效。
9. **增加 Low 病例采样是否有帮助？** S2 相比 S1 的 Test44 Dice 仅 `+0.00038`，validation 低 `0.00631`；S2 High/Low 访问约 91/89，但 Low 组只有 54 次成功更新。此处没有足够证据支持把 Low 提至 50%。
10. **是否缓解前景扩张和 Precision 退化？** S1/S2 Precision `0.368/0.369` 接近 Zero-shot `0.369`，Recall 明显更高（约 `0.486`）；但 E2/E3 Precision 降至 `0.348/0.352`，并且 S4/S_ref 发生严重膨胀，平均预测体积达到 `130,693/96,425 mm³`。Quality-guided E3→N1 路径改善部分精确率/召回折衷，但全方法没有稳定解决扩张问题。
11. **哪些病例受益或退化？** 以主提示 Test44 的逐病例差值作描述性比较：E2−E0 有 19 例提升、9 例下降、16 例近似持平；E3−E1 有 18/11/15；S1−E3 有 15/14/15。E3−E1 最大收益病例 `0002452267.nii.gz`（`+0.162`），最大下降 `0017078538.nii.gz`（`−0.091`）；S1 相对 E3 的最大收益为 `0017078538.nii.gz`（`+0.096`），最大下降为 `0002452267.nii.gz`（`−0.112`）。这些逐例 Test 结果仅作最终描述，不用于选模；High/Low 分层只在冻结的 Train101 路由中评估。Fig.7 展示低/中/高基线 Dice 和 Zero-shot 空预测的同切片案例。
12. **相同协议基线提升多少？** Zero-shot `0.28343`；E_ref `0.34064`；按 validation 选择的 S1 `0.35008`，比 E_ref 高 `0.00943`；观察到的最高 Test44 是 S2 `0.35045`，比 E_ref 高 `0.00981`。两者均低于要求的 `0.38`。
13. **与历史 `0.3774` 相比如何？** S1/S2 分别低 `0.02733/0.02695`。本轮 best checkpoint 的 fit81 Dice 约 `.351–.355`，低于历史 Train Dice `.4091`，但数据范围不同。历史模型采用不同训练集及 checkpoint 选择；本轮把 20 例 Train101 用作带标签 validation、剩余 81 例用于训练，并 early-stop，再在原 Test44 做一次最终测试。因此两者不构成完全同协议比较。Test44 只有这轮锁定评估使用，没有据此调参。
14. **是否足以支持双层级方法？** 足以说明 image-quality routing 是可执行因素，并在 E2/E3 及部分 Stage2 路径显示正向信号；不足以证明两种指标各自稳定有效或具有普遍协同。Local 单因素几乎无测试收益，interaction 在 validation 与 Test44 方向相反；最优主提示 Test Dice 仍未达到 `0.38`，应将结论限定为探索性。

## 训练量、资源与产物

- 正式 Stage1/Stage2 的训练进程累计运行时间约 `27,520 秒 / 7.64 GPU-hours`（包含可选 S5，各任务 runtime 之和；队列并行，因此不是墙钟时间）。两张 NVIDIA GeForce RTX 2080 Ti、每卡约 11 GiB；核心 Stage2 记录的峰值显存约 6.98 GB。Test44 使用 GPU0 单进程完成 30 个组合、1,320 个病例/提示预测。最终输出约 5.0 GB，分析结果约 171 MB。
- 每个正式 run 目录均包含 `resolved_config.yaml`、`metrics_summary.csv` 中的两类 `mean_miou_two_class`、病例级 `miou_two_class`、区域统计、采样/候选/运行时间摘要以及 best/latest checkpoint。Stage1 候选摘要明确标为 fit81 离线 P0 候选审计，避免误解为 Stage1 实际执行了 N1 候选训练；S0 的候选项标记为未生成。
- 最终按 validation 选择的模型：`outputs/hierarchical_dice_self_training/S1_E3_N1_H75/checkpoints/best.pt`，validation Dice `0.467937`。最高 Test44 观察值对应 S2 checkpoint：`outputs/hierarchical_dice_self_training/S2_E3_N1_H50/checkpoints/best.pt`，但 Test 不用于选模，不能因此替代 S1 的预先选择。
- 队列所有任务状态均为 `completed` 或 `early_stopped`；`final_test44` 已完成。关键输出：`stage1_comparison.csv`、`stage2_comparison.csv`、`final_comparison.csv`、`factorial_ablation.csv`、`test_factorial_ablation.csv`、`interaction_effect.csv`、`per_case_improvement.csv`、`neighborhood_ablation.csv`、`region_quality_summary.csv`、`candidate_quality_summary.csv`、`sampling_comparison.csv`、`stage2_prompt_comparison.csv`。
- Fig.1–8 位于 `figures/`，统计图同时提供 PNG 与 SVG。Test44 每模型/提示预测 NIfTI 位于 `final_test/<task>/<prompt>/predictions/`。Train101 代表性不确定性 NIfTI（PE、Local、P0、R/UF/UB、FN/FP candidates）保存于 `representative_nifti/0032257210/`，8 个文件均核对了原始 MRI 的 shape 与 affine。

## 复现与检查

从仓库根目录查看队列/结果：

```bash
cat analysis/hierarchical_dice_self_training/experiment_queue.json
python scripts/hierarchical_dice_self_training/build_analysis.py
python scripts/hierarchical_dice_self_training/finalize_test44.py
```

新建干净副本并确认没有同名队列后，`python scripts/hierarchical_dice_self_training/create_queue.py` 会生成队列，`bash scripts/hierarchical_dice_self_training/start_scheduler.sh` 启动双 GPU 持久化调度。当前已完成的队列会自动跳过；不要删除最终 `test_lock.json` 或重新发起 Test44。Codex 使用额度恢复需要用户重新进入会话；此项目没有伪造 CLI 的自动额度恢复 API。训练队列本身已完成，与 Codex 会话无关。
