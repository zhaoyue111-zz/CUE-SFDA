# Foreground Recovery 修复审核报告

## 结论

已完成 M0、M1a、M1b、M2、M3、M4、M5 的真实训练病例 smoke。每个方法至少完成一个有效优化步，均有有限 loss、有限且非零梯度和有效 Patch；没有启动 1000 次完整实验。

M0 的缓存对全部 101 个训练病例逐例核对：可靠掩码与原 P3a PE 完全相同，candidate/selected 均为空，结果见 [m0_equivalence.json](m0_equivalence.json)。代码路径沿用 P3a 目标、patch 门控和 balanced BCE/Dice。概率 BCE 的前向数值保持原值，logit 梯度在饱和区保持稳定。

## 真实数据 Smoke 结果

| 方法 | 覆盖病例情形 | 有效 Patch | loss | 峰值 GPU 已分配 | 进程峰值 RSS | 新监督体素 | 结果 |
|---|---|---:|---:|---:|---:|---:|---|
| M0 | 普通病例 | 6 | 5.5642 | 6.51 GiB | 16.09 GiB | 0 | 成功 |
| M1a | 原始预测为空、有恢复前景 | 6 | 7.9078 | 6.51 GiB | 19.51 GiB | 9,152 | 成功 |
| M1b | 多视图候选 | 6 | 7.3639 | 6.51 GiB | 19.51 GiB | 25,292 | 成功 |
| M2 | 缺失 RF 回退病例 + 有效参考训练病例 | 6 | 7.2225 | 6.51 GiB | 19.55 GiB | 16,633 | 成功 |
| M3 | 有效空间参考病例 | 6 | 6.6379 | 6.51 GiB | 19.55 GiB | 897 | 成功 |
| M4 | 跨 Prompt 恢复 | 6 | 3.7152 | 6.55 GiB | 19.55 GiB | 11,415 | 成功，恢复前景有梯度 |
| M5 | 正向概率下界候选 | 6 | 1.9383 | 6.55 GiB | 19.67 GiB | 1,533 | 成功 |

`training_attempts` 中的额外尝试是 GradScaler 按现有策略处理非有限梯度的跳步；未改变训练配置。各方法最终均执行了有效 optimizer step。逐次记录和机器可读结果在 [final.log](../final.log) 与 [smoke_results.json](smoke_results.json)。

## M2/M3 特征审计

两方法使用同一共享缓存目录及冻结源模型、禁用 LoRA。仅对候选及局部种子坐标从 D5 特征网格抽取向量，没有生成整个 192³ 高维稠密 FP32 张量。Smoke 实测 D5 为 32 通道、192×192×192 网格；坐标映射为 ROI voxel center → padded tile coordinate → `grid_sample` 的 `align_corners=False` 归一化坐标。M2、M3 对共同病例的缓存坐标与特征向量数一致（25,950）。D5 特征提取阶段单例峰值 GPU 已分配约 5.03 GiB、峰值预留约 6.81 GiB；进程峰值 RSS 约 19.55 GiB。字段详见结果 JSON 的 `d5_feature_audit`。

M2 缺少 RF 参考的病例保守不恢复；有效病例上的 M2/M3 分别恢复 16,633/897 个体素。稀疏图传播的单元测试覆盖孔洞/凹形区域、多个连通域、边界、孤立点、缺失种子、相邻切片邻接和无效特征端点。

## M4/M5 核验

M4 smoke 实际选中 `liver cancer` Prompt，新增监督 11,415 体素且执行非零梯度更新。Prompt RNG 与病例采样 RNG 分离，恢复区域不受 prompt agreement 过滤。

M5 smoke 统计了 1,533 个具有正向下界的候选及 44,357 个被解除的候选背景监督体素。单元测试验证无候选时严格退化为可靠 P3a BCE、下界满足后候选梯度为零、候选复制不改变归一化尺度、仅可靠前景时 BCE 归一化有限。

## 自动检查

- `py_compile`：通过。
- 相关单元测试：28 passed。
- 两个 GPU 前台脚本 `bash -n`：通过；日志使用 `tee` 并返回 Python 的真实退出码。
- `git diff --check`：通过。
