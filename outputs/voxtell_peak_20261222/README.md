# VoxTell DWI 肝癌峰值实验

实验目录：`outputs/voxtell_peak_20261222/`。本轮目标是检查同一训练轨迹的适配阶段路由，并在 C0 上验证 D5 动态分类向量校正。中文结论和限制见同目录的 [REPORT.md](REPORT.md)。

## 状态

- C0、C1、C2 的 seed 42 历史权重和 P3a@300 均已核对，并完成原生 300–600、每 30 步一次的真实前向。
- C0 seed 43 从哈希匹配的 P3a@300 继续训练至 600，并完成同一节点网格的真实推理、T2/T2-self 路由及 D1–D6 对照。
- 四提示历史视图、N1 候选、有效 patch 规则、EMA 与优化器恢复协议按各组历史版本保留。C0/C1/C2 与较新的 B0 协议未混用。
- 所有预测先写入并封存，之后才由评分进程读取 Validation44 标签。Train101 标签未用于适配或路由。
- 训练权重、路由概率视图和文本 embedding 中可重建的部分，已在评分结束后按 `cleanup_manifest.json` 清理；封存预测、指标、日志、调度记录、必要断点和源码快照保留。

## 主要文件

- `REPORT.md`：完整中文报告、结果解释、限制与建议。
- `metrics/composite_metrics_per_case.csv`：87 个预测变体的逐病例指标；包含 Dice、IoU、precision/recall、距离指标、真实 TP/FP/FN、预测/真值体素及空预测和非空零交集标记。
- `metrics/composite_metrics_summary.csv`：全体与 High、Low-nonempty、Low-empty 聚合。
- `metrics/paired_comparisons.csv`：成对差值、胜/平/负、去掉最大单例增益后的均值及 20,000 次配对 bootstrap 区间。
- `metrics/d5_*.csv`：向量改动、窗口覆盖、分类/空间交叉项、掩码效应及背景局部性审计。
- `offline/`：历史逐例回放及其校验，明确属于离线复核。
- `routes/`：验证病例的冻结分组和阈值来源清单。
- `C0/seed43/train/training_curve.csv`：第二种子的完整训练曲线；`best_latest_manifest.json` 记录最佳与最新断点。
- `*/seed*/metrics/metrics_per_case.csv` 与 `metrics_summary.csv`：各节点逐病例和汇总曲线。
- `scheduler/`：持久化调度队列、状态和日志，包括可恢复的失败记录。
- `provenance/`：权重来源、数据划分审计、运行源码差异、实际运行源码快照和哈希。
- `provenance/checkpoint_metadata_normalization.json`：seed43 固定学习率 checkpoint 的原始 SHA 与显式 scheduler 合同字段补齐后的 SHA 映射。
- `cleanup_manifest.json`：本轮清理对象、原因、释放空间和保留断点。

## 复核和重跑入口

环境使用 `/home/ubuntu/anaconda3/envs/voxtell/bin/python`，两张物理 GPU 为 0、1；各进程通过 `--gpu` 接收物理卡号并在进程内映射为 `cuda:0`。数据根目录为 `/data/hilab/datasets/WCH_MRI145/DWI`。

主要脚本位于 `scripts/voxtell_peak/`：

- `infer_nodes.py`：对 P3a/C0/C1/C2 的节点网格做真实滑窗推理。
- `schedule_native.py`、`schedule_additional_native.py`：持久化原生节点队列。
- `prepare_seed43.py`、`schedule_seed43.py`：恢复共同 P3a@300 并启动第二种子。
- `own_route_views.py`、`schedule_own_route.py`：计算 E 自身无标签病例分组。
- `route_predictions.py`、`schedule_pair_jobs.py`、`pair_ablation.py`：T0–T5、T2-self 和 D1–D6 预测。
- `seal_d3e.py`：封存 E 路由下的 D3 对照。
- `score_composites.py`、`paired_comparisons.py`、`audit_d5_locality.py`：封存后评分和统计。

历史回放命令为：

```bash
python replay_voxtell_1222.py --repo . --out outputs/voxtell_peak_20261222/offline
```

队列脚本的参数和输出目录约束见各脚本 argparse 定义及 `scheduler/*.json` 中的已执行命令。实验完成后缓存已清理；仅重新生成指标时应使用保留的封存预测，不能将离线回放当作新的模型推理。

## 复现边界

Validation44 是被反复使用过的开发集。该组上的峰值、路由对比和 bootstrap 区间只描述这 44 例，不代表独立测试性能。任务使用的历史权重来自已核对的授权备份；本轮没有用 W_rebuilt 代替 P3a@300。工作树原有大量跟踪文件缺失和源码修改未被恢复或覆盖，详情和哈希见 `provenance/` 与 `REPORT.md`。
