# Whole Liver DWI 适配实验报告

## 协议

- 数据：WCH_MRI145 DWI；Train101 无标签适配，Validation44 开发与模型选择。
- 标签：`DWI/liver`，前景标签值 1；二分类。未读取 `DWI/labels` 作为 Whole Liver GT。
- 原始初始化：VoxTell 预训练权重 SHA256 `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470`；每组重新从该原始权重初始化。
- 五个获准 prompt 分别评估：liver、whole liver、entire liver、complete liver、hepatic organ。
- 推理：192³ 滑窗，stride ratio 0.5，Gaussian fusion；同一 Validation44 和空间评价口径。
- 种子 42；每 10 步验证；best 按 Validation44 mean foreground Dice 严格改善更新；latest 保留完整恢复状态。

## Zero-shot prompt sweep

| Prompt | Mean Dice | Median Dice | mIoU | Precision | Recall | HD95 | ASD | Pred/GT volume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| liver | 0.732767 | 0.752322 | 0.787092 | 0.770762 | 0.739780 | 37.047 | 9.392 | 0.9986 |
| whole liver | 0.740082 | 0.768653 | 0.791228 | 0.766019 | 0.752680 | 35.341 | 8.926 | 1.0193 |
| entire liver | 0.735376 | 0.769358 | 0.788134 | 0.759446 | 0.750558 | 36.193 | 9.182 | 1.0288 |
| complete liver | 0.740529 | 0.763251 | 0.791381 | 0.781681 | 0.761644 | 38.603 | 10.657 | 1.0486 |
| hepatic organ | 0.720807 | 0.748559 | 0.782446 | 0.766774 | 0.720747 | 37.115 | 9.713 | 0.9630 |

## 五提示词多数投票

固定 3/5 多数投票（不训练、不调投票阈值）得到 Mean Dice 0.738189、Median Dice 0.764503、mIoU 0.790099、Precision 0.765683、Recall 0.750226、HD95 36.205、ASD 9.110，Pred/GT volume 1.0183；空预测 1 例。预测和 44 例指标保存在 `/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/voxtell_whole_liver_20261228/experiments/M1_prompt_majority/attempt-001`。

## 适配组独立最佳复评

| 组 | Prompt | LR | Loss | LoRA 范围 | Teacher / anchor | Best step | Latest step | Mean Dice | Median Dice | mIoU | Precision | Recall | HD95 | ASD | Pred/GT volume |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | whole liver | 1.0e-05 | balanced_bce_dice | stable_combo | random_walk_anchor / 0.5 | 20 | 50 | 0.740583 | 0.768082 | 0.791447 | 0.787096 | 0.755422 | 37.695 | 10.598 | 1.0271 |
| L2 | complete liver | 1.0e-05 | dice | stable_combo | frozen_source / 0.0 | 30 | 60 | 0.741073 | 0.762417 | 0.791626 | 0.779370 | 0.765153 | 38.706 | 10.595 | 1.0586 |
| L3 | complete liver | 5.0e-06 | dice | stable_combo | frozen_source / 0.0 | 30 | 60 | 0.740771 | 0.762940 | 0.791491 | 0.780676 | 0.763186 | 38.602 | 10.614 | 1.0530 |
| L3T | complete liver | 5.0e-06 | dice | text_only | frozen_source / 0.0 | 30 | 60 | 0.740710 | 0.763024 | 0.791470 | 0.781084 | 0.762613 | 38.618 | 10.644 | 1.0512 |
| L4 | complete liver | 5.0e-06 | balanced_bce_dice | stable_combo | frozen_source / 0.0 | 30 | 60 | 0.740618 | 0.762120 | 0.791286 | 0.778144 | 0.765737 | 38.940 | 10.664 | 1.0619 |
| L5 | complete liver | 1.0e-05 | dice | stable_combo | ema_anchor_mix / 0.5 | 30 | 60 | 0.741009 | 0.762323 | 0.791541 | 0.778396 | 0.766134 | 38.791 | 10.612 | 1.0619 |
| L6 | complete liver | 1.0e-06 | dice | stable_combo | frozen_source / 0.0 | 80 | 110 | 0.740612 | 0.763173 | 0.791417 | 0.781260 | 0.762239 | 38.613 | 10.656 | 1.0503 |

## 最佳组与病例级结果

当前最佳适配组为 **L2**，Validation44 mean foreground Dice **0.741073**（step 30）。
独立复评文件：`/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/voxtell_whole_liver_20261228/experiments/L2/attempt-001/independent_best/metrics_per_case_enriched.csv`；best 权重：`/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/voxtell_whole_liver_20261228/experiments/L2/attempt-001/checkpoints/best.ckpt`；latest 权重：`/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/voxtell_whole_liver_20261228/experiments/L2/attempt-001/checkpoints/latest.ckpt`。

### 最低 Dice 病例

| Case | Dice | Precision | Recall | Pred/GT volume | HD95 | ASD |
|---|---:|---:|---:|---:|---:|---:|
| 0017078538.nii.gz | 0.0056 | 1.0000 | 0.0028 | 0.003 | 117.66 | 69.35 |
| 0018104483.nii.gz | 0.4384 | 0.3432 | 0.6065 | 1.767 | 86.86 | 27.31 |
| 0021111082.nii.gz | 0.5004 | 0.3375 | 0.9678 | 2.868 | 98.46 | 31.64 |
| 0016161882.nii.gz | 0.5320 | 0.9341 | 0.3719 | 0.398 | 50.44 | 14.63 |
| 0015853256.nii.gz | 0.5620 | 0.4334 | 0.7991 | 1.844 | 83.45 | 23.19 |
| 0002452267.nii.gz | 0.6085 | 0.5689 | 0.6542 | 1.150 | 70.96 | 17.44 |
| 0019368194.nii.gz | 0.6348 | 0.5951 | 0.6801 | 1.143 | 65.53 | 12.95 |
| 0016116007.nii.gz | 0.6388 | 0.6820 | 0.6008 | 0.881 | 36.44 | 11.83 |

相对 raw `complete liver`，Dice 提升病例数：22/44。
预测体积明显偏小（Pred/GT <0.5）的病例：0016161882.nii.gz, 0017078538.nii.gz；明显偏大（Pred/GT >2）的病例：0021111082.nii.gz。

前五个病例级提升：0013211509.nii.gz (+0.0072), 0016141725.nii.gz (+0.0064), 0015868885.nii.gz (+0.0058), 0011255567.nii.gz (+0.0056), 0015880526.nii.gz (+0.0037).

前五个病例级回退：0021111082.nii.gz (-0.0060), 0015853256.nii.gz (-0.0038), 0009478318.nii.gz (-0.0020), 0013586010.nii.gz (-0.0018), 0014578613.nii.gz (-0.0017).

完整病例表见 `per_case_best_vs_raw_prompt.csv`；所有适配组病例结果见 `per_case_all_adaptation_groups.csv`。

## 历史复现边界

历史 HCC 最佳来源 commit：`602f2a37908df57f294d883cefe31cd08ddabece`；历史 Liver Cancer Validation44 Dice 0.401110。Whole Liver 只复用该版本代码，未用 HCC adapted checkpoint 初始化。
历史 Whole Liver raw `liver` / `whole liver` / Anchor 0.5 Dice 分别为 0.732767 / 0.740082 / 0.740367。
复现核对：当前 raw `liver`、`whole liver` 分别与历史 0.732767、0.740082 一致；L1 step 0 Dice 为 0.7400816769678937，与 `whole liver` raw 基线 0.7400816769678936 相差约 1.1e-16；L2 step 0 与 `complete liver` raw 基线精确相同。
历史 anchor checkpoint 和 Dynamic-hard prompt cache 已被既有 retention 清理删除；当前 Anchor 组按获准单 prompt 约束重新独立运行，因此不是已删除多 prompt cache 的逐位复现。

## 训练曲线和审计产物

每组的训练损失、Dice/BCE 分量、梯度范数、学习率和训练 patch 体积比保存在对应 `train_metrics.csv`；每 10 步 Validation44 指标、TP/FP/FN 和预测体积保存在 `validation_curve.csv`。按步验证 per-case 指标也保留在各组 `validation/step_*` 下。
汇总训练曲线见 `training_curves.png`；最佳组的最低 Dice、最大/最小预测体积比病例原生空间叠图见 `diagnostic_case_overlays.png`（绿线 GT，红线预测；只用于定性检查，不改变评估）。
7 组 best/latest checkpoint 均已加载复核，step、raw 初始化哈希和独立复评一致；校验结果及权重 SHA256 在 `checkpoint_verification.json`。清理审计在 `cleanup_audit.json` 和各 attempt 的 `cleanup.jsonl`：清除 0 个 run 临时文件，并移除本轮生成的脚本和稳定源码 `__pycache__`（共 477,759 bytes）；保留模型、预测、指标和日志。
执行过程中出现的启动、缓存竞争和报告写入错误及修复记录见 `execution_failures.json`；原日志和失败记录均保留，7 组最终状态完整。
运行配置与超参数：`configs/voxtell_whole_liver.yaml`；训练入口：`scripts/voxtell_whole_liver/train_adapt.py`；双 GPU 启动脚本：`scripts/voxtell_whole_liver/run_adaptation_parallel.sh`。

## 结论

本轮目标为 Validation44 Foreground Dice > 0.76。当前最佳结果为 0.741073；是否达到目标以该值为准。结果仅使用固定 44 例验证集的统一评价，没有修改标签或筛选病例。
