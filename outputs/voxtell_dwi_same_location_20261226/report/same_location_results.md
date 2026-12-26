# 同一位置弱病灶恢复实验

本报告使用固定 Validation44 的完整验证节点；按 J→R→P 顺序判读。

## 独立 best 复评

| 组别 | Best step | Dice | Precision | Recall | TP | FP | FN | 更新步 | 停止原因 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DWI_J | 240 | 0.353553 | 0.364540 | 0.498641 | 97820 | 76459 | 76061 | 300 | joint_validation_collapse |
| DWI_R | 240 | 0.366194 | 0.350291 | 0.593095 | 111623 | 132498 | 62258 | 300 | joint_validation_collapse |
| DWI_P | 300 | 0.389366 | 0.387742 | 0.578441 | 107713 | 113263 | 66168 | 390 | joint_validation_collapse |

## 固定病例分层

| 组别 | 子组 | 病例数 | Dice | 命中病例 |
|---|---|---:|---:|---:|
| DWI_J | all | 44 | 0.353553 | 30 |
| DWI_J | high_quality_23 | 23 | 0.531197 | 22 |
| DWI_J | low_quality_21 | 21 | 0.158991 | 8 |
| DWI_J | raw_initial_empty_13 | 13 | 0.041045 | 3 |
| DWI_J | raw_initial_zero_hit_19 | 19 | 0.067725 | 5 |
| DWI_J | raw_initial_hit_25 | 25 | 0.570782 | 25 |
| DWI_R | all | 44 | 0.366194 | 35 |
| DWI_R | high_quality_23 | 23 | 0.484930 | 22 |
| DWI_R | low_quality_21 | 21 | 0.236149 | 13 |
| DWI_R | raw_initial_empty_13 | 13 | 0.174631 | 8 |
| DWI_R | raw_initial_zero_hit_19 | 19 | 0.161139 | 10 |
| DWI_R | raw_initial_hit_25 | 25 | 0.522035 | 25 |
| DWI_P | all | 44 | 0.389366 | 35 |
| DWI_P | high_quality_23 | 23 | 0.511914 | 22 |
| DWI_P | low_quality_21 | 21 | 0.255147 | 13 |
| DWI_P | raw_initial_empty_13 | 13 | 0.190932 | 8 |
| DWI_P | raw_initial_zero_hit_19 | 19 | 0.171252 | 10 |
| DWI_P | raw_initial_hit_25 | 25 | 0.555133 | 25 |

## 逐例差值

| 比较 | 平均 Dice 差 | 左侧更好 | 相同 | 左侧更低 |
|---|---:|---:|---:|---:|
| R_minus_J | 0.012641 | 18 | 1 | 25 |
| P_minus_R | 0.023172 | 28 | 1 | 15 |

## 多种子复验筛选

按相对 J 的宏 Dice、Low 组提升和 High 组最大降幅机械应用预设筛选条件：

| 组别 | 总体差值 | Low 差值 | High 差值 | 通过 |
|---|---:|---:|---:|---|
| DWI_R | 0.012641 | 0.077158 | -0.046267 | 否 |
| DWI_P | 0.035813 | 0.096156 | -0.019283 | 否 |
建议进入多种子复验：无。

## 区域变化

数值为相对 raw 初始模型的 Validation44 汇总。

### DWI_J
- R_bg: 新增 FP 21031，消除 FP 0，恢复 TP 12269，丢失 TP 0，预测体积净变化 33300。
- U: 新增 FP 22782，消除 FP 336，恢复 TP 20828，丢失 TP 234，预测体积净变化 43040。
- R_fg: 新增 FP 0，消除 FP 55，恢复 TP 0，丢失 TP 29，预测体积净变化 -84。
### DWI_R
- R_bg: 新增 FP 68448，消除 FP 0，恢复 TP 20454，丢失 TP 0，预测体积净变化 88902。
- U: 新增 FP 31359，消除 FP 268，恢复 TP 26231，丢失 TP 38，预测体积净变化 57284。
- R_fg: 新增 FP 0，消除 FP 78，恢复 TP 0，丢失 TP 10，预测体积净变化 -88。
### DWI_P
- R_bg: 新增 FP 53873，消除 FP 0，恢复 TP 19484，丢失 TP 0，预测体积净变化 73357。
- U: 新增 FP 27059，消除 FP 567，恢复 TP 23530，丢失 TP 256，预测体积净变化 49766。
- R_fg: 新增 FP 0，消除 FP 139，恢复 TP 0，丢失 TP 31，预测体积净变化 -170。

## 缓存与复现

- 复现入口：`python scripts/voxtell_dual/run_suite.py --config configs/voxtell_dual/dwi_same_location.yaml --protocol paired --gpu0 0 --gpu1 1`。
- 可用配对区域：24；假干预等效比例：0.0。
- 原始 Top-K 只作同预测体积排序诊断：见 `same_location_results.json`。
- 训练耗时秒：{"DWI_J": 6855.187910304987, "DWI_P": 9152.834984090994, "DWI_R": 7302.693990590051}。
- 更新计数按病例迭代：每次迭代聚合主分支窗口和至多一个辅助窗口后统一裁剪；成功更新步不是 patch 数。裁剪前范数与实际参数更新量见训练记录。
- 验证曲线：`/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/voxtell_dwi_same_location_20261226/report/validation_curves.csv`；固定 Local Dice/Otsu、raw reference 哈希和每节点学生参数哈希均在 JSON/节点记录中。
- 候选判断是研发筛选标准，不是显著性检验。
