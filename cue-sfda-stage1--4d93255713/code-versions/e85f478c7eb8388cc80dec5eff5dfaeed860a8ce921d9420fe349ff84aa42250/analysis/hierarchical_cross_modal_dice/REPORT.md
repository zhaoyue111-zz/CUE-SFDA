# HCDC 离线研究报告

## 研究范围与数据

本报告只使用 Liver Cancer Train101 的历史多视图概率缓存；没有混入 Liver 分割数据，没有重新推理模型，也没有进行正式 P3a 或 N1 训练。新增结果是探索性训练病例内分析，不能作为独立泛化验证或方法有效性的最终证据。

缓存审计确认 101/101 例均含 10 个 Image views、4 个 Prompt views，数组为 float32，Image/Prompt/标准预测空间对齐且有限值检查通过。Prompt view 0 是标准 Prompt 原始预测；缓存元数据标记 Image views 不包含原始预测。少数病例中出现数值完全相等的视图，属于退化概率图的偶然相等，审计单独记录，没有按生成重复视图处理。ROI 有 41 种 shape，spacing 有 38 种组合，切片方向 spacing 约 4.8–9.0 mm、面内约 0.99–3.8 mm；本轮 Local Dice 主实验仍按 voxel 邻域运行。压缩缓存约 116 MB。

本次 Pixel PE 对照按 `0.5 H(mean(Image)) + 0.5 H(mean(Prompt))` 从同一组缓存重算。历史 H0（Chebyshev、PE、Expected Entropy、Variance、MI、EPKL、Vote Disagreement、Image–Prompt Disagreement）定义与已有统计文件未改写；它们保留在既有 Stage1/Stage2 报告中。本轮新汇总没有把所有 H0 指标重新计算成逐病例匹配表，比较 PE 时使用本轮相同缓存重算结果。既有 Stage1 报告提到原始基线存在约 `6e-4` 的平均 Dice 差异和 empty 计数差异，应把历史 H0 仅作协议参考，不把细小差异解读为精确复现。

## 数学结论

实现的核心是对每一对预测视图分别计算点一致性，再分别对 II、TT、IT 三组做均值，最后按 `lambda_image + lambda_prompt + lambda_cross = 1` 融合。

* 线性 Dice `2pq/(p+q)` 对固定 `p>0` 关于 `q` 单调递增，通常在 `q=1` 达到最大值，因此不能作为相似性最优点为 `p=q` 的一致性主指标。
* 平方分母 Dice `2pq/(p²+q²)` 由 `(p-q)²≥0` 可得不超过 1，`p=q>0` 达到 1。
* 仅分母加 epsilon：`2pq/(p²+q²+eps)` 把最优位置移到 `min(1,sqrt(p²+eps))`。
* 分子、分母同时平滑：`(2pq+eps)/(p²+q²+eps)=1-(p-q)²/(p²+q²+eps)` 在 epsilon>0 时保持最优位置 `q=p`，并令 `(0,0)` 相似度为 1。

数值验证覆盖 epsilon `1e-8, 1e-6, 1e-4, 1e-2`，网格最大 argmax 误差 `4.99e-5`。最优位置不变不意味着 Dice 数值或不同体素的排序不变；`epsilon_sensitivity.csv` 记录了数值变化与排序逆序。全局 Soft Dice 与点一致性之间的联系只在 pair-specific 权重下成立：`Dglobal = sum_v(w_v*C_v)/sum_v(w_v)`，未平滑时 `w_v=p_v²+q_v²`；若全局只加一次 epsilon，则需把 epsilon 按 `epsilon/N` 分配到各体素。随机张量、构造 5×5 图和真实缓存上的直接/加权聚合最大绝对误差约 `4.44e-16`。普通空间平均不能代替该加权聚合。

H1 Hard Dice 的不一致度与同一组二值视图的 Vote Disagreement 数学上互为补数，不能当成独立新指标。H2 只看前景概率，对接近零的背景概率变化可能敏感；H3 根据标准预测类别选择前景或背景概率；H4 对完整二分类概率向量计算一致性。H5 Local Dice 使用 ROI 边界外零填充的 box filter，并按真实 LocalSum 尺度加 epsilon；1³ 与 point-wise 一致。CPU/GPU 数值比对最大绝对误差为 `2.38e-7`。

## 101 例离线结果

### Image-level

按 High/Low 59/42、病例集合及稳定 tie-break 规则排序。empty-aware 下描述性最佳 AURC 是 H1 Prompt-only：AURC `0.3854`、全体 Spearman `0.8629`、非空 Spearman `0.8363`，High59 平均 Dice `0.5615`；其中仍有 9 例非空但 Dice=0 被排入 High。与 H_fg Equal 的成对 2000 次病例 bootstrap 差异为 Spearman `+0.0078`（95% CI `[-0.0287, 0.0468]`）、AURC `-0.0105`（`[-0.0222, 0.0014]`），均未排除零。因此它是当前描述性排序靠前的候选，不足以证明优于融合或 PE。Raw 与 empty-aware 排序不同，不能只报告其中一个。

### Pixel-level 错误检测

错误标签是标准 Prompt 原始预测相对 GT 的 FP/FN，GT 只用于离线评价。所有指标按病例宏平均；有效病例数单独保留。

| ROI | 当前对照 | AUROC / AUPRC | 最佳 Dice 候选 | AUROC / AUPRC |
|---|---|---:|---|---:|
| Full valid | PE Equal，101/101 | 0.8004 / 0.3214 | H_fg Cross-only，101/101 | 0.7927 / 0.2475 |
| Multi-view union | PE Prompt-only，86/87 | 0.7562 / 0.5879 | H3 class-aware，Image/Prompt/Cross=0.2/0.6/0.2，86/87 | 0.7390 / 0.6047 |
| Prediction foreground | PE Prompt-only，58/80 | 0.7313 / 0.7282 | H3 class-aware，0.2/0.6/0.2，58/80 | 0.7121 / 0.7228 |

因此 Prompt-only PE 在 union 与 prediction-foreground 的 AUROC 领先；H3 的 union AUPRC 略高，但其 AUROC 较低。Full ROI 上 PE Equal 最好。不存在对所有区域都占优的 Dice 配置。Image-only 在 Full ROI 可得较好排序，却在 union 等候选区域大幅变弱，说明全体背景体素主导的评价不能代替病灶候选区评价。

### Local Dice 和 Cross

完整 101 例 Local 3³、5³、7³ 均已运行。最大 AUROC 往往随窗口变大出现在 Full ROI 的 H_fg Cross-only（分别 `0.8632 / 0.8796 / 0.8876`），但相应 AUPRC 降至 `0.1494 / 0.1064 / 0.0811`，显示稀疏错误下 AUROC 与实际检出精度可能分离。候选区中较好的 H3 Class-aware 多为 Prompt-only，3³/5³/7³ union AUROC 为 `0.7768 / 0.7800 / 0.7725`，AUPRC 为 `0.6235 / 0.6366 / 0.6428`。

k3 H4 Prompt-only 对 PE Prompt-only 的 paired bootstrap（86 个共同有效病例）：AUROC 差 `+0.0003`，95% CI `[-0.0177, 0.0166]`；AUPRC 差 `-0.0365`，CI `[-0.0617, -0.0132]`。k3 相对 point-wise H4 AUROC 增加 `0.0365`（CI `[0.0164, 0.0561]`），但 AUPRC 差 `-0.0079`（CI `[-0.0343, 0.0188]`）。Local Dice 有局部平滑价值，但没有证据说明它整体优于 PE；增大窗口也会扩散边界信号。

Cross 不是稳定增益：对 class-aware union，0.2/0.6/0.2 的 AUROC/AUPRC 是 `0.7390/0.6047`，加大 Cross 为 0.2/0.4/0.4 时变成 `0.7296/0.5957`。病例图中存在 cross helpful 和 cross harmful 两类，均保留在 Fig.4。统一融合公式是成立的数学组织方式，但两层级不共享一个已验证的最佳权重。

### Otsu 可靠区、候选与 coverage

Full ROI Otsu 在各主要指标中保留了 `99.71%–99.80%` 的体素。示例 H3 Equal 的 reliable accuracy `99.795%`、TP retention `45.41%`、FP→UF coverage `36.32%`、FN→UB coverage `26.63%`；显式 Cross H3 的 reliable accuracy `99.794%`、TP retention `44.59%`、FP→UF `37.63%`、FN→UB `26.11%`；PE Equal reliable accuracy `99.804%`、TP retention `42.85%`、FP→UF `40.95%`、FN→UB `33.82%`。高准确率主要伴随几乎全 ROI 保留，不能据此判断可靠区更安全或更有训练价值。

按同一不确定性排序的病例宏 coverage 曲线显示，保留 80% 体素时 H3 Cross 的正确率约 `99.854%`，但真实 TP 平均保留率仅约 `25.5%`（仅在 59 个含 TP 病例上统计）；PE 约 `99.867%` 正确率，TP 保留接近 1%。保留全部体素时两者的正确率同为约 `99.736%`，含 TP 病例的 TP 保留率为 100%。低错误比例与 ROI 体积巨大有关。

复用 N1 的 alternate Prompt 两票规则后，FN 候选 precision 约 `27.7%`，FN coverage 约 `5.8%–5.9%`；FP 候选 precision 约 `64.7%–66.1%`，coverage 约 `18.3%–21.4%`。本次候选结果没有显示 Dice-based 方案明显改善 FN 候选。448 个实际 192³ 滑窗的源 P0 patch gate 估算中，raw foreground gate 通过率为 `69.1%`；同时要求 reliable foreground 至少 8 voxels 后，PE 为 `66.6%`，H3 为 `67.4%`。这是对 Stage2 源预测的离线估算；训练更新后的 teacher patch gate 结果未测量。

## 资源与可视化

Point-wise 每例时间均值 `12.55s`、最大 GPU allocation `0.71 GiB`、最大 RSS `1.50 GiB`；Local 3³/5³/7³ 每例均值约 `12.39/12.65/12.70s`、最大 GPU allocation `0.59 GiB`。表内累计秒数是两个 worker 的 per-case 时间相加，不是并行 wall time。Local 全量运行符合 60 分钟左右离线预算。概率缓存约 `116,135,010` bytes。

已生成 Fig.1–Fig.7 PNG 与 SVG：数学推广、epsilon、7 个真实病例对比、真实 cross 冲突、窗口消融、R/UF/UB 区域和融合曲线。选定病例的不确定性图已保存为与 MRI 空间对齐的 NIfTI。真实病例固定色标和切片；保留空预测、低质量、cross 有益与有害案例。

![真实病例指标示例](figures/fig3_real_case_metrics.png)

![可靠区域示例](figures/fig6_reliable_regions_0011024068.png)

## P3a + N1 适配状态

已生成 T0–T3 Stage1/Stage2 配置，均将统一体素不确定性缓存作为 `pixel_pe_cache_dir` 接入现有 P3a Otsu reliability 读取路径；原始 `pe` 仍可用。Stage1 上限 1000 iteration、每 30 次评估并 patience=5，使用 Train101 内部 high/low 分层 20 例 validation，不以 Test44 选 checkpoint。Stage2 从 Stage1 `best.pt` 的实际 iteration 起算，最多新增 1000 次更新；早停按每个评估窗口的自监督训练 loss，不按 GT 或 Test44 选模型。候选 cache 与 checkpoint SHA、views manifest、Train101 case 清单绑定。原有 image-level High/Low 路由没有进入 P3a/N1 voxel 训练决策；配置也未把 image uncertainty 注入训练。

HCDC→P3a cache 只做了 1 例 local3 smoke，不生成四组完整训练 cache；没有启动 Stage1、Stage2 或任何无人管理的后台任务。Stage2 适配使用通用 checkpoint iteration，同时保留旧 P3a@300 validator 默认和历史基线校验。

## 结论与证据强度

1. Soft Dice 从病例级推广到体素级在数学上成立，但 global 与 voxel map 需按 pair-specific 权重聚合。
2. 分母 epsilon 改变最优点；对称平滑保持最优点，但不保证数值或排序不变。
3. H3 class-aware 缓解类别不对称动机清晰，但指标结果没有一致胜过 H2/H4 或 PE。
4. Local Dice 对 Point-wise 的 union AUROC 有所提升；相对 PE AUROC 无稳定差异且 AUPRC 下降，不能称为整体优越。
5. Cross 能表现模态冲突，但当前权重未稳定提升结果。
6. 同一融合公式可用于两层级；最佳指标/权重随 ROI 和指标目标变化。
7. Otsu reliable coverage 几乎满 ROI；可靠准确率本身不是足够的训练监督证据。候选 coverage 低，FN precision 约 28%。
8. 当前证据支持 HCDC 作为可复现的统一分析框架与后续研究假设，不支持把它宣称为经验证的创新或最终训练方法。必须再做 Train101 内部独立验证/交叉验证，再锁定权重和窗口；原 Test44 不应用于反复搜索。

## 产物与可恢复命令

主要代码位于 `src/cue_sfda/benchmark/hcdc.py`、`scripts/hierarchical_cross_modal_dice/`；生成配置位于 `configs/hierarchical_cross_modal_dice/generated/`。主要结果文件包括 `theory/theory_validation.csv`、`theory/global_local_equivalence.csv`、`theory/epsilon_sensitivity.csv`、`image_level_summary.csv`、`pixel_level_summary.csv`、`fusion_summary.csv`、`neighborhood_size_ablation.csv`、`region_quality_summary.csv`、`candidate_quality_summary.csv`、`local/paired_bootstrap_comparison.csv`、`region_audit/reliability_coverage.csv`、`region_audit/patch_gate_estimate_summary.csv` 和 `runtime/runtime_summary.csv`。逐病例表保存在 `pixel_level/per_case_metrics.csv` 与 `image_level/per_case_metrics.csv`。

```bash
# 离线：全部或按需分阶段，断点恢复；本次已完成全量 Point-wise、Local 3/5/7、理论、曲线与图
scripts/hierarchical_cross_modal_dice/run_offline.sh all --devices 0,1 --kernels 3,5,7 --budget-minutes 60
scripts/hierarchical_cross_modal_dice/run_offline.sh pointwise-only --devices 0,1 --cases 10
scripts/hierarchical_cross_modal_dice/run_offline.sh local-only --devices 0,1 --kernels 3,5,7
scripts/hierarchical_cross_modal_dice/run_offline.sh region-audit-only --devices 0
scripts/hierarchical_cross_modal_dice/run_offline.sh all --dry-run --cases 2 --devices 0

# 正式训练本次未启动；先生成兼容缓存，再按此入口展示的顺序手动运行
python scripts/hierarchical_cross_modal_dice/generate_training_configs.py
scripts/hierarchical_cross_modal_dice/run_training.sh prepare-cache T1
scripts/run_otsu_ema_self_training.py --config configs/hierarchical_cross_modal_dice/generated/T1_stage1.yaml --gt-path /data/hilab/datasets/WCH_MRI145/DWI/labels --gpu-id 0
# Stage1 完成后，从 best.pt iteration 读取数值并传给 --expected-iteration：
python scripts/prepare_p3a_refreshed_views.py --config configs/hierarchical_cross_modal_dice/generated/T1_stage2.yaml --checkpoint outputs/hierarchical_cross_modal_dice/T1/stage1/checkpoints/best.pt --output analysis/hierarchical_cross_modal_dice/T1/refreshed_views --expected-iteration <best_iteration> --gpu-id 0
python scripts/prepare_p3a_refreshed_candidates.py --config configs/hierarchical_cross_modal_dice/generated/T1_stage2.yaml --views analysis/hierarchical_cross_modal_dice/T1/refreshed_views --source-mask-dir outputs/hierarchical_cross_modal_dice/T1/stage1/fixed_otsu_masks --output analysis/hierarchical_cross_modal_dice/T1/refreshed_candidates
python scripts/run_p3a_refreshed_supervision.py --config configs/hierarchical_cross_modal_dice/generated/T1_stage2.yaml --method N1 --checkpoint outputs/hierarchical_cross_modal_dice/T1/stage1/checkpoints/best.pt --gpu-id 0
```
