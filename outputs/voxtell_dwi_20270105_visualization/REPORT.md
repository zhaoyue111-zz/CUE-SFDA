# VoxTell DWI 定性可视化与病例分析

本任务只读取历史缓存和冻结 checkpoint，未训练、未搜索超参数；新恢复的预测只覆盖下文列出的匿名代表病例。所有图均来自实际 DWI、GT、概率缓存或 checkpoint 推理。

## 1. 历史实验、配置与 checkpoint

| 方法 | 来源与推理设置 | checkpoint SHA-256 | 历史 Validation44 三维 Dice |
|---|---|---|---:|
| Raw-HCC | prompt `liver cancer`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `c9213cd3ca4d` | `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470` | 0.28344 |
| DWI_J | prompt `liver cancer`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `c9213cd3ca4d` | `1706a8d60a5f0fb8a9da8047ac20f3d7af76036d11263207a8b9f61386bc5593` | 0.35355 |
| DWI_R | prompt `liver cancer`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `c9213cd3ca4d` | `0bd7946b7e028a3ecd157bdf33e8f8f0c86000269cab2a629a8ed63dbe01fbe2` | 0.36619 |
| DWI_P | prompt `liver cancer`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `c9213cd3ca4d` | `453331b08d85c56dab84f67601e82ed19a78c2dfbcb72f41c51ef4f24e971ad2` | 0.38937 |
| DWI_P_Split | prompt `liver cancer`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `98b3eee2183c` | `348d115d3a86a0aac771fed06fec1ec31129745b345d941b1c470f214c11a243` | 0.40111 |
| B0 | prompt `liver`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `932248ad6a29` | `c9d70e649cb0843a2c48542f9654a0372b47a6da45913549a17c04a198c64c5f` | 0.73335 |
| B1 | prompt `liver`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `bac7316a9aaa` | `55f690d6b9db043b2763256267f11c0db717633f9aa87c95e2a9c379c990319b` | 0.73337 |
| B4 | prompt `liver`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `f803ca34a94c` | `c32c0973ca7b1030531525c9ae925bf1488f74e52937e8c31b081e15ff9d0c02` | 0.73300 |
| Raw-Liver | prompt `complete liver`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `None` | `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470` | 0.74053 |
| HCC-P-Split→Liver | prompt `liver`；patch `[192, 192, 192]`；stride `0.5`；threshold `0.5`；snapshot `None` | `348d115d3a86a0aac771fed06fec1ec31129745b345d941b1c470f214c11a243` | 0.74167 |

HCC J/R/P 使用各自 `DWI_*` 历史配置与单 LoRA checkpoint；P-Split 使用其双 LoRA checkpoint，并对每个 Validation case 按冻结的 High/Low route 调用 Base 或 Base+Recovery。肝脏 B0/B1/B4 从外部 transfer attempt 的历史配置、route 和 best checkpoint 加载；其 prompt 为 `liver`，权重由原始 VoxTell 初始化后重新训练 Liver。`HCC-P-Split→Liver` 则直接用 HCC P-Split 权重、同一冻结路由和 `liver` prompt 推理，不能与 Liver 重训混为一类。

## 2. Pixel-level 不确定性

**历史静态分析参照（Train101）**：Prompt-only `H_classaware`、local-sum box filter `k=5`、Multi-view union error ROI，case-macro AUROC **0.77996**、AUPRC **0.63663**（有效病例 86/87）。这些数值来自历史 Train101，不是本次 Validation44 结果。

本次 Validation44 补充计算：按历史的 Prompt-only PE（Bernoulli entropy of mean prompt probability）与 `H_classaware` local-sum `k=5`。底层不确定性取值为 `[0,1]`；所有图共同使用 `[0,0.10]` magma 显示范围，超过 0.10 的值饱和，以便显示接近零的不确定性边界，未按病例或指标单独归一化。Pixel error target 是 Raw 原始预测相对 GT 的 FP/FN，评价 ROI 是缓存 original、10 image views、4 prompt views 二值化后的联合区域。Validation44 case-macro PE AUROC/AUPRC=0.7036/0.5925；Local Dice=0.7298/0.5927，n=34。这是本次固定原始预测错误定义下的描述性验证；历史 0.77996/0.63663 用于定位历史版本，不能与它直接当成同一分母/同一 cohort 的复现。

每个 `Uxx.png` 和 `validation44_montage.png` 固定同一病例、DWI slice 和坐标。病例按 Local 相对 PE 的 AUROC 增益、PE 相对 Local 的增益、两者接近，以及错误体素落在两张图各自正确体素第 90 百分位阈值以下的比例选择。后一个描述性口径表示两张图同时没有把该错误推到各自较高不确定性段。热图显示局部空间分布，不能证明跨病例普遍优越；低 AUROC/AUPRC 不等同临床风险。
- **U01**：Local Dice higher AUROC；union ROI errors=142；PE/Local AUROC=0.502/0.799。
- **U02**：PE higher AUROC；union ROI errors=164；PE/Local AUROC=0.825/0.545。
- **U03**：near tie；union ROI errors=60；PE/Local AUROC=1.000/1.000。
- **U04**：both maps miss more errors below the 90% correct-voxel alert cutoff；union ROI errors=111；PE/Local AUROC=0.294/0.249。
- **U05**：additional error-rich example；union ROI errors=31435；PE/Local AUROC=0.487/0.426。
- **U06**：additional error-rich example；union ROI errors=12696；PE/Local AUROC=0.465/0.503。

## 3. HCC 分割对比

每个 HCC 预测显示 Raw、J、R、P、P-Split 的三维 Dice；掩膜图为半透明真实 mask overlay，误差图为 TP 绿、FP 红、FN 蓝。所有组共享同一 DWI ROI、GT、切片和强度窗。逐例 Dice 与其历史 Validation44 per-case CSV 核对，回放容差 `0.002`；CSV 同时给出历史值和差值。GPU 近阈值数值会造成少量体素变化，不能把回放标成逐体素复现。

- **H01**，slice 22，现象：high-quality / P oversegmentation / P-Split protection; high-quality case worsened；Dice=Raw VoxTell 0.868, J 0.755, R 0.540, P 0.704, P-Split 0.727.
- **H02**，slice 20，现象：low-quality recovery；Dice=Raw VoxTell 0.011, J 0.216, R 0.296, P 0.293, P-Split 0.326.
- **H03**，slice 9，现象：empty raw prediction recovered；Dice=Raw VoxTell 0.000, J 0.000, R 0.559, P 0.562, P-Split 0.656.
- **H04**，slice 19，现象：R recovery with extra FP; P paired constraint reduces expansion; persistent P-Split failure；Dice=Raw VoxTell 0.000, J 0.008, R 0.015, P 0.010, P-Split 0.008.
- **H05**，slice 17，现象：additional low-quality example；Dice=Raw VoxTell 0.000, J 0.000, R 0.024, P 0.189, P-Split 0.295.
- **H06**，slice 7，现象：additional low-quality example；Dice=Raw VoxTell 0.000, J 0.000, R 0.027, P 0.045, P-Split 0.052.
- **H07**，slice 19，现象：additional low-quality example；Dice=Raw VoxTell 0.000, J 0.465, R 0.242, P 0.186, P-Split 0.118.
- **H08**，slice 19，现象：additional low-quality example；Dice=Raw VoxTell 0.000, J 0.000, R 0.000, P 0.000, P-Split 0.000.

病例图可支持：R 在所选样例中是否增加 FP、P 是否较 R 减少错误扩张，以及 P-Split 是否在特定高质量样例保护预测并在特定低质量样例恢复病灶。保留的 P-Split 失败例用于展示机制边界。它们不能估计各现象在人群中的发生率，也不能单凭图归因因果。

## 4. 可靠区域与实际错误

`R_fg/R_bg/U` 直接来自 P-Split 训练所用区域缓存：class-aware Local Dice，image/prompt/cross 权重 `0.2/0.8/0`，`K_fg=1`、`K_bg=5`、class-wise Otsu。实际 FP/FN 由 raw cached prediction 与真实 GT 逐体素计算，不把缓存内无 GT 的 candidate `fn/fp` 误当作实际错误。统计覆盖 Train101；pooled 比例以该分支所有 FN（或 FP）体素为分母，case-macro 是先逐例求比例、再在存在对应错误的病例上平均。

| 冻结分支 | 病例数 | pooled FN 位于 R_bg | case-macro FN 位于 R_bg | pooled FP 位于 R_fg | case-macro FP 位于 R_fg |
|---|---:|---:|---:|---:|---:|
| high | 59 | 63.95% | 40.82% | 74.01% | 61.59% |
| low | 42 | 87.46% | 82.66% | 56.92% | 54.62% |

因此‘低质量病例超过 91% 的 FN 在可靠背景’**不受当前 Train101 统计支持**：按体素 pooled 口径为上表实际值，case-macro 也低于 91%。R_bg 中含有不少原始预测漏掉的真病灶，R_fg 中也可能含原始 FP。只在可靠区训练可能把初始漏检当可靠背景、把初始 FP 当可靠前景，形成错误自我强化。直接压低前景更新又可能减少正确 TP；需要让监督信号能区分‘稳定正确前景’与‘高置信错误’，而非只按原始预测类别固定约束。

## 5. Liver 分割对比

每个病例对比 Raw complete-liver prompt、B0/B1/B4 Liver 重训 checkpoint，以及 HCC-P-Split 权重直接用 Liver prompt 的结果；后者单独标注，不能解释为从 Raw 初始化后重新训练 Liver。所有列共用同一病例坐标和 DWI slice，显示三维 Dice 与 TP/FP/FN。

- **L01**，slice 16，现象：high-quality / boundary expansion；Dice=Raw 0.764, HCC-P-Split→Liver 0.749, B0 0.740, B1 0.740, B4 0.748.
- **L02**，slice 14，现象：lower-quality / best B recovery; additional case；Dice=Raw 0.506, HCC-P-Split→Liver 0.516, B0 0.524, B1 0.524, B4 0.548.
- **L03**，slice 15，现象：largest baseline miss; HCC model direct Liver prompt contrast; additional case；Dice=Raw 0.002, HCC-P-Split→Liver 0.291, B0 0.000, B1 0.000, B4 0.000.
- **L04**，slice 16，现象：B4 foreground suppression / possible correct-volume loss；Dice=Raw 0.818, HCC-P-Split→Liver 0.766, B0 0.776, B1 0.777, B4 0.764.
- **L05**，slice 12，现象：additional case；Dice=Raw 0.437, HCC-P-Split→Liver 0.409, B0 0.403, B1 0.403, B4 0.408.
- **L06**，slice 16，现象：additional case；Dice=Raw 0.529, HCC-P-Split→Liver 0.505, B0 0.495, B1 0.495, B4 0.475.

现有 Validation44 总体均值：B0 0.73335、B1 0.73337、B4 0.73300；与 Raw whole-liver 的历史均值接近。所选病例可展示边界外扩、缺损与漏分，也能检查 B4 的低体积是否伴随正确肝实质丢失。少量示例不能证明肝癌病灶恢复机制普遍适用于大器官。

## 图片索引与 PPT 建议

- 不确定性：优先 `01_uncertainty_comparison/validation44_montage.png`；Local 优势、PE 优势和并列例分别用 `Uxx.png` 放大。
- HCC：`02_hcc_segmentation_comparison/validation44_mask_montage.png` 展示真实掩膜；`validation44_error_montage.png` 展示 FP/FN 变化。
- 可靠区域：`03_reliable_region_analysis/train101_reliable_region_montage.png`；`R01.png` 高质量 FP/可靠前景例，`R02.png` 低质量 FN/可靠背景例。
- Liver：`04_liver_segmentation_comparison/validation44_mask_montage.png` 和对应 error montage。

普遍性结论只限可核验的 cohort-level 历史均值、缓存一致性和本报告的明确 Train101 pooled/macro 统计。图中具体形态、单病例恢复或退化都属于例子。

## 下一步最值得解决的问题

优先重做可靠性定义：以训练内交叉验证校准前景/背景错误风险，显式识别高置信 FP/FN；再报告错误覆盖率、正确 TP 保留率和更新后逐例变化。分开评估 HCC 与 whole-liver 的可靠区风险，不把局部病灶结果直接外推到大器官；冻结新策略后再用独立数据验证。

## 可复核文件

本目录含匿名 `case_metrics.csv`、`model_manifest.json` 与 `validation_checks.json`；无患者编号、源图像、GT NIfTI 或 checkpoint。图像配准来自共同 reoriented source DWI，display 使用同一切片和固定映射。

## 回放偏差核对

HCC selected-case 3D Dice 相对历史 per-case 表最大绝对差为 `0.001632`；Liver 为 `0.000168`。逐例值和差值见对应 `case_metrics.csv`。
