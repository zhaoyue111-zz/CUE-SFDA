# DWI 弱病灶恢复与同位置背景对照：真实训练样本

## 范围和来源

本导出只做方法可视化，没有启动模型前向、正式训练或 GT 评估。图像来自 WCH_MRI145 DWI 的 Train101；每个案例和 `sample_id` 都分别出现在 DWI_R、DWI_P、DWI_P-Split 三组的实际 pair training log 中。既有训练 best Validation44 Dice 为 **0.401109584**，best reload 独立评估为 **0.401081577**；本任务复用既有记录，不重新评估。

P-Split 实验：`outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001/`。DWI_R、DWI_P 和 DWI_P-Split 的配置共同指向 `outputs/voxtell_dwi_same_location_20261226/assets/hcc/raw_pairs/`；训练时没有重新选取可靠病灶。配对缓存清单 SHA-256：`1f69c233689c5aae3b8add1341cb19e5bfc13eb7bdf81036184673a5408b84d4`。使用的历史源码快照：`98b3eee2183ca28423ef3385ec76a4f03868a195b822bb993168e62afd2244b5`；数据 split SHA-256：`1e56b0567b66779827427f4b74b3424c28e9e722d0a4f11081ea4114898f4d6f`。

| 图中别名 | Train101 病例 ID | cache sample_id | α | K 体素数 | DWI_R steps | DWI_P steps | P-Split steps | 完整组合图 |
|---|---|---:|---:|---:|---|---|---|---|
| case_01 | `0008877866.nii.gz` | 0 | 0.25 | 740 | 53, 116, 259, 275, 285 | 53, 116, 259, 275, 285 | 53, 116, 259, 275, 285 | `case_01/complete_method_pair.png` |
| case_02 | `0016377191.nii.gz` | 0 | 0.25 | 1,036 | 20, 99, 178, 269, 278 | 20, 99, 178, 269, 278, 340 | 20, 99, 178, 269, 278 | `case_02/complete_method_pair.png` |
| case_03 | `0034092512.nii.gz` | 0 | 0.5 | 1,755 | 55, 170, 172, 201, 211, 287 | 55, 170, 172, 201, 211, 287, 311 | 55, 170, 172, 201, 211, 287, 311 | `case_03/complete_method_pair.png` |
| case_04 | `0017484860.nii.gz` | 0 | 0.25 | 460 | 8, 10, 191 | 8, 10, 191 | 8, 10, 191 | `case_04/complete_method_pair.png` |

## 代码定义的可靠区域与输入构造

**可靠病灶核心 K。** 冻结 raw VoxTell 主预测按 `p ≥ 0.5` 形成 3D 连通域。可靠前景 `R_fg` 来自原始实验缓存：图像视图和提示词视图的 class-aware local-Dice 不确定性按 0.2/0.8 加权（前景核 1、背景核 5），前景/背景分别以 Otsu 截点选可靠像素。对每个原始预测连通域，再与 `R_fg`、至少 3/4 提示词预测支持以及至少 6/10 图像视图支持相交，得到缓存的 supported core。它是无 GT 的固定区域。

**弱化与恢复目标。** 对受体原始训练输入 patch `x1`，历史构造函数把该连通域 `D` 置换为邻近稳定 `R_bg` 的局部背景场 `x0`：半径 12 mm 内至少 64 个稳定背景体素；按物理空间 `σ=6 mm` 做 normalized-Gaussian 背景估计，以最近 `R_bg` 残差补回匹配纹理，残差缩放限于 0.5–2；目标内权重为 1，外侧 3 mm 使用余弦羽化。弱输入是精确的线性插值 `xα = x0 + α(x1−x0)`。正式缓存从 `(0.75, 0.5, 0.25)` 中按原始响应严格顺序筛选 α 和提示词；本图显示缓存实际 α。恢复目标是在 K 上缓存的冻结 raw 原始预测概率 `p1`，使用 BCE-with-logits。目标不是 GT。

**同位置背景对照。** `x0` 与弱输入使用完全相同的受体 patch、切片和 K 坐标。背景来源是同一病例目标附近的稳定 `R_bg` 池；不存在其他病例或远处供体。该池是高斯场和最近残差的局部来源，不是把一个 donor patch 直接剪贴到目标上。图中青色显示构造函数的局部 R_bg 来源位置。

控制分支在同一个 K 上约束模型响应。对每个选中提示词，代码读取缓存 raw 分数 `s1`（原图）、`sa`（弱图）、`s0`（背景对照），令 `g_a = mean(z_a[K])−sa`、`g_0 = mean(z_0[K])−s0`、`m = 0.5(s1−sa)`；pair loss 为 `ReLU(m−(g_a−g_0)) + 2|g_0|`。因此它是“控制响应保持 raw s0 锚定，并要求弱病灶恢复响应高于背景控制”的同位置约束；**代码没有给 x0 赋一个二值背景伪标签**。

| 第一个导出样本提示词 | raw `s1` | raw 弱输入 `sa` | raw 控制 `s0` | `0.5(s1−sa)` margin |
|---|---:|---:|---:|---:|
| liver cancer | 17.403 | -25.304 | -32.906 | 21.354 |
| liver tumor | 21.772 | -19.601 | -29.690 | 20.686 |
| HCC | 15.462 | -25.661 | -32.144 | 20.562 |
| hepatocellular carcinoma | 17.237 | -23.207 | -30.671 | 20.222 |

## DWI_R、DWI_P 与 P-Split 的监督差异

- **DWI_R：** 对 `xα` 在 K 上做 raw `p1` 软目标恢复 BCE；控制输入不形成有梯度的 pair 约束。
- **DWI_P：** 保留同一恢复项，并加入上述 raw 锚定的同位置 pair loss。
- **DWI_P-Split：** 沿用 P 的恢复与 pair 目标，并将配对辅助更新路由到 dual-LoRA 的 low 路由；病例主训练仍按冻结 High/Low route 走相应分支。它不是独立重造一份样本或供体。

恢复项针对漏检恢复，控制项针对同位置背景响应；二者共享 K 和受体坐标。由此图表达的“恢复弱病灶、限制背景扩张”与真实目标一致。对照目标实际是 raw response anchor + pair margin，不应解释成逐像素背景分类监督。

## 图像和文件对应

每个 `case_0N/` 含 7 张独立 PNG 和一张组合图：

1. `01_original_dwi.png`：原始 DWI 受体图。
2. `02_raw_prediction_reliable_core.png`：原始预测连通域轮廓及可靠核心 K。
3. `03_weak_training_input.png`：从缓存 `x0` 和 exact `x1` 按缓存 α 重建的实际弱输入。
4. `04_recovery_soft_target.png`：weak input 上的缓存 raw `p1` 软目标，仅显示 K。
5. `05_local_background_source.png`：同病例局部稳定 `R_bg` 来源位置与 K。
6. `06_same_position_control_input.png`：缓存 `x0` 背景对照输入。
7. `07_control_response_supervision.png`：同一 K 的控制响应锚点和 margin 约束区域。
8. `complete_method_pair.png`：横向双分支组合图，宽度至少 3000 px。

图中的完整切片用于显示受体上下文；弱/控制面板在训练窗口覆盖处放入缓存输入，其外区域保留原始上下文，模型实际训练输入由下方 zoom 及缓存 192³ patch 确定。灰度窗宽/窗位由该病例原始 DWI 非零 ROI 的 1st/99th percentiles 固定一次，full slice 和 lesion zoom 以及所有输入面板共用。弱/控制值为 exact 训练 z-score 输入的线性逆变换，仅为物理 DWI 灰度显示，不改变输入。zoom 方框与完整切片共用受体坐标。图中未使用或展示 GT。

## 一致性校验

`validation_checks.json` 记录每个图的 pair、raw probability 和 reliability cache 哈希检查，冻结 supported-core 规则复算，历史背景构造函数复算 `x0` 的最大绝对误差、weak 线性公式与 Torch 公式差异、DWI 原图到正式训练 z-score 的误差，以及该 `(case_id, sample_id)` 在 P-Split 训练日志中的实际 step。导出中没有做模型 forward，未读取标签 GT。

## PPT 推荐

- `recommended/recommended_01_case_01.png`：α=0.25，完整亮病灶到弱输入的差异直观。
- `recommended/recommended_02_case_03.png`：核心较大且 α=0.5，便于讲解两项监督如何共享同一位置。
