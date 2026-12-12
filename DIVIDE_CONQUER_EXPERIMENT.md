# CUE-SFDA：基于两级跨模态不确定性的分治适应实验

## 0. 任务性质与执行要求

你现在需要完全接管当前 CUE-SFDA 项目的下一轮研究实验。

本任务不是代码编写任务，也不是单纯的实验规划任务，而是完整的研究实验执行任务。

你需要自主完成：

1. 阅读历史代码、配置、实验报告及原始结果。
2. 理解当前模型、数据、训练和评估流程。
3. 设计并实现下面规定的所有实验。
4. 审计实现正确性与实验公平性。
5. 进行 smoke test。
6. 调度可用 GPU，启动正式训练。
7. 持续监控训练和评估过程。
8. 自动排查错误、修复实现问题并恢复失败实验。
9. 完成全部实验的训练与评估。
10. 汇总实验结果、分析方法有效性、定位失败原因。
11. 保存代码、配置、日志、checkpoint 信息及最终实验报告。

不要在完成代码修改后停止。

不要在启动训练后停止。

不要在完成其中一个实验后停止。

不要把旧实验结果整理、代码提交、runner 启动或阶段性报告作为本任务的完成依据。

除非存在确实需要用户提供的数据、权限或外部资源，否则不要等待用户确认。

本任务的完成条件是：所有计划实验均已实际执行并完成评估，或者存在经过充分排查、具有明确证据且无法自主解决的阻塞；最终生成完整实验报告。

---

# 1. 项目背景

当前研究目标是利用图像和文本信息，对预训练的 VoxTell 进行 source-free domain adaptation，实现无标签目标域 DWI MRI 的 liver cancer 分割适应。

数据共145例：

- Train：101例。
- Test：44例。
- 使用历史固定数据划分。
- 禁止重新随机划分。
- 禁止使用源域训练数据。
- 禁止将任何 GT 用于模型训练、伪标签生成、训练样本选择、监督区域构建、梯度约束或适应决策。

当前历史参考结果：

- Zero-shot：Test Dice = 0.283426。
- P3a@300：Test Dice = 0.352465。
- 历史 N1：Test Dice = 0.377420。
- C0：Test Dice = 0.377483。
- C1：Test Dice = 0.374331。
- C1a：Test Dice = 0.352465。
- C2：Test Dice = 0.383058。

C2 是目前最高观测结果，但其 Stage1 使用历史 PE 指标，Stage2 切换为 Local Dice 指标，同时 Image-level 只负责病例采样，没有实现真正的差异化训练。

之前 S1、S2、S3 在训练后期出现明显性能下降，表现为 Recall 上升、Precision 下降和假阳性大量增加。

本轮研究重点不是重新设计不确定性指标，而是：

**固定已验证的两级不确定性指标，研究如何对不同质量病例及其不同置信度像素进行差异化学习，并建立高、低质量病例之间的协同适应机制。**

---

# 2. 开始前的代码和结果审计

优先阅读以下内容及其实际关联代码：

- `PROJECT_STATUS.md`
- 历史 P3a 和 N1 训练实现
- `analysis/hierarchical_uncertainty/`
- `analysis/hierarchical_cross_modal_dice/`
- `analysis/hierarchical_dice_self_training/`
- `configs/101_44_fair_rerun/`
- `outputs/101_44_fair_rerun/summary/`
- `outputs/101_44_fair_rerun/migrated_positive/`
- C0、C1、C1a、C2 的实际训练入口及缓存构建流程。

重点核查：

1. Global Pairwise Dice 的实际计算方式。
2. Class-aware Local Dice 1×5 的实际计算方式。
3. Image-level 与 Pixel-level 中 Image/Prompt 融合权重的真实含义。
4. 高低质量病例划分逻辑及空预测处理。
5. Otsu 前景、背景分别划分的实现。
6. N1 的可靠区域监督、FN/FP 候选投票、筛选及方向性 loss。
7. N1 是否依赖 P3a checkpoint、P3a mask 或其他历史缓存。
8. reliable foreground patch gate 对低置信像素训练的限制。
9. 梯度计算、AMP、gradient clipping、optimizer、EMA 和 LoRA 更新流程。
10. Test44 评估与 GT audit 是否严格独立于训练决策。

不能仅依据 YAML 文件中的描述判断实验行为，必须检查实际运行代码。

尤其注意之前训练存在以下潜在问题：

- 空预测病例没有有效梯度。
- 全部 patch 被跳过。
- optimizer step 次数与名义 iteration 数不一致。
- 低置信 loss 实际被 patch gate 禁用。
- 可靠背景在训练后期被大量破坏。
- 迁移实验的 checkpoint 与缓存来源不匹配。

输出审计报告：

`outputs/divide_conquer/audit/INITIAL_AUDIT.md`

审计完成后立即继续实现，不要停止。

---

# 3. 固定两级不确定性评估

本轮所有实验必须统一使用以下指标。

## 3.1 Image-level

使用之前已经验证的 Global Pairwise Dice consistency。

融合权重：

Image : Prompt = 8 : 2。

沿用现有高低质量病例划分方法。

空预测病例不能仅因为多视图预测一致就被划分为高质量。

优先复用历史 C2 中已经实现的可靠质量划分逻辑，但必须使用本轮预训练 VoxTell 对应的预测及缓存，不得错误复用其他 checkpoint 的缓存。

记录每个病例：

- Image consistency。
- Prompt consistency。
- 融合质量分数。
- Quality rank。
- 高低质量分组。
- 原始预测是否为空。
- 预测前景体积。

## 3.2 Pixel-level

使用之前已经验证的：

Class-aware Local Dice 1×5。

Image : Prompt = 2 : 8。

复用现有实现，不要另行设计新的 Dice consistency 公式。

使用之前的类别感知 Otsu 方法，将病例内像素划分为可靠区域 R 和不可靠区域 U。

进一步区分：

- R_FG：高置信前景。
- R_BG：高置信背景。
- U_FG：低置信预测前景。
- U_BG：低置信预测背景。

本轮从训练开始到训练结束均使用同一个 Pixel-level 指标。

禁止 Stage1 使用 PE，Stage2 切换为 Local Dice。

## 3.3 四类分治区域

基于病例级与像素级划分，形成：

- A：高质量病例 × 高置信像素。
- B：高质量病例 × 低置信像素。
- C：低质量病例 × 高置信像素。
- D：低质量病例 × 低置信像素。

本轮创新集中在四类区域如何产生监督，以及高低质量病例如何协同更新模型。

## 3.4 缓存与质量划分公平性

第一轮正式对比采用统一的初始病例质量分组和共同的多视图生成规则。

默认固定病例级分组，避免不同实验动态改变高低质量病例构成，导致无法进行有效消融。

像素级缓存刷新规则必须在训练前确定。

如果使用周期性刷新：

- 所有对应实验采用相同的刷新周期。
- 使用各自当前模型生成预测。
- 保持指标、扰动类型、prompt 集合及候选生成规则不变。
- 记录每次缓存对应的 checkpoint、hash 和实验名称。

禁止跨实验混用已经变化的模型所产生的缓存。

---

# 4. 共同训练设置

所有实验采用：

- Train101 / Test44。
- 初始权重为原始预训练 VoxTell。
- 固定 prompt：`liver cancer`。
- 复用历史图像扰动及文本扰动配置。
- 复用历史 N1 的 LoRA 参数更新位置。
- 默认 learning rate = 1e-5。
- 默认 seed = 42。
- 默认高低质量病例采样概率为75%和25%。
- 相同的推理方式、滑窗配置、预测阈值及后处理。
- 相同的评估频率和最大训练预算。

优先采用历史已经验证过的配置，不进行无目的的超参数搜索。

本轮首先测试从预训练 VoxTell 开始的单阶段联合适应，不加载 P3a@300。

建议初始最大训练预算为600 global iterations，每30 iterations保存 checkpoint 并评估。

如果经过实现检查发现 N1 的低置信候选机制无法直接从原始预训练 VoxTell 使用，必须重构其缓存生成流程，使其可以在当前模型上独立工作，而不是偷偷加载旧 P3a。

如果单阶段方法出现普遍训练不稳定，允许额外尝试统一 Local Dice warm-up。

Warm-up 要求：

- 使用相同的 Local Dice 指标。
- 仅使用可靠区域进行初始化学习。
- 所有相关对照组共享相同 warm-up checkpoint。
- 单阶段结果和 warm-up 结果必须分开记录。
- 不允许只给表现不好的方法额外训练机会而不设置相应对照。

---

# 5. 正式实验设计

## D0：两级不确定性无差异训练基线

名称：

`D0_UNIFIED_N1`

采用：

- Image-level Global Pairwise Dice，8:2。
- Pixel-level Class-aware Local Dice，2:8。
- High75 / Low25 病例采样。
- 所有病例采用完全相同的监督机制。

高质量病例：

L_H = L_reliable + L_FN + L_FP

低质量病例：

L_L = L_reliable + L_FN + L_FP

其中：

- L_reliable 复用历史 N1 高置信区域 Balanced BCE + Dice。
- L_FN 和 L_FP 复用历史 N1 的候选生成和方向性监督。

D0 不进行差异化监督。

它是后续分治实验的直接对照。

额外运行一个 D0_uniform 对照，仅关闭病例质量采样，其他内容完全一致，用于分离病例级采样本身的作用。

---

## D1：基础分治训练

名称：

`D1_BASIC_DIVIDE_CONQUER`

与 D0 保持完全相同的初始化、指标、采样方式和训练预算。

唯一区别为：

高质量病例：

L_H = L_reliable

低质量病例：

L_L = L_reliable + L_FN + L_FP

即：

- A：强伪标签监督。
- B：忽略，不施加方向性纠正。
- C：可靠区域伪标签监督。
- D：FN/FP 方向性纠正。

目的：

验证是否应该将低置信区域纠正主要用于低质量病例，避免对高质量病例进行不必要的错误修改。

重点比较：

D1 vs D0。

同时分析高质量病例性能保持情况与低质量病例改善情况。

---

## D2：层级条件下的像素监督

名称：

`D2_QUALITY_CONDITIONED_SUPERVISION`

本实验实现真正的病例质量条件下的像素监督权限控制。

高质量病例：

- A：沿用可靠区域 BCE + Dice。
- B：使用弱监督或保守的多视图一致性监督。
- 禁止将无充分证据的低置信区域直接硬标注为前景或背景。

低质量病例：

- C 中可靠前景：保留有效伪标签监督。
- C 中可靠背景：进行选择性监督。
- D：沿用 N1 的 FN/FP 候选及方向性纠正。

核心要求：

不能仅根据 Pixel-level consistency 高就无条件相信低质量病例中的全部背景像素。

利用现有多视图 FN 候选及其空间邻域，对可能存在漏检证据的背景区域取消或减弱背景监督。

具体实现建议：

1. 保持 R_FG 监督。
2. 对 R_BG 构建背景监督保护掩码。
3. 对存在充分前景证据的 FN 候选及其邻域，禁止可靠背景 loss 与 FN correction loss 产生直接矛盾。
4. 其他可靠背景保留正常监督。
5. 不进行无证据的全图前景扩张。

默认弱一致性监督权重为0.1，作为待验证的初始值，而非经验最优值。

空间邻域优先复用项目既有邻域参数，并记录实际物理尺度，避免各向异性 MRI 中不合理的体素膨胀。

同时运行两个必要的细粒度消融：

- D2a：只增加高质量病例 B 区域的弱监督。
- D2b：只增加低质量病例 C 区域的选择性监督。

最终 D2 同时包含两者。

目的：

区分 D2 的改进来自哪一项，而不是将全部操作混合后直接宣称层级监督有效。

---

## D3：可靠知识引导的梯度约束

名称：

`D3_RELIABLE_GRADIENT_GUIDANCE`

基于 D2，增加高质量病例对低质量病例参数更新的非对称约束。

在一次联合优化中分别获得：

g_H = 高质量病例中高置信像素监督产生的梯度。

g_L = 低质量病例适应产生的梯度。

计算梯度内积：

dot = g_H · g_L

如果 dot >= 0：

保持 g_L 不变。

如果 dot < 0：

g_L_projected = g_L - dot / (||g_H||² + eps) × g_H

最终梯度：

g = g_H + λ × g_L_projected

默认 λ = 1。

高质量病例梯度作为受保护的参考方向。

禁止反向投影或削弱高质量参考梯度。

如果 g_H 的模长过小，应安全跳过投影，避免数值不稳定。

实现注意事项：

- 仅对需要更新的 LoRA 参数计算梯度。
- 正确处理 AMP unscale。
- 正确处理 gradient accumulation。
- 投影完成后再进行 gradient clipping。
- 不得意外对冻结参数进行反向传播。
- 不能要求同时保留两个完整3D图像的计算图。
- 可采用顺序前向和反向传播，缓存 LoRA 梯度以节省显存。

必须增加：

`D3_CONTROL_PAIRED_NO_PROJECTION`

该对照使用完全相同的高低质量病例配对、梯度累积方式、有效样本数量和优化次数，但不进行梯度投影。

需要避免把 D3 的收益错误归因于梯度投影，实际上却来自 batch composition 或训练预算变化。

记录：

- Gradient cosine similarity。
- 梯度冲突发生频率。
- 高低质量梯度范数。
- 投影前后梯度范数。
- 投影修正幅度。
- 实际 optimizer step 数量。
- GPU 峰值显存。
- 单次更新耗时。

分析梯度约束是否真的减少了高质量病例退化和新增 FP。

不能把梯度内积非负解释为真实 Dice 必然提高。

---

## D4：公共知识与纠错知识解耦的双 LoRA

名称：

`D4_DUAL_LORA`

在冻结的 VoxTell 基础模型上构建两个 LoRA 模块：

- Shared/Reliable LoRA：学习高质量病例中的可靠目标域知识。
- Correction LoRA：学习低质量病例中的纠错知识。

高质量病例前向：

Base VoxTell + Shared LoRA。

低质量病例前向：

Base VoxTell + Shared LoRA + Correction LoRA。

训练规则：

1. 高质量病例更新 Shared LoRA。
2. 低质量病例冻结 Shared LoRA，只更新 Correction LoRA。
3. 高质量病例不可被 Correction LoRA 直接修改。
4. 低质量分支采用 D2 对应的像素监督方式。
5. 基础 VoxTell 参数保持冻结。

优先复用现有 LoRA 实现，避免引入完整模型复制。

需要测试：

- Shared-only 推理。
- Shared + Correction 推理。
- Image-level quality routed 推理。

测试病例的分支路由：

- 使用已经固定的 Image-level 指标。
- 路由阈值由训练集确定。
- 不得使用 Test44 GT。
- 不得根据测试集 Dice 选择某个病例使用哪个 adapter。
- 不得使用 Test44 整体排名决定高低质量划分。

额外记录：

- 两个 LoRA 的实际参数量。
- 分别更新次数。
- 推理额外耗时。
- 质量路由对性能的影响。
- 高低质量病例各自的表现。

如果双 LoRA 总参数量增加，增加相近总参数量的单 LoRA 对照，排除模型容量增加带来的混淆。

目的：

验证可靠知识和纠错知识的参数隔离是否可以缓解模型漂移。

---

## D5：分层课程学习

名称：

`D5_HIERARCHICAL_CURRICULUM`

基于 D2，加入分层课程学习。

基本原则：

- A 区域可靠知识学习贯穿整个训练过程。
- B 区域保守监督逐渐加强。
- C 区域选择性监督逐渐加强。
- D 区域错误纠正从弱到强。
- 不改变不确定性指标本身。

初始实现采用简单、可复现的固定课程调度。

设 t 为归一化训练进度，范围0到1。

建议：

w_A(t) = 1

w_B(t) = 0.1 × (0.2 + 0.8t)

w_C(t) = 0.25 + 0.75t

w_D(t) = min(1, max(0, (t - 0.1) / 0.4))

其中：

- A 使用可靠区域监督。
- B 使用 D2 的弱一致性监督。
- C 使用 D2 的选择性可靠区域监督。
- D 使用 D2 的定向纠正监督。

上述调度只是本轮预先定义的初始实验配置，不代表已经证明最优。

D5 不引入额外的动态指标或新的不确定性公式。

记录各阶段真实监督权重、候选区域数量、梯度贡献和优化步数。

重点分析：

- 是否减少训练后期假阳性膨胀。
- 是否延迟或避免模型坍塌。
- 是否扩大高性能 checkpoint 的稳定区间。
- 是否只是延迟了模型退化，而没有真正提高性能。

---

## D6：协同分治完整模型

名称：

`D6_COLLABORATIVE_DIVIDE_CONQUER`

组合：

- D2 的层级条件监督。
- D3 的高质量知识梯度约束。
- D5 的分层课程学习。

采用统一的共享 VoxTell LoRA。

D6 必须在 D2、D3、D5 已经通过正确性检查之后运行。

即使单独模块没有带来明显提升，也允许完成一次预先规定的组合实验，验证是否存在互补性。

不允许无限制尝试任意模块组合。

如果 D4 有明显优势，可以额外运行一次 D4 + D5 组合，但必须作为探索性扩展实验单独记录。

---

# 6. 空预测与低置信候选的特别审计

本轮必须重点处理之前 N1 中低质量病例可能没有有效训练信号的问题。

检查：

- 原始预测为空。
- 多视图预测为空。
- 存在 FN 候选，但不存在可靠前景。
- 所有 patch 因前景 gate 被跳过。
- 候选区域存在，但没有真实 optimizer 更新。

主实验首先保留统一的历史 gate 规则，以保证消融可解释。

额外增加一个 D2 的分支：

`D2_INDEPENDENT_FN_GATE`

仅针对存在充分多视图前景证据的 FN 候选，允许在不存在可靠前景 patch 时执行低置信 FN correction。

必须具备多视图候选证据。

所有视图均没有任何有效病灶证据的病例，不能凭空生成伪前景。

该机制单独消融，不得偷偷加入所有实验。

记录 gate 修改前后：

- 有效训练病例数。
- 空预测病例数。
- FN-only 更新次数。
- 恢复有效前景的病例数。
- 新增 FP 数量。
- 小病灶病例 Dice 变化。

---

# 7. 实验评估与结果选择

## 7.1 必须计算的指标

针对 Train101、Test44 分别汇报：

- Dice。
- mIoU。
- Precision。
- Recall。
- HD95。
- ASD。
- Empty prediction cases。
- Predicted foreground volume。

距离指标必须同时报告：

- 有效病例数量。
- 无穷大距离病例数量。
- 无效病例数量。

不能通过简单排除大量空预测病例制造距离指标改善的假象。

## 7.2 训练过程中最好结果

本轮探索阶段主要关心每种方法实际能够达到的最高观测 Dice。

不要求所有方法的最好结果出现在相同 iteration。

对于每个实验，保存：

- Train Dice 最大值及对应 checkpoint。
- Test Dice 最大值及对应 checkpoint。
- 最好 Test Dice 对应的完整 Train/Test 指标。
- 最终 checkpoint 指标。
- 完整训练曲线。

注意：

所有基于 Test44 GT 搜索得到的最高值必须标注为 `test-selected exploratory peak`。

它可以用于分析方法潜力，但不能表述为独立测试性能或理论上限。

禁止根据 Test44 结果不断修改配置、无限搜索超参数或提前停止训练。

所有必做实验及其配置必须在读取本轮 Test44 结果之前确定。

另外保存固定预算结果及无标签模型选择结果作为补充。

如果存在独立开发验证集，可以采用统一验证选择规则，但不得将已反复使用的 Test44 描述为新的独立验证。

## 7.3 病例级分析

必须沿用初始 Image-level 划分，对高质量和低质量病例分别统计。

同时基于原始 zero-shot GT 指标，仅在离线评估中按照以下区间分析：

- Dice 0–0.1。
- Dice 0.1–0.5。
- Dice 0.5–0.8。
- Dice 0.8–1.0。
- 原始空预测病例。
- 不同 GT 病灶体积分组。

统计：

- Mean Dice improvement。
- Median Dice improvement。
- 改善病例数量。
- 退化病例数量。
- 基本不变病例数量。
- 高质量病例被破坏的比例。
- 低质量病例改善的比例。

近零 Dice 变化需要设置合理的数值容差，避免将浮点误差统计为真实改善。

## 7.4 像素级分析

针对 A、B、C、D 四类区域分别统计：

- TP、FP、TN、FN。
- 恢复原始 FN 的数量和比例。
- 去除原始 FP 的数量和比例。
- 原始正确前景被破坏的数量和比例。
- 原始正确背景被破坏的数量和比例。
- 真实监督候选覆盖率。
- FN/FP 候选的实际正确率。
- 高低置信监督区域大小。

跨实验比较时，同时使用共同初始参考掩码进行评估，避免由于不同方法区域定义变化而直接比较不可比的 TP/FP 数量。

特别关注：

D3 的梯度约束是否减少可靠知识破坏。

D4 的参数隔离是否提高高质量病例稳定性。

D5 的课程学习是否减少训练后期的 FP 扩张。

---

# 8. 自动执行和 GPU 调度

你需要负责真正运行所有实验。

首先检查：

- 当前 GPU 数量、利用率和可用显存。
- 系统物理内存和 swap。
- 磁盘剩余空间。
- 当前运行的其他用户任务。
- Python/Conda 环境。
- VoxTell 与文本编码器本地路径。

禁止终止无关进程。

根据实际资源情况决定并行实验数量。

考虑到3D VoxTell 的内存消耗，不要只根据 GPU 数量盲目并行。

创建独立于 Codex 生命周期的实验 runner，例如：

`scripts/run_divide_conquer_suite.sh`

或者更可靠的 Python 实验调度器。

要求：

1. 自动分配空闲 GPU。
2. 自动管理实验依赖关系。
3. 自动记录 stdout/stderr。
4. 支持 checkpoint resume。
5. 支持已完成实验自动跳过。
6. 单个实验失败不影响其他无依赖实验。
7. 自动进行有限次数的异常重试。
8. 不允许无限重复执行同一个失败命令。
9. 支持中断后的整个 suite resume。
10. 每个实验生成独立 status 文件。

使用 nohup、tmux 或其他经过验证的独立进程方式启动 runner。

runner 不应依赖 Codex 的临时工具子进程持续存活。

验证：

- Runner PID。
- 真实 Python 训练进程。
- GPU 显存占用。
- 训练日志持续更新。
- checkpoint 实际生成。

但验证 runner 成功启动后，Codex 不能宣布任务完成。

必须继续负责监控、分析错误、修复和后续实验执行。

不允许仅提供命令让用户手动运行。

---

# 9. 正确性测试与异常恢复

正式训练前至少进行以下 smoke test：

- 101/44 数据划分正确。
- 所有训练病例和测试病例无交叉。
- 无 GT 参与适应决策。
- 不确定性指标数值合理。
- 两类病例的实际 loss 分支不同。
- 可靠区域和不可靠区域掩码正确。
- 各种 loss 具有预期的有效梯度。
- 不同实验使用预期的 LoRA 参数。
- D3 投影方向与公式一致。
- D4 不存在错误的 adapter 更新。
- D5 的监督权重按计划变化。
- 空候选、空前景、零梯度、NaN、Inf 均能够安全处理。

针对梯度投影，必须构建人工梯度单元测试。

针对双 LoRA，必须验证低质量病例更新前后 Shared LoRA 参数保持不变。

针对课程学习，必须验证训练起点、中点和终点的实际权重。

正式训练发生异常时：

1. 判断是否属于实现错误、环境错误、显存不足、缓存错误或真实方法失效。
2. 对实现错误自主修复。
3. 从合法 checkpoint 恢复，或重新运行受影响实验。
4. 在日志中记录修复前后差异。
5. 如果修复改变了共同训练协议，重新执行受影响的公平对照组。
6. 不得通过删除失败结果掩盖问题。

如果方法本身导致模型性能下降，但实现正确，则保留负结果，不要为了提高 Dice 任意改变方法定义。

---

# 10. 输出文件与报告

所有新实验输出至：

`outputs/divide_conquer/`

建议结构：

- audit/
- configs/
- shared_cache/
- D0_UNIFIED_N1/
- D0_uniform/
- D1_BASIC_DIVIDE_CONQUER/
- D2_QUALITY_CONDITIONED_SUPERVISION/
- D2a/
- D2b/
- D2_INDEPENDENT_FN_GATE/
- D3_RELIABLE_GRADIENT_GUIDANCE/
- D3_CONTROL_PAIRED_NO_PROJECTION/
- D4_DUAL_LORA/
- D4_capacity_control/
- D5_HIERARCHICAL_CURRICULUM/
- D6_COLLABORATIVE_DIVIDE_CONQUER/
- summary/

每个实验保存：

- resolved_config.yaml
- experiment_contract.json
- command.txt
- git_commit.txt
- status.json
- training.log
- training_curve.csv
- training_summary.json
- metrics_per_case.csv
- metrics_summary.csv
- best_observed_checkpoint.json
- regional_gt_audit.csv
- regional_gt_summary.csv

汇总目录必须生成：

- `EXPERIMENT_MATRIX.csv`
- `ALL_RESULTS.csv`
- `BEST_OBSERVED_RESULTS.csv`
- `FIXED_BUDGET_RESULTS.csv`
- `ABLATION_RESULTS.csv`
- `HIGH_LOW_CASE_RESULTS.csv`
- `PIXEL_REGION_RESULTS.csv`
- `PAIRED_CASE_DELTAS.csv`
- `FAILURE_LOG.md`
- `BUGFIX_LOG.md`
- `FINAL_REPORT.md`
- `PROJECT_STATUS.md`

生成以下图表：

1. 所有实验最高观测 Dice 对比图。
2. Dice、Precision、Recall 完整训练曲线。
3. 高低质量病例分组 Dice 对比。
4. 不同初始 Dice 区间的性能变化。
5. TP/FP/FN 恢复和破坏数量对比。
6. 高质量病例知识保护分析。
7. D3 梯度冲突与投影统计。
8. D4 不同 adapter 推理结果。
9. D5 课程学习与训练稳定性分析。
10. 具有代表性的真实病例分割可视化。

最终报告重点回答：

- 基础分治是否优于无差异训练？
- 病例质量条件监督是否有效？
- 高质量病例的低置信区域是否值得学习？
- 低质量病例的可靠背景是否需要额外保护？
- 高质量梯度约束是否有效？
- 双 LoRA 是否优于共享 LoRA？
- 课程学习是否减少后期退化？
- 哪些模块具有互补性？
- 空预测病例是否获得了有效恢复？
- 哪种方法真正超过历史 N1 的0.377420？
- 哪种方法达到或超过 C2 的0.383058？
- 哪些方法值得作为论文最终方案？
- 哪些方法虽然创新性较强，但实际上没有效果？

所有结论必须依据真实实验结果。

不要默认 Proposed 方法一定更好。

---

# 11. 持久化状态与 Codex 中断恢复

创建：

`DIVIDE_CONQUER_PROGRESS.md`

以及机器可读的：

`outputs/divide_conquer/suite_status.json`

持续保存：

- 已完成任务。
- 正在运行的任务。
- GPU 编号。
- PID。
- 当前 iteration。
- checkpoint 路径。
- 尚未执行的任务。
- 失败原因。
- 已实施的修复。
- 后续执行顺序。

Codex 恢复会话后，必须首先读取这些文件，重新检查实际训练进程、日志和 checkpoint 状态，然后从未完成任务继续执行。

不能只依赖聊天上下文判断进度。

即使 Codex 会话因为额度限制或连接中断而暂时停止，独立 runner 也应能够继续执行已经实现的实验计划。

不要假设 Codex 额度恢复后会自动重新启动。如果恢复会话，需要基于持久化状态自动接管尚未完成的部分。

---

# 12. 最终完成标准

以下条件全部满足后才可以宣布本轮任务完成：

- 所有必做实验已完成，或具有经过审计的明确阻塞记录。
- 所有实验均有真实训练日志和 checkpoint 证据。
- 所有实验均完成规定的 Train101/Test44 评估。
- 所有最高观测 Test Dice 及其 checkpoint 已汇总。
- 所有必要消融已完成。
- 所有失败实验已记录失败原因。
- 所有图表及病例级、像素级分析已生成。
- 已与历史 N1 和 C2 进行完整比较。
- 已生成最终方法推荐及后续研究建议。
- 已保存可复现的完整代码和配置。
- Git 中记录本轮相关代码修改，不覆盖历史实验，不提交原始患者数据、模型大文件或敏感信息。

如果所有新方法均未超过历史最优，也必须如实汇报，这仍然是有效研究结果。

完成上述条件之前，不要停止在阶段性总结。

现在立即开始审计、实现、测试和正式训练，并持续执行直到整个实验计划结束。