DWI 肝癌 CUE-SFDA：先复现提点基线，再抑制低质更新造成的退化
目标与固定事实
任务是提升 WCH_MRI145 的 DWI 肝癌分割。101 例为无标签适配集，44 例虽命名为 test，实际为本轮验证集，可用于调参、选 checkpoint 和 early stopping。使用固定的多文本提示集合 [liver cancer, liver tumor, HCC, hepatocellular carcinoma]，其中 liver cancer 只是标准提示，绝不能退化为单文本训练或单文本质量评估。固定 192³ patch、原 VoxTell 预训练权重、seed 42、LoRA rank 8、学习率 1e-5、教师 EMA 0.99 且每 100 步更新。主模型和回退模型均为 gpt-6-sol，推理强度为 medium。当前实现以 Git 分支 `cross-modal-consensus-reconstruction` 为准。新增比较组从原始 VoxTell 权重按本流程建立 P3a 初始化；只有显式绑定且校验通过的本轮 checkpoint 才可续训。

以已确认的历史结果为目标线，但不要把不同协议混在一起。P3a-300 的 Test44 Dice 为 0.3525，S1-450 为 0.3628，N1-450 为 0.3774。上次 C2 的 Test44 最好 Dice 为 0.38306，发生在第 480 步，是当前提点目标。C2 使用 image-level 图像与 prompt 质量融合，权重 image:prompt=8:2。K0–K6 的共同初始化在 Fit81/Val20 第 180 步约为 0.476，并不等同于 Test44 成绩。其后 K1、K3_R3、K3_R5、K5_R3、K5_R5 的内部峰值仅为 0.437196、0.429703、0.425608、0.428464、0.424491，并且都出现前景扩张和 Precision 下降。当前 Git 中 CSS 的最佳 Dice 约 0.3358，逐体素置信度加权也退化，均不可作为主线。
第一阶段：重新建立可提点的 C2 基线
先审查当前仓库，只修复会改变实验正确性或阻止运行的问题。重点检查 101/44 split 和标签边界、VoxTell teacher 与 student 的 LoRA 开关、滑窗 patch 与伪标签的空间对齐、有效 patch 的损失归一化、EMA、优化器中实际可训练参数，以及 checkpoint 保存和恢复。保留必要的 shape、有限数值和一次保存恢复检查，不增加大规模兼容层、重复防御代码或无关重构。

从原始 VoxTell 权重重新跑 P3a-300，使用其预测重新生成 N1 所需的 FN/FP 候选。保留 N1 已验证的 R0/U0、多文本至少 2/3 投票、证据强度、Otsu 和 Directional BCE。C2 的每次质量计算都必须同时保留图像多增强和文本多增强。图像质量来自同一标准提示在多图像增强 view 间的一致性，文本质量来自同一图像在四个文本提示下的预测一致性或投票证据，二者在 image:prompt=8:2 下融合为病例质量和后续路由依据。文本提示在候选、质量计算、伪标签构造和锚点缓存中使用完全相同的集合与顺序。再重建 C2，并确保同一多文本伪标签定义贯穿整个训练，不重现以前“第一阶段 PE、第二阶段 Local Dice”混用的情况。若仓库无法找回某个 C2 参数，使用 N1 已知参数作为默认值，写入 reconstruction_assumptions.md，并在结果名称中标为 reconstructed C2。先跑 120 步确认四个文本 embedding、各提示预测、2/3 投票、图像/文本质量及 8:2 融合均实际生效，再跑到全局第 1000 步。每 30 步评估验证集，保存第 180、300、450、480、600、1000 步指标和最佳 checkpoint。只有 C2-repro 在 44 例验证集达到或接近 0.3774，才进入下一阶段；若低于此值，优先修复复现差异，不引入新方法。
第二阶段：唯一的主提点改动
K 系列的核心问题是后续低质 C/D 更新破坏了已经较好的 A/B 高质量预测，因此本轮不继续增加 R6、R7 或新的参考检索方法。实现“高质量锚点回放损失”。从 C2-repro 的 101 例适配集中，按既有 8:2 图文融合质量划分固定选择 A/B 高质量、非空且有效 patch 的锚点池，冻结 C2-repro 最佳 checkpoint，预先缓存这些锚点的多文本融合 teacher 概率图。缓存目标必须来自四个文本提示的 C2 伪标签，不能仅用 liver cancer 的单提示概率。每个低质 C/D 更新步额外采样一个锚点 patch，当前 student 对锚点的多文本融合概率为 \hat p，冻结 C2 teacher 概率为 p_anchor，计算 L_anchor = BCE(\hat p,p_anchor) + SoftDice(\hat p,p_anchor)。总损失为 L = L_C2 + lambda_anchor * L_anchor。锚点 teacher、缓存概率和锚点选择均停止梯度，只有现有 LoRA/文本适配参数更新。高质量 A/B 正常更新时保持原 C2 损失，不额外添加锚点项。

该改动的目的不是让锚点变得更好，而是在 C/D 学习可能修复漏检时，限制全局文本/LoRA 更新把 A/B 的可靠前景扩大成假阳性。记录每次 C/D 更新的原损失、锚点损失、C/D 梯度范数、锚点前景体积变化、A/B 与 C/D 的 44 例子组 Dice、Precision、Recall。锚点池只基于适配图像和冻结 C2 的质量信号构建，不能读取 101 例标签。
最小消融与决策
先完整跑 C2-repro 作为 B0。随后只做 B1，即 B0 加高质量锚点回放，短程 180 步比较 lambda_anchor=0.05 与 0.10（全局第 300 至 480 步），以 44 例验证集 Dice 为主，并拒绝明显 Precision 降而 Recall 无实质改善的设置。选择一个权重完整训练至全局第 1000 步。B0 与 B1 使用相同初始化、seed、采样顺序、迭代数、验证频率和推理设置。若 B1 在 44 例上超过 B0 且最佳 Dice 高于 0.38306，补跑一个 lambda_anchor=0 的同配置消融至第 1000 步作为移除验证，并将 B0、B1、移除项形成闭环。若 B1 没有改善，停止该路线，不通过继续堆叠模块掩盖负结果。

R1 普通随机、R2 高质随机、R3 多样性语义、R4 全局视觉、R5 局部 FG/BG 检索均不进入本轮训练。仅在 B0 训练后对固定的高质量 reference 库做一次离线诊断，统计每类参考与目标的特征互补性、与伪标签正确性的一致性和错误覆盖率。该诊断用于判断未来是否值得恢复 mask-embedding/reference 路线，不能成为延迟 B1 或调节 B1 的依据。
交付与项目管理
项目名为 cue-sfda-dwi-liver-cancer。每次运行创建唯一实验 ID，保存解析后的 YAML、Git SHA、数据 split hash、原始 VoxTell 权重路径和 hash、随机种子、日志、曲线、checkpoint 元数据和逐病例 Test44 指标。共享数据、VoxTell 权重和代码版本，不复制完整项目。最终输出一页结果表，至少包含 B0、B1、必要时的移除项，及 Dice、mIoU、Precision、Recall、HD95、ASD、空预测数、前景体积和逐病例 Dice 差异。报告最佳配置与一条可复现命令，并明确说明是否超过 0.38306。

当前执行范围：仅按本文件前述 P3a → B0 → B1 流程。旧 K/R 参考实验矩阵已归档到 [task_history.md](task_history.md)，不作为当前调度要求。
