# Codex 完整任务：迁移 Liver Cancer 0.4011 方法，开展 Whole Liver 五组改进实验

## 0. 总目标

在 CUE-SFDA 项目中，以历史 Liver Cancer 最佳实验 `DWI_P_Split` 为方法基础，重新实现 Whole Liver 适配，并完成全部实验、分析、结果保存、Git 提交和邮件通知。

历史依据：

- Git commit：`602f2a37908df57f294d883cefe31cd08ddabece`
- Liver Cancer Validation44 Best Dice：约 `0.40111`
- 历史实验：`DWI_P_Split`
- 当前 Whole Liver 最佳结果：`0.741073`
- 当前最佳 Prompt：`complete liver`
- 原始 VoxTell Zero-shot：`complete liver` 为 `0.740529`

目标：在 Validation44 上争取超过 `0.76`，同时保持合理的病例级性能和稳定性。

注意：0.76 是研究目标，不允许通过修改标签、筛选病例、测试集泄漏或逐病例调阈值实现。

本任务要求实际完成所有代码修改、检查和训练，不是只写代码或生成启动脚本。

---

## 1. 第一阶段：恢复历史最佳代码

首先检查 Git 历史、实验配置和运行日志。

必须找到并读取：

1. 历史 `DWI_P_Split` 的训练入口。
2. 对应的模型构建和双 LoRA 实现。
3. High/Low 分支的训练与更新逻辑。
4. 多 Prompt 文本增强逻辑。
5. 高低质量病例及像素的划分方式。
6. 伪标签生成和筛选方式。
7. 优化器、学习率调度、梯度处理和 EMA。
8. 验证、best checkpoint 保存和恢复机制。
9. 历史 Train101、Validation44 数据划分。
10. 历史最佳 checkpoint 对应的实际配置。

以历史运行时的实际代码和配置为准，不要只看 Git commit 或 README。

### 重要约束

Whole Liver 采用历史 Liver Cancer 的完整核心训练框架：

- 同样的 VoxTell 模型构建方式。
- 同样的 Dual-LoRA 结构。
- 同样的 High/Low 分支设计。
- 同样的高低质量更新逻辑。
- 同样的多 Prompt 增强机制。
- 同样的伪标签可靠性处理框架。
- 同样的优化器和训练循环主体。
- 同样的 checkpoint 管理及验证流程。

允许根据 Whole Liver 的前景体积和器官边界特性，修改局部监督目标和参数。

不要直接复制 Liver Cancer 的所有损失权重，也不要将肝癌 LoRA checkpoint 用作 Whole Liver 初始化。

**所有 Whole Liver 实验均从原始 VoxTell 预训练权重独立初始化。**

先生成一份简短的代码迁移审计报告，逐项列出历史实现、Whole Liver 对应实现及差异。

如果发现历史 Dual-LoRA 核心机制没有成功迁移，必须先修复，不得直接进入实验阶段。

---

## 2. 第二阶段：固定数据和 Prompt

数据：

- 数据集：WCH_MRI145
- 序列：DWI
- Train101：无标签适配数据
- Validation44：开发和模型选择
- 任务：Whole Liver 二分类分割
- GT：必须使用 `DWI/liver`，核对前景标签值为1。
- 禁止将肝癌标签作为 Liver GT。

文本提示：

首轮使用以下三个主要表达：

1. `liver`
2. `whole liver`
3. `complete liver`

根据历史 Liver Cancer 多文本增强机制，实现文本采样和增强。

另外保留 `entire liver` 作为可选对照，不强制参与每次训练。

不再优先使用 `hepatic organ`，因为本轮实测 Mean Dice 只有0.720807。

Prompt 使用必须与 VoxTell 原有文本编码流程一致，检查是否存在 embedding cache，并保证缓存与文本内容一一对应。

不得使用不受控的随机 Prompt 替换。

---

## 3. 第三阶段：设计五组递进实验

所有实验保持同一套历史 Liver Cancer 核心训练框架。

### B0：完整方法迁移基线

目的：首先验证原始 Liver Cancer 方法能否迁移到 Whole Liver。

要求：

- 恢复原始 Dual-LoRA。
- 恢复 High/Low 双分支。
- 恢复原始多 Prompt 训练逻辑。
- 恢复原始伪标签筛选和更新机制。
- 不增加 Whole Liver 新模块。
- 仅替换任务类别、GT 定义和对应文本提示。

这是最重要的对照实验。

必须记录与历史 Liver Cancer 方法相比，哪些参数保持不变，哪些因任务不同而必须改变。

### B1：Whole Liver 多 Prompt 可靠性改进

在 B0 基础上，仅增加多 Prompt 预测可靠性处理。

利用 `liver`、`whole liver`、`complete liver` 的预测差异：

- 高一致性区域作为高可靠候选。
- 低一致性区域降低伪标签监督强度。
- 不直接将三个二值预测做简单多数投票。
- 保留连续概率信息。

重点判断多 Prompt 一致性是否能改善肝脏内部及边界的定位。

### B2：前景/背景动态监督

在 B0 基础上，仅增加前景与背景动态权重。

借鉴 Dual Knowledge-Aware Guidance 的思想。

重点：

- 分别统计可靠前景和可靠背景的监督质量。
- 根据当前预测可靠性动态调整两者损失贡献。
- 防止模型为了提高 Recall 而持续扩大前景。
- 对不确定边界区域降低监督强度。
- 避免将所有背景都当作可靠负样本。

必须输出前景和背景的独立损失、梯度范数和权重变化。

### B3：多 Prompt + 前景背景联合

在 B0 基础上同时使用 B1、B2。

验证两种改进是否具有互补性。

重点检查是否出现：

- 高质量病例性能下降。
- 低质量病例改善。
- 前景体积异常扩大。
- 边界区域过度抑制。

### B4：增加轻量级空间一致性

在 B3 基础上增加一个轻量级空间一致性模块。

利用 VoxTell 多视图或空间增强下的预测，分析局部区域稳定性。

原则：

- 对内部稳定区域提供较强监督。
- 对边界不确定区域降低监督强度。
- 对孤立且缺乏邻域支持的伪前景保持谨慎。
- 不使用简单最大连通域作为核心方法。
- 不允许引入额外大型模型。

该模块必须有独立消融结果。

---

## 4. 第四阶段：参数与训练设置

首先读取历史 DWI_P_Split 配置，尽量保持原参数。

只对明确不适合 Whole Liver 的参数进行调整。

不要重复上一轮无效的大规模 LR 搜索。

建议：

- 随机种子固定为42。
- 每10步进行一次完整 Validation44 评估。
- 保存 best 和 latest checkpoint。
- 保留历史训练的主要优化器和学习率策略。
- 每组独立初始化原始 VoxTell。
- 每组独立 LAB_DIR。
- 不允许不同实验共享可变 checkpoint 或缓存。
- 保留训练中断恢复功能。

训练结束条件：

1. 验证指标长期没有改善时停止。
2. 连续验证明显退化时及时停止。
3. 预测体积异常膨胀时及时诊断。
4. 出现空预测或全前景时立即检查。
5. 不允许仅为达到目标而无限延长训练。

验证集最佳点作为开发结果，不得用最终 Test GT 调参。

---

## 5. 第五阶段：完整评估

每组均需保存：

### 总体指标

- Mean Foreground Dice
- Median Dice
- mIoU
- Precision
- Recall
- HD95
- ASD
- TP、FP、FN
- Predicted/GT Volume Ratio

### 病例级指标

保留全部44例，不能过滤 Dice=0 的病例。

重点比较：

- 原始高质量病例是否退化。
- 原始低质量病例是否改善。
- 严重漏分病例是否恢复。
- 严重过分割病例是否受到控制。
- 不同方法是否只是改变 Precision/Recall 平衡。

### 训练诊断

每组记录：

- High/Low 分支更新次数。
- High/Low 分支 Dice。
- 伪标签前景比例。
- 伪标签背景比例。
- 前景、背景损失。
- 不同分支梯度范数。
- 预测体积变化。
- 每次验证的 Mean Dice。

所有最佳权重必须重新加载，并独立运行完整 Validation44 评估。

---

## 6. 第六阶段：公平性和统计分析

统一使用同一份 Train101 和 Validation44 manifest。

五组实验只能使用相同的评价代码和空间坐标恢复流程。

对比：

- B0 vs B1
- B0 vs B2
- B0 vs B3
- B3 vs B4

进行逐病例配对分析。

报告每组：
- Dice 上升病例数。
- Dice 下降病例数。
- 平均配对差值。
- 中位配对差值。
- Bootstrap 95% 置信区间。

不要仅根据 Mean Dice 的微小差异宣布方法有效。

如果新模块没有稳定收益，保留 B0 或更简单的方案，不要为了创新而保留无效模块。

---

## 7. 第七阶段：GPU 并行执行

使用两张 GPU 并行运行不同实验。

要求：

- B0 完成代码检查后优先运行。
- B1/B2 可以并行。
- B3/B4 根据前序结果决定是否继续。
- 不允许两组同时写入同一个 embedding cache。
- 不允许共享可修改的模型权重。
- 监控显存、GPU 利用率和训练进程。
- OOM 时自动记录原因，不要静默跳过。
- 失败组修复后重新运行，保留失败记录。

不要为了占满显存而破坏训练稳定性。

---

## 8. 第八阶段：自动邮件通知（强制要求）

本任务无论成功还是失败，都必须发送邮件。

首先检查项目现有邮件功能：

- codex-agent 邮件模块。
- 已配置的 SMTP 或邮件 API。
- 已配置的收件人。
- 历史任务完成和失败通知逻辑。

优先复用已经可用的邮件接口，不要重新发明邮件系统，不要将密码、Token 或 SMTP 凭证写入代码和 Git。

### 邮件发送必须放在总调度器层

实现统一的任务生命周期：

START
  ↓
代码审计
  ↓
实验执行
  ↓
结果评估
  ↓
报告生成
  ↓
Git 提交
  ↓
邮件通知
  ↓
资源清理

必须使用主调度器级别的 finally / shell trap。

即使出现以下情况，也必须尝试发送失败邮件：

- 代码检查失败。
- 数据集路径错误。
- 模型加载失败。
- CUDA OOM。
- 某组实验运行失败。
- 实验结果不完整。
- 评估脚本异常。
- Git 提交失败。
- 报告生成失败。

邮件发送失败时，自动重试3次，并保存详细日志。

不能只依赖训练 Python 脚本内部的 finally，因为训练进程崩溃不代表整个任务调度器正常结束。

### 邮件内容

收件人：读取项目已有配置的任务通知收件人，不得猜测或编造地址。

成功邮件主题：

`[CUE-SFDA] Whole Liver 五组实验执行完成`

失败邮件主题：

`[CUE-SFDA] Whole Liver 实验执行失败`

邮件正文至少包括：

1. 最终执行状态。
2. Git commit SHA。
3. 历史方法迁移审计结果。
4. B0-B4 每组执行状态。
5. 每组最佳 Validation44 Dice。
6. 最佳 checkpoint 路径。
7. 训练失败及修复记录。
8. 是否达到0.76目标。
9. 最终报告路径。
10. GitHub 提交链接（若成功推送）。

如果部分实验成功、部分实验失败，必须发送部分成功邮件，明确列出成功组和失败组。

如果所有实验都未达到0.76，也必须发送完整结果邮件，不能将未达标视为任务失败。

### 重要

如果现有邮件配置不存在或不可用，不允许伪造发送成功。

必须将邮件发送错误写入 `notification_status.json`，并在最终报告中明确标记。

---

## 9. 第九阶段：结果保存和 Git 提交

所有结果放在独立目录：

`outputs/voxtell_whole_liver_dual_lora_transfer/`

至少生成：

- `migration_audit.md`
- `experiment_plan.md`
- `experiment_summary.csv`
- `experiment_summary.json`
- `per_case_comparison.csv`
- `training_curves.png`
- `case_diagnostics/`
- `failure_cases/`
- `checkpoint_verification.json`
- `execution_failures.json`
- `notification_status.json`
- `final_report.md`

代码提交：

1. 检查 Git diff。
2. 确保没有提交 checkpoint、原始数据、密钥或无关缓存。
3. 提交完整代码和必要实验结果。
4. 使用清晰的 commit message。
5. 推送到当前指定分支 `cross-modal-consensus-reconstruction`。
6. 不覆盖或重写历史提交。

如果推送失败，保留本地提交并记录原因，仍然发送邮件。

---

## 10. 最终验收标准

只有同时满足以下条件，才能宣布任务完成：

- Liver Cancer 历史代码迁移审计完成。
- B0-B4 均有明确执行状态。
- 所有成功组均有独立最佳 checkpoint。
- 所有最佳 checkpoint 已重新加载复评。
- 所有指标与预测文件一致。
- 失败记录完整。
- 最终报告生成。
- Git 提交完成或明确报告推送失败。
- 已尝试发送邮件并保存发送状态。

最终重点回答：

1. 原始 Liver Cancer 0.4011 方法迁移到 Whole Liver 后效果如何？
2. 哪个专门改进真正带来了收益？
3. 是否超过0.76？
4. 高低质量病例是否同时改善？
5. 前景膨胀是否得到控制？
6. 哪些模块应该保留，哪些应该删除？

不要仅汇报最好的一个数字，必须分析完整消融结果。

现在开始执行。先审计历史代码，修复迁移问题，再自动执行实验。不要只给我一份计划或等待我确认每个实验。

## 11. codex-agent 结构化回复约束

遵守 codex-agent `research_updates` 校验 schema，避免在所有研究工作完成后因回复格式错误暂停：

- `research_updates` 必须包含 schema 规定的全部字段；没有更新的字段填 `null`。
- `hypotheses.json`、`completion_evidence.json`、`public_artifacts.json` 的值使用 JSON 对象（或 JSON 对象字符串）。假设状态只能是 `supported`、`not_supported`、`inconclusive`、`unverified`；每条假设的 `evidence` 必须是非空相对路径数组。
- `completion_evidence.json` 只允许以下类别，且每个值都是非空相对路径数组：`evaluation`、`ablation`、`failure_analysis`、`hypothesis_testing`、`final_report`、`export`。
- `public_artifacts.json` 是报告发布审批登记，不是完整结果文件清单。键只能是 `analysis_report.md`、`ablation_report.md`、`hypothesis_report.md`、`failure_report.md` 中实际存在且检查过的报告名；每个值必须严格为 `{\"aggregate_only\":true,\"contains_sensitive_data\":false}`。不要把 CSV、JSON、PNG、checkpoint、目录路径或自定义报告名放入该对象。其他结果仍按第 9 节要求保存并通过 `completion_evidence.json` 引用。
- 若所有实验和收尾工作已经完成，`jobs` 返回空数组，不要重复派发已成功的实验；不得在结构化回复中宣称未实际完成的邮件发送或 GitHub 推送。
