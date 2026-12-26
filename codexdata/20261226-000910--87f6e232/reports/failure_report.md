# 故障与失败机制分析

## 调度器分析字段错误

两组训练均成功完成，但首轮调度回交在 `research.analyze()` 因曲线行缺少配置指标名 `Dice` 而报 `ValueError: invalid full curve`。每行原本只有 `mean_dice`。现已在生成器添加 `Dice`、`Precision`、`Recall` 兼容别名，同时保留原均值字段；现有训练结果无需重跑。独立 best 复评已成功，所有指标节点可由调度器分析器重算，Registry 登记为成功。原始失败日志仍保留在 `.internal/round-001-a17ka2n2/`，恢复记录在每组 `recovery_analysis.json`。

## 模型崩溃

LD-Joint step300 Dice 从 step270 的 0.338737 跌至 0.255652，Precision 跌至 0.231059，FP 升至 797,464；三项崩溃条件同时满足。LD-Staged step330 Dice 从 0.354369 跌至 0.316017，Precision 降至 0.276005，FP 升至 273,183；也满足三项条件。不是单次 Dice 小回落停训，而是任务定义的 Dice、Precision、FP 联合触发。

区域观察指出共同弱点：低置信纠错没有阻止可靠背景区和 U 区假阳性累积。Staged 最佳点在 `R_bg` 新增 FP 67,414、`U` 净新增 FP 32,663，高于 Joint 的 21,050 和 22,483。该扩张伴随召回上升，不能只从 Dice 单值解释。

## 完整性

两组 best 都已独立重载并与训练节点一致；best/latest 可加载，latest 含优化器、学习率调度器、随机数、AMP、EMA、配置和停止状态。数据集 Validation44 固定，Train101 标签未进入训练。没有清理 best/latest 或失败堆栈。未引入新实验。
