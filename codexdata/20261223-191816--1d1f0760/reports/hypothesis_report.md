# H_CONF_SOFTLABEL

状态：not_supported（未支持为稳定 Validation44 Dice 增益）。12项正式 best 均为共同初始化 step0，Dice=0.340589；step30非零峰值均低于 best。step30 各对照差异很小，绝大多数病例 bootstrap 区间跨0；B−E的病例条件区间略高于0，但仅有两种子，不能据此声称稳定跨种子收益。best 逐例完全相同是相同初始化被选中，不代表损失等效。

离线分数的错误检测性能与训练效能分开解释。S 的错误 AUROC 最高0.9597，S×BIM的AUPRC最高0.2231；H/BIM加权病例置信度与W Dice的Spearman低于原q。S_BCE隔离Dice项但未提升best。