# Research report

状态：已完成；完整合同证据均已核验。唯一补充组 BR2 的训练和独立 Validation44 复评均退出 0，未再派发训练。

BR2 best 为 step 480，Dice 0.34065117；latest 为 step 600，Dice 0.34059254。600 次外层病例迭代全部完成，591 次优化器更新成功、9 次因无有效窗口跳过，AMP 跳过为 0。BR2 低于 A1 0.34251953，逐例胜/负/平为 31/12/1，假设未支持。两个授权的追加组已完成，不再继续该方向。

聚合实验报告：实验报告_seed42_2026-12-25.md。BR0、BR1、BR1 overlap、BR2 的完整对照、失败重试、测试情况、checkpoint 与边界距离说明均见该报告。运行目录中的 analysis_report.md、ablation_report.md、hypothesis_report.md、failure_report.md 和 experiment-comparison.md 已导出并通过哈希核验。
