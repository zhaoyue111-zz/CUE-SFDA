# 失败分析

BR0 `boundary_relocation_v1` 首次 attempt只有 `code_bug` 摘要分类，没有具体退出码或traceback。BR1 overlap首次尝试在 `natural_overlap` 统计处触发 `KeyError`，退出码1、optimizer更新0；摘要分类为network，与traceback不符。失败目录没有worker.log。修复后的overlap retry1完成训练和独立Validation44，best/latest与逐例预测哈希核验通过。

三个成功attempt均有train.log和evaluate.log，evaluate.log记录独立Validation44完成；worker.log不存在。analysis_review的missing为空，但保留有效optimizer步数低于计划的unresolved提示。actual_budget说明600次病例迭代完成，其中9次无有效窗口、591次成功更新。BR0/BR1旧参数哈希计数为0是已知日志分支问题；overlap组有600条哈希、591个不同状态。

本轮两个失败恢复job被调度器以 `diagnostic budget exhausted` 拒绝，未执行。