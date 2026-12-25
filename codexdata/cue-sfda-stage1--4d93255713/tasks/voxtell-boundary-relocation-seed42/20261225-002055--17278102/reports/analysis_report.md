# 阶段最终分析报告

## 结果

| 组别 | Validation44 Dice（best step） | 病例迭代/更新 | 同体积W Top-K胜/负/平 |
|---|---:|---:|---:|
| BR0 retry1 | 0.3406573707（240） | 600/591 | 0/5/39 |
| BR1 retry1 | 0.3406033422（210） | 600/591 | 0/5/39 |
| BR1 overlap retry1 | 0.3406030498（180） | 600/591 | 0/5/39 |

三组均低于A1=0.3425195281。三组同体积W Top-K均为0胜、5负、39平。BR0比BR1仅高约0.0000540，不能支持D3/D4特征带来实质收益。

BR1 overlap latest step600 Dice=0.3405984211；best/latest SHA-256分别为 `115fbdffeb2c18aad4e578e28d82908d09bb797eb9bebde99636099923cd9098` 与 `84b65d25a220faadb1b6d68e590a82e276f0d34111359aff36de80e123863bae`，与完成记录一致，逐例预测哈希核对通过。Overlap loss实际计算3242个窗口对、10,197,511个支持体素，平均loss=0.2434349。

BR1 overlap相对缓存W的44例胜/负/平为17/13/14，均值增量约+0.0000104；零重叠15例均值差约1.17e-13，5个空预测均在该组。TP/FP/FN=97728/71309/76153，Precision=0.3540247、Recall=0.4925780。ASD/HD95各39例有限，空预测距离为inf，汇总null不表示零。

## 产物审核与限制

三个成功目录均存在analysis.json、validation.json、logs/train.log和logs/evaluate.log；复评日志记录Validation44完成。analysis_review的missing为空，但unresolved均提示有效optimizer步数少于计划。actual_budget记录600次病例迭代完成、591次成功更新、9次无有效窗口跳过，并标记iteration_budget_complete=true。报告保留审核提示，不把591误写成600。

BR0/BR1旧分析参数状态哈希计数为0，是已知日志分支缺列；两组仍有591次成功更新。BR1 overlap记录600条参数状态哈希、591个不同状态。

BR0首次失败摘要标记code_bug，但没有具体退出码或traceback。BR1 overlap首次失败为 `KeyError: natural_overlap`、退出码1、optimizer更新0；调度摘要的network分类与traceback不符。两个失败恢复 job 被调度器以 `diagnostic budget exhausted` 拒绝，没有运行。

## 结论

三项边界重定位假设均未获验证集支持。没有证据证明W多提示或多尺度覆盖零重叠漏检。A0/A1精确步数、更新数及逐例材料不可访问，不作推断。报告仅使用预定义Validation44与已有诊断证据。