# HCDC 项目执行台账

更新时间：2026-12-09（Asia/Shanghai）  
工作分支：`cross-modal-consensus-reconstruction`  
研究范围：Liver Cancer Train101 历史多视图概率缓存

## 里程碑

| 阶段 | 状态 | 可核查产物 |
|---|---|---|
| 指令/基线/缓存审计 | 完成 | `runtime/cache_audit.json`、`REPORT.md` |
| 数学与 epsilon 验证 | 完成 | `theory/THEORY.md`、`theory/*.csv`、Fig.1–2 |
| Point-wise H1–H4 与融合 | 完成，101/101 | `pixel_level/`、`image_level/`、`fusion_summary.csv` |
| Local Dice 1³/3³/5³/7³ | 完成，101/101 | `local_sum/`、`neighborhood_size_ablation.csv` |
| Otsu、候选与 patch gate 审计 | 完成，101/101 | `region_audit/`、`region_quality_summary.csv`、`candidate_quality_summary.csv` |
| 真实病例图与 NIfTI | 完成，7 个代表病例 | `figures/`、`visualizations/nifti/` |
| T0–T3 训练配置与 N1 续训适配 | 完成代码/配置适配 | `configs/hierarchical_cross_modal_dice/generated/`、`scripts/hierarchical_cross_modal_dice/run_training.sh` |
| 训练 cache smoke | 完成，T0–T3 各 1 例 | `training_cache_smoke/` |
| 正式 Stage1/Stage2 训练 | 未启动（按 `../../task_old.md`） | 无训练 checkpoint 或后台训练任务 |

## 当前结论

HCDC 的全局—体素加权联系成立，ε 的最优性差异得到数值验证；但 Pixel-Level 结果没有一致胜过 PE，Prompt-only PE 在 union/预测前景 AUROC 仍领先。Local Dice 提升部分 AUROC 的同时会降低稀疏错误场景下的 AUPRC。Image–Prompt Cross 没有稳定收益。详细结论、数值与限制见 `REPORT.md`。

## 复核

最后验证命令：

```bash
PYTHONPATH=src python -m py_compile src/cue_sfda/engine/p3a_stage2.py scripts/hierarchical_cross_modal_dice/*.py
PYTHONPATH=src pytest -q tests/test_hcdc.py tests/test_benchmark_metrics.py tests/test_p3a_refreshed_supervision.py tests/test_p3a_stage2.py
scripts/hierarchical_cross_modal_dice/run_offline.sh all --dry-run --cases 2 --devices 0
```

生成配置共 8 份（T0–T3 Stage1/Stage2），均通过 `validate_config`。离线测试结果记录于本轮执行报告。工作区中 `../../task_old.md` 保持用户原先的修改状态，实验脚本没有改写历史 `analysis/hierarchical_uncertainty/` 结果。
