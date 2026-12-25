# BR2 组中文小结

- 最佳 Validation44 Dice：0.340651，step 480。
- 最新完整验证 Dice：0.340593，step 600。
- 训练：600 次病例迭代，591 次成功优化更新；停止原因为 `max_steps_reached`。
- 历史强对照 A1：0.342520；本组差值 -0.001869。W 为 0.340589，A0 为 0.341619。
- 独立 Validation44 已重载 best.ckpt 复评，并通过逐例二值预测哈希核验。
- best：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-br2-followup--fa32c5f694/tasks/voxtell-boundary-relocation-seed42/20261225-043758--523d8e91/experiments/br2--01dfbd9a2f71c742/attempt-001/checkpoints/best.ckpt`；latest：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-br2-followup--fa32c5f694/tasks/voxtell-boundary-relocation-seed42/20261225-043758--523d8e91/experiments/br2--01dfbd9a2f71c742/attempt-001/checkpoints/latest.ckpt`；验证指标：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-br2-followup--fa32c5f694/tasks/voxtell-boundary-relocation-seed42/20261225-043758--523d8e91/experiments/br2--01dfbd9a2f71c742/attempt-001/validation.json`；分析：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-br2-followup--fa32c5f694/tasks/voxtell-boundary-relocation-seed42/20261225-043758--523d8e91/experiments/br2--01dfbd9a2f71c742/attempt-001/analysis.json`。
