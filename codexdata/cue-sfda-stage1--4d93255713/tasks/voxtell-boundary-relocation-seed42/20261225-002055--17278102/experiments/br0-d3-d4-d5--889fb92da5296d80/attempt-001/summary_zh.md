# BR0 组中文小结

- 最佳 Validation44 Dice：0.340657，step 240。
- 最新完整验证 Dice：0.340603，step 600。
- 训练：600 次病例迭代，591 次成功优化更新；停止原因为 `max_steps_reached`。
- 历史强对照 A1：0.342520；本组差值 -0.001863。W 为 0.340589，A0 为 0.341619。
- 独立 Validation44 已重载 best.ckpt 复评，并通过逐例二值预测哈希核验。
- best：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/voxtell-boundary-relocation-seed42/20261225-002055--17278102/experiments/br0-d3-d4-d5--889fb92da5296d80/attempt-001/checkpoints/best.ckpt`；latest：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/voxtell-boundary-relocation-seed42/20261225-002055--17278102/experiments/br0-d3-d4-d5--889fb92da5296d80/attempt-001/checkpoints/latest.ckpt`；验证指标：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/voxtell-boundary-relocation-seed42/20261225-002055--17278102/experiments/br0-d3-d4-d5--889fb92da5296d80/attempt-001/validation.json`；分析：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/voxtell-boundary-relocation-seed42/20261225-002055--17278102/experiments/br0-d3-d4-d5--889fb92da5296d80/attempt-001/analysis.json`。
