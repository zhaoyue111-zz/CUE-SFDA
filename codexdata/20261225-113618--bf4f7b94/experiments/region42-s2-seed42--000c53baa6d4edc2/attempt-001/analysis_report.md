本组是 seed42 开发集探索。仅训练新区域头，冻结 E420/L480；高质21例逐体素保持EE。

独立重载 best@0：Dice=0.405751398；T2_W=0.405751398。
相对 T2 的配对结果：{"bootstrap_95_high": 0.0, "bootstrap_95_low": 0.0, "bootstrap_draws": 20000, "losses": 0, "mean_after_removing_largest_positive_gain": 0.0, "mean_delta": 0.0, "sum_negative_gains": 0.0, "sum_positive_gains": 0.0, "ties": 44, "wins": 0}。
S2−S1 比较须等两个正式组独立复评完成；不得单凭本组宣布交叉特征有效。
W29/T2新增8/仍漏7分组状态：{"required_counts": [29, 8, 7], "status": "missing_frozen_W_TP_evidence", "used_for_gating": false}。

复现：使用同一冻结源码及 voxtell 环境，保持 job.json 不变，执行：
```bash
cd /home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-region42--e5af5db140/code-versions/b8ef6a22807f056573752e58600d12f8ed06c2ffbde09e1ef3f5bc9c438637f5
LAB_DIR=/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-region42--e5af5db140/tasks/voxtell-region42-seed42/20261225-113618--bf4f7b94/experiments/region42-s2-seed42--000c53baa6d4edc2/attempt-001 /home/ubuntu/anaconda3/envs/voxtell/bin/python -B train.py
LAB_DIR=/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-region42--e5af5db140/tasks/voxtell-region42-seed42/20261225-113618--bf4f7b94/experiments/region42-s2-seed42--000c53baa6d4edc2/attempt-001 /home/ubuntu/anaconda3/envs/voxtell/bin/python -B evaluate.py
```
