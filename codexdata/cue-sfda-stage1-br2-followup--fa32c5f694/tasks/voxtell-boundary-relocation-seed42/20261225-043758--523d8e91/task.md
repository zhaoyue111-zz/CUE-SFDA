# BR2 局部边界位移条件输入补充实验

遵守本项目 `AGENTS.md`、原始 `task.md`、调度器阶段限制和磁盘/权重规则。本任务只执行用户授权的第二个且最后一个架构补充组，随后完成独立评估、分析、中文报告和已有邮件通知。

## 固定背景

原任务运行目录：`/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1--4d93255713/tasks/voxtell-boundary-relocation-seed42/20261225-002055--17278102`。

已完成的对照：BR0、BR1 与 BR1 自然重叠组，统一使用 seed=42、W 固定初始化、600 次病例迭代、Validation44 完整节点。BR1 natural-overlap best Dice=0.3406030498；平均预测位移约 0.000383 mm；A1 参考 Dice=0.3425195281。A1 配对探针通过状态恢复检查，P2 模糊区域平均 logit 漂移约 0.28，高于 P1/P3 约 0.15。BR0/BR1/overlap 均未超过 A1，且同体积 W Top-K 均为 0 胜、5 负、39 平。

## 唯一实验

提交一个正式组：`method=BR2`、`variant=boundary_relocation_v3_perturbation_conditioned`、`seed=42`、`hypothesis_id=H_BR2_PERTURBATION_CONDITIONED_DISPLACEMENT`。预算 600 次病例迭代，Validation44 节点为 0、5、10、20、30 及其后每 30 步到 600。复用原 W 初始化、缓存绑定、数据划分、提示、采样、学习率、优化器与推理配置。每个输出在独立 LAB_DIR。

BR2 唯一机制是在原 BR1 D3/D4/D5/冻结 logits 输入外，增加三通道已知合成形变场条件输入，帮助位移头学习逆向纠正。推理无合成形变时条件置零。最终预测仍只使用原局部三线性重采样和门控；最大位移 5 mm；不得添加自由 logit 残差、改变阈值、种子或搜索超参数。保留 inward/outward/nonuniform/none 合成模式和原稳定区 preserve 损失。Early stop 只在最近三次完整 Validation44 Dice 均低于 0.3 且严格递减时触发；禁用 patience。

在调度评估中启用隔离 A1 配对探针和同体积 W Top-K。使用 BR2 best 独立重载评估 Validation44，best/latest 分开保存并校验。报告与 BR0、BR1、BR1 overlap 和历史 A1 的均值与逐例比较、Dice、Precision/Recall、FP/FN、空预测、边界距离、W 命中29/零重叠15（其中空预测5）、Top-K 及位移/条件诊断。BR2 若未超过 A1，则判为未支持并停止追加。

遇到错误按同组修复并续跑；保留失败栈和有效断点，只清理本组明确创建且可再生文件。禁止直接启动训练/评估进程；由调度器执行。不要使用独立测试集进行选择。完成后在该 follow-up 运行目录导出聚合中文报告并通过已配置邮件机制通知用户。
