# CUE-SFDA Local Dice 八组实现与交付记录

日期：2026-12-20。此次只完成代码准备、预检和有界 smoke；没有启动正式 1000 步训练、夜间队列、后台任务或定时任务。

## 八组实现

| Variant | 已接入训练的差异 |
|---|---|
| `B0_control` | 四提示 EMA teacher/student、可靠区损失、FN/FP 方向监督和既定 75/25 质量组采样。 |
| `I1_interval` | 低置信 FN/FP 损失替换为 Local Dice 可靠性控制的 Bernoulli 区间 KL；从稳定 log-probability 计算，不额外 clamp 概率，原候选分母和弃权保留。 |
| `P0_cross_prompt_uniform` | 单提示 student 按步轮换；EMA teacher 跳过当前 student 提示，另外三提示等权；无 teacher 支持的候选方向弃权。 |
| `P1_cross_prompt_hierarchical` | 与 P0 相同的提示排除和轮换；另外三提示以分前景/背景的 Local Dice 一致性权重融合，再按 Train101 的 `q` 与中位数插值。记录共享 EMA 模型这一统计限制。 |
| `O0_region_pixel` | 保留可靠区损失，以 patch 内 `U ∩ region` 前景量 Q20/Q80/median 区间取代逐体素 FN/FP 硬纠错；区域等权。 |
| `O1_region_hierarchical` | 与 O0 相同，松弛改为 `0.1 + 0.4 × (1-q)`。 |
| `C0_global_style_consistency` | 在可靠前景上增加 0.1 系数配对一致性；风格病例均匀来自 Train101，做受限全局强度仿射变化。 |
| `C1_protected_context` | 与 C0 相同的损失系数和强度上限；冻结多视图前景并集按真实 spacing 保护 12 mm，风格统计来自非空 Train101 image consistency 前 25% 的可靠背景。 |

区域构造逐视图提取 3D 连通域；标准提示区域先作锚点，其他提示/图像视图的未匹配区域按固定顺序也能成为锚点。每个 ID 保存视图匹配关系，不作传递合并、不删小区域或保留最大连通域。训练只在 patch 交集范围监督。

## 固定协议与资产

- Train101 无标签适配，Validation44 探索性验证；GT 固定为 `/data/hilab/datasets/WCH_MRI145/DWI/labels`、label 1。
- image-level image:prompt=`0.8:0.2`；pixel-level image:prompt=`0.2:0.8`、cross=0；Local Dice 前景/背景 kernel=`1/5`。
- 八组均以 W-best step 240 独立初始化，SHA256：`5238b9c69db2cc13c689e0b83b1bc2798cfffca9ee6e3323241bd8c696bc90e9`。未加载 latest。
- 已核对 DWI split、共享缓存、pixel/view 缓存的 Train101 覆盖、病例身份、ROI 几何、spacing、W-best 绑定和逐病例概率/像素缓存指纹。共享 case route CSV 另由 SHA256 `e13e3a396f451f737715f3c88950a5aa81215564704498ca0cd91992dd6f9349` 固定。
- step 0 复用保留的 W-best Validation44 逐病例证据，没有重复整套评估：Dice `0.3417535348`；HD95 与 ASD 各 39/44 个有效病例。
- 各组 seed 42、max_steps=1000、每 30 步验证、patience=10；step 0 参与 best 选择，严格改善才覆盖 best，并列保留较早版本。192³ patch、LoRA/增强/EMA 与推理设置不变。公共病例、partner 和基础增强使用独立于风格 RNG 的可复现随机流。
- 每组只滚动保留 `best.ckpt` 与 `latest.ckpt`；latest 含 student、EMA、optimizer、恒定 scheduler、scaler、步数、早停状态、所有 RNG、配置和资产身份，并先写入临时文件校验后原子替换。
- 原训练没有学习率计划器；为满足完整恢复状态，增加恒定 `LambdaLR` 并持久化其状态，学习率仍固定为 `1e-5`。

## 检查结果

- 定向 CPU 测试：15 passed。覆盖区间内零损失/零梯度、区间外纠错方向和极端 logits 稳定梯度、q/r 松弛单调性、student 提示排除与 detach、区域确定性/小区域/替代视图独有候选/ROI padding、区域区间内零梯度、spacing 保护和严格 JSON。
- 静态检查：八种配置均解析并各有独立 config hash；未知 variant 立即报错；训练/队列入口、Python 编译和两个 shell 脚本语法检查通过。
- GPU 真实预检：物理 GPU0 与 GPU1 分别映射为进程内 `cuda:0`；两次均通过数据、资产、模型目录/权重索引、外部 VoxTell 和 Transformers 导入检查。
- CUDA smoke：物理 GPU0，Train101 病例 `0000155006.nii.gz` 与 partner `0010325750.nii.gz`；每组一个受监督的 192³ patch、两次 optimizer 更新。八组均有限梯度、参数变化，并通过 latest checkpoint 写入、EMA/optimizer/scheduler/scaler/RNG 恢复和恢复后再次更新。O0/O1 均实际调用区域监督；C0/C1 均实际执行风格分支；P0/P1 各实际执行 3 个 leave-one-out teacher 提示和 1 个 student 提示。耗时约 131.3 秒。临时 smoke 文件清理约 91.9 MB。
- 队列 completion-marker 检查用临时 CPU checkpoint 验证了身份、哈希、可加载字段和 latest step 匹配；不涉及正式产物。

早期 smoke 中发现并修复了 O 区域项在饱和 patch 上零参数梯度、P1 teacher 张量 singleton channel 维度，以及区域候选/teacher 支持计数问题。完整 traceback 与复现信息保留在本目录的 `cuda_smoke_attempt_*.json`。最终报告为 `cuda_smoke_report.json`。

## 队列与产物位置

- GPU0：`B0_control → I1_interval → O0_region_pixel → O1_region_hierarchical`
- GPU1：`P0_cross_prompt_uniform → P1_cross_prompt_hierarchical → C0_global_style_consistency → C1_protected_context`
- 各组独立输出在 `outputs/local_dice_night_20261220/<variant>/`；正式 checkpoint 为 `checkpoints/best.ckpt` 和 `checkpoints/latest.ckpt`。
- 各组逐步日志、逐病例指标和验证节点在组目录的 `logs/`、`iterations.jsonl`、`validation_curve.jsonl`、`evaluations/step_*/`；完成标记为 `done.json`。
- 队列状态分别写到 `analysis/local_dice_night_20261220/queue_gpu0.json` 和 `queue_gpu1.json`；共享资产验证标记为 `shared_assets_validated.json`。

启动器默认 Python 为 `/home/ubuntu/anaconda3/bin/python`，会自行进入项目目录。收到中断时，当前训练先保存 latest；修复失败原因后重跑相同 GPU 脚本即可从兼容 latest 续跑，已完成组须通过 done marker 与两份 checkpoint 校验才会跳过。失败组保留日志并让后续独立组继续运行。
