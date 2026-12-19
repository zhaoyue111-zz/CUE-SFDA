# Local Dice 研究阶段进度

- 协议以根目录 `task.md` 为准；分支 `cross-modal-consensus-reconstruction`，代码基线 `b0f46a7`。
- 环境：2×RTX 2080 Ti。未启动完整实验；GPU0、GPU1 的单步 smoke 均曾尝试，最终使用 GPU0 成功。分段重算减少显存峰值，学生前向使用 FP16 autocast。
- 原始 VoxTell 概率缓存：Train101，四提示固定顺序，SHA256 `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470`。原始缓存的 class-aware Local Dice R/U 与 Stage W 初始共享监督缓存已在新入口使用。
- 本轮像素可靠缓存实际使用 `class_aware_local_sum` v1.0：前景1³、背景5³，epsilon=1e-6，Image/Prompt=0.2/0.8、Cross=0。有效ROI内按病例宏平均的保留率：前景57.5644%，背景99.7690%；计算排除了padding。R/U、FN、FP及prompt视图的padding断言通过。
- Stage W 单病例真模型 smoke：病例 `0008446207.nii.gz`，完成四提示 teacher/student 前向、一次反向与optimizer step；4个提示都参与，LoRA参数变化，写入 best/latest。
- Stage W smoke 保存恢复：student LoRA、EMA、optimizer、scaler、sampler/view/prompt/reference RNG、Python/NumPy/Torch/CUDA RNG及迭代均逐项相同。
- B1 原生表征检查：直接使用 VoxTell `return_features` 的 D5 pre-head 与同一次前向的 `project_to_decoder_channels[0](mask_embedding)` 构造 channelwise contribution descriptor；各通道求和对应原生最终 mask-head einsum logit。W-best reference detach，真实 query 反向传到LoRA，梯度范数 `6.7371e-05`。不使用重复FP BCE代替语义损失。
- FN/FP 稳定混合 BCE 集成测试：`PYTHONPATH=src pytest -q tests/test_p3a_refreshed_supervision.py`，16 passed。
- 输入来源绑定：临时单病例缓存生成后修改输入概率，再 `--resume`，明确报错 `Input probability fingerprint changed ... use a new cache directory`。真实缓存未被改动。
- 共享采样验证：以同一seed对Train101生成100个基础样本序列，穿插消费独立reference RNG后序列完全一致。
- 熵掩码验证：仅保留方向一致且≥3/4参考prompt同意的可靠前景/FN或FP；student方向错误位置梯度为零。共享缓存中的FN/FP和可靠前景padding均为空。
- 续训脚本支持固定700步阶段预算下先停在180再从latest续跑，不改变实验配置绑定；双GPU队列使用现有durable scheduler，实际训练入口为 `scripts/local_dice_research/train.py`。
- 正式筛选队列已完成，8个任务全部退出码0：Stage W到540步因patience=5早停，best=390；B0到210步因patience=5早停，best=60；E1与四个B1-control/B1设置各完成180步。有效更新数、44例验证集指标和停止决定见 `SCREENING_RESULTS.md`。
- B0相对W-best的Validation44 mean Dice提升0.033695。E1相对B0在step60仅提升0.000021，逐例16升/28降，标准误0.000035；不续跑E1，也不运行B1+entropy。
- 两个B1设置均未超过B0或匹配control：lambda=0.05时B1比control低0.001659，lambda=0.10时低0.000988；按停止条件结束静态语义库路线，不运行B2。
- 结果均为Validation44，不是独立测试结果；未启动独立测试、额外种子或更多lambda。当前best Dice未超过历史参照0.38306，未尝试强行达到。
