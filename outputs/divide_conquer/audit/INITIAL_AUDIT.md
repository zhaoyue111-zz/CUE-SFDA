# 启动审计

2026-12-12，起点 8722d56e。根目录指定文件缺失，已将用户工作树 1.md 原样快照为 DIVIDE_CONQUER_EXPERIMENT.md，SHA256 00b1fe71d2cb6557dd9d9f4ab916ae5c9bf2399aee012a53ef086b73ad1dda9f。根目录无 PROJECT_STATUS.md，读取了 analysis/hierarchical_cross_modal_dice 和 hierarchical_dice_self_training 下的两份台账、hierarchical_uncertainty 两阶段报告、101_44_fair_rerun 核心和迁移汇总、C2 原始曲线、旧缓存契约和训练路径。

## 数据与资源
固定 WCH_MRI145/DWI split.json。两个 RTX 2080 Ti 11 GiB，检查时占用约 204/452 MiB，无其他训练，桌面与远程应用保留。RAM 62 GiB 可用约50 GiB，swap 17 GiB 占用3.1 GiB，工作盘余43 GiB，/data 余2.3 TiB。voxtell 环境 torch 2.15.0+cu132，VoxTell_from_disk/model 下 checkpoint_final.pth 约1.7 GiB 和 Qwen3-Embedding-4B 已存在。本轮复用本地同提示词 embedding，记录散列。每卡最多一任务，实测显存后决定并发。仅保存 LoRA、优化器、EMA、随机状态及压缩预测，限制磁盘使用。

## 从执行代码追溯
1. scripts/prepare_101_44_fair_rerun.py 的 C2 对 10 个图像视图和 4 个提示各自枚举无序对，计算 (2点积+1e-6)/(两平方和+1e-6) 的均值。0.8 II + 0.2 PP，空标准预测后排，降序前59为高组。历史其他实验的 2:8 路由不能替代。Test44 仅应用训练第59名分数阈值并强制空预测为低组。
2. scripts/hierarchical_cross_modal_dice/run_pointwise.py 的 soft_component 以标准预测分支，前景对概率用1³，背景对补概率用5³，avg_pool3d 恢复局部和后加入 epsilon。对内均值为 1 减一致性，按图像0.2、文本0.8，不用交叉项。prepare_training_cache.py 写 1-U，otsu_ema_self_training.build_fixed_otsu_masks 取反后在有效 ROI 的两类独立做256桶 Otsu，低于或等于阈值可靠。常量全保留，空池无像素。
3. C0 复用 PE，C1 换 Local，C1a 将低置信权重置零，C2 在 C1 上启用组采样。四者都加载 P3a@300。p3a_stage2 与 prepare_p3a_refreshed_candidates 把初始可靠区和 U0 绑定后续 P300 方向。p3a_refreshed_supervision.build_n_candidates 在 U0 预测背景/前景上用另外三个 prompt 至少两票，平均单侧 margin 后再次 Otsu 严格大于阈值，常量或不足两点舍弃。不能沿用这些 P300 文件。将对原始 VoxTell 重新推理，固定全程缓存并复用上述函数。
4. p3a_stage2.train_iteration 对每个原图 patch 用 EMA 软目标，原始与可靠前景都至少8体素才产生梯度，N1 低置信候选也受门控。强增强后对齐预测，用 balanced BCE + masked soft Dice，方向 BCE 对存在的 FN/FP 方向分别求均值再平均。历史 high_foreground_weight=5 在未启用 protected 分支时不生效。AMP 反传后 unscale、按有效 patch 平均、clip 1、AdamW，只有实际更新每100步才更新一次 EMA，衰减0.99。零 patch 与溢出令名义迭代高于成功步数。仅独立 gate 分支允许无可靠前景但有真实 FN 候选的纠正。
5. modeling/voxtell.py 仅注入 decoder cross attention QKV、文本投影和 project_to_decoder_channels[0] 线性 LoRA。主体冻结。历史组采样仅改变取样概率。旧 Stage2 会在训练进程中读取 GT 分层，内部验证方案有带标签早停。新协议将 GT 限制在独立的离线评估进程，固定600次，每30次存档，全程无早停。旧 C2 Test44 在480时 Dice 0.383058、Precision 0.3912，到600时为0.269763、0.2451，不能只看峰值。迁移 S1/S2 在450约0.20。旧体素报告也提示零样本实现间有小偏差，本轮将单独实测零点。

## 正式训练前补充
D3 的有效样本必须与成对对照精确相同。因此各组在原始教师上逐 patch 使用相同的历史前景门槛，将门控和初始可靠掩码一起固定。首次访问时若 EMA 已更新则禁用所有 LoRA 重新计算原始门槛计数，保存 initial_counts，另记 EMA 可靠前景。可靠目标仍随 EMA 更新，判定依据与旧动态门控的差异在报告披露。D3 和对照用一高一低，先按病例对有效 patch 梯度取均值，高组仅 A 为参考，B 保持 D2 弱监督并独立加回。投影系数1，按显式缩放值在 FP32 中反缩放，溢出重试同批次，投影后统一裁剪。

训练集已核验 448 个 patch，20 个标准空预测、5 个全视图空、1 个空预测具有 FN 候选。按固定有放回抽样 600 次，75/25 实际为465/135，100例被抽到。均匀组抽到101例，配对组每步两例。Test44 不参与路线阈值与采样。评分阶段按原实现恢复原图空间，用毫米坐标 KD 树做相同双向表面距离，4种空集组合和各向异性数值比对通过。
