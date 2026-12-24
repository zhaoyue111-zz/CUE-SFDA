VoxTell DWI 肝癌｜A0–A3
CUE-SFDA 分支 cross-modal-consensus-reconstruction。按 AGENTS.md 和调度协议改代码、测试、提交 jobs、跟进训练及复评。双卡并行，每组 seed 42/43，共 8 项，独立 LAB_DIR，失败修复续跑。不扩组、不调参。
共同训练流程
- WCH_MRI145 DWI。Train101 无标签，Validation44 肿瘤标签 1 仅评估选模。
- 第一阶段已完成，混采病例、仅可靠体素自训练。复用 W_rebuilt 第 210 步学生及匹配缓存，核验哈希。缺失先恢复，无法恢复再按原配置重建一次。禁用 P3a。
- 第二阶段各组独立从 W 计步。沿用 voxtell_single_dice 上轮 A 组。High/Low 59/42 按 75/25 混采，空预测归 Low。候选窗内全部有效体素用冻结 W 的 Local Dice 置信度加权，类内归一化 BCE + 原式软 Dice。EMA 教师取原四提示 sigmoid 均值，学生和推理仅 liver cancer。同种子采样及增强一致，统一修复翻转有效区错位。
只改架构
- A0 重跑原 A 的 LoRA。
- A1 冻结 W。原图文查询 q0 经 D5 投影得 w0。新增残差交叉注意力 qs=q0+Adapter(q0,图像memory)，用 qs 引导 D1–D4，得到 D5 点积前特征 F。输出 Fᵀw0。
- A2/A3 在 A1 上加 Σk a_k(v)·F(v)ᵀb_k。由 qs 生成低秩方向 b，由 D3/D4 图文响应、跳连特征及局部对比经轻量 3D 卷积生成系数 a。参数量和初始化相同，唯一区别是 A2 对 a 在有效区空间平均后广播，A3 保留逐体素系数。
空间残差及系数末层清零，b 非零初始化。核验 step0 与 W 一致（Dice≈0.340589）、新增参数真实更新且纳入 EMA 和断点。单学生单权重，每个 192³ 窗编码一次，原滑窗融合，无外部模型或病例路由。
早停与验收
上限 600 次病例迭代。step0 建 best，每 30 步验证，Validation44 平均 Dice 严格提高才更新并清零计数，连续 10 次未提高即停（patience=10）。另测 5/10/20 步，改善更新 best 并清零，未改善不计数。同步修改 dispatch.py 等处固定 180 步、禁用早停和验收逻辑，合法早停算完成。保留 best/latest，续跑恢复计数。

独立重载 best。中文报告各种子峰值、步数、双种子均值及实际更新次数，比较 A1−A0、A3−A2、A3−A0。按 W 命中 29/零重叠 15 例拆解 Dice、TP/FP/FN，逐例与同体积 W Top-K 比定位。完成或阻塞按现有机制邮件通知本人。