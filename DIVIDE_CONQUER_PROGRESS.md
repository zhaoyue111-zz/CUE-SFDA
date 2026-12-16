# 分治实验进度

Sun Dec 13 09:20:47 2026 · verified · runner PID 1237186 · 缓存 145/145

已完成 D2, D3, pair, D5, D0, D1, D2a, D2b, uniform, gate, D4, capacity, D6

正在运行


后续顺序 

失败 []。详见 outputs/divide_conquer/summary/FAILURE_LOG.md。

# 修复记录

- 2026-12-12 在临时目录隔离 pytest，使用 voxtell 解释器运行。52 项测试通过，另用本地 base pytest 交叉验证。未变更模型环境。
- 首轮 GPU smoke 的低组第301步通过 gate，C+D 为14.815346 但梯度为0，旧概率 clamp 在极端值断梯度，复现见 audit/diagnose.log。正式训练前改为项目已有的 _BCEValueWithStableLogitGradient，BCE 前向和分方向均值不变，所有分支一致，另分开记录裁剪前后范数。原始配置封存在 audit/before_stable_bce，未读取本轮 GT，未发生正式更新。13 组前向一致性、非饱和区梯度一致性和饱和区梯度方向加入回归，共70项通过。原样本与原迭代重测见 audit/smoke.log。
- 2026-12-13 报告生成时 Series.drop 方法与 drop 列重名，改为显式列索引。训练、评估均已结束，仅重建报告与核验。

