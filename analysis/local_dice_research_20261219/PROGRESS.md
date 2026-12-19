# Local Dice 本轮进度

- 当前协议：根目录 `task.md`（2026-12-19 更新）。
- 旧版任务已归档至 `task_history.md`。
- 分支 `cross-modal-consensus-reconstruction`，基线提交 `2265db465df2ea2e4d677b087fbd1c81e8cbdb62`。
- 设备检查：2×RTX 2080 Ti；检查时 GPU0 204 MiB/0%，GPU1 261 MiB/30%（均无对应训练进程）；RAM 可用约55 GiB，磁盘可用266 GiB。
- 现有原始 VoxTell 多视图概率缓存有101例；manifest绑定原始 `checkpoint_final.pth` 路径和四提示顺序；有限值及ROI对齐逐例校验已通过。
- 历史报告已阅读：Local Dice离线筛选略有优势但训练收益不稳定；E1独立增益不明确；多视图 union 候选噪声高；旧动态刷新退化。
- 输入与缓存核验：101/101例具有10个图像view、4个固定顺序prompt view；finite且ROI对齐；manifest确认推理源为原始 `checkpoint_final.pth`，SHA256=`a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470`。
- Local Dice缓存：101/101例；算法 `class_aware_local_sum` v1.0；前景1³/背景5³；epsilon=1e-6；Image/Prompt=0.2/0.8、Cross=0；ROI外padding reliability为0；未读取GT。逐例几何及padding断言通过。
- 有针对性的测试：`PYTHONPATH=src pytest -q tests/test_p3a_refreshed_supervision.py`，16 passed；`py_compile` 通过。
- 尚未启动训练。现有Stage1训练器以单提示P3a teacher作为可靠区目标，不能满足当前四提示平均概率监督；现有双GPU scheduler绑定旧队列结构，当前也没有Stage W / B0 / E1 / B1-control / B1入口。必须先实现并检查这些监督和阶段绑定，再由调度器启动，不能把旧入口/旧队列冒充本轮实验。
