# 失败与重试

- 预检时 voxtell 环境无 pytest，临时目录安装遇到网络超时并自动重试成功。未进入训练，详见 audit/test_tool.log。
- 全仓回归 177 项通过、8 项失败。用 8722d56e 的 git archive 在独立目录复跑对应 3 个测试文件，复现相同 8 项。旧 CUETrainer 的 object.__new__ 测试夹具缺 hierarchical_enabled、m3_gradient_accumulation、refreshed_case_confidences，旧 CacheTestStore 缺 sliding_window_with_geometry。本轮未调用这些路径，保留回归证据 audit/regression.log 和 audit/baseline_regression.log，未修改无关历史测试。新方法和直接相关回归 57 项全部通过。

- Sat Dec 12 22:09:54 2026 smoke attempt 1 exited 1, see audit/smoke.log

- Sat Dec 12 22:10:01 2026 smoke attempt 2 exited 1, see audit/smoke.log

- Sat Dec 12 22:10:01 2026 Runner stopped smoke, inspect runner.log

- Sun Dec 13 08:08:33 2026 report attempt 1 exited 1, see audit/report.log

- Sun Dec 13 08:08:40 2026 report attempt 2 exited 1, see audit/report.log

- Sun Dec 13 08:08:40 2026 Runner stopped report, inspect runner.log
