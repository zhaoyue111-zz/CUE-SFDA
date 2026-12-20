# next_decisions


## Operator repair 2026-12-20
用户已授权修复并恢复。调度器已支持共享缓存生产配置绑定。下一次 jobs 的 params 增加 cache_binding_manifest={"path": "/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/analysis/local_dice_research_20261219_gt_correct/wbest_assets/cache_binding_manifest.json", "sha256": "746123ad082e8504183e2d811cdd1990e3e822dbb6c3baef6339d4caf7589e73"}；cache_dependencies 必须从该清单 dependencies 原样读取，避免手抄哈希。训练入口已允许此参数。旧 incompatible cache binding 反馈已修复，不要重复使用旧回复中的错误生产哈希；继续完成任务并提交正式作业。既有失败日志保留。
