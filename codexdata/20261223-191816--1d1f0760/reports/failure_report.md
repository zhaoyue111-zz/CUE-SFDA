# 失败分析

12项正式运行全部完成180次外层迭代，以`max_steps_reached`结束，无训练失败或重跑项。seed42/43分别有175/177次有效 optimizer 更新；其余迭代为无合法窗口跳过。每项EMA更新1次，best/latest分开记录，best reload核验12/12通过。

各 analysis_review 的 missing 为空；其中“有效 optimizer steps below planned budget”与任务规定的外层迭代预算不一致，所有实际预算字段均标记完成。运行目录没有独立 train/evaluate/worker 日志或 exit_code 文件，因此不推断退出码。