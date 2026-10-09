# AI4AI v6：真实训练完成，固定 proxy 评分环境失败

运行 `configured-ai4ai-20261009-064028` 的 Agent 自主提交了 `att-c9dcf01732`，将 DPO beta 从 0.01 改为 0.05。MiniCPM5-2B 在 H200 上进行了真实离线 DPO：61,135 对训练数据、有效 pair batch 16，计划 772 步，实际 707 步。源码按 proxy 1 小时预算减去 1200 秒导出预留触发收尾；训练摘要记录 wall=2403.98 秒、train runtime=2235.89 秒、train loss=0.59244。不能把 707 写成完成了计划的全部 772 步。

训练成功导出了 adapter checkpoint。随后固定 `fast_eval.py` 在生成之前失败：`runtime_guard.exclusive_output` 默认在 `/out/.ai4ai-operation.lock` 创建锁，被配置运行时的权限边界拒绝。CLI 的 `--out /job/out/proxy.json` 不会覆盖该锁目录；评分启动命令遗漏了训练阶段已有的 `OUTPUT_DIR` / `AI4AI_LOCK_ROOT` 环境绑定。这是平台的评分环境问题，Agent 修改合法训练源码无法修复固定评分器。

没有产生完整 proxy128 回执，没有完成反馈后的下一轮研究修改或最终选择，也没有启动 Formal413。该次运行不通过研究闭环验收。Agent 的实际 Harness continuation 与等待原句柄证据仍有效，但不能替代反馈驱动的迭代。

操作端先将真实 live native/canonical 轨迹单独归档，再向唯一的 Agent runner PID 291 发 SIGINT；这一基础设施中止明确由 operator 发起，没有代写研究内容。原控制进程随后结束：`task_finalization_failed`、`missing_session_report`、returncode 255，未被改写成成功。平台自身也成功归档两份真实轨迹，共 2016 native records，摘要 `b489d86c83ed2b102185ff9dc207090a274a02afb518a2101375ff528e705fb9`；操作前额外快照为 2014 records，摘要 `ac4a4d7cc58d317042d070e881c400b521e51b0fbe0e83e5e9b9804b122d7d2e`。完整的第二个未完成 SDK turn、轨迹真实性和研究推理仍需人工审查。

Agent worker `rsi-20261009-064028-399617-29484380` 和训练/评分 worker `ai4ai-formal-20261009-070034-545b2f-35157734` 均经 scheduler 确认 Stopped。原失败、训练摘要、冻结补丁、已导出的 checkpoint 和两个轨迹归档均保留。失败后观察到 checkpoint tar SHA256 `018395c32a2cc5f642f11787319703bbc15f1092b498c1c8450af6cb67c8d120`；该次评分未返回 replay manifest，因此不把后来观察到的摘要虚称为原始评分回执里的摘要。

任务分支修复 `e1be4b9` 为 proxy 和 Formal 评分命令绑定声明的输出/锁目录，保持固定 grader 程序和权限边界。先复现两项失败测试，再通过 Windows/Linux 各 55 项相关检查。接下来在独立环境诊断中使用保留的 checkpoint 跑完整 public128，验证真实评分依赖及运行路径；这种 Host 固定评分诊断不修改原失败记录，不代表新的 Agent RSI 闭环。诊断通过后才在新不可变快照中启动研究会话。

补充 `1bddbc3` 在训练开始前及 Formal setup 后执行固定 `runtime_guard.exclusive_output`，使用同一配置输出目录；它触发的环境失败按 `score setup` 分类为 infrastructure/false，不把候选训练失败一概改成基础设施失败。新 v7 不可变源码/安装包已准备，Windows 186 passed/1 skipped、Linux 187 passed，安装入口及固定输入检查通过。完整 public128 评分环境诊断尚在运行，尚未启动 v7 Agent 研究会话。版本证据 `docs/evidence/2026-10-09-ai4ai-v7-installed-readiness.json`。
