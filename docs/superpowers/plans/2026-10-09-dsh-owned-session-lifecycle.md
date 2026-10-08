# DSH 同一进程的多 turn 会话生命周期

触发：AI4AI v4 首次真实补丁成功提交后，Agent 写 continuation；第二 turn 报同名 session 已存在。随后失败清理终止了等待 READY 的评测 lease，没有训练完成或 Formal。原始报告、两个轨迹文件及失败状态保留。

调查：镜像 SDK 版本为 deepseek-harness-sdk 0.1.5rc1。下载同版本 wheel 并仅阅读公开源码；API 声明 runtime 跨 run 调用由同一 DeepSeekHarness 实例持有。当前适配器却在每次 run_turn 中重新进入并退出 context。

实施：DshHarness 持有一个 SDK context 至平台 harness.stop；同名 session 的下一次 run 使用同一实例，输入仅为 Agent 自己的 continuation。启动参数在该会话内保持固定，变化则明确拒绝。stop 单次关闭并清理实例，同时保留路径供现有原生导出使用。异常不隐藏重试、不更换 session ID、不切换 driver。

验证：模拟 SDK 在新实例重建已存在 session 时拒绝，检查两 turn 对同一实例/ID/历史的使用及 exact Agent continuation；验证 stop 幂等、配置变化拒绝、provider refusal 不触发第二 turn。随后以真实 SDK、脚本 loopback driver、0 GPU 完成两 turn 工具交互和释放后证据留存，不把脚本 driver 当真实 Gemini 研究验收。

范围：同一个 live worker 进程内的会话继续；不宣称控制进程/worker 重启后的 live resume 已实现。已终态的 v4 不热改或改写失败为成功，新实跑需新不可变快照。

状态：公共修复实现；Windows/Linux 各 38 项检查通过。真实 0 GPU、脚本 loopback driver 完成两 turn、两次工具调用、历史继续和 Agent 提供的续接，正常 stop 后 2 文件/66 条记录仍可验证，worker 已 Stopped。v4 的失败和 2 文件/1180 条记录已保留并复核；新的 Gemini 研究验收仍未完成。
