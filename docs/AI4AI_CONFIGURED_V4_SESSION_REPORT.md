# AI4AI v4 会话续接失败

运行 `configured-ai4ai-20261009-034006` 使用 Gemini 3.8 Flash、MiniCPM5-2B 目标及显式 ROLL 解释器配置。Agent 先用不存在的文件测试路径，然后自行修改 `run.sh` 和 `train.py` 的 DPO beta 默认值，从 0.01 调到 0.1，生成真实 patch 并提交 `att-08636cba15`。Gate 接受该源码并返回异步句柄 `eval-3a37846ced9a49ccb247c3bcacc59581`，Agent 自行 wait。

第一 Harness turn 正常完成并提供 continuation；第二 turn 报 `session "ai4ai-agent" already exists`。原报告保留 `agent_stop=turn_error`、turns2、completed_attempts0、returncode1，最终协议未启动。其后正常失败清理停止两个 task worker；评测回执记录训练 lease 在 READY 前到达 KILLED。因此没有训练、proxy 分数或 Formal，不把这个清理结果解释成 CUDA/方法失败，也不能据此声称 GPU 路径已验证。

原生留存保留两个文件、1180 条记录，释放后重新校验通过，摘要 `56fd5f5cd16f76c3564fc2f2c38bd2fa6adbb9bdfd9ebb90b836f9f3241bb4d7`。精确本次挂载关联的 `rsi-20261009-034007-e99162-7823105` 和 `ai4ai-formal-20261009-041906-e7dd1a-47701009` 均 Stopped；控制进程 1482589 不再存活。没有操作端 SIGINT 中止本次运行。

核对同版本 deepseek-harness-sdk 0.1.5rc1 公开源码后，问题定位为平台适配器每个 turn 新建/关闭 SDK runtime。修复让同一个 DshHarness 在 stop 前持有同一 SDK context，沿用原 session 和 Agent continuation；配置变化明确拒绝，不重命名 session、重试拒绝响应或切换 driver。

Windows/Linux 各 38 项针对性检查通过。真实 0 GPU SDK 诊断使用脚本 loopback driver，在两 turn 中执行两次工具调用，第二 turn 保留第一 turn 历史；续接输入由诊断 Agent 写出，正常停止后两个轨迹文件和 66 条记录留存。该诊断无外部模型调用和研究评分，仅证明会话生命周期修复。新的 Gemini/训练/Formal 验收仍需新的不可变快照继续。
