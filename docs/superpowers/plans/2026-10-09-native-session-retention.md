# 释放前留存原生 Harness 轨迹

GPQA 五轮行为与冻结回执已验证，但完整 DSH 会话未从 ephemeral worker 导出。现有 SDK adapter 已写 `.rsi/harness_trajectory.jsonl`，原生 SDK 还保存本会话 zstd JSONL；不能假设这些文件会留在控制端共享挂载。

1. 增加 Harness 的原生轨迹能力声明及 TraceSource 接口，文件格式/位置归 adapter。DSH 声明本次 SDK 事件文件及对应 session 文件；公共 exporter 不读取认证配置或替 Agent 发出操作。
2. `agent.evidence` 配置 native_trace=disabled/optional/required 和总解压字节上限。配置通过控制端注入，Agent.env 不得覆盖；旧直接 worker API 默认 disabled，通用配置默认 optional，正式示例显式 required。
3. worker 在 Harness 关闭后导出本会话 JSONL；对已知进程凭据和凭据字段脱敏。只处理声明的 JSONL/zstd JSONL，不截断成假完整记录。manifest 记录 engine/session、文件摘要、原始来源摘要与行数。超限、损坏、链接或缺失记录明确失败。
4. Host 在 Compute lease 释放前取回，独立校验 manifest、engine/session、文件摘要、原生行数和凭据残留；保存到私有证据目录。Monitor 只记录摘要与关联，不向 Agent/父层透传整段内容。
5. required 失败影响会话验收并保留原始 Agent 结果，不能因为证据缺失重新启动研究；optional 保留失败回执。所有路径仍释放原 worker。
6. 测试错误 session、损坏归档、脱敏、大小限制、链接拒绝及 get-before-release 顺序。使用真实 DSH SDK + 脚本本地 driver 生成工具调用，随后回收运行目录，证明 Host 证据仍可读取；这不是 Gemini 研究验收。通过后同步任务分支，AI4AI 新实跑再确认真实模型轨迹。

此工作不代替 Monitor 的字段级跨层 ACL、不证明 Agent 无法篡改原生日志，也不完成全局预算/恢复。总体五任务与公共平台目标保持不变。

2026-10-09 实现与验证：Windows 针对性 51 passed/1 Unix skip；Linux 85 passed。实际零 GPU worker 上的 DSH SDK + 脚本 driver 保留两个文件、40 条原生记录，工具完成一次认证 ping，凭据变量未出现在工具进程；回收 worker 后 Host 归档仍验证通过。诊断脚本报告误读不存在的 ping audit 文件，其错误未掩盖；通过保留原生工具结果和调度器终态进行只读核验。下一次 Gemini 实跑需确认同一路径；此前 GPQA 原生文件未自动导出，不能追溯补造。
