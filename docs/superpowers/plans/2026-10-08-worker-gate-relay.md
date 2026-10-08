# Worker 工具 Gate 身份传递

实跑发现 DSH subprocess 层会删除环境变量名含 KEY/PASSWORD/SECRET/TOKEN 的继承值。runner 与 SDK 收到令牌不等于 shell 工具收到令牌。当前 Agent 自行构造 wrapper 后继续；不修改或重启这个活会话。

实现方案：worker 内可配置一个 Unix socket relay，捕获本次 Agent 的 TCP Gate 令牌并仅在内存中使用。CLI shell 只继承 Unix endpoint；relay 为首次 JSON 请求附加固定 Agent 身份，随后透明转发协议流。上游 Host Gate 继续执行授权、预算、审计和协议，relay 不接收可选上游地址，不改变身份，也不发起研究请求。

1. 实现 relay 生命周期、初始请求大小限制、socket 权限、完整交互流与关闭。错误输出不得携带请求、上游异常或令牌。
2. Compute worker 配置 `tool_gate_transport=unix_relay|direct`，默认 relay；仅作用于 worker runner，保留旧启动兼容。缺失令牌/Unix socket 能力时在 Harness 前失败。
3. runner 使用 relay 的生命周期包裹 Harness；进入时移除工具环境中的 Gate token，退出时关闭并恢复原环境。基线/研究/停止逻辑保持原调用来源。
4. 验证真实 TCP Gate 身份、拒绝伪造请求令牌、交互流、长请求及资源回收；在实际安装的 DSH SDK 中用本地脚本模型执行纯基础设施 ping，验证 shell 到 relay 到 Gate，不计入研究闭环证据。

保留当前研究会话及五任务目标。此接口适配不提供网络隔离或额外授权。

## 已验证状态

实现完成并通过当前源码 Linux 75 项相关测试；Windows 可用选择 45 passed、6 个 Unix flow 跳过。额外 Windows staging 选择因已有 symlink 特权限制失败，该用例由 Linux 覆盖。

实际原生 DSH SDK 使用隔离 HOME/profile 和脚本 HTTP driver，执行一次工具调用；精确确认 shell 的 Gate/driver key 均不存在，并通过 relay 完成一次固定 Agent 身份的测试 Gate ping。提供 `scripts/probe_dsh_gate_transport.py` 供安装环境自检。该检查不调用真实模型服务，不算五任务验收。

证据：`docs/evidence/2026-10-08-worker-gate-relay.json`。当前活研究会话未替换代码；它已自主完成第一轮真实 CUDA SFT 和 full100 评分，仍需剩余轮次、最终选择及审计。
