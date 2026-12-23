# Agent 驱动与任务模型分层

平台把一个 RSI 运行拆成两条模型链路。**Agent driver** 生成主 Agent 的下一轮行动；**target model** 是任务包训练、部署和评测的模型。`GenerationRegistry.serve_url` 只属于 target model，不能自动成为 Agent driver。

## 模块

| 模块 | 责任 | Agent 是否可见 |
| --- | --- | --- |
| `AgentContext` / `AgentGate` | 给 Agent 提供任务视图、租约、训练、推理、内部检查和受限反馈 | 是（投影后的接口） |
| `ThreeBlockKernel` / `InnerLoop` | `Execute → Test/Observe → Reflect/Improve` 的循环骨架 | 由 Agent 决定内容 |
| `AgentHarness` / `HarnessExecutor` | 持久会话、工作区、工具和多轮状态；当前有 `claude-code/codex/dsh/opencode/pi` 五个适配器（harness id 必须显式指定；唯一的声明处是 `harness_engine.BUILTIN_ENGINES`，`python -m multivac_rsi.harness_engine` 打印它） | Agent 运行时 |
| `AgentDriver` | 主 Agent 使用的模型推理接口，计量 token、健康状态和模型指纹 | 只通过调用结果 |
| `Host` / `PolicyGateway` | 预算、租约、秘密、审计、恢复和信息边界 | 否 |
| `Monitor` / `TrajectoryJournal` | 方法准入、反作弊、证据完整性、轨迹审计和 gate/cycle 状态监控 | 否 |
| task package / `EvalBroker` | 任务数据、训练命令、solver、split、原始 evaluator 和 hidden eval | hidden 部分不可见 |
| `GenerationRegistry` / `serve.py` | target 权重复制、部署、健康检查、代际交接 | 只暴露被允许的 endpoint 元数据 |

`AgentDriver` 的稳定 contract 是 `complete`、`health`、usage 快照和
`fingerprint()`。指纹只表示 controller model identity；endpoint、API key
和 provider-specific secret 不进入 Agent projection。

## 驱动方式

`src/multivac_rsi/agent_driver.py` 提供统一的 `OpenAICompatibleDriver`。vLLM、SGLang、LiteLLM、NewAPI 等只要提供 `/v1/chat/completions` 和 `/v1/models`，都可以接入：

```python
from multivac_rsi import OpenAICompatibleDriver, Host

driver = OpenAICompatibleDriver.local_serve(
    "http://127.0.0.1:8000/v1", model="my-agent-model"
)
host = Host.create(task, backend, run_dir, agent_driver=driver)
```

如果使用 `HarnessExecutor`，传入同一个 `AgentDriverSpec`（或设置 `RSI_AGENT_BASE_URL`、`RSI_AGENT_MODEL`），平台会一次性把 endpoint/model 映射给 Codex、DSH、OpenCode 和 Pi。映射只发生在 harness 进程环境中，API key 仍由 Host/进程秘密边界管理，不写入配置、ledger 或轨迹。

服务商 API 适配只是 `OpenAICompatibleDriver` 的另一种 `kind`（`openai_compatible`）；它和本地 serve 走同一接口，不再把 NewAPI 的环境变量约定当成平台核心。`health()` 只做 readiness，`describe()` 返回 endpoint、model fingerprint 和 usage 统计，但不返回密钥。

`AgentDriverSpec.api_protocol` 可声明 `chat_completions` 或 `responses`，并通过 `output_limit_parameter` 指定对应额度字段；配置必须完整传递到 worker 和 Harness。冻结的 runtime driver 优先于兼容环境变量；仅未提供 runtime driver 时读取统一的 `from_env` 映射。DSH 的 Responses 路径使用其已安装的 `llm-pi-ai` 配置 overlay，模型名不决定参数格式。当前额度、真实 SDK 验证和渠道限制见 [生成额度与协议](../AGENT_GENERATION_ALLOWANCE.md)。

配置启动将持久预算的起始时间转换为绝对截止时间，传给 Agent Runtime。worker 重启不会重新获得完整运行时长，工作区里的 inventory 也不能延长截止时间。循环在每次新模型轮次之前及返回后检查截止时间；当前还不能在轮次中途精确取消模型请求，也不代表已重接原 worker/session。研究停止规则与 driver 单次请求的 7200 秒超时分别生效，详见 [截止时间证据](../progress/2026-10-10-agent-deadline-authority.md)。

DSH SDK 的默认 `deepseek-official` 路由可用于 OpenAI-compatible 网关或本地 serve。driver 的 `timeout_s`（进程映射为 `RSI_AGENT_TIMEOUT_S`）同时绑定 SDK 的 RPC 响应期限与 provider 的 `streamIdleTimeoutMs`；7200 秒对应 7,200,000 ms 的流空闲期限。后者通过 SDK 官方 loader overlay 设置，文件只含配置值，不含 endpoint 或密钥。SDK 的 RPC deadline 不限制 `run()` 持续等待 session 通知的整次 turn；它也不能替代模型 provider 的流超时。其他已注册 provider 需由对应适配器落实超时语义，不能依据这一默认路由的诊断宣称全部 provider 已验证。

配置组合检查已在真实安装的 SDK 上执行，Windows/Linux 相关检查各 42 项通过，见 [超时绑定证据](evidence/2026-10-09-dsh-provider-timeout-binding.json)。这不是两小时真实模型请求的验证，也无法阻止上游网关提前关闭连接。AI4AI v7 的既有快照未热安装此修复，原有 SDK TIMEOUT/TRANSPORT 事件仍保留。

## 一次任务的调用顺序

DSH 会话的审计轨迹与恢复 checkpoint 分开配置：`agent.evidence.native_trace` 保存脱敏的审计 JSONL；`agent.evidence.native_checkpoint` 可设为 `disabled`（默认）、`optional` 或 `required`，保存可恢复的原始 text-session 文件。checkpoint 不改写原始字节，发现凭据、未结束轮次、附件依赖或身份不一致时拒绝保存；`required` 失败会使运行报告失败。Host 在释放 lease 前校验并保存在私有 `agent_process/native_checkpoint/`，不通过 Monitor 反馈投影给 Agent 或父层。

目前原生 checkpoint 只支持 DSH text session。实际 SDK 已验证 checkpoint 导出到归档、安装进新 profile、恢复历史与继续工具操作；使用0 GPU脚本 driver，未证明 AAR/AI4AI 真实续跑、旧 worker 重接或完整工作区恢复。详见 [原生恢复证据](../progress/2026-10-10-native-dsh-restoration.md)。不得将脱敏审计 archive 直接作为原生 checkpoint 使用。

1. Host 读取任务包并创建 Agent driver；target model 尚未因此成为 controller。
2. Harness 在 Agent workspace 中启动，读取 driver 配置并维护会话。
3. Agent 通过 `AgentContext` 观察允许的信息，向 `AgentGate` 请求 `TRAIN/INFER/DEPLOY` lease。
4. Host 执行训练、部署和 hidden evaluator；Agent 只收到任务声明允许粒度的反馈。
5. `Monitor` 在 Host 侧检查方法声明、候选路径、反作弊规则、证据链和轨迹；它可以拒绝不合规提交，但不替 Agent 编写 rationale，也不把 hidden 分数写进 Agent 轨迹。
6. Agent 修改样本、solver 或训练配置，重复内循环；外循环由任务包控制轮数/时间/停止条件。
7. 目标代际切换时，Host 健康检查新的 target serve，再更新 `GenerationRegistry`；这不会改变 Agent driver，除非任务配置显式要求切换。
