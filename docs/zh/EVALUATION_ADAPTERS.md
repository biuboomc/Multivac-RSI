# 统一评测配置与开源评测适配器

用户自定义 evaluator 与开源库采用相同 `evaluation_backend` 插件接口，
由运行配置的 `plugins.adapters` 显式加载，再由 target 的 `adapter` 选择。
可安装示例见 [json_accuracy](../../examples/plugins/json_accuracy/README.md)。
其真实评分、候选摘要和能力拒绝测试已通过；需要资源的后端通过
Host 注入的 `EvaluationRuntimeContext` 使用 Compute 接口，不持有调度器凭据。

平台的统一入口是 `multivac_rsi.evaluation_config.v1`。任务启动时，Task Package 可以在 manifest 中声明 `evaluation_config`；Host 读取完整配置，Agent 只收到 `agent_projection()` 生成的初始目标。

```json
{
  "schema_version": "multivac_rsi.evaluation_config.v1",
  "config_id": "my-vlm-run",
  "benchmark": "My VLM benchmark",
  "ownership": "agent_owned",
  "baseline": {"required": true, "comparison": "matched_base_model", "metric": "accuracy"},
  "targets": [
    {
      "id": "public",
      "modality": "vlm",
      "adapter": "vlmevalkit",
      "suite": "MySuite",
      "split": "public",
      "candidate_kind": "weights",
      "feedback": "aggregate",
      "metrics": [{"id": "accuracy", "direction": "maximize", "minimum_delta": 0.0}],
      "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 3},
      "resources": {"max_gpu_per_lease": 1}
    }
  ]
}
```

统一配置固定这些概念：

- **modality**：`llm`、`vlm` 或 `agent`；
- **adapter**：评测库或平台原生 backend；
- **suite/split**：评测套件和数据划分；
- **metrics**：方向、目标值、最小增量和权重；
- **candidate_kind**：`weights`、`final_model`、`source_patch`、`code` 等；
- **feedback**：投影给 Agent 的粒度；
- **stop**：尝试次数、总时长或 Agent 自主停止；
- **resources**：GPU、CPU、内存和 evaluator runtime 需求；
- **input_contract**：text/image/video/tool/environment 等公开输入能力；
- **evaluator_runtime**：Host-only image、依赖和 fingerprint；
- **baseline**：是否必须使用匹配基线和哪一个主指标比较。

## 适配器分层

| 类型 | 开源库 | 当前平台状态 |
| --- | --- | --- |
| LLM | EleutherAI `lm-evaluation-harness` | `LmEvalHarnessAdapter` 已在固定 ROLL 镜像中运行原生 ARC Easy test/2；回执绑定完整候选摘要，详见 `docs/progress/2026-10-10-lm-eval-native-runtime.md`。其他 suite、完整 Agent 任务和恢复能力仍待验证 |
| LLM/VLM | OpenCompass | catalog descriptor |
| LLM/VLM/Agent | ModelScope EvalScope | catalog descriptor |
| LLM/VLM/Agent | Inspect AI | 真实 Gemini 工具/图像输入及原生评分已验证；策略文件 code 候选的 Agent 自主两轮闭环已审计。官方任务及隔离仍未验收，见 `examples/evaluators/README.md` |

使用 `workspace-evaluation` TaskSetup 时，Compute 后端须提供成对的可选
Host 接口 `host_mount_path(handle)` 和 `agent_mount_path(handle)`：前者是
该租约在 Host 上可读取的目录，后者是同一目录在 worker 中的绝对 POSIX
路径。平台验证并只向 Agent 公布后者（`.rsi/submission_workspace.json`
及 opening brief）。候选提交路径相对该目录，而非 harness 的当前目录。
自定义后端可采用自己的挂载布局；Kernel 不猜测 `/workspace` 或任何
调度器约定。这是共享目录执行路径，不表示支持无共享存储的远端候选传输。

旧 profile/scorer 接口的兼容约束由 `LegacyEvaluationPolicy` 表达：
任务可见投影、结果诊断投影、源码/权重是否必须绑定评分器。
Host 插件通过 `register_legacy_evaluation_policy(name, factory)` 注册，
profile 的 `legacy_evaluation_policy` 显式选择；缺省沿用已配置
`score_backend` 的兼容策略。未知的显式名称会被拒绝。GPQA 的不泄漏
题目/选项/答案投影及 checkpoint 强制推理由其后端策略保留。
Broker 不依据 benchmark 名分支；现代 EvaluationBackend 的候选验证及
反馈仍由其版本化后端处理。该兼容接口不是新插件接入的首选路径。
| VLM | VLMEvalKit | catalog descriptor |
| Agent | AgentBench | catalog descriptor |
| Agent | BrowserGym | catalog descriptor，环境和分数仍由 Host 拥有 |
| Agent | SWE-bench | catalog descriptor，patch scorer 仍由 Host 拥有 |
| Agent | τ-bench | catalog descriptor |
| 原生 | `rsibench_gpqa_heval`、`posttrain_aime2025`、`ai4ai_formal` | 已有 `ScoreBackend` 接口接入；AIME 已记录 digest-pinned ROLL evaluator runtime |
| 通用 runtime | `command` | 已注册；把 `evaluator_runtime` command/receipt 接到 `ScoreBackend`，仍需在真实 evaluator image 中验证 |

“catalog descriptor”表示平台已经统一了 adapter id、模态、候选类型和 Host entrypoint 的声明；它不冒充已经安装或已经验证了该第三方库。真正运行前必须提供 evaluator image、依赖锁定、数据访问方式和 Host-only scorer，并生成 runtime receipt。

当 `ownership` 配置为 `agent_owned` 时，Task Package loader 还要求
`task_spec.extra.iteration_stop` 存在且合法。这个启动校验只保证配置完整，
最终 ownership 仍必须通过 AgentHarness、AgentGate、Monitor 和 evaluator
receipt 的 closing gate。

通用 adapter protocol 位于 `multivac_rsi.adapters`：

- `ComputeAdapter`：资源 provision、lease、wait、exec、put/get、logs、release、usage；
- `EnvironmentAdapter`：reset、observe、act、snapshot、restore、close；
- `EvaluationAdapter`：prepare、score、receipt、project_feedback；
- `ArtifactAdapter`：freeze、fingerprint、store、restore；
- `ModelServingAdapter`：deploy、health、infer、handover、stop。

`AdapterRegistry` 只按 `(kind, name)` 查找用户注册的 factory，任务配置不需要导入具体 Python 模块。第三方库的实际安装、镜像和凭据仍由 Host adapter 管理。

`CommandEvaluationAdapter` 是第一个通用 runtime：它从
`evaluator_runtime.command` 读取命令模板，用 `{candidate}`、`{target}`、
`{receipt}` 和 `{run_dir}` 注入 Host-side 路径，要求 evaluator 写出统一的
`receipt.json`（metrics、model fingerprint、可选 metadata），再由
`project_feedback()` 按 ACL 投影给 Agent。它不代表任何第三方库已安装；
真实库仍需在配置的 pinned evaluator image 中验证。

## 信息边界

Agent 初始目标只包含公开的 benchmark 名称、模态、指标、方向、候选类型和停止规则。Evaluator 命令、数据路径、gold、hidden split、访问凭据和原始逐题结果留在 Host。`EvalBroker` 再按 TaskSpec/ACL 投影 aggregate、per-item 或 pass/fail 反馈。
