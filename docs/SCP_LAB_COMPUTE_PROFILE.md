# 算力后端作为 SCP-Lab 设备（compute profile 设计）

状态：设计稿，尚未实现。对照的上游版本为 SCP-Lab v0.1.0
（`InternRobotics/SCP-Lab`，schema `scp-lab.*.v0.1`）。

## 1. 目标与边界

把 `ComputeBackend` 统一为 SCP-Lab 设备协议的一个特例：**一个算力后端实例就是一台
SCP-Lab 设备**（例如 `rjob-project`、`docker-local`），它的各项操作是这台设备的能力，
lease/handle 是设备内部创建和管理的资源，不是设备。

- 采用 SCP-Lab 的对象与状态机：`DeviceConfig`、`DeviceDescriptor`、`DeviceState`、
  `ExecutionRequest`、`ExecutionRecord`、错误码。
- SCP-Lab v0.1 运行时不满足算力后端的需求（单执行占用、仅内存记录、仅 stdio），
  因此 rsiplat 自带一个按本 profile 实现的运行时，并以第 7 节的扩展补齐协议。
- 网关（`PolicyGateway`）仍是唯一的策略决策点。设备的调用方是网关和 Host 服务，
  不是 Agent；Agent 继续只经过网关和 AgentGate。
- 不在本稿范围：对外 MCP/HTTP 暴露（见 7.8）、交互会话的协议化（见 8）。

## 2. 对象映射

| SCP-Lab | rsiplat 现状 | 说明 |
|---|---|---|
| `DeviceConfig.device_id` | 无（后端无实例名） | 新增；site profile / run config 给出，如 `rjob-project` |
| `DeviceConfig.backend`（`module:function`） | run config `compute.backend`（注册名，如 `rjob`） | 注册名继续可用，解析为 `rsiplat.compute.backends:<factory>` |
| `DeviceConfig.options` | run config `compute.options` + site profile `rjob_*` | 已在 `55be904` 做成必填、无平台默认值 |
| `DeviceConfig.connection` | 后端选项中的 `ssh_gateway`、`identity_file` 等 | 可逐步迁入；凭据仍只在适配器内 |
| `DeviceDescriptor.device_class` | — | 固定为 `compute_backend` |
| `DeviceDescriptor.model_id` | `Capabilities.name` | 如 `rjob-rlaunch`、`local-process` |
| `DeviceDescriptor.backend_id` | 后端类 | 如 `rsiplat.compute.backends.rjob_rlaunch:RjobRlaunchBackend` |
| `DeviceDescriptor.descriptor_revision` | — | 解析后选项（去除凭据）+ 适配器源码摘要的 sha256；构造后固定 |
| `DeviceDescriptor.capabilities[]` | `ComputeBackend` 方法 | 见第 3 节 |
| `Capabilities`（GPU 上限、网络模式、挂载……） | `Capabilities` | 一部分编码为 `input_schema` 约束，其余进扩展字段 `compute`（7.3） |
| `DeviceState` | 无整体状态；每个 handle 有 `BackendState` | 见第 4 节 |
| `ExecutionRecord` | 同步返回值 / `ExecutionObservation` | 见第 5 节 |
| 设备内资源 | `Handle`（lease） | 通过参数引用（7.5），由 `compute.release` 释放 |

## 3. 能力集合

所有能力的 `capability_id` 以 `compute.` 开头；`access_level` 按调用方的控制范围划分。
标 *可选* 的能力只有声明了对应 rsiplat 能力的后端才出现在描述中。

| capability_id | 对应方法 | 级别 | 输入（`input_schema` 要点） | 结果（`result_schema` 要点） |
|---|---|---|---|---|
| `compute.provision` | `provision` | L3 | `lease_id`、`spec`（`LeaseSpec` 字段）、`policy`（`Policy` 字段，调用方受限 7.6）、`requester`、`task_id`、`run_id` | `handle`、`state`（`BackendState`） |
| `compute.status` | `status` | L3 | `handle` | `state` |
| `compute.exec` | `exec` / tracked `begin_execution` | L4 | `handle`、`argv`、`env`、`timeout_s` | `exit_code`、`stdout`、`stderr`、`duration_s`、`timed_out` |
| `compute.copy_in` | `copy_in` | L3 | `handle`、`src`（Host 路径）、`dst`（单元内路径） | `{}` |
| `compute.copy_out` | `copy_out` | L3 | `handle`、`src`（单元内路径）、`dst`（Host 目录） | `path` |
| `compute.logs` | `logs` / `agent_logs` | L3 | `handle`、`since`、`audience`（`host`/`agent`） | `lines[]` |
| `compute.usage` | `usage` | L3 | `handle` | `Usage` 各字段，`null` = 未测量（不得为 0） |
| `compute.release` | `destroy` | L3 | `handle` | `final_state`、`usage`、`resource_released` |
| `compute.session_entry` *可选* | `machine_entry`（`sessions` 为真时） | L3 | `handle`、`lease_id` | `host`、`port`、`user`、`protocol`；不含密钥 |
| `compute.attach` *可选* | `attach_resource`（retention） | L3 | `handle`、`resolved_sha256` | `handle`、`resolved_sha256` |
| `compute.workspace.ensure` *可选* | `ensure_platform_rsi_dir` | L3 | `name`（可空） | `name` |
| `compute.workspace.restore` *可选* | `prepare_workspace_restore` | L3 | `path`、`role` | `{}` |
| `compute.runtime.install` *可选* | `install_platform_runtime` | L3 | `handle`、`archive`、`sha256`、`target` | `{}` |

约定：

- `compute.provision` 在调度器**接受**请求后即成功返回 `handle`，不等待 RUNNING；
  排队与启动过程通过 `compute.status` 和设备状态观察（`may_queue` 的后端可能长时间
  `pending`）。这样 provision 本身不会长时间占用运行时。
- `compute.exec` 是唯一可能长时间运行的能力。后端声明 `tracked_executions` 时，
  `idempotency_key` 即现有 `ExecutionRequest.request_id`，`run_id` 绑定现有
  `ExecutionHandle.id`，取消走 `cancel_execution`；未声明时 exec 不支持取消。
- 命令返回非零退出码是**执行成功**、结果里 `exit_code != 0`，不是 `failed`；
  `failed` 只表示基础设施失败（与 SCP-Lab "查询到的失败执行仍返回 ok" 一致）。
- `compute.copy_out` 源文件不存在 → `failed`，`error.code = "source_not_found"`
  （调用方责任）；其它传输问题 → `backend_error`。
- `compute.copy_in/out` 在后端声明 `transfer_control` 时可取消并上报进度（7.10），
  `progress = {bytes_done, bytes_total}`；取消确认后部分写入的目标被删除。
- 能力参数中的 `handle` 只能是本设备创建并尚未释放的资源（7.5）。

## 4. 设备状态

| `DeviceState.state` | 条件 |
|---|---|
| `idle` | 调度器可达，当前执行数低于并发上限 |
| `busy` | 当前执行数达到 `max_concurrent_executions`（7.1） |
| `unavailable` | 调度器或控制面不可达（如 `rjob` CLI 失败、Docker daemon 不在） |
| `needs_attention` | 存在 `unknown` 的执行，或存在释放未确认的资源（如 `rjob stop` 失败） |

`observation`（`kind = device_reported`）的 `values`：

- `resources`：`{handle: {state, lease_id, role, created_at, released, release_unconfirmed,
  run_id}}`，`state` 取最后观察到的 `BackendState`
  （`pending/starting/running/exited/gone/preempted`），未观察过为 `null`。
- `active_run_ids`、`unreleased_resources`。

`BackendObservationError` 时设备状态为 `unavailable`，**不**改写任何资源的最后已知状态
（沿用 `docs/COMPUTE_OBSERVATION.md` 的规则）。

## 5. 执行状态与错误码

| rsiplat 情况 | `ExecutionRecord.status` | `error.code` |
|---|---|---|
| 正常返回（含非零退出码、`timed_out`） | `succeeded` | — |
| `BackendError`（基础设施失败） | `failed` | `backend_error` |
| 查询类能力（`status/logs/usage`，不占用设备）遇 `BackendObservationError` | `failed` | `observation_unavailable` |
| 有效果的能力遇 `BackendObservationError` / 结果无法确认 | `unknown` | `observation_unavailable` |
| 适配器抛出非 `BackendError` 的异常 | `unknown` | `backend_error` |
| 非可信调用方设置了 `x-scp-caller` 字段 | 拒绝 | `caller_not_trusted`（7.6） |
| 运行时重启时执行未结束 | `unknown` | `execution_interrupted` |
| 能力不满足（`Capabilities.unsupported` 非空） | 拒绝，不创建记录 | `invalid_arguments`，`details.reasons` |
| handle 不属于本设备或已释放 | 拒绝 | `unknown_resource`（7.5） |
| 资源被调度器抢占 | 对后续能力调用：`failed` | `preempted` |
| 取消已确认 | `cancelled` | — |

查询没有效果，失败即失败；有效果的调用可能已经生效，只能记为 `unknown`。
`unknown` 不自动重试（同一 `idempotency_key` 返回原记录），相关资源保持占用并使设备进入
`needs_attention`，直到后端确认。

完成证据 `completion_evidence.kind`：`scheduler_submission`（provision）、
`scheduler_record`（status/release，`details` 带调度器作业名与最终状态）、
`command_result`（exec）、`transfer_complete`（copy，`details` 带已传输字节数；
大文件不另算摘要）、`mock_trace`（mock 后端）。`physical_completion_verified` 恒为 `false`。

## 6. 网关与现有契约

- `PolicyGateway` 的 lease 状态机、预算、超时、空闲释放、密钥注入保持不变；它对后端的
  十余处调用（`provision/status/exec/copy_in/copy_out/logs/open_channel/usage/destroy/
  attach_resource`）改为通过设备运行时提交对应能力。
- `Capabilities.unsupported()` 的检查改由描述里的 `input_schema` 约束与 `compute` 扩展
  字段共同完成；网关在提交前仍做一次检查（拒绝，不降级）。
- `TrackedExecutions`（`docs/TRACKED_COMPUTE_EXECUTIONS.md`）与 retention
  （`ResourceRetentionBackend`）成为本 profile 的持久化与幂等实现，不再是并行的另一套契约。

## 7. 协议扩展（rsiplat 实现，并提交给 SCP-Lab 上游）

描述、状态与记录上的扩展用正式字段名（准备提给上游），`input_schema` 内的标注用
`x-scp-*` 关键字（上游的 `input_schema` 本就允许任意键）。扩展后的 schema 版本标为
`rsiplat.scp-lab-compute.v0.1`；去掉扩展字段后，记录必须仍能通过上游 v0.1 schema 校验
（用作一致性测试）。

扩展分两类，一致性测试的处理不同：

- **字段扩展**（新增字段，如 `max_concurrent_executions`、`active_run_ids`）：删除即可。
- **取值扩展**：上游 schema 把 `DeviceState.scope` 定为常量 `this_server_process`，
  把 `execution_mode` 限定为 `schema_validation/official_simulation/mock/hardware`，
  所以第 2、3 项的新取值不能只靠删字段通过校验。为此，持久化范围放在新字段
  `DeviceState.durability`（`scope` 保持上游常量）；`execution_mode = compute`
  在一致性投影中按 `hardware` 校验（两者都要求后端确认资源释放）。
  `active_run_ids` 与上游的 `active_run_id` 同时给出（后者取最早的未结束执行或 `null`）。

1. **并发**：`DeviceDescriptor.max_concurrent_executions`（整数或 `null` 表示不限）；
   `Capability.occupies_device`（默认 `true`，查询类能力为 `false`）；
   `DeviceState.active_run_ids`（替代单值 `active_run_id`）。只有达到上限时才返回
   `device_busy`。
2. **持久化**：执行记录、幂等键（请求指纹）和资源表写入持久日志（v1 为运行时自己的
   追加式 JSONL，每条 fsync，末行损坏时忽略；与 `retention_journal` 的合并在第 4 步）；
   新字段 `DeviceState.durability = "durable_journal"`（`scope` 不变）。进程重启时，未结束的执行若后端能重新
   观察（tracked `lookup/observe`、retention `attach`）则恢复，否则置为 `unknown`。
3. **执行模式**：`execution_mode` 增加 `compute`——对真实资源有效果但非物理；与
   `hardware` 一样要求后端确认资源释放（`device_released` 不按"软件即释放"处理）。
   `DeviceDescriptor.compute` 携带 `Capabilities` 中无法写成 schema 约束的声明
   （`exclusive`、`may_queue`、`may_preempt`、`measures_gpu_time`、`protected_runtime`、
   `offline_loopback`、`retained_workspace_restore` 等）。
4. **能力级取消**：`Capability.cancellation_supported`，覆盖设备级同名字段
   （tracked 的 `compute.exec`，以及后端声明 `transfer_control` 时的 `compute.copy_in/out`；
   设备级字段为任一能力可取消）。
5. **设备内资源**：`input_schema` 注解 `"x-scp-resource": "compute.lease"` 标记引用设备
   所建资源的参数；运行时校验归属与未释放；新增错误码 `unknown_resource`；
   `ExecutionRecord.resource_released` 表示资源（而非设备）已释放。
6. **调用方受限参数**：注解 `"x-scp-caller": "trusted"` 标记只能由可信调用方（网关）
   设置的字段（`policy.*`、`requester`）。任何对外暴露层必须剔除或拒绝这些字段。
7. **错误码**：上游 `ExecutionError.code` 是自由字符串，上游运行时使用
   `backend_error`、`backend_unavailable`、`device_busy`、`invalid_arguments`、
   `unknown_capability`、`unknown_device`、`unknown_run`、`cancellation_unsupported`、
   `timeout` 等。本 profile 另行定义 `observation_unavailable`、`preempted`、
   `source_not_found`、`unknown_resource`、`caller_not_trusted`、`execution_interrupted`
   （见第 3、5 节），一致性测试不依赖上游识别它们。
8. **传输与鉴权**：v1 只做进程内调用；对外 MCP/HTTP 暴露需先定义鉴权与 7.6 的执行方式，
   另行设计。
9. **敏感参数**：注解 `"x-scp-sensitive": true` 标记值不得进入记录与日志的参数
   （`policy.env`、`compute.exec` 的 `env`）。后端收到原值；`request.arguments` 与
   `effective_arguments` 中只保存 `{redacted: true, sha256, keys}`。幂等指纹在内存中按原值
   计算，日志里只存指纹。
10. **传输控制**：后端 `supports("transfer_control")` 时，`copy_in/copy_out` 接受
    `control: TransferControl`，按块调用 `control.check()`（取消时抛 `TransferCancelled`）
    与 `control.progress(bytes_done, bytes_total)`。目前 `local` 实现；`rjob` 在第 4 步。

## 8. 已定事项与未决问题

- **交互会话**（已定）：`open_channel` 返回的 `SessionChannel` 留在运行时进程内，由网关
  包成带命令审计的 `Session`；会话中的每条命令在第 3 步记为一次 `compute.exec`
  （`channel = "session"`），这样会话命令和普通命令有同样的执行记录。
  `compute.session_entry` 只给出连接入口（不含密钥），仅声明 `sessions` 且实现
  `machine_entry` 的后端提供。
- **大文件拷贝**（已定）：允许进度上报与取消，见 7.10。
- **`descriptor_revision` 的范围**（已定）：`sha256(profile, backend_id, 非机密选项,
  适配器源文件 sha256)`。非机密选项含镜像到解释器的映射（`worker_python_by_image`）
  等站点配置；名字含 `identity/key/token/secret/password/credential/transport` 的选项
  不进入描述与修订号。修订号对一个运行时实例固定；配置或适配器变更后，新进程有新修订号，
  旧执行记录保留各自的 `descriptor_revision`，已存在的资源通过 retention 的
  `resolved_sha256` 重新附着（`attach_resource`），不按新配置重建。
- **上游协作**：暂不考虑。

## 9. 实施步骤

状态：第 1、2 步已实现（`rsiplat.compute.scp_profile`、`rsiplat.compute.device_runtime`，
测试 `tests/test_scp_compute_profile.py`）；上游 v0.1 的必需字段在测试中转录，未 vendor
完整 schema。

1. 模型与 schema：`rsiplat.compute.scp_profile`，含描述构建（由 `Capabilities` 与解析后
   选项生成）、能力 schema、`ExecutionRecord`/`DeviceState` 数据类；vendored 上游 v0.1
   schema 用于一致性测试。不引入 `scp-lab` 包与 pydantic 依赖。
2. 运行时：`ComputeDeviceRuntime` 包装任意 `ComputeBackend`，提供
   `list/describe/state/submit/get/cancel`，实现并发、持久日志、幂等与资源归属。
3. 网关迁移：网关调用改走运行时；行为保持不变，现有测试全部通过。
4. 适配器：`local`、`docker`、`mock-rjob`、`rjob` 声明描述；一致性测试覆盖
   每个后端的描述与记录。
5. 可选：对外 MCP 暴露（依赖 7.6、7.8）。
