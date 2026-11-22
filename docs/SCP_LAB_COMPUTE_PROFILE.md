# 算力后端作为 SCP-Lab 设备（compute profile 设计）

状态：已实现（第 9 节）。对照的上游版本为 SCP-Lab v0.1.0
（`InternRobotics/SCP-Lab`，schema `scp-lab.*.v0.1`）。

## 1. 目标与边界

把 `ComputeBackend` 统一为 SCP-Lab 设备协议的一个特例：**一个算力后端实例就是一台
SCP-Lab 设备**（例如 `rjob-project`、`docker-local`），它的各项操作是这台设备的能力，
lease/handle 是设备内部创建和管理的资源，不是设备。

- 采用 SCP-Lab 的对象与状态机：`DeviceConfig`、`DeviceDescriptor`、`DeviceState`、
  `ExecutionRequest`、`ExecutionRecord`、错误码。
- SCP-Lab v0.1 运行时不满足算力后端的需求（单执行占用、仅内存记录、仅 stdio），
  因此 multivac_rsi 自带一个按本 profile 实现的运行时，并以第 7 节的扩展补齐协议。
- 网关（`PolicyGateway`）仍是唯一的策略决策点。设备的调用方是网关和 Host 服务，
  不是 Agent；Agent 继续只经过网关和 AgentGate。
- 不在本稿范围：对外 MCP/HTTP 暴露（见 7.8）。交互会话见第 8 节，Agent 直连 ssh 见 7.11。

## 2. 对象映射

| SCP-Lab | multivac_rsi 现状 | 说明 |
|---|---|---|
| `DeviceConfig.device_id` | 无（后端无实例名） | 新增；site profile / run config 给出，如 `rjob-project` |
| `DeviceConfig.backend`（`module:function`） | run config `compute.backend`（注册名，如 `rjob`） | 注册名继续可用，解析为 `multivac_rsi.compute.backends:<factory>` |
| `DeviceConfig.options` | run config `compute.options` + site profile `rjob_*` | 已在 `55be904` 做成必填、无平台默认值 |
| `DeviceConfig.connection` | 后端选项中的 `ssh_gateway`、`identity_file` 等 | 可逐步迁入；凭据仍只在适配器内 |
| `DeviceDescriptor.device_class` | — | 固定为 `compute_backend` |
| `DeviceDescriptor.model_id` | `Capabilities.name` | 如 `rjob-rlaunch`、`local-process` |
| `DeviceDescriptor.backend_id` | 后端类 | 如 `multivac_rsi.compute.backends.rjob_rlaunch:RjobRlaunchBackend` |
| `DeviceDescriptor.descriptor_revision` | — | 解析后选项（去除凭据）+ 适配器源码摘要的 sha256；构造后固定 |
| `DeviceDescriptor.capabilities[]` | `ComputeBackend` 方法 | 见第 3 节 |
| `Capabilities`（GPU 上限、网络模式、挂载……） | `Capabilities` | 一部分编码为 `input_schema` 约束，其余进扩展字段 `compute`（7.3） |
| `DeviceState` | 无整体状态；每个 handle 有 `BackendState` | 见第 4 节 |
| `ExecutionRecord` | 同步返回值 / `ExecutionObservation` | 见第 5 节 |
| 设备内资源 | `Handle`（lease） | 通过参数引用（7.5），由 `compute.release` 释放 |

## 3. 能力集合

所有能力的 `capability_id` 以 `compute.` 开头；`access_level` 按调用方的控制范围划分。
标 *可选* 的能力只有声明了对应 multivac_rsi 能力的后端才出现在描述中。

| capability_id | 对应方法 | 级别 | 输入（`input_schema` 要点） | 结果（`result_schema` 要点） |
|---|---|---|---|---|
| `compute.provision` | `provision` | L3 | `lease_id`、`spec`（`LeaseSpec` 字段）、`policy`（`Policy` 字段，调用方受限 7.6）、`requester`、`task_id`、`run_id` | `handle` |
| `compute.status` | `status` | L3 | `handle` | `state` |
| `compute.exec` | `exec`；带 `channel` 时为交互会话通道的 `run` | L4 | `handle`、`argv`、`env`（敏感 7.9）、`timeout_s`、`channel`（可选，`session-…`） | `exit_code`、`stdout`、`stderr`、`duration_s`、`timed_out` |
| `compute.copy_in` | `copy_in` | L3 | `handle`、`src`（Host 路径）、`dst`（单元内路径） | `{}` |
| `compute.copy_out` | `copy_out` | L3 | `handle`、`src`（单元内路径）、`dst`（Host 目录） | `{}` |
| `compute.logs` | `logs` / `agent_logs` | L3 | `handle`、`since`、`audience`（`host`/`agent`） | `lines[]` |
| `compute.usage` | `usage` | L3 | `handle` | `Usage` 各字段，`null` = 未测量（不得为 0） |
| `compute.release` | `destroy` | L3 | `handle` | `final_state`、`usage`、`resource_released` |
| `compute.session_entry` *可选* | `machine_entry`（`sessions` 为真时） | L3 | `handle`、`lease_id` | `host`、`port`、`user`、`protocol`；不含密钥 |
| `compute.attach` *可选* | `attach_resource`（retention） | L3 | `handle`、`resolved_sha256`（均为可信字段） | `handle`、`resolved_sha256`；该 handle 成为设备资源 |
| `compute.workspace.restore` *可选* | `prepare_workspace_restore` | L3 | `path`（可信）、`role` | `{}` |
| `compute.runtime.install` *可选* | `install_platform_runtime` | L3 | `handle`、`archive`（可信）、`sha256`、`destination`（可信） | 命令结果 |
| `compute.execution_begin` *可选* | tracked `begin_execution` | L4 | `handle`、`request_id`、`argv`、`env`、`timeout_s` | `execution_id`、`request_sha256` |
| `compute.execution_lookup` *可选* | `lookup_execution` | L3（查询） | `handle`、`request_id` | `execution` 或 `null` |
| `compute.execution_observe` *可选* | `observe_execution` | L3（查询） | `handle`、`execution_id`、`request_sha256` | `state`、`result` |
| `compute.execution_cancel` *可选* | `cancel_execution` | L4 | 同上 | 观察到的状态（不假定已取消） |
| `compute.ssh_grant` *可选* | `ssh_grant`（`direct_ssh`，7.11） | L4 | `handle`、`grant_id`、`public_key` | `user` |
| `compute.ssh_revoke` *可选* | `ssh_revoke` | L3 | `handle`、`grant_id` | `record`（单元侧会话记录） |

`ensure_platform_rsi_dir` 是 Host 部署前的目录准备，不经网关，不属于设备能力。

约定：

- `compute.provision` 在调度器**接受**请求后即成功返回 `handle`，不等待 RUNNING；
  排队与启动过程通过 `compute.status` 和设备状态观察（`may_queue` 的后端可能长时间
  `pending`）。这样 provision 本身不会长时间占用运行时。
- `compute.exec` 同步等待命令结束，不可取消。后端声明 `tracked_executions` 时，长命令走
  `compute.execution_begin/lookup/observe/cancel`：每个后端方法一一对应一条执行记录，
  `request_id` 的幂等由后端保证（`TrackedExecutions` 不变），`execution_begin` 在后端绑定
  命令身份后即返回。
- 命令返回非零退出码是**执行成功**、结果里 `exit_code != 0`，不是 `failed`；
  `failed` 只表示基础设施失败（与 SCP-Lab "查询到的失败执行仍返回 ok" 一致）。
- `compute.copy_out` 源文件不存在 → `failed`，`error.code = "source_not_found"`
  （调用方责任）；其它传输问题 → `backend_error`。
- `compute.copy_in/out` 在后端声明 `transfer_control` 时可取消并上报进度（7.10），
  `progress = {bytes_done, bytes_total}`。`local`：取消后删除部分写入的目标；`rjob`
  （受限 tar 流）：下载在流结束后才解包，取消不留下任何东西；上传在单元内边收边写，
  取消可能留下部分目标，与失败的上传相同。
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

| multivac_rsi 情况 | `ExecutionRecord.status` | `error.code` |
|---|---|---|
| 正常返回（含非零退出码、`timed_out`） | `succeeded` | — |
| `BackendError`（基础设施失败） | `failed` | `backend_error` |
| 查询类能力（`status/logs/usage`，不占用设备）遇 `BackendObservationError` | `failed` | `observation_unavailable` |
| 有效果的能力遇 `BackendObservationError` / 结果无法确认 | `unknown` | `observation_unavailable` |
| 适配器自身检查拒绝（`ValueError`、`PermissionError`、`LeaseRejected`） | `failed` | `backend_rejected` |
| 适配器抛出其它非 `BackendError` 异常 | `unknown` | `backend_error` |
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

- `PolicyGateway` 的 lease 状态机、预算、超时、空闲释放、密钥注入保持不变。构造时它把
  后端包成 `ComputeDeviceRuntime`（设备 id `compute:<run_id>`）和 `RuntimeBackend`
  （`gateway.device`、`gateway.backend`），所有后端调用都成为设备的执行记录；`call`
  在失败时重新抛出后端原来的异常，所以网关行为不变。`Host.create` 把持久日志放在
  `<run_dir>/compute_device.jsonl`（受保护的 Host 路径）。
- `RuntimeBackend` 上的可选方法（`machine_entry`、`agent_logs`、tracked、retention、
  `ssh_*` 等）只在被包装的后端实现了它们时存在，网关用 `getattr` 探测能力的写法不变；
  不在 profile 中的方法直接委托。
- `Capabilities.unsupported()` 的检查改由描述里的 `input_schema` 约束与 `compute` 扩展
  字段共同完成；网关在提交前仍做一次检查（拒绝，不降级）。
- `TrackedExecutions`（`docs/TRACKED_COMPUTE_EXECUTIONS.md`）与 retention
  （`ResourceRetentionBackend`）成为本 profile 的持久化与幂等实现，不再是并行的另一套契约。

## 7. 协议扩展（multivac_rsi 实现，并提交给 SCP-Lab 上游）

描述、状态与记录上的扩展用正式字段名（准备提给上游），`input_schema` 内的标注用
`x-scp-*` 关键字（上游的 `input_schema` 本就允许任意键）。扩展后的 schema 版本标为
`multivac_rsi.scp-lab-compute.v0.1`；去掉扩展字段后，记录必须仍能通过上游 v0.1 schema 校验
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
   新字段 `DeviceState.durability = "durable_journal"`（`scope` 不变）。只记有效果的能力
   （查询不改变任何东西，重启不需要知道）；结果超过 64 KiB 时只记摘要。进程重启时未结束的
   执行置为 `unknown / execution_interrupted`；tracked 命令由网关原有的
   `TrackedExecutions.restore` 与 `compute.execution_lookup/observe` 重新观察，资源由
   `compute.attach` 重新附着。内存中保留最近 1000 条已结束记录（`unknown` 不淘汰），
   幂等键的有效期与之相同。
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
    与 `control.progress(bytes_done, bytes_total)`。`local` 按 1 MiB 分块；`rjob` 的受限
    tar 流（`SshSessionChannel.run_io(control=…)`）按块上报，取消或超时由看门狗结束 ssh；
    service-account 模式的 scp 路径不声明。只有方法签名接受 `control` 时运行时才传入。
11. **Agent 直连 ssh**：角色策略 `direct_ssh`（需 `allow_session`）且后端声明
    `Capabilities.direct_ssh` 时，Agent 用自己生成的每 lease 密钥登录单元自己的 sshd：
    `compute.ssh_grant` 安装公钥（带记录会话的强制命令），连接是 Host 经 AgentGate 中继
    的字节流（`lease.ssh_tunnel`，不进执行记录），lease 结束或 `compute.ssh_revoke` 时
    删除公钥并取回单元侧记录。详见 `docs/DIRECT_SSH.md`。

12. **设备与后端声明的能力**：`Capabilities.devices` 声明单元里可用的设备（封闭词表
    `multivac_rsi.compute.devices.KNOWN_DEVICES`：`kvm`、`container`），描述中为
    `compute.devices`。角色策略 `devices` 要求设备；网关构建时（Host.create）发现
    后端不提供即拒绝（`DeviceRequirementError`），`Capabilities.unsupported` 在 provision
    前再查一次。后端还可以用 `device_capabilities()` 声明本 profile 之外的能力
    （`scp_profile.declared_capability`：id 形如 `compute.<名>.<动作>`，必须要 `handle`，
    带 `declared_by_backend` 标记），并实现 `call_device_capability(id, arguments)`。
    运行时照常记录、校验 `handle` 归属；网关只让 Host 调用、只对 Host 自己的 lease，
    并由网关填入 `handle`（`ComputeClient.call_device_capability`）。

## 8. 已定事项与未决问题

- **交互会话**（已定）：`open_channel` 返回的 `SessionChannel` 留在运行时进程内
  （`RecordedChannel`，登记为 `session-<12 hex>`），由网关包成带命令审计的 `Session`；
  会话中的每条命令是一次 `compute.exec`（`channel = session-…`，`env` 必须为空），
  和普通命令有同样的执行记录。需要真正交互（PTY、scp、rsync）的角色改用直连 ssh（7.11）。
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

状态：第 1–4 步已实现。代码：`multivac_rsi.compute.scp_profile`、
`multivac_rsi.compute.device_runtime`、`multivac_rsi.compute.direct_ssh`；测试：
`tests/test_scp_compute_profile.py`（运行时）、`tests/test_scp_conformance.py`（每个适配器
的描述与上游一致性、网关记录、tracked、会话、rjob 传输控制）、`tests/test_direct_ssh.py`
（含真实 sshd 端到端）。上游 v0.1 的必需字段在测试中转录，未 vendor 完整 schema。

1. 模型与 schema：`multivac_rsi.compute.scp_profile`，含描述构建（由 `Capabilities` 与解析后
   选项生成）、能力 schema、`ExecutionRecord`/`DeviceState` 数据类；vendored 上游 v0.1
   schema 用于一致性测试。不引入 `scp-lab` 包与 pydantic 依赖。
2. 运行时：`ComputeDeviceRuntime` 包装任意 `ComputeBackend`，提供
   `list/describe/state/submit/get/cancel`，实现并发、持久日志、幂等与资源归属。
3. 网关迁移：网关调用改走运行时；行为保持不变，现有测试全部通过。
4. 适配器：`local`、`docker`、`mock-rjob`、`rjob` 声明描述；一致性测试覆盖
   每个后端的描述与记录。
5. 可选：对外 MCP 暴露（依赖 7.6、7.8）。

## 10. 接入一台新设备

以 `rjob-container`（`multivac_rsi.compute.backends.rjob_container`）为例：特权 rjob 单元，
单元内可用 `/dev/kvm` 和 Docker，评测器在一个 lease 里启动嵌套容器。

**写后端**。一个类实现 `ComputeBackend`；本例继承 rjob 适配器（只读复用，`rjob_rlaunch.py`
未改），`capabilities()` 返回自己的 `name`（即描述的 `model_id`）与 `devices`，
`device_capabilities()` 返回 `compute.container.run/exec/copy_in/copy_out/stop/remove`
（`multivac_rsi.compute.containers`），`call_device_capability` 在单元里执行 docker CLI
（argv 由 `docker.py` 的构造函数生成）。容器守护进程按需启动：先 `dockerd`，失败再用
站点给的 `dockerd_fallback_args`（如 `--iptables=false --bridge=none`）。docker 命令以
Host 可信命令运行（与 `install_platform_runtime` 相同，绕过研究进程边界）；普通
`compute.exec` 仍在边界内，嵌套容器是其中代码的边界。

**注册**。不改 multivac_rsi：运行配置用插件引用加载，与第三方设备相同：

```json
"plugins": {"compute": ["rjob-container = multivac_rsi.compute.backends.rjob_container:RjobContainerBackend"]}
```

然后在 `compute.backend` 或评测器自己的 `container_compute: {backend, options}` 里写
`"rjob-container"`。部署值全在站点 profile（`{site:container_device_charged_group}`、
`..._namespace`、`..._private_machine`、`..._ssh_namespace`、`..._image`），后端没有默认值；
启动器把站点的 rjob 访问路径（网关、用户、GPFS）也绑定给它（`launch_example.RJOB_SITE_BACKENDS`）。

**任务声明需求**。角色策略 `devices: ["container"]`（或 `["kvm"]`）；WildClaw 评测器在
prepare 时 `require_devices(("container",), caps.devices)`，在 bind 时以该角色建评测 Host；
OSWorld 同样在 prepare 时要求自己的 `container_compute` 提供 `("container", "kvm")`，
VM 在单元内的嵌套容器里运行，不再检查控制主机的 `kvm`。

**嵌套容器的通用选项**（`compute.container.run`，平台功能，不含任务名）：挂载可设
`read_only`（如只读的 VM 磁盘）；`env` 是普通配置（不放凭据，凭据走 `exec` 的 stdin 或
`copy_in`；描述里标 `x-scp-sensitive`，记录只留摘要）；`network` 除 `none/host/default`
外可为 `container:<name>`，加入同一单元里另一个嵌套容器的网络命名空间，两者经 `localhost`
互通，不在单元上占端口（单元的 sshd 占着 22，QEMU 用户态网络的端口转发不能用 `host`）。
`remove` 带 `-v`，镜像自带的匿名卷随容器删除。

**嵌套容器的加固选项**（`compute.container.run`，平台功能，全部可选、默认关闭）。用途：被评测的
进程和评测服务各在一个嵌套容器里，前者不能读到、写满或弄停后者。这些选项都只收窄权限，没有
`cap_add`、`privileged` 或额外设备：

| 选项 | 作用 |
|---|---|
| `entrypoint` | 换掉镜像自带的 ENTRYPOINT；`""` 表示清空，`command` 原样执行。runner 镜像自带 `rsi-agent-runner`，不清空的话，任何命令都会被它当作参数拒掉 |
| `add_hosts` | `[{host, ip}]`，写进容器的 hosts 文件。只能加在拥有网络命名空间的容器上；加入它的容器（`container:<name>`）读的是同一份 hosts 文件。设备会拒绝加在加入方容器上的写法，docker 本身也会拒绝 |
| `read_only_rootfs` | 根文件系统只读 |
| `tmpfs` | `[{path, size_mb, exec?, mode?}]`，限定大小的内存盘；默认 `noexec`，要执行解出来的原生模块（如 DSH 的 `koffi.node`）时才设 `exec` |
| `ulimits` | `{nofile|nproc|core|cpu|fsize|memlock|stack: {soft, hard}}` |
| `cap_drop`、`no_new_privileges`、`user` | 去掉 capability、禁止提权、换用户 |

设备在调用侧也会校验这些值，不只靠网关的 schema。

**单元的主机数据目录**（插件选项）：`rjob-container` 的 `host_data_dirs` 列出站点 GPFS
基目录下的 Host 目录，单元按同一路径挂载（`--mount=<gpfs uri>:<路径>`），供嵌套容器只读使用。
rjob 的挂载本身不是只读的，保护靠文件权限与嵌套容器的只读挂载。

**为接入改了核心的地方**（这是发现，不是本例特有）：(1) `Capabilities.devices`、角色/Policy
`devices` 与网关预检，原先没有"设备"概念；(2) profile 原先没有后端自带能力的扩展点，新增
7.12 的声明能力（`scp_profile`、`device_runtime`、`gateway.call_device_capability`、
`ComputeClient`）；(3) 后端要在单元里跑可信命令，原先只能用 rjob 的私有方法——现补了公开钩子
`RjobRlaunchBackend.run_trusted`（只增不改，不是 profile 能力，不进执行记录）；(4) 启动器按后端名绑定站点 rjob 字段，新设备要加进
`RJOB_SITE_BACKENDS`。

**实测约束**（一个部署上的特权单元）：`/dev/kvm` 存在；`/proc/sys` 可写，研究边界因此拒绝
`proc_runtime_writes`，本设备要求关闭（关闭后凭据探针通过：`/.auth` 读被拒）；
单元镜像须自带 Docker 与 QEMU（`docker/container-device/Dockerfile`）；嵌套 overlay 挂载失败，守护进程用 `dockerd_args: ["--storage-driver=vfs"]`；嵌套守护进程拉取站点镜像仓库需要凭据
（匿名拉取 401）：`registry_credential_file` 指向控制机上已有的 docker `config.json`
（站点值 `container_device_registry_credential`），经 stdin 写入单元，不进日志。

**守护进程与研究代码隔离**。研究命令在单元里是 uid 0 但能力全部丢弃
（`process_boundary`），因此受普通文件权限约束；Landlock 不管 unix socket 连接，单靠它挡不住。
守护进程的全部端点——API 套接字、exec root（containerd 套接字与 runc 状态）、data root、
镜像仓库凭据、`copy_in/copy_out` 的暂存目录（`staging/`，经可信 tar 流读写，
`RjobRlaunchBackend.run_trusted_io`）——都放在同一个 `daemon_root`（默认 `/var/lib/rsi-docker`，必须在研究可写根之外）
下，该目录属主为另一个 uid（65534）、权限 0700。守护进程与 Host 可信命令（带能力的 root）可以
进入；研究代码连目录内的名字都查不到。实测（特权单元，研究边界内）：`docker.sock`、
containerd 各套接字、凭据文件、目录列表均为 `EACCES`，`docker -H … version` 报
permission denied，单元内无抽象套接字；同一探针作为可信命令全部可达，`compute.container.*`
照常工作；暂存目录的列目录与写入同样为 `EACCES`，拷贝往返正常，`/tmp` 下不再有暂存。
余留：研究代码仍可向守护进程发信号（同 uid），只能造成拒绝服务。

