# RFC 逻辑设备与受控交互

**状态**　提议稿，供实现与评审。基线为 Multivac-RSI 主线 `d3f369dd`，2026-12-15。本文定义设计与验收；PR 1 起分阶段实现。

**建议先合并一个小范围实现。** 在保留现有算力路径的条件下，让一个不申请算力的只读数据源和一个使用现有算力租约的设备共用发现、授权和审计入口。验证通过后，OSWorld 与 SpatialRT 可分两条分支迁移。

## 1. 设计边界

论文的四个自由度保持不变。逻辑设备是 Medium 的一种实现。设备向平台声明外部能力，Host 决定本次运行允许哪些调用、可见哪些结果。Loop 的 Observe 是研究步骤，Observation 是交付给某个角色的信息，Monitor 记录过程。三者可以关联，也可以各自独立使用。

| 概念 | 在本设计中负责什么 |
|---|---|
| `DeviceSpec` | 调度时判断节点是否有 KVM、EGL、容器等能力。保留 `multivac_rsi.devices` 和现有公共导出 |
| `LogicalDevice` | 可单独绑定、具有稳定标识和能力描述的外部系统，例如一个算力后端、桌面环境、模拟器或只读数据源 |
| `Component / Collection` | 单个设备与一组可独立选择的设备。集合只负责发现和选择，不能授予整组权限。一个集群只暴露一个后端时仍是一个 Component |
| `Capability` | 设备能提供的具体操作。`observe / act / collect / execute / manage` 是首批分类，不能据此推断权限或方法签名 |
| `Access mode` | 具体能力的访问方式。`managed` 由 Host 调用受控操作，`leased` 在批准的资源与数据边界内运行 Agent 程序。一个设备可以同时提供两种方式 |
| `Observation` | 可见数据的来源、模态、变换和交付约束。截图、视频和轨迹是数据。独立提供这些数据的系统才需要登记为设备 |

设备分类用可拓展的字符串。保留 `compute_backend`，适用于 CPU 和 GPU。例子包括 `environment`、`simulator`、`dataset`、`sensor`、`service`。核心不能按类别名、任务名、模型名写调度分支。首版不引入网络服务、物理设备控制或通用远程命令代理。

## 2. 哪些代码复用，哪些留在原处

[现有 SCP-Lab 算力规范](SCP_LAB_COMPUTE_PROFILE.md) 是 Multivac 在 SCP-Lab v0.1 对象上实现的内部 profile。不要声称上游协议已覆盖下面所有拓展。

| 当前入口 | 实现要求 |
|---|---|
| `src/multivac_rsi/compute/scp_profile.py` | 复用描述、状态、执行记录的版本及已有 Schema 子集。现有 `declared_capability` 要求活跃 handle 和 compute 命名空间，不能用于无租约的数据源 |
| `src/multivac_rsi/compute/device_runtime.py` | 将校验、通用执行记录与日志原语逐步提取。`ComputeDeviceRuntime`、`RuntimeBackend`、资源恢复和传输仍归算力实现。不得直接将默认 `trusted=True` 的 `call()` 暴露给 Agent |
| `src/multivac_rsi/compute/gateway.py` | `PolicyGateway` 继续负责算力准入、授权、资源归属和结算。现有后端实例和租约只绑定一次，逻辑设备不得再创建一层资源 |
| `src/multivac_rsi/task_actions.py` | 复用本次运行已绑定的 `TaskActionRegistry` 和现有冻结、执行、查询流程。每个操作只有一个执行者 |
| `src/multivac_rsi/observation/` | 保留 Source、Channel、Transform、Delivery、Plan、预检及封存检查。设备可提供 Source，不能自行决定谁可见 |
| `src/multivac_rsi/host.py`、`src/multivac_rsi/agent_gate.py` | Host 在启动时绑定，AgentGate 只接受已授权请求。正式评测仍归 EvalBroker，不把评分、取封存数据做成通用设备调用 |

建议新增 `src/multivac_rsi/logical_devices/`，只放协议、发现与运行期绑定、设备调用分派、通用记录。任务实现放到各自拓展包。依赖方向为具体设备实现依赖公共契约，公共契约不导入具体任务。优先基于第二种实际设备提取公共代码，避免先复制整套算力运行时。

## 3. 从声明到有效权限

### 3.1 发现与绑定

1. 通过独立 entry point `multivac_rsi.logical_devices` 发现受信任的工厂。`LogicalDeviceRegistry` 解析指定的 Component 或 Collection 成员。注册名冲突、选择不存在的成员、重复设备 ID 均在启动时拒绝。
2. 任务包声明允许的能力、数据来源、角色和最大范围。运行配置选择设备和访问方式并收窄上限。站点配置提供实际后端、资源和凭据。Agent 不能指定导入路径、凭据或运行时注册新实现。
3. Host 解析设备描述，按角色、层、用途和数据划分求交集。能力、作用域取交集，数值上限取最小值。缺少授权默认拒绝。显式请求越权、必要能力缺失、描述不一致或无法落实隔离时，启动失败并指出配置项，禁止自动降级。
4. `Host.bind_devices(registry)` 在 Agent 启动前只执行一次。记录成员列表、描述版本、非敏感策略和观测计划摘要。活动运行的绑定不可热替换。恢复运行时核对摘要，无法核实时拒绝扩权或自动重放。

**有效授权 = 设备能力 ∩ 站点许可 ∩ 任务上限 ∩ 运行选择 ∩ 当前身份与阶段许可。** 设备的能力描述只能证明它能做什么。`outer_agent`、`inner_model` 是观测接收方，与算力租约角色、进程身份和递归层分别校验。

**首版最小 Python 契约**（签名示意，均为 Host 进程内接口）。工厂的 `members()` 仅返回公开的成员索引。单设备只返回一个成员，允许省略 `member`；集合要求显式选择。工厂不得在发现时申请算力。`open()` 只接收可信站点解析后的参数。

```python
class DeviceProvider(Protocol):
    def members(self) -> Mapping[str, Mapping]: ...
    def open(self, member: str, options: Mapping) -> LogicalDevice: ...

class LogicalDevice(Protocol):
    def describe(self) -> Mapping: ...
    def state(self) -> Mapping: ...
    def close(self) -> None: ...

class ManagedOperations(Protocol):
    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping) -> OperationRef: ...
    def lookup(self, ctx: CallContext, operation_id: str) -> OperationRef: ...
```

`CallContext` 由 Host 创建，包含运行、身份、层、作用域、请求身份、版本及必要的已授权服务引用。`OperationRef` 以 Host 预留的操作 ID 关联底层回执与状态。只提供 leased 的设备不实现 managed 分派，绑定时要解析到现有租约入口与 SDK。声明了能力但缺少匹配执行者时预检拒绝。`close()` 必须可重复调用，只回收本绑定拥有的资源，不释放共享计算后端。

### 3.2 描述与绑定契约

沿用 `scp-lab.device-descriptor.v0.1`、`scp-lab.device-state.v0.1` 和 `scp-lab.execution.v0.1`。下表是新增约束和本地拓展字段，不能替代完整 SCP-Lab 对象。通用协议校验和 compute profile 的兼容性测试分开。

| 位置 | 必需内容与含义 |
|---|---|
| 内部设备描述 | `device_id`、`device_class`、`descriptor_revision`、`capabilities[]` 及 profile 所需元数据。版本摘要覆盖实现、非敏感配置、能力 schema 和集合成员变化 |
| 每项能力 | `capability_id` 是设备内唯一的稳定名称，另含 `version`、`input_schema`、`result_schema`、`completion_criteria`。按本地拓展 `family`、`access_modes` 说明操作类别和允许方式 |
| 可选能力属性 | `observation_sources` 列出可供显式绑定的来源；`cancellation_supported` 和恢复能力默认关闭。访问方式不同且参数或结果语义不同时，使用不同能力 ID |
| 运行绑定 | `device_id`、`provider`、可选 `member`、`grants[]`。每项授权列出 `capability_id`、`mode`、`audience`、`split`，可加受支持的 `limits`。身份和数据划分均来自受信上下文 |
| 对 Agent 的描述 | 只列当前身份允许的公开能力、参数、结果、限额、可用性和调用方式。不得透传原始描述、资源句柄、后端地址、主机路径、隐藏任务或其他运行的状态 |

示例为拟议的运行配置片段。不同任务分别使用对应条目。预检还需匹配各自任务上限与站点配置。

```json
{
  "logical_devices": [
    {
      "device_id": "desktop",
      "provider": "osworld",
      "grants": [
        {
          "capability_id": "desktop.collect",
          "mode": "managed",
          "audience": "outer_agent",
          "split": "synthetic",
          "limits": {"max_tasks": 8, "max_steps": 30, "max_parallel": 2}
        }
      ]
    },
    {
      "device_id": "sim",
      "provider": "spatialrt",
      "member": "nav3d",
      "grants": [
        {
          "capability_id": "sim.collect",
          "mode": "leased",
          "audience": "outer_agent",
          "split": "train"
        }
      ]
    }
  ]
}
```

`provider` 和 `member` 是新接口下的示例名称。任务类型、角色及可用划分均由绑定校验，核心没有 OSWorld 或 SpatialRT 特判。

## 4. AgentGate 的公开接口

**统一授权边界，保留不同的执行粒度。** 所有新能力授予都由 Host 决定。已发布的文件读取、评测适配器逐步注入、租约内的高频模拟器调用无需逐帧远程请求。不能声称每个 SDK 调用都可被平台审计。

| 操作 | 请求字段，省略已有 Gate 信封 | 返回 |
|---|---|---|
| `device.list` | 无 | 当前调用者可发现的设备 ID 与公开类别 |
| `device.describe` | `device_id` | 授权后的能力视图和 `descriptor_revision` |
| `device.call` | `device_id, capability_id, expected_descriptor_revision, request_id, arguments` | 只提交 managed 操作。返回 `operation_id, status`，已完成可附经过校验的 `result` 或产物引用 |
| `device.state` | `device_id`，可选 `operation_id` | 无操作 ID 时返回受限设备状态。有 ID 时仅返回本身份有权查询的操作状态及可见回执 |

`device.call` 不能调用原始 `compute.*`、评测裁决、设备管理内部函数或任意模块。对 leased 能力，`describe` 展示现有 `lease.*` 入口、获准的 SDK 和资源约束。使用错误入口时拒绝并给出正确入口，不自动申请资源。文档与 CLI 同步更新 `src/multivac_rsi/gate_ops.py`、`src/multivac_rsi/activity/gate_places.py` 及相关测试。

**最小请求例**，用于第一阶段的只读 fixture。`sample-7` 是 Host 已发布的样本引用，不能解释成文件路径。

```json
{
  "op": "device.call",
  "device_id": "practice",
  "capability_id": "dataset.read",
  "expected_descriptor_revision": "revision-from-describe",
  "request_id": "read-007",
  "arguments": {"sample_id": "sample-7"}
}
```

**最小回执例**，只展示成功响应的数据部分。

```json
{
  "operation_id": "op-007",
  "status": "succeeded",
  "result": {"artifact_ref": "artifact-007"}
}
```

请求和结果均按本次绑定校验，顶层未知字段拒绝，参数对象默认关闭额外属性。请求标识是非空字符串，重试不得复用同一标识表达不同意图。能力 schema 只允许已支持的关键词，未知的验证约束在加载时拒绝。`x-scp-caller`、`x-scp-resource`、`x-scp-sensitive` 要由运行时显式执行，不能只调用 JSON 校验器。`trusted`、身份、Host 路径、底层 handle、可见范围和划分不得由 Agent 注入。

### 4.1 执行与恢复

- 先核对本次运行、层、身份、操作和预算，再校验版本与入参，最后分派。未绑定、跨运行访问与不可见对象统一返回受限错误，禁止泄露隐藏资源是否存在。拒绝也要有审计事件。
- 在副作用前持久化请求身份。键包含平台运行、层、调用身份、设备和请求 ID，指纹包含能力、版本、规范化参数及冻结输入摘要。相同键和指纹只返回原操作；同键不同指纹返回冲突。并发重复提交和重启后重试均需验证。
- 原操作状态沿用 `accepted → running → succeeded / failed / cancelled`。结果无法判定时标记 `unknown` 并阻止重派，直到与原执行者核实结果。查询超时不代表失败或资源已释放。取消、恢复和强制截止只在底层确有能力时声明。
- 设备调用不是计费单位。逻辑操作关联已有租约回执和代理用量，GPU 时间仍由 `PolicyGateway` 结算，模型调用仍由原计量路径结算。共用租约只记录引用，未测量值保留未知。一次业务调用可以关联多条底层执行记录。
- 复用 `DeviceJournal` 的写入原语。现有 compute 日志仅覆盖部分操作，另由 Gate 记录授权、拒绝、发布和结果摘要。区别平台 run ID、逻辑 operation ID 与 SCP 执行记录的 run ID。只记录批准字段、产物引用、资源回执、耗时和版本，禁止原始参数或结果默认落盘。Host 私有账本与 Agent 可读视图分离。

## 5. Observation 与数据发布

绑定设备时可以发现观测源，**发现不能自动发布**。任务通过 [Observation 声明](OBSERVATION.md) 显式绑定来源、角色、模态、变换和交付，运行时只能收窄。沿用现有 manifest 和 `observations.json` 语义。首版新增的设备来源适配到既有 Source 接口，不能同时在设备和配置中维护两份生效规则。

1. `workspace_file` 交给外层 Agent 的只限已批准材料。`step_request` 给被测模型每一步的任务输入。`session_inline` 只给当前实例的被测会话。授权给被测模型的输入不能自动导出到研究工作区。
2. 封存材料不挂载到训练或研究环境。需要隔离的任务若缺少必要的划分、指纹或隔离能力，预检失败。内容摘要查重只识别已登记的同字节副本，无法替代工作区、挂载和网络隔离。
3. 派生观测的读者范围不能超过所有输入允许范围的交集，继承数据来源和划分。任务允许的聚合反馈由独立评测路径生成。禁止借变换、日志、错误消息、缓存或 Monitor 反向发布原始评测数据。
4. 设备返回产物经 Host 校验归属、路径、类型、大小和接收角色后才可发布。产物引用在读取时复核授权。执行已完成但发布被拒时，保留私有执行回执，向调用者返回发布失败，不自动重跑。
5. 租约内的张量可留在本地 SDK。若要发布到工作区，必须定义受支持的导出格式和容量上限。不要把任意张量伪装成图片通道。

## 6. 两条实际迁移路径

### OSWorld · managed

以现有任务说明 `examples/task_packages/osworld_harness/agent_protocol_weights.md` 和运行配置 `examples/run_configs/self_osworld_weights_27b.json` 为基线。

- `desktop.collect` 映射现有 `cua_rollout`。提交与执行是不同意图，`arguments` 使用 `phase=submit` 加工作区内受限的 `path`，或 `phase=execute` 加已冻结的 `method_id`。两阶段用不同请求 ID，执行仍绑定原清单和候选。不得合并为自动执行。旧的 `action.*` 与新入口共享操作存储、身份校验和底层执行者。
- `screen` 仅供 inner_model。练习录像与合成批次的自采轨迹保持不同来源。封存录像不发布。保留指纹筛查、冻结输入、离线 VM、并发与步数上限、候选有效性和模型计量。
- 分别测试共享 Driver、按需模型服务和已训练候选。不要承诺总是零新增 GPU。当前超时停止派发新任务，不能宣称已中断在途任务。首版不暴露实时桌面控制、取消或断点恢复。

### SpatialRT · leased

- 复用既有训练租约、只读 SDK 和 `lease.exec`。Host 根据绑定选择允许的训练环境，租约内的 `reset/step` 与批量采集保持本地执行。若同一运行有多个绑定，在租约申请时明确选定获准设备，禁止自动选择更宽范围。
- 有任意代码执行权时，`collect` 只表示 SDK 用途。批准该路径必须同时允许隔离环境中运行用户代码。若只能授权一项采集操作，使用 managed 实现或拒绝，不给通用 shell。
- 首版只宣称已验收的 leased 模式。Nav3D 提供批量 RGB-D，IsaacLab 有双视角 RGB-D，但离线采集可能只导出主视角。RoboCasa VLA 使用 RGB 与本体状态。按任务实测核对键名、维度、类型和输出清单。
- 训练端不挂载测试或验证材料。不能仅凭 SDK 的 split 参数断言隔离。租约到期、异常、重复释放及结果取回都走现有算力授权和回执。

## 7. 开工顺序、验收与退出条件

| 交付 | 内容 | 合并前必须提供的证据 |
|---|---|---|
| PR 1 · 运行绑定 | 协议、注册、Component/Collection、预检、四个 Gate 操作、只读 dataset 示例、现有 compute 描述的受限视图 | 无租约读取成功；同一成员按单设备和集合选择结果一致；未绑定、身份伪造、越权、版本不符、Schema 不符均拒绝；未选择新设备的已有配置行为不变 |
| PR 2 · 公共执行记录 | 提取已被两类实现使用的校验和记录代码，接 Monitor、操作归属、幂等与观测发布 | 并发双提交只执行一次；中断恢复不重派；读取不泄露；一次租约只结算一次；compute profile 兼容性与原测试通过 |
| PR 3A · OSWorld | 按第 6 节迁移 managed 采集 | 同一输入跨入口只执行一批；对照原轨迹清单、用量和失败语义；封存样本拒绝且不启动 VM；真实 VM 验证单独记录 |
| PR 3B · SpatialRT | 按第 6 节迁移 leased 采集 | 逐个 track 校验观测与导出；证明训练环境与封存材料隔离；GPU 冒烟、异常退出和资源回收有回执 |
| PR 4 · 拓展与交接 | μ-Bench 音频、数据源和相机示例，完善文档、运行技能与配置样例 | 新设备无需修改核心分派；分别标明模拟通过与真实设备验证状态 |

PR 3A 与 3B 可在接口稳定后并行。先用本地 fixture 和模拟后端完成回归，真实卡、VM 和外部 API 另行排期。未实测的能力不得在默认配置或说明中标为已支持。

**回归入口**　在仓库原有测试环境中运行。下列是现存测试，新契约必须另补正反例。

```powershell
python -m pytest tests/test_scp_conformance.py tests/test_scp_compute_profile.py tests/test_compute_devices.py tests/test_gate_ops.py tests/test_reviewed_task_actions.py
python -m pytest tests/test_observation_module.py tests/test_observation_derived.py tests/test_observation_session_inline.py tests/test_evaluation_observation_boundary.py
python -m pytest tests/test_b79a2_osw_self_rollout.py tests/test_osworld_held_out_fingerprints.py tests/test_osworld_trajectory_export.py tests/test_osworld_token_tally.py tests/test_spatialrt_plugin.py tests/test_spatialrt_robocasa_vla.py
```

**迁移规则**　不修改活动运行的绑定或镜像。新绑定按运行显式启用，失败时拒绝启动，不自动走旧路径。`train.*`、`infer.*` 保留其领域语义。仅当两个入口确实表示同一能力时才共用内部执行者，不平行维护两套鉴权、状态和计费。迁移期保留现有公开命令，待任务包迁完且完成等价性验收，再独立决定废弃重复入口。回退仅影响后续新运行，已有执行按原回执完成清理。

**首个交付物**　PR 1 应包含一个可读数据源、一个只暴露授权状态的现有算力后端、同一套发现和拒绝测试。后续迁移不应成为验证这条路径的前置条件。
