# 逻辑设备与受控交互

> **逻辑设备（Logical Device）** 是通过 Host 受控接口暴露一组能力的外部实体。

本指南介绍按照 [RFC_LOGICAL_DEVICES.md](RFC_LOGICAL_DEVICES.md) 规范实现的逻辑设备子系统。

## 1. 核心概念

- **Component（单组件）与 Collection（集合）**：
  - **Component** 提供方仅暴露单个成员（`len(provider.members()) == 1`）；运行绑定可以省略 `member`，也可以显式传入，两者行为完全一致。
  - **Collection** 提供方暴露多个可供选择的成员（例如暴露 `nav3d`、`isaaclab`、`robocasa_vla` 的 `spatialrt`，或多相机传感器组）。Collection 绑定**必须**显式选择 `member`——绑定阶段会拒绝跨整个 Collection 的通配授权。
- **能力（Capabilities）与访问模式（Access Modes）**：
  - 每项能力均声明所属类别（`observe`、`act`、`collect`、`execute`、`manage`）及允许的访问模式（`managed` 或 `leased`）。
  - **`managed`**：通过统一门控（`AgentGate`）经由 `device.call` 调用，具备严格的 JSON Schema 校验、描述符版本（descriptor revision）锁定、基于 fsync 的副作用前幂等保障，以及由 Host 门控的产物发布。
  - **`leased`**：在已获批的算力租约内，通过现有的 `lease.request` / `lease.exec` / `lease.release` 入口执行。对 `leased` 能力调用 `device.call` 会以 `wrong_access_mode` 拒绝，并提示允许使用的租约入口，而不会自动分配算力。
- **故障闭合（Fail-Closed）绑定与权限交集**：
  - 有效权限严格等于 `device ∩ site ∩ task ∩ run`，数值上限按 `min` 截断。
  - 保留命名空间（`eval.*`、`compute.lease.*`）、缺失执行器、不支持的 JSON Schema 关键字、未知的顶层字段、`x-scp-caller: "trusted"` / `x-scp-resource` 注入、活动绑定的热替换，以及恢复运行时的摘要不匹配，均按故障闭合原则予以拒绝。
- **观测发现与观测发布分离**：
  - 绑定设备会发现其声明的 `observation_sources`（`published: false`），但**绝不会自动发布**。
  - 发布必须配置显式的 `ObservationBindingRule`，并由 `ArtifactPublisher` 完成核查（所有权、路径范围限制、禁止符号链接、通过 `multivac_rsi.observation.sealing` 执行内容摘要封存检查、扩展名/大小限制以及受众授权）。
  - `step_request` 和 `session_inline` 交付方式不得授予 `outer_agent`。

## 2. AgentGate 操作（`device.*`）

| 操作 | 必填 / 可选字段 | 行为说明 |
|---|---|---|
| `device.list` | *（无）* | 列出对调用方受众可见的设备，返回 `device_id`、`device_class` 与 `descriptor_revision`。 |
| `device.describe` | `device_id` | 返回投影后的已授权能力、限额、输入/结果 Schema（已剥离可信与资源内部字段）、`descriptor_revision` 以及调用指引。 |
| `device.call` | `device_id`、`capability_id`、`expected_descriptor_revision`、`request_id`、`arguments` | 分派一项 `managed` 能力，支持并发去重与重启安全的幂等性。返回 `operation_id`、`status`，以及通过校验的 `result` / `artifact_refs` / `lease_refs`。 |
| `device.state` | `device_id`，可选 `operation_id` | 不带 `operation_id` 时，返回受限的 `scp-lab.device-state.v0.1` 状态；带 `operation_id` 时，仅针对该操作的归属调用方通过 `lookup()` 核对非终态/`unknown` 操作的最新状态。 |

## 3. 编写新的逻辑设备插件（零核心代码修改）

新设备通过 Python entry-point 组 `multivac_rsi.logical_devices` 接入 `LogicalDeviceRegistry`，无需修改 `src/multivac_rsi/logical_devices/` 下的任何核心代码：

```toml
[project.entry-points."multivac_rsi.logical_devices"]
my_device = "my_package.logical_device:MyDeviceProvider"
```

实现来自 `multivac_rsi.logical_devices.contracts` 的三个轻量级协议即可：
1. `DeviceProvider`（`members()`、`open(member, options)`）——发现阶段绝不能分配算力。
2. `LogicalDevice`（`describe()`、`state()`、`close()`）——`close()` 必须幂等，且绝不能关闭共享的 Host 服务。
3. `ManagedOperations`（`submit(ctx, capability_id, arguments)`、`lookup(ctx, operation_id)`）——仅为支持 `managed` 能力的设备实现；纯 `leased` 设备省略 `ManagedOperations`，并改为声明 `leased_entry.operations`。

参考实现：
- 内置设备：`src/multivac_rsi/logical_devices/builtins.py`（`ReadOnlyDatasetProvider`、`ComputeStatusDeviceProvider`）
- OSWorld（`managed`）：`plugins/multivac-rsi-evals-osworld/src/multivac_rsi_evals_osworld/logical_device.py`
- SpatialRT（`leased` Collection）：`plugins/multivac-rsi-evals-spatialrt/src/multivac_rsi_evals_spatialrt/logical_device.py`
- μ-Bench 音频（`managed`）：`plugins/multivac-rsi-evals-mubench/src/multivac_rsi_evals_mubench/logical_device.py`
- 相机与独立数据源示例：`examples/logical_devices/camera_device.py`、`examples/logical_devices/datasource_device.py`

## 4. 运行配置示例

所有示例配置均声明了可选的顶层 `logical_devices` 条目，并在加载阶段由 `RunConfig.load()` 完成校验：
- `examples/run_configs/logical_devices_osworld_managed.json`
- `examples/run_configs/logical_devices_spatialrt_leased.json`
- `examples/run_configs/logical_devices_mubench_audio.json`

## 5. 验证状态矩阵（模拟验证 vs. 真实设备验证）

下表中的每台设备均严格区分 **模拟 / Fixture 已验证** 状态与 **真实硬件 / VM / 实机 GPU 已验证** 状态（见 RFC §7）：

| 提供方 / 设备 | 访问模式 | 拓扑形态 | 模拟 / Fixture 已验证 | 真实硬件 / VM / 实机 GPU 已验证 | 备注 |
|---|---|---|---|---|---|
| `dataset.readonly`（`ReadOnlyDatasetProvider`） | `managed` | Component / Collection | **已通过**（`tests/test_logical_devices_pr1.py`） | 不适用（进程内只读数据） | 免租约；已验证数据划分（split）隔离。 |
| `compute.status`（`ComputeStatusDeviceProvider`） | `managed` + `leased` 视图 | Component | **已通过**（`tests/test_logical_devices_pr1.py`、`pr2.py`） | **已通过**（本地进程 `PolicyGateway`） | 复用已绑定的 `PolicyGateway`；已验证单次租约仅结算一次。 |
| `osworld`（`desktop.collect`） | `managed` | Component | **已通过**（`tests/test_logical_devices_pr3a_osworld.py`） | **待单独排期实机 VM 验证** | 与 `cua_rollout` 共用执行器；已在 fixture 测试架中验证共享驱动 / 基础目标 / 候选路径及留出集零 VM 启动拒绝。 |
| `spatialrt`（`sim.collect`） | `leased` | Collection（`nav3d`、`isaaclab`、`robocasa_vla`） | **已通过**（`tests/test_logical_devices_pr3b_spatialrt.py`） | **待单独排期实机 GPU 验证** | 已在 fixture 测试架中验证按赛道区分的观测/动作/导出契约（含 `isaaclab` 仅主视角 `save_frames`）、挂载隔离，以及 `PolicyGateway` 的租约执行/异常退出/释放流程。 |
| `mubench`（`audio.observe`、`audio.collect`） | `managed` | Component（`duplex_audio`） | **已通过**（`tests/test_logical_devices_pr4_extensions.py`） | **尚未实机联调**（`simulated_fixture`） | 零核心分派修改即可接入；阻断 `validation`/`unseen`/`heldout` 数据划分。 |
| `examples/logical_devices/camera_device.py` | `managed` | Component / Collection | **已通过**（`tests/test_logical_devices_pr4_extensions.py`） | **非物理相机硬件**（`simulated_fixture`） | 带 `ArtifactPublisher` 门控的参考传感器示例。 |
| `examples/logical_devices/datasource_device.py` | `managed` | Collection | **已通过**（`tests/test_logical_devices_pr4_extensions.py`） | 不适用（参考数据集目录） | 带 `max_batch_size` 截断的免租约批量采样。 |
