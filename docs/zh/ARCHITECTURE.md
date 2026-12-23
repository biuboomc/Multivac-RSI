# 架构说明

> 历史设计快照。文中InnerLoop、旧兼容API等已删除；当前正式职责见
> [平台架构](PLATFORM_ARCHITECTURE.md)和[整理清单](../REPOSITORY_RESTRUCTURING.md)。

本文只讲这个仓库覆盖的部分：内循环 agent 可见层 + 算力兼容层。整体 27 个组件的划分、外循环设计见前置设计文档。

当前 v1 的 RSI 内核抽象见 `RSI_CORE.md`：初始化由 agent 在供给的工作容器中
重组已有资源，随后循环执行“执行 → 测试/观察 → 头脑风暴/反思/改进计划”。
兼容层协议见 `COMPATIBILITY_PROTOCOL.md`；它只声明现实能力和可见目标，并
提供工作容器，不规定 agent 如何搭建自己的记录、测试或工作流。

> **Phase 7 note:** `ArtifactStore` / `Archive` / `Ledger` are **host-owned optional** services. They remain available on `Host` for compatibility; they are not RSI-kernel requirements. Old paths are kept until agent-in-container e2e is solid. Adapter pointers: `docs/ADAPTER_EXAMPLES.md`.

## 1. 设计方法

先列出 agent 需要什么，再逐项判定由谁提供：

- **H（human）**：Task Spec、隐藏评测集、审计规则、密钥、镜像、GPU 型号……写在 `TaskSpec` 里，agent 只看到 `AgentTaskView`。
- **A（agent）**：任务内容、成功标准、课程、内验证器定义 —— 对应 `env.exec`、`verify.register`、父节点选择（采样器只是工具）。
- **X（agent 决定内容，host 执行/验证/记录）**：这一类直接变成类型化接口 —— `archive.submit`、`verify.run`、`train`、`infer`、`env.exec`、`compute.request`、`feedback.last`、`budget.remaining`、`archive.rollback`。
- **C（可配置实验变量）**：`FeedbackGranularity`、`ComputeMode`、role→policy 表中的 GPU 上限/网络模式等。

## 2. 两条边界在代码中的位置

| 边界 | 强制点 | 机制 |
|---|---|---|
| 执行 | `LeaseSpec` 数据类 | 没有 network / mounts / env / privileged 字段，agent 无法表达这些请求 |
| 执行 | `PolicyGateway.request` | requester=AGENT 时 role 必须在 `agent_requestable`；GPU ≤ role 上限；并发/次数配额；密钥由 `SecretStore` 注入 |
| 执行 | `Capabilities.unsupported` | 后端声明不满足策略 → `REJECTED(code=capability)`，不降级 |
| 执行 | `PolicyGateway._merge_env` | agent env 不能覆盖策略 env；`MULTIVAC_RSI_* / OPENAI_* / AWS_* / SSH_*` 等前缀直接丢弃 |
| 执行 | `Session._check` | worker 会话命令黑名单，整行 + 每个 token + 每个分段都查；先记账再执行 |
| 执行 | `ArtifactClient` | agent 只拿 `ArtifactRef`，`resolve()` 不暴露；`add_path` 限于 workspace |
| 信息 | `TaskSpec.agent_view` | 去掉 `hidden`、`roles`、审计配置 |
| 信息 | `Archive._project` | `outer_score` 仅 AGGREGATE/PER_ITEM 可见，`outer_per_item` 仅 PER_ITEM，`verdict_reason` 永不可见 |
| 信息 | `FeedbackChannel._project` | 同一份 host 数据按粒度投影；BIT 是相对"此前最佳"的真 1 bit |

## 3. 租约生命周期

```
REQUESTED ─► QUEUED ─► PROVISIONING ─► READY ⇄ RUNNING ─► COLLECTING ─► RELEASED
    │           │            │            │        │
    ▼           ▼            ▼            ▼        ▼
 REJECTED   TIMEOUT/     FAILED/       TIMEOUT / FAILED / KILLED
            KILLED/      TIMEOUT/
            FAILED       KILLED
```

- `LeaseRecord.durations()` 从状态历史算出 `(queued_s, provisioning_s, held_s)`；`held_s` = 进入 READY 到终态。
- `Budget.charge_lease(receipt)`：`infra_failure=True` 时记 `INFRA_FAILURE, charged=False`，不扣 GPU 秒；否则扣 `held_s × gpu`。
- `PolicyGateway.sweep()` 周期性执行：READY 后超时 → `TIMEOUT`（计费）；WORKER 空闲超过 `idle_gpu_release_s` → `KILLED`（计费）。空闲量优先取后端 `usage().gpu_idle_s`，后端不计量时退化为会话无命令时长。

## 4. 兼容层契约

见 `src/multivac_rsi/compute/backend.py` 模块 docstring。要点：

1. `capabilities()` 必须诚实；网关拒绝而非适配。
2. `provision(ResolvedLease)` 收到的是 spec + policy 合并后的结果；适配器必须应用它声明支持的全部策略字段，不得自行增加挂载/网络/环境变量。
3. `copy_out` 找不到路径抛 `FileNotFoundError`（agent 的错，租约保持 READY）；只有基础设施问题才抛 `BackendError`（租约转 FAILED，不计费）。
4. `usage()` 未测量的量返回 `None`。
5. 会话可选：`open_channel` 返回的 `SessionChannel` 只被 `Session` 包装后交给 agent；凭据留在适配器内。

已实现的后端见 `compute/backends/`（`local`、`docker`、`rjob_rlaunch`）；尚未实现的调度器族不提供占位类，计划编译对它们直接拒绝。

## 5. 与设计文档中"泄漏点"的对应

| 泄漏点 | 处理 |
|---|---|
| GPU 型号影响结果 | `RolePolicySpec.gpu_types` 与 `Capabilities.gpu_types` 交集为空 → 拒绝 |
| 网络隔离强度不一 | `NetworkMode` 三档，后端声明能提供哪些；策略要求的不在集合内 → 拒绝 |
| 排队等待 | `may_queue` 声明；`QUEUED/PROVISIONING` 时间记录但不计费 |
| 仅上传型存储 | `read_write_mounts=False` 声明；需要 rw 挂载的角色被拒 |
| 无容器训练 API | `TrainingApiBackend` 只服务 TRAIN/INFER，`exec` 只接受动词集，`gpu_s=None` |
| 抢占 | `status()` 返回 `PREEMPTED` → 网关转 `FAILED`，不计费 |
| 交互式 worker 越权 | 会话黑名单 + 逐命令账本 + 出站 ssh/scp 拒绝 + GPU 空闲回收 + 制品经 `get()` 哈希入库 |
