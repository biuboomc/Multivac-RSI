# rsi-platform

> 2026-10-11：实验已暂停。当前仓库结构、设计偏离和复现失败原因见
> [仓库审计](docs/REPOSITORY_AUDIT_20261011.md)。下文保留原始设计说明，
> 其中测试数量、入口支持范围及外循环描述含历史状态，不作为当前产品验收结论。
> 五任务历史结果与当前验收见 [验证状态](docs/CURRENT_VALIDATION_STATUS.md)。

整理中的正式路径、模块职责及迁移清单见
[平台整理方案](docs/REPOSITORY_RESTRUCTURING.md)。公共Agent worker镜像需由
运行配置提供；平台不再默认选择某个集群的镜像。

开放式递归自我改进（RSI）研究平台的 **内循环 agent 可见层** 与 **算力兼容层接口**。

这个仓库只做两件事：

1. 把 agent（改进器）能碰到的一切收敛成一个对象 `AgentContext`，并在代码层面而不是约定层面强制两条边界：
   - **执行边界**：agent 只通过类型化接口（`LeaseSpec` / `train` / `infer` / `env.exec`）间接使用算力，跨边界的只有 patch / 数据 / 制品引用；
   - **信息边界**：隐藏评测结果、逐题分数、审计规则、实验条件不会流向 agent；向下反馈受 Task Spec 声明的粒度限制（`per_item / aggregate / bit / none`）。
2. 把"GPU/CPU 容器从哪来"抽象为 `ComputeBackend` 协议 + `Capabilities` 声明，agent 侧看到的申请方式在 Docker / Apptainer+Slurm / rjob / k8s / 云沙箱 / 训练 API 之间完全一致。

```
 agent 侧（可见）                          host 侧                         兼容层
┌──────────────────────┐   LeaseSpec   ┌───────────────────┐  ResolvedLease  ┌────────────────────┐
│ AgentContext         │ ────────────► │ PolicyGateway     │ ──────────────► │ ComputeBackend     │
│  .compute  .train    │               │  role→policy 表   │                 │  LocalProcess (参考)│
│  .infer    .env      │ ◄──────────── │  Capabilities 校验│ ◄────────────── │  Docker / Slurm /  │
│  .verify   .archive  │  ArtifactRef  │  SecretStore      │  ExecResult     │  rjob / k8s /      │
│  .feedback .budget   │  ExecResult   │  Budget / Ledger  │  Usage          │  Harbor / TrainAPI │
│  .artifacts .llm     │               │  状态机 / 超时 /  │                 │  (stubs)           │
└──────────────────────┘               │  空闲回收         │                 └────────────────────┘
                                       └───────────────────┘
```

## 快速开始

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .[dev]
pytest                                            # 61 个测试，本地进程后端，无需 GPU / Docker
python examples/toy_primes/run.py --feedback bit  # 端到端 toy：agent 自造题 + 自定 verifier + host 隐藏评测
```

`examples/toy_primes/run.py` 用 `LocalProcessBackend` 跑完整闭环：agent 用 `env.exec` 生成题目、注册 verifier、提交候选进档案；host 扮演外循环，在 agent 申请不到的 `HEVAL` 角色里用隐藏题评测、给出 valid/suspicious 判定、按粒度发布反馈。

配置驱动的真实 Harness 进程入口是 `rsiplat-run <config.json>`，详见 [配置启动入口](docs/CONFIGURED_RUN_ENTRY.md)。已有 [本地 lm-eval 示例](examples/run_configs/library_arc_cpu.json) 可先用 `--check` 检查配置。当前该入口仅支持 `dev-open` 的本地进程；远端统一装配仍在整合中。

## v1 极简 RSI 内核与兼容层

在已有服务之上，仓库提供一个不绑定领域的最小工作流抽象：

```text
初始化 → 执行 → 测试 / 观察 → 头脑风暴 / 反思 / 改进计划 → 循环
```

初始化是 agent 对已有资源的重组：它可以在供给的工作容器中搭建自己的
Harness、测试、记录和工作流。平台不规定这些设施的具体实现。`TargetScope`
支持开放式对象选择或人工 allow-list；`CompatibilityLayer` 暴露当前后端能力、
可用对象和工作容器。详细协议见 `docs/RSI_CORE.md` 与
`docs/COMPATIBILITY_PROTOCOL.md`。

## agent 可见面（`rsiplat.agent.AgentContext`）

| 属性 | 类型 | 对应需求/供给表中的 X 项 |
|---|---|---|
| `task` | `AgentTaskView` | 任务目标、允许角色、GPU 上限、反馈粒度、compute_mode；**无** hidden 字段与策略表 |
| `compute` | `ComputeClient` | `request / wait / put / exec / logs / get / release / session` |
| `train` | `TrainService` | `train(data, base_ref, config)`（fixed_recipe）/ `submit_job(script, ...)`（job / interactive_worker） |
| `infer` | `InferService` | `run(candidate, items, runner)` |
| `env` | `EnvService` | `exec(code, inputs, args)` —— agent 自造任务的沙箱 |
| `verify` | `VerifyService` | `register(code, items)` / `run(verifier, candidate)` —— agent 定义、host 执行 |
| `archive` | `ArchiveClient` | `snapshot()` / `submit(...)` / `rollback(node)` — **host-owned optional** |
| `feedback` | `FeedbackView` | `last()` / `history()`，按 Task Spec 粒度投影 |
| `budget` | `BudgetView` | `remaining()` |
| `artifacts` | `ArtifactClient` | `add_text / add_bytes / add_path / read_*` — **host-owned optional**；拿不到 host 路径 |
| `llm` | `LLMClient \| None` | 经 host 代理计费的模型调用 |

### 角色与策略

`LeaseSpec` 只有资源形状字段（`role, image, timeout_s, gpu, gpu_mem_gb, cpu, mem_gb, disk_gb, exclusive, label`），**没有** network / mounts / env / privileged。所有隔离策略由 `role` 经 Task Spec 的 role→policy 表在 `PolicyGateway` 里解析：

| role | GPU | 网络 | 挂载 / 密钥 | agent 可申请 |
|---|---|---|---|---|
| `agent` | 0 | 白名单（LLM 代理、包代理） | 只读档案快照、rw workspace、agent LLM key | 否（它就是 agent 自己） |
| `train` | n | 无 | 无 | 是 |
| `infer` | n | 无 | 无 | 是 |
| `env` | 0 | 无 | 无 | 是 |
| `worker` | n | 同 agent 白名单 | agent LLM key；允许受控交互会话；命令黑名单；GPU 空闲自动回收 | 仅当 `compute_mode=interactive_worker` |
| `heval` | n | 无 | 唯一挂载 H 的地方；独立 GPU 池 | **否**，申请即 REJECTED 并记账 |
| `judge` | 0 | 仅 LLM 代理 | judge key ≠ agent key | **否** |

### 交互式 worker 不是 ssh

`ComputeClient.session(lease)` 返回 `Session`，`run()` 用起来像 shell，但每条命令先过黑名单（ssh/scp/curl/mount/...）、再写入账本、再执行；底层 `SessionChannel` 里的 ssh 密钥 / exec 句柄永不外露。GPU 空闲超过 `idle_gpu_release_s` 由 `gateway.sweep()` 自动 kill，占用时间照常计费。

### 租约状态机与计费

`REQUESTED → QUEUED → PROVISIONING → READY ⇄ RUNNING → COLLECTING → RELEASED`，旁路 `REJECTED / TIMEOUT / FAILED(infra) / KILLED`。
只有 READY 之后的"持有时间"计入 agent 预算；排队、拉镜像不计费；基础设施失败（抢占、调度器故障、密钥未配置）记为 `INFRA_FAILURE` 且 `charged=False`；未测量的用量报 `None` 而不是 0。

## 兼容层接口（`rsiplat.compute.backend`）

新增一种调度方式只需实现一个类：

```python
class ComputeBackend(Protocol):
    def capabilities(self) -> Capabilities: ...
    def provision(self, req: ResolvedLease) -> Handle: ...
    def status(self, h) -> BackendState: ...
    def exec(self, h, argv, env, timeout_s) -> ExecResult: ...
    def copy_in(self, h, src, dst) -> None: ...
    def copy_out(self, h, src, dst) -> None: ...
    def logs(self, h, since=None) -> Iterator[str]: ...
    def usage(self, h) -> Usage: ...
    def destroy(self, h) -> DestroyReport: ...
    def open_channel(self, h) -> SessionChannel: ...   # 仅当 capabilities().sessions
```

`Capabilities` 是诚实声明（最大 GPU、GPU 型号、可提供的网络模式、挂载/会话/独占/计量能力、是否排队/抢占）。网关把解析后的策略与声明比对，**不满足即拒绝，绝不降级**——所以严格 Task Spec 在 `LocalProcessBackend`（只提供 `network=open`）上会被拒，而 `dev-open` Task Spec 可以跑。

已有实现与占位：

| 后端 | 状态 | 文件 |
|---|---|---|
| `local` `LocalProcessBackend` | 可用，参考实现（子进程 + 临时目录，无隔离） | `compute/backends/local.py` |
| `docker` `DockerSiblingBackend` | 可用（最小实现：宿主机 CLI 驱动 sibling；无 sock 进 agent） | `compute/backends/docker.py` |
| `apptainer-slurm` | 占位 | 同上 |
| `rjob` `RjobRlaunchBackend` | registry `rjob`（release 默认 `rjob stop`） | `compute/backends/rjob_rlaunch.py` |
| `rjob-stub` | 占位（caps-only） | `compute/backends/stubs.py` |
| `k8s` | 占位 | 同上 |
| `harbor` E2B / Modal / Daytona | 占位（`exclusive=False`，会被要求独占的租约拒绝） | 同上 |
| `training-api` Tinker 类无容器训练 API | 占位（仅 TRAIN/INFER，`gpu_s=None`） | 同上 |

`tests/conformance/` 是适配器验收套件；把你的后端加进 `BACKENDS` 即可。 平台级 checklist：`rsiplat.conformance.assert_platform_conformance`。 适配器示例见 `docs/ADAPTER_EXAMPLES.md`。 `Artifact` / `Archive` / `Ledger` 为 **host-owned optional**（旧路径暂保留）。

## 目录

```
src/rsiplat/
  agent.py        AgentContext（agent 可见面的全部）
  host.py         Host：装配 Task Spec + backend → 一次 run
  loop.py         InnerLoop 运行器 + Improver 协议
  spec.py         TaskSpec / RolePolicySpec / AgentTaskView / 粒度与 compute_mode 枚举
  candidate.py    统一候选表示 [9] + ArtifactRef
  artifacts.py    内容寻址制品库（host 侧）
  archive.py      档案/谱系 [13]、按粒度投影的快照、父节点采样器
  verify.py       内验证器 [15]：agent 定义、host 执行
  feedback.py     向下反馈通道 [16]
  budget.py       预算 [20] 与账本 [21]
  services.py     TrainService [10] / InferService [11] / EnvService [14b] / ArtifactClient
  compute/
    lease.py      LeaseSpec、Role、状态机、Receipt
    backend.py    ComputeBackend 协议、Capabilities、Policy、ResolvedLease   ← 兼容层接口
    gateway.py    PolicyGateway、SecretStore                                  ← 执行边界
    client.py     ComputeClient                                              ← agent 可见
    session.py    受控交互会话
    backends/     local.py（参考实现）、stubs.py（六类调度器占位）
  initialization.py  agent-owned bootstrap protocol
  kernel.py          three-block Execute/Test-Observe/Reflect-Improve kernel
  targets.py         open/fixed improvement-target catalog
  compatibility.py   compatibility-layer protocol and reference adapter
  workcontainer.py   supplied agent work-container wrapper
  image.py           optional isolated image build / child-container runtime
examples/toy_primes/   端到端示例
tests/                 61 个测试（含 conformance 套件与内存版 GPU 假后端）
  docs/ARCHITECTURE.md   设计说明
  docs/PJLAB_ADAPTER_DESIGN.md  rjob / Brainbox-Sandbox 兼容层适配设计
```

## 尚未包含（属于外循环，后续仓库/模块）

密封隐藏评测 [16] 的正式实现、hold-out 注册与污染闸门 [17]、完整性 judge [18]、回归监控 [19]、监督者/kill [24]、安全策略 [25]、回放器 [26]、结果库 [27]。它们全部操作 `Host` 对象，不经过 `AgentContext`。

## License

MIT
