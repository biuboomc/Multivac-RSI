# 通用 RSI 平台实现计划

> **这份计划引用的下列东西不在本仓库里**（2026-11-08 核对）。判据是「引用的路径不存在
> 就不能当作证据」；这条规则在仓库里唯一被执行的地方是
> `scripts/harness_availability_probe.py` 的 `check_citations`，它只守着它自己生成的
> 那一份文档，**没有覆盖本文件**，所以下面这些是人工核对出来的：
> 脚本 `scripts/e2e-option-a-nonstub-smoke.sh`、`scripts/e2e-recursive-rsi-smoke.sh`
> 与 `scripts/e2e_option_a_nonstub_smoke.py`（`scripts/` 下没有任何 Option-A 或
> recursive 运行器）、单元测试 `tests/test_recursive_subject.py`、以及被当作证据引用的
> `artifacts/option-a-codex-model-connect/`、`artifacts/real-rjob-harness-smoke/`、
> `artifacts/recursive-rsi-smoke/`。**凡以这些路径为依据的「已证」字样都没有可核的证据。**
> 仍然存在的是 `scripts/e2e-real-rjob-gate-smoke.sh`、
> `scripts/e2e-real-rjob-harness-smoke.sh`、`scripts/e2e-real-rjob-harness-smoke-gpu1.sh`
> 与 `scripts/e2e-nonstub-rjob-full-loop.sh`；它们写出的 `artifacts/…` 目录是**运行产物**，
> 不随发布附带，这不是引用过期。

## 设计基线

目标是构建一个领域无关的 RSI 平台。核心只定义最小工作流程；现实中的
模型、代码、工具、数据、算力和执行器通过兼容层接入。

```text
初始化 → 执行 → 测试 / 观察 → 头脑风暴 / 反思 / 改进计划 → 循环
```

人负责设定目标。最终目标是否达成由 agent 不可见的外部评测器决定。内部
测试可以由 agent 自己搭建，也可以由人提供，或两者结合。

## 核心原则

1. **核心与实例分离**：核心定义“做什么”，兼容层定义“如何接入现实”。
2. **初始化不是空白创世**：agent 盘点已有资源，并在供给的工作容器中重组
   资源、搭建 Harness、测试、记录和工作流。
3. **Agent 自主决定工作设施**：平台不强制 memory、日志、artifact store、
   测试框架或记录格式；agent 需要时自行搭建。
4. **改进对象开放**：兼容层暴露当前可用的可改进对象，agent 自己选择；
   人可以用 fixed allow-list 限制对象集合。
5. **外部评测独立**：外部测试集、评测器和最终发布判断不进入 agent 可见面。
6. **按介质切分**：逻辑三块不等于物理三块。跨进程、容器、节点、API 或
   信任域时拆分；同一介质内可以合并，也可以按资源和失败边界继续拆分。
7. **递归复用同一内核**：任意一层 RSI 的过程都可以成为下一层 RSI 的对象。
8. **镜像能力可选且隔离**：`image.build`、`container.run` 和 `image.push` 分开
   声明；禁止把宿主机 Docker socket、真实 workspace 或 registry 凭据交给 agent。

## 当前代码基础

保留并继续复用现有基础设施：

```text
ComputeBackend / PolicyGateway / Lease 状态机
LocalProcessBackend 及后续 Docker、Slurm、rjob、k8s 适配器
VerifyService / Candidate
FeedbackChannel / Budget
ArtifactStore / Archive / Ledger   ← host-owned optional（非 RSI 内核强制项）
```

这些模块是兼容层和运行基础，不作为新的 RSI 语义强制项。
`Artifact` / `Archive` / `Ledger` 仍由 Host 装配并暴露给 agent 客户端，但标为
**host-owned optional**：agent 可自建工作区记录；旧路径暂不删除（见 Phase 7）。

## 已完成的基础搭建

- `workcontainer.py`：工作容器包装，隐藏后端句柄，提供 `exec/put/get/logs`。
- `initialization.py`：agent 初始化协议和 `InitializationResult`。
- `kernel.py`：最小 `Execute → Test/Observe → Reflect/Improve` 内核。
- `targets.py`：`OPEN` / `FIXED` 改进对象目录和过滤。
- `compatibility.py`：兼容层的 `describe()` / `open_work_container()` 协议。
- `Host.initialize_agent()`：创建工作容器并调用 agent 初始化。
- `InnerLoop(..., initializer=...)`：在循环前执行初始化。
- `AgentContext.compatibility` 与 `AgentContext.work`：向 agent 暴露能力视图和工作容器。
- `docs/RSI_CORE.md`：内核说明。
- `docs/COMPATIBILITY_PROTOCOL.md`：兼容层协议说明。

旧的 host-side improver API 保持兼容；完整 pytest 见 CI / 本地 `pytest`。

## 后续实现阶段

镜像族与构建里程碑见 [IMAGE_PLAN.md](IMAGE_PLAN.md)。

### Phase 1：Loop 的执行器（开源 harness）

中心是 RSI loop（初始化 → 执行 → 测试/观察 → 反思/改进），不是 Host 在和
agent 聊天。dsh / Codex / OpenCode / Pi 只是 **execute 这一拍可借用的开源执行器**；
`run_turn` 是 loop 调用执行器做一轮活并收回 `HarnessTurnResult` 的契约。

需要解决：

- 在隔离 `WorkContainer` 里启动所选执行器（打包 / 进程生命周期 / 超时回收）；
- **loop ↔ 执行器** 调用契约（不是 Host↔agent 会话层）；
- 外部评测（HEVAL）与密钥仍在执行器不可见的边界外；
- 执行器异常不把 loop 打崩（记入 ledger，由连续错误 / 预算停下）。

**Harness 选择（已定）：** 不绑定某一家产品。运行时通过适配器可插拔，**必须开源**。
平台只规定隔离工作容器、执行/信息边界、以及 loop 如何调用执行器。具体模型、
工具、技能、会话、存储由所选开源 harness 及其工作区配置提供；不把某一 harness
的内核 fork 进本仓库。

接线：`ThreeBlockKernel` 的 execute = `HarnessExecutor`（`RSI_HARNESS` 选择引擎）；
`KernelCycleImprover` 让现有 `InnerLoop.step` 走一轮三块循环。旧的 host-side
`Improver`（如 toy 脚本）仍作兼容运行模式。

**Iteration 1（observe/improve 实语义，已接线）：**
- 默认 `WorkspaceObserver`：工作区内 `.rsi/checks.json` / `RSI_INTERNAL_CHECKS` 跑内部检查，产出 typed `Observation`；不请求 HEVAL。
- **产品默认 = 自由探索**（harness 会话内；外圈预算/lease/隐藏 HEVAL）。Host 不把 InnerLoop 当产品主路径。`KeepGoalImprover` / `--own-loop` 标 deprecated；`TemplatePlanImprover` 已迁至 `multivac_rsi.runner.legacy_improve`（主包不导出）。
- `PassThroughObserver` / `NextPlanImprover` 仍可用；未知 harness 仍拒绝。

**Iteration 2（work-container execute，已接线；control-host `:full` smoke PASSED）：**
- `ctx.work` 就绪时，`HarnessExecutor` 经 `WorkContainer.exec` 调用
  `python -m multivac_rsi.runner.main`，解析 JSON 为 `HarnessTurnResult`；无容器则回退 in-process。
- 可选：`WorkspaceObserver` 在容器内跑 checks；超时 / exec 失败映射为 `status=error` 并由 loop 安全停止。
- 不请求 HEVAL、不向 exec 转发 host secrets。LocalProcessBackend 单测覆盖；control-host `:full` 镜像 smoke 已通过（image `7cdc9d222a98`）。

**Iteration 3（cycle persistence，已接线）：**
- 每轮成功完成的 `KernelCycleImprover.step` 将轻量 Observation + ImprovementPlan
  （及 execution summary）追加写入工作区 `.rsi/cycles.jsonl`，并刷新
  `.rsi/last_cycle.json`；这是 agent 可见的 workplace 状态，不是 host `ledger.jsonl`。
- 废弃的 `legacy_improve.TemplatePlanImprover`（仅测试/过渡）可读近期 cycle 摘要做确定性 enrichment；产品路径不依赖它。
- 库 API：`read_cycles(workspace) -> list[CycleRecord]`、`persist_cycle`、
  `format_history_for_prompt`（`multivac_rsi.runner.cycle_history`）。
- 不写入 host secrets、不请求 HEVAL；`PassThroughObserver` / `NextPlanImprover` 仍可用。

### Phase 2：Agent-Owned Workplace

Harness 自指迭代（配置/插件面优先，引擎重建走隔离 builder）见 [HARNESS_SELF_IMPROVEMENT.md](HARNESS_SELF_IMPROVEMENT.md)。

让初始化阶段真正承担工作环境搭建：

- 发现兼容层的工具和资源；
- 选择或构建内部测试；
- 选择是否创建日志、记忆、候选管理和实验记录；
- 生成第一份可执行的改进计划。

平台只检查初始化是否能够开始一轮循环，不检查 agent 采用了哪种内部实现。

**Iteration 4（workplace initializer，已接线）：**
- 默认 `WorkplaceInitializer` / `default_workplace_initializer()`：写入
  `.rsi/inventory.json`（兼容层 targets/features/backend 短清单，无 host secrets）、
  若缺失则种子 `.rsi/checks.json`（默认 `python -m compileall`）、确保 `.rsi/`
  与空的 `cycles.jsonl`（**不**清空已有 cycle 历史）、写出
  `.rsi/initial_plan.json` 与 `InitializationResult.state["plan_prompt"]`。
- `KernelCycleImprover(seed_from_workplace=True)` 首轮 execute 从
  `.rsi/initial_plan.json` 取 prompt；`Host.bootstrap_workplace()` 为薄封装。
- 用法：`InnerLoop(host, KernelCycleImprover("stub"), initializer=WorkplaceInitializer())`。
- `NoopInitializer` 仍可用；不请求 HEVAL。

**Iteration 5（DockerSiblingBackend，已接线）：**
- 真实最小 `DockerSiblingBackend`（`compute/backends/docker.py`）：宿主机侧通过
  `docker` / `sudo -n docker` 驱动 **sibling** 容器；**不**把 docker.sock 挂进
  agent 容器；无 `--privileged` / 无 host network；`--cap-drop ALL` +
  `no-new-privileges`。
- 镜像：`LeaseSpec.image`，否则环境变量 `RSI_RUNNER_IMAGE`（默认
  `multivac-rsi-agent-runner:full`）。长驻单元用有限的 `--entrypoint sleep <N>`（N = 租约时长+600s，可由可选的 `placeholder_max_s` 进一步压低，见 `multivac_rsi.compute.placeholder`），
  随后 `exec` / `docker cp` / `rm -f`。
- 与现有 `WorkContainer` / `CompatibilityLayer.open_work_container` /
  `KernelCycleImprover` 路径兼容：Host 换 backend 即可在真实 Docker 工作容器内
  execute。
- `usage().gpu_*` 与 `Capabilities.measures_gpu_*` 诚实为未计量（薄实现）。
- 单测 mock argv/状态机；集成测试 `DOCKER_AVAILABLE=1` 且 daemon 可用时才跑。

### Phase 3：目标发现与开放模式

扩展 `TargetDescriptor`，但只增加真实需要的能力描述：

- 是否可观察；
- 是否可修改；
- 所需资源是否可用；
- 支持哪些操作。

不预设目标种类。代码、权重、Harness、Prompt、数据、测试流程、调度策略
以及 RSI 过程本身，都通过兼容层注册。

`FIXED` 模式只对 `OPEN` 目录做人工 allow-list 过滤。

**Iteration 6（target capabilities，已接线）：**
- `TargetDescriptor` 增加 `observable` / `mutable`（保留既有 `available` /
  `operations` / `requires`）；`kind` 仍为适配器自由标签，**不是**硬编码枚举。
- 辅助：`resources_satisfied`、`is_viable`、`select_viable_targets`、
  `pick_selected_target`、`TargetCatalog.viable`。资源键来自兼容层
  `resources`；`requires` 非空且资源未知时不放行。
- `WorkplaceInitializer` / `build_inventory` 把能力字段写入
  `.rsi/inventory.json`；`build_initial_plan` 只列出 viable（mutable +
  resources ok）目标。
- 可选：`KernelCycleImprover` / deprecated legacy TemplatePlan 在
  `ImprovementPlan.meta["selected_target"]` 写入确定性首选目标 id（无 HEVAL）。
- `FIXED` = allow-list ∩ `OPEN(available)`；单测覆盖 allow-list、OPEN、
  resource-unavailable、旧构造兼容。

### Phase 4：三块内核的实际运行器

将三块从概念协议变成可替换的运行单元：

```text
Execute
  → Test / Observe
  → Brainstorm / Reflect / Improve
```

**部分完成（iteration 1）：** observe 默认 `WorkspaceObserver`；improve 侧
Host InnerLoop 脚手架仍可接线（deprecated KeepGoal / legacy TemplatePlan），
但**产品主路径是 harness 自由探索**，不依赖 Host 代写下一轮。块之间用
`Observation` / `ImprovementPlan` 衔接；实现仍可替换。

**部分完成（iteration 2–4）：** work-container execute / checks 已接线；control-host
`:full` smoke 已通过；cycle 历史持久化到 `.rsi/cycles.jsonl` 供多轮 inspect；
默认 `WorkplaceInitializer` 搭建 agent workplace 并产出首轮 plan。

剩余：在隔离 work-container / control-host `:full` 中跑非 stub 执行器的端到端改进闭环（Iteration 5 已提供宿主机 DockerSiblingBackend；端到端非 stub 仍依赖 control-host 镜像与密钥）。

### Phase 5：递归 RSI

增加递归 Subject 包装：

```text
Level 0：改进目标算法或 Agent
Level 1：改进 Level 0 的工作流程
Level 2：改进 Level 1 的改进过程
Level n：改进 Level n-1 的 RSI 过程
```

每层复用相同的初始化和三块内核。高层是否保存和观察低层的哪些结果，
由高层 agent 自己决定；平台只提供可选的访问通道。

**Iteration 7（RecursiveSubject，已接线）：**
- `multivac_rsi.recursive.RecursiveSubject`：把下层 `Improver`（通常是
  `KernelCycleImprover`）包装成可改进目标 + 同构 Executor；**不**另起第二套
  loop 语义。
- 高层 Execute = 最多 `child_cycles` 次 child `step`；可选通道
  `read_child_cycles` 读下层 `.rsi/cycles.jsonl`（用不用由高层 agent 决定）。
- `TargetDescriptor` 自由 `kind`（默认 `rsi-process`）；`TargetCatalog.register` /
  FIXED allow-list 可含递归 subject id。
- 深度上限 `max_depth`（默认 2）；父 `BudgetView` 在每个 child step 前闸门；
  不请求 HEVAL、不向 child workplace 注入 host secrets（沿用既有规则）。
- `KernelCycleImprover(executor=subject)` 复用同一 Improver 形状；
  `ThreeBlockKernel(subject, …)` 亦可直接接线。
- **E2E 一层证成（2026-09-18，PM 排队③）**：
  `bash scripts/e2e-recursive-rsi-smoke.sh` →
  `artifacts/recursive-rsi-smoke/`。
  **已证**：L0=`KernelCycleImprover(HarnessExecutor("stub"))` 被
  `RecursiveSubject` 包装后，由 L1 `KernelCycleImprover(executor=subject)`
  跑通「上层 1 cycle 包下层 child steps」；`read_child_cycles` 观察通道已用；
  L1 写出 `.rsi/l1_meta_improve.json` 痕迹；主路径仍为 HarnessExecutor。
  **未证**：跨层改写下层 Improver 流程/配置、level≥2 真栈、live CLI、
  真 rjob / control-host。单元测试：`tests/test_recursive_subject.py`。

### Phase 6：兼容层适配器与分块编译

将逻辑工作流编译成物理执行计划：

- 本地进程；
- Docker/容器；
- GPU 训练任务；
- Slurm/rjob/k8s 作业；
- 远程训练或推理 API；
- 人工确认节点。

跨介质使用 adapter-defined message 或 artifact reference；同介质步骤可以
融合或拆分。适配器必须诚实声明能力，不满足时明确拒绝，不静默降级。

**Iteration 8（plan compile，已接线）：**
- `multivac_rsi.plan_compile`：`LogicalCycleIntent` → `ExecutionPlan` /
  `PlanStep` via `compile_cycle_plan(...)`；步骤形如
  open_work → execute_harness → observe_checks → reflect_improve →
  persist_cycle（可选 human_confirm / cross-medium transfer）。
- 输入：逻辑三块偏好 + 可用 `ComputeBackend`/`Capabilities` +
  NetworkMode / image / gpu；输出绑定 `backend_id`
  （`Capabilities.name`）。
- **拒绝明确**：请求的 medium 缺失或不具备
  `supports("lifecycle")` 时抛 `MediumUnsupportedError`；默认
  **不**静默 Docker→local / rjob→local（`allow_fallback=True` 才可换）。
- Stub 后端（rjob / slurm / k8s / …）诚实
  `supports("lifecycle") is False`；LocalProcess / DockerSibling 为 True。
- 薄封装：`Host.compile_cycle_plan(...)`；随后仍走既有
  `InnerLoop` / `WorkContainer` / `KernelCycleImprover`，不重写内核。
- 不请求 HEVAL。

### Phase 7：验证与迁移

- 为工作容器、初始化、目标目录和三块内核补充 conformance tests；
- 保证现有 toy 示例和旧 `Improver` API 继续可用；
- 为至少一个本地 CPU、一个 GPU 假后端和一个远程 API stub 提供适配器示例；
- 逐步把现有 host-owned Artifact/Archive/Ledger 服务降级为可选能力；
- 完成 agent process 在工作容器中的端到端运行后，再考虑删除旧路径。

**Iteration 9（conformance + adapter examples，已接线）：**
- `multivac_rsi.conformance.assert_platform_conformance(host_factory)`：checklist 覆盖
  WorkContainer、WorkplaceInitializer、TargetCatalog/TargetDescriptor、
  ThreeBlockKernel / KernelCycleImprover，以及经典 `Improver.step`（无
  KernelCycleImprover）。Pytest 入口：`tests/test_conformance_platform.py`。
- 适配器示例文档：`docs/ADAPTER_EXAMPLES.md`（LocalProcessBackend CPU、
  `tests/fakes.FakeGpuBackend`、`TrainingApiBackend` / rjob 等远程 stub）。
- 文档将 Artifact / Archive / Ledger 标为 **host-owned optional**；**不**删除
  旧路径（等 agent-in-container e2e 更扎实后再考虑）。
- 后端级验收仍见 `tests/conformance/test_backend_conformance.py`。

**Iteration 10（control-host `:full` 非 stub Option A，收口进展 2026-09-17）：**
- **模型侧可信 connect（已证）**：`artifacts/option-a-codex-model-connect/` —
  `model_initiated_gate_ops=true`，`last_connect_credible=true`，
  `lease_id=lease-c40629aa8214`，`initiated_from=model-via-multivac-rsi-cli`；
  gate_audit 含 request→wait→connect→release。复现：
  `RSI_CODEX_SANDBOX=danger-full-access STEPS=1 bash scripts/e2e-option-a-nonstub-smoke.sh`。
- **沙箱残留**：`workspace-write` 对 `agent.gate.sock` AF_UNIX connect → EPERM；
  验收暂用 `danger-full-access`（仍是模型 CLI，非 ConnectCli）。
- 通道：Mac → `control-host` → `sudo docker` 跑 `multivac-rsi-agent-runner:full`。
- 脚本：`scripts/e2e-option-a-nonstub-smoke.sh` + `e2e_option_a_nonstub_smoke.py`
  （**默认 `HARNESS=codex`**；`RSI_PROMPT` 可注入；codex 超时默认抬到 ≥600s）。
- **bwrap 进镜像**：`vendor/bin/bwrap` → `/opt/harness/bin/bwrap`；烟测对 codex 加
  `--cap-add=SYS_ADMIN --security-opt seccomp=unconfined`。独立 ping：Codex
  `workspace-write` 可写文件（hello.txt）。手测：bwrap 内 `multivac-rsi lease request`
  可打到 workspace 内 gate socket 并写入 `gate_audit.jsonl`。
- **可观测性**：Host `gate_audit.jsonl`；`last_connect` 抄到 artifacts；summary
  字段 `model_initiated_gate_ops` / `last_connect_credible`（空 `lease_id` 不算证成）。
- **skill/prompt**：`multivac-rsi-compute` 种子到 stub/opencode/codex；Codex `AGENTS.md`
  + prompt 提醒；gate socket 放到 `workspace/.rsi/agent.gate.sock`（沙箱可见）。
- **Codex UDS**：根因是 `workspace-write` 默认 `network_access=false` 时 seccomp 拒绝 `connect(2)`（EPERM）。最小放宽：保持 `workspace-write` + `sandbox_workspace_write.network_access=true`（见 `docs/CODEX_SANDBOX_GATE.md`）；不再默认 `danger-full-access`。Smoke 去掉 `do_connect.sh` 脚手架，改为逐步 `multivac-rsi` CLI。
- **强化中（模型侧）：workspace `.rsi/do_connect.sh` + 更强 AGENTS/prompt；
  禁止空 `lease_id` 伪证；codex turn timeout ≥900s；summary 含 reproduce。
- **诚实缺口**：若 artifacts 仍 `last_connect_credible=false`，写明原因与下一步；
  ConnectCli 非主路径；**不宣称** DockerSibling / 真 rjob。

**Phase 7
**Phase 7 剩余（推迟）：**
- 删除 / 拆出旧 host Artifact·Archive·Ledger 强制路径；
- 非 stub harness 稳定证成 **模型主动** 全流程（审计已有；需持续跑通）；
- DockerSibling 在有 Docker 的宿主机上的真隔离 e2e；
- 生产级 rjob / Slurm / k8s 适配器填空（stubs 已诚实拒绝 lifecycle；真 rjob 另授）。

## v1 的明确边界

v1 不要求：

- agent 必须保存所有执行结果；
- 平台统一管理 agent 的 memory 或日志；
- 所有领域使用同一套测试指标；
- 所有改进对象都必须支持权重训练；
- MetaRSI 式固定三层结构；
- 生产级 Docker/Slurm/rjob 实现立即完成。

v1 必须保证：

```text
兼容层能够提供工作环境和能力视图
agent 能完成初始化
三块内核能够循环运行
外部目标评测保持 agent 不可见
开放/固定对象策略能够生效
旧基础设施和测试不回归
```

## 当前设计共识（思想层）

- RSI 核心保持极简，只表达“初始化、执行、测试/观察、头脑风暴/反思/改进”的循环语义。
- agent 在兼容层供给的隔离工作容器中，整理已有资源并自行搭建工具、测试和工作流。
- 平台提供现实能力入口，不替 agent 规定记录、记忆、测试或持久化方式。
- 改进对象保持开放；人工固定对象只是开放对象集合的限制配置。
- agent 可以自造镜像并运行 Docker，但必须在隔离 builder/runtime 中完成，不能接触真实环境或宿主机 Docker 权限。
- rjob、沙盒、本地进程等只是不同的物理执行适配器；逻辑内核与物理分块保持分离。
- 人设定目标，agent 使用内部测试迭代，隐藏外部评测负责最终目标判断。
- 任意一层 RSI 的过程都可以成为更高一层 RSI 的观察和改进对象。
- Agent Runner 的 harness 可插拔且必须开源（例如 DeepSeek Harness、Codex）；
  平台不绑定单一 harness 产品，只提供隔离边界与 host 通道。


## Resource ceilings (Host gate, 2026-09-17 / 2026-09-19)

- ``BudgetSpec.max_gpu_per_lease`` default **1**; ``max_concurrent_gpus`` default **4** (Dean 2026-09-19)
- PolicyGateway hard-rejects (`resource_limit`); no silent clamp
- Host may hold multiple deploys for handover up to concurrent=4; per-lease still 1
- When concurrent deliberately set to 1, deploy→deploy overlap may hold 2
- Tests: `tests/test_resource_limits.py`, `tests/test_deploy_handover.py`
- Real rjob Harness smoke may use gpu=0 or gpu=1 per lease (2026-09-18)

## Real rjob via AgentGate (authorized 2026-09-17)

- Adapter: `multivac_rsi.compute.backends.rjob_rlaunch.RjobRlaunchBackend` (registry `rjob`)
- Contract: `docs/ADAPTER_CONTRACT.md`; safety: `docs/TEST_SAFETY.md`
- Red-line: `project_gpu` / gpu≤1 / zero mounts / ROLL_0722 / enable-sshd / destroy after smoke
- Host CLI smoke: `bash scripts/e2e-real-rjob-gate-smoke.sh` → `artifacts/real-rjob-gate-smoke/` (passed 2026-09-17)
- Harness main-path smoke: `bash scripts/e2e-real-rjob-harness-smoke.sh` → `artifacts/real-rjob-harness-smoke/` (`path=harness_executor`; not Host CLI)
- Stub remains `rjob-stub` (`supports("lifecycle") is False`); mock-rjob unchanged
- **Harness main path evidenced:** `artifacts/real-rjob-harness-smoke/` (lease-82c3cac42419; residual: HOSTNAME/NO_GPFS probe text harvest)
- **Never claimed without new auth:** GPFS mounts, GPU>1, HEVAL/JUDGE paths, holding workers without approval. GPU=1 is authorized (2026-09-18); GPU>1 is not.

