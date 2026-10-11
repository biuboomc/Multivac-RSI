# 仓库结构、设计差距与复现失败审计

审计日期：2026-10-11。代码基线：`repro/platform-consolidation` / `04fcb03`。本次暂停实验，只检查代码与已有运行证据，不启动模型、训练或评测，不删除代码和实验目录。本文件是整理报告，不表示下面的重构已经实施。

## 结论

仓库有可复用的协议、执行边界和真实后端，但还不是外部用户通过配置即可稳定使用的 RSI 平台。后续开发把任务迁移、基础设施诊断、兼容旧运行和产品能力同时堆进一个发行包；没有先稳定最短产品路径。测试数量、GPU 租约成功和历史评分曾被过度用来描述整体进展。这是实施与验收顺序的问题，不能主要归因于 Agent 模型或用户目标。

“一切皆配置”应指：共性机制稳定，用户用配置选择实现与参数，领域行为在插件里。它不意味着任何新任务只需 JSON、完全不需要适配器，也不意味着将 Python 特例藏进一个插件名就已完成通用化。

## 1. 实际目录

Git 跟踪文件统计（不计缓存、虚拟环境和未跟踪文件）：`src` 180 个文件，其中 Python 169 个、38,670 行；`tests` 184 个文件；`scripts` 63 个；`docs` 275 个；`examples` 112 个；`artifacts` 148 个。规模本身不是失败证据，问题是职责和路径没有收敛。

```text
rsi-platform-posttrain/                 # 当前平台整合工作树
├── src/rsiplat/
│   ├── kernel.py, loop.py, initialization.py, targets.py
│   │                                    # 原始三段循环与目标/初始化抽象
│   ├── run_config.py, task_package.py, run_intent.py, plan_compile.py
│   │                                    # 配置加载、装配、冻结与任务意图
│   ├── agent*.py, tool_rpc.py, gate_relay.py
│   │                                    # Agent 工具、进程/worker、控制面入口
│   ├── runner/                          # Harness、实际会话循环、SDK适配、恢复、技能
│   ├── compute/                         # 租约协议、网关、local/docker/rjob 后端
│   ├── evaluation_backend.py, evaluation_runtime.py, evaluators/
│   │                                    # 新评测生命周期、库适配与组合
│   ├── eval_broker.py, eval_contract.py, eval_backends.py
│   │                                    # Broker、旧 profile/scorer 及兼容路径
│   ├── task_setups/                     # 五任务的准备/绑定/终评/恢复实现
│   ├── score_backends/                  # 大量任务专有评分、GPU运行和来源检查
│   ├── driver_*.py, managed_driver.py    # 模型调用代理、计量、本地Driver服务
│   ├── host.py, budget.py, execution_accounting.py
│   │                                    # Host装配、预算与账本
│   ├── monitor.py, ownership.py         # 方法/证据检查、轨迹与归属审计
│   └── recursive*.py, run_resume.py, protected_runtime.py
│                                        # 递归/恢复/权限相关实现
├── examples/task_packages/              # 任务声明、brief、评测材料、训练器
├── examples/plugins/, examples/vllm_driver_bounds/
│                                        # 自定义插件和本地serve参考实现
├── scripts/                             # task launcher、审计、历史路径、smoke混合
├── tests/                               # 协议/回归/fixture测试
├── docs/                                # 设计、进度、计划、历史验收与证据
├── artifacts/                           # 部分历史证据已进入Git
├── docker/                              # 特定运行环境材料
└── runs/, build/, dist/, .venv/          # 本地运行/构建材料，主要被Git忽略
```

远端用户指定的 `rsi/source` 与 `rsi/runs` 存储布局仍应保持。实验独立目录不是问题；问题是新运行的准备过程仍依赖仓库外的 operator 脚本和历史配置，尚不能从一个清楚的发布入口重建。

## 2. 实际产品执行路径

```text
rsiplat-run 配置
  → RunConfig.check + TaskPackage
  → TaskSetup.prepare_package
  → ComputeBackendResolver + Host
  → 准备公共工作区 / 可选本地 Driver 服务
  → 分配 Agent worker，TaskSetup.bind_worker 绑定评测
  → runner.main → run_owned_session → Harness/Driver
  → Agent 调用 AgentGate 的 lease/connect/eval 工具
  → PolicyGateway / ComputeBackend 执行
  → EvalBroker / EvaluationBackend 评测、Monitor审计、反馈投影
  → Agent 继续/停止/选最终候选
  → 固定 final 协议（若任务声明）与资源回收
```

这条配置入口没有直接按五个 benchmark 名称调度研究轮次，是已有的正向基础。Host执行 Agent 请求或固定终评不等于代替 Agent 决策。

但 `ThreeBlockKernel`、旧 `InnerLoop`、`iteration_session`、`own_loop` 同时保留。实际配置产品入口使用 `own_loop`，原始三段 Kernel 更像测试/兼容组合。没有充分清楚地收敛“唯一产品路径、兼容路径、诊断路径”。

`own_loop` 还要求 Agent 在 turn 结束时通过 `.rsi/agent_next.json` 或消息元数据提供下一段输入；缺失就结束为 `continuation_missing`。这是一个平台自定义会话协议，和“自由探索的主 Agent”不是天然等价。不能由 Host 写研究续轮弥补，但应该通过稳定的 Harness 适配和通用会话状态解决，而非不断在任务 brief 中追加提醒。

## 3. 与用户目标的差距

| 用户目标 | 已有基础 | 实际差距与代码证据 |
|---|---|---|
| 精简、领域无关的共享循环 | `kernel.py` 的 Execute/Test-Observe/Reflect-Improve 协议；新配置入口 | 多种 loop/兼容模式并存；通用 `runner/skills_data/rsiplat-compute.md` 写入 MiniCPM、Pack-1、历史Session |
| 一切皆配置 | TaskSpec、RunIntent、RunConfig、插件 entry point、冻结快照 | TaskSetup 在Python里生成较长任务流程和路径；`extra`、inventory、brief和插件options分担配置；需要厘清单一权威来源，不能把“有配置字段”当可配置性完成 |
| 自有算力/物理环境易接入 | ComputeBackend、Capabilities、Resolver，真实local/docker/rjob实现 | `agent_cpu.py` 自带PJLab registry镜像fallback；多个任务setup/runner仍依赖特定workspace布局；新增用户仍需理解内部装配 |
| 评测库像算力后端一样接入 | 新 EvaluationBackend 的evaluate/status/wait/cancel/resume/receipt/usage；lm-eval、Inspect、自定义command/group | 旧ScoreBackend和新EvaluationBackend并存；`eval_backends.py` 仍按GPQA/AI4AI/Gödel名称选择兼容policy；Harbor/OpenCompass旧槽位含fixture/stub，不能算真实库接入 |
| Agent自主重跑 | 新路径不由Host代写候选/研究continuation；固定终评保留控制面 | 工具说明、错误诊断、异步依赖和续轮协议缺少可靠完整验证；旧Host控制脚本仍存在，历史验收易混淆 |
| Monitor及轨迹重放 | `monitor.py`有准入、反作弊、证据和Host-owned脱敏journal | 字段存在性不是理由真实；日志审计不是可重放执行；N层worker闭环尚无完整真实验收 |
| 修改范围是硬控制 | RolePolicy、TargetScope、进程/路径边界相关实现 | 部分目标只是声明；dev-open测试不能证明物理隔离，也不能证明允许修改面已完全强制 |
| 一套平台完成五复现 | 五任务准备和评分实现及历史分数 | 大量task专有代码随平台包发行、插件与Host内部耦合；最新公共运行时五任务完整验收仍为0 |
| 外部研究者拿来就用 | README和示例配置 | README仍含61测试/仅本地入口等旧说法；多份架构和ownership文档过时；启动还依赖operator辅助材料；没有外部用户首跑验收 |

领域插件有专有代码本来合理。真正的问题是共享路径依赖任务名字、默认物理环境进入公共模块、插件访问私有字段，以及用户仍需绕过公开入口做装配。

额外发现：Gödel `task_setups/godel.py:149` 创建独立 evaluator Host，尚未使用最新共享 `accounting_host=root` 机制；它的solver模型预算与Agent driver预算有不同声明，是否按预期整体计量需要统一定义。不能把AI4AI/AIME的局部共享预算修复宣传为五任务统一完成。

## 4. 为什么连最小复现也不稳定

### 4.1 我没有先证明最短链路

正确顺序应是：任务适配器独立证明训练/执行和评分语义 → 通过同一公共接口完成一次确定的工具链验证 → Agent完成一个真实候选及反馈 → Agent第二轮自主改进 → 才扩到五轮与其他任务。

实际是在上述链路尚未可靠时，同时推进迁移、预算、历史恢复、权限、Driver serve、多个任务和大量契约测试。每轮实跑发现一处断点后补一处，下一轮再发现下一处；局部通过不断增加，端到端成功没有对应增加。

### 4.2 训练与复现语义没有先验收

旧GPQA结果37/100→39/100是真实评分证据，但旧训练器只消费合成数据中的第0行，不能用“五候选”证明完整数据训练。后来独立GPU验证16行/16步才暴露并修复这一缺口。AIME已有10/30→11/30，也仍需完整训练来源证据；AI4AI固定Formal413重算无提升。提高分数不是平台闭环的必要条件，但合法训练/候选/评分语义必须完整。

### 4.3 Agent承担了过多平台装配负担

Agent目前要理解：baseline先决条件、lease申请与等待、真正在哪个worker执行、模型/数据路径、候选冻结、提交字段、异步轮询、租约回收、最终选择和turn间续轮文件。自主研究不等于要求模型反复正确处理所有低层运输细节。平台可以提供通用、类型化的执行/提交/等待操作，由Agent选择输入、动作和下一轮；基础设施层代执行不等于Host研究指挥。

### 4.4 测试覆盖与产品可用性不匹配

最新612项选定Linux契约测试有价值，但不是整仓验收，也不是Agent真实端到端成功率。Fake/fixture、静态字段、一次GPU租约和Checkpoint保留各证明一个局部性质。公共配置入口、真实工具描述、资源路径、合法候选、反馈和自主续轮必须在同一条证据链中通过。之前我的汇报没有足够突出这个区别。

### 4.5 历史兼容与开发材料侵入产品

本地有7个worktree；GPQA工作树仍有`04fcb03`文档cherry-pick冲突（`DU docs/REPRO_MIGRATION_MATRIX.md`）。主工作树未跟踪`uv.lock`。远端最新部署代码为`b11462e`，主分支HEAD是其后的文档提交，不能仅比HEAD不同就认定代码不同；但当前发布身份、分支同步和运行证据需要显式清单。不断cherry-pick公共修改到任务分支使验证矩阵更复杂。

## 5. 最新运行证据：更大的Driver没有解决接口使用问题

运行：`gpqa-local-driver-20261011-d0f4ab340e`，Qwen3-30B-A3B-Thinking-2507。

- Controller已退出，Driver和本轮相关scheduler worker已停止；本次不重启。
- Agent报告`ok=false, stop=agent, turns=1, completed_attempts=0`。
- 账本累计tokens：2,266,430（含受管探针）；不能当作单次输出长度或美元费用。
- 基线最终完成：accuracy=0.37。
- 多次提交因为缺rationale/changed_surface、baseline尚未完成而拒绝；申请训练还遇到并发租约4上限。
- 一个candidate evaluation进入后失败：`dry-run marker is not a trained checkpoint`；不能声称真实训练成功。
- 轨迹和native checkpoint完整保留。

这些事实说明Agent在当前环境中错误地操作了流程，也说明平台给Agent的操作面和等待/恢复体验没有经过足够可靠的整体验证。不能仅通过不断换大模型、扩配额、加任务提醒来代替修复。尚未逐条重建最新native训练命令，因此不从此报告推断dry-run文件的全部产生过程。

另发现一个2026-09-22遗留CPU worker `rsi-agent-cpu-0922-4528799`仍Running；已按用户暂停要求stop并确认Stopped，没有删除历史文件。

## 6. 应收敛到的结构与顺序（尚未实施）

```text
core/                 # 生命周期/配置类型/候选/停止语义，不含任务和厂商
runtime/              # Agent会话、统一工具、worker与控制面装配
compute/              # 稳定协议与独立backend插件
evaluation/           # 一个评测生命周期协议，库插件与组合
monitor/              # 轨迹、审计和安全反馈投影
drivers/              # Driver接口/transport，本地及远端实现
plugins/tasks/        # 五任务专有准备、训练/solver协议、评分适配
examples/             # 用户最小配置与自定义插件样例
tests/                # 契约 + 公共入口端到端，不把fixture算真实复现
docs/                 # 统一当前架构/状态，历史文档单独索引
legacy/               # 旧Host loop、旧scorer与历史launcher，退出默认发布路径
```

先明确唯一产品路径与各模块公开接口，整理现有代码的迁移清单；再让平台默认不包含任务/厂商语义，任务插件通过公开接口获取Compute/Evaluation/Monitor服务；收敛新旧评测与loop入口；提供低层执行细节封装，但不代写研究决策；通过一个任务的最短公共路径验证后再扩展五项。暂不做物理搬文件或大规模重写，以免在没有依赖迁移方案时再制造兼容层。

本次仅增加本报告及入口/历史文档标识，没有修改运行代码，没有执行重构或测试实跑，没有修复尚未完成的cherry-pick。下一阶段需要先以此审计收敛范围，而不是继续实验驱动地堆补丁。

## 证据入口

- 原始原则：`docs/RSI_CORE.md`、`docs/ARCHITECTURE.md`。
- 用户完整目标：`docs/superpowers/plans/2026-10-08-platform-work-goals-and-plan.md`。
- 配置执行：`src/rsiplat/run_config.py:241`、`runner/main.py`、`runner/own_loop.py:79`。
- 任务污染：`runner/skills_data/rsiplat-compute.md:11`、`agent_cpu.py:29`、`eval_backends.py:52`。
- 新评测协议：`evaluation_backend.py:117`、`evaluation_runtime.py:57`。
- 任务内部耦合例：`task_setups/godel.py:149`、`:168`。
- 远端本轮：`/mnt/shared-storage-user/account/rsi/runs/gpqa-local-driver-20261011-d0f4ab340e/{agent_process/report.json,gate_audit.jsonl,ledger.jsonl,heval/broker_state.json,heval/evaluation_runs/*/backend_state.json}`。
