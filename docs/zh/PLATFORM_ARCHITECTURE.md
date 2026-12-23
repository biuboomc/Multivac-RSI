# 平台架构

本页写 r1 的职责划分：谁拥有什么，边界画在哪里，哪些东西是注册进来的、哪些是配出来的。
三类注册各自的入口见[三类注册](REGISTRATIONS.md)，循环的六个位置见
[改进循环的位置](IMPROVEMENT_LOOP_STEPS.md)，没有被证明的部分见
[r1 发布说明](RELEASE_NOTES.md)。

## 一句话

**Agent 拥有研究，Host 拥有边界。** Agent 决定改什么、申请什么算力、何时评测、
下一轮做什么、最终交哪个候选。Host 不提供研究规划器，也不替 Agent 挑候选；它强制
执行角色权限、预算与截止时间、租约策略、固定评测协议、凭据隔离和轨迹审计。

**三类注册，其余都是配置。** 接入一种算力是设备注册，适配一个外部库是库注册，
提供一个放在循环位置上的算法对象是算法注册。除此之外使用者写的每一样东西——任务包、
运行配置、本机站点配置——都是配置。

## 这张图里有什么

图里区分三件常被混为一谈的东西：**驱动 Agent 的模型（Driver）**、**Agent 的运行时
（Harness）**、以及**被训练和被评测的 target model**。三者独立配置。

```mermaid
flowchart LR
    U[人类目标] --> P[任务包<br/>数据 · checker · split · 停止策略 · 反馈粒度]
    RCFG[运行配置<br/>插件选择 · 预算 · Agent · 循环结构] --> H
    SCFG[站点配置（每台机器一份，在所有 checkout 之外）<br/>目录 · 网关 · 镜像仓库 · 凭据文件] --> H
    P --> H

    subgraph CONTROL[Host 控制面：不可被 Agent 改写]
        H[Host<br/>初始化一次并冻结任务权威]
        B[Budget + Ledger<br/>预算 · 租约 · 恢复]
        G[PolicyGateway + Secrets<br/>角色权限 · 凭据注入]
        M[Monitor + TrajectoryJournal<br/>方法准入 · 证据 · 轨迹]
        AG[AgentGate<br/>Agent 进程的唯一入口]
        EB[EvalBroker<br/>私有评测数据只在 Host 侧]
        GR[GenerationRegistry<br/>target generation 状态]
        H --> B
        H --> G
        H --> M
        H --> AG
        H --> EB
        H --> GR
        G --> AG
        M -.审计 gate / submit / 轮次.-> AG
        M -.检查方法与证据.-> EB
    end

    subgraph AGENT[Agent 运行面：可迭代工作区]
        D[Driver<br/>任意 OpenAI/Responses/Anthropic 兼容服务，或平台托管的一个本地模型]
        R[Harness 引擎<br/>claude-code · codex · dsh · opencode · pi]
        C[AgentContext<br/>任务视图 · 租约 · 训练 · 推理 · 反馈]
        W[Agent 工作区<br/>样本 · solver · 训练配置 · 候选引用]
        D --> R
        R --> C
        C --> W
        W --> R
    end

    AG --> C
    C -.允许的 aggregate / per_task / none 反馈.-> EB
    C -->|请求 TRAIN / INFER / DEPLOY| AG

    subgraph LOOP[改进循环：三块六位，没有操作的位置就是 Agent 的]
        OB[observe 填充]
        O2C[observe→change]
        CH[change 填充<br/>产出候选，不预设它是改进]
        C2E[change→experiment]
        EX[experiment 填充<br/>框架自己评测候选]
        E2O[experiment→observe<br/>闭合这一圈]
        OB --> O2C --> CH --> C2E --> EX --> E2O --> OB
    end
    W --> OB
    C --> CH
    CH --> AG

    subgraph TARGET[target model 计算面：任务包拥有语义，Host 拥有边界]
        L1[TRAIN 租约]
        L2[INFER / SOLVER 租约]
        L3[DEPLOY 租约]
        A[不可变候选<br/>SHA-256 · provenance]
        T[target generation<br/>被训练的模型，不是 Agent 的 Driver]
        L1 --> A --> L3 --> T
        L2 --> A
    end
    AG --> L1
    AG --> L2
    AG --> L3

    subgraph DEV[算力设备（SCP-Lab profile）]
        DV[设备类只有 compute_backend<br/>local · docker · rjob · 设备注册进来的后端]
    end
    L1 --> DV
    L2 --> DV
    L3 --> DV

    subgraph EVAL[只在 Host 侧的评测面]
        EV[零个、一个或多个评测 profile<br/>hidden 数据留在 Host]
        PR[反馈投影<br/>只投影任务声明允许的粒度]
        EV --> PR
    end
    T --> EV
    A --> EV
    EV --> EB --> PR --> OB

    subgraph OUTSIDE[平台之外的那一个位置]
        HD[由人执行的位置<br/>开请求 · 等到截止 · 记 returned/declined/unreturned]
    end
    E2O -.由人执行时.-> HD
    HD -.带来源标记的结果.-> OB

    subgraph STOP[停止由 Host 强制]
        Q{次数 / 时长 / 分数 / 预算}
        Z[固定终评 · 回收租约 · 写报告]
        Q -->|停止| Z
    end
    B -.强制预算与截止时间.-> Q
    E2O --> Q
    Z --> H
```

## 边界说明

### Host 侧

- **AgentGate** 是 Agent 进程能访问平台的唯一通道。所有请求经
  AgentGate → PolicyGateway，被允许、计费、记账之后才到达算力设备。
- **PolicyGateway** 是唯一的策略决策点。它拿解析后的策略和后端如实声明的能力比对，
  做不到就**拒绝**，从不静默降级。
- **EvalBroker** 在 Host 侧持有私有评测数据，按任务声明的粒度把结果投影给 Agent：
  `aggregate`（整体一个数）、`per_task`（每个实例一行）、`none`
  （`multivac_rsi.eval_config.FEEDBACKS`）。
- **Monitor 与轨迹**读整个控制面上发生的事，只读，不把 hidden gold 或逐题答案写进
  Agent 的工作区。
- **Budget / Ledger** 强制预算与截止时间，并支撑从检查点续跑和从记录节点分叉。

### 算力设备

一个算力后端就是一台设备，每个后端都被包成一台 SCP-Lab 设备（统一的设备描述、
状态机、执行记录、错误码），执行记录落在 `<run_dir>/compute_device.jsonl`。
**今天只有一个设备类**（`compute_backend`，`src/multivac_rsi/compute/scp_profile.py`）；
设备这层在设计上也能描述仪器、机械臂、仿真器，但第二种设备从未接入过，
这条通用性没有被任何运行验证。

### 循环

三块（observe / change / experiment）、六个可定义的位置（三处填充、三处连接）。
中间那块叫 **change** 而不是 improve：它产出的是一个**候选**，它是不是改进要等
experiment 才知道。

**自由就是没有操作。** 一个位置没有操作，runner 就不在那里排任何步骤，那个位置是
Agent 的；六个位置全空就是今天的默认行为，不是一个要打开的模式。**`newloop` 就是
递归**：一个 `newloop` 操作是又一整圈，它的观察对象是下层循环的轨迹和结果。

`experiment` 是 `FRAMEWORK_OWNED_POSITION`：没有操作坐在那里，评测候选由框架自己做。
这件事留下两个已记录的缺口（那次评测不计在任何执行者头上、它的步骤 id 会和被覆盖的
位置撞号），见[已知问题](KNOWN_ISSUES.md)第 4 条。

### 分层不是平台的一层

分层是 `multivac_rsi.loop_operations` 里的一个注册算法对象，不是架构里的一个组件；
`layers.py` 已退役。架构里真正为它存在的只有
`src/multivac_rsi/layer_link.py`，理由是**一个层栈每层是一个操作系统进程**：声明会递归，
执行不会压扁成一次，总得有东西做这个跨进程的跨越。见[多层 RSI](MULTILAYER_RSI.md)。

### Driver、Harness、target model 是三样东西

- **Driver** 只负责生成 Agent 的行动。可以是任何说 Chat Completions、Responses 或
  Anthropic Messages 协议的服务，也可以是平台托管部署的一个本地模型——后者的契约
  （`src/multivac_rsi/driver_services/contract.py`）与任何 serving 库无关，再接一个库是
  `multivac_rsi.driver_services` 里多一行。Driver 请求走控制端的计量代理，token 计入预算。
- **Harness 引擎**负责会话、工具、工作区和多轮上下文；它不是被训练的模型。引擎名字的
  唯一声明处是 `src/multivac_rsi/harness_engine.py` 的 `BUILTIN_ENGINES`，
  entry point 组 `multivac_rsi.harness_engines` 只能往上叠加——理由见
  [三类注册](REGISTRATIONS.md#为什么-harness-引擎在代码里声明而那个组只能往上加)。
- **target model** 走 `TRAIN → 候选冻结 → DEPLOY → 评测`，它的 `serve_url` 不会自动
  变成 Agent 的 Driver。

### 平台之外的那一个位置

循环里的一个位置可以由**人**执行：平台把请求写成一个 JSON 文件放在人或外部系统能
读到的目录里，等到一个可配置的截止时间，再把结果记成 `returned`、`declined` 或
`unreturned`（`src/multivac_rsi/human_step.py`）。一个在真实世界里部署出去的实验就是这种
位置——平台既不决定它什么时候回来，也不决定它报回来的是不是真的，它的代价付在世界里
而不是 GPU 秒里。回来的数带来源标记，所以它永远不会和平台自己封存的测量混在一起。
整条"一个人把平台当自己的 harness 来用"的路径见
[从一句指令驱动循环](DSH_INSTRUCTION_PATH.md)。

**三个执行者的值不是完备的**：平台自己评测候选时，它既不是 agent、也不是 plugin、
也不是人，这个值不存在。这是和上面 `experiment` 那个缺口同一件事的另一面，它是开着的。
