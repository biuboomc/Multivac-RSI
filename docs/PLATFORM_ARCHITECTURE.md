# RSI 平台目标架构

这张图区分了驱动 Agent 的模型和被训练/评测的 target model，并把 Agent 内循环、Host 外循环和 target generation 交接循环分开表示。

这是平台的目标 ownership 形态。当前五个任务的实际 ownership 见
`docs/AGENT_OWNERSHIP_AUDIT.md`；任务可以暂时使用 Host-orchestrated
adaptation，但必须显式标注，不能把它写成 Agent 自主闭环。

```mermaid
flowchart LR
    U[任务配置 / 人类目标] --> P[Task Package\n任务数据、训练器、solver、split、停止策略]
    P --> H

    subgraph CONTROL[Host 控制面：不可被 Agent 改写]
        H[Host]
        B[Budget + Ledger\n预算、租约、恢复]
        G[PolicyGateway + Secrets\n角色权限、秘密注入]
        M[Monitor + TrajectoryJournal\n方法准入、反作弊、证据、轨迹]
        AG[AgentGate\nlease / connect / eval projection]
        EB[EvalBroker\nHost-only evaluator binding]
        GR[GenerationRegistry\ntarget generation 状态]
        H --> B
        H --> G
        H --> M
        H --> AG
        H --> EB
        H --> GR
        G --> AG
        M -.审计 gate / submit / cycle.-> AG
        M -.检查 method / evidence.-> EB
    end

    subgraph AGENT[Agent 运行面：可迭代工作区]
        D[Agent Driver\n本地 vLLM/SGLang 或远程 OpenAI-compatible]
        R[Agent Harness\nCodex / DSH / OpenCode / Pi]
        C[AgentContext\n任务视图、租约、训练、推理、反馈]
        W[Agent Workspace\n样本、solver、训练配置、候选引用]
        D --> R
        R --> C
        C --> W
        W --> R
    end

    AG --> C
    C -.允许的 aggregate / per-item / pass-fail feedback.-> EB
    C -->|请求 TRAIN / INFER / DEPLOY| AG

    subgraph INNER[Agent 内循环：一轮改进]
        O[Observe\n读取允许反馈]
        I[Improve\n改样本 / solver / 训练参数]
        X[Execute\n调用训练、推理或代码执行]
        S[Submit candidate\n提交 source / weights / final_model]
        O --> I --> X --> S --> O
    end
    W --> O
    C --> X
    S --> AG

    subgraph TARGET[Target model 计算面：任务包拥有语义，Host 拥有边界]
        L1[TRAIN lease\n训练 MiniCPM 或生成 source patch]
        L2[INFER / SOLVER lease\n推理或执行 solver]
        L3[DEPLOY lease\n复制权重并启动 serve]
        A[Immutable candidate\nSHA-256 / provenance]
        T[Target generation\n被训练模型，不是 Agent driver]
        L1 --> A --> L3 --> T
        L2 --> A
    end
    AG --> L1
    AG --> L2
    AG --> L3

    subgraph EVAL[Host-only 评测面]
        EV[Public / held-out / capability evaluator\nhidden data 留在 Host]
        PR[Feedback projection\n只投影任务声明允许的粒度]
        EV --> PR
    end
    T --> EV
    A --> EV
    EV --> EB --> PR --> O

    subgraph OUTER[Host 外循环：跨轮控制]
        Q{停止策略\n尝试次数 / 总时长 / Agent 决定}
        N[选择候选、记录 receipt、恢复状态]
        Q -->|继续| N --> O
        Q -->|停止| Z[关闭 run\n保留审计和证据]
    end
    EB --> N --> Q
    M --> N

    subgraph HANDOVER[Target generation 交接循环]
        CP[copy weights into self/<generation>]
        HC[health check]
        AT[attach harness metadata]
        ST[serve / handover stop\n只 stop，不删除历史证据]
        CP --> HC --> AT --> ST
    end
    GR --> CP --> HC --> AT
    AT -.只更新 target endpoint；不改变 Agent driver.-> R
```

## 边界说明

- **Agent driver** 只负责生成 Agent 的行动；本地 vLLM/SGLang 和远程服务商都实现同一个 `AgentDriver` 接口。
- **Agent harness** 负责会话、工具、工作区和多轮上下文；它不是被训练模型。
- **Target model** 经过 `TRAIN → candidate freeze → DEPLOY → EVAL`，其 `serve_url` 不会自动成为 Agent driver。
- **Monitor** 横切整个 Host 控制面，检查方法、候选、证据和轨迹；它不把 hidden gold 或逐题秘密写入 Agent workspace。
- **EvalBroker** 只在 Host 侧接触 evaluator 和 hidden 数据，再按 TaskSpec 的反馈粒度投影结果。
- **内循环** 是 Agent 改进候选的循环；**外循环** 是 Host 根据反馈、预算和停止策略决定是否进入下一轮。
