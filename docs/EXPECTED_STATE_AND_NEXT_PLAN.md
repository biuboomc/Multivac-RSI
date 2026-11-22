# RSI 平台期望状态与下一步行动计划

> 2026-10-08 更新：最新工作目标、已知缺口、实施顺序和验收标准见[工作目标与计划](superpowers/plans/2026-10-08-platform-work-goals-and-plan.md)。本文保留早期设计记录；其中状态判断、层级编号、Host continuation 和直接 DEPLOY 示例以新计划为准，不能作为当前完成证据。

## 一、最终期望

平台应当是一套可以承载不同 RSI 任务的统一运行时。任务之间可以更换模型、训练框架、评测库和计算后端，但不改变以下核心边界：

1. **Agent 自己负责研究闭环**：读取初始目标，修改允许的样本/solver/训练配置，申请资源，提交候选，读取允许反馈，并决定是否继续下一轮。
2. **Host 负责控制面**：预算、租约、秘密、worker 生命周期、Monitor、hidden evaluator、候选冻结、恢复和审计由 Host 掌握。
3. **Target model 与 Agent driver 分离**：Agent driver 可以是本地 vLLM/SGLang 或远程 OpenAI-compatible 服务；target model 单独经过 TRAIN/INFER/DEPLOY/EVAL。
4. **评测库可插拔**：LLM、VLM 和 Agent 评测通过统一配置和 adapter 接入，不能把某个 benchmark evaluator 写死进 RSI kernel。
5. **Recursive RSI 可按启动配置扩展**：运行前声明 RSI 层数，每层对应一个独立 Agent worker；子层的 Monitor 轨迹经过安全投影后，成为上一层的可见反馈。

## 二、统一运行模型

### Agent 内循环

```text
读取初始目标
  → 观察允许反馈
  → 修改样本 / solver / 训练配置
  → 通过 AgentGate 请求 TRAIN / INFER / DEPLOY
  → 提交 candidate
  → 读取 EvalBroker 投影
  → 继续或请求停止
```

### Host 外循环

```text
加载 Task Package 和 Unified Evaluation Config
  → 创建 Agent worker / Recursive workers
  → 绑定 Monitor + EvalBroker
  → 执行 typed leases 和 Host-only evaluator
  → 记录 receipt、轨迹和预算
  → 根据 attempts / wall-time / agent-decides 停止
```

### 多层 Recursive RSI

```text
L2 worker：改进 L1 的 RSI 流程
      ↑ parent-safe Monitor replay
L1 worker：改进 L0 的 Agent / 训练流程
      ↑ parent-safe Monitor replay
L0 worker：改进具体模型、solver 或数据
      ↓ AgentGate
Host：创建 worker、执行 evaluator、保存完整审计
```

## 三、统一评测配置

所有任务启动时都应读取 `multivac_rsi.evaluation_config.v1`。配置至少声明：

- `modality`：`llm`、`vlm`、`agent`；
- `adapter`：评测库或平台原生 backend；
- `suite` / `split`：套件和数据划分；
- `metrics`：方向、目标值、最小增量、权重；
- `candidate_kind`：weights、final_model、source_patch、code 等；
- `feedback`：aggregate、per-item、pass/fail 等允许粒度；
- `stop`：尝试次数、总时长或 Agent 自主停止；
- `resources`：GPU、CPU、内存和 evaluator runtime；
- `baseline`：是否需要匹配基线及比较指标；
- `ownership`：Agent-owned、Agent source loop + Host replay 或 Host-orchestrated。

当前已登记的开源生态包括：

- LLM：`lm-evaluation-harness`、OpenCompass、EvalScope、Inspect AI；
- VLM：OpenCompass、EvalScope、VLMEvalKit；
- Agent：Inspect AI、AgentBench、BrowserGym、SWE-bench、τ-bench；
- 平台原生：RSIBench HEVAL、PostTrainBench、AI4AI Formal、Gödel、AAR。

适配器 catalog 已建立，但 catalog descriptor 不等于第三方库已经安装或运行验证。真正接入必须绑定 evaluator image、依赖锁定、数据 ACL、Host-only scorer 和 runtime receipt。

配置中的安全目标投影会同时写入：

- `TaskSpec.extra["evaluation_goals"]`；
- Agent workspace 的 `.rsi/inventory.json`；
- 首轮 opening brief；
- `TaskPackageAgentView.evaluation_goals`。

Evaluator 路径、hidden 数据、gold、凭据和原始逐题结果不进入投影。

## 四、当前状态

已经具备：

- 五个任务各自的技术复现 closure 和独立分支；
- Host/AgentGate/PolicyGateway/Monitor/EvalBroker 共性控制面；
- ledger、预算和 EvalBroker 恢复；
- AgentDriver 与本地 serve 支持；
- `multivac_rsi.evaluation_config.v1`、adapter catalog 和初始目标投影；
- Recursive RSI 的层级配置、worker plan 和 Monitor replay projection 契约；
- GPQA package evaluator、HEVAL isolation、Monitor control path 和 resume replay。

当前仍是部分完成：

- Recursive worker 已通过 `ComputeAdapterWorkerSpawner` 绑定到通用
  `ComputeAdapter` contract，并有 fake replay smoke 以及真实
  `Host → PolicyGateway → ComputeClientAdapter → LocalProcessBackend` 的
  GPU=0 lifecycle smoke；rjob、Slurm、Kubernetes 的真实 backend spawn
  仍未启用；
- catalog 中多数第三方评测库仍是 descriptor，需要逐个做 runtime adapter；
- 五个任务的 Agent ownership 不一致：GPQA 最完整，DPO 是 Agent source loop + Host replay，Gödel/AIME/AAR 当前主要是 Host orchestration；
- 统一 evaluator image registry、依赖指纹和跨任务 usage accounting 仍需补齐。

## 五、下一步行动顺序

### 1. 固化启动配置和验收门

- 将 `evaluation_config` 和可选 `recursive_rsi` 作为 Task Package 的正式入口；
- 启动时校验 adapter、modality、candidate kind、stop policy、ownership 和资源上限；
- 启动后生成一份不可变的 `run_intent.json`，记录本轮初始目标；
- closing gate 同时检查 technical closure、agent ownership 和 evaluator receipt。

**验收条件**：任意任务都能从一份配置恢复初始目标、层数、评测目标、资源上限和停止策略，且 Agent 投影不含 Host-only 字段。

### 2. 完成多层 worker runtime

- 让 `ComputeAdapterWorkerSpawner` 接入 LocalProcessBackend/mock adapter 的
  完整 lease lifecycle，再按同一 contract 接入 `RjobRlaunchBackend`、Slurm
  和 Kubernetes；
- 每个 level 使用独立 worker、独立 workspace、独立 Monitor journal 和 lease 预算；
- 采用 bottom-up 启动、top-down 停止或异常时逐层释放；
- 父层只读取 `parent_replay.jsonl`，Host 保留完整子层 journal；
- 为每一层增加 resume、失败重试和 orphan worker 清理。

**验收条件**：三层 stub replay 能真实启动三个 worker；L1/L2 能读取下层 aggregate/evidence/stop 投影；gold、逐题分数、路径和 secret 不会跨层泄漏。

### 3. 先完成一套 LLM evaluator adapter

- 先接 `lm-evaluation-harness` 或 Inspect AI 作为标准文本 LLM adapter；
- 把模型路径、prompt template、batch、generation 参数、数据 split 和指标写入 evaluator image/config；
- 输出统一 `ScoreBackend` 结果、runtime receipt、模型 fingerprint 和 evaluator fingerprint；
- 用 GPQA 或 AIME 任务做完整 Host-only replay。

**验收条件**：同一 `evaluation_config` 可以替换 target model，而不修改 Agent loop、Monitor 或 EvalBroker；重复提交不会重复评分。

### 4. 接入 VLM evaluator

- 选择 VLMEvalKit 或 OpenCompass VLM runner；
- 扩展 candidate/input contract，支持 image/video/document artifact 引用；
- 保持媒体内容 ACL 和 hidden image labels 在 Host；
- 将视觉指标映射为统一 metric goals。

**验收条件**：Agent 只看到允许的多模态任务描述和 aggregate feedback；Host receipt 能重放同一模型、数据和模板指纹。

### 5. 接入 Agent evaluator

- 选择 Inspect AI、BrowserGym、SWE-bench 或 τ-bench 中一套；
- 把 environment snapshot、tool contract、trajectory、success rubric 和 step budget 纳入 adapter；
- 将 agent trajectory 纳入 Monitor，但不把 evaluator hidden state 写入 Agent workspace；
- 支持 code patch、tool trace 和 final answer 三类 candidate。

**验收条件**：Agent task evaluator 能通过统一 `eval.submit_attempt` 运行，Host 可以验证工具调用、环境状态和最终 rubric，Agent 只收到声明粒度的反馈。

### 6. 将五个复现任务逐一迁移到 Agent-owned closure

- GPQA 作为参考实现，保持 worker-resident 五轮闭环；
- DPO 保留 Agent source/proxy loop，把正式 replay 的 Host boundary 写入 receipt；
- Gödel 把 solver 修改和 code submission 移入 Harness worker；
- AIME 把训练数据/配置生成和 final_model submission 移入 Agent worker；
- AAR 把 public feedback、训练 rows 和 weights submission 移入 Agent worker。

**验收条件**：每个任务的 closure report 同时出现 AgentHarness 轨迹、AgentGate submit、Monitor evidence、Host evaluator receipt 和明确 ownership；Host 脚本不得代替 Agent 写候选或选择下一轮方法。

### 7. 最终整合验证

- 对五个任务运行同一套 registry/config/Monitor/ownership validator；
- 对每个 modality 至少保留一份真实 evaluator receipt；
- 对递归运行保留三层 replay 和跨层恢复证据；
- 只在 technical closure、ownership、evaluation receipt 和信息边界全部通过时标记整合完成。
