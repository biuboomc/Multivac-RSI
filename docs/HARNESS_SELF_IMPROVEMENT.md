# Harness 自指迭代与更新

目标：agent 不仅改「业务算法」，还能把 **自身所用的开源 harness 的行为面**（配置、插件、提示、skills、工具组合）当作改进对象，在边界内可迭代、可回滚。
**可迭代 ≠ 重建镜像**：引擎可预装在镜像里保持相对固定；迭代发生在工作区里的 harness 面上。

这与思想层共识一致：改进对象开放；平台不规定 agent 内部设施；镜像构建与运行隔离；递归复用同一内核。

## 1. 分层：什么可变，什么不可变

```text
┌──────────────────────────────────────────────────────────┐
│ Host / 策略 / HEVAL / 密钥 / 预算     ← 不可被 agent 改写 │
├──────────────────────────────────────────────────────────┤
│ multivac_rsi 契约（AgentHarness Protocol、租约、信息边界）      │
│     ← 平台版本演进；agent 不可直接改 Host 代码             │
├──────────────────────────────────────────────────────────┤
│ 运行时底座镜像层（OS、Python、可选预装 CLI）               │
│     ← 只作 bootstrap；大版本由人/CI 发布 digest            │
├──────────────────────────────────────────────────────────┤
│ Harness 可变面（推荐落在工作区 / 制品库，而非只读镜像层）   │
│  - 配置 / profile / Cordis 插件组合                        │
│  - skills / tools / prompts                                │
│  - 适配器胶水（调用 dsh/codex 的薄包装）                   │
│  - 可选：harness 源码检出或 patch                          │
│     ← agent 自改的主战场；可 snapshot / rollback           │
└──────────────────────────────────────────────────────────┘
```

**不要**指望 agent「原地改死镜像里的 `/usr` 再希望下次租约还在」——租约销毁即丢。  
自指更新必须落在 **可持久化的制品**（Archive / 对象存储 / 新 image digest）上。

## 2. 三种更新通道（可并行）

### A. 配置与插件面（最快、最安全，默认先做）

- Harness 以「工作区布局」启动：`RSI_WORKDIR` 下的 `harness/<id>/`（profile、plugins、skills）。
- agent 改这些文件 = 改自己的运行时行为；不碰平台契约。
- Host `archive.submit` 把目录打成 artifact；下一轮 `WorkContainer` `put` 恢复。
- `RSI_HARNESS` 仍选 dsh/codex 引擎；**引擎二进制可固定，行为面可迭代**。

适用：提示词、工具开关、插件组合、编码规范、子 agent 拓扑。

### B. 适配器胶水（可选；先搞懂再决定要不要让 agent 改）

**「适配器胶水」是什么：**  
开源 harness（dsh / codex）各自有自己的 CLI 或 SDK；multivac_rsi 只认统一的
`AgentHarness` 接口（`start` / `stop` / `run_turn` / `capabilities`）。  
中间那一层「把统一接口翻译成 dsh 或 codex 的具体调用」的薄代码，就叫适配器胶水。

它不是 harness 本身，也不是 RSI 内核；只是接线：

```text
RSI / Host  ──▶  AgentHarness 契约  ──▶  胶水(dsh|codex)  ──▶  真实开源引擎
```

例如：`run_turn(prompt)` → 胶水里变成 `codex exec ...` 或 `DeepSeekHarness.run(...)`，
再把结果填回 `HarnessTurnResult`。

默认建议：胶水由平台维护、版本稳定；agent 的自指迭代优先改 **A 配置/插件面**。
只有当你希望 agent 连「怎么调用引擎」也能改时，才把胶水放到工作区 overlay 让它 patch。

### C. 引擎大版本升级（可选，**不是**「可迭代」的前提）

产品结论：**harness 可迭代不依赖镜像重建。** 日常自改走 A（以及需要时的 B）。

仅当人/运维要升级底层引擎二进制（换 Codex/DSH 大版本、换系统库）时，才走隔离
`image-builder` 发新 digest。那是发布通道，不是 agent 每轮自指的路径。

## 3. 自指在目标目录里怎么挂

把 harness 注册为兼容层目标，例如：

| target id | kind | 可观察 | 可修改 | 操作 |
|---|---|---|---|---|
| `harness.profile` | config | ✓ | ✓ | read/write/diff |
| `harness.plugins` | tree | ✓ | ✓ | add/remove/patch |
| `harness.adapter` | code | ✓ | 可选 | patch/test |
| `harness.engine` | image/runtime | ✓ | 默认否 | 人发布新镜像时才变；非自指主路径 |
| `harness.process`（元） | rsi-process | ✓ | 上层 RSI | 改进「如何改 harness」 |

`TargetMode.OPEN` 下 agent 自选；人可用 FIXED 禁止 `harness.engine` 而只允许 profile。

## 4. 推荐工作流（一轮自改）

```text
1. initialize：发现 harness.* 目标 + 当前 digest/版本写入 state
2. execute：改 profile/plugins 或提交 Dockerfile patch
3. test/observe：内测（固定用例 + harness 自带 smoke）
4. reflect：更新下一轮计划（仍在 workspace harness 面）
5. Host：外评测；通过则 archive harness 面
6. 下一轮 WorkContainer 恢复「归档的 harness 面」；引擎镜像保持不变
```

回滚：`archive.rollback(node)` 恢复 harness 配置/插件面即可。

## 5. 与「单镜像双引擎」的关系

当前规划：一份镜像可同时带 **dsh + codex 引擎**。  
自指迭代时：

- **引擎二进制**：由镜像预装，人偶尔升级；**不**作为每轮可迭代手段。
- **行为与配置**：快变，走通道 A；多套引擎可共享改进后的 skills/规范，或分树 `harness/dsh`、`harness/codex`。
- 切换引擎仍用 `RSI_HARNESS`；自改对象是树，不是把某个引擎写死进内核。

## 6. 递归层级（可选）

| 层 | Subject |
|---|---|
| L0 | 业务算法 / 模型 |
| L1 | harness 配置与插件面 |
| L2 | 「如何改 harness」的流程本身（元 RSI） |

根 HEVAL 与资源策略始终在人侧；上层不能授予自己 HEVAL 或宿主机 socket。

## 7. 落地顺序建议

1. **先做 A**：WorkContainer 约定 `harness/` 布局 + archive 快照/恢复；dsh/codex 都从该布局读配置。  
2. 目标目录挂上 `harness.profile` / `harness.plugins`（自指主路径）。  
3. 平台侧实现稳定的 dsh/codex **胶水**（agent 默认不改）。  
4. 需要时再开 L1/L2 递归 Subject；镜像重建只留给人做引擎大版本发布。

## 8. 明确不做

- agent 改 Host 策略表、密钥、HEVAL 题面。  
- 把「每轮自指」绑定到镜像重建或 `docker commit`。  
- 无内测/无 archive 的原地覆盖导致不可回滚。  
- 闭源 harness 内核（与开源约束冲突）。

## 9. 主路径：run config 的 `self_iteration`

自我迭代由 run config 的顶层 `self_iteration` 段选择，走 `multivac_rsi.run_config` 主路径，
没有单独的 smoke 或 stub 通道。迭代对象二选一：

| `subject` | 迭代对象 | 生成方式 |
|---|---|---|
| `driver_weights` | 驱动本 Agent 的模型权重 | 托管 vLLM Driver（`driver_service: managed-vllm`）在启动时加载本代模型并接入 harness；Agent 训练该模型，选中的 checkpoint 可成为下一代 Driver |
| `harness` | Agent 的行为制品 | `initial.harness.scope` 区分 `outer_rsi_agent` 与 `target_agent`。前者由平台安装为 DSH/Codex/Claude Code 的 `AGENTS.md + skills/*.md` profile；后者由任务评测器消费，`runtime` 是评测器能力 ID，不是新的 RSI subject |
| `harness` | Agent 的行为制品 | `initial.harness.scope` 区分 `outer_rsi_agent` 与 `target_agent`。前者由平台安装为 DSH/Codex/Claude Code 的 `AGENTS.md + skills/*.md` profile；后者由任务评测器消费，`runtime` 只是评测器能力 ID（例如 `openclaw`、`codex`、`claude-code`），不是新的 RSI subject |

```json
"self_iteration": {
  "subject": "harness",
  "initial": {"driver": {"base_url": "http://203.0.113.10:3888/v1", "model": "glm-5.3-flash"},
              "harness": "../self_iteration/gpqa_harness_gen0"},
  "parent": null,
  "promotion": {"mode": "after_final", "reference": "generation_harness", "metric": "accuracy", "min_delta": 0.0},
  "generations": 3,
  "on_not_promoted": "stop"
}
```

* `initial`：第 0 代的 Driver 和可选 harness。Driver 二选一：`model`（路径 + 目录摘要，
  由托管 Driver 服务加载，`driver_weights` 必须用它）或 `driver`（外部 OpenAI 兼容端点的
  `base_url` + `model`，不用 `driver_service`）。`{self_model}`、`{self_model_sha256}`、
  `{self_driver_base_url}`、`{self_driver_model}`、`{self_harness}`、
  `{self_harness_scope}`、`{self_harness_runtime}` 在 run config 其它段
  （含 `agent.driver`）中展开为本代输入；Agent 的 Driver 必须就是本代 Driver。
  旧式字符串 `harness: "..."` 是 `outer_rsi_agent` / `dsh` 的简写。目标 Agent 的
  harness 必须显式写成 `{"path": "...", "scope": "target_agent", "runtime": "<evaluator runtime>"}`。
  平台记录并校验该制品的代际摘要，但其布局、镜像、挂载和启动命令由选定 benchmark 的 evaluator
  负责验证；例如 OSWorld 的 target runtime 是 `osworld`。
  旧式字符串 `harness: "..."` 是 `outer_rsi_agent` / `dsh` 的简写。目标 Agent 的 harness
  必须显式写成 `{"path": "...", "scope": "target_agent", "runtime": "<evaluator runtime>"}`。
  平台不枚举或解释 target runtime 的布局；所选 task evaluator 必须验证它的制品格式、镜像、挂载
  与启动命令，且应把 `{self_harness_runtime}` 绑定为自己的 `target_runtime` 配置。
* `generations`：一次运行内自动迭代的代数上限（默认 1）。大于 1 时控制器在
  `<run_dir>/generations/gen<k>` 依次运行各代，每代是完整的 Agent 会话（各自的 final 评测与
  晋升）；第 k+1 代以第 k 代为 `parent` 重新载入同一份配置，因此托管 Driver 部署的就是晋升的
  checkpoint（上一代的部署租约随上一代结束释放），或沿用晋升的 harness。只有
  `outer_rsi_agent` harness 会写入新 Agent 的 profile；`target_agent` harness 交给任务评测器。
  `outer_rsi_agent` harness 写入新 Agent 的 profile；`target_agent` harness 由任务评测器消费。
  默认某代未晋升或达到上限即停止，`<run_dir>/control/self_iteration/chain.json` 记录各代结果与
  停止原因。需要晋升策略（`never` 不能多代）；多代运行不支持 `--resume`。
* `on_not_promoted`：某代未晋升时链怎么走。`stop`（默认）就此停止（`stop: not_promoted`）；
  `continue_from_incumbent` 继续，下一代从现任（incumbent：最后一个晋升的代，尚无晋升时为链的
  起点代）重新开始，绝不从被拒的候选开始，直到 `generations` 用完（`stop: max_generations`）。
  只能配 `after_final` 晋升且 `generations` > 1（`always` 或单代时拒绝）。此时
  `generations/gen<k>` 是预算里的槽位，代序号（`lineage.json` 的 `generation.index` 与
  `depth`）只在晋升时前进：重试与被替代的那一槽有相同的序号和父代，晋升参照仍是现任
  （final 的 `validation` 目标），report targets 仍不参与决定。`chain.json` 每槽记录
  `parent`、`generation_index`、`promoted`、`gain`，被拒且链继续的槽记录
  `continued_from_incumbent`；顶层 `incumbent` 是当前最好的已晋升代。晋升产物原地复用，不复制。
* `parent`：上一代 run 目录。其 `control/self_iteration/promotion.json` 决定本代：
  已晋升则用晋升产物（代数 +1），否则沿用上一代（`origin: inherited`）。
  晋升产物按记录的摘要复核，被改动即拒绝启动。多代运行内部自动设置；要从一次已结束运行
  的某一代接着跑，启动器用 `--parent-run <run_id>[/generations/gen<k>]`。
* `promotion.mode`：`never` 只记录；`after_final` 在固定 final 评测后比较
  `selected` 与 `reference` 的 `metric`，增益大于 `min_delta` 时把选中候选固定到
  `<run_dir>/self_iteration/generation/<model|harness>`；`always` 只要有已完成并选中的
  候选就晋升（用于验证代际链路），配置了 `reference`/`metric` 时仍记录增益。
* `promotion.direction`：`maximize`（默认）或 `minimize`。记录的 `gain` 总是"更好为正"，
  所以越小越好的指标（如色差）也用 `min_delta` 表达门槛。
* `promotion.constraints`：声明的选择约束，`[{"metric", "direction", "max_worse"}]`。
  选中候选在每个约束指标上不得比 `reference` 差超过 `max_worse`（默认 0），否则不晋升，
  无论主指标增益多大；`promotion.json` 逐条记录取值与是否满足。例：安全任务以
  `safe_pass_count` 为主指标，约束 `violation_count` 不得增加。final 未测到约束指标时报错，
  不当作满足。
* `final.repeats`：最终协议把每个标签测 **k** 次（默认 1，与过去完全一致）。
  每一次都是独立的密封测量：自己的 receipt 目录（第 1 次仍是 `<标签>`，第 i 次是
  `<标签>.repeat-<i>`）、自己的 attempt id，彼此不覆盖、不互相"采用"。
  判决读到的仍是每个指标一个标量——**k 次的均值**；每一次的取值和离散度另外记在
  `task_finalization.metric_repeats` 与 `metric_spread`（`mean`/`min`/`max`/`range`/`n`），
  供报告写成"均值 ± 范围"。重复**只在最终协议**，门控不变。
  一次测量分不出 harness 差异和评测噪声，这是重复的全部理由，所以离散度在均值旁边、
  不在均值里面。k 次里缺一次就不是声明的协议：那一轮记 `ok: false`，已完成的测量照旧保留。
  同一候选在**同一重复序号**下被两个标签命名时，仍然只测一次（`same_candidate_as`）；
  序号不同则是不同的测量，反作弊也按"标签 + 序号"判重复提交。
* `promotion.require` 与 `final.repeats` 的相互作用：**下限按每一次重复分别检查**。
  下限问的不是平均意义上测够了没有，而是这一次测够了没有——`(1.0 + 1.0 + 0.5) / 3 = 0.83`
  的均值能过 0.75，但那个 0.5 的重复确实没测够。所以任一臂的**任一次**重复低于下限，
  这个标签就判为**无效**（不晋升），而不是判为"更差"；`reason` 里会写明是第几次重复，
  `promotion.json` 的 `require` 记 `checked_repeats`。
* `promotion.require`：这一轮**够不够资格比**的绝对下限，`[{"metric", "min"}]`。
  约束问的是"候选比参考差多少"，下限问的是"这一轮测到的东西够不够拿来比"：
  `selected` 与 `reference` **两臂**都必须达到每个下限，任一臂不足即不晋升，
  `reason` 用 `arm below required floor: <臂> <指标> <取值> below <下限>`，
  与 `did not exceed` 区分开——没测够的一轮不是"更差的候选"，不能当作一次失败的比较来读。
  `promotion.json` 的 `require` 逐条记录两臂取值与是否满足。例：CUA 评测要求
  `scored_task_rate >= 0.75`，否则半数题没拿到分数的一轮会把它的均值当成能力读。
  声明了 `require` 就必须同时声明 `reference`（下限要读两臂）；final 未测到该指标时报错。
  不声明 `require` 时行为与过去完全一致。

运行时记录：`control/self_iteration/lineage.json`（本代、父代、深度）、
`promotion.json`（决定与理由）；轨迹日志含 `self_iteration_generation`、
`self_iteration_driver_attached`、`self_iteration_promotion`。托管 Driver 必须实际
加载本代模型（`served_model().weight_dir` 校验），并在 GenerationRegistry 中标记
served / harness attached。

harness 评测会话的 Driver：托管模型时用插件选项 `service`；外部端点时在插件选项中给出
`driver` 与 `driver_transport`（`budgeted_proxy`）。每次评测在 Host 上开一个计量预算的
proxy，会话只拿到随评测关闭失效的 proxy 凭据（经文件传入，不进 argv），上游 key 不离开 Host。

示例：`examples/run_configs/self_weights_gpqa.json`（研究版）、
`self_weights_gpqa_chain.json`（链路验证：预置一轮数据、`always` 晋升）、
`self_harness_gpqa.json`（外部 Driver），以及 OSWorld 的
`self_osworld_harness_smoke.json`（内层 target-Agent harness）和
`self_outer_osworld_harness_smoke.json`（外层 DSH harness），说明见
`examples/self_iteration/README.md`。

### Target harness 的固定边界

一次 benchmark run 固定一个 target harness condition：同一组任务、同一 VM/容器镜像、模型协议、
预算与评分规则下，评估一个 runtime 的行为制品。若在一次 run 内允许候选切换 runtime，比较对象就
变成“target-Agent 架构搜索”，必须把每种 runtime 的完整环境一并冻结，不能当作普通 harness 的分数
增量。OSWorld 包当前固定 `target_agent/osworld`；其内层 RSI 改目标 Agent 的视觉策略，外层 RSI 则
改 DSH 如何指导一个新鲜的下游 builder 产出该视觉策略。两者都是 harness RSI，而不是独立的
workspace RSI subject。
`self_harness_gpqa.json`（外部 Driver）和
`self_openclaw_wildclawbench_smoke.json`（OpenClaw target-Agent harness），说明见
`examples/self_iteration/README.md`。

### Target harness 的可切换边界

一次 WildClawBench 运行固定一个 **target harness condition**：相同任务、相同评分协议下，
由对应的镜像和适配器启动 OpenClaw、Codex CLI、Claude Code 或 Hermes Agent。这样比较的是同一
任务套件上的不同 Agent scaffolding；若让候选在一次 run 内随意更换 runtime，则它是“target-Agent
架构搜索”，需要把每个 runtime 的镜像、模型协议、预算和评分条件一并冻结，不能把结果当成同一
harness workspace 的简单增量比较。

当前仓库中的 `wildclawbench_openclaw` 包只实现并验证了 OpenClaw 适配器；它明确拒绝
`target_runtime != openclaw`。上游 WildClawBench 另有 Codex CLI、Claude Code、Hermes Agent
镜像；接入它们应新增各自的 task-evaluator adapter（或同一通用 adapter 的 runtime 分支），而不应
把 OpenClaw workspace 伪装成其他 runtime。平台层会保留其 runtime 身份和代际摘要，但不会把
OpenClaw 设成独立的 RSI 维度。

### 同会话的 harness 面拾取

`CliHarnessGlue.run_turn` 每轮从磁盘重新列出 `harness/<id>/`；Agent 在会话中对该树的
修改在下一轮可见，无需重启适配器。引擎二进制缺失时 turn 直接报
`<engine> engine is not installed`，不再有 surface-only 诊断回复。单元测试使用
`tests/harness_double.py` 的测试替身，它不属于产品。

### 默认执行 = harness 会话

`build_executor` / `KernelCycleImprover` 默认使用 `HarnessExecutor`，且必须指定 harness
（参数或 `RSI_HARNESS`）。`RSI_AGENT_GATE` 注入 harness 会话，由 Agent 自己执行
`multivac-rsi lease|wait|connect|release`；平台 skill 种入 dsh / codex / opencode / pi 的
surface。`ConnectCliExecutor` 仅在 `RSI_EXECUTE_MODE=connect-cli` 时使用。见
`docs/RSI_CORE.md` §Execute 与 `docs/AGENT_CLI.md`。
