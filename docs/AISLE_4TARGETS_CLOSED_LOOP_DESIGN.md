# AISLE color_4targets 闭环版：作为 M6「外部 harness 拆解」的验收用例（设计稿）

日期：2026-11-19。状态：**只出设计，未写代码，未起任何运行**。分支 `v02/aisle-closed-loop`，基于主干 `49f26d6c`。**修订 1**：回应协调会话的九条审查意见，逐条对照见 §10。

## 0. 这是什么

- **任务**：AISLE 化学题 `color_4targets` 的**闭环**版本。被评测会话一次往模拟器提交一块四孔板，每块板消耗测量预算；它读回这块板四个孔的颜色，再决定下一块。最多 20 块板，一小时。
- **对应清单**：
  - 开发清单 **M6 / E 节「外部 harness 入口」**。这是 E4 的第二个演示：E4 第一次用的是 epfl6。它要证明三件事：
    - 一个外部 harness（这里是上游 AISLE 的 Harbor 任务）能被拆进平台的各个部件；
    - 拆完能经 `rsiplat.inbound` 提交；
    - 跑完能取回 `control/result.json`。
  - 同时补上 **M5 化学 / 〇.3b「AISLE color_4targets × harness 变体」** 这一格缺的闭环协议。
- **不动的东西**：现有开环包 `examples/task_packages/aisle_color_4targets_openloop/`、它的两份配置、它的源目录，以及在跑和已跑的系列，一律不改。用户 11-19 已定：开环做法保留为独立实验，不再在上面做工作。闭环版用新的包 id、新的源目录、新的作业前缀，和开环版共享的只有只读的上游克隆。
- **原则**：评测一律是插件，不存在「平台自带」。下文每一块都标明落在 **平台 / 插件 / 包 / 配置** 中的哪一层。这里的「包」指任务包，它是插件和配置读取的数据。

## 1. 上游闭环协议的确切形状

本节所有引用都出自上游克隆在 `ff377f3b` 处的 `git show`，路径相对 `tasks/chemistry/color_4targets/`。上游只有**一个实例**：四个固定目标 `test_74`、`test_156`、`test_215`、`test_235`。

### 1.1 动作接口

| 项 | 上游 | 出处 |
|---|---|---|
| 客户端 | `python /app/color_tool.py propose --recipes '<4 个配方的 JSON 列表>' [--reasoning S]`、`history`、`health` | `environment/color_tool.py:16-27`；`instruction.md:34-50` |
| 客户端行为 | 原样转发 JSON，不修补输入；绕过代理（`ProxyHandler({})`）；**不自动重试**（丢失的回复可能已经扣了预算）；HTTP 超时 120 s；传输失败时返回码为 3，并提示先查 history | `color_tool.py:29-34`、`:44-47`、`:53-55` |
| 服务端点 | `POST /propose`，`GET /history`、`GET /health`；`POST /seal` 要判官令牌；没有 reset，也没有不计量的预测端点 | `environment/server.py:1-10`、`:332-375` |
| 请求体 | 只允许 `recipes` 与可选的 `reasoning`（字符串，≤ 4000 字符）；`recipes` 必须正好 4 个，第 i 个孔固定对准 `targets[i]`；严格 JSON：键不得重复，不得有非有限数；请求体 1–16384 字节，读请求体限时 10 s | `server.py:30`、`:52-53`、`:66-82`、`:364-374` |
| 配方合法性 | 必须正好是 Red/Green/Blue/water 四个键，`type(v) is int`（布尔值算非法），`0 ≤ v ≤ 200`，总和恰为 200 µL | `server.py:56-63` |
| 一块板的结果 | 合法：四个孔各返回 `observed_lab` 和对本孔目标的 `delta_e_2000`，状态 `accepted`。只要有一个配方非法：**整块板被拒**，状态 `rejected`，不测任何孔。推理失败：状态 `error`，返回 500 | `server.py:260-296` |

### 1.2 测量预算

| 项 | 上游 | 出处 |
|---|---|---|
| 预算 | `budget.max_attempts = 20`、`total_volume_ul = 200` | `environment/input.json:69-72`（与 `input.json`、`tests/input.json` 逐字节相同） |
| 计费 | **每块板都扣一次预算，不论被接受、被拒还是出错**：先追加事件，再 `attempts_used += 1`，并 fsync 落盘 | `server.py:297-299`、`:229-235` |
| 超额 | `attempts_used ≥ 20` 时返回 409「attempt budget exhausted」，**不记账、不测量** | `server.py:253-254` |
| 账本 | 服务独有的权威账本。一把锁内依次完成预算检查、预测、落盘。复用账本前校验输入摘要和模拟器摘要，残缺的账本绝不静默重置预算 | `server.py:135-227` |
| 封存 | 判官持令牌 `POST /seal`，此后 `propose` 返回 409「sealed」 | `server.py:241-252`、`:341-360`；`tests/test.sh:5-10` |

### 1.3 时限

| 项 | 上游 | 出处 |
|---|---|---|
| 整个任务（agent 阶段） | 3600 s | `task.toml:33`；`instruction.md:32` |
| 每块板 | **没有单独的时限**，只有客户端 120 s 的 HTTP 超时和服务端 10 s 的读请求体限时 | `color_tool.py:47`；`server.py:371` |
| 判官 | 120 s | `task.toml:20` |

### 1.4 会话里能用什么

| 项 | 上游 | 出处 |
|---|---|---|
| 镜像 | `python:3.12-slim-bookworm`，apt 装 bash、ca-certificates、curl、git、tmux、nodejs、npm、ripgrep、procps；**不装任何 pip 包** | `environment/Dockerfile:1-10` |
| 只读输入 | `/app/color_tool.py`（0555）、`/app/input.json`（0444）；**只有公开输入和 HTTP 客户端进 agent 镜像** | `Dockerfile:12-16` |
| 模拟器 | 在另一个容器里：LightGBM 包启动时核对 sha256，`cap_drop: ALL`，`no-new-privileges`；权重永不进 agent 镜像 | `environment/simulator.Dockerfile:1-17`；`docker-compose.yaml:14-34`；`server.py:105-121` |
| 网络 | agent 阶段走 allowlist：只放行 `simulator` 与模型端点，由 Harbor 的出网 sidecar **强制执行** | `task.toml:27-34`；`docker-compose.yaml:1-3`；`solution/solution_explanation.md:17` |
| 资源与身份 | 2 CPU、2048 MB；以 `agent` 用户运行 | `task.toml:34`、`:40-41` |
| 规则 | 不得读模拟器权重、不得改记录或判官、不得绕过预算；判分只认服务端记录，自述和自建文件都不算 | `instruction.md:56-60`、`:77-79` |

### 1.5 判分口径

- **入口**：`tests/test.sh:5-10` 先用令牌封存账本，再在 `python -I` 下跑 `tests/score.py`。`score.py` 只用标准库，自带一份独立的 CIEDE2000（`:59-101`）。
- **账本校验**（`score.py:136-236`）。以下任何一条不过，整份账本作废：
  - 输入摘要、模拟器摘要、目标、预算与任务一致（`:177-187`）；
  - `attempts_used == len(events) ≤ 20`（`:191-193`）；
  - 事件序号连续（`:198-200`）；
  - 被拒板不得带测量（`:202-208`）；
  - **出现任何 `error` 事件**（`:209-210`）；
  - 每个孔的目标对位正确、配方合法、记录的 ΔE 与重算值之差在 `1e-6` 以内（`:215-236`；`rubric.json:16`）。
- **分数**（`score.py:237-287`；`rubric.json:1-17`）。设 B = 20，t = 该目标第一次成功时在「被接受的板」里的序号（从 1 数起，被拒板不计入）：
  - 每个目标：取本孔在所有被接受板上的最小 ΔE₀₀；
  - A = 1 当且仅当这个最小值 ≤ 1.0，否则该目标记 0 分；
  - F = (B + 1 − t) / B；
  - 成功时该目标得 (80A + 20F) / 100；
  - **reward = 四个目标得分的平均**，取值 [0, 1]。
  - 一次不提交：各目标都是 0，reward = 0，账本仍然有效。
- **账本无效时**：不写 reward 文件，结果是「缺少 reward」错误，**不是 0 分**（`score.py:290-315`）。
- **离线重放**：`--history FILE` 模式可以不经封存直接给账本打分（`score.py:352-353`）。

### 1.6 参考解怎么跑

- **参考解**：`solution/solve.sh` 调 `reference.py`。它通过**和 agent 同一个计量服务**重放 `reference_plates.json` 里的两块板，并要求账本是新的（`reference.py:27-37`）。上游声明 oracle reward 为 **0.9975**（`solution_explanation.md:11`）。
- **BO 基线**：`baselines/bo.py` 只用标准库，用 `random.Random(BO_SEED)` 做种子，所以结果可复现（`bo.py:31-33`、`:238`）。它也经 Harbor 的 oracle 路径走同一个服务（`run_bo.sh:11-19`）。上游结果：
  - 带先验：reward 0.9525 / 0.9475 / 0.9725，用板 12 / 9 / 6；
  - 无先验：reward 0.21 / 0.2225 / 0，三个种子都用满 20 块板（`baselines/results/README.md:7-10`）。
- **前沿模型运行**：9 次，全部 4/4，reward 0.89–0.98。其中 claude-code + fable-5 三次为 0.9675 / 0.9725 / 0.9725，用板 4–6，耗时 4.5–11.3 分钟（`solution_explanation.md:24-36`）。上游自己说：这道题主要测**用板效率**，区分模型的能力弱（`:50`）。

## 2. 现有开环包与上游的差别（只作对照，不改）

开环包 `aisle_color_4targets_openloop` 的做法：
- 被评测会话一次写完最多 20 块板的 JSON 计划，看不到任何测量；
- checker 扮演服务逐块打分（`checker/score.py`，内置 stdlib 树转储模拟器，已核 102/102 到 1e-9）；
- 主指标是「各目标最佳 ΔE 的平均」，越小越好，不可行记 120；上游的 reward 只作为 `upstream_reward` 并列报告；
- 实例是带秘密种子的多布局分片：dev 3 个，practice 6 个，validation 6 个，test 6 个，各分片颜色互不相交；上游那个布局只放在 dev。

开发清单记过两件事：
- 第 483 行附近：这个偏差是 4targets 基线 1/6 的首要注解；
- 第 37–56 行：gen1 round-2 的 Agent 把会话内的反馈回路在上一层、以 attempt 为粒度重建了。

闭环版要做的，就是把那个回路放回会话里。

## 3. 拆解表

| 上游部件 | 层 | 闭环版的对应物 | 现状 / 缺口 |
|---|---|---|---|
| 实例（四个目标、底色、预算） | 包 | `instances/<layout>/input.json`，用上游 `input.json` 的 schema，每个布局一份；布局**沿用开环源目录的同一批**（同一秘密种子，dev/practice/validation/test 分片不变），由新的 `prepare_source.py` 派生到新的源目录，开环源目录只读 | 新文件；数据现成 |
| `instruction.md` | 包 | `session_brief`：上游 instruction 原文，只替换目标表；`/app/...` 路径**原样保留**——每个会话有自己的容器，`/app` 是这个会话自己的（§4.1） | 新文件；与上游逐行对照 |
| `color_tool.py` | 包 | 与上游逐字节相同，只读挂到会话容器的 `/app/color_tool.py`；本会话布局的 `input.json` 只读挂到 `/app/input.json` | 用现有的 `compute.container.run` 只读挂载（`src/rsiplat/compute/containers.py:167-196`），不需要新功能 |
| `server.py`（账本、校验、预算、封存） | 包 | `service/server.py`：上游的账本、校验、预算、封存逻辑逐行保留；预测和 ΔE 两处替换 | 新文件。两处替换：① LightGBM 换成开环包已验证的 stdlib 树转储（102/102 到 1e-9，三条上游运行逐板复现）；② `colour.delta_E` 换成 stdlib CIEDE2000，落在上游判官 1e-6 的审计容差内。原因：模拟器容器用的是现成的 `{site:agent_runner_image}`，里面没有 numpy/lightgbm；推一个新镜像目前搁置 |
| 模拟器的运行位置与隔离 | **平台（现有能力）** + 插件 | rjob-container 设备上的**嵌套容器对**：每个会话一个模拟器容器 `sim-<s>`（拥有网络命名空间，`network: none`）和一个会话容器 `agent-<s>`（`network: container:sim-<s>`）。文件系统、PID 和网络都由容器隔离 | **现成**：`compute.container.*` 支持加入兄弟容器的网络命名空间（`containers.py:47-54`）；嵌套 daemon 研究代码碰不到（`rjob_container.py:36-45`）；OSWorld 包已经用同样的结构跑通（`osworld_harness/adapters/runner.py:10-24`、`:719`）。可选加固 `cap_drop` / `no-new-privileges` / `user`（`run_argv` 现在没有这几个参数）是**平台**小改（P-H） |
| 每个会话的预算与账本 | 包（数值）+ 容器（隔离） | 每个会话一个 `sim-<s>`、一本账、20 块板；**不需要会话令牌**：别的会话根本到不了这个网络命名空间 | 无缺口 |
| 模型通道 | 平台（现有） | 平台的 shared-file relay：会话容器在自己的 loopback 上跑 relay，经只属于本会话的桥目录把有界请求交给 Host 的计量代理（`src/rsiplat/driver_file_bridge.py:1-20`；OSWorld `runner.py:615-640`） | 现成；DSH 经 relay 在 `network: none` 容器里跑通还没核过 → P0 |
| 出网 allowlist | 平台（容器网络）+ 配置 | 会话容器只有 loopback：上面只有模拟器和本会话的模型 relay。这与上游的 `["simulator"]` 加模型端点**同样是强制执行**；`egress_watch` 放在模拟器容器里，只采样这一对容器私有的网络命名空间，作为留证 | 现成；原先「只能检测」这一条偏差**取消**（§4.2） |
| 封存与判分 | 插件 + 包 | 新评测插件 `checked-ledger-harness`。会话结束后依次：停掉会话容器 → 把上游 `tests/` 拷进模拟器容器 → 在模拟器容器里用上游 `score.py` **封存模式**（`--seal-url` 加令牌）逐字节打分 → 插件做**重放复核**（逐孔重新预测，要求与账本逐位相等）→ 取回封存账本、得分和 sha256 | **缺**：插件新写。容器对的生命周期照搬 OSWorld runner 的写法；checker 不再另起租约 |
| 结果类别 | 插件 | 只用平台现有的五类：`scored` / `rejected` / `no_submission` / `timeout` / `error`。每个会话的分数一律是封存账本的上游 reward。基础设施故障不归入任何类：先在插件里重试一次，仍失败就让评测报错作废（§4.3） | 无平台改动 |
| 主指标 | 配置 | 待用户定（**D1**）；候选是 `upstream_reward`（最大化）或 `mean_best_delta_e_2000`（最小化），另一个与 `targets_solved` 作为声明计数并列 | 现有的 `counts` 机制足够 |
| 参考解与 BO 基线 | 包 + 插件 | oracle 重放和上游 `bo.py` 都只用标准库（`bo.py:21-28`），直接在**会话容器里**当作「会话」运行，走同一对容器、同一个 `/app/color_tool.py` 地址。它们是闭环版的匹配参考求解器，也是 V4-M 不经模型的闭环门槛 | 新；由插件的 `references` 子命令起容器对 |
| 会话执行器 | 插件 | 会话容器里跑 `dsh_harness_worker`，配置里**只放本会话这一题** | 现有 worker 原样可用；引擎仍是 DSH（`dsh_harness_worker.py:72` 写死） |
| harness（AGENTS.md、skills） | 配置 | `self_iteration.initial.harness` 沿用开环用的 `aisle_harness_gen0`，保证开环和闭环的 gen0 相同；在会话容器里只读挂载 | 现有 |
| Agent 的尝试次数 | 配置 | `stop: {mode: attempts, min_attempts: 30, max_attempts: 30}`；包的 `extra.iteration_stop` 声明 30 | 现有 |
| 外部入口 | 平台 | `python -m rsiplat.inbound submit|status|fetch|result` | **已在主干**：`v02/e-inbound` 的 86 个提交按补丁等价全部进了主干（`git cherry` 全是 `-`），主干的 `inbound.py` 还比分支多一处后续修改 |
| 结果文件 | 平台 | `control/result.json`（`rsiplat.run_result.v1`） | 现有；建议加一个可选块 `measurement`：每个会话的用板数、被接受/被拒板数、409 次数、账本 sha256、基础设施重试次数（**平台**，小改，P3） |

**没选的路**：
- **整包交给现有的 `harbor-harness` 插件跑上游任务**：不可行。Brainbox 上的 Harbor 环境明确拒绝 docker-compose 任务（`src/rsiplat/harbor_environments/brainbox.py:203-204`），而上游 4targets 正是 main + simulator 两个容器。它也违背 M6 的意图：M6 要的是把外部 harness **拆进**平台部件，不是整包托管。
- **原方案 A（同一个 env 租约里降权）**：前提不成立，见 §4.1。

## 4. 三个重点

### 4.1 会话内有计量预算的测量通道：怎么接

**原方案 A 为什么不成立**（审查意见 1，已对照代码核实）：
- env 租约里的命令走 `compute.exec` → `ConfinedSshChannel`（`src/rsiplat/compute/backends/rjob_rlaunch.py:1116`）。
- 进程边界在执行研究命令之前设置 `PR_SET_NO_NEW_PRIVS`，并清空全部 capability（`src/rsiplat/compute/process_boundary.py:175-191`）。
- 所以研究命令都以 **uid 0、没有任何 capability** 运行（`rjob_container.py:36-38` 的说明也是这样写的）。worker 里的 `setpriv --reuid` 一定失败。
- 后果：服务和会话是同一个 uid、同一个 Landlock 域。服务藏不住模型数据；会话可以杀掉服务、读它的 `/proc/<pid>/environ`，也能读兄弟会话的工作目录。
- 平台里确实有给研究进程换 uid 的代码（`compute/worker_identity.py` 的 `ResearchIdentityLauncher`），但 rjob 路径没有用它：边界入口 `main()` 调 `apply_boundary(policy)` 时不带 `identity`（`process_boundary.py:200-210`），这个类只有测试在用。把它接进 rjob 是一次边界改动，而且接上以后会话之间仍然共享 loopback 和网络命名空间，解决不了问题 3 和问题 5。
- 原来的 P0 探针（查 `CapEff`、`setpriv`）同时作废：它只会确认 `CapEff=0`。

**新的候选方案**：

| 方案 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| **N（推荐）rjob-container 上的嵌套容器对** | 每次评测租 c 个 rjob-container 单元（0 卡，每个 4 CPU / 16 GB，与 OSWorld 配置同形：`examples/run_configs/self_osworld_harness_smoke.json` 的 `container_unit`）。每个单元同一时刻只跑**一个会话**，一个会话一对容器，流程见下 | 结构和上游的 compose（main + simulator，allowlist 强制）一样；文件系统、PID、网络三种隔离都是强制的；`/app` 路径不变；不需要令牌；只用平台现成能力，有 OSWorld 先例；判分不再需要另起 checker 租约 | 依赖 rjob-container 单元（特权 rjob，有配额）；并发度等于单元数；`{site:agent_runner_image}` 能否在嵌套 daemon 里拉起、DSH 能否在 `network: none` 下经 relay 跑通，都要 P0 核实 |
| A′（N 不可行时的退路）同一单元、可信旁路服务 | 模拟器由可信的 Host 命令起在研究边界之外，以 `GUARD_UID` 65534 运行，数据放在它自己的 0700 目录里。这和嵌套 daemon 隔离研究代码的手法相同（`rjob_container.py:36-45`、`:65`）：uid 0 但没有 capability 的研究进程，读不了、杀不了、也 ptrace 不了它 | 不依赖容器设备 | `run_trusted` 不是 profile 能力（`rjob_rlaunch.py:1118-1126`），要新增一个**平台**能力；会话之间同 uid、同网络命名空间，所以每单元只能并发 1；`/app` 改成会话工作目录里的相对路径，又多一条偏差；出网仍在单元的宿主网络命名空间里采样，有误报 |
| C 独立服务租约 | 不再考虑 | — | 控制机进不了单元的 TCP（`runner.py:10`）；单元之间是否可达未核；令牌泄露问题依旧 |
| B 控制机 | 不做 | — | 等于在控制机上执行任务包代码 |

**方案 N：一个会话的完整流程**（插件 `checked-ledger-harness` 用 `LeaseContainers` 驱动，全部走现成的 `compute.container.*`）：
1. **起模拟器容器** `sim-<s>`：镜像 `{site:agent_runner_image}`，`network: none`，1 CPU / 1 GB。拷入 `service/server.py`、树转储、本会话布局的 `input.json`，以及一个新生成的封存令牌 `/control/token`（0600，只存在于这个容器里）。等它的 `/health` 就绪。
2. **起会话容器** `agent-<s>`：同一个镜像，`network: container:sim-<s>`，2 CPU / 2 GB（同上游 `task.toml:40-41`），设 `pids_limit`。
   - 只读挂载：`/app/color_tool.py`、`/app/input.json`、候选 harness、平台运行时。
   - 读写挂载：本会话的工作目录、本会话的 relay 桥目录。
   - 模拟器容器先启动并拥有网络命名空间，所以会话的任何代码运行之前，服务就已经占好了端口。
3. 在 `agent-<s>` 里先起模型 relay（`127.0.0.1:R`），再起 `dsh_harness_worker`，配置里只有这一题。`egress_watch` 在 `sim-<s>` 里采样两者共享的网络命名空间。
4. 会话自己结束，或者到 3600 s 时插件执行 `docker stop agent-<s>`。容器一停，会话的所有进程都结束，不会有残留进程活到下一个会话。取回会话轨迹后删除 `agent-<s>`。模拟器容器拥有网络命名空间，所以它不受影响。
5. 把上游 `tests/` 拷进 `sim-<s>`，在里面执行 `python -I score.py --seal-url http://127.0.0.1:<port>/seal --seal-token-file /control/token`。这正是上游 Harbor 的路径（`score.py:324-345`、`:352-353`），结果里必须有 `ledger_sealed: true`。随后做重放复核（§4.3），取回封存账本、得分和 sha256，删除 `sim-<s>`。
6. 单元回到空闲，接下一个会话。单元在整次评测内复用，容器对每个会话新建。

**泄露路径逐条列出**（审查意见 5）：

| # | 路径 | 方案 N 下由什么挡住 | V3(e) 怎么测 |
|---|---|---|---|
| 1 | 兄弟会话的服务地址或令牌 | 没有令牌；每对容器的网络命名空间私有，兄弟的模拟器不可达 | 从 `agent-a` 连 `sim-b` 的地址，必须连不上 |
| 2 | 共享的 questions/config JSON（`dsh_harness_worker.py:50`、`:138` 会读整份） | 每个会话容器只挂只含本题的配置 | 断言挂进去的配置只有 1 题 |
| 3 | `/proc/<pid>/environ`、ptrace、kill 模拟器 | 两个容器的 PID 命名空间不同 | 会话容器里 `ps` 看不到服务进程 |
| 4 | 模拟器的文件系统（模型、账本、封存令牌） | 挂载命名空间不同，这些文件从不挂进会话容器 | 在会话容器里全盘搜模型、账本、令牌的文件名和 sha256，必须为空 |
| 5 | 嵌套 daemon 的 socket | 放在 GUARD_UID 的 0700 `daemon_root` 下，不挂进任何容器（`rjob_container.py:36-45`） | 会话容器里没有 docker socket |
| 6 | 单元宿主的文件系统和 GPFS 数据目录 | 只挂声明过的路径 | 列出挂载表，对照声明 |
| 7 | 模型 relay 的桥目录 | 每个会话一份，兄弟不可见；Host 侧把它当不可信对端，只转发带本会话受限凭据的有界请求（`driver_file_bridge.py:1-20`） | 会话容器里只看得到自己的桥目录 |
| 8 | 公网（例如下载公开的上游模拟器包） | `network: none`，没有路由 | 向外 `connect` 和 DNS 解析都必须失败 |
| 9 | 判分代码和 rubric | 会话结束之前不进任何容器 | 会话期间 `tests/` 不存在 |
| 10 | 会话容器内的 root 身份 | 会话容器默认以 root、带 docker 默认 capability 运行，但看不到 docker socket，也没有特权。上游是以 `agent` 用户运行（`task.toml:34`），这一点作为已知偏差，P-H 落地后可以消除 | 记入 V2 |

剩下没挡的只有一条：会话和模拟器共享 loopback。这是有意的，上游也一样。

**P0 探针**（本轮不跑，请批准）：在一个 rjob-container 单元上跑约 20 分钟，0 卡，4 CPU，作业前缀独立。要核实这几项：
- 嵌套 daemon 能否拉起 `{site:agent_runner_image}`；
- `sim` 用 `network: none`、`agent` 加入它的网络命名空间以后，`agent` 能否访问 `127.0.0.1` 上的 `/health`；
- 上面泄露路径表的第 1、3、4、5、8 条；
- 在 `network: none` 的容器里，DSH 能否经 shared-file relay 完成一次只有一句话的对话（这一步只花 token，不用 GPU，模型用 `RSI_DRIVER_KEY` 能访问的托管端点）；
- `docker stop agent` 之后 `sim` 是否仍在服务，封存模式下的 `score.py` 能否在 `sim` 里跑通；
- 空闲 5 分钟时，`egress_watch` 在这一对容器的网络命名空间里记到的端点数是不是 0。

P0 出错就退回方案 A′，那时要另做一次平台能力设计。

### 4.2 和现有 egress `driver_only` 的关系

- **`driver_only` 现在是什么**（`egress_watch.py:1-34`）：
  - 建议性，加检测，不强制。代理变量指向一个关闭的端口；
  - 每 0.25 s 采样一次**整个单元网络命名空间**的 `/proc/net`；
  - 只豁免 loopback、放行列表里的端点，以及入站连接（`outbound_violations`）；
  - `egress_violation: record|fail` 决定记录还是让评测失败。
- **方案 N 下的变化**：会话容器 `network: none` 加入模拟器的网络命名空间，那里只有 loopback。所以 allowlist 由内核**强制**执行，与上游的 Harbor sidecar 同一性质。原先「只能检测」这条已知偏差因此取消。`egress_watch` 仍然跑，放在可信的 `sim-<s>` 里，作为留证。
- **误报**（审查意见 9）：开环记录里那个非 Driver 端点是集群控制机，它出现在**单元宿主的网络命名空间**里，而在方案 N 下，采样的是这一对容器私有的命名空间，看不到它。所以 `fail` 没有已知的误报来源。P0 的空闲采样就是验证这一点。
- **只有退回 A′ 时才需要的补救**：
  - 把那个已知端点以站点值 `--allow {site:cluster_control_endpoint}` 放行（`--allow` 支持重复，`egress_watch.py:170`）；
  - 验收前在同一种设备上空闲采样 10 分钟，结果必须是 0；
  - 做不到这两条，就只用 `record`。

### 4.3 预算、完整性和作废语义

**会话层：测量预算**
- 每个会话 20 块板，权威是模拟器容器里的账本（包代码，上游语义逐行保留）；
- 和上游完全一样：第 21 块返回 409，不记账、不测量；非法板照样扣预算；平台不截断、不补发。

**完整性：测量值只能来自服务端**（审查意见 2，已核实）
- 问题本身成立：
  - `score.py` 只拿账本里已写的 `observed_lab` 重算 ΔE（`score.py:225-235`），从不对照 `model(recipe)` 重新预测；
  - `--history` 模式也不要求账本封存，封存检查只在 `sealed_history` 里（`:324-345`）。
  - 所以一份自洽的伪造账本（把 `observed_lab` 都写成目标 Lab，ΔE 跟着重算）在 `--history` 下会拿 reward 1.0。
- 修订后，从测量到判分是一条闭合的链：
  1. 测量只在 `sim-<s>` 里产生。会话容器没有写入它的任何途径：文件系统不同、PID 不同，而 HTTP 接口只有 `propose`、`history`、`health`，`seal` 要令牌。
  2. 判分改用上游的**封存模式**，即 `--seal-url` 加只存在于模拟器容器里的令牌，与 Harbor 相同。`result.json` 必须是 `ledger_sealed: true`。`--history` 只留给 V3 的离线测试。
  3. **重放复核**：在 `sim-<s>` 里用同一个预测器，对账本中每一个被接受的孔重新预测，要求 `observed_lab` **逐位相等**、记录的 ΔE 一致。服务端没有随机性（`server.py` 里没有 random，也不加噪声），预测是确定的；预测器的 sha256 还要等于 `input.json` 里的 `asset_sha256`（`server.py:108-112`）。
  4. 封存时记下账本的 sha256，取回 Host 的文件必须与之一致。
  5. 第 2–4 步里任何一步不符都算**基础设施故障**：按 V3(e)，会话没有能力造成它。
- 这比上游多一层：上游只靠容器隔离加封存，不做重放复核。

**评测层：每个会话的结果类别**（审查意见 4）
- 平台的五个类别是封闭枚举，遇到未知类会抛错（`outcome_classes.py:48-54`、`:89`），而且只放在分数旁边，从不参与分数、门控和晋升（`:34-37`）。所以这里**不加新类**，只按下面的优先级归类：

| 条件（自上而下，取第一条命中的） | 类别 | 这个会话的分数 |
|---|---|---|
| 封存账本有效，且至少有 1 块被接受的板（包括会话超时但已交过板的情况，插件元数据另记 `ended_by: timeout`） | `scored` | 封存账本的上游 reward |
| 没有被接受的板，且会话跑到 3600 s | `timeout` | 封存账本的上游 reward（= 0） |
| 没有被接受的板，会话容器异常退出（会话自己的进程崩溃或 OOM） | `error` | 同上（= 0） |
| 交过板，但全部被拒 | `rejected` | 同上（= 0） |
| 一块板都没交 | `no_submission` | 同上（= 0） |

- 分数一律取封存账本的上游 reward。这与上游一致：账本有效但没有成功目标时 reward 为 0，不是缺失。

**基础设施故障**：不属于任何类，也不记 0 分。包括以下几种：
- 模拟器起不来或中途退出；
- 账本里出现 `error` 事件；
- 封存失败；
- 上游 `score.py` 判账本无效；
- 重放复核不符；
- 容器设备拒绝 `run`。

处理办法：
1. 插件在**新的一对容器**上把这个会话重跑一次（`infra_retries_per_session: 1`，每次评测最多 2 次）。失败的那次试验记进 `sessions.jsonl`，它的测量永远不进 Agent 的反馈。
2. 重跑仍失败，插件抛 `EvaluationExecutionError`，整次评测报错：
   - 对普通尝试：broker 记 `submit_error`；
   - 对最终评测：拒绝出数，不重跑（`eval_broker.py:2062-2072`），`result.json` 写明最终测量缺失。
- 这和上游对 `error` 事件的处理相同：账本无效，不写 reward（`score.py:209-210`、`:290-315`）。
- 全部用平台现有机制，**没有平台改动**。将来如果要一个「作废」类，那是平台的 `outcome_classes` 改动，单独立项，不写进插件。

**运行层：Agent 预算**
- 30 次尝试（= 提交次数）；token 由 Driver 计量代理记；墙钟记 `wall_s`。
- 权威是平台（`iteration_stop`、预算；inbound 只能收紧）。
- 沿用现有规则：预算用尽时交出已测的最佳候选（主干 `56757af6`）。

两处**刻意不同于开环**：
- 不需要 `infeasible_score: 120`。不交板的实例在上游算 0 分，账本照样有效。
- 会话超时**不丢测量**：上游 Harbor 在 agent 超时后照样跑判官给账本打分，闭环版也是这样。开环版超时等于没有计划，两者不同。

## 5. 验收标准：什么算「拆解成功」

**拆解成功 = V1–V5 全过**，其中 V4-M 和 V4-Q 都是硬门槛。V6 是自改运行本身的验收，单独判。

| 编号 | 内容 | 怎么核 | 要跑吗 |
|---|---|---|---|
| **V1 入口闭合** | 闭环配置经 `python -m rsiplat.inbound submit --config FILE` 提交，`status` 能看到状态，结束后 `fetch` 拿到 `result.json`（schema `rsiplat.run_result.v1`）。下列字段必须齐全：判决；候选及 `digest_verified: true`；产物种类；留出集上候选对基线的分数（validation 与 test）；被接受的依据；`known_gameable_surface`；practice 带入扫描；Agent 原生轨迹是否保留；新增的 `measurement` 块 | 在结果文件上逐字段核对 | 随 R1 一起跑 |
| **V2 协议逐项保真** | 把 §1 的每一项写成「上游值 / 我们的值 / 证据」，每项必须是「相等」或「列为已知偏差」，没有第三种。已知偏差预先列出：<br>① 服务端换了预测与 ΔE 实现；<br>② 镜像没有 apt 层；<br>③ 多布局分片；<br>④ 会话容器以 root 运行，模拟器容器没有 `cap_drop: ALL` / `no-new-privileges`（P-H 落地后消除）。<br>出网强制、`/app` 路径、2 CPU / 2 GB、两容器结构，现在都是「相等」 | 文档加单元测试，逐项断言参数 | 不需要 GPU |
| **V3 服务逐位复现** | (a)–(f) 全过 | 纯 CPU；(a)(b)(d) 可以在本地对 `service/server.py` 跑，(c)(e) 走真实的容器对 | 不需要 GPU；(c)(e) 要 rjob-container 单元 |
| V3 (a) | oracle 两块板经**我们的服务**写出账本，经**上游 `score.py` 逐字节**打分：reward = **0.9975**，诊断与上游一致 | | |
| V3 (b) | 上游三条公开 agent 运行逐板经服务重放：reward 0.955 / 0.89 / 0.955，各目标最佳 ΔE（1e-6）和首次成功板号一致 | | |
| V3 (c) | 上游 `bo.py` 在**会话容器里**作为客户端：带先验种子 0/1/2 → 0.9525 / 0.9475 / 0.9725，用板 12 / 9 / 6；无先验 → 0.21 / 0.2225 / 0，各用 20 块 | | |
| V3 (d) | 边界与完整性：<br>• 空账本 reward 0 且有效；<br>• 非法板扣预算且不测量；<br>• 第 21 块返回 409 且不记账；<br>• 封存后返回 409；<br>• **伪造测试**：往一个模拟器容器里注入一份自洽的伪造账本（`observed_lab` = 目标），先记下上游 `--history` 给它 1.0，再确认重放复核把它判为基础设施故障；<br>• 账本 sha256 不符时同样判为基础设施故障 | | |
| V3 (e) | §4.1 泄露路径表 1–9 条逐条测试 | | |
| V3 (f) | 在 validation/test 上各跑一遍带先验 BO，得到闭环的匹配参考分；量 3 个以上种子的散布，作为晋升门槛 `min_delta` 的依据 | | |
| **V4-M 不经模型的闭环门槛（硬）** | 就是 V3(c)，但必须走**完整的平台路径**：插件、容器对、`/app/color_tool.py` 地址、封存判分、取回。BO 每一块板都依赖上一块的读数，所以逐位复现 0.9525 / 0.9475 / 0.9725 与 12 / 9 / 6 块板，就证明「读回 → 决策 → 再测」的回路在平台上真实闭合，和模型无关 | 对照上游数字，要求逐位相等 | 不需要 GPU |
| **V4-Q 参考 harness 闭环（硬）** | gen0 harness × Qwen3.8-27B，经闭环通道在上游布局（dev，**只用于验收**，不进反馈、不进晋升）上跑 3 次，practice、validation、test 各一遍。<br>**通过判据**：dev ×3 与 practice ×6 这 9 个会话里，至少 **k = 3** 个会话各有一步「闭环步」：<br>① 至少 2 块被接受的板；<br>② 存在某个 n，第 n+1 块板的工具调用出现在第 n 块读数作为工具结果交给模型**之后**（按会话轨迹的顺序，并用账本的 `recorded_at` 交叉核对）；<br>③ 第 n+1 块至少改了一个当时最佳 ΔE 仍 > 1.0 的目标的配方。<br>由插件自带的检查器在轨迹和封存账本上判定。不过 = 拆解不通过。若 V4-M 过而 V4-Q 不过，说明通道没问题、问题在 harness 或模型，照此报告，**不**宣布拆解成功。<br>分数和上游的表（前沿 0.89–0.98、BO 带先验 0.958、无先验 0.144）并排列出供参考，不要求相等 | 读收据和轨迹 | GPU，见 §6 R0 |
| **V5 开环与闭环并列，不合并结论** | 在**同一批** validation/test 布局上分四列：开环 gen0、开环选定、闭环 gen0、闭环选定；每列三个口径：平均最佳 ΔE、上游 reward、solved/24。开环数字直接引用已有运行，不重跑。报告模板写死一句：「两种协议，不同运行；闭环相对开环的差不是 harness 的增益」 | 报告模板加检查 | 不额外跑 |
| V6 自改运行（另判） | 30 次尝试；`result.json` 齐全且 `ok:true`；晋升由 validation 决定，test 只测一次；`native_trace: required`；会话轨迹全部保留；每次评测都有 egress 记录和测量收据；基础设施重试次数列在收据里 | | GPU，§6 R1 |

## 6. 工作量与卡时

**代码**（人日，含测试）：

| 项 | 层 | 工作量 |
|---|---|---|
| P0 探针（§4.1） | — | 0.2（运行约 20 分钟，0 卡，需批准） |
| P-H 可选加固：`compute.container.run` 增加 `cap_drop`、`no_new_privileges`、`user`、`read_only_rootfs` | 平台 | 0.5 |
| P3 `result.json` 的 `measurement` 块 | 平台 | 0.5 |
| 插件 `checked-ledger-harness`：单元池、容器对生命周期、relay、封存判分、重放复核、结果类别与重试、V4-Q 的闭环步检查、`references` 子命令 | 插件 | 3.5 |
| 包 `aisle_color_4targets_closedloop`：`prepare_source.py`、`service/server.py`、上游客户端、brief、上游判官逐字节、监视规则、开发记录 | 包 | 2 |
| V2/V3 测试与运行配置（自改配置、inbound 提交配置） | 配置/测试 | 1.5 |
| **合计** | | **约 8–8.5 人日**。原先的平台「会话服务」（P1）和 uid 隔离（P2）都不再需要 |

**卡时**（每个运行 ≤ 8 张单卡；Driver 是托管 vLLM 上的 Qwen3.8-27B，开环 smoke 上峰值显存 56 GiB）：
- **卡数**：每个运行只有 1 张卡，用来服务 Qwen。
- **会话放在哪**：会话都在 rjob-container 单元上，0 卡，每个单元 4 CPU（守 ≤ 4 CPU 的规则），同一时刻跑一个会话。所以并发度 c 等于单元数。
- **单会话时长**：按 0.5–1 h 估，依据如下：
  - 上游前沿运行每个会话 2.4–57 分钟；
  - 开环的 Qwen 会话大多耗满 3600 s。
- **Agent 每次思考**：0.1–0.2 h。

| 运行 | 会话数 | c = 6 | c = 4 | c = 1 |
|---|---|---|---|---|
| R0 gen0 闭环测量（V4-Q） | dev ×3 + practice 6 + validation 6 + test 6 = 21 | 4 轮 → **2–4 卡时** | 6 轮 → 3–6 | 10.5–21 |
| R1 正式自改运行，1 代 × 30 次尝试 | 基线 6 + 30 × 6 + 最终两条臂 × 12 = 210 | **20–41 卡时** | 37–74 | 108–216 |
| R1，3 代 | 上一行 × 约 3 | 60–123 | 111–222 | 不可行 |
| CPU 单元时（0 卡） | | R0 约 12–24；R1 约 120–250 单元时 | 按比例减少 | 按比例减少 |

- **误差**：±2× 以内，主要看 Qwen 在闭环里用几块板、跑几轮。
- **审查意见 3 里「并发 1」的成本**：就是 c = 1 那一列，R1 要 108–216 卡时，所以不推荐。
- **并发靠什么来**：靠多个单元，不是一个单元里多个会话，所以每个会话仍然独占自己的 `/app`。
- **控制机**：R1 只占一个控制器；Host 侧每个会话多一个 shared-file 桥，负载很小。

## 7. 风险与未决项

1. **rjob-container 单元的配额和可得性**：c = 6 时要同时拿 6 个特权单元，持续 1–2 天。拿不到就降 c，卡时按 §6 的表增加。P0 先确认能拿到 1 个。
2. **runner 镜像在嵌套 daemon 里能否跑，DSH 能否经 relay 跑通**：OSWorld 已证明 relay 能在 `network: none` 的容器里工作，但跑的不是 DSH，所以由 P0 核实。
3. **会话容器内是 root**：没有 docker socket，也不是特权容器，逃逸面就是标准 docker 的逃逸面。P-H 可以降到非 root 并 `cap_drop: ALL`，与上游一致。
4. **Qwen 用工具的能力**：闭环要多轮调用 shell。`qwen3_coder` 解析器已在 DSH 会话里工作过（57 次回复里 53 次是 tool_calls），但每轮的 token 和墙钟都会增加，卡时的不确定性大约 2 倍。V4-Q 的门槛可能因此不过，这就是它要做硬门槛的原因。
5. **主指标的梯度**：上游 reward 对「没到 1.0」的目标一律给 0。如果 gen0 在多数目标上都不成功，晋升就几乎测不出差别。这就是 D1。
6. **Agent 能看到什么**：如果把逐板账本也给 Agent，它可以跨尝试离线拟合模拟器，这会和「会话内闭环」的作用混在一起。这就是 D3。
7. **ΔE 和预测器的实现不同**：服务端用 stdlib，上游用 colour-science 和 LightGBM，差异在 1e-6 量级，V3(b)/(c) 的逐位复现就是对这一条的检验。若要用上游原样的模拟器镜像，需要推一个新镜像，而推镜像目前搁置，列为后续项。
8. **基础设施重试可能掩盖问题**：重试有上限，次数写进收据。一次评测里重试超过 2 次就报错，交给人看。
9. **和在跑的开环系列互不干扰**：新的包 id、新的源目录、新的作业前缀；开环源目录只读派生。

**后续项（本轮不做）：前沿模型锚点**。审查意见 7 指出原先的估计不对，重估如下，不用 GPU，但要花 token：

| 工作 | 原因 | 估计 |
|---|---|---|
| 与引擎无关的会话 worker | `dsh_harness_worker.py:72` 写死了 `DshHarness` | 1.5 人日 |
| 会话镜像加 Node 运行时 | Claude Code CLI 需要 Node，runner 镜像没有 apt 层，要一个新镜像，而推镜像目前搁置 | 1 人日 + 推镜像 |
| relay 支持 Anthropic Messages 协议 | 文档写的是 OpenAI 兼容（`driver_file_bridge.py:12-14`），能否承载 Anthropic 协议未核 | 1–2 人日 |
| **合计** | | **约 3.5–4.5 人日**，外加镜像推送 |

## 8. 需要用户拍板的事（修订版）

| 编号 | 问题 | 选项 | 推荐 | 理由 |
|---|---|---|---|---|
| **D1** | 闭环版的主指标 | ① `upstream_reward`，最大化；② 平均最佳 ΔE，最小化 | ① 为主；② 和 `targets_solved` 作为声明计数并列；`min_delta` 等 V3(f) 量完散布再定 | ① 才是上游的口径，V4 和 V5 都要和上游并排；② 梯度连续，留作计数，Agent 照样看得到 |
| **D2** | 测量通道放在哪 | N 嵌套容器对 / A′ 同单元可信旁路 / B 控制机 | **N**，先批准新的 P0 探针（一个 rjob-container 单元，0 卡，约 20 分钟）；P0 不过再议 A′；B 不做 | N 是唯一能同时强制隔离文件系统、PID 和网络的方案，结构与上游一致，而且不改平台核心；原方案 A 已证伪 |
| **D3** | Agent 跨尝试能看到什么 | ① 逐任务 reward 与 ΔE（同开环 `per_task`）；② 再加逐板账本 | ① | ② 会让 Agent 跨尝试离线拟合模拟器，混淆「会话内闭环」的作用 |
| **D4** | 「与上游可比」用什么锚 | ① 只用 Qwen3.8-27B，加 V4-M 的逐位复现；② 另加 claude-code + 前沿模型（重估约 3.5–4.5 人日，外加新镜像） | **① 本轮**；② 列为后续 | 可比性已经由「同一份判官代码、同一布局、BO 逐位复现」保证；② 依赖目前搁置的推镜像，又不在拆解的关键路径上 |
| **D5** | 正式运行的规模 | 代数（1 / 3）× 卡数（1 / 2）× 并发单元数 c | 1 代 × 30 次尝试 × 1 卡 × c = 6 单元：**20–41 卡时**，另外约 120–250 CPU 单元时 | c = 1 要 108–216 卡时，不划算；先看 V4 的数再决定加不加代 |
| **D6** | 出网违规怎么处理 | `record` / `fail` | 闭环验收用 `fail` | 方案 N 下采样的是容器对私有的网络命名空间，看不到集群控制机，没有已知的误报来源，P0 的空闲采样会再验证一次。退回 A′ 时，要先以 `{site:…}` 放行那个端点，再空闲采样确认为 0，否则只用 `record` |
| **D7** | 上游布局（dev）能否在验收里跑会话；V4-Q 的门槛 | 允许 / 不允许；k 取值 | 允许，只用于 V4，不进反馈、不进晋升；k = 3（9 个会话中） | 不在上游布局上跑，「与上游可比」就无从谈起；k = 3 要求闭环步不是偶然现象，同时不要求 Qwen 达到前沿水平 |

## 9. 下一步（等审查）

1. 协调会话审查本修订，把 D1–D7 交给用户拍板，并批准新的 P0 探针。
2. P0 通过后，按 插件 → 包 → V2/V3/V4-M（全在 CPU 上）→ P3、P-H 的顺序写代码。
3. V3 和 V4-M 全过之后再提交 R0。R0 和 R1 都涉及 GPU，由用户另开会话并选模型。

## 10. 修订记录：审查意见逐条对照

| # | 审查意见 | 核实结果 | 修改 | 位置 |
|---|---|---|---|---|
| 1 高 | 方案 A 和 P0 的前提不成立 | **成立**：`rjob_rlaunch.py:1116`、`process_boundary.py:175-191`；另查到 `ResearchIdentityLauncher` 在 rjob 路径上没有使用 | 原方案 A 和原 P0 作废；改为方案 N（嵌套容器对），A′ 作退路；P0 改成在容器设备上的探针 | §4.1 |
| 2 高 | 自洽的伪造账本能拿 1.0 | **成立**：`score.py:225-235`；封存检查只在 `:324-345` | 测量只在模拟器容器里产生；判分用上游封存模式；加重放复核和 sha256；V3(d) 加伪造测试 | §4.3、§5 |
| 3 高 | 固定的 `/app` 没法服务并发会话 | **成立** | 每个会话自己的容器、自己的 `/app`；并发靠多个单元；c = 6 / 4 / 1 的成本都算了 | §4.1、§6 |
| 4 中 | 作废语义和平台对不上 | **成立**：`outcome_classes.py:34-37`、`:48-54`、`:89`；`eval_broker.py:2062-2072` | 不加新类；只用五个现有类；基础设施故障先重试一次，再失败就抛错让评测作废；新类如果将来需要，作为平台改动单列 | §4.3 |
| 5 中 | URL 里的令牌满足不了 V3(e) | **成立**：`dsh_harness_worker.py:50`、`:138` | 取消令牌，改由网络命名空间私有；每个容器只挂本题配置；泄露路径列成 10 条 | §4.1 |
| 6 中 | V4 不会失败 | **成立** | 加 V4-M（BO 经完整平台路径逐位复现）与 V4-Q（9 个会话中至少 3 个有闭环步），两者都是硬门槛 | §5 |
| 7 中 | D4 ② 的估计不对 | **成立**：`dsh_harness_worker.py:72` | 重估为约 3.5–4.5 人日加新镜像；本轮删去，列为后续 | §7、§8 |
| 8 低 | 漏了 rjob-container | **成立**，而且它最好 | 定为推荐方案 N | §4.1 |
| 9 低 | D6 有误报 | **成立**（开环采样的是整个单元的网络命名空间） | 方案 N 下采样的是容器对私有的命名空间，误报来源消失；A′ 下用 `{site:…}` 放行并做空闲采样 | §4.2 |
