# AISLE color_4targets 闭环版：作为 M6「外部 harness 拆解」的验收用例（设计稿）

日期：2026-11-19。状态：**只出设计，未写代码，未起任何运行**。分支 `v02/aisle-closed-loop`，基于主干 `49f26d6c`。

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
| `instruction.md` | 包 | `session_brief`：上游 instruction 原文，只替换目标表；`/app/...` 路径保持不变（见 §4.1 方案 A） | 新文件；与上游逐行对照 |
| `color_tool.py` | 包 | 与上游逐字节相同，作为会话文件放进 `/app/` | `dsh_harness_worker` 已支持每题带文件（`dsh_harness_worker.py:12-16`、`:64`），但插件目前只用它投递观测图片 → **插件**补一个通用的 `session_files` |
| `server.py`（账本、校验、预算、封存） | 包 | `service/server.py`：上游的账本、校验、预算、封存逻辑逐行保留；预测和 ΔE 两处替换（见右列） | 新文件。两处替换：① LightGBM 换成开环包已验证的 stdlib 树转储（102/102 到 1e-9，三条上游运行逐板复现）；② `colour.delta_E` 换成 stdlib CIEDE2000，落在上游判官 1e-6 的审计容差内。原因：上游模拟器要 numpy/lightgbm/colour-science，而 agent runner 镜像没有 |
| 模拟器的运行位置与隔离 | **平台** | 新能力「**会话服务**」（session service）：评测插件声明一个服务程序；平台在会话租约里用**另一个身份**启动它，给每个会话独立的地址和凭据，会话结束后封存，再取回状态文件 | **缺**。见 §4.1 |
| 每个会话的预算与账本 | 包（数值）+ 平台（隔离） | 每个会话（= 每个布局实例）一个服务实例、一本账、20 块板 | **缺**：凭据和身份隔离（§4.1、§4.3） |
| 出网 allowlist | 平台 + 配置 | `session.egress: driver_only` 不变；方案 A 下服务在 loopback 上，`egress_watch` 本来就放行 loopback（`egress_watch.py:113`），不需要新的放行项 | 现有能力足够；但仍是**建议性**的，和上游的强制执行有差距（§4.2） |
| 封存与判分 | 插件 + 包 | 新评测插件 `checked-ledger-harness`：会话结束 → 封存 → **账本顶替计划**，进入现有的离线 checker 租约 → 用上游 `tests/score.py` 与 `rubric.json` **逐字节**、以 `--history` 模式打分 | **缺**：插件新写，但骨架复用 `checked-plan-harness`（`plan_harness_backend.py` 中的 `PLAN_PROGRAM` 与 `__call__`：`:63-70`、`:340-409`） |
| 结果类别 | 插件 | 新增 `ledger_invalid` 与 `service_error` 两类，区别于 `timeout`、`no_plan`；上游的账本无效不算 0 分，这里同样不能把它当作模型失败 | **缺**（`outcome_classes` 扩展） |
| 主指标 | 配置 | 待用户定（**D1**）；候选是 `upstream_reward`（最大化）或 `mean_best_delta_e_2000`（最小化），另一个与 `targets_solved` 作为声明计数并列 | 现有的 `counts` 机制足够 |
| 参考解与 BO 基线 | 包 + 插件 | `references`：oracle 重放与上游 `bo.py`（带先验）都**作为客户端**走同一个服务，等同上游的 oracle 路径；它们是闭环版的「匹配参考求解器」 | 新；`solver-checker references` 子命令要能起服务（插件） |
| harness（AGENTS.md、skills） | 配置 | `self_iteration.initial.harness` 沿用开环用的 `aisle_harness_gen0`，保证开环和闭环的 gen0 相同 | 现有 |
| Agent 的尝试次数 | 配置 | `stop: {mode: attempts, min_attempts: 30, max_attempts: 30}`；包的 `extra.iteration_stop` 声明 30 | 现有 |
| 外部入口 | 平台 | `python -m rsiplat.inbound submit|status|fetch|result` | **已在主干**：`v02/e-inbound` 的 86 个提交按补丁等价全部进了主干（`git cherry` 全是 `-`），主干的 `inbound.py` 还比分支多一处后续修改 |
| 结果文件 | 平台 | `control/result.json`（`rsiplat.run_result.v1`） | 现有；建议加一个可选块 `measurement`：每个会话的用板数、被接受/被拒板数、409 次数、账本摘要（**平台**，小改） |

**没选的路**：整包交给现有的 `harbor-harness` 插件跑上游任务。它不可行：Brainbox 上的 Harbor 环境明确拒绝 docker-compose 任务（`src/rsiplat/harbor_environments/brainbox.py:203-204`），而上游 4targets 正是 main + simulator 两个容器。它也违背 M6 的意图：M6 要的是把外部 harness **拆进**平台部件，不是整包托管。

## 4. 三个重点

### 4.1 会话内有计量预算的测量通道：怎么接

现在的会话是这样跑的（`plan_harness_backend.py:411-506`）：
- 每次评测为一个分片申请**一个** `env` 租约；
- 租约里由 `dsh_harness_worker` 以并发 `concurrency` 跑全部会话；
- 会话经控制机上的计量代理访问 Driver；
- 计划从最终回复里抽取，再放进离线 checker 租约打分。

有三个放置方案：

| 方案 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| **A（推荐，需先探针）** 同一个租约，降权运行 | 平台在 env 租约里以 root 身份起服务，监听 `127.0.0.1:<port>`；模型数据和账本放在 root 专属的 0700 目录。**每个会话降到各自的 uid**（`setpriv --reuid/--regid`），工作目录 0700；每个会话的地址是 `COLOR_SIM_URL=http://127.0.0.1:<port>/s/<会话令牌>`，上游客户端不用改；`/app/` 由平台以 root 建好，权限 0555 | 和上游「两个身份、权重不进 agent 侧」的结构同形；不需要新的网络路径；loopback 已被 egress 检测放行；各会话之间互相读不到对方的令牌和账本 | 依赖 rjob 的 env 租约**以 root 运行且有 CAP_SETUID/SETGID**，这一点未核实；DSH 运行时缓存要按 uid 预热 |
| C（A 不可行时的退路）独立服务租约 | 每次评测另起一个纯 CPU 租约（≤ 4 CPU）运行服务；会话租约跨 pod 访问它；`egress_watch --allow` 加这个端点（已支持重复参数，`egress_watch.py:170`） | 隔离最强，不依赖 root | 跨租约可达性未核实；每次评测多一个租约；会话间的令牌隔离仍要靠 A 那套降权，或把并发设为 1 |
| B（不推荐）控制机 | 服务和 Driver 计量代理一样跑在控制机上 | 可达性有先例 | 等于在控制机上执行**任务包代码**，违反「包代码只在租约里跑」的现有边界；还占用约 16 GiB 控制机的内存 |

**A 和 C 都要的平台改动**（P1–P3，见 §6）：
- 插件声明 `service: {argv, state_dir, ready_path, per_session: true}`；
- 平台负责以下五件事：
  - 启动服务，等它就绪；
  - 为每个会话生成令牌并发放；
  - 会话结束（或到截止时间）后先**封存**：先停止接受新板，再取账本；
  - 账本 sha256 记进日志；
  - 释放租约前把账本取回 Host。
- 服务崩溃算基础设施失败，与模型失败分开（§4.3）。

**探针**：本轮不跑，请协调会话批准后执行。做法是一个纯 CPU 的 env 租约，约 5 分钟，检查以下几项：
- `id -u`；
- `/proc/self/status` 里的 `CapEff`；
- `setpriv --reuid 1001 --regid 1001 --clear-groups true` 能不能成功；
- 降权后能不能读 0600 的 root 文件（应当读不到）；
- 降权进程能不能连上 127.0.0.1 的服务。

探针结果决定走 A 还是 C。

### 4.2 和现有 egress `driver_only` 的关系

- **`driver_only` 现在是什么**（`egress_watch.py:1-34`）：
  - 「建议加检测」，不是强制：代理变量指向一个关闭的端口；
  - 每 0.25 s 采样一次 `/proc/net`，记下 Driver 和 loopback 以外的出站连接，所以计数只是下界；
  - `egress_violation: record|fail` 决定记录还是让评测失败。
- **闭环不改变这个性质**：
  - 上游客户端本来就绕开代理直连（`color_tool.py:46`），所以建议性的代理变量对它没有影响；
  - 方案 A 下，测量流量走 loopback，本来就不计为违规；
  - 方案 C 下，多放行一个端点即可。
- **保真差距照写**：
  - 上游的 allowlist 是 Harbor sidecar **强制执行**的；我们只能检测；
  - 原因已写在 `egress_watch.py`：没有 NET_ADMIN、没有用户命名空间，Landlock 只到 ABI 1。
- **建议**：
  - 闭环验收运行设 `egress_violation: fail`；
  - 检测到的非 Driver 端点一律作废该次评测，而不是只记录。开环跑过的检测记录里只有 0–1 个非 Driver 端点（集群控制主机），所以误杀风险低。
  - **这一条要用户拍板（D6）**，因为它会让评测因为一个网络样本就失败。

### 4.3 预算怎么计量、超额怎么处理

分三层，各管各的。

| 层 | 计量什么 | 谁是权威 | 超额怎么办 |
|---|---|---|---|
| 会话：测量预算 | 每个会话（布局实例）20 块板 | **服务账本**（包代码，上游语义逐行保留） | 和上游完全一样：第 21 块返回 409，不记账、不测量；非法板照样扣预算；平台**不**截断、不补发 |
| 评测：收据 | 每个会话的用板数、被接受/被拒/出错板数、409 次数、账本 sha256、封存时刻 | 平台（插件写 `ledger_harness.json` 与 `sessions.jsonl`，并记日志） | 账本校验失败（预算不一致、序号不连续、ΔE 不符）时，checker 判无效 → 结果类 `ledger_invalid`；**整次评测作废，不按 0 分计入**，因为上游对无效账本也是「缺 reward」而非 0。出现 `error` 事件（服务推理失败）→ `service_error`，评测作废，可以重试 |
| 运行：Agent 预算 | 尝试 30 次（=提交次数）；token 由 Driver 计量代理记；墙钟 `wall_s` | 平台（`iteration_stop`、预算、inbound 只能收紧） | 沿用现有规则：预算用尽时交出已测的最佳候选（主干的 `56757af6`） |

两处**刻意不同于开环**：
- 不需要 `infeasible_score: 120`。不交板的实例上游算 0 分，账本照样有效。
- 会话超时**不丢测量**：上游 Harbor 在 agent 超时后照样跑判官给账本打分，所以闭环版在会话超时后也要封存并打分。开环版超时等于没有计划，两者不同。

## 5. 验收标准：什么算「拆解成功」

**拆解成功 = V1–V5 全过**。V6 是自改运行本身的验收，和拆解是两回事，单独判。

| 编号 | 内容 | 怎么核 | 要跑吗 |
|---|---|---|---|
| **V1 入口闭合** | 闭环配置经 `python -m rsiplat.inbound submit --config FILE` 提交；`status` 能看到状态；结束后 `fetch` 拿到 `result.json`，schema `rsiplat.run_result.v1`，以下字段齐全：判决、候选及 `digest_verified: true`、产物种类、留出集上候选对基线的分数（validation 与 test）、被接受的依据、`known_gameable_surface`、practice 带入扫描、Agent 原生轨迹是否保留、新增的 `measurement` 块 | 在结果文件上逐字段核对 | 随 R1 一起跑 |
| **V2 协议逐项保真** | 用一张表把 §1 的每一项写成「上游值 / 我们的值 / 证据」；相等或列为已知偏差，二者必居其一，不许有第三种。已知偏差预先列出：出网只能检测；镜像没有 apt 层；服务端换了预测与 ΔE 实现；多布局分片；会话以降权 uid 运行 | 文档加单元测试（参数逐项断言） | 不需要 GPU |
| **V3 服务逐位复现** | 以下 (a)–(f) 全部要过 | 纯 CPU 测试，在离线租约或本地跑 | 不需要 GPU |
| V3 (a) | oracle 两块板经**我们的服务**写出账本，再经**上游 `score.py` 逐字节**打分：reward = **0.9975**，诊断与上游一致 | | |
| V3 (b) | 上游三条公开 agent 运行逐板经服务重放：reward 0.955 / 0.89 / 0.955，各目标最佳 ΔE（1e-6）和首次成功板号一致 | | |
| V3 (c) | 上游 `bo.py` 作为客户端：带先验种子 0/1/2 → 0.9525 / 0.9475 / 0.9725，用板 12 / 9 / 6；无先验 → 0.21 / 0.2225 / 0，各 20 块 | | |
| V3 (d) | 边界：空账本 reward 0 且有效；非法板扣预算且不测量；第 21 块返回 409 且不记账；改账本后判无效；封存后返回 409 | | |
| V3 (e) | 隔离：降权会话读不到模型转储、账本和别的会话的令牌；拿别人的令牌提交会被拒 | | 方案 A 需要探针结果 |
| V3 (f) | 在 validation/test 上各跑一遍带先验 BO，得到闭环的匹配参考分；同时量 3 个以上种子的散布，**作为晋升门槛 `min_delta` 的依据** | | |
| **V4 参考 harness 闭环分数** | gen0 harness × Qwen3.8-27B，通过闭环通道跑：上游布局（dev，只用于验收，不进 Agent 反馈、不进晋升）重复 3 次；practice、validation、test 各一遍。**「可比」的定义**：同一份上游判官代码、同一个布局、同样 20 块板、同样 3600 s；数字和上游的表（前沿 0.89–0.98、BO 带先验 0.958、无先验 0.144）并排列出，**不要求和前沿模型相等**。**健全性下限**：如果上游布局上 3 次的均值低于 BO 无先验（0.144），先查通道（会话用了几块板、有没有调用工具）再继续 | 读运行的收据 | GPU，见 §6 R0 |
| V4 可选锚点（**D4**） | 用 claude-code 引擎加一个前沿模型（经 `RSI_DRIVER_KEY`）在上游布局上跑 3 次，直接对照上游 claude-code + fable-5 那一行（0.9675–0.9725）。这才是「同一种 harness」的可比，而且不用 GPU | 同上 | 只花 token |
| **V5 开环与闭环并列，不合并结论** | 在**同一批** validation/test 布局上分四列：开环 gen0、开环选定、闭环 gen0、闭环选定；每列三个口径：平均最佳 ΔE、上游 reward、solved/24。开环数字直接引用已有运行，不重跑。报告模板写死一句：「两种协议，不同运行；闭环相对开环的差不是 harness 的增益」 | 报告模板加检查 | 不额外跑 |
| V6 自改运行（另判） | 30 次尝试，`result.json` 齐全，`ok:true`，晋升由 validation 决定，test 只测一次；`native_trace: required`；会话轨迹全部保留；每次评测都有 egress 记录和测量收据 | | GPU，§6 R1 |

## 6. 工作量与卡时

**代码**（人日，含测试）：

| 项 | 层 | 工作量 |
|---|---|---|
| P0 探针（§4.1） | — | 0.1（运行约 5 分钟，需批准） |
| P1 会话服务：起停、就绪、令牌、封存、取回、收据 | 平台 | 2.5 |
| P2 会话按 uid 隔离（A），以及 DSH 运行时缓存按 uid 预热 | 平台 | 1–1.5 |
| P3 `result.json` 的 `measurement` 块 | 平台 | 0.5 |
| 插件 `checked-ledger-harness`：通用 `session_files`、账本顶替计划、结果类、`references` 能起服务 | 插件 | 2 |
| 包 `aisle_color_4targets_closedloop`：`prepare_source.py`、`service/server.py`、上游客户端、brief、上游判官逐字节、监视规则、开发记录 | 包 | 2 |
| V2/V3 测试与运行配置（自改配置、inbound 提交配置） | 配置/测试 | 1 |
| **合计** | | **约 9–10 人日**；方案 C 另加约 1 天 |

**卡时**（每个运行 ≤ 8 张单卡；Driver 是托管 vLLM 上的 Qwen3.8-27B，开环 smoke 上峰值显存 56 GiB）：

几个已知数据：
- 上游前沿运行每个会话 2.4–57 分钟；
- 开环的 Qwen 会话大多耗满 3600 s；
- 闭环轮数更多，单会话按 **30–60 分钟**估。

| 运行 | 内容 | 卡数 | 墙钟 | 卡时 |
|---|---|---|---|---|
| R0 gen0 闭环测量（V4） | dev ×3 + practice 6 + validation 6 + test 6 = 21 个会话，并发 4 | 1 | 3–6 h | **3–6** |
| R1 正式自改运行（V1、V6），1 代 | 基线 practice 1 次；30 次尝试 × practice 6 会话，并发 6，单次 0.6–1.2 h（含 Agent 思考）；最终协议是两条臂 × (validation 6 + test 6) = 24 个会话 | 1（Agent 与会话共用） | 22–41 h | **22–41** |
| 同上，评测用独立 Driver | Agent 一张卡，会话一张卡，争用更少 | 2 | 18–35 h | 36–70 |
| 若沿用开环的 `generations: 3` | 上一行 × 3 | | | 66–123 / 108–210 |

上述估计的误差在 ±2× 以内，主要不确定性是 Qwen 在闭环里用几块板、跑几轮。控制机方面，R1 只占一个控制器。

## 7. 风险与未决项

1. **rjob env 租约是否以 root 运行、有没有 CAP_SETUID**：未核实，决定走 A 还是 C。先跑 P0 探针。
2. **兄弟会话泄露**：如果做不到 uid 隔离而并发 > 1，一个会话可以从 `/proc/<pid>/environ` 读到兄弟会话的令牌。拿到之后能读对方的 history，等于白拿测量；也能烧掉对方的预算。退路是并发 1，但墙钟要翻 4–6 倍，或者改走方案 C 加并发 1。
3. **出网只能检测**（§4.2）：上游的模拟器和 LightGBM 包是公开的，能上网的会话可以把它抓下来。监视规则和 `egress_violation: fail` 是唯一的防线。开环包的 `known_gameable_surface` 原文照搬，再补一条闭环专有的：读兄弟账本。
4. **Qwen 用工具的能力**：闭环要多轮调用 shell，`qwen3_coder` 解析器已在 DSH 会话里工作过（57 次回复里 53 次是 tool_calls）。但每轮的 token 和墙钟都会增加，卡时的不确定性大约 2 倍。
5. **主指标的梯度**：上游 reward 对「没到 1.0」的目标一律给 0。如果 gen0 在多数目标上都不成功，晋升就几乎测不出差别。这就是 D1。
6. **Agent 能看到什么**：开环的 Agent 看到的是逐任务反馈，它拿 attempt 当实验，拟合了模拟器。闭环里如果还给 Agent 逐板账本，它可以跨 attempt 离线拟合出一个很强的先验。这样做正当，但会让「会话内闭环」的作用和「跨尝试学模拟器」的作用混在一起。这就是 D3。
7. **ΔE 实现不同**：服务端用的是 stdlib，上游用 colour-science，差异只在 1e-6 量级。只有恰好落在阈值 1.0 ± 1e-6 的样本会受影响；V3 (b)/(c) 的逐位复现就是对这一条的检验。
8. **和在跑的开环系列互不干扰**：新的包 id、新的源目录、新的作业前缀；开环源目录只读派生。

## 8. 需要用户拍板的事

| 编号 | 问题 | 选项 | 我的推荐 |
|---|---|---|---|
| **D1** | 闭环版的主指标 | ① `upstream_reward`，最大化，忠于上游；② 平均最佳 ΔE，最小化，与开环同口径、有连续梯度 | ①为主，②和 `targets_solved` 作为声明计数并列；`min_delta` 等 V3 (f) 的散布量完再定 |
| **D2** | 测量通道放在哪 | A 同租约降权 / C 独立服务租约 / B 控制机 | 先批准 P0 探针；能走 A 就 A，不能就 C；B 不做 |
| **D3** | Agent 跨尝试能看到什么 | ① 逐任务 reward 与 ΔE（同开环 `per_task`）；② 再加逐板账本 | ① |
| **D4** | 「与上游可比」用什么锚 | ① 只用 Qwen3.8-27B（gen0 测量加协议逐位复现）；② 另加 claude-code + 前沿模型在上游布局跑 3 次 | ② 加上，不用 GPU，模型由你选 |
| **D5** | 正式运行的规模 | 代数（1 / 3）× 卡数（1 / 2） | 先 1 代 × 30 次尝试 × 1 卡（22–41 卡时），看到 V4 的数后再决定加不加代 |
| **D6** | 出网违规怎么处理 | `record` / `fail` | 闭环验收用 `fail` |
| **D7** | 上游布局（dev）能否在验收里跑会话 | 允许（只用于 V4，不进反馈、不进晋升）/ 不允许 | 允许 |

## 9. 下一步（等审查）

1. 协调会话审查本稿，把 D1–D7 交给用户拍板，并批准 P0 探针。
2. 探针结果出来后定 A 或 C，按 P1 → P2 → 插件 → 包 → V2/V3 的顺序写代码。V2/V3 全在 CPU 上，不需要 GPU。
3. V3 全过之后再提交 R0。R0 和 R1 都涉及 GPU，由用户另开会话并选模型。
