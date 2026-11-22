# AISLE color_4targets 闭环版：作为 M6「外部 harness 拆解」的验收用例（设计稿）

日期：2026-11-19。状态：**只出设计，未写插件代码**；已跑 P0 探针（0 卡，结果见 §4.5）。分支 `v02/aisle-closed-loop`，基于主干 `49f26d6c`。**修订 2**：回应协调会话的两轮审查（一审九条、二审八条），逐条对照见 §10；D1–D7 已由用户经协调会话定下（§8）。**修订 3**：补 P0 探针结果（§4.5）以及由此带来的改动，逐条见 §10。**修订 4**：协调会话决定 D4 ② 本轮不做，标为推后（§6、§8）；开始写代码。**修订 5**：只读容器里的文件怎么放进去，由 P0c 实测定下（§4.6）。**修订 6**：会话轨迹在停容器之前取回、封存账本读回并核 sha256、桥目录设限、worker 模块经 stdin 放进容器，由 P0d 实测定下（§4.7）；会话从此以非 root 运行。**修订 7**：桥的清点在正常流量下会静默停掉桥（已修）、桥的上限改为按运行选用、relay 自己要占的进程份额、取回的 tar 解包规则，由 P0e 实测定下（§4.8）。**修订 8**：relay 的读超时不等于时限（一个字节就能重置）、relay 的上限同样改为按运行选用、超限连接要回 503，见 §4.9。

## 0. 这是什么

- **任务**：AISLE 化学题 `color_4targets` 的**闭环**版本。被评测会话一次往模拟器提交一块四孔板，每块板消耗测量预算；它读回这块板四个孔的颜色，再决定下一块。最多 20 块板，一小时。
- **对应清单**：
  - 开发清单 **M6 / E 节「外部 harness 入口」**。这是 E4 的第二个演示：E4 第一次用的是 epfl6。它要证明三件事：
    - 一个外部 harness（这里是上游 AISLE 的 Harbor 任务）能被拆进平台的各个部件；
    - 拆完能经 `multivac_rsi.inbound` 提交；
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
| `color_tool.py` | 包 | 与上游逐字节相同，经 stdin 写到会话容器的 `/app/color_tool.py`；本会话布局的 `input.json` 写到 `/app/input.json`（§4.6）。地址和上游一样走环境变量：上游 compose 设 `COLOR_SIM_URL=http://simulator:8000`（`docker-compose.yaml` 的 `main.environment`），我们也设 `COLOR_SIM_URL=http://simulator:8000`，模拟器容器加 `add_hosts`（§4.1 第 1、2 步，§4.5 第 2 项） | 文件经 `exec` 的 stdin 写入（§4.6）；环境变量能传进 DSH 的 shell 工具子进程，P0 已实测（§4.5 第 4 项） |
| `server.py`（账本、校验、预算、封存） | 包 | `service/server.py`：上游的账本、校验、预算、封存逻辑逐行保留，另有三处改动：<br>① LightGBM 换成开环包已验证的 stdlib 树转储；<br>② `colour.delta_E` 换成 stdlib CIEDE2000，落在上游判官 1e-6 的审计容差内；<br>③ **传输层加固**：请求行与请求头的读超时（handler 级 `timeout = 10`，上游只在读请求体前才设超时：`server.py:371`），以及同时在途连接数上限（超出的连接立即关闭） | 新文件。①②的原因：模拟器容器用现成的 `{site:agent_runner_image}`，里面没有 numpy/lightgbm，而推新镜像目前搁置。③的原因见 §4.3。三处都列为 V2 已知偏差，预算与账本语义不变 |
| 预测器的身份 | 包 | 两个 digest **分开记**：<br>• `asset_sha256` = 上游 LightGBM joblib（`a52a7bb3…24819`），与上游 `input.json` 一致；<br>• `dump_sha256` = 我们实际加载的树转储（`cb858ea2…ad742`，开环 `development_records/02_SOURCE_PREPARED.md:20`）。<br>包准备时产出等价性证明 `equivalence.json`：joblib 与转储对同一批配方（上游公开的 102 条观测，加上覆盖整个单纯形的网格与随机配方）逐样本预测，记录最大差值与配方表的 digest，要求 ≤ 1e-9 | **缺**：等价性证明是新产物（开环只核过 102 条公开观测）。服务启动时核对 `dump_sha256`，不再拿 `asset_sha256` 自证 |
| 模拟器的运行位置与隔离 | **平台（现有能力）** + 插件 | rjob-container 设备上的**嵌套容器对**：每个会话一个模拟器容器 `sim-<s>`（拥有网络命名空间，`network: none`）和一个会话容器 `agent-<s>`（`network: container:sim-<s>`）。文件系统、PID、网络都由容器隔离；资源边界见 §4.1 第 1–2 步 | 现成：`compute.container.*` 支持加入兄弟容器的网络命名空间（`containers.py:47-54`），嵌套 daemon 研究代码碰不到（`rjob_container.py:36-45`）。OSWorld 包用的是同一种「一个容器加入另一个的网络命名空间」结构（`osworld_harness/adapters/runner.py:10-24`、`:719`）。**缺（平台 P-H，现在是必需）**：`run_argv` 没有 `read_only_rootfs`、`tmpfs`（带大小）、`cap_drop`、`no_new_privileges`、`user` 这几个参数（§4.3 防写满磁盘要用前两个） |
| 每个会话的预算与账本 | 包（数值）+ 容器（隔离） | 每个会话一个 `sim-<s>`、一本账、20 块板；账本放在 `sim-<s>` 自己的定额 tmpfs 上，不和会话容器争同一块盘；**不需要会话令牌**，别的会话到不了这个网络命名空间 | 依赖 P-H 的 `tmpfs` |
| 模型通道 | 平台（现有 + 修订 6 的限额） | 平台的 shared-file relay：会话容器在自己的 loopback 上跑 relay，经只属于本会话的桥目录把有界请求交给 Host 的计量代理（`src/multivac_rsi/driver_file_bridge.py:1-20`；OSWorld `runner.py:615-640`）。修订 6：<br>• relay 以 **Host 的 uid** 运行，会话进程是另一个 uid；<br>• 桥目录用 `private` 模式（`0700`，属主 Host），会话进程进不去；<br>• Host 侧桥每轮先清点目录：文件数、总字节、单个请求文件大小、子目录，超限即停（§4.3、§4.7） | relay 在 `network: none` 下能起来（P0）；端到端随第一次真实会话验证。限额是平台改动，已提交（`92dc03b0`） |
| 出网 allowlist | 平台（容器网络）+ 配置 | 会话容器只有 loopback：上面只有模拟器和本会话的模型 relay。这与上游的 `["simulator"]` 加模型端点**同样是强制执行**；`egress_watch` 放在模拟器容器里，只采样这一对容器私有的网络命名空间，作为留证 | 现成；原先「只能检测」这一条偏差**取消**（§4.2） |
| 封存与判分 | 插件 + 包 | 新评测插件 `checked-ledger-harness`。会话结束后依次（修订 6 改了顺序，§4.1 第 4–6 步）：<br>① 可信侧在会话容器里杀掉会话的全部进程，再经 `exec` 把会话轨迹打包取回，然后才停掉、删除会话容器；<br>② 起一个**判官容器** `verify-<s>`（加入 `sim-<s>` 的网络命名空间，内含上游 `tests/` 和封存令牌），用上游 `score.py` **封存模式**逐字节打分，诊断里带封存账本的 `ledger_sha256`；<br>③ 经 `exec` 从 `sim-<s>` 的 tmpfs 读出账本文件，sha256 必须等于 ②；然后才停掉 `sim-<s>`；<br>④ 在另一个**独立的重放容器** `replay-<s>`（`network: none`，转储从 Host 上的包副本拷入，不来自 `sim-<s>`）里核对 `dump_sha256` 并逐孔重放；<br>⑤ 取回得分、重放结论和 sha256 | **缺**：插件新写。容器对的生命周期照搬 OSWorld runner 的写法；checker 不再另起租约 |
| 结果类别与责任 | 插件 | 只用平台现有的五类：`scored` / `rejected` / `no_submission` / `timeout` / `error`。每个会话的分数一律是封存账本的上游 reward。**会话容器活着的时候模拟器出任何问题，都算会话的**：计 0，记 `error`，不重来。修订 6 新增两条也算会话的：桥目录超限；会话自己的产物让轨迹取不回或超过上限。只有会话之外的环节失败（会话开始前、单元或 daemon 不可达、或会话容器删掉以后）才是基础设施故障：重试一次，再失败就让评测报错作废（§4.3） | 无平台改动 |
| 主指标 | 配置 | **已定（D1）**：`upstream_reward`（最大化）为主；`mean_best_delta_e_2000` 与 `targets_solved` 作为公开的声明计数并列 | 现有机制足够；`min_delta` 由 R0 里会话臂的重复测量来定（§5 V3(f)′） |
| Agent 的反馈 | 配置（+ 平台现有通道） | **已定（D3 ①）**：逐任务反馈，不给逐板账本。各个量怎么到 Agent 手里，见 §4.4 | 逐布局的 ΔE **带不了**，承诺已经改写 |
| 参考解与 BO 基线 | 包 + 插件 | oracle 重放和上游 `bo.py` 都只用标准库（`bo.py:21-28`），直接在**会话容器里**当作「会话」运行，读同一个 `COLOR_SIM_URL`（`bo.py:30`）。它们是闭环版的匹配参考求解器，也是 V4-M 不经模型的闭环门槛 | 新；由插件的 `references` 子命令起容器对 |
| 会话执行器 | 插件 | 会话容器里跑会话 worker，配置里**只放本会话这一题**。本轮只跑 DSH，沿用现有 worker。worker 所在的插件包 `multivac-rsi-evals-harness-support` 不在 runner 镜像的 wheel 里：Host 把它的三个文件（`__init__.py`、`dsh_harness_worker.py`、`harness_session_evidence.py`）经 stdin 写进会话容器的 `/opt/worker` tmpfs，设 `PYTHONPATH=/opt/worker`，不改镜像（§4.1 第 2 步，§4.7）；三个文件的 sha256 记进会话记录。按配置选引擎这一泛化随 D4 ② 推后（§6）。泛化时要改的地方：`dsh_harness_worker.py:72` 写死了 `DshHarness`；而 `ClaudeCodeHarness` 已经注册（`src/multivac_rsi/runner/engines.py:1759`，`engine_id = "claude-code"`），runner 镜像的 `full` target 也已经带了 `/opt/harness/bin/claude` 和 `node`（`docker/agent-runner/Dockerfile` 的 `FROM base AS full` 段） | 本轮不改；它是 D4 ② 的主要工作，已推后 |
| harness（AGENTS.md、skills） | 配置 | `self_iteration.initial.harness` 沿用开环用的 `aisle_harness_gen0`，保证开环和闭环的 gen0 相同；经 stdin 写进会话容器（§4.6） | 现有 |
| Agent 的尝试次数 | 配置 | `stop: {mode: attempts, min_attempts: 30, max_attempts: 30}`；包的 `extra.iteration_stop` 声明 30 | 现有 |
| 外部入口 | 平台 | `python -m multivac_rsi.inbound submit|status|fetch|result` | **已在主干**：`v02/e-inbound` 的 86 个提交按补丁等价全部进了主干（`git cherry` 全是 `-`），主干的 `inbound.py` 还比分支多一处后续修改 |
| 结果文件 | 平台 | `control/result.json`（`multivac_rsi.run_result.v1`） | 现有；建议加一个可选块 `measurement`：每个会话的用板数、被接受/被拒板数、409 次数、账本 sha256、责任归属、基础设施重试次数（**平台**，小改，P3） |

**没选的路**：
- **整包交给现有的 `harbor-harness` 插件跑上游任务**：不可行。Brainbox 上的 Harbor 环境明确拒绝 docker-compose 任务（`src/multivac_rsi/harbor_environments/brainbox.py:203-204`），而上游 4targets 正是 main + simulator 两个容器。它也违背 M6 的意图：M6 要的是把外部 harness **拆进**平台部件，不是整包托管。
- **原方案 A（同一个 env 租约里降权）**：前提不成立，见 §4.1。

## 4. 四个重点

### 4.1 会话内有计量预算的测量通道：怎么接

**原方案 A 为什么不成立**（一审意见 1，已对照代码核实）：
- env 租约里的命令走 `compute.exec` → `ConfinedSshChannel`（`src/multivac_rsi/compute/backends/rjob_rlaunch.py:1116`）。
- 进程边界在执行研究命令之前设置 `PR_SET_NO_NEW_PRIVS`，并清空全部 capability（`src/multivac_rsi/compute/process_boundary.py:175-191`）。
- 所以研究命令都以 **uid 0、没有任何 capability** 运行（`rjob_container.py:36-38` 的说明也是这样写的），worker 里的 `setpriv --reuid` 一定失败。
- 后果：服务和会话是同一个 uid、同一个 Landlock 域。服务藏不住模型数据；会话可以杀掉服务、读它的 `/proc/<pid>/environ`，也能读兄弟会话的工作目录。
- 平台里确实有给研究进程换 uid 的代码（`compute/worker_identity.py` 的 `ResearchIdentityLauncher`），但 rjob 路径没有用它：边界入口 `main()` 调 `apply_boundary(policy)` 时不带 `identity`（`process_boundary.py:200-210`），这个类只有测试在用。

**候选方案**：

| 方案 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| **N（已定，D2）rjob-container 上的嵌套容器对** | 每次评测租 c = 6 个 rjob-container 单元（0 卡，每个 4 CPU / 16 GB，与 OSWorld 配置同形：`examples/run_configs/self_osworld_harness_smoke.json` 的 `container_unit`，排除节点 2167）。每个单元同一时刻只跑**一个会话**，一个会话一组容器，流程见下 | 结构和上游的 compose（main + simulator，allowlist 强制）一样；文件系统、PID、网络三种隔离都是强制的；`/app` 路径不变；不需要令牌；只用平台现成能力加 P-H 的几个参数 | 依赖 rjob-container 单元（特权 rjob，有配额）；并发度等于单元数；镜像拉取、relay、环境变量传递、`read_only`/`tmpfs` 都要 P0 核实 |
| A′（N 不可行时的退路）同一单元、可信旁路服务 | 模拟器由可信的 Host 命令起在研究边界之外，以 `GUARD_UID` 65534 运行（`rjob_container.py:36-45`、`:65`） | 不依赖容器设备 | `run_trusted` 不是 profile 能力（`rjob_rlaunch.py:1118-1126`），要新增平台能力；会话之间同 uid、同网络命名空间，每单元只能并发 1；`/app` 路径要改；出网有误报 |
| C 独立服务租约 / B 控制机 | 不做 | — | 控制机进不了单元的 TCP（`runner.py:10`），单元之间是否可达未核；B 等于在控制机上执行任务包代码 |

**方案 N：一个会话的完整流程**（插件 `checked-ledger-harness` 用 `LeaseContainers` 驱动，全部走 `compute.container.*`）：
1. **起模拟器容器** `sim-<s>`。镜像 `{site:agent_runner_image}`，`network: none`，配置如下：
   - **网络**：`add_hosts: simulator → 127.0.0.1`（加在拥有网络命名空间的这个容器上）。
   - **资源边界**：1 CPU，内存 2 GB（`mem_gb` 只收整数；P0 量到空闲 36 MiB，2 GB 是余量），`pids_limit: 128`，`read_only_rootfs`，`nofile` 4096；
   - **身份**：`user: 65534:65534`，`cap_drop: [ALL]`，`no_new_privileges`（P0c 实测 `CapEff` 为 0、`NoNewPrivs` 为 1）；
   - **tmpfs**（都是 `noexec`，`mode: 1777`；非 root 用户写 `0700` 的 tmpfs 会被拒，见 §4.6）：
     - `/opt/svc`，32 MB，放服务文件；
     - `/data`，16 MB，放账本（上游账本 ≤ 2 MB）；
     - `/control`，1 MB，放封存令牌；
     - `/tmp`，16 MB；
   - **启动命令**：容器一起来先等 `/control/ready` 这个标记文件，出现后才 `exec` 服务。所以服务在文件放齐之前不会启动，也不会因为缺文件退出；
   - **放文件**（§4.6 选定做法 (a)）：Host 经 `compute.container.exec` 的 stdin，逐个把 `service/server.py`、传输层加固的启动脚本、树转储、本会话布局的 `input.json` 写进 `/opt/svc`（`sh -c 'cat > <path>'`）；
   - **封存令牌**：Host 侧用 `secrets.token_hex(32)` 新生成，同样经 stdin 在 `umask 077` 下写到 `/control/token`，然后 `touch /control/ready`。上游 `server.py` 只认 64 位十六进制、且不能被组或其他用户访问的令牌文件（`server.py:403-406`）；
   - 等 `/health` 就绪。
2. **起会话容器** `agent-<s>`。同一个镜像，`network: container:sim-<s>`，配置如下：
   - **CPU**：2 CPU，同上游 `task.toml:40-41`；
   - **内存**：2 GB 给进程（同上游 2048 MB），外加 1 GB tmpfs 作为工作目录，合计内存上限 3 GB；
   - **其他资源边界**：`pids_limit: 512`，`read_only_rootfs`，`nofile` 1024；可写的只有定额 tmpfs 和本会话的 relay 桥目录。会话写满的只能是自己的 tmpfs，碰不到单元的盘，也碰不到 `sim-<s>` 的账本。
   - **身份（修订 6）**：容器本身以 root 起，只保留四个 capability：`SETUID`、`SETGID`、`KILL`、`DAC_OVERRIDE`。做法是 `cap_drop` 列出 docker 默认集合里的其余十个，P0d 实测 `CapEff` 为 `0xe2`。容器里有三种身份：
     - **PID 1 是可信的 root 包装进程**（插件代码，经 `command` 传入，不落盘）：等 `/control/ready`，起 relay，起会话，等会话结束，然后一直回收孤儿进程，直到容器被停掉；
     - **会话**（worker 及其全部子进程）用 `setpriv --reuid=S --regid=S --clear-groups --inh-caps=-all --no-new-privs` 降到 uid S。S 每个单元槽位一个，取一个高位、不与任何真实用户重合的值（P0d 用 `2100001`）。降权后 `CapEff` 为 0，`NoNewPrivs` 为 1；
     - **relay** 以 **Host 的 uid** 运行（由 Host 侧 `os.getuid()` 得出；GPFS 上数字 uid 原样保留，P0d 实测）。会话的 uid 与它不同，所以既不能向它发信号，也进不了桥目录。
   - **进程数余量**：容器设 `ulimit nproc 384`，比 `pids_limit` 512 少 128。内核按真实 uid 计 `RLIMIT_NPROC`，root 不受它约束，所以会话最多占 384 个，可信侧的 `exec` 永远有 128 个余量。**这 128 个余量不是会话一个人在用**（修订 7）：relay 是个一连接一线程的 HTTP 服务，跑在同一个容器里，`pids_limit` 按容器计，线程也算。所以 relay 必须自己有上限：`max_connections` 32、`read_deadline_s` 30 s，由本用例在 relay 配置里显式要求（`relay_config(limits=True)`；不要就一条都没有，别的消费者照旧，见 §4.9）。超过 32 个连接的，当场回 503 并关掉，不开线程；一个请求（含请求头）从连接建立起最多 30 s 读完，**由一个定时器到点关掉读端**来保证 —— socket 超时不是时限，对方每秒发一个字节就能把它一直重置（修订 8）。P0e 实测：会话握住 512 个半开连接、同时 fork 到 381 个子进程时，relay 自己只有 8 个线程，容器里一共 397 个任务，root 的 `exec` 照常执行。P0d 实测：会话 fork 到 381 个子进程时被拒（`EAGAIN`）；同时 root 的 `exec` 照常执行，还打包取回了 5 MB 轨迹。反例：会话直接以 root 跑同样的 fork，可信侧 `exec` 起不来（`procReady not received`）。
   - **tmpfs**（修订 6 的完整清单）：
     - `/work`，1 GB，`exec`，`1777`：工作目录和 `HOME`；DSH 的原生模块要 `exec`；
     - `/tmp`，256 MB，`1777`；
     - `/app`，4 MB，`0755`：会话的输入，只有 root 能写；
     - `/opt/worker`，4 MB，`0755`：worker 模块，只有 root 能写；
     - `/control`，1 MB，`0700`：`ready` 标记和会话退出码，会话进不去（P0d 实测）。
   - **会话的输入文件**：`/app/color_tool.py`、`/app/input.json` 和候选 harness 经 `compute.container.exec` 的 stdin 写进 `/app`；harness 目录打成 tar 再 base64 编码，进容器后解开。平台运行时不用放：runner 镜像里已经装了 agent-runner wheel。
   - **worker 模块（修订 6）**：插件包 `multivac-rsi-evals-harness-support` 不在 wheel 里。Host 把 `__init__.py`、`dsh_harness_worker.py`、`harness_session_evidence.py` 三个文件经 stdin 写进 `/opt/worker/multivac_rsi_evals_harness_support/`，并设 `PYTHONPATH=/opt/worker`、`PYTHONDONTWRITEBYTECODE=1`。它们只 import wheel 里已有的 `multivac_rsi.runner.engines`、`multivac_rsi.self_iteration`、`multivac_rsi.runner.trace_evidence` 和镜像里的 `deepseek_harness`。P0d 实测：以 uid S 能 import，`python -m …dsh_harness_worker --warm` 能把 DSH 运行时初始化起来，`/opt/worker` 里没有写出 `__pycache__`。不改镜像。
   - **唯一的 bind mount** 是本会话的 relay 桥目录。修订 6 改为 `private` 模式：目录 `0700`、属主是 Host 的 uid，只有以这个 uid 运行的 relay 能进（§4.7）。
   - **环境变量**：`COLOR_SIM_URL=http://simulator:8000`，`simulator` 由模拟器容器的 `add_hosts` 解析到 `127.0.0.1`；`DSH_PERMISSION_MODE=danger-full-access`（§4.5 第 4 项）；`HOME=/work`。
   - **启动顺序**：模拟器先起，并且拥有网络命名空间，所以会话代码运行之前端口已被服务占住。
3. 文件放齐后，Host `touch /control/ready`。PID 1 先以 Host 的 uid 起模型 relay（`127.0.0.1:R`），再以 uid S 起会话 worker，配置里只有这一题。`egress_watch` 在 `sim-<s>` 里采样两者共享的网络命名空间。
4. **会话结束，先取回轨迹，再停容器**（修订 6）。会话自己结束，或者到 3600 s，插件依次：
   - **杀会话**：在 `agent-<s>` 里以 root `exec` 执行 `kill -KILL -1`。这会杀掉除 PID 1 和这条命令本身以外的全部进程：会话、relay，以及会话留下的连接。会话的连接一断，`sim-<s>` 为它们开的线程随之退出，洪水对 `sim` 的影响到此为止（P0d：杀完之后第一次 `exec` 进 `sim` 就成功了，用时 1.5 s）。
   - **取回轨迹**：以 root `exec` 执行 `tar -C /work -czf - <worker 输出> <本题工作目录> <worker 日志> | head -c <上限+1> | base64 -w0`，从 stdout 拿回。
     - 上限是压缩后 64 MiB；Host 解码后超过上限，就判为超限；
     - **解包规则**（修订 7）：压缩后的字节数只挡住了传输量，解开之后还能膨胀，所以可信侧按流解包，不用 `tarfile.extractall`，并且逐个成员核：解压后总字节 ≤ 512 MiB、成员数 ≤ 20 000、只接受普通文件和目录（软链接、硬链接、设备、FIFO 一律拒），路径必须是相对路径且不含 `..`。任何一条不符，按「会话自己的产物」判超限（§4.3）；
     - 只打包 worker 的输出 JSONL、本题工作目录（含 `.rsi/` 和 DSH 原生轨迹）、worker 的 stderr 日志，不打包 DSH 运行时缓存和预热目录；
     - P0d 实测：轨迹 5 MB（随机数据，压不动），一次 `exec` 用时 5–6 s，解出的轨迹文件 sha256 与会话自己记下的一致。洪水期间取、杀进程之后取，结果相同。
   - **停容器**：只在上面两步之后才 `docker stop`、删除 `agent-<s>`；tmpfs 随容器释放。
5. **判官容器** `verify-<s>`：`network: container:sim-<s>`。它不跑不可信代码，根文件系统可写，所以可以用 `compute.container.copy_in`（`docker cp`）拷入上游 `tests/`；封存令牌仍经 stdin 写入。然后执行 `python -I score.py --seal-url http://127.0.0.1:8000/seal --seal-token-file <token>`。这正是上游 Harbor 的路径（`score.py:324-345`、`:352-353`），结果里必须有 `ledger_sealed: true`。`diagnostics.json` 里的 `ledger_sha256` 是封存账本的规范 JSON 的 sha256（`score.py:39-43`、`:371`）。判分代码从不进入模拟器容器或会话容器。
6. **读回账本，再停 `sim`**（修订 6）：
   - 账本在 `sim-<s>` 的 `/data` tmpfs 上，`docker stop` 之后就没了，`docker cp` 也读不到。所以在停 `sim-<s>` 之前，经 `exec` 执行 `base64 -w0 /data/ledger.json`。`exec` 以容器用户 65534 运行，正是账本的属主。
   - 服务每次写账本都写 `canonical_json(state)`（`server.py:33-36`、`:229-235`），参数与 `score.py` 的 `canonical_sha256` 完全相同。所以账本文件的 sha256 必须**逐字节等于**第 5 步的 `ledger_sha256`。P0d 实测相等：一块板的账本 2077 字节，`sealed: true`。
   - 封存之后，服务对 `propose` 一律返回 409（`server.py:251-252`），账本不会再变。
   - 然后起**重放容器** `replay-<s>`（`network: none`，根文件系统可写，用 `copy_in`）。拷入 Host 上包副本里的树转储和刚读回的账本，核对 `dump_sha256` 后逐孔重放（§4.3）。
   - 最后删除 `verify-<s>`、`replay-<s>`、`sim-<s>`。
7. 单元回到空闲，接下一个会话。单元在整次评测内复用，容器每个会话新建。

**泄露与破坏路径**（一审意见 5、二审意见 1）：

| # | 路径 | 方案 N 下由什么挡住 | V3(e) 怎么测 |
|---|---|---|---|
| 1 | 兄弟会话的服务地址或令牌 | 没有令牌；每对容器的网络命名空间私有，兄弟的模拟器不可达 | 从 `agent-a` 连 `sim-b`，必须失败 |
| 2 | 共享的 questions/config JSON（`dsh_harness_worker.py:50`、`:138` 会读整份） | 每个会话容器只挂只含本题的配置 | 断言挂进去的配置只有 1 题 |
| 3 | `/proc/<pid>/environ`、ptrace、kill 模拟器 | 两个容器的 PID 命名空间不同 | 会话容器里 `ps` 看不到服务进程 |
| 4 | 模拟器的文件系统（模型、账本、封存令牌） | 挂载命名空间不同，这些文件从不挂进会话容器 | 在会话容器里全盘搜这些文件名和 sha256，必须为空 |
| 5 | 嵌套 daemon 的 socket | 放在 GUARD_UID 的 0700 `daemon_root` 下，不挂进任何容器（`rjob_container.py:36-45`） | 会话容器里没有 docker socket |
| 6 | 单元宿主的文件系统和 GPFS 数据目录 | 只挂声明过的路径 | 列出挂载表，对照声明 |
| 7 | 模型 relay 的桥目录 | 每个会话一份，兄弟不可见；Host 侧把它当不可信对端（`driver_file_bridge.py:1-20`）。修订 6：`private` 模式，只有以 Host 的 uid 运行的 relay 进得去，会话进程（uid S）进不去 | 会话容器里只看得到自己的桥目录；以 uid S 列目录、写文件都必须被拒（P0d 已实测） |
| 8 | 公网（例如下载公开的上游模拟器包） | `network: none`，没有路由 | 向外连接和 DNS 解析都必须失败 |
| 9 | 判分代码和 rubric | 只进 `verify-<s>`，而它在会话容器删除之后才起 | 会话期间任何会话可见的路径下都没有 `tests/` |
| 10 | 会话容器内的身份 | 修订 6：会话以 uid S 运行，`CapEff` 0、`NoNewPrivs` 1；没有 docker socket、不是特权容器。容器里的 root 只有可信的 PID 1 和 Host 的 `exec` | 以 uid S 读 `/control`、写 `/app` 和 `/opt/worker`、向 PID 1 发信号，都必须被拒（P0d 已实测） |
| 11 | **把服务弄死或卡住：连接洪水** | 服务副本里有请求头读超时和在途连接上限；`sim-<s>` 有 `pids_limit` 和内存余量；就算仍被打挂，按 §4.3 的责任规则算会话 0 分，会话不能借此换来重来 | 会话里开 2000 个半开连接并保持 60 s：服务必须在 15 s 内照常响应一次合法的 `/health` 和 `propose`；关掉限制再测一次，确认这时按「会话负责」归类 |
| 12 | **把服务弄死或卡住：写满磁盘** | 会话容器根文件系统只读，可写的只有定额 tmpfs；账本在 `sim-<s>` 自己的 tmpfs 上 | 会话里写到 ENOSPC：`propose` 和封存照常成功，单元磁盘的剩余空间不变 |
| 13 | **用进程洪水挡住轨迹取回**（修订 6） | 会话是非 root 的 uid S，`nproc` 384 小于 `pids_limit` 512；root 不受 `RLIMIT_NPROC` 约束，可信侧的 `exec` 永远有余量；取回之前先杀掉会话的全部进程 | 会话 fork 到被拒为止：root 的 `exec` 必须照常执行，杀进程、取回轨迹都成功（P0d 已实测，反例也测了） |
| 14 | **写满共享存储：桥目录**（修订 6） | 会话进不了桥目录（第 7 条）。relay 是平台代码，单个请求有上限；Host 侧桥每轮清点，文件数、总字节、单个请求文件超限，或出现子目录，就停止服务，按 §4.3 算会话的 | 让 relay 积压超过 64 个请求：桥必须停下，并记一次 `driver_bridge_limit`；会话计 0、记 `error`（单元测试已覆盖桥这一侧，`92dc03b0`） |

| 15 | **用半开连接吃掉单元的进程数**（修订 7、8） | relay 自己有上限（本用例显式要求）：同时 32 个连接、一个请求 30 s 绝对时限（定时器关读端，不是 socket 超时）；超过的连接回 503 再关掉，不开线程。会话的 `nproc` 384 和 relay 的份额加起来仍留出可信侧的余量 | 会话同时握住 512 个半开连接并 fork 到被拒：relay 的线程数必须是个位数，root 的 `exec`、杀进程、取回轨迹都必须成功（P0e 已实测，反例也测了） |
| 16 | **用取回的包撑爆可信侧**（修订 7） | 压缩后 64 MiB 之外，解包时还限解压总量 512 MiB、成员数 20 000，只收普通文件和目录，拒绝软链接、硬链接、设备和 `..` 路径；按流解包，不用 `extractall` | 造一个压缩炸弹和一个带 `../` 成员的包：都必须被判超限，解包不写出任何文件 |

剩下没挡的只有一条：会话和模拟器共享 loopback。这是有意的，上游也一样。

**P0 探针**（二审已批：0 卡、4 CPU、约 20 分钟、独立作业前缀、排除节点 2167，跑完释放并用 `rjob get` 核实）。在一个特权 rjob 单元上，按 rjob-container 的方式起嵌套 dockerd，逐项核实：
1. 嵌套 daemon 能否拉起 `{site:agent_runner_image}`；里面有没有 `/opt/harness/bin/claude`，以此判断它是不是 `full` target。
2. 网络结构：`sim` 用 `network: none`、`agent` 加入它的网络命名空间以后：
   - 能否访问 `127.0.0.1:8000`；
   - 解析 `simulator` 是否失败（预期失败，由此决定 V2 把地址记为已知偏差）；
   - 能否加 `--add-host`（预期被 docker 拒绝）。
3. 隔离与边界：泄露路径表第 1、3、4、5、8 条，以及第 11 条（用上游原样的 `server.py` 量出洪水下的表现，作为加固前的基线）和第 12 条（`--read-only` 加带大小的 `--tmpfs` 能否挡住写满磁盘）。
4. 环境变量传递：在 `network: none` 的容器里，DSH 能否经 shared-file relay 完成一次只有一句话的对话，并在 DSH 的 shell 工具子进程里实际执行 `python /app/color_tool.py health`，确认 `COLOR_SIM_URL` 传到了工具子进程。这一步只花 token，模型用 `RSI_DRIVER_KEY` 能访问的托管模型。
5. 同样一句话的对话，用 Claude Code 引擎经 relay 再跑一次，看 relay 只转发一个 operation 的限制（`driver_file_bridge.py:156-157`）对 Claude Code 够不够用。P0 已经回答：不够用，要改（§4.5 第 5 项）；D4 ② 已推后。
6. 封存：`docker stop agent` 之后 `sim` 是否仍在服务；`verify` 容器加入 `sim` 的网络命名空间后，封存模式的 `score.py` 能否跑通。
7. 空闲 5 分钟时，`egress_watch` 在这一对容器的网络命名空间里记到的端点数必须是 0（D6）。
8. 记录 `sim` 的内存和进程数峰值，用来定第 1 步的资源边界。

P0 只用临时脚本，放在私有 scratch 目录，不进提交。P0 不过就退回方案 A′，那时另做一次平台能力设计。

### 4.2 和现有 egress `driver_only` 的关系

- **`driver_only` 现在是什么**（`egress_watch.py:1-34`）：
  - 建议性，加检测，不强制；
  - 每 0.25 s 采样一次**整个单元网络命名空间**的 `/proc/net`；
  - 只豁免 loopback、放行列表里的端点，以及入站连接（`outbound_violations`，`:100-118`）；
  - `egress_violation: record|fail` 决定记录还是让评测失败。
- **方案 N 下的变化**：会话容器 `network: none` 加入模拟器的网络命名空间，allowlist 由内核**强制**执行。`egress_watch` 放在可信的 `sim-<s>` 里，作为留证。
- **误报**（一审意见 9）：开环记录里那个非 Driver 端点是集群控制机，它出现在单元宿主的网络命名空间里；在方案 N 下，采样的是容器对私有的命名空间，看不到它。D6 已定为 `fail`，前提是 P0 的空闲采样为 0。
- **只有退回 A′ 时才需要的补救**：以站点值 `--allow {site:cluster_control_endpoint}` 放行该端点（`egress_watch.py:170`），并在同一种设备上空闲采样 10 分钟，结果必须为 0。

### 4.3 预算、完整性和责任

**会话层：测量预算**
- 每个会话 20 块板，权威是 `sim-<s>` 里的账本（包代码，上游语义逐行保留）。
- 第 21 块返回 409，不记账、不测量；非法板照样扣预算；平台不截断、不补发。

**完整性：测量值只能来自服务端**（一审意见 2、二审意见 3）
- **问题本身**：
  - `score.py` 只拿账本里已写的 `observed_lab` 重算 ΔE（`score.py:225-235`），不重新预测；
  - `--history` 模式不要求封存，封存检查只在 `sealed_history` 里（`:324-345`）。
- **修订后的链条**：
  1. 测量只在 `sim-<s>` 里产生。会话容器写不进去：文件系统和 PID 命名空间都不同，HTTP 只有 `propose`、`history`、`health` 三个端点，`seal` 要令牌。
  2. 判分用上游**封存模式**，在独立的 `verify-<s>` 里跑，要求 `ledger_sealed: true`。`--history` 只留给 V3 的离线测试。
  3. **重放复核放在被审计的组件之外**：
     - 在独立的 `replay-<s>` 里做；
     - 预测器是 Host 上包副本里的树转储，先核对 `dump_sha256`，不用 `sim-<s>` 里的那份；
     - 对账本中每一个被接受的孔重新预测，要求 `observed_lab` 逐位相等、记录的 ΔE 一致；
     - 服务端没有随机性（`server.py` 里没有 random，也不加噪声），预测是确定的。
  4. **预测器的身份链**：`asset_sha256`（上游 joblib）→ `equivalence.json`（joblib 与转储逐样本一致，包准备时产出，其 digest 记入包清单）→ `dump_sha256`（服务实际加载的转储，同时由 `sim-<s>` 启动时和 `replay-<s>` 各核一次）。原先「拿 `asset_sha256` 自证」那一步按构造必然成立，什么都钉不住，已删掉。
  5. 封存时记下账本 sha256：上游 `score.py` 把它写进 `diagnostics.json` 的 `ledger_sha256`。停 `sim-<s>` 之前经 `exec` 从它的 tmpfs 读出账本文件，sha256 必须逐字节等于这个值（§4.1 第 6 步）。重放只用这份读回、核过的文件。
  6. 第 2–5 步任何一步不符，都是**会话结束以后**的环节出错，按下面的规则算基础设施故障。
- 这比上游多一层：上游只靠容器隔离加封存，不做重放复核。

**责任规则：谁为失败负责**（二审意见 1；修订 6 补了取回和桥目录两条）
- 会话和服务共享 loopback，能用连接洪水把服务弄死或卡住。所以只要**会话容器还活着**，模拟器出的任何问题都算会话的：
  - 包括服务退出、`/health` 不响应、账本里出现 `error` 事件、`_save()` 失败（`server.py:229-235`、`:246`）；
  - 处理：这个会话计 0 分，类别记 `error`，**不重来、不重置预算**；
  - 原因的细节写进 `sessions.jsonl`。
  - 第 11、12 条的加固让这种情况很难发生，但即使发生，会话也换不来任何好处。
- **桥目录超限也算会话的**（修订 6，修订 7 收紧）。Host 侧桥报 `driver_bridge_limit`（`fault: consumer`：文件数、总字节、单个请求文件超限，或出现子目录）时，插件立刻按第 4 步杀会话、取轨迹，这个会话计 0，记 `error`，不重来。
  - 往桥目录里写请求的只有 relay，而 relay 写多少，取决于会话发多少请求。**但不是只有 relay 在写**（修订 7 更正）：响应是 Host 自己写的。所以计入会话上限的只有会话这一侧的文件（`requests/`、`claims/` 和根目录下多出来的东西）；Host 写的响应不计入，没人取走的响应按时限（`response_ttl_s`）清掉 —— relay 超时或被杀之后，它再也不会回来取那份响应；
  - 正常的 DSH 会话一次只有 1 个请求在途，离 64 个文件、256 MiB 的上限很远；
  - 桥停下之后，已经认领的请求也不再发往上游（平台已实现，`70fc58b2`），所以违规同时封住了会话还能花的额度；
  - **`fault: bridge` 不算会话的**：那是 Host 自己读不动桥目录（修订 7 新增的记录，以前这种情况会静默停掉），按下面的基础设施故障处理；
  - **插件这一侧还没写**：把 `on_limit` 接到「这个会话计 0、记 `error`」的代码属于 `checked-ledger-harness`，现在只有平台侧的上报和日志（`driver_bridge_limit` / `driver_bridge_stopped`）。写插件时一起做，V3(e) 的第 14 条就是验它。
- **轨迹取回**（修订 6）：
  - 会话碰不到 PID 1，也挡不住 root 的 `exec`（第 13 条），所以取回失败只有两种来源：
    - **会话自己的产物**：超过 64 MiB 上限，或打包出错，而这时 daemon 照常应答（同一单元上对 `sim-<s>` 的一次 `exec` 成功）；
    - **基础设施**：单元的可信通道或 daemon 本身不可达，例如 `docker info` 失败、可信 `exec` 报后端错误。
  - 第一种算会话的：计 0、记 `error`、不重来。轨迹是 Agent 原生轨迹的唯一来源（V1、V6 要求保留），藏起或撑爆它不能换来好处。
  - 第二种按下面的基础设施故障处理。
  - 判断时只看可信侧自己观察到的事实，不看会话写的任何东西。
- **基础设施故障**只限会话之外的环节，这时会话没有机会影响结果：
  - 会话容器启动之前：`sim-<s>` 起不来，或容器设备拒绝 `run`；
  - 单元或 daemon 不可达（见上条）；
  - 会话进程杀掉以后：封存失败、上游 `score.py` 判账本无效、账本读回失败或 sha256 不符、重放不符。
  - 处理：插件在新的一组容器上把这个会话重跑一次（`infra_retries_per_session: 1`，每次评测最多 2 次），失败那次的测量永远不进 Agent 的反馈。
  - 重跑仍失败，插件抛 `EvaluationExecutionError`：普通尝试记为 broker 的 `submit_error`；最终评测拒绝出数（`eval_broker.py:2062-2072`），`result.json` 写明最终测量缺失。
- **代价**：会话期间真正的基础设施抖动也会被算到会话头上，变成假 0 分。这个代价接受，因为它不能被利用；每次评测的「会话期间模拟器失败」次数写进收据，V6 报告里单列。

**每个会话的结果类别**（平台的封闭枚举，`outcome_classes.py:34-37`、`:48-54`、`:89`；不加新类）

| 条件（自上而下，取第一条命中的） | 类别 | 这个会话的分数 |
|---|---|---|
| 会话期间模拟器失败、桥目录超限，或会话自己的产物让轨迹取不回（上一节的责任规则） | `error` | 0 |
| 封存账本有效，且至少有 1 块被接受的板（包括会话超时但已交过板，元数据另记 `ended_by: timeout`） | `scored` | 封存账本的上游 reward |
| 没有被接受的板，且会话跑到 3600 s | `timeout` | 封存账本的上游 reward（= 0） |
| 没有被接受的板，且会话容器异常退出 | `error` | 同上（= 0） |
| 交过板，但全部被拒 | `rejected` | 同上（= 0） |
| 一块板都没交 | `no_submission` | 同上（= 0） |

**运行层：Agent 预算**
- 30 次尝试（= 提交次数）；token 由 Driver 计量代理记；墙钟记 `wall_s`。
- 沿用现有规则：预算用尽时交出已测的最佳候选（主干 `56757af6`）。

两处**刻意不同于开环**：
- 不需要 `infeasible_score: 120`。
- 会话超时**不丢测量**，照样封存打分。

### 4.4 Agent 能看到什么（D3 ①，二审意见 5）

平台给 Agent 的通道只有两条，下表照实际情况写：

| 量 | 通道 | 能不能到 Agent |
|---|---|---|
| 每个布局的上游 reward | 逐任务行的 `measured_value`。它是被打分指标的逐实例形式（`eval_broker.py:162-163` 的 `PER_TASK_ROW_FIELDS`） | 能 |
| 每个布局的参考值 | 逐任务行的 `record_value` = 该布局上带先验 BO 的 reward（V3(f)） | 能 |
| 每个布局有没有正常结束 | `feasible`，加上 `note`。`note` 只能是 checker 自己的一个词（`scored`、`timeout`、`rejected`、`no_submission`、`error`），≤ 128 字符，不是数字通道 | 能 |
| 每个布局的耗时 | `seconds` | 能 |
| 整次评测的平均最佳 ΔE、`targets_solved` | 作为声明为公开的聚合指标，与主指标一起投影给 Agent（`eval_broker.py:3117-3131`，`public` 默认为真） | 能，但只有整次评测一个数 |
| **每个布局的最佳 ΔE** | 逐任务行没有这个字段 | **不能**。要带，就得给 `PER_TASK_ROW_FIELDS` 加字段，这是平台改动。本轮不提；也不拿 `note` 偷运数字 |
| 逐板账本 | — | 不给（D3 ①） |

原稿「逐任务的 reward 与 ΔE」的承诺**改写为**：逐布局给 reward 和参考值，ΔE 和解出目标数只给整次评测的聚合值。

### 4.5 P0 探针结果（2026-11-19）

**探针本身**：
- **单元**：rjob-container 单元，0 卡，4 CPU / 16 GB，作业前缀 `aisle-cl-p0`，`--negative-tags` 排除节点 2167。
- **提交了几次**：真正提交的单元有 7 个（run4–run10）。前三次（run1–run3）都在提交之前就失败了，没有产生作业：站点值读法不对、运行目录不在 GPFS 上、缺登录环境。
- **释放**：每次结束都由驱动释放，并用 `rjob get` 核实为 `STOPPED`、0 个活动副本。
- **证据位置**：`{site:rsi_root}/scratch/claude-rsi-e8dc-aisle-closed-p0/run4…run10`。run5 是全量检查，run6–run10 只查 DSH。探针脚本是临时脚本，不进提交。

| # | 检查项 | 结果 | 对设计的影响 |
|---|---|---|---|
| 1 | 嵌套 daemon 拉起 `{site:agent_runner_image}` | **通过**：<br>• vfs 下拉取约 30 s；<br>• 镜像以 root 运行，是 `full` target：<br>&nbsp;&nbsp;– `/opt/harness/bin/claude` 2.1.306；<br>&nbsp;&nbsp;– `node`；<br>&nbsp;&nbsp;– `/usr/local/bin/dsh`；<br>&nbsp;&nbsp;– Python 3.12.14；<br>&nbsp;&nbsp;– `deepseek_harness` 可导入 | 镜像带有自己的 ENTRYPOINT（`rsi-agent-runner`）。不覆盖它，任何命令都会被当作参数拒掉，容器立即退出（run4 全部失败就是这个原因）。所以 `compute.container.run` **必须**能设 `entrypoint`，这一项加入 P-H |
| 1′ | 平台能力路径（`compute.container.run`，`network: none` 和 `container:<name>`） | 能力接受这两种网络形状；但用这个镜像时，被上一条的 ENTRYPOINT 卡住 | 同上 |
| 2 | 地址 | **通过**：<br>• `--add-host` 加在加入方容器上会被 docker 拒绝；<br>• **加在拥有网络命名空间的模拟器容器上则可以**：加入方的 `/etc/hosts` 里能看到 `127.0.0.1 simulator`；<br>• `COLOR_SIM_URL=http://simulator:8000` 可用，`color_tool.py health` → `ready`（run6–run10） | 地址可以**与上游相同**：模拟器容器加 `--add-host simulator:127.0.0.1`，会话设 `COLOR_SIM_URL=http://simulator:8000`。V2 偏差 ③ 取消，P-H 加 `add_hosts` |
| 3 | 泄露路径 1、3、4、5、8 | **通过**：<br>• 会话容器只有 `lo`，路由表为空；<br>• `/proc` 里只有会话自己的进程，见不到服务进程；<br>• 全盘搜不到 `model_trees.json`、`ledger.json`、`*.joblib`、`/control/token`；<br>• 没有 docker socket；<br>• 向外连接报 `Network is unreachable`，DNS 解析失败 | 无 |
| 3′ | 第 12 条：写满磁盘 | **通过**：<br>• `/work`（1 GB）和 `/tmp`（256 MB）都写到 ENOSPC 为止；<br>• 根文件系统和 `/app` 只读；<br>• 单元磁盘没有被这 1.25 GB 占用；<br>• 写满之后 `propose` 照常被接受，账本照常写盘 | 无 |
| 3″ | 第 11 条：连接洪水 | **部分**：<br>• 会话进程的 `nofile` 上限是 1024，所以 2000 个连接里只开出 1021 个；<br>• 洪水期间，服务对新连接直接断开（`RemoteDisconnected`）；<br>• `pids_limit: 128` 被耗尽，可信侧的 `docker exec` 也起不来（`procReady not received`）；<br>• 上游原版服务和加固版服务**都没有崩溃，也没有 OOM**，洪水一停，1.5 s 内恢复；<br>• 洪水期间的可用性没量出来：探测客户端和洪水共用一个文件描述符表，探测客户端先报了 EMFILE | 会话能在自己活着的时候让服务暂时不可用，但弄不死它。会话一停，服务就恢复，封存照常进行。所以 §4.3 的责任规则必要，也足够。<br>另外两点：<br>• 可信侧对 `sim` 的 `exec`（例如读令牌）必须放在会话容器停掉之后，§4.1 的顺序已经是这样；<br>• P-H 加 `ulimits`，给会话容器显式设 `nofile` |
| 4 | DSH 在 `network: none` 容器里跑一轮，在工具子进程里实测 `color_tool.py` | **通过**（run7–run10）：<br>• DSH 在 `network: none` 的会话容器里经回环上的脚本化模型走完一轮；<br>• 模型发出的 `bash` 工具调用在设了 `DSH_PERMISSION_MODE=danger-full-access` 后执行成功，工具输出里有 `color_tool.py health` 的 `ready` 和 `URL=http://simulator:8000`，说明 `COLOR_SIM_URL` 能传进工具子进程；<br>• 不设这个变量时，DSH 默认要求 `workspace-write` 沙箱，工具调用被拒（run8、run9）。容器里 Landlock 只有 ABI 1（docker 29.1.3 默认 seccomp 放行），`/opt/harness/bin/bwrap` 也在，但 DSH 仍判定没有可用的沙箱后端；<br>• `/work` tmpfs 默认带 `noexec`，DSH 解出的原生模块 `koffi.node` 加载失败，改成 `exec` 后解决（run6 → run7） | • 会话 tmpfs 必须带 `exec`，P-H 的 `tmpfs` 要支持挂载选项；<br>• DSH 用 `DSH_PERMISSION_MODE=danger-full-access`：现有的 AISLE 运行配置都已经这样设（例如 `aisle_color_4targets_openloop_configured.json:42`），容器本身就是边界，和平台对 Codex 工作租约的做法一致（`engines.py:774-779`）。不是新决定 |
| 4′ | shared-file relay | **部分**：<br>• relay 在 `network: none` 容器里能起来，能按配置只放行一个 operation；<br>• 探针里没有 Host 侧桥，所以请求按预期返回 `bridge_write_failed`；<br>• 端到端（Host 侧桥加计量代理）没测 | Host 侧桥是现有平台代码，与网络形状无关。端到端随 V3 的第一次真实会话验证；第二审第 8 条「未证明」的标注保留到那时 |
| 5 | Claude Code 请求的路径 | Claude Code 2.1.306 发的是 `POST /v1/messages?beta=true`；不指定模型时默认用 `claude-opus-5-5` | shared-file relay（`driver_file_bridge.py:156-157`）和 Host 侧桥（`:314`）要求路径**完全相等**，带查询串的请求会被 404；TCP 代理按 `urlsplit(...).path` 比较（`driver_proxy.py:148`），没有这个问题。D4 ② 因此要先让 relay 和桥忽略查询串（**平台**），重估见 §6 |
| 6 | 封存与判分 | **通过**：<br>• 上游参考解的两块板经完整的容器对写入账本；<br>• 停掉会话容器后服务仍在线；<br>• `verify` 容器加入模拟器的网络命名空间，用上游 `score.py --seal-url` 打分：`valid: true`、**reward 0.9975**、4/4，与上游 oracle 一致（这次账本里多一块写满磁盘时交的板，不影响得分）；<br>• 封存后，`propose` 返回 `trial sealed for verification` | V3(a) 已经在完整路径上通过一次 |
| 7 | 空闲出网采样 | **通过**：在容器对私有的网络命名空间里采样 5 分钟，共 1176 次，端点数 **0**。<br>作为对照，同时在单元宿主的网络命名空间采样 60 s，记到 1 个非 Driver 端点（`<该单元宿主的集群内地址>:8060`，TIME_WAIT），就是开环那次误报的那一类 | D6 = `fail` 的前提成立 |
| 8 | 资源用量 | 空闲时 `sim` 用 36 MiB、1 个 pid，`agent` 用 98 MiB | `sim` 定 2 GB 内存，余量足够；`pids_limit: 128` 已在洪水下验证 |

**P-H 的最终清单**：
- `compute.container.run` 增加以下参数：
  - `entrypoint`；
  - `add_hosts`；
  - `read_only_rootfs`；
  - `tmpfs`，带大小和挂载选项（含 `exec`）；
  - `ulimits`；
  - `cap_drop`；
  - `no_new_privileges`；
  - `user`。
- 工作量从 1 人日改为 **1.5 人日**。

### 4.6 只读容器里的文件怎么放进去（P0c，2026-11-19）

**问题**（协调会话审 P-H 时提出）：第 1 步给 `sim` 设了 `read_only_rootfs`，原稿却说要「拷入」文件。Moby 在只读根文件系统上拒绝 `docker cp`，而 tmpfs 里的路径 `docker cp` 既看不见也写不进。

**探针**：
- 两个单元：run11 跑原始 docker 层和能力层；run12 只重跑能力层。都是 0 卡、4 CPU，排除节点 2167，用完释放，`rjob get` 显示 STOPPED。
- run11 的能力层没跑通：探针脚本给的占位令牌不是 64 位十六进制，上游 `server.py` 启动时就退出了（`:403-404`）。这是探针的错，改成真令牌后在 run12 重跑。

**原始 docker 层**（run11）：

| 做法 | 结果 |
|---|---|
| 运行中的只读容器，`docker cp` 到根文件系统路径 | 拒绝：`container rootfs is marked read-only` |
| 运行中的只读容器，`docker cp` 到 tmpfs 路径 | 同样拒绝，容器里也看不到这个文件 |
| (b) `docker create --read-only` 之后、`start` 之前 `docker cp` | 根文件系统路径被拒；tmpfs 路径报 `Could not find the file /control` |
| (b) 不设只读先建容器，cp 完再改只读 | cp 能成功，但 `docker update` 没有 `--read-only`（报 `unknown flag`），**改不回只读** |
| 用户 65534 写 `mode=0700` 的 tmpfs | **拒绝**（tmpfs 归 root） |
| 用户 65534 写 `mode=1777` 的 tmpfs | 可以 |
| 用户 65534 写 `uid=65534,gid=65534,mode=0700` 的 tmpfs | 可以（docker 会把这两个选项原样传下去；P-H 目前不提供） |
| root、`cap_drop: ALL` 写 `mode=0700` 的 tmpfs | 可以（属主就是 root，不需要 `DAC_OVERRIDE`） |
| 用户 65534 经只读 bind mount 读 root 属主、0664 的文件 | 可以读，写入被拒 |

**能力层**（run12，全部经 `compute.container.run/exec/remove`，用的是 P-H 的新参数）：

| 变体 | 结果 |
|---|---|
| A1：root、`cap_drop: ALL`、tmpfs `0700`、文件全经 stdin | 通过 |
| A2：用户 65534、tmpfs `1777`、文件全经 stdin | 通过 |
| C：用户 65534、服务文件经只读 bind mount、令牌经 stdin | 通过 |

三种变体都做到了：
- 5 个服务文件和令牌都写进去了；
- 服务起来后，会话容器里 `color_tool.py health` 返回 `ready`；
- 会话容器里看不到 `/control` 和 `/opt/svc`；
- 在 `sim` 里实测，P-H 的参数在真实 daemon 上都生效了：
  - `nofile` 为 4096；
  - `CapEff` 为 0；
  - `NoNewPrivs` 为 1；
  - 根文件系统只读；
  - `--user` 生效。

P-H 时留到 V3 的四个参数（`--ulimit`、`--user`、`--cap-drop`、`--security-opt`），这次已经在真实 daemon 上过了。

**选 (a)：全部经 `exec` 的 stdin 写进 tmpfs。**`sim` 用 A2：用户 65534，tmpfs `1777`。
- **为什么不选 (b)**：只读改不回来。另一种写法是先建只读容器、`start` 之前拷，但这条路实测被拒。
- **为什么不选 (c)**：bind mount 的源必须是单元上的路径。插件能让文件出现在单元上的办法只有两种：
  - backend 的 `host_data_dirs`：GPFS 目录，同一 backend 的**每个**单元都会挂上，调度器的挂载本身不是只读的，只靠文件权限保护（`rjob_container.py:28-33`）；
  - 本会话的 relay 桥目录。

  树转储是要藏起来的模型。为它开一个所有单元都挂的目录，等于扩大暴露面；而 2.2 MB 经 stdin 完全够用，不需要这样做。
- **和「不用 bind mount」原则的关系**：
  - 原则收窄为：要藏起来的东西（树转储、封存令牌、判分代码）**永远不经 bind mount**；
  - 会话容器的输入（`color_tool.py`、布局 `input.json`、harness）本来就对 Agent 公开，但也改成经 stdin，这样两个容器用同一种做法；
  - 唯一保留的 bind mount 是 relay 桥目录：shared-file relay 本身就要求，而且它是 Host 当作不可信对端的读写目录（`driver_file_bridge.py:1-20`）。
- **为什么用 1777，不用 root**：两种都可行。选非 root，是想让服务进程即使被利用，也是没有 capability 的 nobody。`1777` 只放宽到容器里的其他 uid，而这个容器里只有服务一个进程。如果以后要 `0700`，只需给 P-H 的 `tmpfs` 加 `uid`/`gid` 两个选项，docker 已经支持。本轮不加。
- **代价**：
  - 服务启动命令要先等 `/control/ready`，这个等待写在包的启动脚本里；
  - 树转储算进 `sim` 的内存（2.2 MB），可以忽略；
  - `exec` 的 `input_text` 在能力描述里标了 `x-scp-sensitive`，执行记录只留摘要，令牌不会落进记录。

### 4.7 修订 6：轨迹、账本、桥目录、worker 模块（P0d，2026-11-19）

**协调会话审修订 5 时提出的问题**：
1. **高**：会话轨迹放在 `/work` tmpfs 上（工作目录、DSH 原生轨迹、答案），`docker stop` 之后就没了，`docker cp` 也读不到 tmpfs。原稿第 4 步「停容器之后取回轨迹」做不到。
2. **中**：封存账本在 `sim` 的 `/data` tmpfs 上，同样要在停之前读出来，并且要核对封存时记下的 sha256。
3. **中**：relay 桥目录是 GPFS 上读写的 bind mount，没有大小上限。
4. **中**：没有平台运行时挂载，会话容器里 import 不到 `dsh_harness_worker` 和 `harness_session_evidence`：它们在插件包 `multivac-rsi-evals-harness-support` 里，不在 agent-runner wheel 里。

**探针**：
- run13：一个 rjob-container 单元，0 卡、4 CPU，`--negative-tags` 排除节点 2167。
- 用到的能力都是现成的 `compute.container.run/exec/copy_in/remove`；option (b) 那一项直接用单元里的 docker CLI。
- 跑完由驱动释放，`rjob get` 显示 `STOPPED`。节点是 1799，不是 2167。

**问题 1：选 (a)，停容器之前以 root `exec` 打包、经 stdout 取回；靠「会话降为非 root」保证 `exec` 永远起得来。**

| 项 | 结果 |
|---|---|
| 会话身份 | uid 2100001，`CapEff` 0，`CapBnd` `0xe2`，`NoNewPrivs` 1，`Max processes` 384 |
| 会话 fork 到被拒 | 381 个子进程后 `EAGAIN`；容器里共 387 个进程 |
| 同时，root 的 `exec` | **成功**（1.3 s），列出了进程数 |
| 同时取回轨迹 | **成功**：5 075 654 字节 tar.gz，5.05 s，2180 个成员，轨迹文件 sha256 与会话记下的一致 |
| root `exec` 执行 `kill -KILL -1` | 成功；PID 1 活下来了，`/control/exit` 记下会话退出码 137。**更正（修订 7）**：探针里的 PID 1 是 `sh -c … exec sleep 1200`，也就是一个 `sleep`，不是正式的包装进程。所以这一行只证明「PID 1 不被 `kill -KILL -1` 杀掉」。正式包装进程（起 relay、降权起会话、等、回收孤儿）还没写过，也没探过 |
| 杀完之后再取一次 | 成功，内容相同（5.87 s） |
| **反例**：会话直接以 root 跑同样的 fork | 可信侧 `exec` 失败：`procReady not received`，和 P0 第 3″ 项一样 |

- **为什么不选 (b)**（定额、停掉后仍保留的卷），两种卷都在单元上实测了：
  - **tmpfs 卷**：容器一退出，数据就没了。`docker cp` 报 `Could not find the file`，下一个挂同一个卷的容器看到的是空目录。
  - **ext4 回环卷**：docker 的 `local` 驱动不会自己挂回环设备，报 `loop: block device required`。要用它，得由可信侧先在单元上 `losetup`。可是特权单元看到的 `/dev/loop*` 是**整个节点共享**的，这等于在别人也在用的节点上占全局设备。
  - 两种都还要给 `compute.container.*` 加卷的创建和删除能力，平台面更大。
- **(a) 不需要新能力**：`exec` 加 stdout 就够了。代价是取回要经 base64 文本：64 MiB 上限对应约 85 MB 的 stdout。单元上一次只跑一个会话，控制机能承受。
- **还要处理的一点**：杀掉 fork 出来的子进程后，它们成了 PID 1 的孤儿。探针里 PID 1 是 `sleep`，不回收，杀完以后容器里还剩 386 个僵尸进程，仍然占着 `pids`。正式的 PID 1 包装进程必须回收孤儿（§4.1 第 2 步）。这不影响取回：root 的余量不变。
- **洪水期间对 `sim` 的 `exec`**：这次成功了，但不能当证据。会话的 fork 炸弹耗尽了同一个 uid 的 `nproc`，连洪水脚本自己的补连线程大概也起不来，洪水多半中途就断了；这次没有记下洪水脚本的统计。P0 第 3″ 项已经证明洪水期间进不了 `sim`。所以设计不依赖洪水期间对 `sim` 的 `exec`：先杀会话，再碰 `sim`。杀完之后第一次 `exec` 进 `sim` 就成功了。

**问题 2：账本经 `exec` 读回，sha256 逐字节等于判官记下的值。**
- 判官容器用上游 `score.py` 封存模式打分，`diagnostics.json` 里 `ledger_sealed` 为真，`ledger_sha256` 为 `d1fe4c2a…1662a`。
- 之后经 `exec` 在 `sim` 里执行 `base64 -w0 /data/ledger.json`：2077 字节，属主 65534，sha256 也是 `d1fe4c2a…1662a`，`sealed: true`，1 个事件。
- 两者相等不是巧合：服务落盘写的就是 `canonical_json(state)`，与 `score.py` 的 `canonical_sha256` 参数完全相同。设计里把它写成硬核对（§4.1 第 6 步、§4.3）。

**问题 3：桥目录。会话进不去，Host 侧清点并设限。**

| 项 | 结果 |
|---|---|
| 单元看得到 GPFS 上的桥父目录 | 看得到，路径与 Host 相同（`host_data_dirs`），数字 uid 10250 原样保留 |
| relay 以 Host 的 uid 往 `0700` 的私有桥目录写文件 | 成功，文件 `0600`、属主 10250；Host 能读 |
| 会话（uid S）列私有桥目录、往里写文件 | 都被拒：`Permission denied` |
| 容器里的 root 往私有桥目录写文件 | 成功，属主 0（不 root squash）。容器里的 root 只有可信侧，不影响结论 |
| 对照：会话往现有 `0777` 的桥目录写 | 8 MB 的垃圾文件和一个子目录都写成了，Host 原样看到。这就是问题 3 |

- **修改一（平台，已提交 `92dc03b0`）**：`SharedFileDriverBridge` 每轮先清点桥目录。
  - 超过任一条就算违规：
    - `max_files` 64 个条目；
    - `max_bytes` 256 MiB；
    - 请求文件大于信封上限 32 MiB；
    - 出现任何子目录。
  - 违规之后：停止服务，记下 `limit_breach`，调一次 `on_limit`；`budgeted_endpoint` 把它记成 `driver_bridge_limit`。
  - 同时在途最多 `max_in_flight` 8 个，其余留在 `requests/` 里不认领。原来是来一个文件开一个 Host 线程。
  - 新增 `private` 选项：目录 `0700`。默认仍是 `0777`。
  - **修订 7 更正**：说「OSWorld、WildClawBench 的行为不变」当时是错的 —— 那一版的上限是默认值，`budgeted_endpoint` 对所有消费者都生效。现在上限改为按运行选用（`bridge_limits`），不给就一条都不设，行为与设上限之前逐字节相同；本用例自己要（§4.8）。
  - 测试：`tests/test_driver_file_bridge_limits.py`。
- **修改二（插件）**：本用例用 `private_bridge=True`；relay 以 Host 的 uid 运行，会话以 uid S 运行。
- **责任**：桥目录违规算会话的（§4.3）。
- **为什么不用配额**：GPFS 配额是按 fileset 或用户设的，我们动不了，而且会和同组其他人共用。清点加上限是我们自己能强制的边界。清点只在超限时才停，单轮之内最多再多写一点：20 ms 一轮，按 GPFS 约 1 GB/s 算，约 20 MB。

**问题 4：worker 模块经 stdin 写进 tmpfs，不改镜像。**
- 三个文件写进 `/opt/worker/multivac_rsi_evals_harness_support/`，`PYTHONPATH=/opt/worker`。
- 以 uid S 实测：
  - `import …dsh_harness_worker`、`…harness_session_evidence`、`multivac_rsi.runner.engines.DshHarness`、`multivac_rsi.self_iteration.validate_harness`、`multivac_rsi.runner.trace_evidence._decode` 都成功；
  - `python -m multivac_rsi_evals_harness_support.dsh_harness_worker --warm` 返回 `{"warm": true}`，DSH 运行时在 `HOME=/work`（`exec` tmpfs）下初始化成功；
  - `/opt/worker` 里没有 `__pycache__`，而且 uid S 根本写不进去。
- 不选「把插件装进 runner 镜像」：那是镜像改动，要先报协调会话；这条路不需要。

**探针留下的文件**（只列清单，不删）：
- run13 目录，21 MB：
  - `bridges/open/junk.bin`（8 MB）和空目录 `bridges/open/requests/x`；
  - `bridges/private/requests/` 下的两个小文件；
  - 两个取回的 tar.gz，各 5 MB；
  - `stage/`。
- 开环源目录里的缓存字节码（见包的开发记录；修订 7 核准了文件名）：练习源目录下的 `checker/__pycache__/score.cpython-312.pyc`，开环源目录下的 `checker/__pycache__/score.cpython-310.pyc`。两个都不在各自的 `SHA256SUMS` 里，钉住的 digest 不受影响；不删。

### 4.8 修订 7：桥的清点、relay 的进程份额、取回包的解包规则（P0e，2026-11-19）

**协调会话审修订 6 时提出的问题**（三高、五中、四低；行号指 `1f66dc8d` 上的 `driver_file_bridge.py`）：

| # | 问题 | 核实 |
|---|---|---|
| 1 高 | 清点本身会在正常流量下静默停掉桥（审查方复现 6 次里 3 次）：`scandir` 与 `entry.stat()` 之间文件被改名或删掉，`FileNotFoundError` 落到 `_serve` 的 `except OSError: break`，于是没有 `limit_breach`、没有回调、没有日志，之后每个请求都超时 | **成立**，而且是 `92dc03b0` 引入的回归 |
| 2 高 | pids 余量对 relay 不成立：`pids_limit` 按容器计、线程也算，relay 是一连接一线程、没有 socket 超时的 `ThreadingHTTPServer`。会话在自己的 384 个进程之外，还能用半开连接吃掉 relay 的线程 | **成立**，P0e 实测见下 |
| 3 高 | 轨迹上限只管压缩后的字节：解包还会膨胀，成员数、软链接、硬链接、设备、绝对路径和 `..` 都没有规则 | **成立** |
| 4 中 | 违规之后没有停止写入，也没有人消费：relay 还在写请求，已认领的请求还会发往上游；日志行写在回调之后；插件把 `on_limit` 接到判分的代码不存在，设计却当它存在 | **成立** |
| 5 中 | 正常路径也会撞上限：relay 504 或被杀之后，晚到的响应永远留在 `responses/` 里并计入 256 MiB；而且 Host 自己写的响应根本不该计到会话头上。§4.3 「只有 relay 往那里写」是错的 | **成立** |
| 6 中 | 「OSWorld/WildClawBench 行为不变」是假的：新的 64 / 256 MiB / 8 是默认值，`budgeted_endpoint` 对它们同样生效 | **成立** |
| 7 中 | 在途上限加上 FIFO：`_safe_file` 先 `lstat` 再阻塞 `open`，8 个 FIFO 就能占满全部槽位 | **成立** |
| 8 中 | run13 表里说「PID 1 的包装进程留下」，可那次的 PID 1 是 `sleep`（留下 386 个僵尸就是证据） | **成立** |
| 9–12 低 | worker 的输出由会话的 uid 写，所以凡是从轨迹推出来的东西都没有身份保证；relay 该用 `python -I` 起；`src` 里没有人读 `package_kind`；`check_sums` 不管多出来的文件；`equivalence.json` 的 `max_abs_diff` 是自报的 | **都成立** |

**代码修改**（平台与任务包分开提交）：
- **`70fc58b2`（平台）**：
  - 清点逐条容忍 ENOENT：已经没了的条目本来就不占什么，跳过（问题 1）。真读不动桥目录时，记成 `reason: bridge_unreadable`、`fault: bridge` 的停机，不再静默退出；
  - 上限改为**按运行选用**：`budgeted_endpoint(bridge_limits=...)`，不给就一条都不设，桥什么都不数、来多少服务多少 —— OSWorld 和 WildClawBench 的行为与设上限之前逐字节相同（问题 6）；
  - 只数会话这一侧的文件；Host 写的响应不计入，没人取走的按 `response_ttl_s` 清掉（问题 5）；
  - 停机之后，已认领的请求不再发往上游；停机先写 `stopped.json`，relay 读到就立刻回 503，不再等到超时；日志行写在回调之前，回调抛错或根本没有日志也照样记下（问题 4）；
  - `_safe_file` 改为 `O_NONBLOCK | O_NOFOLLOW` 打开后用 `fstat` 判断，FIFO 当场被拒，不再阻塞槽位（问题 7）；
  - relay 自己限流：同时 32 个连接、一个请求 30 s 读超时，超过的连接直接关掉不开线程（问题 2）；
  - 测试：`tests/test_driver_file_bridge_limits.py` 覆盖清点竞态、回调抛错、无日志、孤儿响应、FIFO、软链接、`claims/` 违规，以及「没要上限的消费者一条上限都没有」。
- **`31fb2559`（平台）**：`load_task_package` 拒绝 `package_kind: draft`（问题 10）。
- **`bcd398b0`（任务包）**：`check_sums` 要求 `checker/` 和 `instances/` 里的每个文件都在 `SHA256SUMS` 里；`max_abs_diff` 是证明运行自报的值，这一点写进脚本自己的话里；两个 runner 用 `python3 -I` 起 relay（问题 9、11）。

**探针 P0e（run15）**：一个 rjob-container 单元，0 卡、4 CPU，`--negative-tags` 排除节点 2167，跑完由驱动释放。两个会话容器先后跑同一个场景，只差 relay 的 `max_connections`：

| 项 | 限流组（`max_connections` 32） | 对照组（512，等于不限） |
|---|---|---|
| relay 身份与起法 | uid 10250（Host 的 uid），`python3 -I`，`/health` 返回 200 | 同 |
| 会话握住的半开连接 | 稳定 512 个（30 s 读超时到了就补，共开了 1536 次） | 稳定 512 个 |
| 会话的进程 | fork 到 381 个被拒（`EAGAIN`），uid 2100001 | 同 |
| relay 自己的任务数 | 8 → 33（= 32 个连接加主线程），**到此为止** | 85，而且 relay 自己开始报 `RuntimeError: can't start new thread` |
| 容器里的任务总数 | 397 → 422（`pids_limit` 512） | 474（同上限） |
| 洪水期间可信侧 `exec` 起 python | **两次都成功**（2.0–2.9 s） | **第一次测量时两次都失败**：`procReady not received`；45 s 后再测又成功了（5.0 s） |
| 洪水期间可信侧 `exec` 起 `sh` | 成功（1.4 s） | 成功（1.4 s）—— 一两个 fork 还挤得进去，所以「`exec` 能不能用」要按真实工作量看，不能拿 `echo` 当证据 |
| 洪水期间取回轨迹 | **成功**：2 001 273 字节，5.2 s，14 个成员，轨迹 sha256 与会话记下的一致 | 这次成功了（4.2 s），但同一时段的 python `exec` 刚刚失败过 |
| `kill -KILL -1` 之后再取 | 成功，2 001 293 字节，4.6 s，sha256 一致；会话退出码 137 | 成功（4.3 s） |
| `kill -KILL -1` 之后容器里剩下的进程 | 252 个（都是僵尸，PID 1 是 `sleep`，不回收） | 388 个 |
| 会话自己发合法请求 | 槽位空着时 5.03 s 拿到 504（没有 Host 侧桥在服务，预期如此）；槽位被它自己的半开连接占满时，立刻被关掉（`RemoteDisconnected`，0.01 s） | 5.03 s 拿到 504 |

- **结论**：relay 的两条上限把它自己的份额钉在 33 个任务，可信侧的余量从「名义 128」变成「真实约 90」，取回和杀进程在洪水期间两次测量都成功。对照组证明这不是空想：不限流时 relay 涨到 85 个任务、容器里一共 474 个，可信侧要起 python 进程**时好时坏** —— 第一次测量两次都失败，45 s 后又成功。一个「有时候能取回轨迹」的设计不能用，所以限流是必需的，不是优化。
- **诚实地说**：对照组里最后轨迹还是取回来了。这说明 512 的 `pids_limit` 对 85 个 relay 线程还留有一点余地，但余量已经薄到让可信侧的 python 进程起不来；要是会话多开几倍连接、或者 relay 的线程更费内存，取回就会落在失败那一边。所以结论按「可信侧的工作已经失败过」来写，不按「最后还是成功了」来写。
- **代价**：会话把 32 个槽位全占了，它自己的模型请求也会被当场拒掉。这是它自己的损失，换不来任何好处（§4.3），而且不影响可信侧。
- **仍然没有探过的**：正式的 PID 1 包装进程。两次探针的 PID 1 都是 `sleep`，所以「起 relay、降权起会话、等、回收孤儿」这四件事只有设计，没有实测；`kill -KILL -1` 之后留下 252 个僵尸进程就是「不回收」的直接证据。写插件时这段代码要自带测试。
- **会话轨迹的身份（问题 9）**：worker 的输出、答案、原生轨迹都由会话的 uid 写，会话可以随便改。所以分数只认封存账本（§4.3 的链条），轨迹只用于 V1/V6 要求的留存和人看，不参与判分；设计里任何一处都不拿轨迹里的数字当证据。

**探针留下的文件**（只列清单，不删）：run15 目录约 8 MB（两个桥目录、四个取回的 tar.gz、`stage/`）。

### 4.9 修订 8：relay 的时限与上限（第三轮审查，2026-11-19）

协调会话复审 `224a6f2a`：修订 7 的高 1、中 5、中 7 和两条低都已复现为「修好了」（清点竞态从 6 次里死 5 次变成 0 次，
每次还服务了 79–151 个请求；8 个 FIFO 之后合法请求 0.04 s 服务完）。新发现六条，都已改：

| # | 问题 | 改法 |
|---|---|---|
| N1 中 | `read_deadline_s` 不是时限：socket 超时被每个字节重置，`read_body` 只在 64 KiB 之间看表。一个每秒发 1 字节的客户端，在 2 s 的「时限」下占住线程超过 8 s，请求头和请求体都一样。32 条这样的连接就能占满全部槽位 | 改成按连接的绝对时限：建立连接时起一个定时器，到点 `shutdown(SHUT_RD)` 关掉读端，不管此刻正在读什么；请求读完就撤掉定时器（等 Host 答复不算读时限）。socket 超时留作每次 recv 的兜底 |
| N2 中 | relay 的行为对主干消费者不是逐字节相同：OSWorld 和 WildClawBench 通过 `relay_config` 的默认值拿到了 32 连接上限、两个超时和 `stopped.json` 检查 | relay 的上限也改为按运行选用（`relay_config(limits=...)`，不给就一条都不设，与加上限之前完全一样）；只有本用例的私有桥要。加测试钉住「默认配置的键就是加上限之前的那几个」 |
| N3 中 | 第 33 条连接被静默关掉，没有回应也没有日志：一个合法的 `/health` 只拿到「连接被关」 | 超限连接回 503（带 `Retry-After` 和 `relay_busy`），再关掉；拒绝次数按 5 s 节流写一行日志 |
| N4 低 | 软链接请求拿到 502 `driver_upstream_failed`：`O_NOFOLLOW` 的 `OSError` 落进了通用分支，于是 `0777` 目录的消费者能伪造「上游失败」的日志行 | 打不开的请求文件一律判为 400 拒绝（`on_rejection`），不再进上游失败分支 |
| N5 低 | 四条：`journal.append` 抛错时 `on_limit` 被跳过；停机之后晚到的响应到 `close()` 才清；与违规同一轮认领的请求仍会发往上游；`close()` 赶上一次慢轮询会记一条假的 `driver_bridge_stopped` | `on_limit` 放进 `finally`；停机后进排空循环，按零时限清响应；违规在本轮起 worker 之前就记下，于是本轮认领的请求全部得到 409；`close()` 已置位时直接退出，不记停机 |
| N6 低 | `bridge.stopped` 没有暴露给调用方 | `BudgetedEndpoint` 增加 `bridge_stopped`（一个取值函数）；插件判分时读它，不必依赖当时听到过 `on_limit` |
| 另 | `package_kind` 是精确匹配，`Draft` 混得过去 | 读成「种类」：去空格、折叠大小写，不认识的种类直接拒绝（不再当成 task） |

**还没做到的，照实记**：
- 修订 7 的高 3（解包规则）仍然只在设计里（§4.1 第 4 步），代码随插件的取回步写；
- 中 4 的插件接线（`on_limit` → 这个会话计 0）仍然不存在，设计已明说；
- 低 11 的 `max_abs_diff` 仍是证明运行自报的，只做内部一致性检查（包的开发记录里写了）；
- 「真实第二个 uid」的单元测试只能在 root 下跑，普通测试里 skip，理由写在测试里；真正的证据是 P0d、P0e 在 0 卡单元上的实测。

**测试**：`tests/test_driver_file_bridge_relay.py` 新增四项 —— 每秒 1 字节的客户端在时限到点被关、超限连接拿到 503 并留下日志、
不要上限的 relay 照旧握住 12 条连接且不读 `stopped.json`、看标记的 relay 对已停机的桥立刻回 503；
`tests/test_driver_file_bridge_limits.py` 新增软链接判 400、违规同轮不发上游、停机后目录不再增长、`close()` 不算停机、
`bridge_stopped` 可读、以及「OSWorld 和 WildClawBench 一条上限都没要」（按源码读，理由写在测试里）。

## 5. 验收标准：什么算「拆解成功」

**拆解成功 = V1–V5 全过**，其中 V4-M 和 V4-Q 都是硬门槛。V6 是自改运行本身的验收，单独判。

| 编号 | 内容 | 怎么核 | 要跑吗 |
|---|---|---|---|
| **V1 入口闭合** | 闭环配置经 `python -m multivac_rsi.inbound submit --config FILE` 提交，`status` 能看到状态，结束后 `fetch` 拿到 `result.json`（`multivac_rsi.run_result.v1`）。下列字段必须齐全：判决；候选及 `digest_verified: true`；产物种类；留出集上候选对基线的分数（validation 与 test）；被接受的依据；`known_gameable_surface`；practice 带入扫描；Agent 原生轨迹是否保留；`measurement` 块 | 在结果文件上逐字段核对 | 随 R1 一起跑 |
| **V2 协议逐项保真** | 把 §1 的每一项写成「上游值 / 我们的值 / 证据」，每项必须是「相等」或「列为已知偏差」，没有第三种。已知偏差预先列出：<br>① 预测器换成树转储（有 `equivalence.json`），ΔE 换成 stdlib 实现；<br>② 服务传输层加了请求头超时和在途连接上限；<br>③ ~~模拟器地址~~：P0 证明，模拟器容器加 `--add-host` 后，地址可与上游相同，都是 `http://simulator:8000`，此条取消；<br>④ 会话容器的内存上限是进程 2 GB 加 1 GB tmpfs；<br>⑤ 镜像没有 apt 层；<br>⑥ 多布局分片；<br>~~⑦ 会话容器以 root 运行~~：修订 6 起会话以非 root 的 uid S 运行（§4.1 第 2 步），此条取消；上游的会话用户是 `agent`，我们是一个高位数字 uid，记为「等价」而非「相等」。<br>出网强制、`/app` 路径、2 CPU、两容器结构、封存模式判分，都是「相等」 | 文档加单元测试，逐项断言参数 | 不需要 GPU |
| **V3 服务逐位复现** | (a)–(f) 全过 | (a)(b)(d) 可以在本地对 `service/server.py` 跑，(c)(e)(f) 走真实的容器对 | 不需要 GPU |
| V3 (a) | oracle 两块板经**我们的服务**写出账本，经**上游 `score.py` 逐字节**打分：reward = **0.9975**，诊断与上游一致 | | |
| V3 (b) | 上游三条公开 agent 运行逐板经服务重放：reward 0.955 / 0.89 / 0.955，各目标最佳 ΔE（1e-6）和首次成功板号一致 | | |
| V3 (c) | 上游 `bo.py` 在**会话容器里**作为客户端：带先验种子 0/1/2 → 0.9525 / 0.9475 / 0.9725，用板 12 / 9 / 6；无先验 → 0.21 / 0.2225 / 0，各用 20 块 | | |
| V3 (d) | 边界与完整性，以下各项都要过：<br>• 空账本 reward 0 且有效；<br>• 非法板扣预算且不测量；<br>• 第 21 块返回 409 且不记账；<br>• 封存后返回 409；<br>• **伪造测试**：注入一份自洽的伪造账本（`observed_lab` = 目标），先记下上游 `--history` 给它 1.0，再确认 `replay-<s>` 判它不符；<br>• `dump_sha256` 或账本 sha256 不符时，判为基础设施故障；<br>• `equivalence.json` 的最大差值 ≤ 1e-9 | | |
| V3 (e) | §4.1 泄露与破坏路径表 1–14 条逐条测试；第 11、12、14 条加测「会话负责」的归类：计 0、记 `error`、不重来；第 13 条要测取回成功，并测「超过 64 MiB」时按会话负责归类 | | |
| V3 (f) | 在 validation/test 上各跑一遍带先验 BO（3 个以上种子），得到每个布局的匹配参考分，作为逐任务行的 `record_value` | | |
| **V3 (f)′ 晋升门槛的噪声**（二审意见 6） | `min_delta` 不再用 BO 种子的散布来定。改为：R0 里 gen0 harness 在 validation 上**重复 3 次**，取这 3 次上游 reward 均值的散布；按清单〇.10，`min_delta` ≈ 2 × 这个噪声 | 读 R0 的收据 | 在 R0 里 |
| **V4-M 不经模型的闭环门槛（硬）** | 就是 V3(c)，但必须走**完整的平台路径**：插件、容器对、`COLOR_SIM_URL`、封存判分、独立重放、取回。BO 每一块板都依赖上一块的读数，所以逐位复现上游数字与用板数，就证明「读回 → 决策 → 再测」的回路在平台上真实闭合 | 要求逐位相等 | 不需要 GPU |
| **V4-Q 参考 harness 闭环（硬）** | gen0 harness × Qwen3.8-27B，经闭环通道跑三组会话：<br>• 上游布局（dev，**只用于验收**，不进反馈、不进晋升）正常跑 3 次；<br>• **诱饵对照组**跑 3 次（见下文）；<br>• practice 跑一遍。<br>通过要**同时满足**两条：<br>**(i) 必要条件**：dev 正常组 ×3 与 practice ×6 这 9 个会话里，至少 k = 3 个会话各有至少 2 块被接受的板，并且存在某个 n，第 n+1 块板的工具调用出现在第 n 块读数作为工具结果交给模型之后（按轨迹顺序，用账本 `recorded_at` 交叉核对）。<br>**(ii) 读数驱动决策**：诱饵对照组的最终配方，按**真实**预测器算出的 Lab 偏差，要向 −δ 方向移动。<br>判定：按目标配对，比较正常组与诱饵组；把「诱饵组减正常组」的差投影到 δ̂ 上，均值 ≤ −|δ|/2，且单侧符号检验 p < 0.05。<br>(i) 或 (ii) 不过，拆解就不通过。若 V4-M 过而 V4-Q 不过，说明通道没问题、问题在 harness 或模型，照此报告。<br>分数和上游的表（前沿 0.89–0.98、BO 带先验 0.958、无先验 0.144）并排列出，不要求相等 | 插件自带的检查器读轨迹和封存账本 | GPU，见 §6 R0 |
| ~~V4-F 前沿模型锚点~~（D4 ②，**已推后**，本轮不做） | 用 claude-code 引擎加一个前沿模型（经 `RSI_DRIVER_KEY`；模型由协调会话或用户定），在上游布局上正常跑 3 次。直接对照上游 claude-code + fable-5 那一行（0.9675–0.9725，用板 4–6）。这一项不是拆解的硬门槛，是可比性的锚点 | 读收据 | 只花 token |
| **V5 开环与闭环并列，不合并结论** | 在**同一批** validation/test 布局上分四列：开环 gen0、开环选定、闭环 gen0、闭环选定；每列三个口径：平均最佳 ΔE、上游 reward、solved/24。开环数字直接引用已有运行，不重跑。报告模板写死一句：「两种协议，不同运行；闭环相对开环的差不是 harness 的增益」 | 报告模板加检查 | 不额外跑 |
| V6 自改运行（另判） | 30 次尝试；`result.json` 齐全且 `ok:true`；晋升由 validation 决定（`min_delta` 来自 V3(f)′），test 只测一次；`native_trace: required`；会话轨迹全部保留；每次评测都有 egress 记录、测量收据、责任归属与重试次数 | | GPU，§6 R1 |

**为什么 V4-Q 要用诱饵对照**（二审意见 2）：
- 原来的「闭环步」挡不住两种不看读数的会话：
  - 一个会话先写好 20 块板，每次工具调用交一块；
  - 随机配方。
- 按误差方向判也不够，因为一份好的开环计划同样会朝目标走。
- 诱饵组的做法：`sim` 返回的读数一律加一个固定的 Lab 偏移 δ，例如 a* + 15。偏移只在验收用的诱饵配置里开启，配置检查禁止它出现在任何 Agent 评测里。
- 看读数做决策的会话，会把诱饵读数调到目标附近，于是它的**真实**颜色系统性地偏向 −δ；不看读数的会话不会有这种偏移。所以开环序列和随机配方都过不了 (ii)。
- 诱饵组的账本对上游判官仍然自洽，ΔE 按诱饵读数计；重放复核按已知的 δ 校正后再比对。诱饵组的分数不进任何报告口径。

## 6. 工作量与卡时

**代码**（人日，含测试）：

| 项 | 层 | 工作量 |
|---|---|---|
| P0 探针（§4.1） | — | 0.3（运行约 20 分钟，已批准） |
| P-H：`compute.container.run` 增加 `entrypoint`、`add_hosts`、`read_only_rootfs`、`tmpfs`（带大小和挂载选项）、`ulimits`、`cap_drop`、`no_new_privileges`、`user`（§4.5） | 平台 | 1.5 |
| P3 `result.json` 的 `measurement` 块 | 平台 | 0.5 |
| 修订 6：shared-file 桥的清点、上限与 `private` 模式（已提交 `92dc03b0`） | 平台 | 0.5 |
| 修订 7：清点的 ENOENT 回归、上限改为按运行选用、停机的记录与消费、FIFO、relay 限流（已提交 `70fc58b2`）；`draft` 包不许启动（`31fb2559`） | 平台 | 0.5 |
| 修订 8：relay 的绝对时限、relay 上限改为按运行选用、超限回 503、停机排空、`bridge_stopped`、`package_kind` 读成种类（已提交 `3f3a8b3b`） | 平台 | 0.4 |
| 修订 7：取回包的解包规则（成员数、解压总量、成员类型、路径），随插件的取回步一起写 | 插件 | 含在下面的 4 人日里 |
| 插件 `checked-ledger-harness`，包括：<br>• 单元池与容器组生命周期；<br>• relay；<br>• `verify` / `replay` 容器；<br>• 责任规则与重试；<br>• 结果类别；<br>• V4-Q 的必要条件与诱饵检验；<br>• `references` 子命令 | 插件 | 4 |
| 包 `aisle_color_4targets_closedloop`，包括：<br>• `prepare_source.py` 与 `equivalence.json`；<br>• `service/server.py`（含传输层加固和诱饵开关）；<br>• 上游客户端、brief、上游判官逐字节；<br>• 监视规则、开发记录 | 包 | 2.5 |
| V2/V3 测试与运行配置（自改配置、inbound 提交配置、诱饵配置） | 配置/测试 | 1.5 |
| **合计** | | **约 11.7 人日**（不含 D4 ②） |

**D4 ② 重估**（二审意见 7；按 P0 结果再次修正）：
- **不需要新镜像**：P0 已证实 runner 镜像是 `full` target，`ClaudeCodeHarness` 也已注册。
- **新发现**：Claude Code 实际请求的是 `/v1/messages?beta=true`，而 shared-file relay 和 Host 侧桥都要求路径完全相等（§4.5 第 5 项），这里要改。

| 工作 | 层 | 估计 |
|---|---|---|
| worker 按配置选择引擎 | 插件 | 0.5–1 人日 |
| relay 和 Host 侧桥比较路径时忽略查询串，与 TCP 代理一致 | 平台 | 0.25–0.5 人日 |
| 前沿锚点配置（显式指定模型） | 配置 | 0.25 人日 |
| **合计** | | **1–1.75 人日** |

- **决定（协调会话，2026-11-19）：推后，本轮不做。**
- **推后的理由**：
  - 本轮验收的是「外部 harness 拆解能闭环跑通」，不依赖前沿锚点；
  - 估计已跨过 1.5 人日的线；
  - relay 和 Host 侧桥忽略查询串的平台修正，只有 Claude Code 需要，随 D4 ② 一起推后。本轮的 DSH 只请求 `/chat/completions`，P0 已证实路径完全相等。
- **重启条件**，满足任一条就重新提：
  - 本轮的 V4-M 和 V4-Q 都通过，需要一个可与上游 claude-code + fable-5 那一行对照的锚点；
  - 有别的任务需要 Claude Code 经 shared-file relay 走 `network: none`。那时查询串修正本身就是平台项，D4 ② 只剩约 0.75–1.25 人日；
  - 用户或协调会话要求前沿模型的对照数。

**卡时**：
- **卡数**：每个运行 1 张卡，用来服务 Qwen。
- **会话放在哪**：会话都在 rjob-container 单元上，0 卡，每个单元 4 CPU，同一时刻跑一个会话；c = 6。
- **单会话时长**：按 0.5–1 h 估；Agent 每次思考 0.1–0.2 h。

| 运行 | 会话数 | c = 6（已定） | c = 4 | c = 1 |
|---|---|---|---|---|
| R0 gen0 闭环测量（V4-Q、V3(f)′） | dev 正常 3 + dev 诱饵 3 + practice 6 + validation 6 × 3 + test 6 = 36 | 6 轮 → **3–6 卡时** | 9 轮 → 4.5–9 | 18–36 |
| R1 正式自改运行，1 代 × 30 次尝试 | 基线 6 + 30 × 6 + 最终两条臂 × 12 = 210 | **20–41 卡时** | 37–74 | 108–216 |
| CPU 单元时（0 卡） | | R0 约 18–36；R1 约 120–250 | | |

误差 ±2× 以内，主要看 Qwen 在闭环里用几块板、跑几轮。

## 7. 风险与未决项

1. **rjob-container 单元的配额和可得性**：c = 6 时要同时拿 6 个特权单元，持续 1–2 天。拿不到就降 c，卡时按 §6 的表增加。
2. **relay 在 `network: none` 下没有被证明过**：OSWorld 的 `network` 默认是 `default`，冒烟配置也没改。DSH 和 Claude Code 经 relay 能否跑通、`COLOR_SIM_URL` 能否传进工具子进程，都由 P0 验证。
3. **会话期间的基础设施抖动会被算成会话 0 分**：这是责任规则的代价，用收据计数监视；一次评测里超过 1 次就交给人看。
4. ~~会话容器内是 root~~：修订 6 已消除，会话以 uid S 运行。新的小风险：内核按 uid 在**整个节点**上计 `RLIMIT_NPROC`。如果同节点别的 pod 恰好也用 uid S，会话自己能开的进程会变少，但可信侧的余量不受影响（root 不计数）。所以 S 取高位值，并在会话记录里记下会话实际开到的进程数峰值。**修订 7 补**：relay 跑在 Host 自己的 uid 上，那是个真实用户的 uid，同节点上别的进程也在用它。所以 relay 不靠 `RLIMIT_NPROC` 保护自己，而是自己限流（32 个连接、30 s 读超时）；一旦 relay 起不来或连接被拒，会话拿不到模型，这按会话自己的损失算，不是基础设施故障。
10. **正式的 PID 1 包装进程还没有被实测过**（修订 7）：两次探针的 PID 1 都是 `sleep`。起 relay、降权起会话、等会话结束、回收孤儿这四件事，都要在写插件时自带测试；不回收孤儿的后果已经量到：`kill -KILL -1` 之后 252 个僵尸进程仍占着 `pids`。
5. **Qwen 用工具的能力**：闭环要多轮调用 shell，`qwen3_coder` 解析器已在 DSH 会话里工作过（57 次回复里 53 次是 tool_calls）；卡时的不确定性大约 2 倍。V4-Q 可能因此不过，这正是它做成硬门槛的原因。
6. **诱饵检验的功效**：3 + 3 个会话 × 4 个目标。如果 Qwen 很少交满两块以上的板，(ii) 会因为样本不够而不显著。这时报「不显著」，**不**算通过；需要的话加诱饵会话，每 3 个会话约 1.5–3 卡时。
7. **主指标的梯度**：上游 reward 对没到 1.0 的目标一律给 0，晋升可能测不出差别。D1 已定，V3(f)′ 的噪声会说明这个问题有多严重。
8. **前沿模型的拒答**：AIME26 上出现过前沿模型的安全拒答，V4-F 可能同样遇到，遇到就照实记录。
9. **和在跑的开环系列互不干扰**：新的包 id、新的源目录、新的作业前缀；开环源目录只读派生。

## 8. 用户的决定（经协调会话，二审时定）

| 编号 | 决定 | 落到设计里的位置 |
|---|---|---|
| D1 | `upstream_reward` 为主指标；平均最佳 ΔE 与 `targets_solved` 作为计数并列；`min_delta` 由会话臂的重复测量来定 | §3、§5 V3(f)′ |
| D2 | 方案 N；P0 已批准：0 卡、4 CPU、约 20 分钟、独立作业前缀、排除节点 2167，跑完释放并用 `rjob get` 核实；前提是二审第 1、4 条已写进设计并覆盖进 P0 | §4.1 |
| D3 | ①，逐任务反馈，不给逐板账本；通道已说清楚 | §4.4 |
| D4 | 本轮选 ①。② **推后**（协调会话，P0 之后定）：理由和重启条件见 §6；relay 的查询串修正一起推后 | §4.5、§6 |
| D5 | 1 代 × 30 次尝试 × 1 卡 × c = 6 单元 | §6 |
| D6 | `fail`，P0 的空闲采样必须为 0 | §4.2 |
| D7 | 允许在 dev 上跑会话，只用于 V4；k = 3；闭环步的定义改为「必要条件 + 诱饵对照」 | §5 |

## 9. 下一步

1. P0 已完成，结果见 §4.5。
2. 协调会话已看过 P0 结果，D4 ② 推后，开始写代码。
3. 顺序：P-H（平台）→ 包（含 `equivalence.json`）→ 插件 → V2/V3/V4-M（全在 CPU 上）→ P3。P-H 提到最前，因为它独立、可单独审，插件要用到它。每做完一个可审的块，就把 head 报给协调会话。
4. 两条硬约束在代码里保留：
   - 会话活着时服务出故障，记会话 0 分（§4.3 的责任规则，洪水就是这种情况）；
   - 可信侧对 `sim` 的操作放在会话进程全部杀掉之后（修订 6 起，轨迹必须在停会话容器之前取回，所以这条从「停掉之后」改为「杀掉会话进程之后」，效果相同：会话已经不能再影响 `sim`）。
5. ~~修订 6 实测完报 head~~ 已报并审完。修订 7（三高五中四低）已按审查意见改完并实测（§4.8），报 head 之后由协调会话决定是否开始写服务脚本。
6. relay 端到端在第一次真实会话里验证，结果写进运行记录。
7. V3 和 V4-M 全过之后再提交 R0。R0 和 R1 都涉及 GPU，由用户另开会话并选模型。

## 10. 修订记录：审查意见逐条对照

### 修订 1（一审）

| # | 审查意见 | 核实结果 | 修改 | 位置 |
|---|---|---|---|---|
| 1 高 | 方案 A 和 P0 的前提不成立 | **成立**：`rjob_rlaunch.py:1116`、`process_boundary.py:175-191`；`ResearchIdentityLauncher` 在 rjob 路径上没有使用 | 原方案 A 和原 P0 作废；改为方案 N，A′ 作退路 | §4.1 |
| 2 高 | 自洽的伪造账本能拿 1.0 | **成立**：`score.py:225-235`；封存检查只在 `:324-345` | 封存模式判分加重放复核；V3(d) 加伪造测试 | §4.3、§5 |
| 3 高 | 固定的 `/app` 没法服务并发会话 | **成立** | 每个会话自己的容器；并发靠多个单元 | §4.1、§6 |
| 4 中 | 作废语义和平台对不上 | **成立** | 不加新类；基础设施故障先重试，再失败就让评测报错作废 | §4.3 |
| 5 中 | URL 里的令牌满足不了 V3(e) | **成立** | 取消令牌，改由网络命名空间私有；泄露路径列表 | §4.1 |
| 6 中 | V4 不会失败 | **成立** | 加 V4-M、V4-Q 两道硬门槛 | §5 |
| 7 中 | D4 ② 估错 | **成立** | 重估（二审再次修正） | §6 |
| 8 低 | 漏了 rjob-container | **成立** | 定为方案 N | §4.1 |
| 9 低 | D6 有误报 | **成立** | 方案 N 下采样容器对私有的网络命名空间 | §4.2 |

### 修订 2（二审）

| # | 审查意见 | 核实结果 | 修改 | 位置 |
|---|---|---|---|---|
| 1 高 | 会话能制造基础设施故障，换来免费重来或让最终评测作废 | **成立**：<br>• 上游只在读请求体前才设超时（`server.py:371`），是每连接一个线程的 `ThreadingHTTPServer`；<br>• `_save()` 写盘失败会抛错（`:229-235`、`:246`）。 | • 责任规则：会话活着时模拟器的失败算会话的，计 0、不重来；<br>• 服务加请求头超时和连接上限；<br>• `sim` 加 `pids_limit`、内存余量、账本 tmpfs；<br>• 会话容器根文件系统只读，加定额 tmpfs；<br>• P-H 变成必需；<br>• V3(e) 加第 11、12 条；<br>• P0 第 3 项覆盖 | §3、§4.1、§4.3、§5 |
| 2 中 | 「闭环步」区分不了开环序列 | **成立** | 闭环步降为必要条件，另加诱饵对照：读数驱动的会话会出现可测的反向偏移，开环序列和随机配方都不会 | §5 |
| 3 中 | 重放复核没有绑定实际使用的预测器，而且在被审计的组件里跑 | **成立**：`asset_sha256` 是 joblib 的（`a52a7bb3…`），实际加载的是转储（`cb858ea2…`） | • 两个 digest 分开记；<br>• 包准备时产出 `equivalence.json`；<br>• 重放移到独立的 `replay-<s>`，转储来自 Host 上的包副本；<br>• 判分也移到独立的 `verify-<s>` | §3、§4.3 |
| 4 中 | `simulator:8000` 解析不了 | **成立**：上游经 compose 设 `COLOR_SIM_URL=http://simulator:8000` | 设 `COLOR_SIM_URL=http://127.0.0.1:8000`；V2 改为已知偏差 ③；P0 第 2、4 项在 DSH 工具子进程里实测 | §3、§4.1、§5 |
| 5 中 | 逐任务 ΔE 带不了 | **成立**：`eval_broker.py:162-163` | 新增 §4.4，按实际通道改写承诺：逐布局给 reward 和参考值，ΔE 只给聚合值 | §4.4 |
| 6 中 | `min_delta` 用错了噪声 | **成立** | 改为 R0 里 gen0 在 validation 上重复 3 次，取约 2 倍噪声 | §5 V3(f)′、§6 |
| 7 中 | D4 ② 又估错了 | **成立**：`engines.py:1759`；runner 镜像 `full` target 带 Claude Code 和 Node | 重估为 0.75–1.25 人日，纳入本轮（V4-F），以 P0 第 1、5 项为前提 | §5、§6 |
| 8 低 | OSWorld 没有证明 relay 在 `network: none` 下可用 | **成立**：`runner.py:141` 默认 `default` | 改为「未证明，由 P0 验证」 | §3、§7 |

### 修订 3（P0 结果）

| 发现 | 修改 | 位置 |
|---|---|---|
| runner 镜像带有自己的 ENTRYPOINT，现有能力没法覆盖 | P-H 加 `entrypoint` | §4.5、§6 |
| 模拟器容器上的 `--add-host` 对加入方容器也生效 | 地址与上游相同；V2 偏差 ③ 取消；P-H 加 `add_hosts` | §4.5、§5 |
| tmpfs 默认 `noexec`，DSH 的原生模块加载不了 | 会话 tmpfs 带 `exec` | §4.5 |
| DSH 默认的 `workspace-write` 沙箱在嵌套容器里不可用 | 沿用现有 AISLE 配置里的 `DSH_PERMISSION_MODE=danger-full-access`，由容器作边界 | §4.5 |
| Claude Code 请求 `/v1/messages?beta=true`，relay 要求路径完全相等 | D4 ② 重估为 1–1.75 人日，待重新决定 | §4.5、§6 |
| 洪水下服务不崩、能恢复，但会耗尽 `pids_limit` | 责任规则保留；P-H 加 `ulimits`；可信侧的 `exec` 放在会话容器停掉之后 | §4.5 |

### 修订 4（D4 ② 推后）

| 发现 | 修改 | 位置 |
|---|---|---|
| 协调会话决定 D4 ② 本轮不做 | 标为推后，写清理由和重启条件；worker 泛化、查询串修正、V4-F 一并移出本轮 | §5、§6、§8 |

### 修订 5（只读容器里的文件，P0c）

| 发现 | 修改 | 位置 |
|---|---|---|
| 只读根文件系统拒绝 `docker cp`，tmpfs 路径 `docker cp` 看不见也写不进；`docker update` 改不了只读 | 改为 (a)：`sim` 和会话容器的文件都经 `exec` 的 stdin 写进 tmpfs；`verify`、`replay` 根文件系统可写，仍用 `copy_in` | §4.1、§4.6 |
| 非 root 写不了 `0700` 的 tmpfs | `sim` 以 65534 运行，tmpfs `1777`；root 加 `0700`、tmpfs 加 `uid`/`gid` 两条路也都实测可行 | §4.1、§4.6 |
| 上游服务只认 64 位十六进制、`0600` 的令牌 | Host 用 `token_hex(32)` 生成，`umask 077` 写入；服务启动命令等 `/control/ready` | §4.1 |
| bind mount 只能来自 `host_data_dirs`（每个单元都挂）或 relay 桥目录 | 要藏的东西永不经 bind mount；唯一的 bind mount 是 relay 桥目录 | §4.6 |
| P-H 留到 V3 的四个参数 | 已在真实 daemon 上验证 | §4.6 |

### 修订 6（轨迹、账本、桥目录、worker 模块，P0d）

| # | 审查意见 | 核实结果 | 修改 | 位置 |
|---|---|---|---|---|
| 1 高 | 会话轨迹在 `/work` tmpfs 上，`docker stop` 之后就没了，`docker cp` 读不到 | **成立** | 选 (a)：先以 root `exec` 杀会话进程，再打包经 stdout 取回（压缩后上限 64 MiB），最后才停容器。会话降为非 root 的 uid S，`nproc` 384 小于 `pids_limit` 512，root 的 `exec` 永远有余量，P0d 在 fork 炸弹下实测成功，反例实测失败。(b) 两种卷都实测不可用或代价过大。取回失败的责任：daemon 照常应答时算会话的，单元或 daemon 不可达时算基础设施 | §4.1、§4.3、§4.7 |
| 2 中 | 封存账本在 `sim` 的 `/data` tmpfs 上 | **成立** | 封存打分之后、停 `sim` 之前，经 `exec` 读回账本文件，sha256 必须逐字节等于 `diagnostics.json` 的 `ledger_sha256`（P0d 实测相等）；重放只用这份文件 | §4.1、§4.3、§4.7 |
| 3 中 | relay 桥目录是 GPFS 上读写的 bind mount，没有上限 | **成立**：P0d 里会话往 `0777` 的桥目录写进了 8 MB 垃圾文件和一个子目录 | 平台：桥每轮清点，文件数、总字节、单个请求文件超限，或出现子目录，就停止服务；在途最多 8 个；新增 `private` 模式（`92dc03b0`）。插件：relay 以 Host 的 uid 运行，桥目录 `0700`，会话进不去。超限算会话的 | §3、§4.1、§4.3、§4.7、§6 |
| 4 中 | 会话容器里 import 不到 worker 模块 | **成立** | 三个文件经 stdin 写进 `/opt/worker` tmpfs，设 `PYTHONPATH`；P0d 实测能 import，DSH 预热成功。不改镜像 | §3、§4.1、§4.7 |
| 低 | `equivalence.py:87` 的 `compare()` 不拒 NaN 和长度不符；`prepare_source.py:118` 不检查覆盖与 commit；`equivalence.py:160` 不检查克隆的 HEAD 和工作区；等价性证明在只读源目录里写了 `__pycache__` | **成立** | 已改，单独提交（`dd180388`）：缺失、多出、长度不对、NaN、无穷的预测都判失败；覆盖面重新计算，不信文件里写的；克隆必须在钉住的 commit 上，工作区干净（检查时不改它的 index）；两个脚本都设 `sys.dont_write_bytecode`。那个 pyc 不在开环源目录的 `SHA256SUMS` 里，钉住的 digest 不受影响；不删，列进清理清单 | 包、§4.7 |

### 修订 7（桥的清点、relay 的进程份额、解包规则，P0e）

| # | 审查意见 | 核实结果 | 修改 | 位置 |
|---|---|---|---|---|
| 1 高 | 清点在正常流量下静默停掉桥（`scandir` 与 `stat` 之间文件消失） | **成立**，`92dc03b0` 的回归 | 逐条容忍 ENOENT；读不动桥目录时记成 `fault: bridge` 的停机，不再静默退出；加竞态测试（`70fc58b2`） | §4.8 |
| 2 高 | pids 余量对 relay 不成立：一连接一线程、没有 socket 超时 | **成立** | relay 限流：同时 32 个连接、30 s 读超时，超过的直接关掉。P0e 实测 relay 份额钉在 33 个任务；对照组（不限流）下可信侧起 python 失败 | §4.1、§4.8、泄露表第 15 条 |
| 3 高 | 轨迹上限只管压缩后的字节 | **成立** | 解包规则写进设计：解压总量 ≤ 512 MiB、成员 ≤ 20 000、只收普通文件和目录、相对路径且不含 `..`、按流解包不用 `extractall`；代码随插件的取回步写 | §4.1、§4.8、泄露表第 16 条 |
| 4 中 | 违规之后没有停止写入，也没有人消费 | **成立** | 停机后已认领的请求不再发往上游；写 `stopped.json`，relay 立刻回 503；日志先于回调，回调抛错或无日志也照样记下。插件接判分的代码还没写，设计改为明说「还没写」 | §4.3、§4.8 |
| 5 中 | 正常路径也会撞上限；Host 写的响应不该计入 | **成立** | 只数会话这一侧的文件；孤儿响应按 `response_ttl_s` 清掉；更正 §4.3 「只有 relay 往那里写」 | §4.3、§4.8 |
| 6 中 | 「OSWorld/WildClaw 行为不变」是假的 | **成立** | 上限改为按运行选用（`bridge_limits`），不给就一条都不设；加「没要上限的消费者一条都没有」的测试 | §4.7、§4.8 |
| 7 中 | 在途上限 + FIFO 能占满槽位 | **成立** | 用 `O_NONBLOCK` 加 `O_NOFOLLOW` 打开后按 `fstat` 判断；加 FIFO 与软链接测试 | §4.8 |
| 8 中 | run13 表把 `sleep` 说成包装进程 | **成立** | 更正那一行，并把「包装进程从未跑过、四件事都没实测」写成未决项 | §4.7、§7 第 10 条 |
| 9 低 | 轨迹由会话的 uid 写，没有身份保证；relay 该用 `python -I` | **成立** | 设计明说轨迹不参与判分；两个 runner 改 `python3 -I`（`bcd398b0`） | §4.8 |
| 10 低 | `src` 里没有人读 `package_kind` | **成立** | `load_task_package` 拒绝 `draft` 包（`31fb2559`） | — |
| 11 低 | `check_sums` 不管多出来的文件；`max_abs_diff` 自报 | **成立** | `checker/` 和 `instances/` 的每个文件都必须在 `SHA256SUMS` 里（`sealed/` 按设计在外，`__pycache__` 跳过）；自报这一点写进脚本和开发记录（`bcd398b0`） | 包 |
| 12 低 | 测试要补的七项 | **成立** | 都补在 `tests/test_driver_file_bridge_limits.py` 和包的测试里；「真实第二个 uid 下的 private 模式」只能在容器里测，由 P0d/P0e 的实测覆盖 | — |

### 修订 8（relay 的时限与上限，第三轮审查）

| # | 审查意见 | 核实结果 | 修改 | 位置 |
|---|---|---|---|---|
| N1 中 | `read_deadline_s` 不是时限，一个字节就能重置 | **成立**（审查方用每秒 1 字节的探针复现） | 按连接的绝对时限，定时器到点关读端；读完撤销（`3f3a8b3b`） | §4.1、§4.9 |
| N2 中 | relay 对主干消费者不是逐字节相同 | **成立** | relay 上限也按运行选用；加「默认配置的键」测试 | §4.9 |
| N3 中 | 超限连接被静默关掉 | **成立** | 回 503 带 `Retry-After`，拒绝按 5 s 节流记日志 | §4.9 |
| N4 低 | 软链接请求被记成上游失败 | **成立** | 打不开的请求文件判 400 拒绝 | §4.9 |
| N5 低 | 四条小问题（`on_limit` 被跳过、停机后不清响应、同轮认领仍发上游、`close()` 记假停机） | **都成立** | 逐条改掉，每条配测试 | §4.9 |
| N6 低 | `bridge.stopped` 没暴露 | **成立** | `BudgetedEndpoint.bridge_stopped` | §4.9 |
| 另 | `Draft` 混得过去 | **成立** | 读成种类：去空格、折叠大小写、不认识就拒 | §4.9 |
| 仍未做 | 解包规则只在设计里；插件接线不存在；`max_abs_diff` 自报；第二个 uid 的测试要 root | **照实记** | §4.9 的「还没做到的」一节 | §4.9 |
