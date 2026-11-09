<div align="center">

<h1>Multivac</h1>

<p><b>配置驱动的递归自我改进（RSI）研究平台：一套代码，任意任务、任意算力、任意 Agent。</b></p>

<p><sub>当前开发版本 <b>AC001</b></sub></p>

</div>

> **名字**：产品叫 **Multivac**，开发版本按 **AC001、AC002……** 编号。
> Python 包仍然叫 `rsiplat`——`import rsiplat`、发行包名、`src/rsiplat/` 目录和
> 十个 entry-point 组的前缀都不变。包名的改动是单独一遍（3568 处带 import 的出现），
> 排在验证运行之后，不在这一版里做。一个 wheel 报的版本号是 `pyproject.toml` 里的
> `version`（PEP 440，目前 `0.1.0`）；`AC001` 是发布名，不是 PEP 440 版本号，
> 声明在 `src/rsiplat/__init__.py` 的 `RELEASE_NAME`。

主 Agent 自己决定改什么、申请什么算力、何时评测、下一轮做什么、最终交哪个候选；
Host 只提供资源执行、固定评测、权限、预算、审计和观测。

使用者面对这套平台，只有**三件事叫注册**——注册一台设备、注册一个库、注册一个算法。
**其余的每一样东西都是配置**：任务之间的差别只在任务包与运行配置里，部署之间的差别
只在本机的站点配置里，平台代码里没有任何一个任务的专用路径。挑一个已注册插件的名字
不是注册它，这一版的文档不再把配置叫作注册。

> **发布前先读两页**：[AC001 发布说明](docs/RELEASE_NOTES.md)（哪些是机制跑通但效果
> 未被证明、哪些是接好了却从未被跑过）和[已知问题](docs/KNOWN_ISSUES.md)。

## 目录

- [📢 News](#-news)
- [🧱 三类注册，其余都是配置](#-三类注册其余都是配置)
- [💡 Technical Highlights](#-technical-highlights)
- [🧩 支持的任务](#-支持的任务)
- [🏗️ Architecture Overview](#️-architecture-overview)
- [🚀 Quick Start](#-quick-start)
- [📁 Project Structure](#-project-structure)
- [📚 Documentation](#-documentation)
- [🐳 Agent Runner 镜像](#-agent-runner-镜像)
- [🤝 Contributing](#-contributing)
- [🙏 Acknowledgements](#-acknowledgements)
- [📄 License](#-license)

## 📢 News

- **[2026/11/08]** **AC001 已发布**：发布线合并进 `main`（合并提交 `adb99171`，
  对 `main` 是 fast-forward，没有强推，`main` 原来的历史保留），发布线本身也以
  `release/r1-unified-20261103` 留在远端。那一棵树上的全量套件是
  **5119 passed / 22 skipped / 0 failed**。随发布一起的是
  [发布说明](docs/RELEASE_NOTES.md)的 **9 条披露**和
  [已知问题](docs/KNOWN_ISSUES.md)的 **12 条**——两页都应当在用之前读。
  这一版还把一个结局词分开了：会话一直在写心跳但传输被远端切断，现在记
  **`transport_lost`** 并带上最后一条心跳的时钟与 turn 数，而
  `missing_session_report` 只留给真的什么都没说过的会话；**切断本身的原因仍不明**，
  见已知问题第 12 条。新增[使用文档](docs/USAGE.md)：装、自检、启动、看运行、
  读分数、回收空间，以及会撞上的那几件事。

- **[2026/11/05]** **被配置的循环自己能跑完一圈**：一个 `loop` 现在可以声明自己的模型
  （`loop.driver`，和 `monitor_driver` / `judge_provider` 同一种形状，句柄按运行的预算包装），
  框架会在 gating 之前自己把任务声明的参考评测跑完（`loop.reference_timeout_s`，默认一小时），
  候选自己说明它改了哪个面（`changed_surface`）以及它是不是在重复（`repeats_earlier`），
  步骤行开始记录操作**自己说的话**而不只是名字（`stated`，超限时记成
  `{truncated_chars, head}`）。所有被配置的模型调用收敛到**一个**凭据设置
  `RSI_DRIVER_KEY`。另外两个适配过来的竞品算法（RSIHub 的九个 stage、FlashRSI 的一个
  `evolve`）进了 `src/rsiplat/loop_operations/`，**故意不注册**成 entry point。
  这些运行说明了什么、没说明什么，见 [AC001 发布说明](docs/RELEASE_NOTES.md)第 6 条。
- **[2026/11/03]** **AC001 发布线**：文档按"三类注册 + 其余都是配置"重写；分层从平台
  组件变成 `rsiplat.loop_operations` 里的一个**注册算法对象**，`layers.py` 退役；
  评测变成完全可配置（零个、一个或多个 profile，一次运行里可以混用权限）；
  托管模型服务的契约与 serving 库无关；站点配置改成每台机器一份、放在所有 checkout
  之外。每一项的真实状态和未被证明的部分写在 [AC001 发布说明](docs/RELEASE_NOTES.md)。
- **[2026/10/27]** Monitor 新增**改进阶梯图**：横轴是整个层栈累计消耗的 token，纵轴是到当时为止
  的最好分数，每一级台阶标注 Agent 自己写的改动说明，上层 Agent 的决定画在下方的分层泳道里。
  见 [Monitor 控制台](docs/MONITOR_CONSOLE.md)。
- **[2026/10/27]** Codex 作为有预算的 Responses harness 接入（独立 profile、流中断续传、
  关闭托管 web search），worker 读取评测状态遇到 Gate 断连时自动重试。
- **[2026/10/26]** 新增五个 **CPU 求解器任务**（ROADEF 2020 RTE、EPFL LUT-6、ROADEF 2026
  段路由、MIPLIB 2017 primal、IEA37 风电场布局），全部由同一个 `solver-checker` 评测插件承载；
  新增**按分数停止**（候选达到目标分数即停）、单租约 CPU 上限、Claude Code harness profile，
  以及把所有站点相关的值移出仓库的**本地站点配置**。
- **[2026/10/26]** 一次 EPFL LUT-6 三层栈运行（Claude Code + claude-opus-5-5）把 held-out
  平均 LUT 比从 1.9256 降到 1.4008。**这是 n=1，没有对照臂，不能读成分层有效的证据**；
  后来做的配对比较和它说明不了什么，见 [AC001 发布说明](docs/RELEASE_NOTES.md)第 1 条。
- **[2026/10/23]** **运行节点**：一次运行可以记录启动节点（worker 就绪、参考评测完成、Agent 未开始），
  后续运行从该节点分叉，结果与直接运行一致；新增运行与站点的**存储上限和回收工具**。
- **[2026/10/18]** **多层 RSI**：L 个常驻 Agent 叠在同一条 L0 轨迹上，只有 L0 被评测，
  上层在 L0 的轮次边界自上而下改进下一层的 harness。
- **[2026/10/17]** 每个算力后端都是一台 **SCP-Lab 设备**（统一的设备描述、状态机、执行记录与错误码）；
  只读 **Monitor 控制台**上线。
- **[2026/10/16]** 五项复现任务统一到同一个 `configured` Task Setup，任务专用的启动代码全部退役。

## 🧱 三类注册，其余都是配置

完整一页在[三类注册](docs/REGISTRATIONS.md)，这里是三句话。

| 注册 | 做什么 | 入口 | 今天的状态 |
| --- | --- | --- | --- |
| **设备注册** | 接入一种算力。**一个后端就是一台设备** | `rsiplat.compute.backend` 的协议；`rsiplat.backends` entry point，或进程内 `register()` | 平台自带 `local`、`docker`、`rjob`、`mock-rjob`、`mock-sandbox`。**设备类只有一个**（`compute_backend`）；设备这层在设计上也能描述仪器、机械臂、仿真器，但第二种设备从未接入过，这条通用性没有被任何运行验证 |
| **库注册** | 把一个**外部库**适配到平台的循环上。适配发生在库这一级——一个库适配好之后，库里的算法就都能用 | `rsiplat.library_catalog` 的六个契约（train / infer / eval / perf / base / algorithm）；托管模型服务是 `rsiplat.driver_services` | 逐库状态见[库支持矩阵](docs/LIBRARY_SUPPORT.md)，数量与卡点见[交付状态](docs/DELIVERY_STATE.md) |
| **算法注册** | 注册一个放在循环某个位置上的算法对象 | `rsiplat.loop_operations` | 这个组本来故意空着（平台提供流水线，不提供方法）。现在有**一条**：分层。`loop_operations/` 目录里另外还有两个适配过来的竞品算法（RSIHub、FlashRSI），它们**故意没有注册**，由配置按可导入属性点名——见[三类注册](docs/REGISTRATIONS.md) |

剩下的都是配置里的**选择点**，不是第四类注册：任务选哪个评测插件、选哪个 task
setup、Agent 选哪个 harness 引擎、Driver 选哪条边界检查、Monitor 选哪条复核规则。

## 💡 Technical Highlights

### Agent 拥有研究，Host 拥有边界

研究循环（改什么、跑什么、何时评测、交哪个候选）完全由 Agent 决定；Host 不提供研究规划器，
也不替 Agent 挑选候选。Host 强制执行的是边界：角色权限、预算与截止时间、租约策略、
固定评测协议、凭据隔离和轨迹审计。私有评测数据只留在 Host 侧，Agent 只看到任务声明允许的
反馈粒度——`aggregate`（整体一个数）、`per_task`（每个实例一行）、`none`
（`rsiplat.eval_config.FEEDBACKS`）。

### 改进循环有六个可定义的位置，自由就是没有操作

三个块构成一圈：**observe → change → experiment → observe**，一圈就是今天说的"一轮"。
可定义的位置有两种，共六个：三个块各自的**填充**，和块之间的三处**连接**
（observe→change、change→experiment、experiment→observe，最后一处闭合这一圈）。

**没有任何操作就是完全自由。** 一个循环没有排任何操作时 `is_agent_driven` 为真，
整圈不排任何步骤，Agent 自己决定什么时候调 `eval.submit_attempt`——这是今天 58 个运行
配置里 54 个的样子（它们根本没写 `loop` 键，而漏写不是加载失败）。所以平台不需要一个
"由 Agent 决定顺序"的操作：去掉所有操作就把自由还回去，它不是一个要打开的模式。

**但"某个位置空着"和"某个位置是 Agent 的"是两件事，而且是两个写法。** 一个声明里有
操作、而某个位置没填，那个位置就只是**没有人声明**（`missing_positions()`），平台不再
把它推断成 Agent 的——推断会让"问过 Agent 但没人执行"和"根本没人声明过这个位置"在
日志里长成同一行。要让 Agent 做某个位置，就显式写 `{"performer": "agent"}`；要说一个
位置故意没人做，就写 `{"nobody": "<原因>"}`。想要"全自由"又想把它记进结构，
`LoopStructure.all_free()` 把**五个**操作位置声明给 Agent，并把计费评测那个位置声明给
框架（定分归框架，Agent 只决定何时提交）。

**一个声明给 Agent 的位置会真的被执行——只要这个循环本身会跑。** 它经一张桌子交出去——`<run_dir>/loop/desk/`
下每步一个 `request.json` / `result.json` / `outcome.json` 的目录协议
（`rsiplat.human_step`）——而回答它的是循环自己声明的驱动（`loop.driver`）：驱动给出
一个有限的数就记这个数，给出别的就记成一次拒答并写明原因。等多久、没人答怎么办由
`overrides.outside_step` 说（`deadline_s`、`re_ask` / `carry_forward` / `stop`）。
需要知道的边界：`is_agent_driven` 只问"有没有排好的工作"，所以一个**只**声明了
`nobody` 和 Agent 的循环没有排好的工作，host 会整圈跳过它，那些位置一行都不记、桌子
也不会被用到——见[已知问题](docs/KNOWN_ISSUES.md)第 10 条。

**轮数可以不是一个数。** `loop.rounds` 写 `"until_stop"` 时，每一圈开始前问这次运行的
停止策略还要不要下一次尝试（`EvalBroker.research_closed()`），也就是和 Agent 自己提交
时被问的是同一个问题——这样"声明了 until_stop 的循环"和"Agent 的提交"不会对"研究什么
时候结束"有两种说法。`agent_decides` 单靠自己永远不结束，所以那个组合在第一圈之前就
被拒绝，而不是等预算花完才发现。

**最终候选由谁选也是声明。** `loop.selection` 说这一圈之后谁来选最终候选，默认是
`{"performer": "agent"}`。这件事以前没有写法：一个被配置的循环里，`request_final` 只能
从 gate（Agent）或者算法包自己的 bench 路径到达，所以一个算法**没有任何办法**选择——
`ac001-val-gepa-20261106a` 最终定下来的是自由 Agent 的候选而不是 GEPA 第四轮的那个，
原因就是这个，不是归属判断。

**`newloop` 就是递归**：一个 `newloop` 操作是又一整圈三块循环，它的观察对象是下一层
循环的轨迹和结果。所以分层不是另一套机制，而是同一个结构作用在另一种对象上。

**一个被配置的循环现在自己就能跑完一圈。** 它可以声明自己要调的模型（`loop.driver`，句柄和 Agent 那个句柄同一种包装，所以算法的 token 花在同一本预算上，而同一个驱动也是上面那张桌子的回答者）；框架在 gating 之前自己把任务声明的参考评测跑完（等多久由 `loop.reference_timeout_s` 说，默认一小时）；候选自己说明它改了哪个面（`changed_surface`）和它是不是在重复（`repeats_earlier`），框架照这两句话决定提交还是停；步骤行记录操作**自己说的话**（`stated`），超限时记成 `{truncated_chars, head}`——宣告自己截过。
见[改进循环的位置](docs/IMPROVEMENT_LOOP_STEPS.md)。

### 分层是一个注册的算法对象，不是平台组件

分层是 `rsiplat.loop_operations` 里的一条条目
（`src/rsiplat/loop_operations/layer.py`），和任务包自带的操作用同一种方式被选中。
`layers.py` 已经退役。

留下来的是 `src/rsiplat/layer_link.py`，它存在的理由只有一个：**一个层栈每层是一个
操作系统进程**。L(k−1) 是一个带自己 Agent、自己 Gate、自己评测会话的子运行，Lk 的
runner 走不进它的位置——那些位置正在另一个进程里由另一个 Agent 走。所以**声明会递归，
执行不会压扁成一次**：`layer_link` 就是这个跨越本身（在子控制 socket 上持有和放行
边界、把 harness 装进下层 Agent 绑定的工作区、授予进它的租约的 ssh）。

分层的**机制**是通的；分层**有没有收益**是另一个问题，没有被证明，见
[AC001 发布说明](docs/RELEASE_NOTES.md)第 1 条。

### 一套代码，按配置切换任务

任务 = 任务包（数据、checker、split、停止策略、反馈粒度）+ 运行配置（选择注册的评测、训练、
推理插件及参数）。新增任务通常只写配置；只有出现新的评测**种类**时才写一个可复用的评测插件，
例如五个 CPU 求解器任务共用一个 `solver-checker`。

### 评测是完全可配置的

注册在 `rsiplat.task_evaluations` 里的条目**自己带角色**（写成 entry point 的 extra，
`name = "module:Attr [role]"`），所以读 `pyproject.toml` 或读装好的
`entry_points.txt` 就能知道一个名字是什么，不必打开它背后的模块；角色与它真正加载的
插件不符时运行一开始就失败。今天只有两个角色：`scorer`（给候选打分）和 `selection`
（什么都不打分）。

一次运行可以有**零个、一个或多个**评测 profile，一次运行里也可以混用不同权限的
profile。`train` / `gate` / `sealed` 是**某个任务配出来的取值**加上内置的级别名，
**不是平台的要求**，更不是"固定的三套集合"。逐任务反馈（每个实例自己的
`measured_value` 与 `record_value`）现在是一个可以声明的模式；到目前为止只有一个评测
器真的产出这种行（`solver-checker`）。见[评测调用级别](docs/EVAL_INVOCATION_LEVELS.md)。

### 可插拔的算力：每个后端都是一台设备

`ComputeBackend` 只需实现 lease / status / exec / copy / logs / usage / destroy 等少量操作，
并**如实**声明能力（GPU、网络隔离、挂载、会话、排队、抢占……）。网关不满足策略就拒绝，
从不静默降级。每个后端都被包装成一台 SCP-Lab 设备，所有调用都有执行记录。
见[算力适配契约](docs/ADAPTER_CONTRACT.md)。

### 任意 Agent：Driver 与 Harness 分离

Agent 的模型（Driver）和 Agent 的运行时（Harness）独立配置，也与被训练、被评测的 target model
完全分开。

Harness 引擎声明在代码里，在 `src/rsiplat/harness_engine.py` 的 `BUILTIN_ENGINES`：
`claude-code`、`codex`、`dsh`、`opencode`、`pi`。entry point 组
`rsiplat.harness_engines` 是**纯粹叠加**的——给平台不带的引擎用。声明在代码而不是在
发行版元数据里，不是风格选择，反过来做运行就起不来：**一个 entry point 组到不了
worker。** 控制器跑的是
`git archive HEAD` 的快照（`src/rsiplat.egg-info` 是 gitignore 的，`git archive`
不写它；现在由 `rsiplat.snapshot_metadata` 在 archive 之后生成进去，所以控制器这半
边的理由已经不成立了），worker 跑的是受保护的运行时包（成员必须全部在
`src/rsiplat/` 之内，这个范围装不下 `egg-info`——这半边治不了，而它一条就够）。这件事错过一次，结果是每一次运行都在第一行就停下，报
`unknown harness`。`python -m rsiplat.harness_engine` 打印整个注册表。

`opencode` 和 `pi` 是**适配了、注册了、探针能起，零次运行、零个示例配置**，见
[AC001 发布说明](docs/RELEASE_NOTES.md)第 3 条和[harness 可用性矩阵](docs/HARNESS_AVAILABILITY.md)。

Driver 可以是任何说 Chat Completions、Responses 或 Anthropic Messages 协议的模型服务，
也可以是由平台托管部署的一个本地模型。Driver 请求走控制端的计量代理，token 用量计入运行预算。

### 托管模型服务的契约与 serving 库无关

一个权重位置、一个定版镜像、一份资源声明进去，一个 OpenAI 兼容端点出来。契约是
`src/rsiplat/driver_services/contract.py`，里面不出现任何 serving 库的名字：
DEPLOY 租约、权重传输、就绪等待、进程身份绑定、请求边界探针、固定的一 token 结算和
经审查的回执都在契约里。留给实现的只有真正属于那个库的部分。所以再接一个 serving 库
是 `rsiplat.driver_services` 里多一行，平台不改。`managed-vllm` 是一个实现，
`managed-sglang` 是第二个——**第二个在这里从未起过服务，也没有任何定版镜像带它**。
见[托管模型服务](docs/MANAGED_DRIVER_SERVICES.md)。

### 人把平台当自己的 harness 来用

一个人按平常的方式对一个编码 harness 说一句话，平台在后面跑改进循环，产物写回真实的
东西（harness、权重、或一个 skill）。这不是第二个产品也不是一个模式：没有开关打开它，
这样驱动出来的运行就是一次普通运行。

循环里也可以有**由人执行的位置**：平台把请求写成一个 JSON 文件放在人或外部系统能读到
的目录里，等到一个可配置的截止时间，再把结果记成 `returned`、`declined` 或
`unreturned`；没人回答时怎么办是可以声明的。回来的数会被标上来源，所以它永远不会和
平台自己封存的测量混在一起。

见[从一句指令驱动循环](docs/DSH_INSTRUCTION_PATH.md)；哪一步跑得通、哪一步跑得通但
没有校验，那一页逐步写明。

### 站点值与凭据不进仓库

每台机器一份站点配置，在**所有 checkout 之外**：`$XDG_CONFIG_HOME/rsiplat/site.json`
（默认 `~/.config/rsiplat/site.json`），和它点名的凭据文件放在一起。提交的配置写
`{site:NAME}`，真实值从不进入仓库。checkout 是一次性的（新 worktree、`git clean -xdf`、
冻结快照），放在 checkout 里就会变成每个 checkout 一份并各自漂移。

泄漏检查**失败即关闭**：机器上有 rsiplat 配置目录却找不到 profile 时，
`scripts/site_leak_check.py` 拒绝给出结论，而不是报告"干净"——一个什么都没看就批准的
检查，比没有检查更糟。

### 可审计、可复现

运行启动前把已提交的 HEAD 归档为只读快照；预算账本、Gate 审计、轨迹、原生会话
trace（凭据已脱敏）全部落盘；运行可以从检查点续跑，也可以从记录的节点分叉。

### 控制台今天能做什么

两个控制台，都是现在就能用的：

- **Monitor 控制台**（`rsiplat-monitor`）：**只读**的网页界面——运行概览、最近动作、
  评测曲线与回执、改进阶梯图、预算与租约观测。只绑定回环地址，远端用 SSH 隧道。
- **运行控制台**（`python -m rsiplat.runs` 是终端形态，`rsiplat.runs_web` 是同一批
  事实的网页形态）：列出一个站点的运行、观察一个、启动 / 停止 / 重复一个、对照多个
  运行、按存储回收。重复一个运行需要它自己留下的 launch 输入，更早的运行没有，
  这种情况它会直接说没有而不是去猜。
  **写操作默认全关，而且是两个分开的权限**：`--web-allow-release` 让页面回收存储
  （走同一套守卫和同一句打字确认），`--web-allow-launch` 让页面启动 / 停止 / 重复
  运行——后者花的是站点的算力，所以不跟回收共用一个开关。
  终端形态的按键就是它自己页脚那一行：`enter` 观察、`d` 回收、`p` 钉住、
  `g` collect、`s` 排序、`w` 开网页、`r` 重载、`q` 退出，`j`/`k` 移动、`/` 搜索。

**"一个什么都能摸到的完整终端与网页界面"是目标，不是现状。** 今天做不到的几件具体
事情：运行中的完整原生消息没有持续传输，界面在会话收尾之前看不到还没归档的消息；
真实 N 层遥测、GPU 遥测采集、统计显著性推断都不在已完成项里。
见 [Monitor 控制台](docs/MONITOR_CONSOLE.md)。

## 🧩 支持的任务

状态说明：✅ 当前版本有完成的真实运行；⏳ 当前版本的真实运行正在进行或排队；🟡 有历史真实运行，
当前版本验收待做；⚪ 只做过配置检查与本地测试。**这一列说的是"跑过"，不是"有效"**：
任何效果判断都要看种子数，见 [AC001 发布说明](docs/RELEASE_NOTES.md)。

### 模型训练与后训练（Agent 改进 target model）

| 任务 | 来源 | Agent 交付的候选 | 评测插件 | 示例配置 | 状态 |
|---|---|---|---|---|---|
| GPQA-Diamond | RSIBench | 训后权重（MiniCPM5-2B） | `rsibench-gpqa-weights` | `rsibench_gpqa_configured` | 🟡 |
| AIME 2026 | RSIBench（Harbor + terminus-2） | 训后权重（Qwen3.5-4B-Base） | `harbor-weights` | `rsibench_aime26_configured` | ✅ |
| AIME 2025 | PostTrainBench | `final_model` | `posttrain-aime-official` | `posttrain_aime2025_configured` | 🟡 |
| Sycophancy | Anthropic AAR | 经审查的训练动作产出的权重 | `aar-sycophancy-native` | `aar_sycophancy_configured` | 🟡 |
| DPO 偏好对齐 | AI4AI | DPO trainer 的源码补丁 | `ai4ai-dpo-formal` | `ai4ai_dpo_configured` | 🟡 |

### 程序与求解器（Agent 改进代码）

| 任务 | 问题 | 主指标 | 评测插件 | 示例配置 | 状态 |
|---|---|---|---|---|---|
| Gödel GPQA + DROP | solver 程序改进 | GPQA + DROP 准确率 ↑ | `godel-solver` | `godel_gpqa_drop_configured` | 🟡 |
| ROADEF 2020 RTE | 电网检修排程 | `mean_gap` ↓ | `solver-checker` | `roadef2020_rte_maintenance_configured` | ⏳ |
| EPFL LUT-6 | 电路 LUT-6 工艺映射 | `mean_lut_ratio` ↓ | `solver-checker` | `epfl_lut6_synthesis_configured` | ✅ |
| ROADEF 2026 SR | 段路由流量工程 | `mean_mlu_gap` ↓ | `solver-checker` | `roadef2026_segment_routing_configured` | 🟡 |
| MIPLIB 2017 primal | MIP 原始启发式 | `mean_primal_gap` ↓ | `solver-checker` | `miplib2017_primal_configured` | 🟡 |
| IEA37 风电场布局 | Borssele 布局优化 | `mean_aep_gap` ↓ | `solver-checker` | `iea37_wind_layout_configured` | ✅ |

10/27 这两项的运行没有通过验收：ROADEF 2026 SR 运行中，Agent 按命令行匹配结束旧进程时把自己的会话
也结束了；MIPLIB 2017 primal 的 checker 所用 HiGHS 读不了 `.mps.gz`，所有实例都判为不可读，
任务数据或 checker 待修。

五个求解器任务的候选都是一个 `solver/` 目录：每个实例在一个全新的离线评测租约里运行，
checker 放在另一个租约里，两者从不同处一个单元；Agent 只看到 dev 划分。
见 [CPU 求解器任务](docs/CPU_SOLVER_TASKS.md)。

### 迭代 Agent 自身与多层栈

| 形式 | 改进对象 | 示例配置 | 状态 |
|---|---|---|---|
| 自我迭代：Driver 权重 | Agent 自己的模型（托管部署，按代晋升） | `self_weights_gpqa`、`self_weights_gpqa_chain` | 🟡 |
| 自我迭代：harness | Agent 自己的 harness（由同一 Driver 驱动的真实会话评分） | `self_harness_gpqa` | 🟡 |
| OSWorld 内层 harness RSI | `target_agent/osworld` 视觉策略，在固定 30-task profile 上评分 | `self_osworld_harness_smoke` | ⚪ |
| OSWorld 外层 harness RSI | `outer_rsi_agent/dsh` 指导新鲜 builder 生成 OSWorld target harness | `self_outer_osworld_harness_smoke` | ⚪ |
| 多层栈（GPQA） | L1–L3 依次改进下一层的 harness | `layered_gpqa` | 🟡 |
| 多层栈（AIME 2026） | 四层 | `layered_aime26` | ✅ |
| 多层栈（CPU 求解器） | 每个求解器任务一个三层栈 | `layered_<任务>` | ✅ |

### 外部算法与本地开源库示例

| 示例 | 内容 | 状态 |
|---|---|---|
| `examples/algorithm_packages/` | RSIHub `hill_climb` / `hyperagents`、FlashRSI OPRO 接到循环的位置上，各有一次真实结果 | ✅，但**每个算法 n=1**，行与行之间的差不是效果的证据 |
| `src/rsiplat/loop_operations/{rsihub,flashrsi}.py` | 同样两个算法适配成**配置里的操作**（九个 stage / 一个覆盖三位置的 `evolve`），由 `val_epfl6_rsihub` 与 `val_epfl6_flashrsi` 在 EPFL LUT-6 上驱动 | ⚪ 机制跑了；两个算法的价值**没有**被这些运行说明，数字见 [AC001 发布说明](docs/RELEASE_NOTES.md)第 6 条 |
| `library_arc_cpu` | lm-evaluation-harness ARC Easy，`sshleifer/tiny-gpt2`，本地 CPU | ⚪ |
| `examples/plugins/user_process` | 用户自有进程算力插件 + `json_accuracy` 评测插件 | ⚪ |

同一个任务可以换 Agent：`--patch agent_claude_code`、`--patch agent_codex` 等配置片段替换 Harness
与 Driver，不改任务本身。Agent 的访问自由度（可申请的角色、推理服务、可见指标、直接 ssh）也是
运行配置，见 [运行级访问策略](docs/RUN_ACCESS_POLICY.md)。

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    subgraph CFG[配置]
        TP[任务包<br/>数据 · checker · split · 停止策略]
        RC[运行配置<br/>插件选择 · 预算 · Agent · 循环结构]
        SP[站点配置（每台机器一份，在 checkout 之外）<br/>目录 · 网关 · 镜像仓库 · 凭据文件]
    end
    subgraph HOST[Host 控制面]
        GW[PolicyGateway<br/>角色权限 · 预算 · 租约策略]
        AG[AgentGate]
        EB[EvalBroker<br/>私有评测 · 反馈投影]
        MO[轨迹与审计]
        DP[Driver 计量代理]
    end
    subgraph DEV[算力设备（SCP-Lab profile，设备类只有 compute_backend）]
        B1[local / docker]
        B2[rjob 集群]
        B3[自有后端<br/>设备注册]
    end
    subgraph AGENT[Agent worker]
        H[Harness 引擎<br/>claude-code · codex · dsh · opencode · pi]
    end
    LLM[(Driver 模型服务)]
    TP --> HOST
    RC --> HOST
    SP --> HOST
    H -- lease / eval / train --> AG --> GW --> DEV
    H -- 模型请求 --> DP --> LLM
    EB --> DEV
    EB -- 允许的反馈 --> AG
    MO -. 审计 .- AG
    HOST -- 启动 worker --> DEV
```

**心智模型**

- **任务包**说明任务是什么、怎样判分、Agent 能看到什么；**运行配置**说明这一次用哪些插件、
  多少预算、哪个 Agent、循环结构长什么样；**站点配置**说明这台机房的目录、网关和镜像仓库在哪里。
- **Host** 只做强制执行：所有 Agent 请求都经过 AgentGate → PolicyGateway，被允许、计费、记账后
  才到达算力设备。
- **EvalBroker** 在 Host 侧持有私有评测数据，把结果按任务声明的粒度投影给 Agent。
- **观测**横切全程，只读，不把隐藏答案写进 Agent 的工作区。

### End-to-End Flow

1. `launch_example.py` 读取本机站点配置，把已提交的 HEAD 归档为只读快照，绑定 `{site:NAME}`，
   做配置与插件检查后启动控制器。
2. Host 冻结任务权威配置，创建预算账本与 Gate，通过算力后端启动 Agent worker。
3. 按配置先做参考评测（基线），然后研究开始：循环结构非空的位置按声明执行，**没有操作的
   位置就是 Agent 的**——它申请租约、训练、推理、运行自己的检查。
4. Agent 用 `eval.submit` 冻结候选并请求评测；Broker 在私有租约里运行固定评测，只返回允许的反馈。
5. Agent 根据反馈决定下一轮，或用 `request_final` 选择最终候选；停止条件（次数、时间、分数、
   预算）由 Host 强制执行。
6. 固定终评在 held-out / test 划分上运行，Host 回收全部租约，写出报告；层栈在每个 L0 轮次边界
   让上层自上而下审视并修改 harness。

## 🚀 Quick Start

### 安装与本地检查

```bash
pip install 'pytest>=8'          # 只装测试依赖，不要把 rsiplat 装进 site-packages
python -m pytest                 # pyproject 的 pythonpath = ["src"]，所以不用装也能 import
python -m rsiplat.run_config examples/run_configs/library_arc_cpu.json --check
```

**不要 `pip install -e .` 或 `pip install .`**，哪怕只是为了拿到 `rsiplat-run` 这些命令。
原因见下一节：一份装进 `site-packages` 的 rsiplat 会在 `import` 时盖住 checkout。
测试不需要它——`pyproject.toml` 的 `[tool.pytest.ini_options]` 里 `pythonpath = ["src"]`，
pytest 会把 checkout 的 `src/` 放到 `sys.path` 最前面。checkout 里直接跑脚本时用
`PYTHONPATH=src python3 scripts/...`，那条路径上没有 pytest 替你做这件事。
`console_scripts` 的入口可以用 `python -m` 代替：`rsiplat-run` 是
`python -m rsiplat.run_config`，`rsiplat-monitor` 是 `python -m rsiplat.monitoring.server`。

`--check` 只检查配置、任务包与插件名称，不申请算力也不调用模型；`--check-plugins` 还会导入所选插件
并检查参数。跑 `pytest` 时**不要加 `-q`**：`addopts = ""`，所以自己加的那一个 `-q` 就是
`-q`（不是 `-qq`），最后那行 `N passed in Xs` 还在，但进度和失败详情会被压掉；
真正会把总结行整个吞掉的是 `-qq`，`pyproject.toml` 里那段注释写了这件事的来历。

### 新 checkout 先会遇到的失败：缺 `src/rsiplat.egg-info`

**刚 clone 或刚 `git worktree add` 出来的工作区没有 `src/rsiplat.egg-info`，这时整条
测试套件在收集阶段就中断，一个测试都跑不了**——而中断的样子像是代码坏了。它是构建
wheel 的副产物，而且在 `.gitignore` 里，所以不会跟着仓库来；缺了它，平台按组名读的
entry point 一个都解析不出来。这件事已经把三次独立的排查带错了方向。

在本发布线上实测（commit `c00377ea`，工作区缺 egg-info）：

- `python -m pytest` → `Interrupted: 1 error during collection`，
  `2 skipped, 1 error in 18.95s`，**0 个测试被执行**。中断发生在
  `tests/test_model_service_contract.py`：它在导入时就断言
  `rsiplat.driver_services` 必须注册了东西。
- 加上 `--ignore=tests/test_model_service_contract.py` 让它跑下去 →
  **107 failed, 3971 passed, 23 skipped**。
- 有 egg-info 的工作区上，在发布线 tip `a4d591de` 实测是
  **4097 passed, 22 skipped**，没有失败。这个总数跟机器有关，别拿去跨机器比：
  见[已知问题](docs/KNOWN_ISSUES.md)第 3 条最后一段。

生成一次就有了——只读 `pyproject.toml`，不经过 setuptools：

```bash
PYTHONPATH=src python3 -m rsiplat.snapshot_metadata          # 生成
PYTHONPATH=src python3 -m rsiplat.snapshot_metadata --check   # 只报告差异，不写
ls src/rsiplat.egg-info      # 应当出现 entry_points.txt
```

两件事别做错：

- **不要用 `pip install -e .` 去生成它**，也不要 `pip install .`。确切的理由不是
  "editable 装的那一份会盖住 checkout"——editable 装出来的是一个指回 `src/` 的转发器，
  它指向的就是这个 checkout。真正会盖住的是**非 editable 的那一份**：一次
  `pip install .`（或装一个 wheel）会把源码复制进 `site-packages`，而那份副本属于
  当时那个 checkout，之后在**任何**目录里 `import rsiplat` 都会先命中它。写这一条时
  这台控制机的 `~/.local/lib/python3.10/site-packages/rsiplat/` 里就有这样一份，
  日期是 2026-09-18；`python -m pytest` 不受影响（`pythonpath = ["src"]`），而
  `python3 -c "import rsiplat"` 命中的是那份九月的副本。所以：egg-info 用
  `python -m rsiplat.snapshot_metadata` 生成，rsiplat 本身一份都别装。
- **生成 egg-info 不要再走 `pip wheel`**（这里原来写的就是它）。加上
  `--no-build-isolation` 会**静默**出错：这台机器的系统 `setuptools` 是 59.6.0，
  读不到 `pyproject.toml` 的 `[project]` 段，于是构建出一个 `UNKNOWN-0.0.0` 的
  wheel、**不生成 egg-info**，退出码还是 0。**不加**它则是能成功的——2026-11-05
  实测产出 `rsiplat-0.1.0`，内网 index 提供了新版 setuptools——但那要联网、要几分钟、
  还会落下 `build/`，而 `verify_snapshot` 需要的是在只读快照上不联网地重算同一份
  字节，一次构建给不了这个。重建 `docker/agent-runner/wheels/` 下的 wheel 仍然用
  `pip wheel`，而且仍然要从干净的 `git archive` 展开目录里构建。

它在 `.gitignore` 里，所以永远不要提交它。**控制器的快照需要同一份元数据**，那里是
启动时从快照自己的 `pyproject.toml` 生成、并且被 `verify_snapshot` 重算比对的——
在它存在之前，130 个快照里只有一个手工带着它，而最近每一次成功的运行都跑在那一棵树
上。见[三类注册](docs/REGISTRATIONS.md#快照里的发行版元数据是生成的不是写进去的)。

### 在你的站点上启动一个示例

站点配置每台机器一份，在所有 checkout 之外：

```bash
mkdir -p ~/.config/rsiplat
cp examples/sites/example.json ~/.config/rsiplat/site.json   # 填写本站点的值
chmod 600 ~/.config/rsiplat/site.json
```

启动器默认就用本机那一份，不需要 `--site`（要指定别的才用）：

```bash
python scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run --check-only
python scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run
```

这台机器确实没有站点值（例如外部用户刚 clone 下来跑测试），就 `touch
~/.config/rsiplat/no-site-profile` 明说——泄漏检查失败即关闭，它需要机器把"没有"说出来，
而不是自己推断。

换 Agent 或加层只是叠加配置片段：

```bash
python scripts/launch_example.py layered_epfl_lut6_synthesis my-stack-run \
    --patch agent_claude_code --patch agent_driver_claude_opus --patch layered_epfl_lut6_synthesis_opus55
```

### 观察运行

```bash
rsiplat-monitor --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8765   # 只监听 127.0.0.1
ssh -L 8765:127.0.0.1:8765 CONTROL_HOST                                                 # 在你的电脑上
python -m rsiplat.runs                                                                   # 终端里的运行控制台
python scripts/attempt_curves.py RUNS_ROOT/my-stack-run --csv curve.csv                   # 尝试-分数与 token-分数曲线
```

完整的部署步骤（私有环境、新的算力接口、其他设备的注册与交互）见
**[部署指南](docs/DEPLOYMENT_GUIDE.md)**。

## 📁 Project Structure

```text
src/rsiplat/
├── run_config.py, task_package.py, run_intent.py   配置装配、任务权威冻结
├── host.py, budget.py, monitor.py                   Host、预算与账本、审计
├── agent_gate.py, agent_cli.py, eval_broker.py      Agent 的唯一入口与评测生命周期
├── eval_config.py, eval_levels.py                   反馈粒度、评测 profile 与调用级别
├── compute/                                         网关、租约、设备运行时、后端（local/docker/rjob）
├── compute/scp_profile.py                           SCP-Lab 设备描述（设备类只有 compute_backend）
├── runner/                                          Agent worker 进程、harness 引擎、原生 trace
├── harness_engine.py                                harness 引擎的唯一声明处（BUILTIN_ENGINES）
├── driver_services/                                 托管模型服务：contract.py 是库中立的契约
├── task_setups/, task_evaluations/, score_backends/ 通用任务准备、注册的评测插件与评分实现
├── loop_structure.py, loop_runner.py, loop_host.py  改进循环的六个位置、执行与接线
├── loop_operations/                                 注册的算法对象（只有层算法），外加两个故意未注册的适配算法
├── layer_link.py, child_runs.py, self_iteration.py  层栈的跨进程链路与自我迭代
├── human_step.py, write_back.py                     由人执行的位置，以及产物写回
├── library_catalog.py, site_profile.py              可被点名的库目录；本机站点配置的唯一解析处
├── run_nodes.py, storage.py                         运行节点分叉、存储上限与回收
├── runs.py, run_facts.py, run_chart.py              终端里的运行控制台（列出、观察、回收）
├── runs_web.py, run_control.py, run_compare.py      同一个控制台的网页形态；启停/重放；多 run 对照
└── monitoring/                                      只读 Monitor 控制台（无外部依赖）
examples/
├── task_packages/     每个任务一个目录
├── run_configs/       每个任务的运行配置与层栈配置
├── config_fragments/  可叠加的配置片段（Agent、模型、访问预设、停止条件）
├── algorithm_packages/ 外部改进算法接到循环位置上的示例
├── sites/example.json 站点配置模板（真实站点配置放在 ~/.config/rsiplat/，不提交）
└── plugins/           用户自有算力与评测插件示例
docker/agent-runner/   Agent worker 镜像与离线 wheel
scripts/               launch_example.py、site_leak_check.py、attempt_curves.py 等
tests/                 单元、协议一致性与端到端替身测试
```

### Host 与 Gate

`Host` 初始化一次并冻结任务权威；`AgentGate` 是 Agent 进程能访问平台的唯一通道（`rsiplat lease …`、
`rsiplat eval …`），默认经 worker 内的 Unix relay 转发，令牌不进入 shell 环境。
见 [Agent CLI](docs/AGENT_CLI.md)。

### 算力与设备

`compute/` 里的 `PolicyGateway` 是唯一的策略决策点，后端被包装为 SCP-Lab 设备，执行记录写在
`<run_dir>/compute_device.jsonl`。见 [算力适配契约](docs/ADAPTER_CONTRACT.md) 与
[SCP-Lab 设备 profile](docs/SCP_LAB_COMPUTE_PROFILE.md)。

### 评测

`task_evaluations/` 是注册在 `rsiplat.task_evaluations` 里的评测插件（每条自带角色），
`score_backends/` 是它们在私有租约里的评分实现；通用评测后端另有 `command`、
`lm_eval_harness`、`inspect_ai`。见 [评测适配器](docs/EVALUATION_ADAPTERS.md)。

### Agent 运行时

`harness_engine.py` 是引擎名字的唯一声明处，引擎本身在 `runner/engines.py`；Driver 的协议、
输出上限与计量代理见 [Agent 驱动](docs/AGENT_DRIVERS.md)。

## 📚 Documentation

- [**使用文档（装、启动、看运行、读分数）**](docs/USAGE.md)
- [**AC001 发布说明（未被证明的部分都写在这里）**](docs/RELEASE_NOTES.md)
- [**已知问题（发布前先读这一页）**](docs/KNOWN_ISSUES.md)
- [三类注册，其余都是配置](docs/REGISTRATIONS.md)
- [部署指南（私有环境、算力接口、设备注册）](docs/DEPLOYMENT_GUIDE.md)
- [配置说明与全部示例](examples/run_configs/README.md)
- [启动入口与插件接口](docs/CONFIGURED_RUN_ENTRY.md) · [插件引用](docs/PLUGIN_REFERENCES.md)
- [任务包格式](docs/TASK_PACKAGE.md)
- [改进循环的位置](docs/IMPROVEMENT_LOOP_STEPS.md) · [多层 RSI](docs/MULTILAYER_RSI.md)
- [评测调用级别](docs/EVAL_INVOCATION_LEVELS.md) · [评测适配器](docs/EVALUATION_ADAPTERS.md)
- [算力适配契约](docs/ADAPTER_CONTRACT.md) · [SCP-Lab 设备 profile](docs/SCP_LAB_COMPUTE_PROFILE.md) · [直接 ssh](docs/DIRECT_SSH.md)
- [Agent 驱动](docs/AGENT_DRIVERS.md) · [Agent CLI](docs/AGENT_CLI.md) · [harness 可用性矩阵](docs/HARNESS_AVAILABILITY.md) · [Harness 自我改进](docs/HARNESS_SELF_IMPROVEMENT.md)
- [托管模型服务](docs/MANAGED_DRIVER_SERVICES.md) · [库支持矩阵](docs/LIBRARY_SUPPORT.md) · [交付状态](docs/DELIVERY_STATE.md)
- [从一句指令驱动循环（人把平台当自己的 harness）](docs/DSH_INSTRUCTION_PATH.md)
- [运行级访问策略](docs/RUN_ACCESS_POLICY.md) · [CPU 求解器任务](docs/CPU_SOLVER_TASKS.md)
- [运行节点](docs/RUN_NODES.md) · [存储上限与回收](docs/STORAGE.md)
- [Monitor 控制台](docs/MONITOR_CONSOLE.md)
- [Agent Runner 镜像](docs/AGENT_RUNNER_IMAGE.md) · [框架镜像准备](docs/FRAMEWORK_IMAGE_PREPARATION.md)
- [测试安全](docs/TEST_SAFETY.md) · [验证状态](docs/CURRENT_VALIDATION_STATUS.md) · [开发接手入口](docs/DEVELOPER_HANDOFF.md)

## 🐳 Agent Runner 镜像

```bash
pip wheel --no-deps . -w docker/agent-runner/wheels
docker build -f docker/agent-runner/Dockerfile --target full -t REGISTRY/rsiplat-agent-runner:TAG .
```

**一个 agent-runner 镜像，由站点配置点名一次。** 示例配置一律写
`{site:agent_runner_image}`，没有任何示例配置里带自己的摘要；外部部署自己构建一个镜像，
在 `values.agent_runner_image` 里写一次它的 digest，所有配置就都指向它。运行配置用 digest
引用镜像，不使用可变 tag。那一个镜像装齐五个引擎的二进制（Claude Code 在内），所以选 harness
不再同时是选镜像；`Dockerfile.claude-code` 留给**任务自己的**镜像——那些 base 不由本
Dockerfile 构建，有的不含 Claude Code。
见 [Agent Runner 镜像](docs/AGENT_RUNNER_IMAGE.md)。

本仓库**不发布预构建镜像**，示例配置里的摘要指向本部署的私有 registry。构建输入全部公开，
逐项清单与外部用户的获取路径见
[同一文档的"外部获取路径"一节](docs/AGENT_RUNNER_IMAGE.md#外部获取路径本仓库不发布镜像)。

## 🤝 Contributing

1. 从 `main` 建分支，提交前运行 `python -m pytest`（不要再加 `-q`：配置里的
   `addopts` 已经不带它，自己再加一个会变成 `-qq`，那样 pytest 连最后那行
   `N passed in Xs` 都不打印）。新 worktree 先生成 `src/rsiplat.egg-info`，
   见上面的[快速开始](#新-checkout-先会遇到的失败缺-srcrsiplategg-info)。
2. 改动 `src/rsiplat` 中 worker 会用到的代码时，同步重建 `docker/agent-runner/wheels/` 下的 wheel，
   单独提交。重建要从干净的 `git archive` 展开目录里构建，不要原地构建：原地构建会被
   gitignore 的 `build/lib/` 污染，已经把一个删掉的模块重新装进过 wheel。
3. 提交 Pull Request，说明行为变化与验证方式。

开发约定：

- **不写任务专用代码。** 任务差异进任务包和运行配置；新的评测种类写成可复用的注册插件。
- **只有三类注册。** 设备、库、算法。不要把一个新的配置选择点叫作注册，也不要新增第四类。
- **站点值不进仓库。** 存储根目录、网关地址、镜像仓库、项目名只写在本机站点配置的 `values` 里，
  配置和片段用 `{site:NAME}` 引用；`test_committed_examples_carry_no_site_values` 会检查，
  提交前可以跑 `python scripts/site_leak_check.py`。
- **凭据不进仓库、不进 argv、不进日志。** 只通过站点配置的 `credential_files` 读入控制器环境。
- **被配置的模型调用只认一个凭据设置：`RSI_DRIVER_KEY`。** 它解析到哪个端点、哪个文件，是站点配置的事。`tests/test_one_credential_setting.py` 拒绝任何别的 `RSI_*{DRIVER,SOLVER,LLM,API}*KEY` 形状的设置出现在随发行版提供的配置里，并且先断言自己确实找到了配置可检查（一次通过不能来自什么都没找到）。管的是**模型调用**，不是仓库里每一个 `RSI_*KEY`——算力侧的凭据（例如 `RSI_BRAINBOX_KEY`）不在这条规则里。
- **后端如实声明能力。** 做不到就拒绝，不静默降级。
- **研究归 Agent。** Host 不选候选、不编排下一轮。
- **没有被重复过的结果就说它没有被重复过。** 一次运行是 n=1，两次运行之间的差不是效果的证据。

## 🙏 Acknowledgements

- **RSIBench、PostTrainBench、Gödel Agent、AI4AI、Anthropic Automated Alignment Research**：
  五项复现任务的来源。
- **Harbor / terminus-2**：AIME 2026 的评测 harness。
- **EPFL Combinational Benchmark Suite、ROADEF/EURO Challenge 2020 与 2026、MIPLIB 2017、IEA Wind Task 37**：
  CPU 求解器任务的实例、checker 与参考值。
- **RSIHub、FlashRSI**：接到循环位置上的外部改进算法。
- **SCP-Lab**：算力设备 profile 所对齐的设备协议。
- **DeepSeek Harness SDK、OpenAI Codex、Claude Code、OpenCode、Pi**：Agent harness。
- **lm-evaluation-harness、Inspect AI、vLLM、SGLang、LlamaFactory**：评测、推理与训练框架。

## 📄 License

MIT，见 [LICENSE](LICENSE)。任务包引用的外部数据集与 checker 遵循各自的许可证，见各任务包 README。
