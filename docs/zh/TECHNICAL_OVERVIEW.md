# 技术概览

本页介绍平台的整体构造：各模块的职责划分、系统架构、单次运行的端到端流程，以及各部分在源码树中的位置。[README](../../README_zh.md) 是精简版，本页是完整版。本页内容在 2026-11-21 之前曾是 README 的一部分，现按原貌保留于此。

## 命名说明

**命名**：产品名称为 **Multivac-RSI**，开发版本依次编号为 **AC001、AC002、……**。Python 包 `multivac_rsi` 仍保持原名——`import multivac_rsi`、发行包名称、`src/multivac_rsi/` 目录以及十个 entry point 组的前缀均保持不变。包重命名将作为独立工作推进（涉及 3568 处带 import 的引用），安排在验证运行完成之后，不在本次版本中进行。wheel 所报告的版本号为 `pyproject.toml` 中的 `version`（遵循 PEP 440，当前为 `0.1.0`）；`AC002` 是发布版本代号而非 PEP 440 版本号，在 `src/multivac_rsi/__init__.py` 中声明为 `RELEASE_NAME`。

## 完整展开的同一循环


**观察（Observe）、修改（Change）、实验（Experiment）——再回到观察。** 在这里，无论是什么驱动 AI 实现自我改进，运行的始终是这同一个循环。你写下来的部分，平台严格照做；你留白的部分，由 Agent 自主决定。

主 Agent 自主决定修改什么、申请什么算力、何时发起评测、下一轮做什么以及最终交付哪个候选产物；Host 仅负责提供资源执行、固定评测、权限管控、预算计费、审计与可观测性。

### I · 抽象——循环不变，变的只是配置

<p align="center"><img src="../assets/readme/config.svg" width="100%" alt="一份包含五行的运行配置——任务、模型、评测、改进目标、算力——以及作为四列展示的四份已提交配置。"></p>

循环中没有任何一处代码是为特定任务专门编写的。**一项研究就是一份配置**：任务是什么、使用哪个模型、如何打分与保留哪些测试集、改进对象是什么（Harness、模型权重或策略），以及背后由哪种算力支撑。换一份配置，同一个循环就能开展另一项研究。上图中的四列均对应 `examples/run_configs/` 中已提交的配置文件。

面对这套平台，使用者**只有三件事叫注册**——设备、库、算法（见[三类注册](REGISTRATIONS.md)）。除此之外的每一样东西都是配置。

### II · 接入——通往真实世界的唯一门控

<p align="center"><img src="../assets/readme/gate.svg" width="100%" alt="Agent 的请求先经过统一门控 Agent Gate（权限、预算、账本），再抵达算力、环境、物理设备或你自己的设备；超出策略的请求会被拒绝。"></p>

Agent 从不直接触碰任何设备。每一个请求都必须先经过**统一门控**（`Agent Gate`）：检查权限、扣减预算、写入账本，随后才放行请求。无论门控背后接的是什么，Agent 这一侧都不需要改变。实线框已在平台上实际运行；虚线框使用相同的接口但**尚未接入**——目前每一台设备都是算力后端，桌面虚拟机和机器人仿真器均作为算力后端上的租约（lease）来访问（见[可插拔算力](#可插拔算力每个后端都是一台设备)）。

### III · 算法——将单轮循环拆分为原子操作

<p align="center"><img src="../assets/readme/loop.svg" width="100%" alt="环上的六个位置——观察、交接、修改、交接、实验、交接——每个位置由操作填充。各行分别展示自由 Agent、GEPA、RSIHub、FlashRSI 以及自定义算法。"></p>

环上共有六个位置：三个主模块以及它们之间的三个交接位。每个位置承载一组按顺序执行的原子操作。任何位置都可以填入你自定义的操作；留空的位置由 Agent 接管；**把所有位置都留空，得到的就是一个自由探索的研究 Agent**——目前大多数已提交的配置正是如此。正因为单轮循环可以这样拆解，完整的算法与算法库都能自然嵌入：GEPA 的帕累托选择与反思变异、RSIHub 横跨四个位置的九个阶段、FlashRSI 覆盖三个位置的单一 `evolve`。这些适配已经验证了什么、尚未验证什么，详见[改进循环有六个可定义位置](#改进循环有六个可定义位置自由即无操作)以及 [AC001 版本发布说明](RELEASE_NOTES.md)的第 6 条。

### IV · 形态——让 Harness 走到台前

```text
you      › Make this scheduling solver faster again.
harness  › Tried a few routes; none of them good enough.
harness  › Breaking it into a configuration: task, evaluation, what to improve, budget.
harness  › Handed to the loop in the background — carry on with your work.
harness  › Found one. Verified on the held-out split; the candidate is here.
```

照常使用你自己的编程 Harness。当遇到棘手问题时，它会把问题拆解为一份运行配置，交给平台在后台运行循环，并带回在保留切分上验证通过的候选结果。它调用的入口只有三条命令——`python -m multivac_rsi.inbound submit | status | fetch`——详见[入站入口](INBOUND_ENTRY.md)与[把平台当作自己的 Harness 使用](#把平台当作自己的-harness-使用)。

### 同一循环上的更多示例

<p align="center"><img src="../assets/readme/generations.svg" width="100%" alt="第 0 代执行任务，第 1 代为自己训练一个适配器，第 2 代接棒继续。"></p>

**自我改进权重。** 处于环中心的模型既是研究者，也是被改进的对象；每一代保留一个独立的 LoRA 适配器，从而保证演化谱系全程可追溯。这一机制——基座模型加第 0 代适配器驱动第 1 代——已在 2B 模型上端到端跑通；四次晋升使分数分别变化了 +0.04 / −0.05 / −0.01 / +0.07，这**验证的是机制已跑通，而非性能提升**。

<p align="center"><img src="../assets/readme/layers.svg" width="100%" alt="三层嵌套环：L0 执行任务，L1 改写 L0 的算法，L2 改写 L1；改动在轮次边界落地。旁边，环境通过可由上层新增或改写的观测通道向循环输送信息。"></p>

**环外套环。** 内层环执行具体任务；外层环不直接做任务，而是改变内层环做任务的方式，且所有修改在轮次边界自顶向下落地。叠加多少层完全由你配置（[多层 RSI](MULTILAYER_RSI.md)）。**观测通道**同样可以被改进：Agent 通过通道观察环境，上层可以新增通道或改写现有通道（[观测机制](OBSERVATION.md)）。分层机制本身已可正常工作；但分层是否能带来净收益尚未证实，且在实际运行中也尚未观察到 Agent 自主新增观测通道的案例。

## 三类注册，其余都是配置


完整说明见[三类注册](REGISTRATIONS.md)；这里用三句话概括。

| 注册类别 | 作用 | 入口 | 当前状态 |
| --- | --- | --- | --- |
| **设备注册** | 接入一种算力。**一个后端就是一台设备** | `multivac_rsi.compute.backend` 中的协议；`multivac_rsi.backends` entry point，或进程内 `register()` | 平台提供 `local`、`docker`、`rjob`、`mock-rjob`、`mock-sandbox`。**目前只有一个设备类**（`compute_backend`）；按设计这一设备层也可描述实验仪器、机械臂与仿真器，但从未接入过第二种设备，因此该通用性尚未经过任何实际运行验证 |
| **库注册** | 将**外部库**适配到平台的循环上。适配发生在库这一层级——一旦某个库完成适配，其中的所有算法即可使用 | `multivac_rsi.library_catalog` 的六项契约（train / infer / eval / perf / base / algorithm）；托管模型服务对应 `multivac_rsi.driver_services` | 逐库状态见[库支持矩阵](LIBRARY_SUPPORT.md)；统计数量及阻塞项见[交付状态](DELIVERY_STATE.md) |
| **算法注册** | 注册放置在循环某一位置上的算法对象 | `multivac_rsi.loop_operations` | 该组最初故意留空（平台提供流水线，不预置具体方法）。目前其中只有**一个**条目：分层（layering）。`loop_operations/` 目录下还存放了另外两个已适配的对比算法（RSIHub、FlashRSI），它们**故意未做注册**，而是由配置按可导入属性直接点名引用——详见[三类注册](REGISTRATIONS.md) |

除此之外的一切都是配置内部的**选择点**，而非第四类注册：任务选用哪个评测插件、选用哪种任务初始化（Task Setup）、Agent 选用哪种 Harness 引擎、Driver 选用哪种边界检查、Monitor 选用哪种审查规则。

## 技术亮点


### Agent 主导研究，Host 守住边界

研究循环（改什么、跑什么、何时评测、最终交付哪个候选）完全由 Agent 自主决定；Host 不提供任何研究规划器，也不会代 Agent 挑选候选结果。Host 负责强制执行的是边界：角色权限、预算与截止时间、租约策略、固定评测协议、凭据隔离与轨迹审计。私有评测数据始终保留在 Host 侧，Agent 只能看到任务声明允许公开的反馈粒度——`aggregate`（总体单一数值）、`per_task`（每个实例一行）、`none`（`multivac_rsi.eval_config.FEEDBACKS`）。

### 改进循环有六个可定义位置，自由即无操作

单轮循环由三个主模块构成：**观察 → 修改 → 实验 → 观察**，这样走完一圈就是我们所说的“一轮（round）”。可定义的位置分为两类，共六个：三个主模块各自的**内部填充**，以及模块之间的三个**衔接处**（观察→修改、修改→实验、实验→观察，其中最后一个闭合整圈循环）。

**完全不排布操作，就是彻底的自由。** 当循环没有排布任何操作时，`is_agent_driven` 为 true，整圈循环中不会预排任何步骤，由 Agent 自主决定何时调用 `eval.submit_attempt`——目前 89 份运行配置中有 80 份正是这种形式（它们完全没有 `loop` 键，省略该键也不会导致加载失败）。因此，平台不需要专门设计一个代表“由 Agent 决定顺序”的操作：拿掉所有操作本身就是把自由还给 Agent，这不是一种需要开关切换的模式。

**但“某个位置为空”与“某个位置归属 Agent”是两码事，写法也不同。** 如果一份声明中确实配置了操作，而其中某个位置未被填充，那么该位置就是单纯的**无人声明**（`missing_positions()`），平台不会再将其隐式推断为归属 Agent——因为一旦做隐式推断，“交给了 Agent 但无人执行”与“从一开始就无人声明该位置”在日志里就会变成同一行记录。若要让 Agent 执行某个位置，需显式写出 `{"performer": "agent"}`；若要声明某个位置是故意不由任何人执行，则写 `{"nobody": "<reason>"}`。如果你既想要“完全自由”，又希望将这一结构明确记录在案，`LoopStructure.all_free()` 会将**五个**操作位置声明给 Agent，并将计费评测位置声明给框架（打分归框架管，Agent 只决定何时提交）。

**只要循环本身实际运行，声明给 Agent 的位置就确实会被执行。** 它通过“工位（desk）”机制进行交接——即在 `<run_dir>/loop/desk/`（`multivac_rsi.human_step`）下为每个步骤维护一组 `request.json` / `result.json` / `outcome.json` 的目录协议——负责应答的是该循环为自己声明的 Driver（`loop.driver`）：如果 Driver 返回有限数值，则记录该数值；如果返回其他内容，则记录为拒绝回答并写明原因。等待时长以及无人应答时的处理方式由 `overrides.outside_step`（`deadline_s`，以及 `re_ask` / `carry_forward` / `stop`）声明。你需要注意的一个边界情况是：`is_agent_driven` 只检查“是否存在已排布的工作”，因此如果一个循环**仅**声明了 `nobody` 且 Agent 没有任何已排布的工作，Host 会跳过整圈循环，这些位置不会写下任何一行日志，工位目录也完全不会被启用——详见[已知问题](KNOWN_ISSUES.md)第 10 条。

**轮数不必是一个固定数字。** 当 `loop.rounds` 设为 `"until_stop"` 时，在每一圈开始前都会询问该次运行的停止策略是否允许继续下一次尝试（`EvalBroker.research_closed()`）——这与 Agent 自主提交时所受的检查是同一个问题，从而确保“声明了 until_stop 的循环”与“Agent 自主提交”在“研究何时结束”这一问题上绝不会出现两种不同答案。由于单独使用 `agent_decides` 永远不会自动终止，该组合会在第一圈开始前即被拒绝，而不是等到耗尽预算后才暴露问题。

**由谁挑选最终候选同样是一条显式声明。** `loop.selection` 指定在本轮循环结束后由谁挑选最终候选，默认值为 `{"performer": "agent"}`。过去平台没有提供这一声明方式：在配置化循环内部，`request_final` 只能从门控（即 Agent）或算法包自身的 bench 路径触发，导致算法**完全没有途径**自行完成最终选定——这（而非归因判断）正是 `ac001-val-gepa-20261106a` 最终落定在自由 Agent 的候选产物而非 GEPA 第四轮候选产物上的原因。

**`newloop` 即递归本身**：一个 `newloop` 操作就是另一整圈完整的三模块循环，它所观察的对象是下一层循环的轨迹与结果。因此，分层并不是第二套机制，而是同一结构作用于另一种对象之上。

**配置化循环现在可以独立跑完一整轮。** 它可以声明自己要调用的模型（`loop.driver`，其句柄与 Agent 的句柄采用相同方式封装，因此算法消耗的 token 从同一份预算中扣减，同时也是上述工位机制的应答方）；框架会在门控前自行把任务声明的基准参考评测（reference evaluation）完整跑完（等待超时由 `loop.reference_timeout_s` 指定，默认为 1 小时）；候选产物会自行声明修改了哪个表面（`changed_surface`）以及是否与早先尝试重复（`repeats_earlier`），框架根据这两项声明决定提交还是停止；步骤记录行还会记下操作**自身的陈述**（`stated`），超出长度限制时记为 `{truncated_chars, head}` 以明确告知发生了截断。详见[改进循环中的位置](IMPROVEMENT_LOOP_STEPS.md)。

### 分层是一个注册算法对象，而非平台内置组件

分层是 `multivac_rsi.loop_operations` 中的一个注册条目（`src/multivac_rsi/loop_operations/layer.py`），其选用方式与任务包自带的操作完全一致。原有的 `layers.py` 已退役。

目前保留下来的是 `src/multivac_rsi/layer_link.py`，它存在的理由只有一个：**多层栈中的每一层都是一个独立的操作系统进程**。L(k−1) 是一个拥有独立 Agent、独立门控与独立评测会话的子运行，Lk 的执行器无法直接步入它的循环位置——那些位置正由另一个进程中的另一个 Agent 驱动执行。因此，**声明是递归的，但执行不会扁平化为单一进程**：`layer_link` 负责的正是这一跨进程衔接本身（在子运行的控制套接字上挂起与释放边界、将修改后的 Harness 安装到下层 Agent 绑定的工作区、授权通过 SSH 进入其租约环境）。

分层的**机制**已经跑通；**分层是否能带来净收益**则是另一个问题，目前尚未得到证实，详见 [AC001 版本发布说明](RELEASE_NOTES.md)第 1 条。

### 同一套代码库，通过配置切换任务

一个任务 = 一个任务包（数据、检查器、数据切分、停止策略、反馈粒度）+ 一份运行配置（选用哪些已注册的评测、训练与推理插件及其参数）。新增一个任务通常只需编写配置；只有当出现全新**类型**的评测方式时，才需要编写可复用的评测插件——例如五个 CPU 求解器任务共用同一个 `solver-checker`。

### 评测完全可配置

注册在 `multivac_rsi.task_evaluations` 中的条目**自带角色声明**（写作 entry point 的 extra 标记：`name = "module:Attr [role]"`），因此只需阅读 `pyproject.toml` 或已安装的 `entry_points.txt`，无需打开背后的模块源码就能知道某个名称的职责；如果声明的角色与实际加载的插件不匹配，运行会在启动之初立即报错退出。目前只有两种角色：`scorer`（对候选打分）与 `selection`（完全不打分，仅做选择）。

单次运行可以配置**零个、一个或多个**评测 profile，也可以在同一运行中混用不同权限的 profile。`train` / `gate` / `sealed` 只是**某些任务所配置的取值**外加内置级别名称，**并非平台硬性要求**，更不是“固定的三套切分”。逐实例反馈（每个实例各自的 `measured_value` 与 `record_value`）现已成为可声明的模式；目前实际产出此类逐行结果的评测器只有一个（`solver-checker`）。详见[评测调用级别](EVAL_INVOCATION_LEVELS.md)。

### 可插拔算力：每个后端都是一台设备

`ComputeBackend` 只需实现少量核心操作——租约申请（lease）/ 状态查询（status）/ 命令执行（exec）/ 文件拷贝（copy）/ 日志获取（logs）/ 用量统计（usage）/ 销毁释放（destroy）等——并**如实**声明自身能力（GPU、网络隔离、挂载、会话、排队、抢占等）。当不满足网关策略时，系统直接拒绝，绝不静默降级。每个后端都被封装为一台 SCP-Lab 设备，且每次调用都会生成执行记录。详见[算力适配器契约](ADAPTER_CONTRACT.md)。

### 支持任意 Agent：Driver 与 Harness 解耦

Agent 的模型（Driver）与 Agent 的运行时（Harness）彼此独立配置，并且二者都与正在接受训练和评测的目标模型完全分离。

内置 Harness 引擎直接在代码的 `src/multivac_rsi/harness_engine.py` `BUILTIN_ENGINES` 中声明：`claude-code`、`codex`、`dsh`、`opencode`、`pi`。entry point 组 `multivac_rsi.harness_engines` **纯粹用于增量扩展**——仅供平台未内置的外部引擎使用。将内置引擎声明在代码中而非发行包元数据里，并非代码风格偏好；如果反过来做，运行根本无法启动：**entry point 组无法传递到 worker 端。** 控制器运行在 `git archive HEAD` 生成的快照上（`src/multivac_rsi.egg-info` 被 gitignore 忽略，`git archive` 不会写入它；如今虽已由 `multivac_rsi.snapshot_metadata` 在事后生成进归档，因此控制器这一半的限制已消除），但 worker 运行的是受保护的运行时包（其所有成员必须位于 `src/multivac_rsi/` 内部，而这一范围无法容纳 `egg-info`——这一半限制无法消除，且单凭这一半就决定了必须写在代码中）。只要这里犯错一次，所有运行都会在第一行因 `unknown harness` 而中止。执行 `python -m multivac_rsi.harness_engine` 可打印完整的引擎注册表。

`opencode` 与 `pi` 此后均已在主路径上完成实测：截至 2026-11-10，分别完成了 **10 次与 7 次运行**，各有一份示例配置，且各有一次运行达到 `ok: true`（`ac001-val-opencode-20261105n`、`ac001-val-pi-20261105h`）。此处早先曾写它们在这两项上的计数均为零——那在当时属实，自 2026-11-05 起已不再如此；详见 [AC001 版本发布说明](RELEASE_NOTES.md)第 3 条与 [Harness 可用性矩阵](HARNESS_AVAILABILITY.md)。

Driver 可以是任何支持 Chat Completions、Responses 或 Anthropic Messages 协议的模型服务，也可以是由平台部署并托管的本地模型。Driver 请求会经过控制侧的计量代理，所消耗的 token 用量直接计入当次运行的预算。

### 托管模型服务的契约与具体推理服务库无关

输入一个权重位置、一个定版镜像和一份资源声明；输出一个兼容 OpenAI 协议的端点。该契约定义在 `src/multivac_rsi/driver_services/contract.py` 中，其中没有任何具体推理服务库的名字：DEPLOY 租约、权重传输、就绪等待、进程身份绑定、请求边界探针、固定单 token 结算以及经审查的回执，全部包含在契约内。留给具体实现的，只有真正属于那个库自身的部分。因此，再接入一个新的推理服务库，只需在 `multivac_rsi.driver_services` 中增加一行注册，平台本身无需任何改动。`managed-vllm` 是第一个实现，`managed-sglang` 是第二个——**但第二个尚未在此实际启动过服务，目前也没有任何定版镜像包含它**。详见[托管模型服务](MANAGED_DRIVER_SERVICES.md)。

### 把平台当作自己的 Harness 使用

用户按日常习惯对编程 Harness 说一句话，平台在背后运行改进循环，并将产物回写到真实目标上（Harness、权重或 skill）。这既不是第二个独立产品，也不是某种特殊模式：没有任何开关用来开启它，以这种方式驱动的运行就是一次普通运行。

循环中还可以包含**由人工执行的位置**：平台将请求作为 JSON 文件写入人工或外部系统可读的目录，等待至可配置的截止时间，随后将结果记录为 `returned`、`declined` 或 `unreturned`；无人应答时的处理逻辑同样可以声明。人工返回的数值会打上来源标签，绝不会与平台自身的封闭评测结果混为一谈。

详见[由单条指令驱动循环](DSH_INSTRUCTION_PATH.md)；哪一步已经跑通、哪一步代码已就绪但尚未经过实测验证，都在该页逐一写明。

### 站点参数与凭据始终留在仓库之外

每台机器维护一份站点配置，**存放在所有代码检出目录之外**：`$XDG_CONFIG_HOME/multivac-rsi/site.json`（默认为 `~/.config/multivac-rsi/site.json`），与其引用的凭据文件放在一起。提交进仓库的配置文件只写 `{site:NAME}` 占位符，真实数值永不入库。代码检出目录本身是一次性的（新建 worktree、`git clean -xdf`、冻结快照），如果把站点配置放进检出目录，就会变成每个检出目录各执一份拷贝、各自漂移失步。

泄漏检查采用**故障封闭（fail-closed）**策略：当机器上存在 multivac-rsi 配置目录却找不到任何有效 profile 时，`scripts/site_leak_check.py` 会拒绝给出判定，而不是报告“干净（clean）”——一个什么都没检查就放行通过的检查，比没有检查更危险。

### 可审计、可复现

在运行启动前，当前已提交的 HEAD 会被归档为只读快照；预算账本、统一门控审计日志、运行轨迹以及原生会话追踪记录（已脱敏凭据）全部落盘保存；运行既可以从检查点恢复，也可以从已记录的运行节点分叉（fork）出新运行。

### 控制台目前支持的能力

平台提供两个控制台，目前均可直接使用：

- **Monitor 监控控制台**（`multivac-rsi-monitor`）：**只读** Web 界面——提供运行总览、近期动作、评测曲线与回执、改进阶梯图，以及预算与租约的可观测性视图。它仅绑定本地回环地址（loopback）；远程访问请使用 SSH 隧道。
- **运行管理控制台**（终端形态为 `python -m multivac_rsi.runs`，同一套事实数据的 Web 形态为 `multivac_rsi.runs_web`）：列出当前站点的所有运行、实时观察单次运行、启动 / 停止 / 重放运行、横向对比多次运行、按存储占用回收空间。重放一次运行需要该次运行留下的启动输入信息；较早期的运行没有保存这些信息，此时控制台会直接说明无法重放，而不会自行猜测。**所有写操作默认一律关闭，且拆分为两项独立权限**：`--web-allow-release` 允许页面回收存储（走相同的保护检查与输入确认流程），`--web-allow-launch` 允许页面启动 / 停止 / 重放运行——后者会消耗站点算力，因此不与存储回收共用同一个开关。终端形态的快捷键与底部状态栏完全一致：`enter` 观察、`d` 回收、`p` 置顶、`g` 归集、`s` 排序、`w` 打开 Web 页面、`r` 刷新、`q` 退出、`j`/`k` 上下移动、`/` 搜索。

**“一个能够触达所有功能的完整终端与 Web 界面”是目标，而非当前现状。** 目前明确还做不到的几件事包括：运行中会话的完整原生消息尚未实现连续流式推送，因此在会话结束归档之前，界面看不到尚未归档的消息；真正的 N 层遥测、GPU 遥测采集以及统计显著性推断均不在已完成条目之列。详见 [Monitor 监控控制台](MONITOR_CONSOLE.md)。

## 架构概览


```mermaid
flowchart LR
    subgraph CFG["配置（Configuration）"]
        TP["任务包（Task package）<br/>数据 · 检查器 · 数据切分 · 停止策略"]
        RC["运行配置（Run configuration）<br/>插件选择 · 预算 · Agent · 循环结构"]
        SP["站点配置 — 每机一份，位于检出目录之外<br/>目录 · 网关 · 镜像仓库 · 凭据文件"]
    end
    subgraph HOST["Host 控制平面"]
        GW["PolicyGateway<br/>角色权限 · 预算 · 租约策略"]
        AG["AgentGate（统一门控）"]
        EB["EvalBroker<br/>私有评测 · 反馈投影"]
        MO["轨迹与审计"]
        DP["Driver 计量代理"]
    end
    subgraph DEV["计算设备 — SCP-Lab profile，唯一设备类为 compute_backend"]
        B1["local / docker"]
        B2["rjob 集群"]
        B3["自定义后端<br/>设备注册"]
    end
    subgraph AGENT["Agent worker"]
        H["Harness 引擎<br/>claude-code · codex · dsh · opencode · pi"]
    end
    LLM[("Driver 模型服务")]
    TP --> HOST
    RC --> HOST
    SP --> HOST
    H -- "lease / eval / train" --> AG --> GW --> DEV
    H -- "模型请求" --> DP --> LLM
    EB --> DEV
    EB -- "允许公开的反馈" --> AG
    MO -. "审计" .- AG
    HOST -- "启动 worker" --> DEV
```

**核心心智模型**

- **任务包**定义任务是什么、如何打分以及 Agent 可以看到什么；**运行配置**定义本次运行使用哪些插件、多少预算、哪个 Agent 以及循环结构如何组织；**站点配置**定义当前机房的目录、网关与镜像仓库位置。
- **Host** 只做边界强制执行：Agent 的每个请求都依次经过 `AgentGate` → `PolicyGateway`，只有在获准、计费并记账之后才会真正到达计算设备。
- **EvalBroker** 将私有评测数据保存在 Host 侧，并按照任务声明的反馈粒度向 Agent 投影评测结果。
- **可观测性**横切整个系统，全程只读，绝不会把隐藏答案写进 Agent 的工作区。

### 端到端运行流程

1. `launch_example.py` 读取本机站点配置，将当前已提交的 HEAD 归档为只读快照，绑定 `{site:NAME}`，并在校验配置与插件无误后启动控制器。
2. Host 冻结任务权威定义（task authority），创建预算账本与统一门控，并通过算力后端启动 Agent worker。
3. 按配置约定，首先运行基准参考评测（baseline），随后正式进入研究循环：循环结构中非空的位置按声明依次执行，**未排布操作的位置归属 Agent**——由其自主申请租约、执行训练、运行推理并开展自检。
4. Agent 通过 `eval.submit` 冻结候选产物并发起评测请求；`EvalBroker` 在私有租约中运行固定评测，并仅返回允许公开的反馈信息。
5. Agent 根据反馈决定下一轮研究方向，或通过 `request_final` 选定最终候选；停止条件（轮数、时间、目标分数、预算）由 Host 强制执行。
6. 在保留集 / 测试集切分上运行固定的最终评测，Host 回收所有租约并写出运行报告；对于多层栈运行，在每个 L0 轮次边界上，上层都会自顶向下审视并修改下层的 Harness。

## 项目目录结构


```text
src/multivac_rsi/
├── run_config.py, task_package.py, run_intent.py   配置组装，冻结任务权威定义
├── host.py, budget.py, monitor.py                   Host、预算与账本、审计
├── agent_gate.py, agent_cli.py, eval_broker.py      Agent 的唯一入口与评测生命周期
├── eval_config.py, eval_levels.py                   反馈粒度、评测 profile 与调用级别
├── compute/                                         网关、租约、设备运行时、算力后端（local/docker/rjob）
├── compute/scp_profile.py                           SCP-Lab 设备描述（唯一设备类为 compute_backend）
├── runner/                                          Agent worker 进程、Harness 引擎、原生追踪记录
├── harness_engine.py                                声明内置 Harness 引擎的唯一位置（BUILTIN_ENGINES）
├── driver_services/                                 托管模型服务：contract.py 为与具体库无关的统一契约
├── task_setups/, task_evaluations/layer.py         通用任务准备；分层选择角色（内核不注册任何打分器）
├── plugin_trees.py, evaluation_runtime.py           插件发行包发现机制；评测适配器注册表
├── loop_structure.py, loop_runner.py, loop_host.py  改进循环的六个位置及其执行与装配
├── loop_operations/                                 已注册算法对象（仅含分层算法），外加两个故意未注册的适配算法
├── layer_link.py, child_runs.py, self_iteration.py  多层栈跨进程连接，以及自我迭代机制
├── human_step.py, write_back.py                     由人工执行的位置，以及产物回写
├── library_catalog.py, site_profile.py              可点名引用的库目录；解析本机站点配置的唯一位置
├── run_nodes.py, storage.py                         运行节点分叉（fork）、存储上限与空间回收
├── runs.py, run_facts.py, run_chart.py              终端形态的运行管理控制台（列表、观察、回收）
├── runs_web.py, run_control.py, run_compare.py      同一控制台的 Web 形态；启动/停止/重放；多次运行横向对比
└── monitoring/                                      只读 Monitor 监控控制台（无外部依赖）
examples/
├── task_packages/     每个任务一个独立目录
├── run_configs/       各任务的运行配置与多层栈配置
├── config_fragments/  可叠加组合的配置片段（Agent、模型、访问预设、停止条件）
├── algorithm_packages/ 将外部改进算法接入循环位置的示例
├── sites/example.json 站点配置模板（真实站点配置存放在 ~/.config/multivac-rsi/，不提交入库）
└── plugins/           用户自定义算力插件与评测插件示例
plugins/               独立评测插件发行包（GPQA、AIME、Harbor、AAR、ai4ai、求解器、评测框架适配器），各自拥有独立的 pyproject.toml
docker/agent-runner/   Agent worker 镜像与离线 wheel 包
scripts/               launch_example.py、site_leak_check.py、attempt_curves.py 等脚本
tests/                 单元测试、协议一致性测试与端到端替身（double）测试
```

### Host 与统一门控（Gate）

`Host` 仅初始化一次并立即冻结任务权威定义；`AgentGate` 是 Agent 进程访问平台的唯一通道（`multivac-rsi lease …`、`multivac-rsi eval …`），默认通过 worker 内部的 Unix 中继转发，从而确保访问令牌永远不会进入 shell 环境变量。详见 [Agent CLI](AGENT_CLI.md)。

### 算力与设备

`compute/` 中的 `PolicyGateway` 是唯一的策略决策点，所有算力后端均封装为 SCP-Lab 设备，执行记录写入 `<run_dir>/compute_device.jsonl`。详见[算力适配器契约](ADAPTER_CONTRACT.md)与 [SCP-Lab 设备 profile](SCP_LAB_COMPUTE_PROFILE.md)。

### 评测

所有评测都是插件，没有任何一个评测器内置于平台核心中。GPQA、AIME、Harbor、AAR、`solver-checker`、各类评测框架适配器（`lm_eval_harness`、`inspect_ai` 等）以及其余评测器，都是 `plugins/` 下独立的发行包，分别注册在 `multivac_rsi.task_evaluations`（各自携带角色声明）和 `multivac_rsi.evaluation_adapters` 中，且仅通过这些 entry point 发现——与第三方插件的接入方式完全一致。内核仅注册 `layer`（`selection` 选择角色）以及传输适配器 `command` 与 `evaluation_group`，不注册任何打分逻辑。外部评测框架只需适配一次，即可成为一*组*评测插件：通过 `evaluation.plugin = "lm-eval"` 配合 `options.tasks`，或直接写 `"lm-eval:<task>"`，即可选用 lm-evaluation-harness 支持的任意任务；配合 `score_only` 即可作为无 Agent 参与的纯评测任务运行。详见[评测适配器](EVALUATION_ADAPTERS.md)与[评测插件组](../EVALUATION_PLUGIN_GROUPS.md)。

### Agent 运行时

`harness_engine.py` 是声明引擎名称的唯一位置，各引擎的具体实现位于 `runner/engines.py`。关于 Driver 的通信协议、输出上限以及计量代理，详见 [Agent Driver](AGENT_DRIVERS.md)。

### 观测（Observation）

`observation/` 定义了谁在何时以何种形态看到什么：面向两个角色（`outer_agent`，即 RSI 研究 Agent；`inner_model`，即被测目标模型）的数据源、观测通道、变换与投递机制、运行配置中的 `observation:` 字段、引擎 × 模型能力矩阵，以及在启动预检阶段拒绝无法接收必需观测通道的角色的校验机制。详见[观测机制](OBSERVATION.md)与[图像输入](IMAGE_INPUT.md)。
