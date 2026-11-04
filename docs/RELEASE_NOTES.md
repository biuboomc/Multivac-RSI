# Multivac AC001 发布说明

产品叫 **Multivac**，开发版本按 **AC001、AC002……** 编号；这一版是 AC001。
Python 包仍然叫 `rsiplat`（import 名、发行包名、`src/rsiplat/` 目录、entry-point
前缀都不变），包名的改动排在验证运行之后的单独一遍里。一个 wheel 报的版本号是
`pyproject.toml` 的 `version`（PEP 440，`0.1.0`）；`AC001` 是发布名，声明在
`src/rsiplat/__init__.py` 的 `RELEASE_NAME`，不是 PEP 440 版本号。

日期：2026-11-03。本页分两部分：**必须先读的披露**，然后是这一版有什么。

披露在前面，因为下面每一条都是"机制跑通了，但效果没有被证明"或者"接好了，但从来
没有被跑过"。这两种事和"做到了"不是一回事，这一页不会把它们写成做到了。
使用中会遇到的已知缺陷另见[已知问题](KNOWN_ISSUES.md)。

## 必须先读的披露

### 1. 分层的收益没有被证明

**机制是通的。** 一个层栈按声明跑起来、层按轮次边界自上而下激活、上层真的改写了
下层的 harness 并被下一轮读到——这些有运行为证，见[多层 RSI](MULTILAYER_RSI.md)。

**收益不是通的。** 全平台只有一个任务做过配对比较：EPFL LUT-6 工艺映射
（`examples/task_packages/epfl_lut6_synthesis`），指标 `mean_lut_ratio`，方向
**minimize**（越小越好）。在这个任务上一共有**四个有效种子**，每个种子报它自己的
held-out（sealed，`test` 划分）分数：

| 臂 | 运行 | gate（`validation`，n=5） | held-out（`test`，n=7） |
| --- | --- | --- | --- |
| 单层 | `epfl6-single-20261102a` | 1.1847648785224394 | **1.6071099808957576** |
| 单层 | `epfl6-single-20261102d` | 1.1370633848915346 | **1.5295853601153182** |
| 单层 | `epfl6-single-20261103e` | 1.219692343379845 | **1.5346480603534352** |
| 三层 | `epfl6-layered-20261102c` 的 L0 | 1.1597553554832243 | **1.5132359001379403** |

参考 solver 的基线：gate 1.5773059818086757，held-out 1.9255725086499347。

把这四个数放在一起，结论是**这个设计分辨不出有没有效果**：

* 单层臂两个种子之间的 held-out 差距是 **0.0775**
  （1.6071099808957576 − 1.5295853601153182 = 0.0775246207804394）。
* 分层相对它配对的那个对照（`epfl6-single-20261102d`）的优势是 **0.0163**
  （1.5295853601153182 − 1.5132359001379403 = 0.0163494599773779）——
  大约是上面那个噪声的**五分之一**（0.0163494599773779 / 0.0775246207804394 = 0.211）。
* 把 0.0775 当作单臂标准差，两臂差的标准误是 `0.0775 × sqrt(2/n)`：
  n=3 时是 0.0633，仍然是那个 0.0163 效应的**约四倍**。所以每臂三个种子的设计
  从一开始就分辨不了它要测的东西，再跑完也分辨不了。

**而且在这个任务上，gate 上赢的那一臂在 held-out 上输了。** 上表里 gate 最好的是
`epfl6-single-20261102d`（1.1371），held-out 最好的是分层臂（1.5132）；
`epfl6-single-20261102a` 的 gate 比 `epfl6-single-20261103e` 好（1.1848 对
1.2197），held-out 却更差（1.6071 对 1.5346）。同一现象在外部算法那组里更极端：
`hyperagents` 的 gate 是那一组里最好的（1.4988766002620422），held-out 是最差的
（1.9382473899997912），比 1.9255725086499347 的基线还差。

所以：**gate 上的噪声绝不能带到 held-out 上去。** 每个种子的 gate 分和 held-out
分分开报，不取其中更好的那个，不平均，不用其中一个替另一个说话。

**怎么核的。** 每个单层臂的 held-out 数取自该运行自己的
`control/monitor_result.json` 的 `task_finalization.metrics.selected.mean_lut_ratio`，
并与 `final_evaluation/selected/receipt.json` 一致；分层臂的取自
`epfl6-layered-20261102c/children/<L1>/run/children/<L0>/run/final_evaluation/selected/receipt.json`——
栈里只有 L0 被评测。gate 数取自每个运行所选中的那次 attempt 自己的
`heval/evaluation_runs/<attempt>/receipt.json`，四个运行选中的都是自己 gate 最好的
那次。四个之外的 epfl6 运行没有进入计数，原因各自明确：
`epfl6-layered-20261102b` 里不含任何分层（已记录为无效种子），
`epfl6-layered-20261103f` 的 L0 控制器以 returncode 1 退出，
`epfl6-layered-20261103g`、`epfl6-single-20261103h`、`epfl6-single-20261104j`、
`epfl6-single-20261104k` 没有写出 held-out 结果。
过程记录在 `artifacts/epfl6-layering-20261102/HANDOFF.md`。

**"只有一个任务做过配对比较"也是数出来的，不是引用来的。** 把运行根目录下每一个
写出了 held-out 结果（`control/monitor_result.json` 里有
`task_finalization.metrics.selected`）的运行列出来，层栈的那一份在嵌套的子运行里，
所以连 `children/` 一起扫。得到的全部结果是：

| 任务族 | 单层臂 | 层栈臂 | 为什么它不能测分层 |
| --- | --- | --- | --- |
| EPFL LUT-6 | 3 | 1 | — 它就是上表那四个种子，是唯一的配对比较 |
| IEA37 风电场布局 | 0 | 2（−0.0263、−0.0240） | **没有任何单层臂写出过 held-out 结果**，所以没有对照 |
| ROADEF 2026 SR | 0 | 2（−0.5062、−0.6569） | 同上，没有对照 |
| EPFL LUT-6（10-27 的 opus55 栈） | 0 | 1（1.4008） | 它的提交、模型和预算都和上面那四个种子不同，不能当它们的第四个层栈种子用 |
| GPQA | 1（0.37） | 1（0.37） | 两臂得到同一个数 |
| astra / framing 系列 | 9（都是 578.0） | 13（都是 578.0） | 两臂的每一次都落在同一个值上，这个任务没有可分的余量 |
| fs008 / p008 系列 | 4（都是 103.0） | 6（都是 103.0） | 同上，没有可分的余量 |

所以不是"别的任务还没来得及比"，而是**别的任务目前比不了**：要么缺对照臂，要么两臂
落在同一个数上。一个所有臂都给出同一个值的任务，无论跑多少次都不能说明分层有没有用。

### 2. 外部算法的结果全部是 n=1

把别人形状的改进算法接到平台的循环、改进对象、调用级别和声明上，这件事跑通了，
三个算法各自跑出了真实结果。但**每一行都是 n=1，两行之间的差不是效果的证据**。

同一任务（EPFL LUT-6），`mean_lut_ratio`，越小越好：

| 算法 | gate：基线 → 最好 | held-out：基线 → 最好 | 评测调用 | 计费 |
| --- | --- | --- | --- | --- |
| RSIHub `hill_climb` | 1.5773059818086757 → 1.534454103289038 | 1.925572508649935 → **1.8864432886522786** | 27 | 15 |
| FlashRSI OPRO | 1.5773059818086757 → 1.5637985612024479 | 1.925572508649935 → **1.9028668580363919** | 124 | 4 |
| RSIHub `hyperagents` | 1.5773059818086757 → 1.4988766002620422 | 1.925572508649935 → **1.9382473899997912** | 26 | 14 |

**怎么核的。** 三行各自读自己运行目录下的 `summary.json`：`best.gate_mean_lut_ratio`、
`held_out.baseline.mean_lut_ratio`、`held_out.best.mean_lut_ratio`、
`evaluator_calls`、`billed_attempts`。每个算法只有一个结果，没有任何一个算法换过
种子；2026-11-03 对同样三个算法做过一次重跑（`r14-hillclimb-20261103a`、
`r14-opro-20261103a`、`r14-hyperagents-20261103a`），四项数字与 11-02 那三次
**逐位相同**，所以那是确定性复现，不是第二个种子。换句话说：每个算法 n=1，而且
重跑不会把 n 变成 2。同一批算法另有几次只验结构、没有写出 held-out 结果的短运行
（`looprunner-*`，3 到 122 次评测调用），它们不构成种子，也没有进入上表。

这三行也不能和上一节的分层数字放在一起比：预算不同，循环里没有 Agent。

### 3. `opencode` 和 `pi` 已适配，但从未被跑过

两个 harness 引擎都注册在 `src/rsiplat/harness_engine.py` 的 `BUILTIN_ENGINES` 里，
都能被探针启动起来，**零次运行、零个示例配置**。

**怎么数的。** 示例配置：在 `examples/` 下按 `"harness": "<id>"` 这个键统计**出现
次数**——`dsh` 47、`claude-code` 15、`codex` 8，`opencode` 和 `pi` 各 0。合计 70 次，
分布在 63 个文件里（有文件写了两次），所以
[harness 可用性矩阵](HARNESS_AVAILABILITY.md)报的 63 是文件数，不是另一个结果。运行：读本
部署运行根目录下每个顶层运行目录自己的 `control/run_config.json`（较老的运行是
`run_config.json`）的 `agent.harness` 字段——121 个顶层目录里 118 个带运行配置
（其余三个根本没有运行配置，不计入），`codex` 46、`claude-code` 37、`dsh` 35，
`opencode` 和 `pi` 各 0。

那三个不带运行配置的目录是 `adapter-smoke-20261102`、`nsprobe-20261102` 和
`algorithm_packages`。**第三个不是一次运行，是一个容器**：外部算法的运行目录都在
它下面（`r14-hillclimb-20261103a`、`r14-opro-20261103a`、`r14-hyperagents-20261103a`、
`r14-smoke-20261102a` 和四次 `looprunner-*`）。所以上面这张 harness 统计里**没有**
这八次运行——它们的循环里本来就没有 Agent（见第 2 条），数它们会把"哪个 harness 被用过"
算错。它们各自的数字见 `artifacts/r14-external-algorithms-20261103/HANDOFF.md`。

所以这两个引擎的状态是"适配了、注册了、探针能起"，仅此而已。同一张表的逐项状态由
`scripts/harness_availability_probe.py` 生成，见
[harness 可用性矩阵](HARNESS_AVAILABILITY.md)。

### 4. `managed-sglang` 在这里从未服务过

托管模型服务的契约是库中立的（`src/rsiplat/driver_services/contract.py`），
`managed-vllm` 是它的一个实现，`managed-sglang` 是第二个。第二个的每一个参数和
响应字段都是从锁定的 0.5.6 版本里读出来的而不是猜的，但**它在这里一次都没有起过
服务**：这个集群上跑过的只有 SGLang 的进程内 Engine，它的 HTTP 服务器没有跑过。

**而且没有任何定版镜像带它**，所以今天没有一份配置能给它指定镜像：随发行版提供的
片段 `examples/config_fragments/driver_service_managed_sglang.json` 的 `image`
字段是一个占位符（`{site:user_images}@sha256:REPLACE_WITH_SGLANG_IMAGE_DIGEST`），
需要先构建并定版一个带 SGLang 的镜像才能填。

**怎么核的。** 上面 118 份运行配置里 `driver_service.plugin` 字段的取值：没有一份
选了任何托管模型服务，所以 `managed-sglang` 是 0 次；`examples/` 里只有那一个片段
提到它，片段的镜像摘要是占位符；SGLang 的锁定与镜像状态见
[库支持矩阵](LIBRARY_SUPPORT.md) 的 `sglang` 一行。

这一句**不要读成**"托管模型服务从没服务过"：`managed-vllm` 起过真实的服务，证据在
`docs/evidence/2026-10-11-managed-serve-lifecycle-proof.json` 和
`docs/evidence/2026-10-11-managed-serve-observer-refusal.json`，只是那几次的运行目录
现在已经不在运行根目录里，所以上面那 118 份里数不到它。没有服务过的是
`managed-sglang` 这一个实现。

### 5. 设备层只注册了一个设备类

`src/rsiplat/compute/scp_profile.py` 的 `DEVICE_CLASS` 是 `compute_backend`，
这是平台存在的**唯一一个**设备类。设备这一层在设计上也能描述别的东西，但那是设计允许，
不是验证过的事实：第二种设备从来没有接进来过。

**怎么数的。** 在 `src/` 里搜设备类的声明，只有这一处；它也是设备描述里唯一会
出现的 `device_class` 取值。见[三类注册](REGISTRATIONS.md#一设备注册)。

## 这一版有什么

### 三类注册，其余都是配置

使用者面对的注册只有三类——**设备注册**、**库注册**、**算法注册**；别的东西都是
配置。这是本版文档的组织方式，详见[三类注册](REGISTRATIONS.md)，那一页同时给出
代码实际读取的 entry point 组数（10）和 `pyproject.toml` 声明的组数（6），以及
差额那 4 个纯扩展点分别是什么。

### 分层不再是平台组件

分层是 `rsiplat.loop_operations` 里的一个注册算法对象
（`src/rsiplat/loop_operations/layer.py`），这个组因此不再是空的。
`layers.py` 退役了。留下来的是 `src/rsiplat/layer_link.py`，它存在的理由是：
**一个层栈每层是一个操作系统进程**，所以递归要跨进程，总得有东西做这个跨越。
声明会递归，执行不会压扁成一次。见[多层 RSI](MULTILAYER_RSI.md)。

### 改进循环有六个可定义的位置

三个块（observe / change / experiment）、三处填充、三处连接，共六个位置。
**自由就是没有操作**：结构为空就是 Agent 自己驱动，这是今天的默认行为，不是一个
要打开的模式。`newloop` 就是递归。见[改进循环的位置](IMPROVEMENT_LOOP_STEPS.md)。

### 评测是完全可配置的

注册条目自己带角色（entry point 的 extra），一次运行可以有**零个、一个或多个**
评测 profile，权限也可以在一次运行里混用。`train` / `gate` / `sealed` 是某个任务
配出来的取值加上内置的级别名，不是平台的要求。逐任务反馈现在是一个可以声明的
模式，不过到目前为止只有一个评测器真的产出逐实例的行（`solver-checker`）。
见[评测调用级别](EVAL_INVOCATION_LEVELS.md)。

### 模型服务的契约与 serving 库无关

契约在 `src/rsiplat/driver_services/contract.py`；`managed-vllm` 是一个实现，
`managed-sglang` 是第二个（第二个从未服务过，见上面第 4 条）。再加一个库是
`rsiplat.driver_services` 里多一行，平台不改。见[托管模型服务](MANAGED_DRIVER_SERVICES.md)。

### 站点配置每台机器一份，在所有 checkout 之外

站点配置是 `$XDG_CONFIG_HOME/rsiplat/site.json`（默认
`~/.config/rsiplat/site.json`），每台机器一份，不在任何 checkout 里。配置文件写
`{site:NAME}`，真实值不进仓库。泄漏检查**失败即关闭**：机器上有 rsiplat 配置目录
却找不到 profile 时，`scripts/site_leak_check.py` 拒绝给出结论而不是报告干净。

### 一个 agent-runner 镜像，由一个站点值点名

示例配置一律写 `{site:agent_runner_image}`，不写自己的摘要；外部部署自己构建一个
镜像，在站点配置里点名一次。见[Agent Runner 镜像](AGENT_RUNNER_IMAGE.md)。

### 人把平台当自己的 harness 来用

这条路径一直存在，但 README 和架构文档从来没有提过它，所以读这两份文档的人看不到
它。它有自己的一页：[从一句指令驱动循环](DSH_INSTRUCTION_PATH.md)。

一个人按平常的方式对一个编码 harness 说一句话，平台在后面跑一轮改进循环，产物写回
真实的东西上（harness、权重、或者一个 skill）。五步：人下指令 → Agent 把指令拆成
配置能表达的东西（任务、目标、预算、什么算改进）→ 平台跑它自己的迭代 → 结果来自
Agent 给自己定的度量，或者来自平台之外的一次部署回报 → 产物写回。

**这不是第二个产品，也不是一个模式**：没有开关打开它，这样驱动出来的运行就是一次
普通运行，渲染出来的运行配置里没有任何字段记录它从哪来。诚实地说清状态：第 2 步
（指令拆解）**跑得通但没有校验**——没有任何东西检查拆解是否忠于那句指令；第 5 步的
`copy` 形式会校验，`reference` 形式校验不了，并且它自己会这么说。

第 4 步靠的是循环里"由人执行的位置"：平台把请求写在一个人或外部系统能读到的目录里
（一个请求就是一个 JSON 文件，所以任何能写 JSON 的东西都能回答），等到一个可配置的
截止时间，然后把结果记成 `returned`、`declined` 或 `unreturned`
（`src/rsiplat/human_step.py`）。`unreturned` 是一种结果而不是一个错误；没人回答时
该怎么办现在是可以声明的（再问一次 / 带着未测量的候选继续 / 停掉运行），默认是
第二种，因为那正是以前实际发生的事。回来的数会被标上来源（平台之外一次真实部署的
结果，或者 Agent 给自己定的度量），所以它永远不会和平台自己封存的测量混在一起。

还缺的那一半要写清楚：能自己走到这个位置、主动把它交给人的 runner 还没有。今天是
调用方把一个操作和一个步骤交给它。

### 控制台今天能做什么

两个控制台，都是现在就能用的：

* **Monitor 控制台**（`rsiplat-monitor`）——**只读**的 HTTP 界面：运行概览、最近
  动作、评测曲线与回执、改进阶梯图、预算与租约观测。只绑定回环地址。
  见[Monitor 控制台](MONITOR_CONSOLE.md)。
* **运行控制台**（`python -m rsiplat.runs` 的终端形态，`runs_web` 的网页形态）——
  列出一个站点的运行、观察一个、启动 / 停止 / 重复一个（重复需要该运行留下的
  launch 输入，更早的运行没有）、对照多个运行、按存储回收。

**"一个什么都能摸到的完整终端与网页界面"是目标，不是现状。** 今天做不到的具体
几件事：运行中的完整原生消息没有持续传输，界面在会话收尾之前看不到还没归档的
消息；真实的 N 层遥测、GPU 遥测采集和统计显著性推断都不在已完成项里。

### 新 checkout 先会遇到的失败

一个刚 clone 或刚 `git worktree add` 出来的工作区**没有** `src/rsiplat.egg-info`，
缺了它平台按组名读的 entry point 一个都解析不出来，整条测试套件**在收集阶段就中断，
一个测试都跑不了**——中断的样子像是代码坏了。这件事已经把三次独立的排查带错了方向。

本版把这个数字重新量过，连症状一起变了（commit `c00377ea`）：缺 egg-info 时
`python -m pytest` 给出 `Interrupted: 1 error during collection`、0 个测试被执行；
跳过中断那一个文件继续跑是 **107 failed, 3971 passed, 23 skipped**；同一个 commit 在
有 egg-info 的工作区上是 **1 failed, 4093 passed, 23 skipped**（那 1 个是已知计时
抖动）。早先文档里记的"约 88 个失败"已经不是现在的样子，不要再引用它。

做法和原因写在[已知问题](KNOWN_ISSUES.md)第 3 条和 README 的快速开始里。
