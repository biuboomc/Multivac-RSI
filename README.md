<div align="center">

<h1>rsi-platform</h1>

<p><b>配置驱动的递归自我改进（RSI）研究平台：一套代码，任意任务、任意算力、任意 Agent。</b></p>

</div>

主 Agent 自己决定改什么、申请什么算力、何时评测、下一轮做什么、最终交哪个候选；
Host 只提供资源执行、固定评测、权限、预算、审计和 Monitor。任务之间的差别只在
任务包与运行配置里，部署之间的差别只在本地的站点配置里，平台代码里没有任何一个
任务的专用路径。

## 目录

- [📢 News](#-news)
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

- **[2026/10/27]** Monitor 新增**改进阶梯图**：横轴是整个层栈累计消耗的 token，纵轴是到当时为止
  的最好分数，每一级台阶标注 Agent 自己写的改动说明，上层 Agent 的决定画在下方的分层泳道里。
  见 [Monitor 控制台](docs/MONITOR_CONSOLE.md)。
- **[2026/10/27]** Codex 作为有预算的 Responses harness 接入（独立 profile、流中断续传、
  关闭托管 web search），worker 读取评测状态遇到 Gate 断连时自动重试。
- **[2026/10/26]** 新增五个 **CPU 求解器任务**（ROADEF 2020 RTE、EPFL LUT-6、ROADEF 2026
  段路由、MIPLIB 2017 primal、IEA37 风电场布局），全部由同一个 `solver-checker` 评测插件承载；
  新增**按分数停止**（候选达到目标分数即停）、单租约 CPU 上限、Claude Code harness profile，
  以及把所有站点相关的值移出仓库的**本地站点配置**。
- **[2026/10/26]** 阶段结果（单次运行，未做重复）：EPFL LUT-6 三层栈（Claude Code +
  claude-opus-5-5）把 held-out 平均 LUT 比从 1.9256 降到 1.4008（−27.3%）。
- **[2026/10/23]** **运行节点**：一次运行可以记录启动节点（worker 就绪、参考评测完成、Agent 未开始），
  后续运行从该节点分叉，结果与直接运行一致；新增运行与站点的**存储上限和回收工具**。
- **[2026/10/18]** **多层 RSI**：L 个常驻 Agent 叠在同一条 L0 轨迹上，只有 L0 被评测，
  上层在 L0 的轮次边界自上而下改进下一层的 harness。
- **[2026/10/17]** 每个算力后端都是一台 **SCP-Lab 设备**（统一的设备描述、状态机、执行记录与错误码）；
  只读 **Monitor 控制台**上线。
- **[2026/10/16]** 五项复现任务统一到同一个 `configured` Task Setup，任务专用的启动代码全部退役。

## 💡 Technical Highlights

### Agent 拥有研究，Host 拥有边界

研究循环（改什么、跑什么、何时评测、交哪个候选）完全由 Agent 决定；Host 不提供研究规划器，
也不替 Agent 挑选候选。Host 强制执行的是边界：角色权限、预算与截止时间、租约策略、
固定评测协议、凭据隔离和轨迹审计。私有评测数据只留在 Host 侧，Agent 只看到任务声明允许的
反馈粒度（aggregate / per-item / pass-fail）。

### 一套代码，按配置切换任务

任务 = 任务包（数据、检查器、split、停止策略、反馈粒度）+ 运行配置（选择注册的评测、训练、
推理插件及参数）。新增任务通常只写配置；只有出现新的评测**种类**时才写一个可复用的评测插件，
例如五个 CPU 求解器任务共用一个 `solver-checker`。

### 可插拔的算力：每个后端都是一台设备

`ComputeBackend` 只需实现 lease / status / exec / copy / logs / usage / destroy 等少量操作，
并**如实**声明能力（GPU、网络隔离、挂载、会话、排队、抢占……）。网关不满足策略就拒绝，
从不静默降级。内置 `local`、`docker`、`rjob` 与测试用 mock；自有集群、云、实验设备通过
`rsiplat.backends` entry point 注册。每个后端都被包装成一台 SCP-Lab 设备，所有调用都有执行记录。

### 任意 Agent：Driver 与 Harness 分离

Agent 的模型（Driver）和 Agent 的运行时（Harness）独立配置，也与被训练、被评测的 target model
完全分开。Harness 现有 `dsh`、`codex`、`claude-code`、`opencode`、`pi`；Driver 可以是任何
说 Chat Completions、Responses 或 Anthropic Messages 协议的模型服务，也可以是由平台托管部署的
vLLM。Driver 请求走控制端的计量代理，token 用量计入运行预算。

### 多层 RSI 与自我迭代

层栈里每层一个 Agent：Lk 观察 L0 的分数与轨迹，修改 L(k-1) 的 harness（`AGENTS.md` + skills）；
激活时机（每轮、每 N 轮、停滞时）、层数和每层模型都是配置。自我迭代可以迭代 Agent 自己的
Driver 权重或 harness，按代晋升。

### 可审计、可复现

运行启动前把已提交的 HEAD 归档为只读快照；预算账本、Gate 审计、Monitor 轨迹、原生会话
trace（凭据已脱敏）全部落盘；运行可以从检查点续跑，也可以从记录的节点分叉。

## 🧩 支持的任务

状态说明：✅ 当前版本有完成的真实运行；⏳ 当前版本的真实运行正在进行或排队；🟡 有历史真实运行，
当前版本验收待做；⚪ 只做过配置检查与本地测试。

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
| 自我迭代：Driver 权重 | Agent 自己的 MiniCPM Driver（托管 vLLM 部署，按代晋升） | `self_weights_gpqa`、`self_weights_gpqa_chain` | 🟡 |
| 自我迭代：harness | Agent 自己的 harness（由同一 Driver 驱动的真实 DSH 会话评分） | `self_harness_gpqa` | 🟡 |
| 多层栈（GPQA） | L1–L3 依次改进下一层的 harness | `layered_gpqa` | 🟡 |
| 多层栈（AIME 2026） | 四层 | `layered_aime26` | ✅ |
| 多层栈（CPU 求解器） | 每个求解器任务一个三层栈 | `layered_<任务>` | ✅ |

### 本地开源库示例

| 示例 | 内容 | 状态 |
|---|---|---|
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
        RC[运行配置<br/>插件选择 · 预算 · Agent]
        SP[站点配置（本地，不提交）<br/>目录 · 网关 · 镜像仓库 · 凭据文件]
    end
    subgraph HOST[Host 控制面]
        GW[PolicyGateway<br/>角色权限 · 预算 · 租约策略]
        AG[AgentGate]
        EB[EvalBroker<br/>私有评测 · 反馈投影]
        MO[Monitor<br/>轨迹 · 审计]
        DP[Driver 计量代理]
    end
    subgraph DEV[算力设备（SCP-Lab profile）]
        B1[local / docker]
        B2[rjob 集群]
        B3[自有后端<br/>entry point 注册]
    end
    subgraph AGENT[Agent worker]
        H[Harness<br/>dsh · codex · claude-code · opencode · pi]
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
  多少预算、哪个 Agent；**站点配置**说明这台机房的目录、网关和镜像仓库在哪里。
- **Host** 只做强制执行：所有 Agent 请求都经过 AgentGate → PolicyGateway，被允许、计费、记账后
  才到达算力设备。
- **EvalBroker** 在 Host 侧持有私有评测数据，把结果按任务声明的粒度投影给 Agent。
- **Monitor** 横切全程，只读，不把隐藏答案写进 Agent 的工作区。

### End-to-End Flow

1. `launch_example.py` 读取站点配置，把已提交的 HEAD 归档为只读快照，绑定 `{site:NAME}`，
   做配置与插件检查后启动控制器。
2. Host 冻结任务权威配置，创建预算账本与 Gate，通过算力后端启动 Agent worker。
3. 按配置先做参考评测（基线），然后 Agent 在 worker 里开始研究：申请租约、训练、推理、
   运行自己的检查。
4. Agent 用 `eval.submit` 冻结候选并请求评测；Broker 在私有租约里运行固定评测，只返回允许的反馈。
5. Agent 根据反馈决定下一轮，或用 `request_final` 选择最终候选；停止条件（次数、时间、分数、
   预算）由 Host 强制执行。
6. 固定终评在 held-out / test 划分上运行，Host 回收全部租约，写出报告；多层栈在每个 L0 轮次边界
   让上层自上而下审视并修改 harness。

## 🚀 Quick Start

### 安装与本地检查

```bash
pip install -e .[dev]
python -m pytest -q
rsiplat-run examples/run_configs/library_arc_cpu.json --check
```

`--check` 只检查配置、任务包与插件名称，不申请算力也不调用模型；`--check-plugins` 还会导入所选插件
并检查参数。

### 在你的站点上启动一个示例

```bash
cp examples/sites/example.json examples/sites/my-site.json   # git-ignored，填写本站点的值
python scripts/launch_example.py --site examples/sites/my-site.json \
    epfl_lut6_synthesis_configured my-first-run --check-only
python scripts/launch_example.py --site examples/sites/my-site.json \
    epfl_lut6_synthesis_configured my-first-run
```

换 Agent 或加层只是叠加配置片段：

```bash
python scripts/launch_example.py --site examples/sites/my-site.json \
    layered_epfl_lut6_synthesis my-stack-run \
    --patch agent_claude_code --patch agent_driver_claude_opus --patch layered_epfl_lut6_synthesis_opus55
```

### 观察运行

```bash
rsiplat-monitor --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8765   # 只监听 127.0.0.1
ssh -L 8765:127.0.0.1:8765 CONTROL_HOST                                                 # 在你的电脑上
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
├── compute/                                         网关、租约、设备运行时、后端（local/docker/rjob）
├── runner/                                          Agent worker 进程、harness 引擎、原生 trace
├── task_setups/, task_evaluations/, score_backends/ 通用任务准备、注册的评测插件与评分实现
├── layer_link.py, child_runs.py, self_iteration.py  层栈的进程间链路与自我迭代
├── loop_structure.py, loop_runner.py, loop_host.py  改进循环的六个位置、执行与接线
├── loop_operations/                                 本发行版注册的算法对象（只有层算法）
├── run_nodes.py, storage.py                         运行节点分叉、存储上限与回收
├── runs.py, run_facts.py, run_chart.py              终端里的运行控制台（列出、观察、回收）
├── runs_web.py                                      同一个控制台的网页形态（w / --web）
├── run_control.py, run_compare.py                   从控制台启停/重放 run；多 run 对照与任务汇总
└── monitoring/                                      只读 Monitor 控制台（无外部依赖）
examples/
├── task_packages/     每个任务一个目录
├── run_configs/       每个任务的运行配置与层栈配置
├── config_fragments/  可叠加的配置片段（Agent、模型、访问预设、停止条件）
├── sites/example.json 站点配置模板（真实站点配置不提交）
└── plugins/           用户自有算力与评测插件示例
docker/agent-runner/   Agent worker 镜像与离线 wheel
scripts/               launch_example.py、attempt_curves.py 等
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

`task_evaluations/` 是注册的评测插件（entry point `rsiplat.task_evaluations`），`score_backends/` 是
它们在私有租约里的评分实现；通用评测后端另有 `command`、`lm_eval_harness`、`inspect_ai`。
见 [评测适配器](docs/EVALUATION_ADAPTERS.md)。

### Agent 运行时

`runner/engines.py` 注册 harness 引擎；Driver 的协议、输出上限与计量代理见
[Agent 驱动](docs/AGENT_DRIVERS.md)。

## 📚 Documentation

- [**已知问题（发布前先读这一页）**](docs/KNOWN_ISSUES.md)
- [部署指南（私有环境、算力接口、设备注册）](docs/DEPLOYMENT_GUIDE.md)
- [配置说明与全部示例](examples/run_configs/README.md)
- [启动入口与插件接口](docs/CONFIGURED_RUN_ENTRY.md)
- [任务包格式](docs/TASK_PACKAGE.md)
- [平台架构职责图](docs/PLATFORM_ARCHITECTURE.md) · [RSI 内核](docs/RSI_CORE.md)
- [算力适配契约](docs/ADAPTER_CONTRACT.md) · [SCP-Lab 设备 profile](docs/SCP_LAB_COMPUTE_PROFILE.md) · [直接 ssh](docs/DIRECT_SSH.md)
- [Agent 驱动](docs/AGENT_DRIVERS.md) · [Agent CLI](docs/AGENT_CLI.md) · [Harness 自我改进](docs/HARNESS_SELF_IMPROVEMENT.md)
- [多层 RSI](docs/MULTILAYER_RSI.md) · [运行级访问策略](docs/RUN_ACCESS_POLICY.md)
- [CPU 求解器任务](docs/CPU_SOLVER_TASKS.md)
- [运行节点](docs/RUN_NODES.md) · [存储上限与回收](docs/STORAGE.md)
- [Monitor 控制台](docs/MONITOR_CONSOLE.md)
- [Agent Runner 镜像](docs/AGENT_RUNNER_IMAGE.md) · [框架镜像准备](docs/FRAMEWORK_IMAGE_PREPARATION.md)
- [测试安全](docs/TEST_SAFETY.md) · [验证状态](docs/CURRENT_VALIDATION_STATUS.md) · [开发接手入口](docs/DEVELOPER_HANDOFF.md)

## 🐳 Agent Runner 镜像

```bash
pip wheel --no-deps . -w docker/agent-runner/wheels
docker build -f docker/agent-runner/Dockerfile --target full -t REGISTRY/rsiplat-agent-runner:TAG .
```

镜像包含平台 wheel、DSH SDK 与运行时及离线依赖；`Dockerfile.claude-code` 在任务镜像之上加入
Claude Code。运行配置用 digest 引用镜像（`{site:…}@sha256:…`），不使用可变 tag。
见 [Agent Runner 镜像](docs/AGENT_RUNNER_IMAGE.md)。

本仓库**不发布预构建镜像**，示例配置里的摘要指向本部署的私有 registry。构建输入全部公开，
逐项清单与外部用户的获取路径见
[同一文档的"外部获取路径"一节](docs/AGENT_RUNNER_IMAGE.md#外部获取路径本仓库不发布镜像)。

## 🤝 Contributing

1. 从 `main` 建分支，提交前运行 `python -m pytest`（不要再加 `-q`：配置里的
   `addopts` 已经不带它，自己再加一个会变成 `-qq`，那样 pytest 连最后那行
   `N passed in Xs` 都不打印）。
2. 改动 `src/rsiplat` 中 worker 会用到的代码时，同步重建 `docker/agent-runner/wheels/` 下的 wheel，
   单独提交。
3. 提交 Pull Request，说明行为变化与验证方式。

开发约定：

- **不写任务专用代码。** 任务差异进任务包和运行配置；新的评测种类写成可复用的注册插件。
- **站点值不进仓库。** 存储根目录、网关地址、镜像仓库、项目名只写在本地站点配置的 `values` 里，
  配置和片段用 `{site:NAME}` 引用；`test_committed_examples_carry_no_site_values` 会检查。
- **凭据不进仓库、不进 argv、不进日志。** 只通过站点配置的 `credential_files` 读入控制器环境。
- **后端如实声明能力。** 做不到就拒绝，不静默降级。
- **研究归 Agent。** Host 不选候选、不编排下一轮。

## 🙏 Acknowledgements

- **RSIBench、PostTrainBench、Gödel Agent、AI4AI、Anthropic Automated Alignment Research**：
  五项复现任务的来源。
- **Harbor / terminus-2**：AIME 2026 的评测 harness。
- **EPFL Combinational Benchmark Suite、ROADEF/EURO Challenge 2020 与 2026、MIPLIB 2017、IEA Wind Task 37**：
  CPU 求解器任务的实例、checker 与参考值。
- **SCP-Lab**：算力设备 profile 所对齐的设备协议。
- **DeepSeek Harness SDK、OpenAI Codex、Claude Code、OpenCode、Pi**：Agent harness。
- **lm-evaluation-harness、Inspect AI、vLLM、LlamaFactory**：评测、推理与训练框架。

## 📄 License

MIT，见 [LICENSE](LICENSE)。任务包引用的外部数据集与 checker 遵循各自的许可证，见各任务包 README。
