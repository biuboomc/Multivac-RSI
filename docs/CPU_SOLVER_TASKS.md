# CPU 求解器任务（solver-checker 评测插件）

日期：2026-10-25。状态：插件、五个任务包、五个 run config 与五个镜像 Dockerfile 已写好；
插件与一条完整 configured 生命周期（reference → attempt → final test）在本地后端用合成实例
测试通过。官方数据尚未准备，任务镜像尚未构建，没有启动 run。

## 一个插件，五个任务

五个任务都是"Agent 改一个求解程序，官方 checker 给解打分"：

| 任务包 | 问题 | 主指标（越低越好） | 单实例时限 | 分片 |
|---|---|---|---|---|
| `roadef2020_rte_maintenance` | RTE 电网检修排程 | `mean_gap`：相对参考目标的 gap | 300 s | 5 |
| `epfl_lut6_synthesis` | EPFL 电路 LUT-6 工艺映射 | `mean_lut_ratio`：LUT 数 / 已知最优 | 600 s | 4 |
| `roadef2026_segment_routing` | Orange 段路由流量工程 | `mean_mlu_gap`：最大链路利用率 gap | 300 s | 4 |
| `miplib2017_primal` | MIP 原始启发式 | `mean_primal_gap`：MIPLIB primal gap | 120 s | 8 |
| `iea37_wind_layout` | 风电场布局（Borssele） | `mean_aep_gap`：AEP 相对差距 | 300 s | 3 |

它们共用 `solver-checker` 插件（`rsiplat.task_evaluations.solver_checker`，评测后端
`rsiplat.score_backends.solver_checker`），任务之间只差 run config 与 source 数据：

- **候选**：目录 `solver/`，入口 `run.sh`，`candidate_kind=solver_program`，不得含链接，
  默认不超过 64 MB。摘要用 Broker 的 `payload_digest`，与回执的 `candidate_sha256` 一致。
- **评测**：每次评测为每个分片开一个新的 `heval` 租约（要求 `protected_runtime` 与
  `network=none`），放入候选，再逐个放入本分片的实例：同一时刻租约里只有一个实例；可信启动器
  随每个实例内联下发，把自己设为子进程收养者，求解程序退出（或到 `time_limit_s + grace_s`
  被终止）后，它启动的所有进程（包括 setsid、两次 fork 脱离的）都被冻结并杀掉；输出随即取回
  并从租约删除，再放下一个实例。用时超过 `time_limit_s + overrun_s`（默认 2 秒）即记超时，
  `grace_s` 只决定最多等多久；再开一个新租约只放 checker、实例和输出，运行 checker。候选代码与 checker
  从不在同一个单元里。Host 把 checker 的 `{"feasible", "objective"}` 和固定参考值
  变成单实例分数，只把平均分和 `feasible_rate` 交给 Agent。
- **分数**：`relative_gap`、`primal_gap`、`ratio` 三种，统一越低越好；不可行、超时、
  无输出、checker 失败都记 `infeasible_score`。
- **数据**：source 目录含 `instances/<id>/`、`checker/`、`references.json`、`splits.json`
  和 `SHA256SUMS`。run config 只 pin `SHA256SUMS`，插件在 prepare 时逐个核对它列出的文件
  （实例、checker、参考值、划分），未列出或不一致即拒绝。
- **可见性**：Agent 只看到 `dev` 划分（`dev/instances`、`dev/checker`、
  `dev/references.json`）；validation（反馈）与 test（final）冻结在
  `control/task/solver_checker/` 下，Host 私有。
- **镜像**：同一任务镜像服务 Agent worker、Agent 申请的 worker 租约和评测租约。run config
  里是 `…@sha256:REPLACE_WITH_<TASK>_DIGEST` 占位；未换成 64 位十六进制 digest 时插件在
  prepare 阶段拒绝，不会开任何租约。
- **网络**：所有角色除 `agent`（需连回 Gate/Driver）外为 `none`；不叠加 `agent_web_access`
  片段，避免 Agent 上网查已知最优解。

## 准备与启动

每个任务包的 `README.md` 列出官方文件、大小和命令。通用流程：

1. 下载并核验官方文件（包内脚本不下载任何东西）。
2. `python3 examples/task_packages/<task>/prepare_source.py … --out <source>` 生成实例、checker、划分。
3. 参考值：EPFL 与 MIPLIB 由 `prepare_source.py` 写入公开最优值；其余任务在任务镜像里用
   baseline 求解：`python -m rsiplat.task_evaluations.solver_checker references --config … --source … --solver … --work …`。
4. `python -m rsiplat.task_evaluations.solver_checker finalize <source> --references refs.json`
   写 `references.json` 与 `SHA256SUMS` 并打印 digest，填进 run config 的
   `sources.data.files.SHA256SUMS`。
5. 构建 `docker/cpu_tasks/<short>.Dockerfile`，推送，替换 run config 中的镜像 digest。
6. `python scripts/launch_example.py --site examples/sites/SITE.json <task>_configured <run_id> --check-only`，
   通过后去掉 `--check-only` 启动。

## 与 SCP-Lab 设备的关系

按 `docs/SCP_LAB_COMPUTE_PROFILE.md`，一个算力后端实例就是一台 SCP-Lab 设备。五个任务都只需要
0-GPU、断网、受保护运行时的 CPU 租约，现有 `rjob` 设备已具备这些能力
（Gödel 的求解租约已在用），因此**不需要注册新设备**。只有想把评测或 Agent 租约放到 Brainbox
CPU 配额上时，才需要新增一个 Brainbox `ComputeBackend` 并作为新设备登记；这部分尚未实现。
IEA37 的 AEP 计算器虽然最接近上游 SCP-Lab 的"官方仿真器"设备，但它是纯 Python 库，放在
checker 里由 Host 调用即可；把它做成 Agent 可调用设备反而多一条泄露参考值的通道。

## 待核实

- ROADEF 2026：官方按排序后的负载向量做字典序比较（资格赛日志），这里只取第一项（全时段最大
  链路利用率）；Subject PDF 未读，标量化方式需对照。
- IEA37：最小间距按 2 倍转子直径；需对照 case study 公告 PDF。仓库无许可证文件。
- MIPLIB：checker 是自写的（容差 1e-6 按界缩放），未使用官方 testscript；实例许可证逐个不同。
- EPFL：本 checker 只计两个及以上输入的节点，常量、缓冲和反相器不计，与官方表的口径一致（官方最优解
  文件在每个输出上加了缓冲或反相器）；仍有差异时 `prepare_source.py` 会打印出来。
- RTE：`prepare_source.py` 假设解压后的实例名为 `A_01.json` 这种形式。
