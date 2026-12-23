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

它们共用 `solver-checker` 插件（`multivac_rsi_evals_solvers.solver_checker`，评测后端
`multivac_rsi_evals_solvers.solver_checker_backend`），任务之间只差 run config 与 source 数据：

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
   baseline 求解：`python -m multivac_rsi_evals_solvers.solver_checker references --config … --source … --solver … --work …`。
4. `python -m multivac_rsi_evals_solvers.solver_checker finalize <source> --references refs.json`
   （`multivac_rsi_evals_solvers` 是评测插件发行包 `multivac-rsi-evals-solvers` 的包：装了它，或在 checkout 里用
   `PYTHONPATH=src:plugins/multivac-rsi-evals-solvers/src`。）
   写 `references.json` 与 `SHA256SUMS` 并打印 digest，填进 run config 的
   `sources.data.files.SHA256SUMS`。
5. 构建 `docker/cpu_tasks/<short>.Dockerfile`，推送，替换 run config 中的镜像 digest。
   - 默认走网络装包，这是所有人该用的路径。只有在构建主机取不到 apt 包时才用 tasr26 的
     `--build-arg OFFLINE=1`：它从 `docker/cpu_tasks/offline-packages` 装 `g++`/`make`，不跑 apt。
     那个目录在仓库里是空的（只有 README，说明怎么填），因为 docker 的 `COPY` 不能有条件；
     不传 `OFFLINE` 的构建与加这条分支之前完全一样。
   - 这条分支只管 apt。numpy/networkx 两条路都还是走 pip 联网装：被实测到的故障在 apt 的
     归档下载里，pip 穿那个代理会怎样**没有测过**，在这里要求离线提供 wheel 等于修一个没人见过的故障。
   - **怎么把那个目录填上**：站点内网有自己的 Debian 源时，先从内网源取包，不要穿出口代理——
     出口代理上大包会失败并被 apt 重取，而重取会把构建的内存撑爆（见 Dockerfile 头部）。取完
     按 apt 索引里的大小和 SHA256 逐个核过再用。地址属于站点，不写在仓库里。
6. `python scripts/launch_example.py <task>_configured <run_id> --check-only`，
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

## 接入新任务前的预检清单（2026-10-27 新增）

按顺序做完再谈启动。第 2 步是 2026-10-27 一次事故的直接教训：MIPLIB 的 checker 让 HiGHS 读
`.mps.gz`，而镜像里的 HiGHS 没编 zlib，于是**所有实例判为不可读、参考分与候选分一律 gap 1.0**——
在控制机上单测 checker 看不出来，因为控制机的 HiGHS 是另一个。

1. **参考值来源写清楚**：是公开最优/纪录，还是 baseline 跑出来的。前者要记下快照日期与出处，
   因为它会变（Few Shots p008 的纪录在接入当天就被别人推进了一格）。
2. **用真实任务镜像离线复现一遍参考值**，不要只在控制机上跑通：

   ```bash
   sudo docker run --rm --network none -v $SRC:/job/src:ro <任务镜像>      sh -c 'python3 /job/src/checker/score.py /job/src/instances/<id> /job/out/<id>/<输出文件>'
   ```

   每个实例都要跑，而且**分数要和权威来源逐个核对**（官方表、`.solu`、`problem.toml`）。
   对不上就停，别往下走。`--network none` 同时验证了断网租约里不缺东西。
3. **解释器与依赖按镜像算，不按控制机算**。例如 Few Shots 的官方验证器需要 Python 3.12
   （`tomllib`、`fractions`），而 control-host 的系统 Python 是 3.10；`prepare_source.py` 这类
   准备脚本要显式用 `python3.12` 跑。
4. **baseline 必须可行**。不可行的 baseline 会让参考分退化成惩罚分，整个 gap 失去意义
   （RTE 就因此改用公开最优值而不是 greedy 的结果）。
5. **第三方内容不进 source**：其他参与者写的说明、题解、评论不要复制进实例目录——它们会被放进
   一个会执行代码的自主 Agent 的租约里，是注入面。加一条测试断言它们不在 source 里。
6. **站点值不进仓库**：配置里用 `{site:NAME}`，真实路径、registry 前缀、代理地址只放在
   git-ignored 的站点配置里。README 用 `$RSI_ROOT` 这类占位。

   判据是**"配置里不该出现任何具体的主机名 / IP / registry 路径"**，而不是"不出现站点配置里的
   那几个值"。按后者扫描有盲区：一个硬编码的第三方地址，只要它不在本地站点配置里，就扫不出来。
   2026-10-27 就漏过一次——七个 fragment 里硬编码了厂商网关地址，而站点配置里的
   `llm_gateway` 是另一个地址，于是按"profile 里的真实值"匹配的扫描全部放过（已在 344c711 修正）。
   所以除了扫已知值，还要扫形如 `https?://…`、点分 IP 和 `registry.*/` 的模式，
   只放过 `0.0.0.0`、`127.0.0.1`、`localhost` 这类非站点相关的地址。

   **范围也要全：扫整棵树，不要只扫本次改动。** 这是另一种独立的漏法——判据不严会漏掉第三方
   地址，范围不全会漏掉存量地址。2026-10-27 两种都各发生了一次：后者是
   `examples/minimal_agent_loop/api_driver_gemini.json` 把本部署自己的网关地址硬编码在仓库里，
   它既不在当次新增的行里、也不在改动过的文件里，所以按"只扫本次改动"的做法放过了，
   而它的值其实就在站点配置里、旧判据本该抓到（已在 a858430 修正）。

   有意保留的值要能说清理由，别一律清掉：`examples/sites/example.json` 里的假值模板、
   `managed-driver.invalid` 这类哨兵值、以及 `best_known.json` 里 `roadef.org` 这种
   **数据出处标注**（按第 1 步，参考值的来源应该留着）都不是站点值。
7. 最后才是 `launch_example.py --check-only`，并确认除站点绑定外没有残留占位符。

## Few Shots 开放题：十个独立任务（2026-10-27 新增）

[few-shots/few-shots](https://github.com/few-shots/few-shots) 的十道开放题
（p001–p010，跳过沙盒题 p000）各自是一个独立任务包与一次独立 run：
`fewshots_p001_kissing_number_11d` … `fewshots_p010_mona_lisa_tsp`。候选交出
`certificate.json`，由该题自带的官方验证器（Python 3.12 标准库）重算分数。主指标就是**该题自己
的数**（`score: "objective"`，如 `vertices` / `gates` / `tour_length`），不是对纪录的 gap：
纪录会动，而把我们复制的那份纪录写进打分里，就等于让它成为结果的一部分——p008 的那份过期了十一
个月，它的 Agent 两次做出同样 106 门的电路，始终不知道 104 已经发表。另外三道题被显示成 gap
恰好 0.0，读起来像"没差距了"。现在不设纪录、也不把纪录交给 Agent，而是**给 Agent 联网**，让它
自己去查这道题现在到哪了；Host 跑的 solver 仍然离线。无效/超时的证书拿该题自己尺度上的
`infeasible_score`（max 向为 0，min 向远大于任何合法值），不是 1.0。

- 一题一个包，所以方向是任务自己的（6 个 `minimize` / 4 个 `maximize`），分片恒为 1。
- 预算按题给：900–1800 s、2–4 核、8–16 GiB，都在 `max_cpu_per_lease: 4` 之内。
- **十个任务共用一个镜像** `docker/cpu_tasks/fsrec.Dockerfile`（agent runner 本身就是
  `python:3.12-slim`，正是验证器要的），所以"一任务一镜像"的断言对这十个不适用。
- 三个划分装的是同一道题（id 只差 `-f`/`-t` 后缀），因为一道 Few Shots 题就是一个公开实例、
  而且就是目标，没有可留出的东西。**final 分数只回答"有没有打破纪录"，不是泛化结论。**
- 候选的主要改进路径是把搜到的证书放进 `solver/certificates/<题号>.json`，由评测重放并用官方
  验证器复核——Few Shots 提交的本来就是数据而不是程序，所以长时间搜索放在 Agent 自己的开发
  时间里是预期做法，不受评测单题时限的限制。
