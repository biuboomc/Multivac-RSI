# 配置入口与镜像迁移

这些配置是环境相关示例，不是开箱即可实跑的默认部署。需要替换新run目录、
控制端可达地址和本机资产路径；模型、镜像和路由的声明不证明其当前可用。
当前配置仅接受agent_owned，省略ownership默认Agent。任务索引中的ownership
表示当前设计；historical_evidence_ownership描述旧证据，不能代表当前运行验收。
检查命令是 `multivac-rsi-run <config.json> --check`，不导入插件、不创建worker或调用模型。
显式 `--check-plugins` 会导入所选 task_setup/driver_service factory，通过 Python
函数签名检查必填/未知参数，不调用构造器或Hook。它不验证资产内容、后端能力、
网络、服务额度或模型请求上界；所选插件是用户信任的已安装代码，导入必须无运行副作用。

## 镜像的配置归属

| 用途 | 配置位置 | 说明 |
|---|---|---|
| 主Agent运行worker | RunConfig `agent.worker.image` | 五个远端示例显式提供digest；不从公共Python常量取默认值 |
| Agent申请的资源 | TaskSpec `extra.lease_images` | role→image；Host解析省略值并校验显式请求 |
| 私有评测环境 | 任务插件的evaluator配置 | 不使用Agent镜像兜底；不向Agent开放HEVAL权限 |
| 本地Driver服务 | `driver_service`所选插件options | 与Agent worker和被训练模型分别配置；不是本次镜像迁移的替代项 |

示例结构（替换为自己的环境引用，不要照抄占位值）：

```json
{
  "agent": {
    "worker": {"image": "registry.example/agent@sha256:<digest>"}
  }
}
```

任务资源配置结构：

```json
{
  "extra": {
    "lease_images": {
      "train": "registry.example/trainer@sha256:<digest>",
      "infer": "registry.example/inference@sha256:<digest>",
      "worker": "registry.example/research@sha256:<digest>"
    }
  }
}
```

这两段只是字段说明，不是完整可执行配置。镜像值无需来自同一registry；
具体镜像标识和执行能力由所选ComputeBackend决定。

## 已迁移的任务配置

- GPQA：train/infer分别引用任务既有训练/评测镜像，env/worker引用任务Agent镜像。
- AIME：train/infer/worker显式使用既有训练环境；主Agent运行镜像仍在启动配置中。
- AI4AI：train使用既有训练镜像，env/worker使用任务既有公共环境镜像。
- Gödel：worker/infer使用任务既有solver执行环境镜像，不引入MiniCPM训练路径。
- AAR：`agent_requestable=[]`保持不变；训练通过reviewed action及插件中的
  `train_image/train_python`配置，不制造一个原始TRAIN租约入口。

任务适配器统一读取`extra.lease_images.train`。`extra.train_image`已删除，
提供旧字段将直接拒绝。插件options中的训练镜像是部署绑定参数，必须与
任务角色配置一致，不会覆盖它。

## 五项标准启动示例

五项任务都由同一个 `configured` Task Setup 运行，差异只在各自配置所选的
注册评测/训练插件与参数：

| 配置 | 评测插件 | 特有协议 |
|---|---|---|
| `rsibench_gpqa_configured.json` | rsibench-gpqa-weights | 数据改进、训后权重、固定100题 |
| `godel_gpqa_drop_configured.json` | godel-solver | solver源码改进与固定GPQA+DROP |
| `posttrain_aime2025_configured.json` | posttrain-aime-official | final_model与AIME 2025 |
| `ai4ai_dpo_configured.json` | ai4ai-dpo-formal | source_patch与固定Formal重放 |
| `aar_sycophancy_configured.json` | aar-sycophancy-native | reviewed_training与原生评测 |

此前每项任务各有一个专用Task Setup（`*_worker.json` 示例），已于2026-10-16
退役；2026-10-14的r2/r3验收运行仍记录在进展文档中，代码可从git历史取回。

AI4AI示例的路径、镜像和模型摘要取自任务分支`repro/ai4ai-dpo-configured`
的`c406163460f001ffce9a0e3f5a3a737c6925f8c6`配置，迁移到当前公共接口；
这些值是历史部署绑定，不表示本次重新核验了资产。AAR示例以2026-10-10的
`aar-98f1bd425f-launch.json`记录为来源，移除具体run身份与旧安装目录，
platform_source改为当前仓库src。此配置将上游`gpt-4/gpt-4o` judge映射为
`gemini-3.8-flash`，属于评测模型适配，不能宣称原judge严格复现。Monitor
driver与研究Agent driver分别配置，不能因改Agent模型而隐式替换judge。

运行前必须替换新run目录和控制端地址，核查资产/镜像与Python环境，配置可验证
的Driver请求用量上界和预算传输。AAR的Monitor/judge还需各自配置
`monitor_transport/judge_transport`及可信的bounds插件；示例没有虚构这些证据。
无budgeted transport的配置检查通过不等于累计模型用量验收通过。

## 站点绑定与启动

任务行为只来自本目录的运行配置；部署差异只来自站点配置
`$XDG_CONFIG_HOME/multivac-rsi/site.json`（每台机器一份，在所有 checkout 之外）：控制端地址（worker回连Gate与Driver代理）、
run与记录目录、rjob计费组、凭据文件、控制器的`no_proxy`和临时目录。

```bash
python scripts/launch_example.py \
    godel_gpqa_drop_configured my-run-id
```

脚本把已提交的HEAD归档为只读快照，填入`REPLACE_WITH_CONTROL_HOST`、
`NEW_RUN_ID`、run目录、计费组和快照源码根，先执行`--check-plugins`，
通过后再启动控制器。凭据只从文件读入控制器进程环境，不进入argv、
启动配置或日志。`--check-only`只生成配置并检查。

五项任务的Agent运行设置（Driver模型与协议、经控制器的budgeted_proxy
传输及输出上限、DSH上下文窗口、拒答/续写/上游失败重试次数）均写在各自
运行配置中，不由启动工具改写。重试退避也是配置：Gödel `policy_model`
的`transport_retries`/`transport_backoff_cap_s`/`rpc_margin_s`，AAR
`judge_provider`的`max_attempts`/`backoff_cap_s`，Agent `env`的
`RSI_DRIVER_RETRIES`/`RSI_DRIVER_RETRY_BACKOFF_S`/`RSI_DRIVER_RETRY_BACKOFF_CAP_S`，
以及Agent的`session_grace_s`（省略时取max(900, timeout_s/10)，最多3600）。宽限加在会话时限之后，不从会话里扣：会话用满`timeout_s`，租约寿命是`timeout_s`加宽限，收尾和取证在宽限里完成。

训练失败时Agent默认只看到`training_failed`；训练配置`failure_feedback`设为
`stderr_tail`时，状态里另带退出码和其训练作业stderr的末尾（有界、去除凭据）。
只应在训练租约里只有Agent代码、Agent数据和公开输入的任务上启用；AIME示例
启用，因为原PostTrainBench的Agent本就直接看到自己训练的输出。

Gödel被评策略模型的token预算也是配置。`budget_scope`为`run`（默认）时，
`max_total_tokens`是整个run所有评测共用的上限；为`evaluation`时，它是
每次评测（参考、每次尝试、最终协议的两个求解器）各自的上限，循环内的
消耗不会挤占最终协议，`max_run_tokens`可另设整个run的总上限。示例配置
使用`evaluation`：最终协议对单个求解器做GPQA 5遍加DROP 1遍，带投票的
求解器一次就可能超过一千万token。

## 检查结果（2026-10-11）

五个任务包load通过；五个远端示例及library_arc_cpu本地示例均通过
RunConfig.check和显式check_plugins。没有检查私有资产内容或访问集群，
没有下载镜像、创建资源或调用模型；检查不证明部署、训练或预算路由可用。

## 自我迭代配置

`self_weights_gpqa.json`、`self_weights_gpqa_chain.json` 与 `self_harness_gpqa.json`
在 GPQA 上迭代 Agent 自身：顶层 `self_iteration` 选择迭代对象（`driver_weights` 或
`harness`）、第 0 代输入、父代 run 和晋升策略。权重迭代用 `driver_service: managed-vllm`
在启动时把本代 MiniCPM 部署为 Agent 的 Driver，Agent 训练驱动它的模型；`_chain` 版本
预置一轮训练数据并用 `always` 晋升，只验证代际链路。harness 迭代的本代 Driver 是外部
端点（`initial.driver`），Agent 改写 `self/harness`，由同一 Driver 驱动的真实 DSH 会话
评分（评测插件 `rsibench-gpqa-harness`，会话经 Host 计量 proxy 访问外部端点）。`task_setup.options.overrides` 为本次运行替换
包内预算与停止条件，`agent.package_brief: false` 以配置的协议替代包内说明。
`self_iteration.generations` 是一次运行内的代数上限：控制器在 `<run_dir>/generations/gen<k>`
依次运行各代，后一代从前一代的晋升产物开始（权重：托管 Driver 部署晋升的 checkpoint；
harness：`outer_rsi_agent` 成为 Agent 的 profile，`target_agent` 交给评测器），某代未晋升即停止，无需再次启动；
`self_iteration.on_not_promoted: continue_from_incumbent`（需 `after_final`）则改为从现任（最后晋升的代）重新开始下一代，直到代数用完。
`--parent-run <run_id>[/generations/gen<k>]` 只用于从一次已结束运行的某一代接着跑。
细节见 `docs/HARNESS_SELF_IMPROVEMENT.md` §9。

`self_osworld_harness_smoke.json` 固定了 OSWorld 的 30-task、十类别各三题的 profile。
它的 `initial.harness` 显式声明 `scope: target_agent`、`runtime: osworld`：外层 RSI Agent
仍使用自己的 DSH runtime，而候选 `AGENTS.md + skills/*.md` 只由 OSWorld evaluator 装入其视觉
target Agent。`self_outer_osworld_harness_smoke.json` 则声明 `outer_rsi_agent/dsh`；每个外层候选
都会在新鲜 DSH builder 中生成一个固定内层 seed 的副本，然后由同一 30-task evaluator 比较。
两份示例均使用 `deepseek-v4.1-flash`，并要求站点配置提供固定 OSWorld source、Ubuntu VM/provider
及可从 worker 访问的 Host proxy 地址。Docker provider 默认要求 KVM；在没有 KVM 的 Apple-Silicon
Docker/Podman 上，配置检查和受计量的视觉 API 探针可以运行，但不能把它视作真实 benchmark 结果。
`self_openclaw_wildclawbench_smoke.json` 也使用 `subject: harness`：它的
`initial.harness` 显式声明 `scope: target_agent` 与 `runtime: openclaw`。因此候选仍是
`agent_harness`，但不会覆盖外层 RSI Agent 的 DSH/Codex profile；只有 WildClawBench
评测器会把它装入新的目标 Agent 容器。该配置还把
`{self_harness_runtime}` 传给 evaluator 的 `target_runtime`；当前包只接受 `openclaw`。
WildClawBench 上游也提供 Codex CLI、Claude Code、Hermes Agent 条件，但每一种都需要自己的
镜像与 evaluator adapter，而不是把 OpenClaw workspace 当成通用 harness 制品。

`self_openclaw_wildclawbench_full.json` 与
`self_outer_openclaw_wildclawbench_full.json` 分别是内层与外层 harness 的全量模板；它们选择
`all_tasks_v1` 的 60 个任务，而不是 `domains_n2_v1` 的 12-task smoke 条件。启动前，
`{site:rsi_root}/source/sources/wildclawbench` 必须拼合固定 Git commit 和完整的固定 dataset workspace；评测器会
拒绝与 pin 不完全一致的任务 markdown 集或缺失的 workspace。两份全量模板以串行 900 秒/task
上限为依据，将 wall budget 设为 72 小时；outer 全量模板采用基于 `overall_score` 的
`after_final` 晋升，不沿用 smoke 模板仅为链路测试设置的 `always`。

## 多层 RSI 配置

`layered_gpqa.json` 是四层栈：L0 为 `layered_gpqa_base.json`（GPQA 权重任务，Agent 造数据、
训练 MiniCPM），L1–L3 用元任务包 `rsi_layer` 和评测插件 `layer`，每层一个 Agent。L0 合并
访问预设（`framework_images_vllm_minicpm` + `inference_vllm_minicpm` + `gpqa_access_infer_setup`：
推理服务、可 ssh 的 vLLM 单元、可见无效答案率），只有 L0 的
20 轮被评测；每轮结束后被激活的上层自上而下审视轨迹并修改下一层 harness（L1 每轮、L2 每
2 轮、L3 每 3 轮，均可配置），改动可回滚、可向上作用。启动器把 `base_config` 绑定为内联配置。
细节见 `docs/MULTILAYER_RSI.md`。

站点相关的值（控制主机、存储根目录、模型网关、镜像仓库、Brainbox 项目等）只写在本地站点配置
本机的 `$XDG_CONFIG_HOME/multivac-rsi/site.json` 里（默认 `~/.config/multivac-rsi/site.json`），不提交；
示例配置用 `{site:名称}` 引用其中的 `values`，启动器绑定，缺一个就报错。
新站点把 `examples/sites/example.json` 复制到那个位置再填写；checkout 里遗留的
`examples/sites/*.json` 仍会被读到，但那是迁移前的位置，不要再新建。

`layered_aime26.json` 是 AIME 2026 的四层栈。单层对照用 `rsibench_aime26_configured` 加
`--patch agent_aime_l0_deepseek --patch aime26_stop_attempts_5_20`：与四层栈的 L0 同模型、同 harness、同停止条件和预算，只是没有上层修改 harness。

Claude Code + claude-opus-5、分数达到 0.6 即停（最多 50 次评测、5 天）的一对对照：单层用
`rsibench_aime26_configured --patch agent_aime_l0_deepseek --patch aime26_stop_attempts_5_20
--patch agent_claude_code --patch agent_model_claude_opus5 --patch aime26_stop_score_06`，四层用
`layered_aime26 --patch agent_claude_code --patch agent_model_claude_opus5 --patch layered_aime26_opus5_setup`，
两者的 L0 配置相同。
Codex + gpt-6.1-sol 的同一对：单层 `rsibench_aime26_configured --patch agent_aime_l0_deepseek
--patch aime26_stop_attempts_5_20 --patch agent_codex --patch agent_driver_gpt6_sol --patch aime26_stop_score_08`，
四层 `layered_aime26 --patch agent_codex --patch agent_driver_gpt6_sol_model_only --patch layered_aime26_gpt6_setup`；停止条件是分数 ≥0.8，不限评测次数和研究时长（`RSI_SCORE_STOP_RETRIES=100` 让 Agent 不能提前收尾），只受 run 预算约束。
`python scripts/attempt_curves.py <run_dir> [--csv 表.csv] [--plot 图.png --target 0.6]` 给出每次评测的分数、
提交前用掉的 token（层栈含各层）和 GPU 秒，即尝试-性能和 token-性能曲线；运行中也可用。

Agent 的自由度（角色权限、只走服务的角色、镜像、推理服务、可见指标）由运行配置决定，
`examples/config_fragments/gpqa_access_*.json` 是 GPQA 的三个预设，启动时用
`--patch <片段名>` 合并，见 `docs/RUN_ACCESS_POLICY.md`。

## CPU 求解器任务

`roadef2020_rte_maintenance_configured`、`epfl_lut6_synthesis_configured`、
`roadef2026_segment_routing_configured`、`miplib2017_primal_configured`、
`iea37_wind_layout_configured` 共用 `solver-checker` 评测插件。每个配置留有两处必须替换的
占位：任务镜像 `…@sha256:REPLACE_WITH_<TASK>_DIGEST`（Agent worker、worker 租约与评测共用）
和 source 的 `SHA256SUMS` 摘要。准备步骤见 `docs/CPU_SOLVER_TASKS.md` 与各任务包 README。
`layered_<任务>.json` 是对应的三层栈：L0 为该任务配置，L1 每轮、L2 每 2 轮被激活，三层 Agent 都由 `deepseek-v4.1-flash` 驱动，不申请 GPU。
这些配置用 `budget.max_cpu_per_lease: 4` 把每个租约（含 Agent worker）限制在 4 核以内，超出的申请被拒绝。

`roadef2026_segment_routing_official_configured` 与 `smoke_tasr26_official` 按**官方口径**给分：
一道题的分是 `max(0, R − nb)`，`nb` 是池里严格更优的解数，比较的是整条排序负载向量（6 位精度），
而不是它的第一项。它们指向另一份冻结源 `…/sources/roadef2026_segment_routing_official`
（instances 与旧源逐字节相同，参考值按 6 位重算并带向量），所以旧的
`roadef2026_segment_routing_configured` 的评测指纹不动。

**两份的 `points_cap`（R）不同，是故意的：正式 200、冒烟 5。**
R 是声明的常数，不是池的大小。只要 `R ≥ max(nb)`，`max(0, ·)` 不咬，一次尝试的总分就是
`12R − Σnb` —— 所有不咬的 R 只差一个加性常数，名次与取值数完全一致（实测见
`measured-R-resolution-20261126.md`：R=30 与 R=50 都是 193 个取值，R=20 掉到 116，R=10 只剩 58）。
正式配置**不设尝试上限**，池会一直长，所以 R 取得宽（200），让 clip 不在有意义的名次上发生；
它真要发生时方向也是安全的 —— **一份解只在「至少有 R 份解严格更优」时得 0 分（并列不计入 `nb`）**，
所以被压平的只会是已经差过 R 份的解，碰不到决定晋级的顶部。
冒烟配置只有 2 次尝试、池最多 3 份解，R=5 够用且让分数小到一眼能核。

正式配置声明 `overrides.handover_triggers` 四项（含空转上限的 `plateau`）与 `unselected_fallback: best_scored`
（都与默认值相同，写出来是因为这个运行靠人结束：无论会话怎么结束，闸口当时最好的尝试都要被交出，
再按最终池重算名次，免得「跑到叫停」最后什么也没选出来）。包里的 `iteration_stop` 是
`agent_decides`（没有任何上限，Agent 自己结束或操作者叫停）；冒烟配置用
`overrides.iteration_stop` 收紧成 `{attempts, 2, 2}` —— 只许收紧，不许放宽。
空转上限 `iteration_stop.idle`（`turns`、`seconds`、`boundaries`、`on_exhausted`）：`turns` 数的是**观测次数**（Agent 的每次 gate 调用加每个回合结束），不是回合数 —— 一个 DSH 回合可以装下整个会话。闸口对没有变化的 `eval status` 最多挂起 90 s，空转的 Agent 大约一分半才算一次观测，所以真正起约束的是 `seconds`。`on_exhausted` 默认 `escalate`：空转从不结束运行，每次报告唤醒上层，上层必须下发改动或 `multivac-rsi layer continue -m` 消息，否则报告继续上交，到顶由平台发消息；每次没有新提交的报告把下一次所需的 `seconds` 翻倍，封顶 4 小时。`end` 是旧行为（`boundaries` 次报告后以 `plateau` 结束），需要显式声明，且运行配置只能把包的 `escalate` 收紧为 `end`，不能反过来。

三层都换成 Claude Code + `claude-opus-5-5`：`layered_<任务> --patch agent_claude_code --patch agent_driver_claude_opus --patch layered_<任务>_opus55`。L0 worker 用该任务镜像加 Claude Code 2.1.306 的镜像（`docker/agent-runner/Dockerfile.claude-code`，BASE 为任务镜像），评测仍用原任务镜像。

`fewshots_p001_kissing_number_11d_configured` … `fewshots_p010_mona_lisa_tsp_configured` 是
Few Shots 十道开放题，**一题一个任务、一次 run**。候选交出 `certificate.json`，由该题自带的官方
验证器重算，主指标是该题自己的数（`score: "objective"`），不设纪录、也不把纪录交给 Agent；
Agent 有网，可自己查这道题现在的公开纪录（solver 仍离线）。一题一包所以方向是任务
自己的（6 min / 4 max）、分片恒为 1、预算按题给（900–1800 s，2–4 核）。十个任务共用一个镜像
`docker/cpu_tasks/fsrec.Dockerfile`。三个划分装的是同一道题（id 只差 `-f`/`-t`），所以 final
分数就是那份证书自己的数，不是泛化结论。接入预检见 `docs/CPU_SOLVER_TASKS.md`。

`accept_05` / `accept_06`（OSWorld 两层栈，weights 与 harness 两个 subject）的
`driver_service` 声明 `shared_with_lower_layers: true`：上层持一个 managed Driver 服务，
下层运行**被服务**而不自己起一个，整棵栈少一张卡。这是**可配置选项**，默认 false，
只有这四份配置声明它。

同一行的正式配置与冒烟配置在**层预算 `max_concurrent_gpus`** 上故意不同。这个字段是层交给
**下层**的天花板（`task_evaluations.layer` 把它传给 `ChildRunService`），由网关在申请租约时执行
（超限是**拒绝**，不是排队），所以它只约束、不省卡。四个数来自**一条规则**：

> **冒烟 = 下层的实测峰值；正式 = 该峰值 + 1 张余量。**

冒烟是故意被卡住的：它被放行的额度是整栈 2 张，而整栈天花板 = 上层自己的 1 + 这个 carve，
所以这个 carve **就是**那个约束，给余量等于放一张没人批准的卡进来；冒烟中途被拒代价小、
且有信息量。正式反过来：天花板只拒不省卡，一张余量不花钱，却能避免长跑在第 n 个租约上死掉。

实测峰值（`e6346596`，把 evaluation 插件真建起来量的，被上层服务时）：
`self_osworld_harness_27b` 是 **1**（每轮一个目标服务），`self_osworld_weights_27b` 是 **2**
（一条训练租约 + 一轮候选权重服务）。于是：
`smoke_accept_06` = **1**、`accept_06` = **2**、`smoke_accept_05` = **2**、`accept_05` = **3**。
四份运行**自己**的 `overrides.budget.max_concurrent_gpus` 都是 1，不动：那是它持有的那一张服务卡。

两条限定值得记住。其一，weights 那个 2 是**求和上界**：候选的 provenance 必须对上一条
**已释放**（`final_state == 'RELEASED'`）的 GPU 训练收据才会为它租卡，所以训练租约和候选服务
不可能同时 open，那个下层的**运行**峰值是 1；carve 取的是**可认证的声明值**，因为天花板低于
声明和会在发射前就被拒。其二，这些数依赖 `parallel == 1`：网关那两条让量
（deploy 交给 deploy 可同时持两张、一张 1-GPU 评分租约可超一张）都只对单条租约开放，
`parallel > 1` 时**两条同时消失**。四份配置和它们的下层都没有 `max_parallel_evaluations`，
`tests/test_accept_05_06_shared_service.py` 钉住了这一点：要抬它，先重算 carve。

**峰值本身是人工读数**，这一点值得明说（守卫做不到这件事：它自己就是新的那一端）：守卫钉住了「正式 = 冒烟 + 1」这个关系，也钉住了峰值**由哪些成分组成**（下层评测 `serve.gpu`、下层有没有 `training` 段），但「那次读数读对了」没有东西能钉——它来自一次把 evaluation 插件真建起来的测量。下层长出新的用卡成分时测试会红并要求重算；读数本身错了，只有账本能发现。

**两条冒烟各自的额度也被断言**（`own + carve`）：#6 是 **2**，#5 是 **3**——后者是用户 2026-11-26 对 #5 冒烟的放行，**只限这条冒烟**；#5 的**预期运行峰值仍是 2**（下层的训练租约与候选服务不可能同时 open），所以账本该读到的是 2，3 是额度不是预期；真读到 3 说明支撑那个 2 的假设有一条不成立。额度不是从仓库里推出来的数、是操作者给的，所以连出处一起写在守卫注释里。

## pKa 分层两行的服务并发（#7 / #7b，2026-11-26）

`accept_07` / `accept_08` 及各自的冒烟,**上下两个 Agent 的服务**都把
`driver_service.options.max_concurrent_requests` 设成 **8**(平台默认是 1)。
下层那份服务来自共享的 `aisle_pka_estimation_self_{weights,harness}.json`,
所以这个值写在本行的 `base_patch` 里,而不是改那两个共享文件——
独立的 aisle 行不在这个决定的范围内,保持默认。

**为什么不是 1。** 默认 1 的来历不是显存也不是预算,是生命周期锁的历史产物
(`driver_service.py` 的字段注释自己写着 "what the lifecycle lock used to enforce
for all of them together")。而在 1 的情况下,一个在排队的请求**不产生任何字节**,
harness 客户端在 300 s 静默后放弃它;之后它才拿到槽,把首块写进一根已经断掉的管子,
并按整个 token 上界计费。

**依据(实测,`pkasmoke07-20261126zb` / `za`)**:两个运行各 76 / 89 个请求,
**零重叠**(中位间隔 2.1 s);zb 有 20 个请求以上述方式结束(16 条 `BrokenPipeError`
+ 4 条 `TimeoutError`,全部 `response_started: true`);**被放弃的请求连续排空最深 5 个**;
**单个请求最长占槽 936 s**;而 Agent 自己是串行的(事件流里同时开着的 step 最大 = 1),
同时只有 1 个活请求。**8 覆盖实测最坏情况并留余量。**

**它是余量,不是界。** 没有任何东西清理「客户端已经走掉」的请求,所以足够长的运行
能耗尽任何取值;给界的是 fix-u 的 u5。**而且它只治一半**:活请求排在一个慢的或
已被放弃的请求后面——这一半治了;**重试那一半治不了**,重试发的是同样的字节,
无论这个键多高都仍在共享的 ledger `ref` 上串行。

**不需要动第二个文件**:这几行都没有钉 `--max-num-seqs`,而不带它启动的 vLLM 不是串行的。
抬高它也不破坏预算预留——`driver_ref_gate` 正是为并发 > 1 才加的,它挡住同字节的重复计费。

**截止时间上不冲突** —— 但「两个服务」这个理由只对权重臂成立。

权重臂(accept_07 / smoke_07)的被评测会话走
`task_setup.options.evaluation.options.candidate_service`,与 Agent 侧的 `driver_service`
确实是两个服务。**harness 臂(accept_08 / smoke_08)不是**:checked-plan-harness
根本没有 `candidate_service` 这个参数,`plan_harness.py` 的 `__init__` 里
`service="configured-driver"` 是缺省值,所以它的受评会话走的正是这里抬并发的这个服务。

对 harness 臂,不冲突的理由换成同时在飞的数:`session.concurrency` = 2
(`aisle_pka_estimation_self_harness.json`),`max_parallel_evaluations` 缺省 1
(`plan_harness.py` 的 `__init__` 缺省值,`launch_readiness.py` 在缺省时读成 1)
⇒ 同时最多 2 个会话 + 1 个 Agent = 3,远小于 8。而且在 1 的时候这 3 个是串成一列的,
所以这一笔对 harness 臂是**好事**,不是风险。

**上面那些数落在哪个服务**:全部在**下层**运行自己的服务上,不是上层那一份。
两份服务都注册成 `configured-driver`,但它们是两个部署、两个租约 —— 这正是容易把
它们读成一个服务的原因。`pkasmoke07-20261126zb` 的 20 个(16 `BrokenPipeError`
+ 4 `TimeoutError`,`purpose` 全是 `agent`)在下层那份上,「连续排空最深 5 个」
也在这同一批里;每一笔都按自己的上界结算,合 3,276,800 tokens,占那个子运行
5,533,308 charged tokens 的 59%。harness 臂的对照同样量过:
`pkasmoke08-20261123zb` 的下层服务上 22 个,其中 15 个 `purpose: harness_evaluation`
—— 这是「harness 臂的受评会话走同一个服务」的实测证据,不只是读源码读出来的。

守卫在 `tests/test_pka_layer2_clocks.py`(`SERVICE_CONCURRENCY`),连同一条反向控制:
平台默认仍是 1,所以这个值是一个**departure**而不是对默认值的复述。

**待办**:#7b(「每层都用最新模型」,即运行内重载那条)还没有配置文件。
建它的时候同样把上下两个服务的 `max_concurrent_requests` 设成 8,
并把它加进 `tests/test_pka_layer2_clocks.py` 的那条守卫
(`PKA_LAYERED_ROWS` 会随之变,它正是用来提醒这件事的)。

## TASR26 三层正式运行 c（#19，`accept_19_tasr26_layer3_deepseek_dsh.json`，2026-11-30）

这一行按用户的决定运行：不设评测次数上限、不设分数终点，跑到用户停止为止；墙钟是磁盘份额
允许的 3,812,195 s（44.1 天，约 2,968 次尝试，`max_evaluator_leases` 23,768）。下面几处数值
看起来反常，都是有意的，改之前先读这里：

- **L0 的 `stop.allow_agent_select` 是 `false`（替代早先 `min_attempts: 23769` 的变通）。**
  没有它，L0 的 Agent（自己决定，或按上层提交的 harness）在第一次尝试后就能通过 select（含保留
  reference）结束 L0，整个栈随之结束。设成 `false` 后 broker 拒绝 Agent 主动 select，同时保持
  `min_attempts` 为默认 `1` 且不阻塞提交（直至 `max_evaluator_leases`）；操作员的 `finish`
  请求会撤下这一限制（至少一次尝试后），`session_time`、墙钟、deadline 交接及
  `designate_unselected` 都不受影响。
- **上层（顶层 `agent.env`，L1 重新加载同一配置所以也继承）`RSI_DRIVER_STALL_ACTIVATIONS` 是 0（关闭）。**
  上层以 `driver_unavailable` 结束时，它的关闭会对仍在会话中的 L0 发 SIGTERM，L0 以
  `controller_signal` 结束、跳过 finalize，最佳尝试只被列出、从未被测。关闭之后上层不会因
  驱动失败而结束。
- **各层驱动重试 100 次，间隔 min(900, 30·k) s。** 连续失败要累积约 76,950 s（21.4 h，只算等待）
  L0 才以 `driver_upstream_failed` 结束，那条结束会经 `unselected_fallback: best_scored` 交接、
  有最终评测和 held-out 数。
- **L0 的 `final_reserve_s` 14,400** = 10,800 s 排空在途评测 + 3,600 s 最终协议（实测最长 1,308 s）。
- 下层墙钟不需要手写：`ChildRunService._bounded_budget` 让每个子运行的 `wall_s` 比上层剩余少
  min(1800, 剩余/4)，所以 L0 先于 L1、L1 先于 L2 结束（E3 实测 12,600 → 10,744 → 8,900）。
