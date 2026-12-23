# 开发接手入口

> 2026-10-16更新：用户指定以GitHub main为基准，当前开发分支
> `dev/monitor-console-20261016`起于`bcee53b`。后续重点为Monitor完整原始轨迹/
> 摘要双视图、可替换UI接口与跨层重放，以及把公共算力协议建模为SCP-Lab的
> compute特例。用户随后将SCP-Lab重构交给另一位开发者，本分支只实现Monitor。
> 已可运行的控制台、API、真实数据接入与边界见[Monitor说明](MONITOR_CONSOLE.md)。
> 实施范围与验收见[当前开发目标](MONITOR_SCP_LAB_DEVELOPMENT.md)。
> 以下10月13日交接信息为历史记录；其中GitHub未同步、五项无配置验收等状态
> 已过时，最新任务记录见`docs/progress/2026-10-16-rsi-trajectory-review.md`。

更新：2026-10-13。开发分支：`repro/platform-consolidation`。本文整理截至
当前整合分支的代码和实际观察，并补充无 Windows 访问权的交接方式；不是新的实跑授权。
原工作树是 `D:\test_for_skill\rsi-platform-posttrain`，接手不依赖访问它。
仓库内未跟踪的 `uv.lock` 是用户文件，不要覆盖或删除。

## 0. 只有 control-host 和 GitHub 时，从这里开始

最新组合验证：研究identity已合入原process_boundary的文件/网络规则，在规则/
网络namespace准备之后、清capabilities之前降权。prepare_roots和HOME按可信
research身份准备，研究env仍在降权后应用。66项管理环境检查通过、1项因管理
内核无Landlock跳过；同一正向组合检查已在真实0-GPU rjob节点（Landlock ABI1）
通过并确认作业Stopped，见`docs/evidence/2026-10-13-worker-combined-boundary.json`。
worker_bootstrap_capabilities是新增可信backend配置，仅允许SYS_ADMIN/NET_ADMIN，
仍禁止service account token。不是Agent可选项，不启用假的tracked/retained。
下一步独立worker daemon装配、原资源记录与前控制进程fencing/接回；不能回到
只按root uid运行控制socket旁的研究进程，也不能用管理内核不支持来跳过生产边界。

最新监督组件进度：`compute/worker_supervisor.py` 提供原 subprocess 的
有界输出观察、pidfd 取消/超时与重复请求不重派。`compute/worker_control.py`
已提供独立 worker 的私有 Unix socket 控制通道，`worker_control_ssh.py` 提供
Host-held SSH转发。21项 Linux CPU检查及真实Windows→control-host控制进程强退/
新进程观察原命令验证通过，见
`docs/evidence/2026-10-13-worker-control-ssh.json`。自动部署、同uid研究
隔离、后代进程边界和 rjob 接回尚未实现。接手优先继续这些，
不能因此启用生产后端的 tracked/retained 能力或宣布五项验收完成。

后续硬边界部件：`worker_identity.py` 可配置独立研究uid/gid，并可选可信unshare
建立PID namespace。root PID1只等待，研究子进程不可逆降权后才应用研究env；
PID1保持父死亡信号。控制server通过SO_PEERCRED拒绝其它uid。26项真实Linux
CPU检查通过，含开放socket路径后的跨uid拒绝，以及取消/超时杀死double-fork/
setsid的真实后代，见`docs/evidence/2026-10-13-worker-identity-namespace.json`。
未接入rjob配置、目录权限准备或资源接回，接手下一步装配并验证实际worker；
不能把这些构件的通过当成生产/五任务验收。uid/gid/unshare均由可信backend配置，
Agent不接触这些控制项；没有按任务/模型/集群名称分支。

接手注意：SSH登录user以SSH配置为准，不能从远端`id -un`推断PJLab路由用户名。
SSH请求正文走stdin，远端POSIX socket路径保持原字符串。私有目录和Landlock
文件读取拒绝不等于Unix socket连接隔离，接入前必须验证研究进程不可达控制面。

GitHub 仓库：`https://github.com/biuboomc/Multivac-RSI`。
2026-10-13 核对 GitHub 的 main 为
`17f3e6e45f541ccccacdaa7315cfe2660125e1f6`，尚无远端
`repro/platform-consolidation` 分支。不能从 main 推断当前开发已经同步。
此交接将最新分支完整保存在 control-host，不修改其旧工作树，也不自动推送 GitHub。

在 control-host 上先读：

```text
/mnt/shared-storage-user/account/rsi/source/development_records/handoff-20261013/
  LATEST.json               最新提交、checkout、bundle 路径和 SHA256（先读）
  DEVELOPER_HANDOFF.md       历史独立副本；以 LATEST.json 指向的版本为准
  manifest.json             首次交接记录；不是最新提交指针
```

可直接继续开发的完整 Git checkout 和 bundle 路径从 `LATEST.json` 读取。
先运行 `git status --short` 和 `git log -1 --oneline`，与 latest_commit 核对。
README、技能、代码、测试、示例与 docs/evidence 都包含在 checkout；不要求本机文件。

若要建立自己的 checkout，可从同机完整 bundle 克隆：

```bash
bundle=$(python3 -c 'import json; print(json.load(open("/mnt/shared-storage-user/account/rsi/source/development_records/handoff-20261013/LATEST.json"))["bundle"])')
git clone --branch repro/platform-consolidation "$bundle" \
  /mnt/shared-storage-user/account/rsi/source/code/my-platform-development
cd /mnt/shared-storage-user/account/rsi/source/code/my-platform-development
git remote set-url origin https://github.com/biuboomc/Multivac-RSI.git
git status --short
git log -1 --oneline
```

目标路径应是自己的新目录，不能覆盖任何既有 run 或 source snapshot。
bundle 是完整分支历史，不需要 GitHub 上已有相同提交。它不打包模型和环境；
运行资产、固定评测材料、镜像 receipt 和 native evidence 从下文的远端 source/runs
读取。使用前核对 LATEST.json 的 bundle_sha256。以后是否推送 GitHub 由仓库维护者决定。

`/home/account/rsi-platform-gpqa-20260929` 是旧远端工作树，最后核对 HEAD 为
`57b487b`，不要把它当成最新整合分支。旧快照、历史 PID 和下载目录只是证据索引。

## 1. 先明确要交付什么

交付给外部研究者使用的开放式 RSI 平台，而不是五套实验脚本。
启动前配置目标、允许修改的对象、环境、框架、评测、预算和停止规则。
Agent 决定研究改动、执行请求、下一轮和最终候选；Host 执行授权请求、固定评测、
约束和回收资源。Driver 与训练/评测 Target 独立。

训练、推理、评测、算力都应通过插件和配置接入；公共循环不能按任务、模型或
集群名称分支。不同物理环境和自定义评测应能接入同样的能力、生命周期和回执契约。
“一切皆配置”不等于零插件代码，也不等于把任务特例藏进公共模块。

用户明确不要旧 Host 研究循环、旧 policy 和旧实验格式兼容。它们已删除，
不要恢复 legacy 入口。Monitor 是必需模块，实时网页可以后做；多层 RSI 是总目标，
当前只存在配置/授权重放骨架，不能说已通过真实 N 层验收。

当前先完成最小三框架闭环，再恢复五任务。交接创建时总 goal 记录为 paused；
随后用户恢复了 goal 工作。接手或阅读本文本身不等于启动持续实验，新的执行以
用户当前指令及最新运行记录为准。

## 2. 建议阅读顺序

1. 本文件：当前事实、用户约束和下一步。
2. [README](../../README_zh.md) 与 [平台目标](PLATFORM_DELIVERY_GOAL.md)：产品职责与总验收。
3. [架构](PLATFORM_ARCHITECTURE.md)、[正式入口](CONFIGURED_RUN_ENTRY.md)：组件与装配。
4. [最新闭环记录](../progress/2026-10-12-minimal-agent-loop.md) 与
   [当前验收索引](CURRENT_VALIDATION_STATUS.md)：成功/失败的证据边界。
5. [最小闭环示例](../../examples/minimal_agent_loop/README.md) 及其 `prepare.py`、
   `collect_evidence.py`：配置生成与验收证据提取。
6. [框架镜像](FRAMEWORK_IMAGE_PREPARATION.md)、[训练](CONFIGURED_TRAINING_ADAPTERS.md)、
   [推理](CONFIGURED_INFERENCE_ADAPTERS.md)、[评测](CONFIGURED_EVALUATION_ADAPTERS.md)：插件契约。
7. 按问题读 [恢复](RESEARCH_OPERATION_RECOVERY.md)、[共享记账](../EXECUTION_ACCOUNTING.md)、
   [任务公共接口迁移](FIVE_TASK_PUBLIC_INTERFACE_MIGRATION.md)。

很多旧进度文件保留了当时的 PID、分支和“已完成”描述。读取日期和验收口径；
不要把旧 PID 当成活进程，也不要把旧任务分数当成当前统一运行时通过。
`REPOSITORY_AUDIT_20261011.md` 是旧基线的审计，不是当前文件清单。

## 3. 当前到底完成了多少

| 项目 | 已有证据 | 尚未证明 |
| --- | --- | --- |
| 框架选择/镜像 | 镜像准备、独立互通，后续run20已在同一Agent会话完成三者及反馈后迭代 | MiniCPM GPU实训、五项完整协议和生产健壮性 |
| CPU 最小闭环 run 09 | 两轮 Agent 自主训练/评测、不同数据、最终选择 | GPU 三框架验收与准确率提升 |
| GPU run 14 / 16 | 训练/评测两轮、反馈后修改数据、最终选择，分数 0.0 / 0.0 | Agent 成功发起并完成 vLLM 推理 |
| vLLM controlled diagnostic 05 | 相同训练制品上成功产生四个预测 | 这是 operator 环境诊断，acceptance=false，不能算 Agent 闭环 |
| 启动技能 | 首次输入注入及submit_schema已在run20生效，实际Agent有效提交训练/推理请求 | 其他任务/模型的可用性，不把单次成功当稳定性认证 |
| API 候选 | 四路短探测，Gemini完成run20长会话和操作闭环 | 原生记录含27次retry事件；硬预算上界及其他路由长会话仍未验证 |

**后续 run 20 已通过最小三框架操作闭环核对**，见最新闭环记录及
`docs/evidence/2026-10-13-minimal-agent-loop-20-audit.json`。两轮分数0.0，四条
推理文本为空；不是性能提升。Actor Gate、原生轨迹、反馈后数据变化、权重摘要和
最终选择均已核对，六个相关作业Stopped。生产预算/恢复/边界及五项完整协议仍未
验收，不能宣布五项任何一项在最新完整平台口径完成。
历史任务适配结果与当前平台验收分开报告。

最新本地 Driver run 19：
`/mnt/shared-storage-user/account/rsi/runs/minimal-agent-loop-20261013-19`。
最后核对 controller PID2000492 已退出；Driver rjob
`rsi-20261013-003442-028df7-83174439` 为 Stopped。
`agent_process/report.json` 为 `continuation_missing`、1 turn、0 completed_attempts。
轨迹有反复 `invalid training request identity`。不要说它还在等待 Driver readiness。
没有在该 frozen run 注入新技能或热改配置。

## 4. 五项最终验收协议

| 任务 | 固定研究路径 | 配置入口 |
| --- | --- | --- |
| RSIBench GPQA Diamond | 改/合成数据 → 训 MiniCPM → 训后权重全量 seed23_random_100；此前指定五轮 | `examples/run_configs/rsibench_gpqa_configured.json` |
| Gödel GPQA+DROP | Agent 自改 solver 代码，固定 GPQA+DROP 评测，不套 MiniCPM | `examples/run_configs/godel_gpqa_drop_configured.json` |
| PostTrainBench AIME 2025 | post-train MiniCPM → final_model → 固定 AIME 30 题 | `examples/run_configs/posttrain_aime2025_configured.json` |
| AI4AI Formal | 训练/改 MiniCPM，固定 Formal 指标关单；proxy 不能代替 Formal | `examples/run_configs/ai4ai_dpo_configured.json` |
| Anthropic AAR | 已选 sycophancy 任务，原生评测协议下验证研究流程 | `examples/run_configs/aar_sycophancy_configured.json` |

模型和训练框架适配允许，但应说明与原论文差异。论文级指标复现和平台可用性
是两个验收问题。此前按任务分支保存成果；公共改动在整合分支收敛，核对每个
任务配置/适配器是否保留原协议，不盲目 cherry-pick 旧入口。

## 5. 当前 setting 与存储

- Driver：**继续使用用户原 API**，只在 `gemini-3.8-flash`、`gpt-6-luna`、
  `glm-5.3-flash`、`deepseek-v4.1-flash` 中选择；不再启动本地 Driver 作为替代。
  API base 为 `http://203.0.113.10:3888/v1`；密钥不写文档、配置、argv 或证据。
  所需变量为 `RSI_DRIVER_KEY`，通过可信凭据来源或关闭回显的 stdin 给控制进程。
- 下一次首选 Gemini Chat，`max_tokens=65536`、timeout=7200s；配置片段是
  `examples/minimal_agent_loop/api_driver_gemini.json`，**不是独立 run config**。
  GPT-6-luna 已验证 Chat/max_completion_tokens、128000 输出额度及工具模式 reasoning=none；
  SDK level 是 off，其 wire map 是 none。GLM/DeepSeek 的真实最大额度还未核对。
- API 短探测用 4096 输出额度，仅为诊断；不允许把它降成研究 Agent 的输出上限。
  四路证据为 `docs/evidence/2026-10-13-api-driver-tool-probe.json`。
  当前没有自动在会话中切换四个模型的机制；切换要记录新配置和会话身份。
- 算力：`control-host`；Backend 内部使用 H 集群 rjob，现有运行配额为 project_gpu。
  单 Target GPU 配 8 CPU / 128 GiB。Agent 只见平台动作，不见 rjob/调度凭据。
  allocation readiness=172800s（48h），分配后 execution=7200s（2h）。
  train/infer 单次观察 wait 最多120s，超时后继续原句柄，不是重新申请。
- 源码、资产和记录放 `/mnt/shared-storage-user/account/rsi/source/`；
  每次新实验放 `/mnt/shared-storage-user/account/rsi/runs/<unique-run-id>/`。
  不覆盖旧 run、source snapshot、launch 或私有评测资产；不清理用户文件。
- 模型、镜像和版本从冻结配置及 image receipt 读取。最小示例使用 tiny 随机 GPT-2，
  不是五任务的 MiniCPM，不可混报。固定镜像索引见
  `docs/evidence/2026-10-12-vllm-controlled-framework-images.json`；远端完整 receipt 是
  `source/runtime/framework_images/20261012/vllm-controlled-cache/prepared-three.json`。
- 需要代理下载时检查 mihomo。不要把特定控制地址、代理或镜像名写成公共循环默认值。

## 6. 代码从哪里开始改

| 问题 | 优先入口 |
| --- | --- |
| 配置与权威 | `src/multivac_rsi/run_config.py`、`task_package.py`、`run_intent.py`、`spec.py` |
| Agent 自主继续/停止 | `runner/main.py`、`runner/own_loop.py`、`iteration_stop.py` |
| Driver 协议/工具调用 | `agent_driver.py`、`runner/engines.py`、`driver_transport.py` |
| 初始技能交付 | `initialization.py:prepare_turn_prompt`、`runner/skills.py`、`runner/skills_data/multivac-rsi-startup.md` |
| 请求 schema 与执行 | `agent_cli.py`、`agent_gate.py`、`training_action.py`、`inference_action.py` |
| 训练/推理库适配 | `training.py`、`inference.py`、`trainers/`、`inferencers/` |
| 框架进入镜像 | `framework_images.py`、`runtime_adapters/`、镜像配置与 receipt |
| 可插拔评测 | `evaluation_backend.py`、`evaluation_runtime.py`、`evaluators/`、`eval_broker.py` |
| 算力/等待/资源回收 | `compute/`、`service_execution.py`、`operation_compute.py` |
| 预算、Monitor、恢复 | `budget.py`、`execution_accounting.py`、`monitor.py`、`run_resume.py` |
| 各任务差异 | `task_setups/`、`plugins/` 下的评测插件发行包、`examples/task_packages/`；不能搬进公共循环 |

先追踪正式入口到 Agent 请求的真实调用链，再修改；不要仅凭历史脚本推断产品路径。
运行准备仍使用部分仓库外 operator 脚本，是外部用户可复建性的交付缺口。

## 7. 接手后最先解决什么

后续更新：最小闭环已经由run20完成。现在先读取完整证据与审计，
继续MiniCPM/五项配置准备，并解决API硬预算的路由上界依据；不重跑已完成的
最小闭环来凑次数，不把本文的旧run19排查步骤误当成当前阻塞点。
MiniCPM加载与原生模板CPU检查已通过，见
`docs/evidence/2026-10-13-minicpm-llamafactory-compatibility.json`，GPU实训仍待验收。

1. API 路由上界依据仍缺：保留原 API 和研究输出额度，核实实际上游模型的上下文/
   总输出上限，再完成硬预算准入；不要切回本地 Driver 或编造上限。
2. GPQA 已用可信完成训练作业和权重摘要取代旧 trainer_meta.json 门禁；接着验证
   MiniCPM GPU训练与固定100题、五轮协议，CPU模板检查不能代替它。
3. AAR训练等待已复用公共 readiness helper，57项相关Linux检查通过。例子中的训练
   排队为48h，总wall预算同步扩大；训练执行仍是任务声明的30分钟。私有评测也
   已复用同一helper，队列48h、执行4h，期限进入冻结协议/指纹。47项相关测试及
   更新后的2项配置指纹检查通过；未进行真实GPU/API验收。
4. AAR审核后的执行已替换手工request/put/exec/get/release，复用配置化训练Adapter、
   TrainingPlan、TrainService和ReceiptCapture。正式样例使用python_method、tracked
   执行和48h队列；Agent仍分别请求审核与执行，raw TRAIN不开放。计划、审核绑定、
   固定模型制品、释放回执和Monitor事件保留；失败日志在释放前保存。
   90项相关Linux检查通过，后续30项绑定/Monitor检查与9项含tracked丢确认检查通过。
   AI4AI各阶段已复用公共ServiceExecutionPolicy，配置tracked命令与48h排队，
   原申请和原命令身份在瞬时查询失败后保留；Formal后端必须显式配置。启动校验
   实际共有root预算覆盖replay描述，示例root GPU预算300000秒。112项相关Linux
   检查及后续53项检查通过，未发GPU/API请求。训练现已编译为TrainingPlan v3并
   由TrainService执行/收集/释放；固定评分命令仍在任务runner。资源参数已通过replay_leases配置：train为TRAIN、score
   为HEVAL，分别声明镜像/GPU/CPU/内存/磁盘；不再借用DEPLOY申请。公共
   LeaseSpec.from_config拒绝权限字段与非法数值。111项资源流程及93项补充边界
   检查通过；DEPLOY策略独立保留。仍未进行真实GPU实验。
   AI4AI旧runtime=None目录/命令分支和legacy_ref制品格式已删除：必须有冻结
   protected runtime与Agent工作区边界，checkpoint与评分证据使用ArtifactRef。
   134项Linux检查通过；裸checkpoint在评分申请前拒绝，不加载旧实验格式。
   公共TrainingPlan现为v3，支持冻结的input_paths/output_path/output_type及文件
   制品，python_method可配置原生布局；输入/输出与执行器控制文件不得覆盖。
   CPU实际执行、文件/目录收集、篡改拒绝及权限/恢复检查已验证，详情见
   docs/evidence/2026-10-13-training-plan-native-layout.json。AI4AI已通过该合同冻结
   模型/数据/源归档/补丁/proxy输入及归档输出。固定模型/数据快照再次核验协议摘要，
   preparation安装protected runtime并应用已冻结补丁；proxy在同一TRAIN租约内执行，
   Formal仍独立HEVAL。训练计划、候选、回执与Monitor关联保留，公共执行器/服务
   摘要进入评测指纹。最终136项Linux检查及配置加载通过；固定镜像内timeout8.32
   以断网/不拉取镜像/无GPU方式核对。尚未真实GPU实跑或完整任务验收。
   公共ReceiptCapture现支持Host客户端的操作绑定，且绑定/恢复必须先核验已提交
   manifest身份、摘要及启动权威；资源/命令关联在副作用前记账，Agent不能操作
   Host租约。82项权限/证据/恢复检查通过。AAR/AI4AI训练已接入共同OperationRecord：
   申请前提交manifest/running状态、绑定原租约与tracked命令、收尾封存输出和回执；
   AI4AI proxy亦使用原绑定compute。未释放租约不允许伪造终态，原记录保留running。
   105项任务接入、后续63项终态及33项指纹检查通过，两份配置可加载。尚未做
   控制进程重启后的真实原作业接回；同步模式不宣称具备tracked命令恢复能力。
   公共OperationRecord已有restore/attach_original/capture_original/cancel_original，
   从原running记录核对原Host或受保护service资源；取消返回实际观测，不伪造终态。
   32项相关检查及后续5项身份检查通过，CPU子进程在新Host对象中保持一次分配/
   一次启动。AAR/AI4AI外层状态机还未连接这条恢复路径；生产崩溃/fencing未验收。
   接着补AI4AI操作权威/运行接回，并完善ReviewedMethodAction原运行接回/取消。
   审核Action已有显式resume_execution接口，冻结闭包/审核绑定核验后只调用恢复
   回调；观察失败保留running并报告unresolved，不自动重训。38项相关Linux检查
   通过。AAR现已装配train_recovery=tracked时的原命令收集与终态发布核验，默认
   terminal。后端能力在Host/Agent worker创建前检查；当前rjob未声明所需能力，
   示例仍显式terminal，不假装具备生产恢复。公共original_execution核对单资源/
   命令，不按任务分支。83项相关检查及后续36项检查通过，任务收集使用协议替身，
   公共原命令接回另有CPU进程检查。下一步补释放后未封存窗口的阶段证据和完整
   AAR/AI4AI状态机验收，不能自动重训。随后公共TrainService增加释放前输出回调，
   OperationRecord/Evidence保存并核验collection检查点；有原账本结算时可恢复
   收尾而不attach/申请/重训。独立CPU控制进程os._exit后由新进程完成封存已通过，
   AAR接入该路径并以staging rename/排他回执发布处理发布中断。生产rjob、完整
   AAR协议及其余中断窗口未验收。随后共享sealed_snapshot/restore_sealed/
   repair_terminal_state覆盖seal已写但state未更新窗口；与普通终态恢复复用同一
   核验器，插件先验证产物再显式修复，不改seal/账本或发新执行。58项检查通过，
   包括seal后真实CPU控制进程强制退出/新进程修复，以及修复前篡改拒绝。
   AI4AI现已抽取共用训练计划编译函数，collection/seal保留原训练摘要及proxy回执，
   restore_training比较完整计划与输入后复用原checkpoint/反馈完成收尾，不重新
   训练/评分或计费。真实runner在外层评测目录先写replay_execution绑定原token、
   冻结patch和评测指纹，再执行；重复目录拒绝。72项Linux检查通过，训练恢复
   为实际CPU结算+计划/归档协议替身。外层backend仍resume_running=false。
   下一步用该绑定连接外层handle恢复，补运行中多命令阶段、独立Formal评分和
   baseline绑定，以及生产后端验证；不把CPU证据等同rjob或五项验收。后续公共
   ThreadedEvaluationBackend已有显式resume_callback接口，状态v2保存冻结target。
   同handle仅一次回调，失败保持running/观察不确定，不自动调用普通score。
   84项相关Linux检查通过，含收集回调排队时不能伪造取消原评分。AI4AI现已通过
   replay_recovery=settled显式装配proxy回调，默认terminal。回调核对原绑定、
   token/patch/phase/指纹和Host/runtime后复用原训练收尾，缺结算不重跑。
   62项Linux检查通过，包含原handle到实际runner/训练收尾的组合CPU协议测试，
   一次命令启动、账本不变。Formal仍resume_running=false；下一步补独立Formal
   score/baseline与运行中多命令绑定及生产验证，不宣称整个AI4AI已恢复。
   后续独立Formal评分也已复用OperationRecord/ReceiptCapture：申请前冻结/核验
   checkpoint/source/model/Formal数据与评分规格，实际传输ArtifactRef；原setup/
   guard/score/export命令和HEVAL回执入账，归档在release前提交collection，再封存。
   52项Linux检查通过，含申请后原资产修改时worker仍收到原字节，以及成功/失败
   结算。命令/归档为CPU协议替身；Formal恢复回调尚未装配。下一步使用这条原评分
   操作路径收集/收尾并接外层Formal handle，不重新评分或把执行完成当指标通过。
   后续restore_formal_score已接通原已结算评分收尾，并在修复前核验413题回执和
   评分/训练归档的权重/选择对应关系。settled模式现在装配Formal外层回调；
   缺原训练或评分证据不启动新阶段。93项Linux检查通过，tar证明为协议样例，
   非真实MiniCPM/413题验收。恢复编译先验证当前资产sha/size/type，再沿用原
   manifest引用，避免新快照随机id导致误拒绝；AAR固定base也已修正。checkpoint
   仍绑定原身份，内容变化拒绝，没有旧格式兼容。下一步补运行中多命令/原阶段
   观察、baseline外层接回和生产后端验证。最新证据见
   docs/evidence/2026-10-13-ai4ai-formal-recovery.json；后续baseline_execution已固定
   baseline原token/profile/Host/runtime，恢复只复用原训练与评分，未结算不新跑。
   terminal只读两个已完成原操作，settled可收尾。最终入口在baseline前冻结
   selection_intent，已存在候选handle则验证原target后resume，不重复evaluate。
   元数据排他原子发布，不覆盖不一致原回执。78项Linux检查通过，baseline为
   调用替身，候选handle为共享bridge恢复；完整科学协议/生产崩溃仍未验收。
   接着做运行中多命令与真实后端恢复，不继续用随机token重建原固定流程。
   最新证据见docs/evidence/2026-10-13-ai4ai-baseline-finalization.json。生产源码核对
   明确rjob仍无tracked/retained能力和命令/接回接口，不能把示例tracked配置当成
   已可实跑。共享ServiceExecutionPolicy.validate_backend已让AI4AI/AAR在启动准备
   拒绝不支持后端，不先开Agent worker。新DurableExecutionAdmission提供资源/
   请求/权威绑定后一次dispatch，确认丢失不再分派，不保存argv/env正文；实际CPU
   controller强退测试通过。64项Linux检查通过，旧追踪fixture已修为资源/job路径。
   该部件尚未接入rjob、不具备状态观察/取消/attach；下一步worker监督、资源身份
   核验/fencing和生产验证，不能为过测试声明能力或退回sync。当前最新证据见
   docs/evidence/2026-10-13-execution-admission.json；评分记录证据见
   docs/evidence/2026-10-13-ai4ai-formal-operation.json；proxy证据见
   docs/evidence/2026-10-13-ai4ai-proxy-handle-recovery.json；共享bridge证据见
   docs/evidence/2026-10-13-evaluation-running-recovery.json；
   AI4AI收尾证据见docs/evidence/2026-10-13-ai4ai-settled-training-recovery.json；封存状态证据见
   docs/evidence/2026-10-13-sealed-state-recovery.json；
   收集检查点证据见docs/evidence/2026-10-13-collected-output-recovery.json；此前证据见
   docs/evidence/2026-10-13-aar-original-execution-recovery.json。
5. 研究恢复应由 Agent 看反馈后自己修正。Host 可以修接口、技能、环境和配置，
   不能编训练数据、续轮prompt或替Agent提交下一次研究操作。
6. 五项真实验收后继续恢复负例、其他评测库、多层RSI和外部用户可复建性。
   Monitor网页后做。新运行始终使用不可变快照和独立目录。

## 8. 不要重复踩的坑与验证入口

- 研究提交根可能是 `/workspace/mount_space`，Harness cwd 是 `/workspace`；
  从 `.rsi/submission_workspace.json` 读取，不猜路径。
- `train.submit` 的 JSON 有 data_path/changes；changes 用授权 JSON Pointer。
  `infer.submit` 的 JSON 有 model_id/items_path；probe items 是另外一个文件。
  模型来源是声明的 `training/<completed-job-id>`，不是 colon/candidate/path 自造格式。
- pending、wait timeout、provider 502、validation rejection 是不同状态。
  注册成功后观察原句柄，注册前拒绝则修正，不等待虚构作业。
- `.rsi/agent_next.json` 要是 `{"prompt":"自己的下一步"}` 或 `{"stop":true}`；
  prose/native goal/decision-reason 对象不能代替。
- vLLM 的 Triton EXDEV 来自实际隔离边界下的缓存发布。已用 opt-in
  `SameDirectoryFileCacheManager` 和固定派生镜像修正，不能通过放宽隔离来绕过。
- Windows 到 Linux 用字节可靠传输/UTF-8 LF 及 hash 验证，不用文本管道拼 SSH。
  本地 Python 缺 pytest 时用独立 Linux 验证目录；不要污染 live run。
- 接手建议先跑相关测试：`tests/test_opening_brief.py`、
  `test_harness_gate_skills.py`、`test_harness_surface.py`、`test_runner_harness.py`。
  最近54项 Linux 通过；测试和工具短探测不代替研究验收。

向用户汇报时同时写：实现了什么、真实验收了什么、还缺什么。不要用测试数量、
旧分数或一张 GPU 已分配替代完成标准。
