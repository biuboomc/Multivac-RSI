# 平台整合进度：2026-10-08

本轮基线：`repro/platform-consolidation`，`fad25b6`。总体目标见[工作目标与计划](superpowers/plans/2026-10-08-platform-work-goals-and-plan.md)。本文包括组件验证与真实库/Agent 集成证据，不表示五任务复现已经验收。

## 当前状态（21:20 更新）

公共源码 `4412feb` 已同步 GPQA 分支。新增配置启动入口仍只支持本地 dev-open transport；完整远端统一入口与五任务迁移未完成。Linux 最新相关检查 76 passed。受限 ROLL/H200 中，MiniCPM 的完整 vLLM 编译、CUDA Graph、健康检查与一次公开提示推理已通过；诊断作业已查询为 Stopped。[服务验证](evidence/2026-10-08-confined-minicpm-serving.json)是环境证据，不是 benchmark 成绩。

正式运行 `run-20261008-203159`，控制 PID 1415193，使用 `platform-4412feb`；源码归档 SHA256 `cf9ac9175cb7b6c719128b7fd83c197d7b2b7a0c85f7b57c0696310c74ddbcd8`。Gemini 3.8 Flash / DSH 已结束：参考全100评测完成，37/100；随后 driver 返回 `content_filter`，Worker 报告 turn_error、exit=1。训练后候选完成 0 次，无训练数据或训练执行证据。Agent worker 与首个 TRAIN 作业均已真实查询为 Stopped，Host 已释放/回收租约。[参考回执](evidence/2026-10-08-agent-requested-gpqa-reference.json)证明参考请求来自 Agent，不能作为五轮成功。当前没有继续实跑；已向用户询问后续 driver 选择，不自动绕过拒绝或把退出标成成功。

21:00 补充：控制进程与 Agent worker 已重新确认存活。Agent 已自行调用 task-view 并在 20:54 提交 `pristine_model` 参考请求（`ref-209cdb505b4f4761a9268652099123a2`）；真实 H200 预检通过，评分句柄仍在运行。前期 Agent 搜索 Gate token 时核对了自有 runner/SDK 的环境字段存在性，确认已注入；未读取管理认证文件、未输出任何凭据值，也未替 Agent 提交参考。五次训练后评测仍待完成。

公共评测装配新增 Host-only `EvaluationRuntimeContext`，以显式 factory keyword 注入 ComputeAdapter、ArtifactAdapter、Monitor、run_dir 和可选 EnvironmentAdapter。旧 factory 保持兼容，context 不进入 Agent/target JSON；这是可信插件依赖接口，不能作为恶意插件隔离承诺。真实 LocalProcessBackend HEVAL 租约执行/制品/日志/释放验证及相关回归 **56 passed**。环境对象的配置装配、多 target、远端统一入口与更多真实库仍未完成。

`d7b5207` 已同步 GPQA 分支；Windows/Linux 相关检查分别 **56 passed**。首次 Linux 新用例暴露 Host 解释器绝对路径被参考 backend 当作 worker 路径的问题，已改用 worker 的 `python` 命令并补接入说明。新增 `provider_refusal` 分类：DSH 的显式 content_filter/refusal/safety 结果是失败，Agent-owned 与 legacy 会话均立即停止，不生成 Host 研究重试 prompt。分类相关检查 **27 passed**；这项修补尚未部署或进行新的真实 driver 运行。

## 17:13 运行职责核查与纠正

- 用户明确要求研究 Agent 自主发起研究操作，只使用统一平台接口；rjob 属于后台算力适配器。开发者使用的技能不属于研究 Agent 的运行流程。
- 核查发现 GPQA launcher 的 `bind_gpqa_run()` 仍在 Agent 启动前主动执行基线评分。这不符合本次要求；后续需改成 Agent 显式请求固定的只读参考模型评测，保留同协议基线和 accuracy gain，且不占五次训练后评测。
- `run-20261008-165720` 已完成 Host 发起的基线并进入 worker 执行阶段；为纠正启动路径，向经核实的控制进程 1390234 发送 SIGINT。进程退出，账本记录 deploy/worker 两个 lease RELEASED；17:13 的真实 rjob 查询确认对应作业 `rsi-20261008-165721-d56040-42124870`、`rsi-20261008-165755-8979f9-76536537` 均 Stopped。此次记录不能用作五轮 Agent 自主复现成功证据。
- AgentGate 暴露统一 lease/connect/eval 操作，但 describe 含后台名称/notes，异常可能携带后台细节，分发源码包含后台实现模块。当前 dev-open 模式尚未证明 Agent 无法直接取得管理能力；源码可见性与管理权限隔离须分别核查，不能用不告知 Host IP 代替权限边界。
- 此次未启动新运行；上述修改仍待实现与验证。

## 参考评测请求与 Agent 接口修正（后续代码验证）

- 已移除 GPQA 启动时的主动基线评分。Task Package 的 baseline 配置进入 RunIntent；Host 只冻结配置 ID 对应的参考模型，Agent 使用 `eval submit-reference` 发起同协议评测。CLI/Gate/Broker/异步后端与 Monitor 贯通，Agent 不能在请求中指定 Host 路径或替换参考候选。
- 基线不占五次训练后候选额度，也不能作为最终训练结果选择。未完成必需基线时拒绝候选提交；重复请求复用原句柄，失败/取消后可由 Agent 显式重试。已完成参考恢复保持同一身份；线程桥仍不支持运行中恢复，明确拒绝而不重跑。
- GPQA accuracy gain 根据固定参考回执计算，并校验协议与参考摘要。closing 审计将参考与训练后评测分开，要求 Agent 请求、句柄和真实回执关联；旧 Host 基线不能满足新验收。
- Agent 的 wait/entry/connect 仅返回 Gate 租约描述；实际 SSH 信息留在 Host。describe 保留能力而隐藏供应后台名称和自由文本说明。rjob 的 Agent 日志不再混入适配器提交记录；BackendError 返回通用执行失败。运行包仍含公开后台实现源码，这不是管理权限隔离的证明。
- 最新相关验证 **138 passed、3 skipped**，包含一次真实 Python command evaluator 协议执行（非模型/论文评测）和组件层参考冻结、失败重试、观察超时、完成恢复、五轮计数以及接口投影。跳过项是当前 Windows 不支持的 Unix Gate 路径；未声称全仓通过。
- 新的正式 GPU 五轮运行尚未开始。下一步需核查实际 worker 管理能力暴露，再用新的源代码快照验证 Agent 基线请求与五轮闭环。全部五任务及完整权限、恢复、递归目标仍未完成。

## 最新主线验证（评测生命周期工作包）

### Linux 验证与实际 worker 凭据检查补充

- 公共改动已提交至整合分支并同步至 `repro/rsibench-gpqa-diamond`。最新执行代码为 `12e6a0f`；Windows 相关检查 **146 passed、3 skipped**，control-host 的 Python 3.10 上 **73 passed**，包括真实 TCP/Unix Gate 和 CLI 的本地执行协议。GPQA `--check` 通过，未因此声明正式五轮运行成功。
- Linux 实测发现 Python 3.10 的 Future 超时异常不同于内置 TimeoutError，已在后端统一为观察超时；同一句柄继续运行，不重跑。
- 初次 0-GPU worker 检查发现 Kubernetes service-account token 自动挂载。已通过已安装 rjob SDK 修改提交的 Pod 模板：`automountServiceAccountToken=false`。实际新 worker 验证该 token 路径消失；CLI 没有此字段开关，SDK/模板不兼容时不回退到普通提交。
- 扩大检查发现 **Agent runner 镜像与 ROLL TRAIN 镜像仍均出现 `/.auth/accesskey_id`、`/.auth/accesskey_secret` 文件名**。只检查了路径和文件名，未读取内容、未使用这些凭据调用 API。SDK 源码确认 rjob client 会从此目录读取管理认证信息，所以单凭不安装 rjob 不能证明管理权限隔离。
- 已增加执行前凭据检查，发现上述目录、已知私钥或管理环境时拒绝执行；同时关闭 SSH agent forwarding。真实 guarded worker 已被拒绝执行。后续一次 **开发者专用的 0-GPU inventory** 暂时绕过此检查，只执行路径/名称诊断，未启动 Agent、driver、训练或评测，不能算作研究成功或隔离证据。
- [实际环境 inventory](evidence/2026-10-08-worker-management-boundary.json) 分别记录 worker 和 TRAIN 镜像。检查涉及的作业均在真实 rjob 查询中确认 Stopped：`rsi-20261008-173920-b06ae1-60853273`、`rsi-20261008-174709-a21476-29802423`、`rsi-20261008-175209-9d881b-30660618`、`rsi-20261008-175355-e387d0-35794299`、`rsi-20261008-175425-c49f4f-66146331`。
- 上述是初次凭据检查时的阻塞，后续进程边界和当前状态见下节。

### 进程边界与启动修复

- 两个镜像已验证继承式 Landlock 文件系统限制：直接私有路径及 `/proc` root 别名无法打开，系统目录写入被拒绝；进程 capabilities 清零、NoNewPrivs 生效。Gate exec/connect/get/put 使用同一限制，正常目录及二进制文件往返、拒绝后的继续执行、ROLL CPU 优化器及产物保存通过。[Gate 检查](evidence/2026-10-08-confined-gate-contract.json)与[双镜像检查](evidence/2026-10-08-landlock-worker-train.jsonl)均为开发验证，不是自主研究证据。
- Reviewed runtime 由 Host 专用安装接口校验摘要并安装到 `/opt`；Agent 无法调用此接口。普通执行仍受边界限制。这是文件系统边界，未提供完整网络隔离或完整对抗性沙箱。
- 正式尝试 `run-20261008-190151` 已失败并退出，未发生模型调用、参考评测或训练。runtime 安装已成功，剩余启动错误是共享工作区 `harness` 创建权限不足。
- rjob 新增 Host 配置 `workspace_mode`，仅对新建的适配器工作区显式设置权限，避免 Host umask 与容器 uid 映射破坏可写约定；已有目录不改权限、符号链接拒绝。GPQA 配置使用十进制 511（0777）。该模式允许其他可到达此共享目录的集群用户访问，不能作为多用户隔离承诺；父目录与存储 ACL 由部署者配置。它不恢复进程特权，不涉及研究内容生成。
- `8c9a5da` 已同步至 GPQA 分支。Linux 相关测试 **54 passed**，覆盖 umask、已有目录和链接拒绝、Agent CPU、GPQA 生命周期及 runtime 安装权限；Windows 后端检查 **32 passed、1 skipped**，另一组 **23 passed、2 skipped、1 failed**（符号链接创建缺少系统权限，Linux 同项已通过）。真实受限容器中的 Harness 初始化、marker 和研究目录写入通过：[初始化证据](evidence/2026-10-08-harness-initialization.json)。此探针没有模型调用。
- 正式运行 `run-20261008-192036`，PID 1398944，Gemini 3.8 Flash / DSH，五次训练后完整 100 题评测；启动配置保持每个训练租约 1 GPU、8 CPU、128 GiB。Agent 自行读取任务和训练器，制定五轮计划并请求 `pristine_model` 参考评测。参考的 GPU 预检失败，Agent 自行请求重试后再次失败；开发者随后中断运行以修复环境，PID 已退出、租约 RELEASED、真实 Agent rjob 查询 Stopped。没有任何训练后评测成功。[部分请求轨迹](evidence/2026-10-08-agent-reference-failed-cuda.jsonl)只证明这些请求来自 Agent。Controller 向外返回实际 module exit code，不能因 SSH 返回成功而误判研究通过。
- CUDA Error 304 经只记录路径/ioctl 的 strace 定位为驱动写 `/proc/self/task/<tid>/comm` 时被拒绝。新增显式 `proc_runtime_writes` 配置：仅授予已有 proc 文件写入，不增加创建/删除或读取权限；启动要求 `/proc/sys`、`sysrq-trigger`、`irq`、`fs`、`bus` 已只读挂载，否则拒绝。它是 proc 运行时兼容策略，不能称为仅允许 thread comm 或完整进程隔离。H200 实测 GPU 优化器与子进程 CUDA 成功，私有路径和 root 别名打开被拒绝，`/etc/hosts` 与内核 hostname 的写打开被拒绝，capabilities 仍为 0、NoNewPrivs=1：[GPU 诊断证据](evidence/2026-10-08-confined-cuda-proc-policy.json)。诊断没有模型调用或 benchmark 评分。
- 修复 `df47cbe` 已同步 GPQA 分支；Linux 相关检查 **66 passed**，Windows 后端检查 **39 passed、1 skipped**。GPU 诊断作业 `rsi-20261008-193320-ffe56f-1652032` 已实际查询为 Stopped。新正式运行 `run-20261008-194238`（PID 1405906）使用 `platform-df47cbe`，源码归档 SHA256 `1677d4641c32d3e7160046644ba18bab184e3488e363ccb9ed5a19999225fc9c`；已启动，五次训练后评测尚未验收。Controller 的 `process.json` 与 Monitor/回执共同决定状态，单一 running 标记不是成功证据。

### 统一入口与服务启动诊断

- `08940c1` 增加 `multivac-rsi-run <config.json>`，装配 Task Package、Compute、Evaluation、Monitor 和已有 Agent process runner；启动配置留存、路径相对于配置文件、显式插件 entry point 选择、凭据环境变量引用、旧目录拒绝覆盖。当前仅支持 `local_process`/`dev-open`；远端准备和统一容器装配尚未完成。[接入说明](CONFIGURED_RUN_ENTRY.md)及本地 ARC CPU 示例已提供。相关 **33 passed**，其中新入口使用脚本 transport 替身和真实 command evaluator，不能作为模型自主证据；样例 `--check` 通过，没有把历史真实 ARC 记录冒充该配置实跑。
- `run-20261008-194238` 中 Agent 自行请求参考并重试；真实 H200 GPU 预检成功，但 vLLM 健康检查失败。读到的服务日志确认 Triton 原子缓存的跨目录 rename 被 Landlock ABI1 拒绝（EXDEV），并非仅启动慢。开发者中断控制进程保留故障证据，未开始任何训练后候选评测。
- 新的可选 Triton cache manager 在目标文件同目录创建临时文件，保留原子替换与文件系统边界；策略留在评测运行配置，兼容模块仅在已安装 Triton 的环境加载，其源码和运行参数进入 GPQA evaluator fingerprint。真实 ROLL、0 GPU 检查复现原生 EXDEV，并验证 binary/metadata 写入、覆盖与临时文件回收：[缓存证据](evidence/2026-10-08-real-triton-cache-contract.json)。尚待完整 vLLM 推理验证。
- 公共服务就绪检查新增显式 deadline，替代旧短 attempt 上限；实际进程退出可提前失败，观察失败不冒充退出。GPQA 默认两小时，失败日志在 lease 释放前保存到 Host 私有目录。权重 archive 传输新增 `transfer_temp_root`，避免并发 5GB 权重占满控制机 7GB tmpfs；每次传输仍独立暂存并清理。


- 新增 `multivac_rsi.evaluation_backend.v1`，配置装配 capabilities、异步 handle、status/wait/cancel/resume、receipt/usage。线程桥只支持排队取消与已完成回执恢复，明确不提供运行中取消或 live resume。Broker/Gate/CLI 贯通异步候选提交与最终选择。
- `Host.from_task_package()` 装配权威配置、评测后端、Monitor 与 Agent 安全目标投影。版本化外部 evaluator 无需借用旧 QA profile 或虚构 gold item。
- **真实 lm-eval 已通过：**`library-arc-cpu-20261008-073756`，ROLL_0722、0 GPU，tiny-gpt2，ARC Easy test 两题，seed23。score=0.0；该分数不用于论文效果结论。查询超时保持同一 handle，随后 completed，并选定冻结模型。
- 实际版本：lm-eval 0.4.9.2、Torch 2.10.0+cu130、Transformers 4.57.6、datasets 3.1.0、accelerate 1.7.0、HF Hub 0.36.2。ROLL 原 Transformers 5.2 缺少此 lm-eval 引用的接口，因此只在独立 evaluation_env 固定兼容依赖。
- lm-eval 原生 CLI 验证实际 split，保留 sample counts/task versions，失败 stdout/stderr 留在 Host 评测目录。每个 score 使用独立原生输出目录。
- `AgentProcessSpec` + `run_agent_process()` 是 **dev-open 参考 transport**：Host 启动一次独立 runner，已有 Harness 执行工具和后续决策；支持显式 driver、凭据环境变量名、两小时超时和原生 Harness 环境配置。缺少引擎/无效 driver 会失败。该 transport 共享文件系统，不能作为隔离证据。
- **真实 DSH + Gemini Agent 小规模闭环已通过审计：**`agent-arc-cpu-20261008-075540`。Agent 自行读取基线反馈，生成 8 条样本与训练脚本，修复 AdamW 导入错误，执行 5 次训练更新，提交完整更新模型、读取第二次评分并显式选择最终候选。两份候选摘要不同，embedding 权重差 L2=1.462744；两次 acc 都为 0.0。SDK 工具序列与 Gate、冻结候选及原生回执关联，Host 仅做初始配置/公开基线复制和协议执行。
- 这是一次 Harness turn 内由真实模型执行的多次工具/研究操作，含两次完整评测；不能把 `turns=1` 误读为只提交一次，也不能声称已验证跨 Harness turn 的 continuation/resume。早期失败的传输和 sandbox 记录保留，不计入成功证据。
- 完整集成证据：[真实库回执](evidence/2026-10-08-real-lm-eval-library.json)、[真实模型闭环审计](evidence/2026-10-08-real-agent-lm-eval-loop.json)。共享存储保留原 SDK/session、训练脚本、候选与 evaluator 日志；本次专用 0-GPU worker 已释放。

最新相关回归：**115 passed、1 skipped**。另一个含 Monitor 的相关检查为 **125 passed、1 skipped、1 failed**，失败是已有 Windows symlink 权限错误。不是全仓通过。下方表格是此前记录，最新状态以本节为准。

### 紧接着要做什么

1. 将已验证的路径迁移到 GPQA 的固定五轮与完整 seed23_random_100，再按 AI4AI、Gödel、AIME、AAR 顺序验收。维持各任务分支，公共能力从整合分支同步。
2. 迁移时补必需的多 target 装配和任务插件注册；当前外部后端仍只装配主 target，不能声称 Gödel 两指标和 AI4AI proxy/Formal 已在此接口完整支持。
3. 完整累计预算、远程配置装配、本地 serve 实跑、VLM/Agent 真实开源库，以及隔离/恢复/递归仍未验收；按用户顺序推进，当前不扩展细化权限或递归。

## 当前优先级

按用户最新指示：**可配置开源评测 → Agent 自主闭环 → 复现任务真实验证 → 细化权限、隔离、恢复与递归**。后续工作不继续扩展环境权限细节；已经开始的基础修补已整理保留。

## 本轮已经实现的主线能力

| 能力 | 实际行为 | 验证范围 |
| --- | --- | --- |
| 配置驱动评测器装配 | Task Package 根据目标 adapter 创建后端；内置 `command`、`lm_eval_harness` 和用户注册插件使用同一 factory 接口 | 真实命令执行、结果解析、插件装配的组件测试；未运行真实 lm-eval 模型评测 |
| 外部后端替换旧 scorer | 配置外部 evaluator 后不初始化旧 native scorer，旧 DPO/Gödel 源码检查也不再拦截替代后端 | 以三个 native 名称进行替换验证 |
| 候选类型贯通 | CLI 接受配置声明的类型，包括 `final_model`；配置后端在执行前拒绝错误类型 | CLI → GateHandler → Broker → 目录冻结 → 命令 evaluator 的测试，非真实 MiniCPM 训练 |
| 指标语义与反馈 | 保留各指标；选择第一个公开声明指标作为主指标，不平均不同指标；按 maximize/minimize 与 minimum_delta 比较；过滤 private 指标，none 模式不回传指标 | 多指标、最小化方向、恶意忽略投影 policy、缺失/非有限指标等测试 |
| 每次评测独立回执 | 每个 attempt 有独立目录；提前拒绝重复 ID，防止旧回执与冻结候选被复用/覆盖 | 实际 evaluator 命令未写新回执和重复 ID 的负例 |
| 最终候选选择 | 外部 evaluator 可通过 `request_final` 选择冻结候选，不再依赖未建立的旧 Heval attempt | 真实命令适配器的提交、评分与选择测试 |
| Agent 继续/停止协议 | 后续 prompt 来自 Agent；缺失/损坏下一步与明确 stop 区分；不再由尝试次数推导隐藏 turn 上限 | 脚本 harness 的协议测试，不是模型自主性证明 |
| 可信进度读取 | worker runner 通过 `eval.status` 读取 Host 完成次数与反馈读取状态；状态查询不替 Agent 消费反馈 | callback 覆盖可写状态文件、Broker 状态读取的组件测试 |

命令 evaluator 与 lm-eval adapter 默认超时为 7200 秒，可由运行配置覆盖。此超时与任务总预算、Agent 停止条件分开管理。

## 本轮保留的基础修补

- RunIntent 的嵌套配置深度冻结，导出为独立 JSON 值；Broker 向插件传递普通 JSON 对象，避免 mappingproxy 序列化回归。
- Host 保存启动权威快照；恢复拒绝配置变化、损坏快照或缺失预算账本，不覆盖原状态。
- Agent 文件传输默认范围收窄，控制文件拒绝规则优先于 allow roots；目录中的越界链接以及下载产物中的链接被拒绝。
- 角色可声明只读根目录与可写目录，Docker 生成对应参数；Local/rjob 不支持时拒绝。Docker/rjob 不再将未过滤网络声明为 whitelist。
- Docker 严格文件系统模式拒绝未解析的 URI mount。

这些能力尚未完成真实容器内的任意 shell 越权验证，也不代表完整 TargetScope、对象 ACL 或外部用户安全部署已经验收。

## 验证结果

最后一次相关检查：**158 passed、2 skipped**，覆盖 Agent-owned session、配置 evaluator、Broker/Gate、源候选、任务包、配置冻结、预算恢复及相关 Compute/Docker/rjob 行为。

较广回归在后续小修补之前执行：**595 passed、35 skipped、2 failed**，使用 `PYTHONUTF8=1` 并排除了 `tests/test_agent_cpu.py`。两项失败为已有容器 harness 的 work.exec 测试和 Windows 符号链接权限；不能把该结果称为全仓通过。后续新增修补由上述相关检查覆盖。

本轮有两次独立代码审查。已针对冻结后 JSON 序列化、未解析 mount、下载链接、旧 scorer 检查与重复 attempt ID 补充失败测试并修复。

## 主线仍需完成

1. 将 evaluator 装配接入统一用户启动入口，并补能力声明、版本与异步句柄生命周期；目前后端评分仍同步执行。
2. 补齐多 target/不同反馈模式的处理。当前外部 adapter 支持 aggregate/none，其他模式明确拒绝；当前装配使用主 target。
3. 对真正的开源评测库执行模型评测，验证依赖、命令、结果定位和 metric ID 匹配，而不只使用协议测试脚本。
4. 使用真实 driver 验证反馈后的数据/源码修改、训练/执行请求和再次评测全部来自 Agent；验证本地 serve 与远程 API。
5. 核对正式停止、最终选择和失败处理在真实 worker 上的行为，随后依次验证 GPQA、AI4AI DPO/Formal、Gödel、AIME、AAR。
6. 在每次真实验证后更新公共能力、配置差异和平台必需改进矩阵。

恢复、细化隔离、完整对象权限及多层 RSI 保持在总体目标内，按最新顺序在主线验证后继续。
