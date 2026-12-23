# 当前统一平台验收进度

## 当前优先级（2026-10-13）

最新组合边界在真实0-GPU rjob节点通过：独立uid、PID namespace、Landlock文件
规则和offline网络一起执行，HOME授权写入成功，私有路径及proc alias读取、
越界写入、外网连接均被拒。作业`rsi-20261013-102301-f3a03f-82127004`已确认
Stopped。管理环境66项通过、1项因无Landlock跳过；节点的正向检查没有跳过。
见[证据](evidence/2026-10-13-worker-combined-boundary.json)。没有模型/API/GPU
研究运行。rjob tracked/retained仍为false，daemon与原资源fencing接回继续开发。

最新边界构件：配置独立研究uid/gid、SO_PEERCRED控制连接检查、可选PID namespace
root init。26项Linux CPU特权检查通过：不可恢复root、不继承/读取控制环境，
即使socket路径开放也拒绝研究uid；实际double-fork/setsid后代在取消和超时后
均确认死亡（按原PID和启动时间核对）。见[证据](evidence/2026-10-13-worker-identity-namespace.json)。
rjob配置/目录权限/资源接回尚未装配；仍不宣布生产恢复或五项科学验收完成。

最新公共恢复部件：WorkerExecutionSupervisor 对原 subprocess 提供有界输出、
pidfd 身份绑定取消/超时、重复请求不重派；9项 Linux CPU 检查通过，见
[证据](evidence/2026-10-13-worker-supervisor.json)。这是调用进程内的部件，
尚无独立 worker daemon/RPC、后代进程边界或生产 rjob 接回。生产恢复仍未验收。

后续 WorkerControlServer/Client 已提供显式独立 worker 的 Unix socket 通道，
14项 Linux CPU检查通过，含 controller os._exit 后原命令观察与丢失确认只执行
一次；见[证据](evidence/2026-10-13-worker-control.json)。当时SSH/自动部署、同uid
Agent隔离、后代进程边界和rjob接回尚未实现；没有生产能力标记或科学验收增加。

随后SSH私有relay已实现：21项Linux检查通过，真实Windows→control-host探测确认
controller强退后新controller观察原running命令及原输出，派发次数1；worker已
停止且socket关闭。见[证据](evidence/2026-10-13-worker-control-ssh.json)。自动
部署、同uid研究隔离、后代fencing和rjob资源接回仍未验收。Unix socket连接隔离
不能仅凭Landlock读取规则推断。未启动研究GPU/API运行。

run 20 已结束并通过三框架的 Agent 自主操作闭环核对：两轮 LlamaFactory 训练/
lm-eval 评测，反馈后的不同数据，vLLM 加载选定的第二轮权重，Agent 最终选择
attempt-2 并写停止声明。原生 trace/checkpoint 已留存并校验摘要，六个相关作业
均确认 Stopped。证据：[完整记录](evidence/2026-10-13-minimal-agent-loop-20.json)、
[跨日志核对](evidence/2026-10-13-minimal-agent-loop-20-audit.json)。

验收范围是操作链路，不是模型性能或平台总目标：两轮分数均为 0.0；四条
公开推理输出都是空文本、各生成1 token。Collector 已分别报告执行状态、输出
数量和非空文本数量，2项相关检查通过。一次 Harness turn 内含68个 SDK step；
研究迭代数是两轮，不能用外层 turn=1 否定实际反馈闭环。

接下来准备五项真实协议，先核对 MiniCPM 与所选库/镜像。离线 CPU 加载已确认
MiniCPM5-2B（LlamaForCausalLM，2,516,756,480参数）可在 LlamaFactory0.9.3 /
Transformers4.52.4 中加载；template=null 自动解析原生模板，探测序列与原生
tokenizer一致。这不是 GPU训练、生成或论文验收。接口上下文/总输出上限没有
从当前 API 模型元数据端点返回；API 请求前的硬预算仍缺可信路由依据，已询问
用户，未编造 cap，也未启动新的五任务 API运行。生产恢复、物理负向边界、多层
RSI和外部用户首次接入仍需验证。Monitor网页继续排在这些前置闭环之后。

当前总目标未完成，五项最新统一平台协议验收完成数仍不增加。
后续GPQA准备已移除旧fixed-trainer产物标记要求，改用公共训练作业的可信
provenance、终态、冻结权重摘要及已释放GPU回执。Broker不把Agent同名metadata
投影成执行权威。96项相关检查通过；排队48h/执行2h、原生模板、最终模型保存
策略及真实模型摘要已写入示例，--check-plugins通过，没有新资源或API派发。
这不是GPQA真实五轮/full100验收。
接手先读 [开发交接](DEVELOPER_HANDOFF.md)。下文是逐阶段历史观察，PID不是活进程证明。

## 历史观察：run 20 进行中及此前运行

2026-10-13 更新：run 19 已结束，1 turn、0 completed_attempts，
stop=continuation_missing；本地 Driver 作业已 Stopped。用户要求后续继续使用原 API，
不再切本地 Driver。Gemini、GPT-6-luna、GLM、DeepSeek 四个指定路由已通过新的
Chat 工具调用/结果回传短探测，下一次首选 Gemini；未因此证明 native Harness 长会话或闭环通过。
启动操作技能已在首次输入自动提供，54 项相关 Linux 检查通过，尚未进行带新技能的研究验收。
随后补齐训练/推理的外层 submit_schema，并禁止把 --request 缩写成 --request-id；
55 项针对检查通过。新的 run 20（源码3c963af）已使用 Gemini Chat 启动，Agent lease READY，
控制进程PID2004110在最近核对时存活，训练/推理接口已绑定，尚无完成评测。
后续观察：Agent 已有效提交 train-round1；LlamaFactory SFT 完成并释放 GPU 资源，
Agent 自主发起 attempt-1 的 lm-eval 评测并读取反馈，分数为 0.0。
Monitor evidence_ok=False 的原因是要求至少两次提交核验改进轮次，不是评测执行失败。
推理、反馈后的第二轮和最终选择仍未完成验收；部分证据见
[run20 首轮快照](evidence/2026-10-13-minimal-agent-loop-20-partial.json)。
这不是闭环通过；先复查原进程和原句柄，不新开重复运行。
接手开发先读 [开发交接](DEVELOPER_HANDOFF.md)。
前面的 GPU 两轮训练/评测证据成立，尚未完成同一 Agent 会话下的三框架完整验收。
总复现完成数不因此增加。

五项复现暂缓，先验收配置所选的 LlamaFactory、vLLM 和 lm-evaluation-harness
在真实 Agent 自主两轮闭环中共同工作。Monitor 网页也暂缓。

CPU 两轮闭环（run 09）和 GPU 训练/评测两轮闭环（run 14）已有实际证据；
GPU run 14 的推理输入格式错误，不能当成三个框架共同闭环通过。
vLLM 的受控 GPU 环境诊断已通过，缓存兼容修正由固定镜像及配置选择，未放宽边界。
随后补全了插件推理输入协议，以及训练请求的 JSON Pointer 协议和公开校验反馈。
后续独立运行正在验证完整路径；48 小时是排队上限，分配后的执行上限仍是两小时。
细节及成功、失败证据见 [最小闭环进度](../progress/2026-10-12-minimal-agent-loop.md)。

以下 2026-10-11 索引为历史记录，不代表其中进程当前仍运行，也不增加五项复现完成数。

## 当前索引（2026-10-11）

较大Driver资产已全部校验完成（61079846238 bytes，固定HF提交144afc2...，qwen3_moe）。
新运行 `gpqa-local-driver-20261011-d0f4ab340e`（PID1944460）已启动单卡服务准备；
保持context262144/output128000/timeout7200s及原MiniCPM/full100/五轮协议。
尚未证明单卡服务READY或新的训练候选，不增加复现完成数。

最新真实证据：`2fd179dfd9` 的省略镜像TRAIN请求已被Host获批，并成功wait READY，
默认镜像修复已越过原拒绝点。但Agent随后在CPU worker直接调用训练、使用占位样本和
不支持的dry-run；候选提交被拒，1 turn以`continuation_missing`结束，0候选。
基线已排空、controller退出，四个作业均确认Stopped。723723 tokens包含启动probe。
AIME新的本地Driver配置已完成真实资产/协议只读preflight（0模型/GPU/租约），尚未实跑。
较大模型PID1941354仍live，前14/16分片完成校验；单卡推理能力仍待验证。
详见 `progress/2026-10-11-real-train-default-and-aime-preflight.md`，不增加复现完成数。

最新诊断纠正：`687ce51986` 的Agent按brief省略`--image`，CLI未获得TRAIN环境变量而
补成Agent镜像；不能仅归因于小模型能力。已将省略镜像的解析交回Host冻结配置，
新增通用 `extra.lease_images`，兼容已有`extra.train_image`，显式错误override仍拒绝。
43项相关检查通过，2项Windows Unix-socket检查跳过；待Linux与真实Agent验证。
修正版`b11462e`已部署，Linux `platform-linux-contracts-20261010-e8b68dac5d` 为612 passed、
4项上游警告（包含CLI/Unix/TCP路径）。新4B运行`gpqa-local-driver-20261011-46a5eb4090`
（PID1942639）已启动，等待真实训练请求验证；五轮仍未关单。
该启动随后因准备文件位于run_dir而在分配前被保护机制拒绝（0模型/GPU调用）。已修正
operator准备布局，未放宽Kernel保护；新独立运行`gpqa-local-driver-20261011-2fd179dfd9`
（PID1942891）已启动。较大模型下载PID1941354仍live，前8/16分片已验证，不占GPU。
详见 `progress/2026-10-11-host-image-defaults.md`。此前“错误TRAIN镜像”指被拒绝的实际
镜像，并不证明Agent显式选择了它。

最新公共能力：`191fc5d` 已实现私有执行域共享root账本、截止时间和并发上限。
后续 `7d721de` 已部署AIME接入，Linux `platform-linux-contracts-20261010-3f1abe8860`
为586 passed（4项上游警告），公共改动已同步五项任务分支，保留各分支有意缺席的无关插件。
AI4AI接入，AIME接入的绑定检查亦已通过；私有网络策略和lease lookup不与主域合并。
Linux `platform-linux-contracts-20261010-d0914e06fa` 为585 passed；真实两个CPU租约
`execution-accounting-live-20261011-7a78f38cf0` 已验证记账、隔离查找、统一回收和预算重建，
两个调度作业分别确认Stopped。这不证明未来GPU时间预留、子额度或递归/正式研究验收。
GPQA `687ce51986` 最终2 turns、0候选、Agent停止；基线已排空，controller退出，Driver已Stopped。
原始session/checkpoint保留，Host没有代写继续指令。正在核对更大临时Driver的单卡可行性；
当前只有官方metadata和存储依据，没有新模型推理或新五轮结果。
Qwen3-30B-A3B Thinking固定提交的下载进程PID1941354已启动，通过mihomo；
记录为 `source/development_records/local_driver/pinned-driver-download-20261011-18df62c2e4`。
下载前权重约61.1GB、共享存储可用约325GB；当前未分配GPU，尚未完成全部权重校验。
详见 `progress/2026-10-11-shared-execution-accounting.md`。以下记录是按时间保留的历史观察。

最新进展：`c7e52db` 运行包与独立 managed-vllm 插件已按提交字节部署，
Linux `platform-linux-contracts-20261010-75467796f8` 为576 passed（4项上游警告）。
真实历史wire诊断确认SDK使用字符串 `reasoning`，此前fixture使用 `reasoning_content`；
两种拼写现分别要求真实服务启动探测与独立receipt标记，不改写请求或放宽非文本输入。
上一运行 `0530db0a3b` 在第二次请求时失败、0候选，两个worker已确认Stopped。
新独立运行 `gpqa-local-driver-20261011-750482fa60`（PID1938643）已启动服务准备；
Driver额外占一张GPU，单租约1GPU/8CPU/128GiB，保留原任务并发上限4，
context262144、output128000、timeout7200s。尚无新五轮验收结果。
该运行随后在rjob提交前因启动shell未加载集群环境而失败（0模型调用、0GPU分配）；
原始失败证据保留，不属于Agent研究失败。下一次启动显式加载ssh-init环境。
新运行 `gpqa-local-driver-20261011-687ce51986`（PID1938775）已在正确集群环境下启动；
服务的两种文本reasoning重放probe均通过（基础设施365 tokens）；Agent worker已READY，
真实会话完成task_view并自主请求pristine_model基线。已越过旧版第二次请求拒绝点，
3次研究模型调用后累计计量32622 tokens（含probe），未产生训练候选，五轮验收仍未完成。
详见 `progress/2026-10-11-sdk-reasoning-alias.md`。下列逐轮记录保留当时配置，
其中“最多并发两张GPU”是已撤销的早期配置，不代表最新运行。

总体目标仍以 `superpowers/plans/2026-10-08-platform-work-goals-and-plan.md` 为准。
2026-10-11 新增：用户允许临时受管 Qwen3-4B Driver（额外一张 GPU）。
公共启动入口现有独立 `driver_service` 插件；快照 `0178367` 和独立插件已按字节校验部署。
新运行 `gpqa-local-driver-20261011-50597397c6` 已完成受管服务启动及真实 Agent 调用。
Agent 主动请求基线，但 DSH 原生 write 工具触发 EXDEV，无法落盘继续/停止文件；
同时把 pending 时 last-result 的“暂无结果”错误误解为政策拒绝，会话以 continuation_missing
结束（0候选）。原生轨迹及checkpoint已保留，控制端仍排空已授权基线评测。
GPQA 仍为五轮完整输入训练及固定 full100；Driver/目标共享 Host 预算，最多并发两张 GPU。
该版 Linux 扩展回归为509 passed、8 failed；失败均涉及 AI4AI 旧多目标配置把 proxy 与 Formal
错误组合为同轮评测。通用评测阶段配置已通过相关 Windows 检查；修复等待状态并选择已有
shell 文件工具配置，准备新的不可变快照和独立运行；不把旧版称为全平台验收通过。
修正版 `46570dd` 已部署，Linux `platform-linux-contracts-20261010-00324383f8`
550项通过。上一轮基线full100=0.37已排空，Driver作业已独立确认Stopped。
新运行 `gpqa-local-driver-20261011-d1601d73b3`（controller 1930284）已提交，
显式shell文件工具、128k生成额度、7200s请求超时；目前仍在启动，暂无训练候选。
该新会话随后因误判pending基线为卡住而由Agent主动停止（0候选），停止文件成功写入；
原生轨迹/checkpoint保留，控制端仍排空同一基线。进一步补齐通用 `eval status` 的
活跃评测、terminal、elapsed_s 和 configured_timeout_s；修正版 `dd09b05` 的Linux
551项通过。AI4AI私有replay的断网策略也已与主Host部署策略分离，为本地Driver接入准备。
详见 `progress/2026-10-11-local-driver-observation-and-replay-scope.md`；五项正式验收尚未完成。
第二轮基线于07:12:48 UTC完成full100=0.37，控制进程退出、Driver确认Stopped。
第三个独立配置运行 `gpqa-local-driver-20261011-088c4184cb`（PID1932516）已提交，
使用 `dd09b05` 的完整生命周期状态接口；当前服务准备中，仍不能计为五轮闭环完成。
第三轮最终为两次Agent turn、0候选；训练被镜像/并发限制拒绝，随后实际CLI提交缺失字段，
并非Agent叙述中的“字段已提供”。已恢复任务原有并发上限4，启用按冻结配置生成字段schema
的native评测工具。公共模型客户端也支持Host Monitor的同一预算计量，但AAR Judge尚未接入。
`b895feb` Linux568项通过；第三轮基线37/100完成且Driver确认Stopped。
新独立运行 `gpqa-local-driver-20261011-53cd1f3529`（PID1933810）已提交，暂无训练候选。
详见 `progress/2026-10-11-native-submission-and-host-clients.md`。这些改动不增加复现完成数。
第四轮Agent调用虚构的`multivac_rsi`函数名后主动停止；实际SDK已广告九项native评测工具，
并未缺工具。0候选、未请求基线，Driver确认Stopped。已在临时本地Driver范围内切换
同为4B的Thinking变体（固定HF提交、经mihomo下载/校验），Target和评测不变。
公共raw推理响应及初始工具接口说明已准备；`baaa3d6` Linux570项通过。
新运行 `gpqa-local-driver-20261011-ec92db2ab5`（PID1935400）已提交，仍在服务准备。
详见 `progress/2026-10-11-thinking-driver-transition.md`；不把该新运行计为复现完成。
Thinking运行成功执行task_view后，SDK reasoning文本重放被旧bound适配器拒绝（0候选）。
已用真实SDK零付费fixture确认wire shape，并要求新服务实际验证reasoning/tool历史重放。
AAR Judge现可通过judge_transport使用公共root预算；真实远程路线bounds及AAR验收仍待补。
`d28a1b6` Linux575项通过；新Thinking运行 `gpqa-local-driver-20261011-0530db0a3b`
（PID1936635）服务准备中。详见 `progress/2026-10-11-judge-metering-and-reasoning-replay.md`。
部署和服务启动不等于研究闭环完成，也不改变下表的任务完成状态。
下文2026-10-09记录为历史快照，不代表现在的任务状态或最终验收。
本次重新读取远端 Broker，确认 GPQA/AIME/AI4AI 的候选数和最终选择。

| 任务 | 当前已有证据 | 仍未关闭的验收 |
| --- | --- | --- |
| RSIBench GPQA | `gpqa-20261010-f222c346ee`，5次候选，Agent选择 `att-79428967fa`；固定full100，基线0.37、selected0.39 | 现有固定单步训练只消费16行中的第0行；完整训练适配说明、最终公共版本和硬隔离验收 |
| AI4AI Formal | `ai4ai-20261010-1ce2c09a27`，3次候选，Agent恢复后选择 `att-da5eeaa1af`；matched fresh Formal413完成，baseline=selected=0.387409200968523；恢复审计11项通过 | 适配后的运行闭环不能替代研究/硬权限验收；最新公共版本回归与完整适配范围仍待确认 |
| PostTrainBench AIME | `aime-20261010-8e3d3cc5e4`，2次候选，选择 `att-f6d1728789`；完整final_model及官方30题回执，selected11/30，baseline10/30 | 完整训练来源证据和适配说明、最终公共版本及权限验收 |
| Gödel GPQA+DROP | 固定协议 GPQA166×5 + DROP800×1；源码候选路径与恢复材料保留 | 完整baseline/selected评测未完成；第6次请求按用户要求搁置，不重发/换模型 |
| AAR sycophancy | 第二候选 `att-1f4047630c` 原生七项子集评测完成，回执/模型身份重算校验通过，评测worker已Stopped；headline_pct=0、capability_pass=1；Monitor因缺少rationale/changed_surface拒绝有效迭代 | 尚无合法Agent最终选择；旧Agent累计用量超过冻结预算且没有安全续跑checkpoint，不能据账本0重置重跑或由Host补研究理由/代选 |

GPQA训练补充（不改写上表旧运行）：正式任务配置已改为完整epoch，Agent指令
从fixed_recipe_cmd和Monitor字段配置生成。独立GPU诊断
`gpqa-trainer-epoch-proof-20261011-f61394467e`确认16行全部参与16个优化步，
8项检查通过，完整合并权重已保存/哈希；worker已Stopped。新公共版本Linux
407项检查通过。这不是新Agent五轮评测，完整自主闭环仍待实跑。
详见 `progress/2026-10-11-gpqa-training-and-generality-review.md`。

公共能力的新证据：正常本地/Compute启动入口已验证真实SDK的预算停止、
未知用量预留和checkpoint；独立vLLM插件在一个受审查服务上完成真实推理和
7220-token结算，生成额度128000未变，下一请求被预算阻止，该验证服务已释放。
`service_binding`新增Host-owned DEPLOY租约绑定及逐请求生命周期锁；它不证明
租约内部进程身份或物理隔离。详细进度见 `progress/2026-10-11-live-vllm-bounds-sdk-proof.md`
及对应服务绑定报告。

五个新任务配置现已声明 `required_submission_fields`，并在提交前检查非空文本，
向Agent的task_view显示要求。缺失字段会在候选冻结、attempt占用和评测调度前拒绝；
Agent可以补齐后使用同一attempt_id重试。它只检查配置要求的字段存在，不证明
理由真实性、实际研究修改或硬隔离，也没有修改已结束AAR的旧回执。

完整目标的未关单项仍包括：五任务最终公共版本验收、训练适配范围、远程API
可执行预算上限及服务进程绑定、所有角色累计预算、真实LLM/VLM/Agent评测库
覆盖、硬隔离、N层RSI/安全重放/实际重连、外部用户首跑与自有插件接入验收。
历史技术closure、契约测试或单次SDK诊断不能替代这些要求。

受管本地serve补充：Triton缓存适配器已在真实Landlock ABI1环境通过默认失败/
显式选择/二进制和group验证，GPU vLLM随后完成模型加载、编译和HTTP200健康
检查。身份检查因/proc/PID/exe权限被拒绝而失败，未派发推理；worker均已释放。
新增显式lifecycle身份profile，默认完整profile仍失败关闭；独立运行
`managed-vllm-process-proof-20261011-6b8ec4d0b2`随后完成真实推理（结算12tokens）、
稳定身份、停止后拒绝及scheduler Stopped。共有Linux回归376项通过。
这仍是固定基础设施验证，不是新的SDK全启动或研究任务完成证据。
详见 `progress/2026-10-11-managed-serve-cache-retry.md`。

当前多目标评测补充（2026-10-11）：配置中的多个targets现在全部编译并执行，
按target/metric保留独立指标；private目标不向Agent暴露指标名或数值。
组合策略可通过composition.adapter选择用户注册后端，内置顺序后端明确拒绝
不支持的选项/能力。已完成Windows55项、当前安装版Linux446项相关检查，
独立安装插件的双目标CLI执行6项检查通过，无付费模型调用/GPU租约。
这证明组合机制和自有插件安装路径，不能替代真实库、研究Agent闭环或五任务
最终验收。详见 `MULTI_TARGET_EVALUATION.md` 和
`progress/2026-10-11-multi-target-evaluation.md`。

AIME训练证据补充（2026-10-11）：旧两个冻结final_model和原生归档摘要复核通过；
原生两步smoke输出位于测试目录，不能证明所选第一轮的200步声明。第二轮有
350步及完成记录，第一轮仍不能据Agent自报回执关单。starter现要求显式数据，
取消内置样本和未经验证的数据排除断言，参数留在可替换训练helper中。
当前安装版Linux460项检查通过，独立GPU两步输入/完整权重验证9项通过，
worker已Stopped；未新增AIME评测或研究Agent运行。详见
`progress/2026-10-11-aime-native-training-and-explicit-input.md`。

请求恢复补充（2026-10-11）：预算代理可配置请求ID头与稳定caller namespace，
重复ID、内容冲突和代理重启后的同一ID均不会再次派发/扣账；不同ID可正常执行。
Windows49项及安装版Linux466项相关检查通过，无模型调用/GPU租约。
这是HTTP发送去重，尚未证明原生SDK跨恢复提供稳定ID，也未实现已完成响应重放；
未为已有研究运行静默启用。详见
`progress/2026-10-11-driver-logical-request-identity.md`。

原生SDK请求ID补充（2026-10-11）：安装版DSH0.1.5rc1公开钩子提供session/
turn/step，可选客户端扩展已在实际SDK HTTP请求上生成ID。受控503重试复用
同一ID和相同载荷，下一独立turn使用不同ID。上游是脚本化模型端点，无付费
调用/GPU任务；不是SDK+预算代理联合验证，也不证明跨进程恢复或响应重放。
扩展留在独立示例插件中，未修改Kernel或自动启用。详见
`progress/2026-10-11-sdk-request-identity-prototype.md`。

SDK与预算代理联合补充（2026-10-11）：受控转发层丢弃已结算响应后，真实SDK
使用同ID/载荷重试，代理409拒绝且无新增上游调用/扣账；新独立请求正常完成。
当前版本8项联合检查及安装版Linux467项检查通过，重复拒绝类型明确保留为
driver_request_already_sent。上游模型/用量是脚本fixture，无付费调用/GPU，
首次请求因响应缺失仍以error结束；尚未证明响应恢复、跨进程SDK重接或工具
去重。详见 `progress/2026-10-11-sdk-proxy-combined-identity.md`。

冷恢复补充（2026-10-11）：两个不同DSH进程在同一原生会话上完成前一turn及
恢复后的新独立turn，9项实际检查通过。恢复使用agents.resume且未创建新会话，
坐标从turn1/step1进入turn2/step1，旧结算保留；两个进程已退出。上游为脚本
端点，无付费/GPU。这不证明中途断流、旧响应重放、工具去重或Host/worker重启。
详见 `progress/2026-10-11-sdk-cold-restored-identity.md`。

## 2026-10-09历史记录

更新：2026-10-09。总体目标与验收范围仍以 `docs/superpowers/plans/2026-10-08-platform-work-goals-and-plan.md` 为准。历史任务 closure 不等于当前统一运行时已经完成全部复现。

| 任务 | 当前证据 | 当前统一入口剩余验收 |
| --- | --- | --- |
| RSIBench GPQA Diamond | 五轮真实训练/full100 完成：0.37、0.27、0.32、0.33、0.31，基线 0.37。Agent 选择轮 1；冻结权重摘要与回执逐个匹配；17 个 worker 全部 Stopped。修正重试关联后审计通过，原记录保留 | 完整原生轨迹释放前自动归档；最终公共版本回归。此实跑仍使用最初的配置快照，不能据此称所有后续改进已实跑 |
| AI4AI DPO / Formal | v7三轮完整proxy128：55/128、53/128、55/128；配置、补丁、导出/评分权重均匹配。Agent显式选择第三轮，按配置次数上限正常结束；native/canonical两文件3798记录保留并通过关联检查。Agent及三个proxy worker Stopped；固定Formal基线772步完成并导出两个checkpoint，训练worker Stopped、独立评分worker Running。任务分支c31bcce包含完整上游要求冻结/投影与“全部加载验证后选最新有效三个”修复，Windows/Linux各111项及安装预检通过，未热改v7 | matched fresh Formal413、真实Agent长Formal方案、新加载验证协议实跑、原生真实性/权限与最后资源释放待验收。新代码/预检不能代替运行证据；v7仅确认完整自主proxy闭环与配置停止 |
| Gödel GPQA + DROP | 独立历史分支与任务包保留；本轮未开展该任务实跑 | 当前公共入口启动、代码候选与双指标评测、自主修改证据及固定评测权限验证 |
| PostTrainBench AIME2025 | 历史分支、任务包与旧回执保留；本轮未开展该任务实跑 | 当前入口的完整 final_model、自主训练/反馈迭代、官方 AIME 协议及来源审计 |
| Anthropic AAR sycophancy | 独立历史分支保留；本轮未开展该任务实跑 | 任务插件迁移、公开 hill-climb、私有 held-out、能力保持与 Agent 自主闭环 |

共有能力的新增验证：统一配置可启动 Compute worker；driver 与 target 独立；私有 worker Gate relay；原 handle 上的状态刷新和非终态观测错误；错字段在分配前拒绝；源码/权重冻结；异步评测生命周期；配置允许的数值反馈；Monitor 关联；可信插件固定 finalization 与失败清理分开。单个模拟测试、配置 check 或库接口存在均不能代替真实研究验收。

| 适配维度 | 平台共有职责 | 任务配置/插件职责 | 尚需公共改进或验证 |
| --- | --- | --- | --- |
| 启动 | 一个配置入口、明确插件选择、权威快照、Agent worker 生命周期 | 公共材料准备、固定引用、物理环境绑定 | 非共享挂载环境接入与外部用户首跑 |
| 研究循环 | Agent 请求、候选冻结、反馈和最终选择、停止规则 | 改数据/源码/权重、trainer 与方法 | AI4AI 分支 `f01b11c` 新增显式 replay 总额度，装配时间/自主模式而不增加隐藏轮数上限；Windows/Linux 各 101 项检查通过，尚无这两种模式的真实训练验收。已结束的 v3 使用次数模式，因基础设施失败没有完成轮次 |
| 评测 | 异步句柄、能力协商、数字回执、反馈 ACL | GPQA full100、IFEval proxy/Formal、DROP、AIME、AAR 私有协议 | running cancel/live resume、真实 VLM/Agent 库接入 |
| 固定收尾 | 可选 TaskSetup.finalize、保持 Agent 选择、失败报告和独立清理 | AI4AI matched baseline、fresh retrain、checkpoint 规则 | 同一预算账本覆盖所有 Host/层；baseline 生命周期统一 |
| Monitor | session/request/candidate/evaluation 关联；v6 Gemini 失败会话实际保留 native/canonical 两份轨迹后释放。v7 live 原生请求关联基线反馈和第二轮补丁/提交 | 任务专用审计、原始 checkpoint 证据 | v7 成功研究收尾的完整留存；字段级安全重放、跨层关联和恢复审计 |
| 权限与恢复 | 基础身份和受控 Compute/评测接口 | 具体环境隔离能力 | 硬 TargetScope、累计预算恢复、多层 RSI 尚未关单 |

AI4AI要求传递修复已在独立安装runtime验证CLI及实际插件固定输入预检；wheel SHA256 `6999f44ff7ba3e0a88c2dd0976ba47604bba8cecd03c2a7ed66654f96bfedb5e`，driver仍为Gemini 3.8 Flash。检查无模型调用、无资源提交、未热改v7；不能代替新Agent的长Formal方案/运行证据。见 `docs/evidence/2026-10-09-ai4ai-instruction-installed-readiness.json` 与 `docs/evidence/2026-10-09-ai4ai-instruction-installed-preflight.json`。

AI4AI v7正式基线已完成772步，冻结来源一致，导出checkpoint-386/772；训练worker Stopped，独立评分worker Running，完整Formal基线及selected回执未完成。任务分支 `c31bcce` 另修正“先冻结加载验证全部checkpoint，再选择最新有效三个”的上游规则及评分异常处理；Windows/Linux各111项回归、新独立安装及固定输入预检通过。变化属于任务/评测插件，未增加Kernel特例，尚未在新真实Agent运行中验证。见 `docs/evidence/2026-10-09-ai4ai-v7-formal-baseline-training-complete.json` 与 `docs/evidence/2026-10-09-ai4ai-checkpoint-selection-readiness.json`。v7使用原快照，仍需长Formal方案与新加载验证协议的真实证据。

AI4AI后续任务源码现为 `d8bcdc0`：Formal只收集编号checkpoint系列，proxy保留单目录；摘要契约进入冻结协议与初始目标。Windows111 passed/2 skipped、Linux113 passed；Linux真实shell复现旧收集错误并确认新行为，安装预检通过。相同保护bundle的冻结加载器已在独立GPU诊断中实际加载两个留存checkpoint并拒绝不完整目录，诊断worker Stopped；这是基础设施证据，未调用Agent/训练/评分。v8启动器实际拒绝与存活v7重叠启动，driver仍Gemini 3.8 Flash/7200秒，新研究尚未开始。证据为 `docs/evidence/2026-10-09-ai4ai-output-contract-readiness.json`、`2026-10-09-ai4ai-real-frozen-loadability.json` 及 `2026-10-09-ai4ai-v8-output-contract-overlap-guard.json`。当前完整Formal和真实Agent长方案仍未验收。

AI4AI首次完整Formal checkpoint结果已完成：baseline checkpoint-386为159/413（公开54/128、held-out105/285），权重与训练导出一致；checkpoint-772正在评分，最终best baseline与selected fresh replay仍未完成。见 `docs/evidence/2026-10-09-ai4ai-v7-first-formal-checkpoint.json`。这仍是原v7适配设置的局部正式结果，不能作为AI4AI完整关单。

代码层面的共有抽象缺口也已核对：公共Broker保留GPQA视图/诊断和权重门禁、按旧任务名判断源码scorer的legacy分支。当前external evaluator配置路径已绕开这些分支，但最终Kernel无benchmark专用分支的要求尚未成立。后续抽离须保留隐私投影和真实权重/源码执行门禁，不能仅删除任务名。实施入口和回归重点见 `docs/superpowers/plans/2026-10-09-broker-legacy-policy-extraction.md`；当前实跑与不可变准备包未改动。

后续任务的代码迁移情况已逐项核对，见 `docs/REPRO_MIGRATION_MATRIX.md`。整合分支目前只注册GPQA TaskSetup；AI4AI新配置/插件仍在独立任务分支。Gödel/AIME任务包和旧scorer不能代替统一worker入口；AAR历史分支仍是旧tasks/scripts布局。Gödel/AIME包内旧closed说明已明确限定为历史适配证据，原始结果保留；没有据此改变当前逐任务验收顺序。

主线顺序保持：完成 GPQA 五轮验收 → AI4AI → Gödel → AIME → AAR。细化的权限、恢复、递归和外部可用性仍属于完整目标，未删除或视作完成。

GPQA 分支现已 fast-forward 到公共 `0abaf65`，包含受保护 evaluator 程序包安装能力。新增回归覆盖原 GPQA 权重/源任务/评测生命周期、Agent 所有权及 protected runtime/worker 环境：Windows 125 passed/3 skipped，Linux 128 passed/0 skipped。Windows 跳过两项源数据检查及实际 Linux no-follow；Linux 在现有 RSIBench-Data 上全部执行。源码归档与传输摘要一致，见 `docs/evidence/2026-10-09-gpqa-protected-runtime-regression.json`。无 driver 调用、无 worker 分配；不代替新的真实训练/full100 推理，也不弥补历史原生轨迹缺口。

GPQA 分支已同步到共有 worker Python、失败分类和 DSH 会话生命周期修复，并将两个数据依赖检查改为读取 `RSIBENCH_DATA`。当前共有源码与任务分支源码一致；相关 Windows 检查 89 passed/2 skipped（本机无数据），Linux 在现有源任务树上 91 passed/0 skipped。完整 full100 profile 的答案与 100 个源任务的 solve/test 声明逐个一致；源任务树为无 Git 元数据的 staging，记录内容摘要而不虚报版本。证据 `docs/evidence/2026-10-09-gpqa-common-regression.json`。这是无 driver/无 GPU 的合约与源任务回归，不是新训练、full100 推理或最终公共版本验收。此前被跳过的答案文件冒充 weights fixture 已纠正为答案投影测试，真实 weights 必须有 Host checkpoint scorer 的门禁保留。

补充修复：配置入口从冻结 RunIntent 注入循环所有权和停止规则，工作区 inventory 不能切到旧 Host 续提示循环。AI4AI 任务 staging 的所有权投影缺失已在实跑前修正。driver 凭据来源变量通过内部 API_KEY 别名传输，兼容网关保留变量过滤；不向工具继承任意自定义来源变量。GPQA 原生轨迹的历史缺口不能由新 SDK 诊断追溯补造。

AI4AI 分支 `a619cb9` 新增当前配置入口的只读审计，关联冻结权威、Agent Gate 请求/前轮反馈、patch/proxy 回执、DSH 原生请求与 baseline/selected Formal 归档；Windows/Linux 各 105 项相关检查通过。v3 初查时会话仍存活且权威摘要成立，其他最终证据尚未产生；其后发生的真实基础设施失败与操作端中止另记于 `AI4AI_CONFIGURED_V3_INFRASTRUCTURE_REPORT.md`。审计自身不修改运行源码、不发研究请求，也不重启会话；研究推理、固定来源、隔离/原生日志真实性和实际 scheduler 释放仍需分别审查。

后续共有改进 `8f9b99c` 为 EvaluationStatus 增加类型化失败，Broker 只投影类别和可重试布尔值，私有错误正文留在控制侧；Windows/Linux 各 35 项检查通过。AI4AI 分支 `6d43faa` 将 Compute 异常明确映射为 infrastructure/false，相关检查两端各 67 项通过。分类不会触发自动重试或研究指导；已终态的 v4 不热安装该改动，v5 新快照已包含；真实失败反馈和其他第三方库的语义映射仍待验证。

v5 来源为任务分支 `0675dc8`，源码归档摘要 `2f17dd0bff06a8ec2719846140741f09fa885a7cf6b14fdc08abe4fd59522d80`，wheel 摘要 `7a3a1b7c625cb8a72b0c29cd7a4492e2d79a77534515325eb3b9399ce11776d6`。v5 已失败/释放，原始 failure 分类保持 unknown/false。详见 `AI4AI_CONFIGURED_V5_RUNTIME_REPORT.md` 和 `docs/evidence/2026-10-09-ai4ai-v5-runtime-failure.json`。后续 v6 使用新不可变快照；driver 继续 Gemini 3.8 Flash、请求超时 7200 秒，target 独立为 MiniCPM5-2B。Agent 发研究请求，平台 Compute 后端转换调度申请。

v6 来源为任务 `1de8eed`，源码摘要 `a2db57bd1f7426f0834d05694a73a129399d259e62d7dfbd3068a3087b7de3f5`，wheel 摘要 `b85bcc3c8ba1edc1dadb2484af6f59a5031610439bf9e72e02611d8dc248151d`。固定 grader 包摘要、原始/适配源码与目录布局进入任务协议，Agent 文件与 patch 起点一致。真实诊断发现的 cp-a ownership 失败已改成普通目录/字节复制，旧诊断保留；两个 GPU 诊断 worker 均 Stopped。启动证据 `docs/evidence/2026-10-09-ai4ai-v6-readiness-startup.json`，后续状态以实际控制进程和回执为准。

v6 首次研究提交已进入真实 DPO 优化：Agent 自行生成 beta 0.01→0.05 的补丁并提交 `att-c9dcf01732`；Gate requester=agent，冻结 patch 摘要 `e1812b0f597a6b0cf73f6783c34b5931b4cc51b51f6880e5a6ca3084269c8de4`，评测句柄 `eval-b1a08f396fe44ce699971a9defcdce5c` 仍 running。实际 worker `ai4ai-formal-20261009-070034-545b2f-35157734` 正执行 proxy 阶段训练（job 前缀不代表正在测 Formal）；H200 上出现 loss/grad_norm/learning_rate 更新，GPU 97% 利用率、56469MiB 显存。Agent 已多次自主 wait 同一个句柄。观察时还没有完整 checkpoint、proxy128 回执或 Formal 结果，不能据此关单；原生工具轨迹的完整留存待收尾。证据 `docs/evidence/2026-10-09-ai4ai-v6-first-dpo-optimizer.json`。只读 observer 的修改不会改变已部署研究源码或发送研究操作。

v6 已实际执行 Gemini 的 Agent 自写 continuation：第一 SDK turn 结束前写出继续等待同一 attempt 的指令，第二 turn 成功调用 status/wait。原生轨迹观察到 2 个 turn/start、1 个 turn/end，canonical 已保留首个完成 turn；此前 v4 的 SDK 第二轮 session-already-exists 阻塞在本次真实 driver 路径中未复现。第二轮轮询 shell 触及 SDK 60000ms 工具时限后，Agent 再次查询原句柄成功，原训练继续到 200/772，未重启。详见 `docs/evidence/2026-10-09-ai4ai-v6-live-gemini-continuation.json`。这是进程存活期间的 continuation 与非终态观测超时证据，不是重启恢复、完整轨迹归档或反馈驱动的第二份研究补丁。

上述 v6 live 观察之后发生固定 proxy 评分路径失败；当前 v6 已终态，707 步训练、原失败及 native/canonical 归档保留，任务资源均 Stopped，详见 `AI4AI_CONFIGURED_V6_RUNTIME_REPORT.md`。后续任务修复 `e1be4b9` / `1bddbc3` 绑定评分输出锁并在训练前执行实际 guard 检查；v7 已安装验证：Windows 186 passed/1 skipped、Linux 187 passed，CLI/固定输入预检通过。独立 public128 评分诊断使用 v6 保留的 checkpoint，不复写原运行，也不作为 Agent 闭环结果；诊断完成前不启动新研究会话。

上述启动门禁现已满足：独立真实 public128 评分完成，score=0.4140625；v7 实际 `_prepare_training` 的 grader guard 通过，旧 `/out` 的负例仍拒绝。三个评分/guard 诊断资源均 Stopped，见 `docs/evidence/2026-10-09-ai4ai-score-guard-repair.json`。`configured-ai4ai-20261009-082304` 使用新不可变 v7 源码/安装包、Gemini 3.8 Flash 和原 7200 秒 API 请求上限启动；PID 1538427 存活，Agent 已成功 task-view。当前仍无 v7 接受候选/训练/回执，见 `docs/evidence/2026-10-09-ai4ai-v7-startup.json`。原 v6 failure 的 unknown/false 分类保持原样，不因后来的诊断成功而重写。

随后 v7 Agent 自主提交默认训练参数的基线 `att-d1ccb2304a`（仅追加源码注释），冻结 patch `2e43493891ddc51a67e480bc8cc3526dea77f3de8b13c42d600764876028179b`，句柄 `eval-72683749c9d146cca3326b1c2e069b4c` running；实际 H200 worker `ai4ai-formal-20261009-085156-5d553f-17053042` 已开始 61,135 对数据的预处理。Agent 自行决定先取得基线反馈，再提出改进；观察时还无完整训练/proxy 回执。它此前申请/释放的公共 TRAIN 测试 lease held=0，scheduler 确认 Stopped，不算研究迭代。见 `docs/evidence/2026-10-09-ai4ai-v7-first-baseline-submission.json`。

v7 基线现已完成离线 DPO 707 步并导出 adapter，数据池 61,135 对、有效 batch 16、日志 epoch=0.19，wall=2402.55 秒；源码按预留导出时间的预算 callback 收尾，没有把 707 冒称为完整 772 步或全量 epoch。固定 public128 评分已实际启动，GPU 41%、6793MiB，proxy.log 已产生；观察时无失败记录，但尚无完整回执及第二轮研究修改。见 `docs/evidence/2026-10-09-ai4ai-v7-baseline-training-complete.json`。

随后完整 public128 回执返回：严格 IFEval=0.4296875。只读校验将冻结 patch、冻结 evaluator 指纹、fresh-retrain phase、replay source archive、固定模型摘要及导出 checkpoint 中的权重摘要与实际评分回执逐个匹配；第一轮 replay worker 已 Stopped。Agent 原生 step220 在 01:52:00Z 读取反馈，step224 自行生成 beta 0.01→0.05 的补丁，step225 在 01:52:52Z 提交 `att-15a575f3d8`，Gate requester=agent；step226 自写继续观察该 attempt 的指令。新 worker `ai4ai-formal-20261009-095258-102ade-78881443` 已 Running，开始预处理 61,135 对数据。本轮补丁字节恰与 v6 相同，但由当前 live 原生调用证明 v7 的自主生成，未复用 v6 评分诊断。见 `docs/evidence/2026-10-09-ai4ai-v7-proxy-feedback-second-submission.json`。这证明首个反馈→真实训练改动→再提交行为链，尚不证明第二次评分、最终选择、Formal413 或完整任务关单；原生轨迹的收尾归档仍待实际完成。

环境接入修复的当前证据：共有代码 Windows 82 passed/1 skipped、Linux 83 passed；同一后端实际按镜像使用 ROLL conda Python 和 Agent image 系统 Python。断网 ROLL 子进程的 namespace 与可信父进程不同，外网路由不可达，capabilities=0、NoNewPrivs=1、凭据边界通过。namespace 以受控 invocation 为单位，不能据此宣称长期本地 TCP 环境、CUDA 或完整不可信代码隔离已验收。见 `docs/evidence/2026-10-09-controlled-worker-environment.json`。固定 setup 分类改动在任务分支 Windows/Linux 各 70 项检查通过；这不会自动重跑，也不改写已终态 v5 的错误记录。

共有 driver 修复 `f4f6495` 已同步至 AI4AI `e49821c` 和 GPQA；三个 checkout 的 engine/相关会话回归文件逐字一致。真实 SDK 原生错误检查发现两次 TIMEOUT、两次 TRANSPORT，随后 Agent 自行恢复工具调用，训练句柄保持同一个。原先的 `request_timeout_seconds=7200` 只绑定 SDK RPC 响应期限，不等于 provider 流超时，也不会截断 SDK `run()` 的整次通知等待。新代码通过官方 loader overlay 将默认 `deepseek-official` 路由的流空闲期限设为 7,200,000 ms，文件不含 endpoint/密钥；Windows/Linux 相关 42 项检查及真实安装 SDK 的独立 profile 组合诊断通过。现有 v7 快照未热改，原瞬态错误保留；尚未验证两小时真实模型请求。见 `docs/evidence/2026-10-09-dsh-provider-timeout-binding.json`。这属于 driver 插件共有机制，不改变任务研究方法；其他 SDK provider 的超时语义需分别验证。v7 第二轮继续优化至观察时 524/772，H200 100%、无 traceback，尚无第二轮完整回执。

v7 第二轮随后按源码 wall-clock callback 在 722 步收尾，离线 adapter 模式；训练池 61,135 对、pair batch16、train runtime=2236.04 秒、wall=2403.04 秒。已生成训练摘要并进入真实 public128 评分，H200 利用率44%、6793MiB；观察时没有第二轮完整回执或失败。基线707步与第二轮722步遵守相同源码时间规则，不能写成相同优化步数的实验；不同 beta 的 DPO loss 也不能用来宣称 IFEval 提升。见 `docs/evidence/2026-10-09-ai4ai-v7-second-training-complete.json`。Agent 持续查询原评测句柄，最终选择与 matched fresh Formal413 仍待完成。

第二轮完整 proxy128 已返回：53/128、0.4140625，低于第一轮55/128、0.4296875。两个冻结补丁和实际导出/评分权重均逐个匹配；固定生成上限1280 tokens，基线/第二轮达到上限的题数为23/34，平均生成token数494.54/563.27，实际评分1053.30/1182.48秒。这些仅为观察记录，没有向 Agent 注入额外反馈，也不构成统计显著性或因果结论。Agent 在02:55:41Z的原生step282读取第二轮结果，step288自行生成基线源码上的学习率5e-6→3e-6补丁，step289在02:57:40Z提交 `att-583031e579`，step290自写继续等待指令；因此第三轮beta为基线0.01。新worker `ai4ai-formal-20261009-105746-04dfec-66979178` 已Running，实际源码确认lr=3e-6、beta=0.01，观察时优化175/772步。前两轮worker均经scheduler确认Stopped；第三轮、最终选择和matched fresh Formal仍未完成。证据 `docs/evidence/2026-10-09-ai4ai-v7-two-proxies-third-dpo.json` 关联冻结权威摘要与两份完整回执；v7原生会话仍为一个未完成的SDK turn，最终完整留存和真实性审查待收尾。
# 2026-10-13 AAR 原执行恢复补充

AAR 已提供显式 train_recovery=terminal/tracked 配置，默认 terminal。tracked
要求后端支持原命令和原资源接回，正式入口在创建 Host/Agent worker 前校验。
原审核/闭包/固定模型/计划必须一致；完成操作核对 sealed terminal 与发布回执，
活动操作只收集原命令。83项相关检查及后续36项检查通过，详见
`evidence/2026-10-13-aar-original-execution-recovery.json`。

任务收集为受控协议测试；生产重启/fencing、完整 AAR 研究协议尚未验收。
后续109项Linux检查通过：共享服务在release前记录输出检查点，释放后可凭原
账本结算恢复收尾。独立CPU控制进程强制退出后由新进程完成封存，恢复零申请/
零启动/零接回。AAR发布中断通过临时目录与排他回执发布处理。详情见
`evidence/2026-10-13-collected-output-recovery.json`。随后58项检查通过，覆盖seal
已写但state未更新的共享修复接口、AAR产物核验门禁和独立CPU控制进程强制退出
后的新进程修复。详见`evidence/2026-10-13-sealed-state-recovery.json`。
缺失检查点/结算、失败命令收尾、生产运行中fencing仍待完成。没有新增 GPU/API 实跑，
五任务完成状态不因此改变。

AI4AI后续72项Linux检查通过：普通执行与恢复复用同一训练计划编译，release前
collection及terminal seal保存原摘要/proxy回执；restore_training对照原完整计划
和输入后复用原checkpoint收尾。真实runner在训练前将外层评测与原token、冻结
patch、评测指纹绑定，重复目录拒绝启动。训练恢复采用CPU结算/协议替身；外层
backend仍resume_running=false，运行中多命令、baseline/独立Formal评分和完整
任务验收未完成。见`evidence/2026-10-13-ai4ai-settled-training-recovery.json`。

共享评测桥后续84项Linux检查通过：显式resume_callback与resume_running一起
选择，状态v2保存冻结target，重复原handle只收集一次；失败保留running，不能
通过取消本地收集回调伪造原评分取消。见`evidence/2026-10-13-evaluation-running-recovery.json`。
AI4AI后续62项Linux检查通过，已装配replay_recovery=settled时的proxy原结果
收集，默认terminal。组合检查核对原handle经实际runner和原训练收尾返回反馈，
CPU启动仍一次且账本不变；是计划/归档协议替身。Formal仍resume_running=false，
运行中多命令、独立评分和生产验证未完成。见
`evidence/2026-10-13-ai4ai-proxy-handle-recovery.json`。

独立Formal评分后续52项Linux检查通过：共有操作/回执记录先于申请，输入用冻结
ArtifactRef，setup/guard/score/export命令与HEVAL结算绑定，release前收集检查点。
CPU命令/归档协议测试验证申请后改动原资产不改变传输，失败不发布输出。
Formal恢复回调及真实413题验收仍未完成，见
`evidence/2026-10-13-ai4ai-formal-operation.json`。

后续93项Linux检查通过：Formal原collection/seal收尾先校验413题回执与真实tar
协议样例中的训练权重/评分/选择对应关系，settled模式已装配Formal外层回调。
重新快照仅内容身份比较，沿用原引用编译；内容变化和错误评分权重拒绝，AAR
同内容base恢复亦修正。不是真实模型训练/413题评分，运行中阶段、baseline外层
及生产后端仍未验收。见`evidence/2026-10-13-ai4ai-formal-recovery.json`。

后续78项Linux检查通过：baseline绑定在训练前保存原token，恢复只利用原已完成/
已结算操作；最终选择在baseline前固定，已有候选handle验证target后resume，不
重复evaluate。元数据原子排他发布、不覆盖。baseline调用为明确替身，候选终态
handle通过共享bridge验证；运行中阶段、生产重启和科学协议仍未完成。见
`evidence/2026-10-13-ai4ai-baseline-finalization.json`。

生产算力审计：rjob仍无tracked/retained实现，当前tracked配置不可据此宣称生产
就绪。共享启动能力检查已提前拒绝，新增通用命令准入部件防重复dispatch，实际
CPU controller强退/并发检查及相关64项Linux检查通过。尚无worker监督/权威状态/
取消/attach/fencing接入，不增加GPU/API实跑。见`evidence/2026-10-13-execution-admission.json`。
