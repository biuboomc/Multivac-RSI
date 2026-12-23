# 研究作业恢复契约与当前进度

恢复目标是保留同一次研究操作的身份、输入、结果和累计消耗。重新执行原命令
是新的操作，必须由Agent明确请求，不能被Host当作恢复自动触发。

## 当前已实现：执行前的私有作业清单

训练和推理在注册异步任务前写入
`control/<training或inference>/<request_id>/manifest.json`。公共OperationEvidence
使用相同schema；任务和库差异保留在payload及配置中，不按benchmark名分支。

清单绑定操作类型、请求ID、语义binding、启动授权摘要、payload及输入制品。
正式装配的授权摘要涵盖规范化训练/推理配置和运行权限fingerprint。训练payload
保留请求、完整typed plan、父候选；推理保留请求和选定候选。输入列表保留
冻结请求、模型、数据/推理输入及其他固定制品引用。Agent不能提供或替换清单。

清单用独占写入和文件fsync在执行前发布；state.json和Monitor提交事件绑定
manifest_sha256。重复提交已登记任务只观察原任务；已有清单但没有登记结果
不允许覆盖后重新执行。中断写入可能留下无效清单，读取必须拒绝，不能猜测。
这不是已完成的文件系统事务或掉电恢复协议。

清单位于Host私有目录；Agent只收到摘要，payload不进入公共Monitor轨迹。
摘要用于内容及配置一致性核验，不是跨信任域签名；保护依赖Host目录边界。
训练/推理均可配置max_manifest_bytes，默认4194304；超限在写入/执行前拒绝。

新读取器必须提供预期清单摘要和当前启动授权，核对清单类型、请求身份及
所有输入制品。ArtifactStore在冷读和热读中复核摘要、类型、大小、目录范围及
链接；嵌套文件名按保留引用定位。工作区后续修改不会替换冻结输入。

## 当前已实现：终态封存与Host层恢复

终态写入不可覆盖的terminal.json，绑定原manifest摘要、完整公开结果和已接受
输出制品。state.json保存terminal_sha256，Monitor结束事件记录同一摘要。
max_terminal_bytes由训练/推理配置设置，默认8388608。写入失败不发布成功；
观察返回unresolved、evidence_unresolved，原ID不能因此触发新执行。

可信Host可显式用restore_terminal=True和原ledger打开保留目录。所有作业必须
已有封存终态；先核验全部记录，再安装恢复注册表，失败不部分恢复。原控制器
必须已停止。公共恢复检查manifest、终态/state一致性、输入/输出内容及逐租约
结算。匹配正式LEASE/INFRA_FAILURE结算，不用后续诊断覆盖回执，并复核汇总
用量。恢复不记新资源消耗，Host预算由原Ledger恢复且起始时间保持原值。

训练从原清单恢复typed plan并复核执行器、计划摘要、recipe权限和当前插件
能力；候选来源、父版本和制品保持原身份。推理复核当前授权模型来源，并通过
插件project_artifact读取原输出，与封存的预测比较，不调用run或伪造ExecResult。
Agent经原CLI读取status/wait，重复提交原ID只观察原终态。失败结果也可恢复。

Compute的终态释放返回原结算回执，重复release不丢失已测用量或再次扣费。
CPU协议检查使用新Host和ArtifactStore验证成功/失败恢复、原候选、预算连续性、
重复请求无新租约，以及异常证据/未完成状态拒绝。不是实际模型或后端验收。

## 当前已实现：配置装配的启动来源与评测交接

训练/推理配置装配通过公共startup_sources保存启动时的模型、固定资源和推理
模型目录身份；位于control/training_startup或inference_startup。恢复从原引用
加载并核验配置摘要，不重新读取live source或因原路径缺失而下载模型；别名、
Candidate ID及ArtifactRef保留。仅使用训练输出的推理配置由已恢复训练目录
解析来源，无固定模型时不创建空的固定模型目录。

公共EvaluationHandoffs在转交Broker前发布提交意图和候选引用，明确绑定
attempt ID、方法元数据及来源。确认后封存ack；它表示提交获确认，不表示
科研评测得分已经完成。训练evaluate复用该组件，删除原内存缓存与汇总文件
路径，不提供旧交接格式兼容。

恢复装配根据Broker.submission_identity核对原候选摘要、来源、kind、rationale
及changed_surface，只调用原attempt的状态观察。确认丢失但Broker已保存身份
时可保留原提交，封存恢复确认，不调用submit_artifact或评分函数。Broker没有
原身份时保持unresolved，原ID不重新发送；已经确认的交接缺失/冲突则拒绝。
该公开Python接口只供可信服务核验，不是新增Agent RPC，也不消费反馈。

Broker初始空会话也持久化状态，避免首轮评测前中断无法恢复；已有状态必须
显式resume，不让重新初始化覆盖历史。这些组件已通过配置factory/新Host/
原CLI的CPU检查，正式native入口现已接入下面的终态恢复检查。

## 正式native入口：已封存终态的研究恢复

run_from_config(config,resume=RunResume(...))沿用native checkpoint的冻结配置、
原输入、工作区和前驱身份校验。配置training/inference不再被统一拒绝；在
算力后端构造和新Agent worker申请前，preflight_terminal_research核验启动
来源、typed计划/模型权限、全部终态与制品、原预算起始记录及结算、评测交接
和Broker冻结候选。这个阶段只读取证据，不评分、训练或创建作业。

worker就绪后按原工作区重新绑定Broker，配置factory再次核验并恢复训练/
推理注册表、模型目录与交接。确认丢失但原Broker已接收的评测，只封存恢复
确认；不能确认原提交时在预检查阶段拒绝，不授权重复评分。之后才运行原
native会话续接，下一次研究决策和最终候选选择仍由Agent提出。

Broker绑定通过Host专用recovery_binding记录实际checkpoint位置与协议摘要，
支持任务插件选择自己的存储目录；没有在研究行为中写死benchmark或评分库。
原控制器终止、原配置/权限和来源完整仍是必要条件。CLI的--resume入口继承
现有native manifest语义，不增加旧实验格式转换。

实际CLI/CPU fixture检查覆盖训练→评测→中断→恢复反馈→明确最终选择，
训练产物推理恢复、确认丢失恢复、预算期限不重置和无第二次研究执行；未完成
状态、交接冲突、输入或Broker候选篡改在后端构造前拒绝。Worker和库是明确
协议替身，未做真实模型、镜像、隔离或科研任务验收。

## 尚未完成的联合恢复路径

| 证据或能力 | 当前情况 | 恢复所需工作 |
| --- | --- | --- |
| 原始输入、计划与授权 | 已接正式native启动预检查及恢复装配 | 真实环境与模型验收 |
| 已完成候选和结果 | 已与native会话、配置factory和交接联合恢复 | 扩展真实后端/协议验证 |
| 执行中的资源 | 已有可选tracked execution契约和原命令观察 | 持久化申请/资源绑定、后端attach及服务接回装配 |
| 申请确认前中断 | 尚无提交事务与远端幂等握手 | 保留不确定状态，按原身份查询，不能直接重复provision |
| 累计预算 | 有Ledger/Budget恢复机制 | 核对未结算租约和唯一charge身份，不重置或重复扣费 |
| Agent会话 | native会话已联合终态研究操作恢复 | 受管Driver重建与真实Agent验证 |

目前正式入口只支持已有封存终态的研究操作。执行中/未确认资源申请不重建
执行，缺少接回能力时拒绝。配置driver_service的受管Driver重建仍明确拒绝；
外部API或已存在local serve的Driver沿用冻结配置。CPU检查不证明真实库、
镜像、模型、物理隔离或五项复现通过。
恢复只支持新的公共运行时，不增加旧Host循环或旧实验格式兼容。

可选算力命令身份契约及证据边界见[Tracked Compute](../TRACKED_COMPUTE_EXECUTIONS.md)。
它已能按原执行ID查询，尚未实现完整的租约/训练/推理执行中恢复。
另有 Host-only 原租约 checkpoint/attach 与 Ledger 锚定的私有持久化，核对
原申请、终态账本、资源权限与原期限。申请确认丢失和无执行身份的同步命令
保留 unresolved，不重复执行。没有生产后端支持，正式运行入口仍拒绝执行中
研究操作。训练/推理服务可按显式 service_execution 配置启动和观察原命令，
但尚未把运行中操作和原租约联合接回，正式冷恢复仍不支持它们。

## 操作与原算力请求的持久绑定

训练和推理的每次操作通过同一 `OperationComputeBindings` 记录资源身份。
`control/<service>/<job-id>/compute/<lease-id>/lease.json` 绑定操作 manifest、
启动权限域、租约规格和原 resolved 摘要；tracked 命令另存
`executions/<request-id>.json`，关联该资源记录及实际/语义请求摘要。
它不保存 argv、env 或凭据，也不把租约路径暴露到 Agent 的状态输出。

记录独占写入并 fsync 后，Gateway 锚定 Ledger NOTE，之后才 provision/begin。
写入或锚定失败不能继续发命令；重复已知请求不会再次生成记录或执行。
Monitor记录请求阶段和证据摘要，不将请求事件冒充已完成的资源分配。
同一操作允许多个资源，命令 ID 在租约内唯一，没有依赖某个库或 benchmark。

公开状态携带 `compute_bindings` 摘要引用；终态恢复核对原 manifest/权限域、
完整文件和账本清单，再核对收据确实属于该操作请求的租约。
有资源收据却没有原操作绑定时拒绝恢复，不猜测或转换旧实验格式。
额外文件、缺失、篡改、错误归属、孤立写入和借用其他租约的收据均拒绝。

这些记录是后续执行中接回的输入。正式入口尚未完成运行中操作、资源 attach
与产物收集的联合装配；生产后端的身份保留、旧控制器隔离、申请/释放确认
仍待实现。CPU协议检查不能证明真实ML库、算力或五项科研任务已验收。

绑定记录提供归属证据，不是操作权限凭据。训练、推理和环境服务使用Host
签发的独立访问域，操作收据上下文再获得各自的域；通用Agent算力客户端
即使知道ID，也不能操作这些资源。已有域不能借用其他操作或原始Agent租约。
域只缩小任务既有权限，不允许申请HEVAL/JUDGE/DEPLOY等密封角色。

Host-only租约checkpoint包含公开owner描述，其权限仍需原始Ledger锚点验证。
恢复后资源继续受保护；Host显式rebind才取得新的运行时访问对象，公开描述
无法伪造它。重绑使旧对象失效，session每次命令也检查授权。
这不证明跨控制进程的Backend fencing或OS隔离；正式执行中联合恢复仍未完成。

## 原执行收集接口与接回预检查

`OperationExecutionRecovery` 从原 operation manifest 和 Ledger 索引发现资源，
不从“最近的目录/模型”猜测归属。它只读核对输入工件、完整绑定清单、未结算
资源、原租约规格/resolved摘要、服务owner、实际/语义命令摘要和保留的tracker。
不明确的申请、同步执行或缺少命令身份时拒绝；构造预检查不调用后端。

attach前再次校验；仅接回原handle、重新授予该服务访问域，不provision、不
begin。附着确认失败保持unresolved，不把部分资源附着当成功；成功后的同Host
重复调用复用原访问对象。多个命令必须明确选择唯一原request_id。

`ServiceExecutionPolicy.collect` 只observe原ID；TrainService.collect_plan与
InferService.collect收集原产物并按原租约释放。它们不准备输入、提交请求或
启动第二条命令。暂时观察失败查同一身份，真实completed结果进入产物收集；
已观察的failed/cancelled不虚构结果，清理资源后报告失败。

这些是Host侧Python接口。CPU协议检查证明新Host能接回同一服务保留的原执行，
收集SFT/DPO和推理的协议产物且不重复分配/执行；使用明确的ML库替身。
正式run_from_config仍只支持终态研究恢复。运行中注册表、Adapter输出校验、
native会话、原收据与封存终态的联合装配，以及生产Backend持久化/fencing
尚未完成；受管Driver重建与真实五任务验收也未完成。

## 运行中操作注册表接口

TrainingAction/InferenceAction可通过Host侧构造参数restore_running=true、
recovery_host与原ledger装配保留的注册表；recovery_host必须是resume后的Host。
先核对全部活动记录的状态/manifest、原模型来源、输入域、允许的recipe变化、
资源规格和原执行绑定，再attach。终态记录仍走已有封存验证路径。
queued或未确认的作业不会被当成可重发请求。

恢复线程只调用Adapter.collect与原服务collect接口；公共注册表不判断库名或
benchmark名。LlamaFactory的validate_plan/validate_authorized_recipe/validate_result
与vLLM的validate_inputs/validate_retained_resource/validate_result分别复用其正常
执行的校验。插件须实现相应收集和验证接口，不支持时在attach前拒绝。
库特有的字段和托管路径解释留在Adapter中。

原ReceiptCapture恢复compute_bindings引用，继续捕获原租约收据。结果校验通过
后，注册表封存原job_id的终态和候选；Agent能用原status/wait读结果或选择原
训练模型，同ID重复提交不启动第二次执行。校验失败不发布产物，仍清理原资源。
Monitor记录原执行接回、结果和释放，权限域保持隔离。

该接口已在同一Backend服务保留CPU进程时验证，ML库为明确协议替身。
正式run_from_config/native Worker重建已接入显式tracked模式。该模式在Backend
构造前检查研究证据，在Agent worker分配前检查tracked_executions及
retained_resources能力和对应方法，就绪后重验并接回原任务。生产Backend、
受管Driver及真实科研验收仍未完成。没有增加旧Host循环或旧格式转换。

## 后续联合恢复验收

恢复前验证已抽成共享的prepare_running_restore接口：训练验证冻结计划、模型来源、
允许的配方修改和原计算记录；推理验证候选目录、输入、原资源以及已有终态。
preflight_research(..., recover_running=True)可在构造Backend前复用这些验证，
只读取原记录，不attach、不begin、不写入账本。默认terminal检查保持原行为。
RunResume的research_recovery配置选择terminal（默认）或tracked（显式）。
选择写入恢复request及Monitor；不修改原RunAuthority或重置预算。tracked
模式经bind_configured_training/inference传递到注册表，仅调用原执行collect。
describe中的resume_running表示当前选定该模式，不代表任意Backend都支持它。
CPU测试覆盖预检查无资源调用、账本和控制记录不变，以及训练/推理原注册表
接回、结果封存、同请求去重、累计预算、Agent读取反馈与最终选择。
它不构成生产Backend或真实模型验收。

原resolved权限指纹仍需完全一致。动态Gate端点、注入环境或授权变化可使
接回被拒绝；不会忽略指纹、重发任务或把凭据写进checkpoint。联合CPU fixture
为研究资源保留稳定的原admission，未验证动态端点迁移。现有rjob Backend
未声明所需能力，因此tracked模式在申请新Agent worker前拒绝该后端。

恢复清单示例（路径需填写原运行实际保留位置，按清单所在目录解析）：

```json
{
  "schema_version": "multivac_rsi.run_resume.v2",
  "mode": "native_checkpoint_new_worker",
  "checkpoint": "agent_process/native_checkpoint/native_checkpoint.tar.gz",
  "workspace": "rsi-retained-workspace",
  "runtime_source_root": "../../source/code/rsi-platform",
  "research_recovery": "tracked"
}
```

使用`multivac-rsi-run <原启动配置> --resume <恢复清单>`。terminal模式只恢复已封存
作业；tracked模式要求原资源和原执行仍可核验并接回。两种模式都不能绕过
失败前驱、配置冻结、预算期限及原生checkpoint校验。

终态恢复后，Agent能读原结果、选择原训练模型或提交后续评测，且无新增执行。
运行中恢复观察同一远端身份；观察超时或失败保持该身份，不生成替代任务。
输入、授权、模型/结果身份不一致时拒绝恢复；未确认的操作保持不确定状态。
跨进程累计用量连续、资源最终释放，Monitor能串联恢复前后轨迹。
## Host固定执行的操作绑定

ReceiptCapture可以为可信Host ComputeClient绑定OperationEvidence，不创建或扩大
Agent service access。资源/命令observer在实际provision/begin之前，把原身份与
manifest/authority关联写入共有账本；Agent不能操作这些Host租约。
bind_operation和restore_operation必须先验证已提交manifest的请求身份、摘要、
启动权威及输入引用结构，绑定记录load时再次核验。实际输入字节仍由ArtifactStore
和执行服务校验，不能把manifest结构核验当作制品内容核验。
这项公共能力已通过实际CPU tracked命令检查。AAR/AI4AI训练操作已通过共同
OperationRecord接入：manifest和running状态在申请前写入，资源/命令绑定与
终态封存关联到Monitor。所有已记录租约必须有释放回执才能封存，未释放资源
保持running；没有自动重申请或重训。同步执行只具有资源绑定和终态记录，
tracked执行另有原命令身份。任务级原资源接回/取消仍待接入和实际验证。

OperationRecord.restore只读取原running状态和manifest，不创建新请求；通过
OperationExecutionRecovery核对原角色、Requester、资源配置、执行清单、语义摘要
和共有账本。Host请求可以接回原Host租约；Agent请求仍必须有原受保护service owner。
attach_original/capture_original返回原客户端和回执capture；cancel_original只针对
已绑定的明确命令身份，返回实际观测状态，running不能当成取消成功。实际CPU
子进程在新Host对象中保持一次分配/一次启动的检查通过。尚不是生产控制进程
崩溃、跨进程fencing或完整AAR/AI4AI任务状态机恢复验收。

## 审核动作的显式执行恢复接口

ReviewedMethodAction 可由可信装配者显式提供 resume_execution 回调。默认仍拒绝
恢复 running 动作；只有选择该回调时 describe 才声明 resume_running。恢复前核对
原方法、协议/reviewer/executor 指纹、冻结闭包、审核绑定摘要及全部审核检查，
要求原执行次数至少一次且没有输出或失败终态。恢复只调回调，不重新审核或调用
普通 executor；同一方法重复查询不会重复调度。

恢复回调观察失败时，原持久状态保持 running，查询返回 unresolved、
recovery_unresolved、retryable=false，并保存私有诊断。它不表示远端任务失败，
也不授权重新执行。审核阶段恢复和取消仍不支持。

此接口的冻结字节、重复调用、篡改拒绝及失败保留检查，与 AAR 现有训练/装配
检查合计 38 项 Linux 测试通过。后续 AAR 已通过 train_recovery 显式装配该接口，
默认 terminal；tracked 要求训练命令也为 tracked，后端支持原资源接回和原命令
查询。配置进入 executor 指纹。正式入口调用可选的任务插件 validate_backend，
在 Host/Agent worker 创建前拒绝不支持的后端，绑定服务时再次核对。

AAR 恢复按原 method_id/审核摘要匹配唯一操作，核验原配置权威、闭包、固定
base、空配方、训练计划与输入引用。已完成操作走公共 sealed terminal 验证，
再核对原发布目录和私有训练回执；不 attach 或重新发布。运行中操作走公共
OperationRecord.original_execution 校验单资源规格及明确命令身份，capture_original
接回后仅调用 Adapter.collect/TrainService.collect_plan，复用权重发布并封存原操作。
观察失败不封存、不重申请。公共模块不判断 AAR 或其他任务名。

任务收集测试采用明确的协议替身；公共 original_execution 规格拒绝与接回另有
实际 CPU 子进程检查。83 项相关 Linux 检查通过，随后加入启动前拒绝和规格核验
后 36 项相关检查通过。尚未证明生产控制进程崩溃/fencing、完整 AAR 训练/评测
恢复。后续已新增下述收集检查点，覆盖已收集输出且有原结算证据的释放后收尾；
没有输出检查点或结算证据时仍拒绝重新执行。

## 已收集输出的释放后恢复

TrainService.with_collection_observer 是可信装配者的可选回调，在输出制品收集后、
资源释放前运行，正常执行与原命令收集使用相同接口。回调不决定研究修改或续轮。
OperationRecord.record_collection 提交独立不可变 collection.json，绑定原 manifest、
原租约/命令和 ComputeEvidenceLink，以及输出制品引用和插件声明的收集结果。
它是运行中的阶段证据，不是 completed 或最终候选选择。

OperationEvidence.collection_snapshot 校验摘要、原输入、制品字节、原计算绑定与
共有账本。OperationRecord.restore_collected 只在 resumed Host 上核对全部原租约
的唯一结算，将账本保留的 role/state、GPU规格、held/queue/provisioning/usage
还原成回执，并复用完整回执核验。它不 attach、不申请、不执行、不再次计费；
缺少或冲突的结算仍拒绝收尾。插件再验证自己的输出语义后才 finish 原操作。

AAR 在训练服务回调中验证完整权重并保存 Candidate 与结果摘要；收尾核对原计划、
固定 base、单资源规格和 service-command，再复用原发布与封存。重新收集时保留
已记录 Candidate 身份。目录先复制到同目录私有 staging，校验后 rename 为
final_model；回执先写入临时文件并 fsync，再以排他 hardlink 发布。复制或回执发布
中断可以从原制品继续，不替换已有不一致输出/回执，不清理旧实验。

新检查包括独立进程 os._exit 后由新进程凭原收集/结算完成封存，原进程一次 CPU
申请/一次启动，恢复进程零申请/零启动/零接回。它验证释放后的控制进程中断窗口；
不是生产 rjob 或运行中跨进程 fencing 验收。AAR 发布和任务收尾采用协议替身，
完整训练/评测、缺失收集证据、失败命令收尾仍需继续验收。终态文件已写但 state
未更新的窗口已由后续接口和检查覆盖，见下文。

## 封存后状态发布中断

OperationEvidence.sealed_snapshot 与常规 terminal_snapshots 复用同一个终态核验器。
它核对完整 seal 摘要、manifest/输入/输出、原资源命令绑定和结算；仅允许原
running 状态的请求/manifest/binding 与原终态一致，或状态已是相同完整终态。
没有有效 seal 时仍不能把 running 当成任务已完成。

OperationRecord.restore_sealed 只读核验证据；插件先核验自己的产物和协议，
再显式调用 repair_terminal_state。修复前再次核验全部证据并确认与刚才快照一致，
只发布 seal 中的原状态，不重写 seal、不调用 backend、不改预算账本、不重新执行。
重复修复相同终态是幂等操作。状态写入使用唯一临时文件，先前中断的临时文件
不会成为权威或阻塞新写入，也不需要删除旧实验文件。

AAR 在这一路径上要求 completed、唯一原输出和原权重发布回执一致，验证失败
不会修复状态。58项Linux检查通过，包括成功/失败终态、重复修复、修复前篡改
拒绝，以及独立控制进程在seal后os._exit、新进程零申请/零启动/零接回完成修复。
这仍不是运行中rjob跨进程fencing或完整科学任务验收。

## AI4AI 原训练收尾与外层身份

AI4AI 将原生训练计划编译抽为 _training_plan，普通训练和恢复使用相同的冻结
source/patch/model/data/proxy、命令、资源、期限及 protected runtime 绑定。正常
训练通过共享 collection observer 在release前保存原Candidate、训练摘要与proxy
回执；完成操作的sealed result也保留摘要/反馈，避免恢复时重新训练或评分来重建。

Ai4aiDpoLeaseRunner.restore_training 仅恢复有原结算的collection或有效terminal seal。
它重新编译并比较原完整计划/输入/阶段，验证checkpoint制品与offline/steps摘要，
proxy回执必须满足原128题协议，Formal训练不能携带proxy反馈。核验后复用共享
restore_collected/restore_sealed完成收尾；不申请训练或评分租约、不改账本，重复
收尾复用相同checkpoint。运行中尚未结算的作业不会被当作可重新训练。

真实runner的score接口在产生训练副作用前，向外层评测目录排他写入
replay_execution.json，保存冻结patch引用/摘要、评测指纹、profile/phase、原Host
权威、protected runtime及原replay token。外层评测目录不能再次启动replay。
这为后续原handle接回提供索引；ThreadedEvaluationBackend尚未装配运行中恢复
回调，resume_running仍为false。baseline/独立Formal评分的操作绑定也仍待完成。

72项Linux检查通过。训练恢复使用实际CPU结算与明确的计划/归档协议替身，
检查collected/sealed两种窗口、proxy/Formal、重复恢复和计划/摘要/反馈篡改拒绝；
外层绑定检查确认记录先于runner调用且重复调用不执行。不是MiniCPM实训或
完整AI4AI Formal验收。

## 共享评测桥的显式运行恢复

ThreadedEvaluationBackend 可由可信插件装配 resume_callback(handle, frozen_target)，
并显式声明 resume_running=true；两者必须一起选择。默认仍只恢复完成回执，
不能取消运行中的评分。新私有状态使用 multivac_rsi.threaded_evaluation_state.v2，
包含完整冻结target与其摘要；外部生命周期API仍为v1。没有旧状态转换或缺字段
回退。运行中恢复前核验原handle、状态/目标摘要、时间与能力要求，不调用普通
factory或score。回调负责验证原资源/候选并收集，公共桥再核验原评测目标/候选的
回执身份后提交completed。

同handle重复resume只调度一次。回调观察失败、回执身份不匹配或状态提交失败，
保持原running身份；status/wait报告EvaluationObservationError，不写failed或
自动重评测。回调尚在本地队列不意味着远端评分未运行，不能通过cancel_pending
把这种原running操作标为cancelled。实际取消能力仍未提供。

84项Linux检查通过，覆盖显式选择/default拒绝、目标或旧格式拒绝、同handle
去重、恢复观察/回执失败不改变原running、排队的收集回调不能取消原运行，
并回归Broker观察边界、共享评测契约和AI4AI adapter。恢复场景是受控状态/回调
测试，尚未装配AI4AI的实际原replay收集回调，也不是生产控制进程重启验收。

后续AI4AI已通过启动配置 replay_recovery=terminal/settled 显式装配proxy回调，
默认terminal，模式进入冻结协议/评测指纹；评测指纹也包含公共bridge源码摘要。
settled只恢复外层仍running而内层原训练/评分已结算的proxy操作。runner核验
replay_execution.json摘要、原Host/runtime、profile/phase/评测指纹及冻结patch，
按原token定位原source并调用restore_training；不调用普通score或新replay。
共享adapter复用正常的回执验证和投影。无结算/缺证据时共享bridge保持原running
并报告观察不确定，不重新训练。Formal评分尚无独立原操作绑定，其backend仍
resume_running=false，不能把proxy回调当成整个Formal或baseline已恢复。

62项Linux检查通过，包含公共callback装配和重复原handle、实际runner绑定校验、
原handle→实际runner→原训练收尾的组合检查。后者使用实际CPU结算和明确的
计划/归档协议替身，命令启动总数仍1、账本字节不变；不是MiniCPM/DPO实训，
也没有验证仍在运行的多命令评分或真实rjob重启。

## 独立 Formal 评分的原操作记录

AI4AI _formal_score 已复用 OperationRecord/ReceiptCapture。申请前冻结并验证
checkpoint、source、固定model和完整Formal输入，模型/评测快照再次比对协议摘要；
manifest绑定评分资源、期限、runtime布局与原Host/runtime权威。worker只收到
这些ArtifactRef，不读取申请后可能改变的原路径。HEVAL资源和setup、guard、
formal-score、evidence-export命令的原身份进入共有账本/Monitor。

评分归档收集后、release前提交collection，保存原评分回执和输出归档引用；
release后封存完成或失败状态及回执。失败不发布输出，readiness失败也不绕过
原释放记录。评分证据和科学指标验收是两回事：receipt/413题/训练权重对应关系
仍由任务评测和provenance检查，不能把completed操作当作Formal指标已通过。

52项Linux检查通过。完整评分记录测试使用CPU结算及命令/归档协议替身，验证
manifest先于provision、成功/失败结算、各原命令绑定及申请后原资产变化不影响
实际传输字节。布局/边界测试明确隔离为命令替身，不是生产运行时的无记录入口。
Formal恢复回调、baseline固定流程接回及生产验证仍未完成。

后续restore_formal_score已与正常评分共用_formal_contract：核对原输入、评分资源/
期限/layout、Host/runtime权威及结算，接受原collection或有效seal。413题回执
检查和verify_formal_artifacts在收尾/状态修复前执行，核对原训练归档、评分归档、
权重摘要及原checkpoint选择规则。不重新评分，不申请资源，不修改预算账本。
replay_recovery=settled现在也装配Formal外层回调，按原token先恢复已结算训练，
再恢复已结算评分；缺少任一原阶段证据仍不启动替代阶段。默认terminal不变。

恢复不能用重新快照生成的随机ArtifactRef.id重建原计划。当前配置资产先比对
sha256/size/type，再沿用manifest中的原引用编译；训练checkpoint仍要求原身份。
此校验也修正了AAR固定base重新快照导致的误拒绝。没有旧格式读取或转换路径。
93项Linux检查通过，含普通native训练计划重编译、内容变化拒绝、同内容新引用
恢复、collected/sealed评分收尾和错误权重回执拒绝；原CPU命令数/账本保持不变。
评分归档/权重证明使用真实tar字节和协议样例，并非真实MiniCPM/413题实跑。
运行中多命令、baseline外层流程及生产rjob重启仍未验收。

后续baseline外层已有baseline_execution绑定，先于源码归档/训练写入原token、
Host/runtime、固定模型和Formal profile。新Host对已存在绑定不能重新运行baseline；
resumed Host核对原绑定后复用原训练和评分。terminal模式要求两个原操作都已
completed；settled允许利用原collection/seal收尾，未结算仍不启动替代阶段。
replay元数据排他原子发布，已存在内容不一致则拒绝，不覆盖原回执。

最终Formal入口在baseline前保存selection_intent，固定Agent所选attempt/patch摘要
和评测指纹。恢复时原意图必须一致；selected目录已有backend_state时验证原target
摘要并resume原handle，不再次evaluate。没有意图/handle但目录已有其它证据时
拒绝重新调用，避免把未确认调用当成未开始。78项Linux检查通过，baseline使用
明确的调用替身，候选终态handle通过实际共享bridge恢复；实际训练/评分原资源
恢复另见前述CPU记录与归档证明。未构成完整生产控制进程/运行中阶段恢复验收。

## 生产命令追踪前置能力

组合边界后续：ResearchIdentityLauncher的boundary_policy由可信backend冻结，
固定process_boundary源码与研究argv/env隔开。原规则在网络namespace/规则准备
后、清capabilities前切换身份；prepared目录与HOME归该研究uid/gid，既有文件/
网络规则没有被省略。env在降权后应用。66项管理环境检查通过、1项因Landlock
ENOSYS跳过；同一完整组合在实际0-GPU计算节点通过（ABI1），不能以管理环境
测试替代节点支持证明。native检查记录和Stopped证据见
`docs/evidence/2026-10-13-worker-combined-boundary.json`。

rjob新增worker_bootstrap_capabilities可信配置（唯一SYS_ADMIN/NET_ADMIN列表），
仅修改自身SDK Pod模板，service account token保持关闭。研究代码仍清capabilities
并启用no-new-privileges；没有Agent权限字段扩展、privileged容器或Host研究循环。
`tests/conformance/rjob_boundary_probe.py` 是独立operator CPU基础设施验证入口，
启动前冻结程序bundle与probe，48h排队，2h执行，结束停止原作业。不是生产daemon
部署或资源恢复；tracked/retained不声明。GPU库/原科学协议另行验收。

最新硬边界构件：`compute/worker_identity.py` 的 ResearchIdentityLauncher 接收
可信backend给定的绝对python路径和独立uid/gid；同控制uid或root研究uid拒绝。
特权bootstrap初始env为空，请求argv/env走stdin；setgroups/setresgid/setresuid、
清capabilities与no-new-privileges之后才exec研究命令。它不替代文件/网络规则，
backend还须准备自己拥有的可写目录权限，不能给Agent任意chown/mount能力。

worker control server用SO_PEERCRED校验连接uid等于控制server的effective uid；
不是请求自报的uid。26项CPU特权检查验证了跨uid且刻意开放socket路径后的拒绝，
以及研究进程不能恢复root或读取控制进程环境。证据见
`docs/evidence/2026-10-13-worker-identity-namespace.json`。

配置pid_namespace_unshare后使用可信unshare的mount/pid/fork/mount-proc/
kill-child=SIGKILL。不可让降权研究程序直接成为PID1：UID切换会清除父死亡信号。
固定stdlib `worker_namespace_init.py` 保持root PID1并等待降权研究子进程，其退出
由内核终止namespace全部后代。取消/超时已用真实double-fork/setsid并关闭输出
的后代验证；按outer PID/starttime和NSpid核对原后代死亡，不以EOF代替fencing。
缺权限/不支持namespace不得退回无边界执行。尚未接入rjob、目录准备或资源接回，
生产GPU/训练库条件需另行验证；以下早期限制描述按日期/阶段读取。

SSH后续：`compute/worker_control_ssh.py` 将公共控制帧通过Host-held channel的
stdin送入stdlib-only `worker_control_proxy.py`；remote argv仅包含固定relay源码、
socket路径和观察额度，不含execution argv/env正文。relay不安装包、不启动worker，
SSH超时/断连只报告观察未知。Windows控制端保留远端POSIX路径，并不要求本机
具备Unix server实现；SSH启动环境保留必要Windows OS/profile变量，不继承
API/调度密钥。21项Linux检查及实际Windows→control-host CPU强退恢复探测通过，
见`docs/evidence/2026-10-13-worker-control-ssh.json`；原命令仅派发一次，最终
worker已退出、socket关闭。尚无rjob集成或完整research隔离验收。

不可把Landlock deny_read_roots当成Unix socket connect的隔离证明；同uid研究
进程也可能查看控制进程。部署必须使用验证过的uid/namespace/挂载与进程边界
确保控制面不可达，且完整后代树终止另行验证。否则不能声明tracked/retained
生产可用，不能用私有路径名未告诉Agent来替代硬边界。

最新独立控制通道：`compute/worker_control.py` 提供显式 worker-owned 的
Unix socket server/client，支持冻结 resource/authority 下的 begin/lookup/observe/
cancel。客户端不启动服务、不自动重试 begin；断连保留原身份。准入记录不保存
env/argv，控制帧只经内存传输，错误响应不回显请求。目录要求 worker uid 所有且
无 group/other 权限，socket 为0600，既有 endpoint 拒绝覆盖；这些检查不能隔离
同 uid Agent，真实 backend 仍必须把控制面放在研究挂载之外并提供独立边界。

14项 Linux CPU 检查通过，含独立 worker 进程、controller 实际 os._exit(23)、
新 controller 观察原 running 命令及其输出、丢失 begin 确认后只一次 dispatch。
见 `docs/evidence/2026-10-13-worker-control.json`。未实现 SSH 通道、后代进程
fencing、rjob 接回或 worker 丢失后结果恢复，不开启生产 tracked/retained 标记。

**2026-11-19 设计评审结论：`retained_resources` / `attach_resource` /
`research_recovery=tracked` 的状态是「未支持（只有 conformance stub）」。** 这棵树里有 Protocol、
有哈希链日志、有 conformance 测试、有配置开关，但**没有任何生产 backend 实现它**，所以正式运行的配置
不要选 `research_recovery=tracked`。控制器丢失后的做法是**先释放再重新租**，不是把活租约接回来——
见 `docs/CONTROLLER_TAKEOVER.md`。

2026-10-13源码核对：当前rjob后端尚未声明tracked_executions/retained_resources，
也未实现begin/lookup/observe/cancel/attach接口。任务配置选tracked不能因此算生产
可执行；此前ServiceExecutionPolicy在执行时拒绝。现在共享validate_backend在
可信启动装配时校验能力与四个命令接口，AI4AI准备/AAR绑定复用它，避免先开
Agent worker再发现该缺口。没有切回sync来替代要求，也没有开启假的能力标记。

DurableExecutionAdmission是供后端/worker执行监督使用的通用准入部件：按原资源、
request_id、请求摘要与配置权威排他原子提交，再调用一次可信dispatch。同身份
确认丢失/控制进程退出后只返回原handle，不重复dispatch。不同请求/权威或损坏
记录拒绝；注册后但启动前的窗口保留未知，不冒充已启动。记录不包含argv/env
正文或凭据，目录必须由后端放在控制面私有范围。

该部件尚未接入rjob，也不提供进程状态/取消/资源接回；下一步实现独立worker端
执行监督并保持原进程/边界，然后核对scheduler资源身份和fencing。64项Linux
检查通过，含多线程只一次dispatch、实际CPU子进程在controller os._exit后不重复
启动及启动能力拒绝。旧追踪fixture错误地观察Host /tmp路径；现改为资源/job
路径，实际原命令追踪检查恢复通过。不是生产GPU或五任务科学验收。
