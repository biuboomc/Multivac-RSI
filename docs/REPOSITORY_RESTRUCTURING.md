# 平台整理：职责、迁移清单与验收顺序

> 用户最新决定：不保留旧Host研究循环，不兼容旧实验格式，也不提供legacy入口。
> 下表中的第一批迁移是历史过程；最新删除结果以本文末节为准。

本次工作只做仓库整理和本地验证，真实实验保持暂停。审计基线见
[2026-10-11仓库审计](REPOSITORY_AUDIT_20261011.md)。不删除旧实验或冻结快照。

## 设计约束

- 主Agent决定修改内容、执行请求、根据反馈继续研究和最终选择。
- Host负责配置装配、资源执行、权限、预算、固定评测和审计，不补写研究决策。
- 共性机制不识别benchmark、模型名称、镜像registry或集群地址。
- 配置选择实现与参数；领域实现由任务插件提供，物理差异由后端提供。
- 不为每个任务增加一种循环，不把复杂代码换成更复杂的万能配置语言。
- 先形成一个稳定公开执行路径，再扩大任务覆盖和递归能力。

## 模块职责与依赖方向

| 模块 | 保留的职责 | 应移出或停止新增的职责 |
|---|---|---|
| TaskSpec/RunIntent/RunConfig/TaskPackage | 任务意图、资源政策、插件选择、运行装配与冻结 | task专有流程、多个来源静默覆盖同一参数 |
| runner/agent_worker/agent_process | 同一Agent会话、工具发布、执行/恢复和停止协议 | Host写下一轮研究提示、模型名称决定任务循环 |
| ComputeBackend/PolicyGateway/AgentGate | 公共资源协议、政策准入、执行与回收 | 通用层写入PJLab镜像、把所有后端都当rjob |
| EvaluationBackend/EvalBroker | 评测生命周期、候选冻结、反馈权限和终评 | task名称分支、库专有执行细节、Host选择候选 |
| Monitor/Budget/Artifact | 审计事件、累计预算、制品身份和安全投影 | 代写理由、以字段/marker代替真实完成 |
| task_setups/score_backends | 目前的任务实现，待迁移为独立任务插件 | 访问Host/Broker私有字段、重复发明资源/预算路径 |
| drivers | 统一Driver描述、请求/计量、远端或本地实现 | 和target身份混用、任务名或模型名特例 |

依赖应是：任务配置选择插件 → 装配层注入公共服务 → Agent发起请求 →
公共服务调用后端 → 结果/反馈返回Agent。核心协议不反向导入领域任务实现。
旧评测兼容catalog暂在bundled adapter层，仍随包发行；第一批移出分支并不等于已完成独立插件拆包。

## 唯一正式路径

`multivac-rsi-run` → 配置检查/冻结 → 插件准备公共环境并绑定评测 →
Agent Runtime/Harness → Agent公共工具 → Compute/Evaluation/Monitor →
Agent读取反馈并续轮/选择 → 声明的固定final协议 → 回收资源。

`ThreeBlockKernel/InnerLoop`保留为组合/兼容API，不能另作为产品主路径。
`iteration_session`、旧Host launcher和close-loop脚本需要逐项判定后标注legacy，
退出默认产品入口。不要先搬文件后用大量导入shim掩盖依赖问题。

## 迁移清单与顺序

| 顺序 | 工作 | 状态 | 验收 |
|---|---|---|---|
| 1 | 通用技能去任务/模型/镜像/历史Session信息 | 第一批已修改 | skill只解释公共工具；任务要求来自task-view/inventory |
| 1 | 公共worker取消集群镜像fallback | 第一批已修改 | 显式worker.image或operator环境；缺失在资源申请前拒绝 |
| 1 | CLI不替换为Agent镜像；Gate按配置校验角色镜像 | 第一批已修改 | 省略由Host解析，显式错误镜像拒绝；自有后端可使用其支持的镜像标识 |
| 1 | 旧评测policy的task分支移至adapter兼容catalog | 第一批已修改 | 旧反馈/权重准入契约保持；公共resolver无task名条件 |
| 2 | 配置权威来源表与规范化 | 待做 | 同项重复声明冲突拒绝；brief由规范化任务视图生成 |
| 2 | 评测收敛 | 待做 | 新插件只用EvaluationBackend；旧ScoreBackend明确兼容期限和入口 |
| 2 | 任务插件与Host公共服务边界 | 待做 | 五任务不读写Host/Broker私有状态；公共预算一致 |
| 3 | 通用执行操作封装、租约归属/复用/回收 | 待做 | Agent选择动作；平台完成运输细节；不靠扩大并发上限修复重复申请 |
| 3 | Harness继续/停止协议收敛 | 待做 | 不以任务提示词补写协议；不由Host生成研究续轮 |
| 4 | 一个任务的最小闭环 | 实跑暂停，尚未执行 | 独立验证训练/评测 → 公共入口验证 → Agent真实两轮反馈改进 |
| 5 | 其余四任务迁移和统一验收 | 待做 | 同一runtime，仅配置/插件不同；各保留训练/执行与评分来源证据 |
| 6 | 硬修改范围、真实库覆盖、递归/恢复、外部首跑 | 后置 | 按完整目标验收；不因第一任务通过而宣布平台完成 |

## 第一批兼容变化

- `agent_cpu.AGENT_RUNNER_IMAGE`和固定digest不再导出。部署使用已有的
  `worker.image`或显式传入image；直接使用旧CPU helper时也可设置
  `RSI_AGENT_RUNNER_IMAGE`。没有自动选择PJLab镜像。
- Agent显式指定的image原样送到Host。省略image由Host的`lease_images`
  解析；已有`extra.train_image`兼容规则保留，冲突仍拒绝。
- 配置锁定角色镜像时，Agent只能使用相同引用或同一完整SHA256摘要。
  未锁定的镜像语法由所选backend处理，不在Gate里按backend类名猜测。
- 删除只服务旧registry/训练镜像假设的未使用helper，不建立另一组fallback。
- 配置迁移已跟进：四个开放原始资源的任务包补齐显式`lease_images`；
  三个既有远端示例保留显式`agent.worker.image`；AAR保持reviewed action。
  配置位置、逐任务映射和缺失的标准示例见
  [启动配置说明](../examples/run_configs/README.md)。五任务包及四份现有配置
  静态检查通过，相关61项本地测试通过，未实跑。
- 旧GPQA/AI4AI/Gödel policy绑定保留在adapter兼容catalog，未改评测数据、
  得分公式或隐藏反馈权限。新旧评测生命周期尚未合并。

## 验证边界

本地测试不申请真实GPU、不调用模型API。Windows不能覆盖Unix socket与
需要symlink权限的用例；历史wheel测试需要pip和已有wheel，不属于这次
源码重构通过的证据。

第一批源码回归：选定19个模块162 passed、23 skipped、2 deselected；
另一个GPQA任务配置/CLI公开入口契约用例1 passed。跳过主要是Windows无
Unix socket支持；主动排除的两个用例分别需要Windows symlink特权、以及
本地环境未安装的pip（该用例验证历史wheel）。不因此声称Linux验证通过。
`git diff --check`通过，通用技能中原有的任务/集群专有字符串扫描无匹配。
没有构建新镜像、部署远端、请求资源或调用模型。

每一批只报告：改了什么、去掉了哪些特例、保留了什么兼容、验证了什么、
哪些仍未完成。实验结果、任务复现、平台可用性分别验收。

## 尚在承担的历史兼容成本

| 路径 | 是否仍影响新运行 | 下一步 |
|---|---|---|
| `EvalBroker.__post_init__`无条件resolve旧policy | 是，当前现代评测也进入初始化兼容路径 | 现代EvaluationBackend直接承担候选与投影契约；旧profile明确走legacy桥，不自动识别 |
| `runner.main.select_loop_mode`缺声明回退host_orchestrated | 配置产品入口强制agent_owned，但旧直接runner调用仍可进入 | 正式默认只用Agent路径；Host循环显式隔离成legacy入口 |
| `extra.train_image`与`lease_images.train`并存 | 是，任务适配器仍读取旧字段 | 在装配边界规范化并查冲突，适配器读取同一公开角色配置 |
| TaskSetup访问Host/Broker私有字段 | 是 | 补公开状态/服务接口，再迁移插件调用，不给每个任务增加新Host入口 |
| 旧workspace/native checkpoint/snapshot恢复 | 仅显式恢复时进入，但代码仍在包内 | 保留旧证据，隔离迁移读取和当前runtime恢复；不承诺旧运行已通过新代码恢复验收 |
| 老launcher、Host close-loop脚本 | 非`multivac-rsi-run`默认入口，但仍可直接执行 | 列清调用者和保留用途，标记legacy，逐步退出发行入口 |
| 多任务分支cherry-pick公共代码 | 开发/发布负担，非Agent研究环节 | 平台只在公共分支整合，旧任务分支保留证据；不继续盲目同步旧迁移代码 |

已经删除的镜像常量和CLI替换helper没有新增兼容alias。第一批将任务policy移到
adapter目录只是明确边界，不能宣称历史兼容已清零。下一批优先收敛配置权威
来源和正式会话入口，再消除现代评测对旧policy的依赖。

## 第二批：直接删除，不建立兼容入口

- 删除`InnerLoop`、`KernelCycleImprover`、Host续轮提示实现、旧递归包装、旧
  `iteration_session`和`legacy_improve`；正式入口仅运行Agent-owned会话。
- 删除旧policy、ScoreBackend注册表、answer-session评分及历史closing格式。
  Broker必须绑定显式EvaluationBackend或现代EvaluationAdapter；保留权限过滤、
  Monitor、候选冻结及由Agent提交的最终选择。
- 删除旧workspace collector恢复、历史评测Python源码重载与具名旧Formal挂载。
  当前恢复要求原生checkpoint、完整记录的workspace绑定和相同评测器身份。
- 当前resume manifest和Broker状态为v2；旧格式直接拒绝，不自动转换。
- 取消旧进度镜像和旧CLI循环开关。进度只写`.rsi_iteration_status.json`；配置运行
  的权威进度仍经Gate读取，Agent决定续轮。
- 删除`extra.train_image`兼容读取；三个训练任务配置与适配器已同步使用
  `extra.lease_images.train`。旧字段在资源分配前拒绝。
- 删除只服务旧路径的launcher、smoke脚本及测试用例。抽象ThreeBlockKernel、
  TargetScope、Monitor、公共Compute和当前多worker递归配置仍保留。
- 从干净源码离线重建Docker构建用wheel，检查被删除模块不存在且关键源码
  与仓库一致。Dockerfile不再内置PJLab代理地址。没有构建/部署镜像或实跑。

已有实验目录、原始数据、权重和Git历史不作清理。这些文件不是平台运行兼容
功能；本次不会让旧运行通过新代码续跑。

下一步是任务插件的公共服务接口与配置装配收敛，不再投入旧格式迁移。

第二批验证：完整本地回归1374 passed、69 skipped（Windows平台能力和未安装
的Godel可选依赖），1条tar解包的上游弃用警告。随后移除最后的孤立包装代码、
修正当前说明并重建包，受影响的任务/入口/配置/发布包检查128 passed。
当前四份启动示例全部RunConfig.check通过。已新增旧resume manifest和旧Broker
状态拒绝测试，以及wheel不存在退休模块/关键源码一致性测试。不据此宣称真实
GPU或论文任务验收通过；实跑保持暂停。

## 第四批：五任务启动配置与参数检查

补入AI4AI和AAR标准RunConfig，明确历史部署来源、待核验资产和AAR judge映射
差异。五任务与ARC本地示例通过结构和TaskSetup/DriverService参数检查，不将
这些检查当作后端、资产、预算或研究验收。

新增显式`--check-plugins`：导入受信任factory并检查Python签名，不调用构造器
和Hook；普通`--check`继续不导入插件。运行启动在创建算力后端之前检查同一
参数契约，缺失/未知关键字不会先创建后端。不添加任务名分支或旧接口兼容。

完整回归首次为1377 passed、69 skipped、1 failed；唯一失败是旧测试要求算力
插件先加载。按新的提前参数检查顺序修正断言后，相关入口/算力/包契约38项通过。
源码未因这个断言调整。wheel从干净源码离线构建，diff检查通过。实跑仍暂停，
没有资源申请、模型调用或远端部署。

## 第五批：Agent最终选择与会话收尾

删除`request_final`默认选择最后候选的行为，要求明确的字符串attempt_id；CLI
同步要求`--attempt-id`。安全进度提供selected_attempt_id，读取或发布选择不
把反馈标为已读。删除旧prompt-only continuation helper和stop=None的死分支。

Broker仍限制新评测次数；到达上限但未选择时，Runner继续遵循Agent写出的
continuation，允许反馈比较和最终选择，不生成Host提示或新增评测额度。
主动停止但未选择返回selection_missing；Driver失败优先于次数达标判断。
时间/总预算截止照常停止，Runner通过Gate核验选择后才允许报告成功。

新增真实Broker+冻结产物的本地协议测试：两次评测后第三次提交被拒绝，Agent
作者的第三个会话步骤选择第一轮产物，工作区修改不影响其内容。这是脚本Harness
协议证据，不是模型自主研究或论文验收。失败/超时/缺选择路径也有检查。
当前完整本地回归1385 passed、69 skipped、1条既有tar解包弃用警告。wheel离线
重建，diff检查通过。未运行训练、模型API、集群任务或部署镜像。

## 第六批：统一评测回执边界（2026-10-12）

公共validate_evaluation_receipt核验回执类型、声明的协议指纹、冻结候选摘要、
全部声明指标、有限数值和JSON内容，返回不可变副本。同步Adapter和原生异步
Backend在Broker中使用同一验证；线程桥执行及已完成回执恢复也检查其相应契约。
原生后端声明completed不等于回执可接受。恢复的未完成候选/reference读取回执
时重新经过当前配置验证。

Broker深度冻结目标，向factory/评分器传递独立JSON副本；线程桥用执行前的
不可变目标验证回执，避免插件修改自己的副本后同时修改验证依据。同步调用
现在也具有Host生成的execution_context。命令包装器不替换显式给出的空/错误
身份，失败后清空当前receipt。没有给任务或评测库增加Kernel分支。

删除无人调用的restore_completed_code_attempt，关闭直接注入dataset_scores的
旧路径；当前候选、句柄和回执恢复保留。更新插件接入说明和wheel源码一致性检查。
新增17项边界用例，覆盖同步错误身份/类型/指标、原生候选和reference错误协议、
恢复、插件修改配置、线程桥修改验证依据、命令显式错误身份和旧回执清空。
最终完整回归1402 passed、69 skipped、1条既有tar解包弃用警告。没有实跑或部署。

未声明身份的独立后端调用只验证已知部分，不作为固定协议验收证据。当前仍需
核验五任务真实资产与环境、实际库接入、Agent实跑闭环、隔离、全量预算与多层RSI。

## 第七批：启动能力协商与配置ownership（2026-10-12）

修正配置层残留：EvaluationConfig、RunIntent只接受agent_owned，缺省值和
TaskPackage编译缺省值也统一为Agent；旧Host及混合ownership在配置加载时拒绝。
任务索引的ownership指向当前设计，旧证据分类保存在historical_evidence_ownership，
当前五项验收均明确标为pending。索引检查器按实际行数报告，不写死五项。

EvaluationBackend注册装配与Broker直接绑定共用能力协商，声明必须提供完整
生命周期方法和类型正确、不可变的capabilities。配置错误的操作名称/重复要求/
错误类型/API版本在构造插件前拒绝。async模式自动要求asynchronous，Agent的
异步请求不能绕过同步声明；直接同步scorer不能满足生命周期要求。Broker不支持
的反馈模式在绑定时拒绝。声明有效不代表实际环境能力已经得到独立验证。

移除modality的三项固定枚举，接受用户非空标签，并由后端支持集合协商；新增
simulation测试确认无需修改Kernel接入自定义领域，同时拒绝未声明支持的模态。
没有增加任务、模型、库或集群名称分支，也没有新增旧模式兼容。

新增34项能力/配置边界检查；最终完整本地回归1436 passed、69 skipped、1条既有
tar解包弃用警告。六份启动示例通过结构与插件参数检查，任务索引检查通过。
wheel从干净源码离线构建。实跑仍暂停，没有资源申请、模型请求或远端部署。

## 第八批：评测观察契约与候选库选择（2026-10-12）

统一验证后端句柄、status/wait/cancel观察与用量。无效观察保留待执行任务；
resume只能附着原句柄，终态不得回退或变更。取消按协商能力执行。组合评测
观察超时继续等待原任务，修复超时被误判为组件失败的问题；组件配置冻结并
共用回执验证，没有新增任务或库专属分支。

新增27项观察边界检查、8项可复用后端一致性检查及1项组合等待回归。参考
fixture运行受控CPU子进程，验证取消、恢复与等待不重复评分，不调用模型。
从干净源码重建wheel；完整本地回归1472 passed、69 skipped、1条既有tar
解包弃用警告。尚未验证真实库、模型或跨进程运行恢复。

新增OPEN_SOURCE_ADAPTER_CANDIDATES.md，比较训练、推理和评测候选，明确
镜像与适配器的分工、环境冲突、选择阶段及验收顺序。训练公共插件尚未实现。
接下来由用户选择首批库，然后测试适配；没有资源申请、实跑或远端部署。

## 第九批：选定lm-eval插件的配置适配（2026-10-12）

用户已选择LlamaFactory + vLLM + lm-evaluation-harness。核对官方v0.4.9.2
CLI后，在lm-eval插件内补齐samples、gen_kwargs、include_path、模板、device与
system_instruction。原生配置拒绝未知字段、非法类型和采样冲突；model_args
使用官方JSON格式并绑定提交候选，只展开生成的占位符位置，保留路径和生成
参数中的字面逗号、引号和花括号。自定义任务目录按配置摘要在评分前后核验，
显式samples要求对应实际题数，回执记录请求索引。题数不作为数据身份认证。

新增39项配置/身份边界检查及8项lm-eval原生结果格式的公共生命周期一致性
检查；后者使用受控CPU子进程，不导入lm_eval或调用模型。wheel从干净源码
重建，源码一致性检查增加lm-eval插件；完整回归1519 passed、69 skipped、
1条既有tar解包弃用警告。所有库专属变化都在插件内，没有任务专属Kernel分支。

这不是三库组合验收。当前image字段本身不启动容器，仍需配置解释器所在
执行环境；统一镜像执行装配、TrainingAdapter与推理装配待继续实现。没有
安装候选库、申请GPU、调用模型或部署；五项复现验收仍pending。

## 第十批：配置化Compute评测执行（2026-10-12）

新增公共ComputeEvaluationAdapter，显式execution配置把同步评分插件装配到
Host注入的ComputeAdapter：申请HEVAL资源、等待、传输冻结候选/资产/平台
源码、worker内装配评分器、取回回执与释放。command/lm-eval/Inspect使用同一
装配 helper，用户同步评分插件也可复用；没有任务或调度器名称分支。worker
仅得到配置和文件，不得到Host context。平台源码摘要必须由配置绑定；输入
评分前后核验，自定义资产通过名称绑定worker路径，不沿用Host解释器路径。

资源就绪观察超时/临时观察失败继续等待原租约，配置的总就绪期限耗尽才退出。
已开始的评分不自动重提。释放失败不能发布分数。线程桥可保存评分器usage()
的实际用量，包括失败评分已获得的用量，完成恢复保留原用量；未知仍为null。
当前状态明确要求measured_usage字段，不加入旧格式兼容。

新增23项配置与真实CPU端到端检查，涵盖command/lm-eval结果解析、受控原生
CLI参数路径、完成恢复不重评分、评分失败、候选/资产修改、释放失败、缺少
context、非法资源/角色/配置，以及就绪观察失败和配置期限。CLI是协议fixture，
没有实际lm_eval模型调用。wheel从干净源码重建；完整回归1542 passed、
69 skipped、1条既有tar解包弃用警告。添加CONFIGURED_COMPUTE_EVALUATION
配置/边界文档。源码一致性检查包含新执行模块。

LocalProcessBackend无隔离、忽略镜像标签；本轮不证明实际镜像或远端隔离。
未申请GPU、安装候选库、调用模型或远端部署。TrainingAdapter、推理装配、
三库真实组合和五项任务仍待验收，后续继续在公共接口与插件层实现。

## 第十一批：公共训练计划与LlamaFactory初版（2026-10-12）

新增TrainingCapabilities/TrainingAdapter/TrainingPlan及training注册装配。
不可变计划绑定ArtifactRef、recipe、命令、环境、依赖、TRAIN资源与执行器摘要；
TrainService.run_plan复用原有ComputeClient、Gateway、预算和ArtifactStore。
worker校验输入与依赖版本，绑定实际路径、执行并收集输出，候选保存来源与
计划摘要。资源等待抽为Compute公共readiness函数，训练和评测共用观察/期限
语义，不增加调度器或研究循环。env仍经过Gateway，不能绕过策略注入变量。

LlamaFactory插件核对官方CLI的模块入口和JSON文件参数，只声明SFT/DPO全参。
模型/数据/输出路径与训练开关由插件绑定，train再次核验，拒绝手工重绑计划；
检查数据注册表和完整权重文件结构，不把LoRA adapter文件作为完整模型。
源码、CLI与结果规则留在插件，Kernel无模型、任务或训练库研究分支。

新增13项真实CPU进程的协议检查，包括两种recipe请求、输入冻结、非法recipe、
执行失败释放、fixed_recipe拒绝任意计划、手工重绑拒绝、观察超时复用资源以及
部分LoRA输出拒绝。fixture元数据和文件只供测试，不代表真实LlamaFactory训练。
wheel从干净源码重建并增加新模块源码一致性检查；完整回归1555 passed、
69 skipped、1条既有tar解包弃用警告。配置/契约见CONFIGURED_TRAINING_ADAPTERS。

本版仍为同步Host装配API，尚未接入统一启动配置或Agent CLI；可修改recipe
字段范围、异步状态/恢复和完整Monitor训练回执需后续实现。没有GPU、模型、
候选库安装或远端部署；三库实际组合与五项复现验收保持pending。

## 第十二批：配置化recipe修改权限（2026-10-12）

新增公共TrainingRecipePolicy，冻结启动前base_recipe和mutable_fields。编译
请求只接受JSON pointer改动，按解码的字段路径段授权；拒绝越权字段、父对象
替换绕过叶权限、父/子冲突和非有限值，缺省无可改字段。计划绑定policy摘要、
实际改动和请求的模型/数据身份，复核插件返回的计划与能力声明。不在Kernel
枚举训练库参数名。完整Agent入口及模型/数据修改范围仍需后续装配。

强化训练计划ArtifactRef/metadata形状；LlamaFactory执行时重新核验数据注册表，
不能通过手工构造recipe绕过prepare。同步注册装配拒绝声明异步/运行恢复的
插件，避免传递未实现的能力。新增11项公共权限检查及1项数据声明绕过检查。

完整回归发现既有Driver身份拒绝测试出现Windows ConnectionAbortedError：
代理尚未读完已认证、长度有效且有上界的正文即返回400并关闭。修正为先消费
这个已验证frame再拒绝身份；不改变未授权/非法长度的早期拒绝，不转发上游。
既有身份/重试/预算检查通过，没有新增模型调用。wheel从干净源码重建，并
将driver_proxy加入源码一致性检查。最终完整回归1567 passed、69 skipped、
1条既有tar解包弃用警告。没有GPU、模型、环境安装或远端部署。

这仍是Host端公共编译与协议证据，未宣称Agent训练闭环、三库组合或五任务
已经验收。下一步继续统一启动配置、Agent操作绑定及训练生命周期。

## 第十三批：配置化Agent训练入口（2026-10-12）

统一run_config新增training装配：在Agent开始前冻结模型/固定资产、绑定recipe
权限和提交工作区。Agent通过Gate的train.describe/submit/status/wait及同名CLI
操作，异步请求由公共TrainingAction执行；Host不生成数据或下一轮研究决策。
入口与现有TaskAction并存，不替换其他任务的操作。Actor不能提交任意计划、
资源、镜像或Host模型路径；只接受工作区相对请求文件、数据路径与授权改动。

必须提供稳定request_id，同一ID只复用完全相同输入；变更数据后同ID拒绝。
观察超时保持原任务，不重提。可配置选择本运行内完成训练的base_job_id，
绑定父候选并沿用其权重，不修改Driver。源目录禁止越界/链接，冻结制品按
配置检查大小；不宣称恶意并发写入或存储配额已有操作系统级保证。

成功/失败写入Monitor和状态证据，公开失败无任意stderr；服务按计划保留
租约回执，库产物校验失败后仍返回已知用量。Host关闭时排空已授权训练后
释放资源。运行/终态恢复暂未实现，正式resume入口拒绝配置训练的恢复。
结果只返回制品引用，不向Agent目录自动发布权重或代其提交评测。

新增12项通过的本地检查及1项因Windows链接权限跳过的检查，涵盖真实CLI/
认证TCP Gate、两项请求、幂等/变更拒绝、权限和Host研究请求拒绝、失败用量、
启动前绑定、授权模型来源和观察超时。生产库与模型均未运行，fixture只是
CPU协议证据。wheel从干净源码重建，新增模块与Host/Gate/CLI进入源码一致性
检查；完整回归1579 passed、70 skipped、1条既有tar解包弃用警告。

下一步继续安全制品到评测的提交、推理/serve装配与训练恢复。没有GPU、真实
Agent/模型调用、候选库安装或远端部署；三库组合与五项协议仍待验收。

## 第十四批：归属核验后的训练产物评测提交（2026-10-12）

新增CandidateArtifactBinding可信服务端授予类型，Broker先核验源摘要/大小，
在自己的制品存储中重新冻结并复核，再进入共同的kind、预算、Monitor元数据/
反作弊、异步评分、回执验证和反馈路径。网络请求不能直接指定原始制品引用或
替换绑定路径。Monitor不伪造Agent文件系统路径，来源保存在候选provenance。
训练与评测可使用不同制品存储，不把存储局部ID当作全局可解析身份。

Agent新增train.evaluate：只选择当前运行中完成的训练job、稳定attempt_id与
自己的提交理由/修改对象。插件声明可用于评测的产物表示，异步目标不兼容时
拒绝；重复请求只观察同一attempt，身份不允许换任务或元数据。提交未确认时
不自动重提，训练和评分均不自动选择候选或发起下一轮。权重不写入Agent可
修改目录，使用私有冻结副本执行评测，Driver仍独立。

新增6项本地检查：实际CLI的两项训练、两项固定评测、反馈读取和明确最终选择；
未知任务拒绝、身份重绑拒绝、原始引用拒绝、源篡改及冻结期间变化拒绝。评分
仅为受控CPU协议fixture，不是模型指标或真实LLM Agent研究。wheel从干净源码
重建并增加candidate模块一致性检查。完整回归1585 passed、70 skipped、
1条既有tar解包弃用警告。未申请GPU、调用模型、安装库或部署远端。

真实库/模型兼容性、vLLM推理装配、训练恢复、远端隔离和五项固定协议仍待验收。
本轮不缩小平台总目标，也不把脚本式通路检查作为真实Agent自主研究验收。

## 第十五批：Target批量推理插件初版（2026-10-12）

新增InferenceAdapter/InferenceCapabilities与inference注册装配，vLLM插件负责
引擎/采样配置、版本核验、输入身份及原生输出解析。InferService复用现有
INFER角色、预算、资源执行与制品收集，补齐CPU/内存/磁盘/GPU内存、解释器和
env配置，共用资源readiness观察机制。没有Driver重绑或训练库/任务研究分支。

文本batch只接收唯一ID与prompt，模型/tokenizer取提交checkpoint；worker
前后校验模型/items与依赖，检查原始prompt顺序及完成项数。Host再核验模型/
输入/协议身份、ID、文本和已测token计数，错误结果不返回为成功。同步batch
接口拒绝异步/serving能力声明，不把batch当作长期服务或VLM支持。

新增11项CPU协议检查，使用明确的vLLM模块/metadata fixture，覆盖实际进程、
配置/输入拒绝、版本不符、模型修改、prompt顺序、非法文本与资源释放。没有
实际vLLM或模型调用。wheel从干净源码重建并扩展源码一致性检查；完整回归
1596 passed、70 skipped、1条既有tar解包弃用警告。文档见
CONFIGURED_INFERENCE_ADAPTERS.md。

现仅Host端接口，尚未接Agent推理CLI、配置化serve和恢复；实际镜像/模型兼容、
三库模型闭环及五项协议仍pending。未申请GPU、安装库或部署远端。

## 第十六批：复制时执行制品内容字节上限（2026-10-12）

检查发现训练请求/data大小限制此前在完整复制后检查，可能先写入超量临时
数据。ArtifactStore.add_path新增max_bytes，文件树共享剩余内容字节预算，
读取时检查、超量数据不写入。POSIX复用descriptor无链接遍历，其他环境使用
有链接/类型检查的便携复制。训练请求/data快照接入同一复制预算，不给库或
任务增加特殊处理。

失败清理验证临时目录仍在制品存储内，只回收本次未注册快照；只读文件/目录
不会阻止回收。上限内快照保留原有内容身份，不加入旧格式兼容。内容字节
上限不覆盖文件数、目录元数据或文件系统块配额，Windows便携路径也不宣称
与POSIX descriptor同等的恶意并发路径替换隔离。

新增11项制品边界检查和1项训练入口检查，覆盖恰好上限、跨文件累计、源增长、
写入预算、部分清理、只读清理、非法/零上限以及拒绝前不创建训练任务。wheel
从干净源码重建，源码一致性增加artifacts模块；完整回归1608 passed、
70 skipped、1条既有tar解包弃用警告。没有GPU、模型、环境安装或远端部署。

Agent推理入口、serving、恢复、真实模型/镜像与五项复现仍待继续实现和验收。

## 第十七批：配置化Agent推理请求与训练模型交接（2026-10-12）

正式运行配置增加inference，绑定插件环境、固定模型名称/摘要、可选本次训练
输出来源、输入目录和并行/字节限制。Agent经infer describe/submit/status/wait
提交请求；只选择模型名称和输入文件，不能重绑镜像、引擎、资源或Driver。
CandidateCatalog允许可信启动装配自定义来源解析器，公共机制不按库或任务
决定模型选择；已完成训练模型来源由TrainingAction核验归属与制品。

训练与推理共用workspace_inputs快照。OperationJobs提供固定ID、异步状态、
Monitor、有限观察等待及关闭排空；同一绑定重复提交只观察原执行，观察超时
不重发。插件结果必须为对象且不能覆盖公共状态/身份字段。没有Host自主续轮。

CPU协议检查覆盖实际CLI/Gate、输入与环境边界、重复请求、公共状态不可伪造、
启动绑定，以及Agent请求训练后选择完成权重进行推理的模型摘要交接。使用
明确的LlamaFactory/vLLM替身，不声称真实模型兼容或科研效果。

当前恢复明确拒绝配置训练/推理作业，尚无运行中或终态恢复；推理失败的用量
记账在Gateway，但公共失败回执投影仍待补齐。结果字节上限在插件投影后检查，
不是流式内存限制。serve、多模态、真实三库闭环、五项协议与N层RSI仍未验收。
本轮没有申请GPU、安装库、调用模型或部署远端。干净源码重建wheel，扩展包
源码契约；完整回归1625 passed、70 skipped、1条既有tar解包弃用警告。
首次回归因运行期间编辑源码触发冻结摘要校验失败，固定源码后重跑全套通过。

## 第十八批：失败推理的请求级资源证据（2026-10-12）

InferService新增隔离回执作用域，在Compute.release边界保存本次操作的实际
回执。插件命令、输出结构校验、传输或结果解析失败后，Agent仍能读取已发生
用量与释放状态；失败不返回有效预测或制品，不把异常文本公开。没有新增库名
分支、模型摘要共享回执缓存或二次扣费。

ReceiptCapture共用Compute契约：同一租约重复释放不重复累计；多租约
时长求和、峰值取最大，任一缺失测量使汇总字段未知。申请前拒绝为usage=null
和空回执；释放失败没有回执时也不声称零消耗。Gateway账本保持权威。

OperationJobs允许可信装配提供失败投影，沿用公共状态/身份不可覆盖的约束。
Agent结果和state.json保留完整回执与null。Monitor原有列表投影会截断嵌套
对象，因此资源证据改为逐条释放事件，终态记录汇总；不扩大敏感数据可见范围。

新增检查覆盖请求级回执隔离、重复释放、未知聚合、命令/校验/解析/传输失败、
申请前拒绝、私有诊断不泄漏以及失败投影不能伪造成功。CPU协议fixture不证明
真实vLLM、模型、镜像或科研任务通过。恢复、serve与五项验收保持待完成。
本轮仍未安装库、申请算力或部署远端。干净源码重建wheel并扩展包契约；
完整回归1633 passed、70 skipped、1条既有tar解包弃用警告。

下一步统一训练回执作用域，移除按plan摘要共享的失败回执查询，避免相同计划
的独立请求互相覆盖；随后实现新运行时的研究作业恢复契约。现有Agent会话/
工作区恢复不等于训练或推理作业已恢复，不能直接放开resume入口。

## 第十九批：训练与推理共用请求级回执（2026-10-12）

TrainService改为与InferService相同的隔离回执作用域，删除plan摘要到回执的
共享缓存和receipt_for_plan查询。TrainingAction从当前作用域取得成功或失败
用量，保留逐租约回执与Monitor释放事件；计划内容身份不再当作执行身份。
同一个计划可由Agent以不同请求ID执行，某次执行前失败不会继承之前的消耗。

训练终态、候选、用量与回执在同一锁内发布，避免观察者先看到完成后再补账。
未知用量保持null；Gateway仍负责累计记账，展示层不再次扣费。没有库、任务
或算力接口分支，也没有Host自主重跑与旧回执路径兼容。

新增检查复用完全相同的typed plan，依次成功、执行前拒绝、再次成功，核对
失败空回执、不同租约及先前状态不被覆盖；另核对输出校验失败的Monitor释放
事件与公开回执一致。训练、推理、制品评测交接的定向检查通过；干净源码重建
wheel，完整回归1635 passed、70 skipped、1条既有tar解包弃用警告。
本轮未安装库、申请GPU、调用模型或部署远端。

恢复审查确认：当前Compute只有保留工作区重建能力，尚无研究执行接回契约；
Agent会话恢复也不包含训练/推理作业。下一步需要持久化操作输入/权限/模型
来源与执行身份、终态制品核验、运行中执行接回能力声明和恢复后的预算去重。
暂时不能放开resume拒绝；不能通过重新执行原命令来冒充恢复。

## 第二十批：执行前作业清单与冷读制品核验（2026-10-12）

公共OperationEvidence独占发布Host私有manifest，在实际执行前绑定请求ID、
语义binding、启动配置/运行权限摘要、payload和typed输入制品。训练保留完整
计划及父候选，推理保留选定模型；状态和Monitor提交事件记录清单摘要，Agent
只见摘要。已有清单但无登记结果不允许覆盖重跑，超限在执行前拒绝；上限由
max_manifest_bytes配置。没有任务名或库名分支，没有旧实验清单兼容。

fresh-reader核验摘要、操作类型、启动授权及所有保留输入。ArtifactStore冷读
支持安全的嵌套文件名，热读/冷读均复核类型、大小、内容和无链接边界，避免
恢复时错误接受目录或链接。工作区后续修改不改变冻结请求。私有清单fsync
不等于已完成的文件系统事务或掉电恢复协议，正式resume仍拒绝研究作业。

新增检查覆盖新的读取器、工作区变化、配置/清单/输入篡改、已有未登记清单
不重发、字节限制、错误制品元数据及嵌套文件名；CLI检查核对真实保存的训练
计划和推理模型声明。定向90项通过、3项跳过；完整回归1647 passed、71 skipped、
1条既有tar解包弃用警告。wheel从干净源码重建，包契约包含新模块。
没有模型、GPU、依赖安装或远端部署。

恢复契约与剩余证据见RESEARCH_OPERATION_RECOVERY.md：下一步保存申请/
执行身份和终态证据，恢复typed计划/候选及评测handoff，再接入显式后端
attach/observe/get/release和累计预算核验。当前清单不代表作业恢复已可用。

## 第二十一批：封存终态与Host层已完成作业恢复（2026-10-12）

公共OperationEvidence增加不可覆盖的终态文件，绑定原清单、结果及typed输出
制品。state与Monitor结束事件记录terminal_sha256；max_terminal_bytes可配置，
默认8388608。证据发布失败不先显示成功，状态为unresolved、不自动重发。

Host层可显式恢复已封存的训练/推理作业。先核验所有清单、状态、输入/输出、
回执与Ledger结算，再安装注册表；任何未完成、缺失或冲突记录均拒绝。训练
恢复typed plan，核验执行器、recipe权限、能力和候选/父版本来源；推理复核
授权模型来源，通过新project_artifact插件接口解析保留输出，不调用run或构造
虚假的执行回执。原请求ID、候选和结果身份不变，重复提交只观察原终态。

Ledger核验识别正式资源结算，不让随后诊断覆盖回执，并检查汇总用量。检查
发现Gateway重复release原先丢失已测usage，现保留第一次结算的原回执；重复
释放不再次记账。没有按库或任务处理失败、恢复或研究决策。

CPU协议检查通过新Host/ArtifactStore和实际CLI验证成功/失败训练与推理恢复、
原候选、预算起始时间、重复请求无新租约，以及异常结果/制品/账本、未完成
状态拒绝。另检查发布失败为unresolved、基础设施失败的原结算可恢复。定向
恢复/异常/推理检查32项通过；完整回归1659 passed、71 skipped、1条既有tar
解包弃用警告。wheel从干净源码重建，源码契约涵盖Gateway回执修复。

正式native resume仍拒绝配置研究作业，联合启动预检查、Agent会话、模型目录、
评测handoff及Driver绑定尚未装配，不能因Host层API通过而放开。运行中作业
接回仍需后端契约；五项复现均未验收。本轮没有模型、GPU、安装或远端部署。

## 第二十二批：启动来源和评测交接的恢复装配（2026-10-12）

新增公共startup_sources，配置factory冻结模型/固定asset引用并保留推理模型
Candidate身份。Host恢复使用原输入引用和目录，不再重读live source；原模型
文件被移除仍可读取原结果，模型ID保持不变。启动绑定必须完整且配置/摘要
一致，不提供旧来源格式或路径重导入兜底。

新增公共EvaluationHandoffs，转交Broker前独占持久化意图与候选，确认后封存
ack。TrainingAction删除原内存/汇总文件缓存路径；恢复校验训练归属并根据
Broker新submission_identity接口核对来源及方法元数据，原确认丢失只观察原
attempt，不重发或再评分。未确认保持unresolved，已确认但Broker缺失/冲突
拒绝。ack确认与评分完成含义分开，最终候选选择仍由Agent请求。

检查还发现空Broker会话此前没有初始state，首轮评测前中断不能恢复。现在
首次初始化持久化空状态，已有状态要求显式resume，禁止重新初始化覆盖。
没有任务名分支、Host自主研究重跑或旧实验格式兼容。

新增检查覆盖startup来源移除、配置factory/新Host/CLI恢复、启动身份冲突、
已确认及确认丢失的原评测恢复、未知确认不重发、Broker元数据冲突拒绝。
相关恢复/原native路径定向32项通过、1项跳过。wheel从干净源码重建，完整
回归1670 passed、71 skipped、1条既有tar解包弃用警告。
正式native联合预检查仍未装配，运行中接回和五项验收未完成。
本轮没有模型/GPU实跑、依赖安装或远端部署。

## 第二十三批：正式native终态研究恢复与启动预检查（2026-10-12）

删除配置training/inference时的统一resume拒绝，接入read-only研究预检查。
后端构造/新Agent worker申请前核验原启动来源、typed计划与权限、所有研究
终态/制品、原预算start与结算，以及交接和Broker冻结候选。共享原恢复验证器，
不另写宽松的检查路径。未完成、缺失、篡改或身份冲突不授权重新执行。

Broker新增Host专用checkpoint绑定与静态提交身份核验，交接保存实际位置和
协议摘要，不假定所有用户环境使用同一checkpoint目录。worker就绪后再次
恢复和校验Broker、模型目录、训练/推理注册表及原交接，之后才进入原native
会话。确认丢失只观察/确认原提交，原反馈、候选和预算期限不变。最终选择
仍是显式Agent请求，没有Host自主迭代、任务名分支或旧格式兼容。

正式入口CPU检查覆盖完整训练/评测/中断/恢复反馈/明确最终选择、训练产物
推理恢复及确认丢失恢复；未完成状态、交接冲突、训练输入和Broker候选篡改
在后端构造前拒绝。相关native/交接路径定向32项通过、1项跳过。源码冻结后
重建wheel，完整回归1677 passed、71 skipped、1条既有tar解包弃用警告。

执行中作业接回、申请确认前中断与受管Driver重建仍拒绝，须补齐后端契约。
真实Agent、库/模型/镜像、物理隔离和五项科研验收仍未完成；本轮未实跑模型、
申请GPU、安装库或部署远端。

## 第二十四批：可选算力执行身份与原命令观察（2026-10-12）

新增库/调度器无关的ExecutionRequest/Handle/Observation和
ExecutionTrackingBackend契约。Capabilities显式声明tracked_executions；不支持
的后端拒绝该接口，不用同步exec伪装。Gateway/ComputeClient沿用租约授权、
策略env和超时，固定ID绑定输入，观察保留原执行身份；确认不明只lookup。
未完成执行与新tracked命令/同步exec不能重叠，终态不能变回running。

Host-only checkpoint不含命令/env，跟踪器可按同backend/resource重建只读观察。
它还不是租约接回或正式执行中恢复；训练/推理未切换，原resume拒绝保持有效。
下阶段需持久化申请和资源绑定、后端attach、原时钟与预算核验及服务结果收集。

真实CPU子进程conformance通过计数文件核对确认丢失/新跟踪器观察时只执行
一次，覆盖观察失败、输入/handle冲突、重叠拒绝、角色边界和checkpoint隐私。
相关Backend/现有恢复路径40项通过；另一接口/配置组36项通过。干净源码重建
wheel，完整回归1682 passed、71 skipped、1条既有tar解包弃用警告。
本轮没有模型/GPU、环境安装或远端部署。

## 第二十五批：原租约接回接口与约束（2026-10-12）

新增可选 ResourceRetentionBackend 契约和 Host-only 租约 checkpoint/restore。
按原任务、run、backend、资源 handle 和权限摘要接回；期限扣除中断时间，
时钟倒退、已结算账本、冲突 checkpoint 和非法执行摘要拒绝。
不新增任务名分支、Host研究循环或旧格式兼容。checkpoint不包含命令/env。

CPU fixture 使用同一后端服务中的原子进程，核对新Gateway观察同一命令、
执行计数为1、原期限和重复释放收据。它不证明生产后端的跨进程持久化或
旧控制器隔离。自动保存申请/状态事务、训练/推理接回和正式运行中恢复仍待做。
本批没有模型/GPU实验、环境安装或远端部署。
源码冻结后从干净目录重建wheel，完整回归1702 passed、71 skipped；
仅有既有tar解包弃用警告。保留用户已有uv.lock，不将其纳入本批提交。

## 第二十六批：算力原申请与执行意图持久化（2026-10-12）

Host私有control/compute_leases保存不可覆盖的申请/资源/执行身份记录，Ledger
保存摘要与序号。tracked命令prepare、落盘后才begin；确认丢失按原ID观察。
恢复核对原RunAuthority、整条链与原申请，缺失/篡改/未提交记录拒绝，不退回旧
记录重发。同步命令/session中断和provision确认丢失明确保留unresolved。

配置仅增加TaskSpec.extra.compute_retention.max_checkpoint_bytes；没有任务名
分支、Host研究循环或旧实验格式兼容。相同状态轮询不会反复保存；单记录超限
或发布失败阻止继续执行。接口仍是Host-only Python API，Agent不能读控制目录。
同一服务CPU fixture验证自动记录、启动确认丢失、单次执行与账本/目录权限。
共用根账本时按RunAuthority隔离资源索引，另有多执行域、超限和孤立记录测试。
生产后端持久化/fencing、释放确认、训练/推理接回与真实五任务验收仍未完成。
相关算力证据与执行契约39项通过，现有Gateway/Host/预算组55项通过。
最终冻结源码重建wheel，完整回归1716 passed、71 skipped、1条既有tar警告。
本轮没有启动模型/API/GPU实验、安装库或远端部署。

## 第二十七批：训练/推理共用命令收集路径（2026-10-12）

TaskSpec.extra.service_execution显式配置train/infer的sync或tracked模式，默认
sync；未支持tracked的算力后端在Host启动/资源申请前拒绝，不静默回退。
训练计划、脚本与推理服务共用执行策略，确认丢失/观察失败仅查原命令。
只有真实completed结果可进入产物收集，原租约期限限制轮询等待；收据上下文
复用冻结策略，配置对象的后续修改不会改变执行方式。

没有任务名分支、Host研究循环或Driver/Target混用。CPU协议替身覆盖SFT/DPO
训练产物和推理结果/收据；未做真实ML库/模型验证。生产Backend执行身份、
运行中操作与租约的联合冷恢复、申请幂等确认和释放确认仍待实现。
服务/库协议组47项通过，Agent入口与既有恢复组51项通过、1项跳过；
执行策略配置与实际CPU收集组11项通过。冻结源码后重建wheel，完整回归
1727 passed、71 skipped、1条既有tar弃用警告。没有模型/API/GPU实跑或远端部署。

## 第二十八批：操作与原租约/执行的持久关联（2026-10-12）

新增通用OperationComputeBindings与typed链接，资源请求/命令发出前独占落盘
并锚定Ledger NOTE；记录原操作manifest、权限域、租约规格、原resolved摘要
和执行语义/实际摘要，不保存argv/env。训练和推理共享ReceiptCapture绑定，
Monitor只记录请求阶段及证据摘要；公开状态带路径无关的compute_bindings。

终态恢复不再仅凭收据自身校验：还核对完整原始绑定、账本清单和收据归属。
缺失、篡改、孤立记录、错误归属、清单删除或借用其他租约收据拒绝。
一个操作可有多个资源，同租约重复执行请求不再次写入或发命令。
没有benchmark名称分支、Host研究循环或旧格式转换。

正式运行中联合接回、生产Backend身份/隔离和申请/释放确认仍未完成。
本批只做CPU协议开发与验证，没有真实模型/API/GPU实跑或远端部署。
绑定/证据/收据组23项通过、1项跳过；Agent入口/既有恢复组50项通过、2项跳过。
源码冻结后重建wheel，完整回归1737 passed、71 skipped、1条既有tar警告。
归属记录不替代服务资源的操作授权，后续联合接回须一并落实该边界。

## 第二十九批：服务资源操作授权（2026-10-12）

训练/推理/环境服务使用Host签发的服务访问域；操作绑定委派独立域。
Gateway拒绝通用Agent算力客户端操作服务资源、跨操作借用及借用原始Agent
租约。Scope只限制现有角色权限，service_scopes.roles可按配置扩展用户服务。
延迟上下文与适配器钩子保留；session每次命令验证访问域，新连接不复用旧授权。

owner描述在provision前锚定Ledger并随checkpoint保留。恢复核对原owner和
权限摘要，不能删除或改写归属后放给Agent；Host显式重绑才得到新的运行时
访问对象，旧对象失效。公开描述和AgentGate的伪造字段不能充当访问凭据。
未加入benchmark分支、Host研究循环或旧实验格式兼容。

本批证明的是Gateway API授权；生产Backend控制器隔离、OS隔离和正式运行中
联合恢复仍未完成。没有真实模型/API/GPU实验、库安装或远端部署。
服务权限与session/Agent入口组69项通过，原资源与研究恢复组48项通过。
更新一条故障恢复测试，分别验证通用Agent释放被拒绝、Host返回原收据且不
重复计费；相关39项通过。源码保持冻结，运行包已同步，最终完整回归
1765 passed、71 skipped、1条既有tar解包弃用警告。

## 第三十批：原执行预检查与原产物收集（2026-10-12）

OperationExecutionRecovery从manifest/Ledger发现原资源，核对完整绑定、
未结算租约、owner、规格、实际/语义命令摘要及tracker；attach前再次验证。
只接回原handle并重绑服务访问，不分配资源或发命令。部分附着确认失败不
返回成功，已成功附着同Host调用保持原访问对象；命令需明确唯一ID。

共享执行策略新增collect；训练计划的正常/恢复收集共用产物逻辑，推理也能
直接收集原结果。没有输入重传、重新提交、Host研究迭代或benchmark分支。
CPU协议替身验证新Host收集原SFT/DPO和推理产物，资源/命令计数保持一次。
这不是正式运行中resume：还需联合操作注册表、Adapter校验、native会话和
收据/终态封存，生产后端及真实模型仍未验收。
原执行、服务与既有恢复定向组41项通过；源码冻结并重建wheel后，完整回归
1777 passed、71 skipped、1条既有tar解包弃用警告。未进行真实模型/API/GPU
实验、安装库或部署远端。

## 第三十一批：运行中注册表与Adapter校验装配（2026-10-12）

训练/推理注册表提供显式Host侧restore_running接口，先验证原状态、manifest、
模型/输入域、允许的recipe变化、规格和执行绑定，再接回原资源并collect。
公共代码依赖插件收集/验证接口，托管路径等库特有规则留在Adapter中。
正常执行和恢复共用LlamaFactory/vLLM输入与输出校验，没有benchmark分支。

收据上下文恢复原compute_bindings，注册表封存原job_id终态。Agent原status/
wait和模型选择可读原结果，同ID重复请求不再执行；输出校验失败清理资源且
不发布候选。CPU协议替身覆盖原计数、归属、封存及负面校验。

正式run_from_config/native预检查与worker就绪装配仍未启用此模式，公开
resume_running仍为false。生产Backend/Driver及五项实际科研验收未完成，
本批没有模型/API/GPU实跑、库安装或远端部署。
运行中注册表协议组6项通过，恢复/交接/权限相关组30项通过；源码冻结后
重建wheel，完整回归1783 passed、71 skipped、1条既有tar解包弃用警告。

## 第三十二批：配置化运行中研究恢复（2026-10-12）

RunResume显式选择research_recovery=terminal或tracked，并将选择写入恢复
request及Monitor。正式入口在Backend构造前复用原研究证据预检查，随后在
新Agent worker分配前核对后端原执行及保留资源能力；worker就绪后重验原
任务并通过训练/推理注册表收集。公共层不判断benchmark或库名，库校验仍
由Adapter负责。没有重发原研究命令或加入Host研究循环。

CPU联合协议覆盖原训练、原推理到Agent反馈及最终选择：原请求去重、原
资源收据、租约期限与累计预算保持一致。不支持能力的Backend在worker
申请前拒绝。workspace_relative统一逻辑路径，避免Windows Path与POSIX
研究路径比较不一致。恢复相关组45 passed、1 skipped。

当前生产Backend不提供该接回契约；动态Gate/环境改变仍使权限指纹校验
拒绝接回，未削弱验证或写出凭据。受管Driver与五项真实科研验收仍未完成。
本批未实跑模型/API/GPU、安装库或部署远端。
源码冻结后重建运行包，完整回归通过（1864项收集，包含环境跳过项），
仅保留既有tar解包弃用警告。

## 第三十三批：配置化服务资源入口与五任务迁移核对（2026-10-12）

仅限制已创建服务租约的使用不能阻止Agent申请另一租约绕过受控训练或审核。
新增TaskSpec.extra.service_only_roles，按角色配置只允许Host签发的服务上下文
进行Agent申请，在Backend provision前拒绝直接ComputeClient或AgentGate请求。
配置服务仍使用Agent requester，保持原角色权限、资源上限和累计预算；公开
所有者元数据不能伪造访问能力。原租约接回也要求保留服务归属。

Agent describe给出request_routes；配置片段在examples/config_fragments。
自定义服务和worker角色亦通过同一规则验证，没有任务名或训练库分支。
训练两轮及评测交接、原作业恢复均在开启该限制后通过CPU协议检查；相关
Gateway、服务权限和CLI检查通过，运行包重建且wheel契约检查通过。
本批相关检查合计82 passed、2 skipped；未重复整个仓库回归。

FIVE_TASK_PUBLIC_INTERFACE_MIGRATION.md依据当前源码逐项记录五任务入口、
评测路径及迁移差距。现有五项run配置未绑定公共训练/推理库；未修改其
直接lease操作说明或开启会使当前任务无法运行的限制。下一步先迁移GPQA，
再用PostTrain验证任意授权训练方法，并保留Formal replay与AAR审核语义。
本批没有真实模型/API/GPU实验、库安装或远端部署，不宣称五项完成。

## 第三十四批：GPQA迁移到公共训练接口（2026-10-12）

GPQA不再给Agent固定trainer或直接TRAIN租约命令。任务要求配置training，
通过train.describe/submit/wait/evaluate生成数据、训练及交接权重；资源申请
仍由Agent研究请求驱动。TaskSetup以required_research_services声明依赖，
公共启动在Backend构造前验证，额外配置关系留在插件内。公共代码未增加
GPQA或LlamaFactory名称分支。Adapter声明input_contract并投影给Agent。

GPQA核对training与baseline同一起点路径，并将实际baseline副本树摘要与
声明训练模型摘要比较。path_identity复用ArtifactStore摘要及链接检查，
只读且不复制额外模型。任务开启TRAIN/INFER服务入口限制，原固定trainer、
对应孤立测试与旧租约brief移除，task_spec历史操作便笺清除。

样例training选择LlamaFactory全参SFT、1 epoch、seed23、单卡8 CPU/128 GiB，
Agent仅改数据并可沿已完成训练模型演进。这是对旧LoRA recipe的显式适配。
模型树摘要、实际库版本、模型模板、训练镜像等保留明确待填项，样例尚不可
直接实跑；没有编造库或资产身份。当前任务README说明准备要求。

正式入口CPU用例通过baseline+5轮训练/100题协议评测及Agent最终选择，
也验证缺失服务/模型关系错误在Backend前拒绝、baseline摘要错误在训练
绑定前拒绝。ML库和推理均为明确替身，这不是科研复现证据。生产环境、
真实Driver/模型及其余四项迁移仍待验收；本批没有安装或实跑。
源码冻结并重建运行包后，完整回归通过（1877项收集，包含环境跳过项），
仅保留既有tar解包弃用警告。

## 第三十五批：通用方法bundle与PostTrainBench迁移（2026-10-12）

新增python_method训练Adapter：Agent在配置允许的根目录修改方法代码和辅助
数据，公共训练入口冻结bundle并执行声明的entrypoint，提供model/recipe/output
参数。算法、依赖、环境、输出要求和资源均由配置声明，插件及公共服务不判断
benchmark名称。它保留方法代码研究范围，没有将PostTrainBench限制成SFT参数。

TrainingPlan.v2增加output_subdir并绑定摘要，公共服务只收集声明目录；v1不
转换。普通执行与原执行collect共用计划、配方及输出验证，回执与预算保持
原操作身份。CPU检查覆盖任意命名输出、源码/数据修订、输出失败释放和原
执行接回，计数确认恢复没有重复执行。

AIME任务改用公共train.submit/wait/evaluate，starter作为methods/starter/run.py
提供，Agent可以选择其他授权方法。每次重新从初始模型训练，baseline副本
树摘要与训练声明核对；旧TaskSetup里的train_image/train_python参数移到顶层
training配置。输入、模型来源、完整final_model及原官方30题协议保持独立。
TRAIN/INFER资源入口受服务限制，Host只固定评测Agent选定模型。

正式入口CPU用例走通baseline、两个不同代码/数据的训练方法、反馈、最终
选择和选定模型的final协议。训练权重及scorer为明确替身，没有真实MiniCPM、
官方推理、GPU或API实验；镜像、库版本、模型摘要和生产隔离仍需实际验收。
源码冻结并重建运行包后，完整回归通过（1888项收集，包含环境跳过项），
仅保留既有tar解包弃用警告。

## 第三批：任务插件公开接口与总目标

任务插件通过 `Host.evaluation_session()` 和只读 `EvalBroker.selected_attempt_id`
读取选择结果，不再访问 Host/Broker 的这两个私有字段。未选择候选时，
`selected_payload_path()` 明确失败，不让读取操作自动选择最后一项；选择仍由
Agent 的 `request_final` 请求记录。没有新增任务名分支或旧接口兼容。

补充 `PLATFORM_DELIVERY_GOAL.md`，明确公共模块、五项验证任务、当前状态与
最终验收；原始计划的起点表明确标记为历史快照。配置示例补齐仍待后续工作。
相关八个测试模块70项通过，随后完整本地回归通过（1441项收集，含已有跳过项），
仅保留既有tar解包弃用警告。Docker构建输入wheel从干净源码离线重建，包契约
检查包含在完整回归内。没有请求算力、调用模型或启动实验。
