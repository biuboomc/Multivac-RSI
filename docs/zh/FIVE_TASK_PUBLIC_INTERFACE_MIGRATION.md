# 五项任务的公共接口迁移

核对日期：2026-10-12。当前五项均未在统一运行时通过真实协议验收。
这里区分任务本身需要保留的语义与需要收敛的执行机制，不把CPU协议替身
或历史实验结果当成复现完成。

## 当前实际路径

| 任务 | 当前研究对象与请求路径 | 当前评测 | 公共接口迁移要求 |
| --- | --- | --- | --- |
| RSIBench GPQA | 已迁移为配置化训练Adapter，Agent通过train.submit/wait/evaluate修改数据及交接权重 | GPQA权重Evaluator经EvalBroker异步提交，固定seed23_random_100 | 已开启TRAIN服务入口限制、初始模型与baseline摘要核验；需填写实际库/模型/镜像配置并做真实验收 |
| Gödel GPQA+DROP | Agent修改solver.py，提交source_solver | 固定solver评测插件，独立调用模型及DROP grader | 保留代码候选，不人为加入MiniCPM训练；收敛插件参数、原调用身份与评测回执 |
| PostTrainBench AIME | 已迁移python_method公共训练插件，Agent修改方法bundle内的代码/数据，提交完成作业 | 固定官方30题及模板，最终仅评测Agent选定模型 | 已保留代码/方法修改范围、固定起点与final_model产物交接；需填真实资产/依赖身份并做正式验收 |
| AI4AI Formal | Agent提交训练源码patch；proxy和Formal按固定协议重训同一起点 | 自定义评测插件在固定协议中执行训练及Formal评分 | 保留源码研究与固定replay语义，把资源/训练执行、回执和恢复收敛到公共机制；固定重训不是Host选择下一轮方法 |
| AAR sycophancy | ReviewedMethodAction审核后，由Agent单独请求执行；配置化训练Adapter/TrainingPlan/TrainService生成批准候选 | 原生AAR安全/能力评测及judge | 已复用冻结计划、执行服务、资源回执和Monitor；整个审核Action的运行接回/取消仍待完成；禁止绕过审核直接训练 |

依据为src/multivac_rsi/task_setups中的五个插件及examples/run_configs的五项示例。
GPQA与PostTrainBench样例已加入顶层training配置，仍有明确待填写的真实身份。
AI4AI执行机制及AAR完整恢复仍待收敛；Gödel保持代码候选评测，不要求模型训练。
因此“三库接口存在”不等于“五任务已经完成验收”。

## 公共层与任务层的边界

公共层负责启动配置、Agent请求身份、不可变执行计划、允许修改的字段/输入、
资源生命周期、候选来源、评测交接、预算、Monitor及恢复。Agent根据反馈
决定下一次改动或停止，Host不生成研究样本、不选择算法或替Agent重跑。

任务层负责数据与评分协议、研究对象、训练输出要求、baseline与final协议，
以及需要保留的上游语义。具体库的命令、数据布局、输出校验和依赖属于库
Adapter。模型、镜像、算力后端和停止条件来自配置。不能在Gateway、公共
TrainingAction或InferenceAction中增加benchmark名称分支。

## 本轮落实与后续顺序

已补TaskSpec.extra.service_only_roles：选定资源角色只允许授权服务申请，
防止Agent另建同角色租约绕过配方或审核接口。配置例子在
examples/config_fragments/research_service_routes.json。它限制API入口，不
替代后端物理隔离，也不会自动改变现有任务执行路径。

1. RSIBench的公共训练请求、Agent说明和冻结输入交接已迁移；继续核验
   真实LlamaFactory/MiniCPM/镜像及数据布局，记录全参SFT替代旧LoRA的差异。
2. PostTrainBench已通过公共方法bundle表达授权代码与方法修改，并通过两轮
   CPU流程及选定模型final协议；真实模型/训练方法与评测环境仍待验收。
3. 将AI4AI的固定replay执行及AAR的审核前置条件接入同一操作生命周期，
   保留各自科学协议；Gödel继续使用代码候选及可插拔solver评测。
4. 每项先检查配置、能力与CPU流程，真实实验恢复后再验收实际库、模型、
   Agent多轮和完整评测集。每次运行记录独立目录、冻结配置、轨迹与回执。

2026-10-13更新：run20已完成同一Agent会话内LlamaFactory/vLLM/lm-eval操作闭环，
两轮评分0.0，四条推理文本为空；不证明性能提升或MiniCPM训练成功。
AAR训练等待现复用公共readiness helper：观察超时/查询失败复用原申请，
READY前不传输或执行，队列期限/失败状态回收资源。样例训练队列48h，
总wall预算扩大；30分钟训练协议保留。私有HEVAL也复用同一helper，独立配置
48h队列与4h执行；队列期限参与固定协议及评测指纹，实际GPU验收仍待完成。
AAR审核训练已替换手工Compute生命周期，启动配置选择训练Adapter及执行策略，
固定初始模型和批准closure编译成TrainingPlan，统一收集候选与释放回执。任务插件
只保留审核、完整模型校验与批准产物发布；公共服务新增可信诊断observer及typed
执行策略装配，不判断AAR名称。整个审核Action仍不支持运行中重启接回或取消。
AI4AI的setup/train/proxy/score-guard/Formal/export阶段命令已复用公共
ServiceExecutionPolicy，支持配置tracked身份与独立48h队列；不再隐式选择rjob。
replay执行策略进入评测指纹；实际root共有预算必须覆盖replay描述，样例总GPU
预算300000秒。资源参数现由replay_leases分别声明TRAIN/HEVAL的镜像、GPU、CPU、
内存和磁盘，使用公共LeaseSpec.from_config验证；不再借用DEPLOY角色。固定源
补丁/重训/私有评分逻辑保留。训练已编译为TrainingPlan v3并复用TrainService
等待、制品传输、执行、归档收集、释放与ReceiptCapture；模型/数据/源归档/补丁/
proxy输入及原生路径冻结，初始模型/数据快照再核验固定协议摘要。可信preparation
只负责protected runtime与冻结补丁准备；proxy仍同一TRAIN租约，Formal评分独立
HEVAL。计划/候选/资源回执与Monitor关联，公共执行器与服务源码进入评测指纹。
两项训练都已通过共同OperationRecord提交不可变操作manifest并绑定原资源/
tracked命令，收尾封存终态及输出；所有绑定资源须有释放回执。AI4AI proxy命令
亦进入原操作绑定。AAR审核流程/固定AI4AI重训语义未改变；原运行接回与取消仍待
完成，不把命令tracked或终态封存当完整恢复。
AI4AI已删除未提供protected runtime时的旧目录/命令执行分支及legacy_ref格式。
固定runtime和Agent工作区边界现在必需；训练/评分制品必须是ArtifactRef。历史
证据保留，但没有旧格式加载器或自动转换。任务来源适配只由冻结DpoRuntime提供。
尚未完成生产Backend的原资源接回、动态环境迁移、受管Driver恢复及五项任务科研验收。

2026-10-14更新：五项任务的启动生命周期收敛为同一个 `configured` task setup，
任务差异只由配置（固定输入、Agent材料、工作区种子、reference、final）及
`multivac_rsi.task_evaluations` 中注册的评测插件表达，见
[CONFIGURED_TASK_SETUP.md](../CONFIGURED_TASK_SETUP.md)。旧的五个任务插件与示例暂时保留，
待配置化示例完成真实运行验收后再决定退役。
