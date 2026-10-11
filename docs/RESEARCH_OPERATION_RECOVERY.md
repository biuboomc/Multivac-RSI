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
原CLI的CPU检查，正式native联合入口仍未开放。

## 尚未完成的联合恢复路径

| 证据或能力 | 当前情况 | 恢复所需工作 |
| --- | --- | --- |
| 原始输入、计划与授权 | 已有私有清单及typed plan恢复核验 | 接入正式启动预检查与恢复装配 |
| 已完成候选和结果 | 已有封存结果、制品和Ledger核验、配置factory恢复 | 与正式Agent会话启动联合校验 |
| 执行中的资源 | 现有Compute运行句柄在内存中 | 持久化申请/执行身份，声明后端attach/observe/get/release能力 |
| 申请确认前中断 | 尚无提交事务与远端幂等握手 | 保留不确定状态，按原身份查询，不能直接重复provision |
| 累计预算 | 有Ledger/Budget恢复机制 | 核对未结算租约和唯一charge身份，不重置或重复扣费 |
| Agent会话 | 有显式native checkpoint路径 | 联合恢复研究操作、模型来源、评测handoff与Driver绑定 |

目前配置training或inference的正式resume仍明确拒绝。Host层终态恢复尚未
与native checkpoint启动预检查和Driver绑定联合装配，不声明正式运行
可以恢复。CPU检查也不证明真实库、镜像、模型或后端隔离通过。
恢复只支持新的公共运行时，不增加旧Host循环或旧实验格式兼容。

## 后续验收

终态恢复后，Agent能读原结果、选择原训练模型或提交后续评测，且无新增执行。
运行中恢复观察同一远端身份；观察超时或失败保持该身份，不生成替代任务。
输入、授权、模型/结果身份不一致时拒绝恢复；未确认的操作保持不确定状态。
跨进程累计用量连续、资源最终释放，Monitor能串联恢复前后轨迹。
