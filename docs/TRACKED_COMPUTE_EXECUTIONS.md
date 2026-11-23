# 通用算力命令执行身份

状态：可选Backend契约、Gateway/ComputeClient接口和CPU conformance初版。
训练/推理可通过显式配置使用该执行路径，正式resume仍拒绝执行中作业。没有真实GPU、
模型、远端调度器或跨控制进程租约接回验收。

## 契约与配置边界

Capabilities.tracked_executions=true的算力插件必须实现ExecutionTrackingBackend：
begin_execution(resource,request)、lookup_execution(resource,request_id)、
observe_execution(resource,handle)、cancel_execution(resource,handle)。
ExecutionRequest固定ID、argv、env、timeout并计算摘要；ExecutionHandle绑定
后端执行ID与请求摘要。ExecutionObservation区分pending/running/completed/
failed/cancelled，只有completed包含真实ExecResult（非零退出或命令超时也
是已完成的命令结果，result.ok=false）。failed表示基础设施失败，不伪造结果。

begin必须在同一资源上原子绑定request_id，重复相同输入不能启动第二条命令。
lookup和observe只查询，失败须抛BackendObservationError；不能把观察失败当
终止，也不能启动替代执行。终态与结果必须稳定保留至资源释放。cancel返回
实际观察状态，仍在执行时不得虚构cancelled。后端负责安全保管内部凭据。

## Gateway与Client

ComputeClient新增begin_execution/observe_execution/cancel_execution；Gateway
沿用租约归属/角色、策略env和原租约超时上界。Agent env不能覆盖注入值；
相同ID绑定不同输入拒绝，未完成时不允许新tracked命令或旧同步exec与之重叠。
同步后端继续声明不支持这项能力，不能通过同步exec模拟执行接回。

Gateway记录请求ID及摘要，保存原始语义和第一次实际超时绑定。重复请求不会
因剩余租约时间缩短而重发；启动确认不明仅lookup原ID，未确认则保留不确定。
等待、轮询或新请求不延长租约。该接口当前是Python Compute接口，不是新增
Agent CLI/RPC工具；集群CLI、密钥仍不提供给Agent。

Host专用execution_checkpoint返回资源、backend、执行请求/handle摘要及语义
绑定，不包含命令或env。TrackedExecutions.restore可重建只观察的跟踪器，
核对backend/resource/请求/handle一致性；恢复不调用begin或执行原命令。
此checkpoint本身尚未接入完整租约恢复/持久化事务，不声明跨进程运行恢复。

## 原资源接回原语

可选 `Capabilities.retained_resources=true` 要求实现
`ResourceRetentionBackend.attach_resource(handle, resolved_sha256)`。
**状态（2026-11-19）：未支持——只有 conformance stub 实现了这个接口，没有生产 backend 声明这个能力。**
控制器丢失后由 `multivac_rsi.run_takeover.reclaim_open_leases` **释放**前任持有的租约，successor 重新租；
见 `docs/CONTROLLER_TAKEOVER.md`。
插件须独立保存原申请身份、核对资源归属和权限、阻断旧控制器继续操作，
并保证当前控制器重复 attach 幂等；不得 provision 替代资源。凭据由插件保管。
当前没有生产后端声明该能力。

Host-only `retained_lease_checkpoint` 导出原租约、状态历史、剩余期限和执行
身份摘要；`restore_retained_lease` 核对同一任务/run/backend、当前权限摘要、
资源配额和终态账本，再接回原 handle。中断时间从原期限扣除，时钟倒退拒绝。
已结算资源、不同 checkpoint、非法历史、非有限资源数量和错误执行摘要拒绝。
恢复不会启动命令；重复 begin 只能观察已有身份。接回本身不新增资源计费，
最终释放沿用原租约的持有时间。

显式 checkpoint 原语尚未接入研究服务。
CPU conformance 只证明同一后端服务保留进程时，新 Gateway 可观察原命令，
不证明后端跨进程持久化、控制器 fencing 或实际调度器恢复。

## Host 私有持久化

Host 为可声明资源接回能力的后端保存 `control/compute_leases/<lease-id>/`
中的不可覆盖记录。申请意图在 provision 前落盘，资源 handle/READY 原期限
在观察后记录；tracked execution 使用 prepare 先绑定请求，再落盘，之后才
begin。执行确认丢失仍保留原请求摘要，可以 lookup 原身份。

每条记录先独占写入并 fsync，再提交 Ledger NOTE 摘要。恢复核对整条记录链、
原 RunAuthority、原申请字段及账本摘要。缺失、篡改、额外未提交文件均拒绝；
不能退回旧快照后重发。发布失败阻止当前控制器继续执行新命令。
记录不包含 argv/env；同状态轮询不会持续生成新文件。
共用根预算账本的多个执行域按各自 RunAuthority 筛选记录，资源发现与恢复
不会混入其他 worker 的记录。

通过 `TaskSpec.extra.compute_retention.max_checkpoint_bytes` 配置单记录上限，
默认 4194304 bytes。目录固定为平台 Host 私有控制数据，与 Agent workspace
分开；Host-only `retained_lease_ids()` / `restore_persisted_lease(id)` 提供发现和
接回入口。没有原始申请证据的手动 snapshot 接回不会自动升级成持久化恢复。

同步 exec 和 session 缺少持久执行身份：发出前记为 untracked，不能在中断后
伪装成可恢复的 tracked 命令。同步 exec 正常返回后可重新记录资源边界。
provision 确认丢失保留 PROVISIONING 和 admission，缺少后端原申请 lookup
契约时明确 unresolved，不生成第二次 provision。

该路径已用同一后端服务保留的真实 CPU 子进程验证，不是生产算力插件的
跨进程/fencing 证明。正式研究 resume 仍拒绝运行中的训练/推理；后续要实现
后端持久服务、申请幂等查询、释放确认和训练/推理收集装配。

## 训练与推理服务执行配置

`TaskSpec.extra.service_execution` 分别设置 train/infer 执行方式：

```json
{
  "service_execution": {
    "train": {"mode": "tracked", "poll_interval_s": 1},
    "infer": {"mode": "tracked", "poll_interval_s": 1}
  }
}
```

mode 只能为 sync 或 tracked，默认 sync；poll_interval_s 必须有限且大于0。
Host在启动时检查配置与所需Backend方法，服务在申请资源前再次检查能力。
tracked不支持时直接拒绝，不回退到同步exec。

rjob 后端在以 `enable_sshd` 为真构建时声明该能力（这是它的默认值），所以
tracked 在这个集群上可用。2026-11-23 在一次真实的单卡 trl 训练上实测过两
臂：把控制端到该租约的 ssh 连接切断 45 秒，sync 臂丢了整个作业、租约被销
毁、连失败原因也丢了；tracked 臂的 22 次轮询连接全被杀，训练仍跑完 400
步、产物收回、租约正常释放。

**带训练的运行把 tracked 写在运行配置里，不要写进任务包**：
`task_setup.options.overrides.service_execution` 按角色与任务包已有的声明
合并（运行自己的键优先），所以一个包里只声明了 `ready_timeout_s` 的角色不
会因为运行只想改 `mode` 而丢掉那个就绪窗口。之所以不写进任务包：一个任务包
往往同时承载 harness 变体和 weights 变体（`osworld_harness`、
`wildclawbench_openclaw`），而声明 tracked 会让没有该能力的后端上的
harness 运行在启动校验处被拒——本机 local-process 这条路正是测试和外部用户
用的那条。

TrainService的库计划/脚本执行与InferService共用ServiceExecutionPolicy。
同租约固定service-command身份，确认丢失和观察失败只查询原命令；只有
completed中的真实ExecResult可进入产物收集。failed/cancelled没有伪造结果。
轮询间隔受原租约剩余期限限制，不延长租约；每次操作的收据捕获复用已冻结
的执行策略，不重新读取可能被修改的配置。Driver的serving选择没有随之改变。

SFT/DPO训练计划及推理服务CPU fixture验证了单次执行、结果/权重协议产物、
收据收集和暂时观察失败；使用的是明确的ML库替身。没有真实ML库/模型实跑。
这是同一服务运行中的结果收集路径，不是正式冷恢复；操作与租约的持久绑定、
后台作业接回装配和生产Backend实现仍须完成，resume_running保持不支持。
训练/推理操作现已关联原资源和命令摘要，并在终态恢复中核对原始归属；
绑定结构和仍缺的联合装配见 [研究操作恢复](RESEARCH_OPERATION_RECOVERY.md)。

## 服务资源访问域

Host为train/infer/env创建独立ServiceComputeClient；每个操作的ReceiptCapture
委派一个独立访问域。通用Agent客户端不能exec、put/get、取消、释放、打开
session或读取服务租约；服务也不能借用其他操作或原始Agent资源。
控制面保留权限检查、超时、计费与监督释放，没有新增Host研究决策循环。

通过TaskSpec.extra.service_scopes配置各服务可请求的角色，例如：

```json
{"service_scopes":{"train":{"roles":["train","infer"]},"custom-physics":{"roles":["env"]}}}
```

默认train/infer/env各自只有对应角色。可增加用户自定义服务名，但角色必须
互不重复且属于任务Agent-requestable集合；配置不会扩大任务权限。插件在
Host侧调用Gateway.service_compute(name)取得所声明的服务接口。

访问对象不经AgentGate序列化，公开scope_id/owner字段无法构造有效对象。
owner和原权限摘要在provision前锚定Ledger，checkpoint保留描述，恢复拒绝
删除或替换原owner。Host-only rebind_service_compute重新授予访问并使旧
对象失效；已开的session在每次命令前检查当前授权，新连接不会复用旧授权。
延迟进入的lease/session上下文仍通过带域的接口操作。

这是当前Gateway内的API授权，不是生产后端跨进程控制器隔离证明；物理隔离、
后端持久化、申请/释放确认和正式运行中研究恢复仍待验收。
另有只读OperationExecutionRecovery预检查/原资源attach与服务collect接口，
用于观察和收集原结果，不派发命令；尚未接正式运行中研究注册表和native会话。
Host侧操作注册表现在可显式restore_running并调用Adapter原结果校验，继续
封存原job_id终态；正式入口/native会话尚未装配该模式，参见研究恢复文档。

## 已验证与下一步

conformance使用显式TrackingBackend fixture和真实CPU子进程。确认丢失后新
跟踪器观察原命令、暂时观察失败保留身份、计数文件证明只执行一次；输入变化、
重叠命令、错误handle、终态倒退、unsupported能力及Agent访问Host租约拒绝。
checkpoint不泄漏命令/env，Agent client不能导出Host checkpoint。

后续须增加持久化申请/资源绑定、后端资源attach、原时钟/权限/预算及执行身份
核验，再由训练/推理服务收集原执行结果。申请确认前中断需要后端幂等握手，
不能只以路径存在、PID存在或缓存状态推断执行成功。受管Driver亦需独立恢复。
