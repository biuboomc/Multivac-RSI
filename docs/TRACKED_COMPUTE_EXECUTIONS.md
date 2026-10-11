# 通用算力命令执行身份

状态：可选Backend契约、Gateway/ComputeClient接口和CPU conformance初版。
训练/推理尚未切换到该路径，正式resume仍拒绝执行中作业。没有真实GPU、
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
插件须独立保存原申请身份、核对资源归属和权限、阻断旧控制器继续操作，
并保证当前控制器重复 attach 幂等；不得 provision 替代资源。凭据由插件保管。
当前没有生产后端声明该能力。

Host-only `retained_lease_checkpoint` 导出原租约、状态历史、剩余期限和执行
身份摘要；`restore_retained_lease` 核对同一任务/run/backend、当前权限摘要、
资源配额和终态账本，再接回原 handle。中断时间从原期限扣除，时钟倒退拒绝。
已结算资源、不同 checkpoint、非法历史、非有限资源数量和错误执行摘要拒绝。
恢复不会启动命令；重复 begin 只能观察已有身份。接回本身不新增资源计费，
最终释放沿用原租约的持有时间。

这是显式 checkpoint 原语，还未自动持久化申请/状态事务或接入研究服务。
CPU conformance 只证明同一后端服务保留进程时，新 Gateway 可观察原命令，
不证明后端跨进程持久化、控制器 fencing 或实际调度器恢复。

## 已验证与下一步

conformance使用显式TrackingBackend fixture和真实CPU子进程。确认丢失后新
跟踪器观察原命令、暂时观察失败保留身份、计数文件证明只执行一次；输入变化、
重叠命令、错误handle、终态倒退、unsupported能力及Agent访问Host租约拒绝。
checkpoint不泄漏命令/env，Agent client不能导出Host checkpoint。

后续须增加持久化申请/资源绑定、后端资源attach、原时钟/权限/预算及执行身份
核验，再由训练/推理服务收集原执行结果。申请确认前中断需要后端幂等握手，
不能只以路径存在、PID存在或缓存状态推断执行成功。受管Driver亦需独立恢复。
