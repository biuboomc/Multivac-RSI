# 算力状态观察修复

当前统一入口实跑中，Agent 轮询 TRAIN 租约的 PROVISIONING；共享 `state()` 只读缓存，只有 `wait()` 会推进后端状态。Agent 已自行释放/重申过资源，不把轮询模式当作物理终止证据，也不替它执行研究请求。

1. `state()` 在授权后查询原 backend handle，更新生命周期并执行已配置租约期限。终态不再次查询或回收。
2. 新增基础设施观察错误：状态查询失败不能使已有 handle 变成 FAILED 或触发 destroy；通过明确的 retryable/lease_retained 回执区别于实际终态。
3. 初次 provision 返回 handle 后的查询失败仍返回原 lease id。`wait()` 在自己的等待期限内重查同一 handle；观察期限到达报告未能观察，不宣称物理任务失败。已配置资源租约期限及调用者显式 release 仍执行。
4. rjob 后端不把查询失败伪装成成功缓存状态。Gateway 只根据成功观察到的终态或明确期限回收资源。
5. 验证 pending→ready、临时失败→同一 handle 恢复、持续失败等待期限、真实 preemption、租约期限、授权先于后端查询、Gate 错误投影及既有调用者回归。保留当前活运行，不热注入研究操作。

不包含自动研究重试、provider 拒绝重试、恢复/重连完整协议或更改停止规则。整体五任务目标仍未完成。

## 已验证状态

实现已通过 Windows 相关选择 70 passed、1 skipped，以及当前源码 Linux 113 passed。实际 rjob 后端只读观察既有 worker 为 Running，注入一次诊断观察异常后重新查询同一 handle，仍为 Running；无提交、销毁或研究请求。

说明：`docs/COMPUTE_OBSERVATION.md`。证据：`docs/evidence/2026-10-08-compute-status-observation.json`。当前研究运行保留原快照，不把本轮诊断或组件测试声称为当前实跑已应用修复。
