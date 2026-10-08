# 算力状态观察

`ComputeClient.state(lease)` 查询原 backend handle，推进 PROVISIONING→READY，并检查已配置租约期限；无需先调用 `wait()` 才能看到变化。请求身份校验先于后端访问，终态不再次查询。成功的 READY 查询不会延长租约。

后端 `status(handle)` 应返回成功观察到的 `BackendState`。无法查询时应抛 `BackendObservationError` 或 `BackendError`，不能把缓存的 RUNNING/PENDING 当作当前成功观察。Gateway 将状态查询异常统一归类为观察失败，保留租约和原句柄，不据此调用 destroy 或再次 provision。真实 PREEMPTED/GONE 与明确租约期限仍走现有回收规则。

AgentGate 的观察错误回执包含：

```json
{
  "ok": false,
  "error": {
    "type": "BackendObservationError",
    "code": "observation_unavailable",
    "message": "lease status observation unavailable; retry the same lease",
    "retryable": true,
    "lease_retained": true
  }
}
```

此消息不携带调度器、节点或后端异常内容。Agent 可重新查询同一 ID；观察失败不表示候选、训练任务或物理资源已经失败。若该租约正在执行一个持锁操作，`state` 会返回同类可重查错误，避免状态请求被长执行阻塞；这也不表示资源失败。

`request()` 在后端已返回 handle 后，首次状态查询失败仍返回已接受的 lease ID。`wait()` 在调用者的等待期限内重新观察相同句柄，暂时查询失败不会立即销毁资源；持续无法观察直到等待期限时，报告同类观察错误。成功查询但资源尚未就绪到达等待期限则报告等待超时，保持既有语义。等待期限与资源本身的租约期限不同，等待超时不会重置预算或租约。调用者显式 `release()`、上下文管理器退出时的资源清理和已配置的租约期限仍生效。

Gateway 用未计费 NOTE 记录查询失败的类型与 lease ID；资源实际持有时间仍遵循账本规则。该改动不提供完整恢复/重连，不修改研究停止规则，不重试模型服务商拒绝，也不替 Agent 选择或发起下一轮研究。

验证与限制见 `docs/evidence/2026-10-08-compute-status-observation.json`。实际 rjob 探针只查询既有、明确归属的 worker，注入一次诊断查询异常后再次查询同一 handle；未申请或销毁资源，不能据此宣称新研究运行已验证该修复。
