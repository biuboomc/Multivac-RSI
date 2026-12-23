# Compute Status Observation

`ComputeClient.state(lease)` queries the underlying backend handle, advances `PROVISIONING` -> `READY`, and checks the configured lease deadline; callers do not need to invoke `wait()` first to observe state transitions. Request identity verification precedes any backend access, and terminal states are never re-queried. A successful `READY` query does not extend the lease.

Backend `status(handle)` implementations must return a freshly observed `BackendState`. When a query cannot be completed, they must raise `BackendObservationError` or `BackendError` rather than returning a cached `RUNNING` or `PENDING` value as a current successful observation. The Gateway classifies all status-query exceptions as observation failures, retaining both the lease and its underlying handle without calling `destroy` or provisioning a replacement. Confirmed `PREEMPTED`/`GONE` states and explicit lease deadlines continue to follow existing reclamation rules.

An observation error response from `AgentGate` (`Agent Gate`) contains:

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

This payload never exposes scheduler, node, or raw backend exception details. The Agent may re-query the same lease ID; an observation failure does not imply that the candidate, training job, or underlying physical resource has failed. If the lease is currently executing a lock-holding operation, `state` returns the same class of retryable error rather than blocking status requests behind long-running executions; this likewise does not indicate resource failure.

Once the backend has returned a handle, `request()` still returns the accepted lease ID even if the initial status query fails. `wait()` repeatedly observes the same handle within the caller's wait deadline, and transient query failures do not immediately destroy the resource; if observation remains unavailable until the wait deadline expires, `wait()` reports the same class of observation error. If status queries succeed but the resource has still not reached `READY` by the wait deadline, `wait()` reports a wait timeout, preserving existing semantics. The caller's wait deadline is distinct from the resource's own lease deadline, and a wait timeout resets neither the budget nor the lease. Explicit `release()` calls, resource cleanup on context-manager exit, and configured lease deadlines all remain in effect.

The Gateway logs the exception type and lease ID of failed status queries as an unbilled `NOTE`; actual resource holding time continues to follow ledger accounting rules. This mechanism does not provide full recovery or reconnection, modify research stopping rules, retry model-provider rejections, or choose or initiate the next research round on the Agent's behalf.

For verification details and limitations, see `docs/evidence/2026-10-08-compute-status-observation.json`. The live `rjob` probe only queried an existing, explicitly owned worker, injecting a single diagnostic query exception before re-querying the same handle; because no resources were provisioned or destroyed, this probe must not be cited as verification of the fix in a new research run.
