# Tracked Compute Command Execution Identity

Status: Initial release of the optional `ComputeBackend` contract, `PolicyGateway`/`ComputeClient` interfaces, and CPU conformance suite.
Training and inference services can opt into this execution path via explicit configuration, while formal `resume` still rejects in-flight jobs. No acceptance claims are made yet for real GPUs, live models, remote cluster schedulers, or cross-controller-process lease reattachment.

## Contract and Configuration Boundaries

Compute plugins advertising `Capabilities.tracked_executions=true` must implement `ExecutionTrackingBackend`: `begin_execution(resource, request)`, `lookup_execution(resource, request_id)`, `observe_execution(resource, handle)`, and `cancel_execution(resource, handle)`.
`ExecutionRequest` pins the request ID, `argv`, `env`, and `timeout` and computes a cryptographic digest; `ExecutionHandle` binds the backend execution ID to that request digest. `ExecutionObservation` distinguishes `pending`, `running`, `completed`, `failed`, and `cancelled`; only `completed` carries a concrete `ExecResult` (a non-zero exit code or command timeout is still a `completed` command execution with `result.ok=false`). `failed` denotes an infrastructure failure and never fabricates an `ExecResult`.

`begin_execution` must atomically bind `request_id` on the target resource; repeating an identical input must never spawn a second command process. `lookup_execution` and `observe_execution` are strictly read-only queries and must raise `BackendObservationError` on transient observation failure; they must never treat an observation failure as command termination or launch a replacement execution. Terminal states and results must remain stably queryable until the underlying resource is released. `cancel_execution` returns the actually observed state and must never fabricate `cancelled` while execution is still running. The backend is responsible for safeguarding internal credentials.

## Gateway and Client

`ComputeClient` adds `begin_execution`, `observe_execution`, and `cancel_execution`; `PolicyGateway` enforces existing lease ownership/role checks, policy-injected environment variables, and the remaining lease lifetime ceiling. Agent-supplied `env` entries cannot override policy-injected values; binding the same `request_id` to different inputs is rejected, and while a tracked execution remains non-terminal, neither a new tracked command nor a legacy synchronous `exec` may overlap with it on the same resource. Synchronous-only backends continue to advertise `tracked_executions=false` and must not simulate execution reattachment over synchronous `exec`.

`PolicyGateway` records the `request_id` and digest, preserving the original request semantics and the initial effective timeout binding. Retrying an identical request does not re-dispatch merely because remaining lease time has shrunk; when launch confirmation is ambiguous, the gateway performs `lookup_execution` on the original ID and preserves an indeterminate state if unconfirmed. Waiting, polling, or issuing duplicate requests never extends the lease TTL. This surface is currently an in-process Python compute API rather than a new Agent CLI or RPC tool; cluster CLIs and credentials remain withheld from the Agent.

The Host-only `execution_checkpoint` exports resource, backend, execution request/handle digests, and semantic bindings without exposing raw `argv` or `env`. `TrackedExecutions.restore` reconstructs an observe-only tracker after verifying backend, resource, request, and handle consistency; restoration never calls `begin_execution` or re-runs the command. Because this checkpoint primitive is not yet wired into a full transactional lease-recovery pipeline, cross-process run resumption is not claimed.

## Retained Resource Reattachment Primitives

Optional `Capabilities.retained_resources=true` requires implementing `ResourceRetentionBackend.attach_resource(handle, resolved_sha256)`.
**Status (2026-11-19): Unsupported in production — only the conformance stub implements this interface; no production backend advertises this capability.**
Following controller loss, `reclaim_open_leases` in module `multivac_rsi.run_takeover` **releases** leases held by the predecessor controller so the successor acquires fresh leases; see `docs/CONTROLLER_TAKEOVER.md`.
Any plugin advertising retention must independently persist the original allocation identity, verify resource ownership and authorization, fence off stale controllers from issuing further operations, and guarantee idempotency on repeated `attach_resource` calls by the active controller—never provisioning a replacement resource. Credentials remain managed internally by the plugin. Currently no production backend declares this capability.

Host-only `retained_lease_checkpoint` exports the original lease metadata, state transition history, remaining deadline, and execution identity digests; `restore_retained_lease` verifies matching task/run/backend identity, active permission digest, resource quotas, and terminal ledger entries before reattaching the original handle. Elapsed downtime is deducted from the original lease deadline, and backward clock jumps are rejected. Already-settled resources, mismatched checkpoints, invalid state histories, non-finite resource counts, and mismatched execution digests are all rejected. Restoration launches no commands; a duplicate `begin_execution` can only observe the existing execution identity. Reattachment incurs no duplicate resource billing, and final release settles against the original lease's total wall-clock holding duration.

Explicit checkpoint primitives are not yet wired into research services. CPU conformance demonstrates only that when a backend service keeps a child process alive across gateway instances in the same host environment, a fresh `PolicyGateway` can observe the original command; it does not prove cross-process backend persistence, controller fencing, or real cluster scheduler recovery.

## Host-Private Persistence

For backends advertising resource retention, the Host writes immutable records under `control/compute_leases/<lease-id>/`. Allocation intent is persisted to disk prior to provisioning, and the resource handle plus initial `READY` deadline are recorded once observed; tracked executions use a `prepare` step to bind and persist the request before calling `begin_execution`. Even if launch confirmation is lost, the persisted request digest permits looking up the original execution identity.

Each record is written exclusively with `fsync` before committing a corresponding `Ledger` `NOTE` digest. Recovery validates the entire record chain, original `RunAuthority`, original allocation fields, and ledger digests. Missing, tampered, or extra uncommitted files cause recovery to abort; rolling back to an older snapshot to re-issue commands is rejected. A ledger commit failure blocks the active controller from issuing subsequent commands. Records exclude `argv` and `env`, and repeated polls returning an unchanged state do not continuously emit new files. Multiple execution domains sharing a root budget ledger filter records by their respective `RunAuthority`, preventing resource discovery or restoration from mixing records across workers.

The per-record size ceiling is configured via `TaskSpec.extra.compute_retention.max_checkpoint_bytes` (default `4194304` bytes). The directory is strictly Host-private control state segregated from the Agent workspace; Host-only `retained_lease_ids()` and `restore_persisted_lease(id)` provide discovery and reattachment entry points. Manual snapshot reattachment lacking original allocation evidence is never silently upgraded into persisted recovery.

Synchronous `exec` calls and interactive sessions lack durable execution identities: they are journaled as `untracked` prior to dispatch and cannot masquerade as recoverable tracked commands after an interruption. Once a synchronous `exec` returns cleanly, resource boundary checkpoints may resume. Lost provisioning confirmation leaves the lease in `PROVISIONING` with admission reserved; without a backend idempotent allocation-lookup contract, the state remains explicitly `unresolved` rather than triggering a duplicate `provision`.

This persistence flow has been verified against real CPU child processes kept alive by an in-memory backend fixture, not as cross-process persistence or fencing proof for production compute plugins. Formal research `resume` continues to reject in-flight training and inference jobs; backend persistence daemons, idempotent allocation lookup, release confirmation handshakes, and training/inference collection wiring remain future work.

## Training and Inference Service Execution Configuration

`TaskSpec.extra.service_execution` configures execution mode independently for `train` and `infer`:

```json
{
  "service_execution": {
    "train": {"mode": "tracked", "poll_interval_s": 1},
    "infer": {"mode": "tracked", "poll_interval_s": 1}
  }
}
```

`mode` must be either `sync` or `tracked` (defaulting to `sync`), and `poll_interval_s` must be finite and strictly greater than `0`. The Host validates configuration syntax and required backend methods at startup, and each service re-verifies capabilities prior to requesting resources. When `tracked` is unsupported by the target backend, execution is rejected outright rather than falling back to synchronous `exec`.

The `rjob` backend advertises `tracked_executions=true` whenever constructed with `enable_sshd=True` (its default), making `tracked` mode operational on that cluster. On 2026-11-23, a two-arm live test was conducted on a real single-GPU `trl` training run while severing the control host's SSH connection to the lease for 45 seconds: the `sync` arm lost the entire job, destroyed the lease, and lost even the failure cause; the `tracked` arm had 22 consecutive polling SSH connections killed yet completed all 400 training steps, retrieved all artifacts, and cleanly released the lease.

**Specify `tracked` in the run configuration for training runs—do not bake it into the task package**:
`task_setup.options.overrides.service_execution` merges per role over declarations in the task package (with the run configuration's keys taking precedence), so a role declaring `ready_timeout_s` in the task package does not lose that readiness window when a run overrides only `mode`. Why it belongs out of the task package: a single task package frequently hosts both harness-only and weights variants (e.g., `osworld_harness`, `wildclawbench_openclaw`), and baking `tracked` into the package would cause harness runs on backends lacking tracked execution—notably local `local-process`, used by test suites and external users—to fail startup validation.

`TrainService` library-plan/script execution and `InferService` share `ServiceExecutionPolicy`. Within a lease, the `service-command` identity is pinned: lost launch confirmations and transient observation errors only query the original command, and only a concrete `ExecResult` inside a `completed` observation proceeds to artifact collection. `failed` and `cancelled` states never fabricate results. Polling intervals are clamped by the original lease's remaining TTL without extending the lease; per-operation receipt capture reuses the frozen execution policy rather than re-reading potentially mutated configuration. Driver model-serving selection is unaffected.

CPU fixtures for SFT/DPO training plans and inference services verify single-execution guarantees, result/weight protocol artifacts, receipt capture, and transient observation recovery using explicit ML library doubles (not live ML frameworks or real model weights). This covers in-flight result collection within a live service process rather than cold cross-process recovery; durable binding between research operations and compute leases, background job reattachment wiring, and production backend retention remain incomplete, so `resume_running` remains unsupported. Training and inference operations now record digests of their original resource and command and verify original ownership during terminal recovery; for the binding schema and remaining end-to-end assembly gaps, see [Research Operation Recovery](RESEARCH_OPERATION_RECOVERY.md).

## Service Resource Access Scopes

The Host constructs isolated `ServiceComputeClient` instances for `train`, `infer`, and `env`; each operation's `ReceiptCapture` delegates to a dedicated access scope. The general Agent compute client cannot call `exec`, `put`/`get`, cancel, release, open sessions on, or read service-owned leases; likewise, a service cannot borrow leases belonging to another operation or raw Agent leases. The control plane retains permission checks, timeouts, billing, and supervisory lease reclamation without introducing any Host-side research decision loop.

`TaskSpec.extra.service_scopes` configures which lease roles each service is authorized to request, for example:

```json
{"service_scopes":{"train":{"roles":["train","infer"]},"custom-physics":{"roles":["env"]}}}
```

By default, `train`, `infer`, and `env` map exclusively to their matching single role. Custom service names may be declared, provided role assignments are pairwise disjoint and drawn strictly from the task's Agent-requestable role set—configuration cannot expand task-level privileges. Host-side plugins call `Gateway.service_compute(name)` to obtain their declared scoped client.

Scoped access objects never serialize across the Unified Gate (`AgentGate`), and knowing public `scope_id` or `owner` strings is insufficient to forge a valid client handle. Both `owner` and the initial permission digest are anchored in the `Ledger` prior to provisioning, preserved in checkpoints, and enforced on restore (which rejects removing or substituting the original `owner`). Host-only `rebind_service_compute` re-issues access while invalidating prior client handles; already-open sessions re-verify active authorization prior to every command, and new connections cannot reuse revoked grants. Deferred lease/session context managers continue operating through their scoped client interfaces.

This represents in-process API authorization within `PolicyGateway` rather than cross-process controller isolation on production backends; physical fencing, backend-side persistence, allocation/release confirmation handshakes, and formal resumption of running research operations remain pending acceptance. Read-only `OperationExecutionRecovery` preflight, original-resource `attach`, and service `collect` hooks also exist for observing and harvesting completed results without dispatching new commands, though they are not yet wired into the formal running-operation registry or native agent sessions. The Host-side operation registry now supports explicit `restore_running` with adapter-level original-result verification to seal terminal state for an existing `job_id`, but formal CLI entry points and native sessions do not yet wire this mode (see [Research Operation Recovery](RESEARCH_OPERATION_RECOVERY.md)).

## Verified Coverage and Next Steps

Conformance tests run against an explicit `TrackingBackend` fixture spawning real CPU child processes. They verify that after lost launch confirmation a new tracker observes the original command, transient observation errors preserve execution identity, and side-effect counter files prove at-most-once execution; mutated inputs, overlapping commands, wrong handles, backward transitions out of terminal states, unsupported capabilities, and Agent attempts to access Host service leases are all rejected. Checkpoints leak neither `argv` nor `env`, and Agent clients cannot export Host checkpoints.

Next steps require durable allocation-to-resource binding, backend `attach_resource` support, verification of original wall-clock bounds, permissions, budgets, and execution digests, and end-to-end result collection by `TrainService` and `InferService`. Handling interruptions prior to provisioning confirmation requires an idempotent backend allocation handshake rather than inferring execution success from path existence, PID presence, or cached local state. Managed Driver instances will likewise require independent recovery handling.
