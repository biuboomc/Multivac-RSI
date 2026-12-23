# Architecture Notes

> Historical design snapshot. `InnerLoop` and legacy compatibility APIs mentioned here have since been removed; for current authoritative component responsibilities, see
> [Platform Architecture](PLATFORM_ARCHITECTURE.md) and [Repository Restructuring](REPOSITORY_RESTRUCTURING.md).

This document covers only the scope implemented in this repository: the inner-loop agent-visible layer and the compute compatibility layer. For the full 27-component decomposition and outer-loop design, see the upstream design documents.

For the current v1 RSI kernel abstraction, see `RSI_CORE.md`: during initialization, the agent reorganizes pre-existing resources inside a provisioned working container, and subsequently iterates through "execute -> test/observe -> brainstorm/reflect/improvement plan".
For the compatibility-layer protocol, see `COMPATIBILITY_PROTOCOL.md`; it declares only concrete environment capabilities and visible objectives while supplying a working container, without prescribing how the agent structures its own logging, testing, or workflow.

> **Phase 7 note:** `ArtifactStore` / `Archive` / `Ledger` are **host-owned optional** services. They remain available on `Host` for compatibility; they are not RSI-kernel requirements. Old paths are kept until agent-in-container e2e is solid. Adapter pointers: `docs/ADAPTER_EXAMPLES.md`.

## 1. Design methodology

First list everything an agent needs, then assign ownership item by item:

- **H (human)**: Task Spec, hidden evaluation splits, audit rules, secrets, container images, GPU models, etc.—authored in `TaskSpec`, while the agent sees only `AgentTaskView`.
- **A (agent)**: Task payload, success criteria, curriculum, and inner-verifier definitions—corresponding to `env.exec`, `verify.register`, and parent-node selection (the sampler is merely a tool).
- **X (agent decides content; host executes, verifies, and records)**: Turned directly into typed interfaces—`archive.submit`, `verify.run`, `train`, `infer`, `env.exec`, `compute.request`, `feedback.last`, `budget.remaining`, and `archive.rollback`.
- **C (configurable experimental variables)**: `FeedbackGranularity`, `ComputeMode`, GPU ceilings and network modes in the `role -> policy` table, etc.

## 2. Where the two boundaries live in code

| Boundary | Enforcement point | Mechanism |
|---|---|---|
| Execution | `LeaseSpec` dataclass | Contains no `network`, `mounts`, `env`, or `privileged` fields, so the agent cannot express those requests |
| Execution | `PolicyGateway.request` | When `requester=AGENT`, `role` must be in `agent_requestable`; `GPU <= role` ceiling; concurrency and total-count quotas enforced; secrets injected from `SecretStore` |
| Execution | `Capabilities.unsupported` | Backend capabilities fail to satisfy policy -> `REJECTED(code=capability)`, never downgraded |
| Execution | `PolicyGateway._merge_env` | Agent `env` cannot override policy `env`; prefixes such as `MULTIVAC_RSI_*`, `OPENAI_*`, `AWS_*`, and `SSH_*` are stripped outright |
| Execution | `Session._check` | Worker session command denylist checked across the full line, every token, and every pipeline/compound segment; recorded in the ledger before execution |
| Execution | `ArtifactClient` | Agent receives only `ArtifactRef`; `resolve()` is not exposed; `add_path` is confined to the workspace |
| Information | `TaskSpec.agent_view` | Strips `hidden`, `roles`, and audit configuration |
| Information | `Archive._project` | `outer_score` visible only under `AGGREGATE` / `PER_ITEM`, `outer_per_item` visible only under `PER_ITEM`, and `verdict_reason` never visible |
| Information | `FeedbackChannel._project` | Projects the same host data according to configured granularity; `BIT` is a true 1-bit comparison relative to "previous best" |

## 3. Lease lifecycle

```
REQUESTED ─► QUEUED ─► PROVISIONING ─► READY ⇄ RUNNING ─► COLLECTING ─► RELEASED
    │           │            │            │        │
    ▼           ▼            ▼            ▼        ▼
 REJECTED   TIMEOUT/     FAILED/       TIMEOUT / FAILED / KILLED
            KILLED/      TIMEOUT/
            FAILED       KILLED
```

- `LeaseRecord.durations()` computes `(queued_s, provisioning_s, held_s)` from the state transition history, where `held_s` spans from entering `READY` to reaching a terminal state.
- `Budget.charge_lease(receipt)`: when `infra_failure=True`, records `INFRA_FAILURE, charged=False` without deducting GPU-seconds; otherwise deducts `held_s * gpu`.
- `PolicyGateway.sweep()` runs periodically: leases exceeding timeout after `READY` transition to `TIMEOUT` (charged); `WORKER` leases idle longer than `idle_gpu_release_s` transition to `KILLED` (charged). Idle time prefers the backend's `usage().gpu_idle_s`, falling back to time elapsed without session commands when unmeasured by the backend.

## 4. Compatibility-layer contract

See the module docstring in `src/multivac_rsi/compute/backend.py`. Key rules:

1. `capabilities()` must be honest; the gateway rejects mismatches rather than adapting requests.
2. `provision(ResolvedLease)` receives the merged result of `spec + policy`; the adapter must enforce every policy field it claims to support and must never add mounts, network access, or environment variables on its own.
3. `copy_out` raises `FileNotFoundError` when a requested path is missing (an agent error; the lease remains `READY`); only infrastructure failures raise `BackendError` (transitioning the lease to `FAILED`, uncharged).
4. `usage()` returns `None` for any unmeasured quantity.
5. Interactive sessions are optional: a `SessionChannel` returned by `open_channel` is handed to the agent strictly after wrapping in `Session`; credentials never leave the adapter.

Implemented backends live under `compute/backends/` (`local`, `docker`, `rjob_rlaunch`); unimplemented scheduler families provide no placeholder classes and are rejected outright during plan compilation.

## 5. Mapping to "leakage points" in the design document

| Leakage point | Handling |
|---|---|
| GPU model affects results | Empty intersection between `RolePolicySpec.gpu_types` and `Capabilities.gpu_types` -> rejected |
| Uneven network isolation strength | Three-tier `NetworkMode`; backend declares supported modes, and any policy requirement outside that set -> rejected |
| Queue wait time | Declared via `may_queue`; `QUEUED` / `PROVISIONING` durations are recorded but not charged |
| Upload-only storage | Declared via `read_write_mounts=False`; roles requiring read-write mounts are rejected |
| Containerless training API | `TrainingApiBackend` serves only `TRAIN` / `INFER`, `exec` accepts only the allowed verb set, and `gpu_s=None` |
| Preemption | `status()` returning `PREEMPTED` -> gateway transitions lease to `FAILED`, uncharged |
| Interactive worker privilege escalation | Session denylist + per-command ledger + outbound `ssh`/`scp` refusal + idle-GPU reclamation + artifacts hashed into store via `get()` |
