# Compute adapter contract (pluggable outer side)

The RSI core and AgentGate speak only **lease / wait / entry / connect / release**.
Concrete schedulers (mock-rjob, real rjob, local, docker, …) plug in behind
`ComputeBackend`. This document is the reusable contract; `RjobRlaunchBackend`
is the first *real* outer-side demonstration.

## Surface

| Op | Agent / CLI | Gateway | Backend |
|---|---|---|---|
| request | `rsiplat lease request` | AuthZ + capabilities check | `provision` |
| wait | `lease wait` | poll until READY | `status` |
| entry | `lease entry` | public `MachineEntry` only | optional `machine_entry` |
| connect | `lease connect` / `connect` | Session + denylist + ledger | `open_channel` → `SessionChannel` |
| exec/put/get | `lease exec/put/get` | sandboxed paths | `exec` / `copy_in` / `copy_out` |
| release | `lease release` | receipt + ledger | `destroy` |

## Hard rules

1. **Honest `capabilities()`** — declare only what you actually enforce. Unknown
   meters return `None` (never `0`). Missing network/mount/session support
   causes **rejection**, never silent downgrade to another backend.
2. **No silent medium fallback** — plan compile refuses stubs with
   `supports("lifecycle") is False` unless `allow_fallback=True`.
3. **Secrets stay in the adapter** — SSH keys, SATs, registry passwords never
   appear in `MachineEntry`, gate JSON, agent workspace, artifacts, or git.
4. **AuthZ** — AgentGate / `Requester.AGENT` cannot touch HEVAL/JUDGE leases;
   lease ops check requester ownership.
5. **Mounts are policy** — adapters must refuse host workspace / GPFS when they
   declare `read_only_mounts=False` / `read_write_mounts=False`.


## Resource ceilings (Host / PolicyGateway)

Unified run-level ceilings live on ``BudgetSpec`` (not a second config tree).
The gateway **rejects** over-limit requests — never silently clamps GPU or
concurrency. Backend ``capabilities().max_gpu_per_lease`` remains an additional
capability check.

| Field | Test default | Meaning |
|---|---|---|
| `max_gpu_per_lease` | **1** | Single `lease request` GPU ceiling |
| `max_concurrent_gpus` | **1** | Sum of `spec.gpu` over non-terminal occupying leases |
| `max_concurrent_leases` | 4 | Concurrent lease count (existing) |
| `lease_count` / `gpu_s` | (budget) | Run meters (existing) |

Reject code: `resource_limit`. Role `max_gpu` and backend caps still apply;
the effective ask must satisfy **all** layers.

Tests: `tests/test_resource_limits.py`.

### Authorized phase note (2026-09-18)

Dean authorized **GPU=1** real-rjob Harness smoke under these ceilings, still
**zero mounts**. Adapter `RjobRlaunchBackend.max_gpu_per_lease` default raised
**0→1** so Capabilities are honest; Gateway 1/1 remains the hard run limit.
Requesting `gpu=2` or a second concurrent occupying GPU must surface
`resource_limit` (never silent clamp). Evidence:
`artifacts/real-rjob-harness-smoke-gpu1/`.

## Session channel

If `sessions=True`, `open_channel` returns a `SessionChannel` (e.g.
`SshSessionChannel`). The gateway wraps it in `Session` (command denylist +
ledger). Interactive attach is **never** Host `bash -i`.

## Registering an adapter

```python
from rsiplat.compute.backends import register, get_backend
register("my-backend", MyBackend)
backend = get_backend("my-backend", **kwargs)
```

Canonical capability `name` should match `ExecutionMedium` /
`plan_compile` aliases (rjob → `rjob-rlaunch`).

## Reference implementations

| Registry id | Class | Lifecycle | Notes |
|---|---|---|---|
| `mock-rjob` | `MockRjobBackend` | yes | local staging; `protocol=local` |
| `rjob` | `RjobRlaunchBackend` | yes | real PJLab rjob; red-line: ai4good2_gpu, **gpu≤1**, zero mounts, ROLL_0722; `max_gpu_per_lease=1` |
| `rjob-stub` | `RjobRlaunchBackend` (stubs) | **no** | caps-only checklist |
| `local` | `LocalProcessBackend` | yes | unit tests / offline |
