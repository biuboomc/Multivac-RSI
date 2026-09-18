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

**Handover overlap exception (same RSI only):** while a previous-generation
`Role.DEPLOY` still occupies one GPU and the next-generation `DEPLOY` is
being provisioned, PolicyGateway may allow **2** concurrent GPUs. After the
previous generation is stopped (platform `handover_stop` → adapter destroy →
`rjob stop`), the ceiling returns to 1. A second GPU that is not this
handover, and any third GPU, are still rejected. `gpu>1` on one lease is
still rejected. The limit stays in PolicyGateway — not Kernel /
RecursiveSubject / the harness main loop.

Tests: `tests/test_resource_limits.py`, `tests/test_deploy_handover.py`.

### Authorized phase note (2026-09-18)

Dean authorized **GPU=1** real-rjob Harness smoke under these ceilings, still
**zero mounts**. Adapter `RjobRlaunchBackend.max_gpu_per_lease` default raised
**0→1** so Capabilities are honest; Gateway 1/1 remains the hard run limit.
Requesting `gpu=2` or a second concurrent occupying GPU must surface
`resource_limit` (never silent clamp). Evidence:
`artifacts/real-rjob-harness-smoke-gpu1/`.

### Default RSI directory (2026-09-18)

Dean set one default mount, only in `RjobRlaunchBackend`. The platform creates
a new child of `/mnt/shared-storage-user/chenguanxu/rsi/` and mounts that child
as `gpfs://gpfs1/chenguanxu/rsi/<new>:/workspace/mount_space`, with
`--custom-resources brainpp.cn/fuse=1`. The lease command has no mount
argument. The agent cannot choose the GPFS path. `test_mount`, the parent
`rsi` directory, and `/mnt/shared-storage-user/chenguanxu` stay refused. Other
mounts stay refused. Not a HOSTNAME or GPU-visibility probe, and not GPU>1.

### Deploy role remount (locked stage)

`Role.DEPLOY` is platform-owned (`Requester.HOST` only). AgentGate /
`Requester.AGENT` cannot request or release a deploy lease. The **first**
lease of an RSI may still create the platform directory
(`_create_platform_rsi_dir` / `_platform_rsi_mount`). A **second** machine of
the same RSI with role `deploy` remounts that existing directory at
`/workspace/mount_space` and must **not** mkdir a new child. Worker and infer
semantics are unchanged. Destination stays `/workspace/mount_space`.

### Generation record + handover stop

The platform tracks which generation exists, which is marked **served**
(platform write — not model self-report), and which generation the harness is
attached to (`GenerationRegistry`). Stopping the previous generation has
exactly one allowed path: `PolicyGateway.handover_stop` / `Host.handover_stop`,
which requires next generation marked served **and** harness attached to next;
then adapter `destroy` (default `rjob stop`, `delete_job_on_destroy` off). This
is not the model calling `lease.release` on the deploy lease. No vLLM wiring.


## Release is an adapter verb

The RSI core, AgentGate, and HarnessExecutor only call **release**. They do
not choose `rjob stop` vs `rjob delete`, GPU ceilings, or mount policy.
Swapping a backend swaps adapter configuration; cycle semantics stay
lease → wait → entry → connect → release.

`RjobRlaunchBackend.destroy` (the release implementation for registry `rjob`):

| Adapter flag | Default | Cluster argv |
|---|---|---|
| (neither) | **yes** | `rjob stop <job>` — workload stops, **job record remains** |
| `keep_job_on_destroy=True` | no | no `rjob` call (hold; needs group approval) |
| `delete_job_on_destroy=True` | **off** | `rjob delete <job>` — explicit purge only |

`keep_job_on_destroy=False` does **not** mean delete. The two flags are
mutually exclusive. GPU limits stay on `BudgetSpec` / `capabilities()` /
role policy; mounts stay refused by this adapter's capabilities. None of
that is wired into Kernel or RecursiveSubject.

CLI shape checked on `h-dev-new` with `rjob stop -h` and `rjob delete -h`
(2026-09-18, **help only** — no new job was submitted, and `stop` was not
run against a live job). Both commands take a positional job-name list.
`stop` also accepts optional `--force`; the adapter does **not** pass it.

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
| `rjob` | `RjobRlaunchBackend` | yes | real PJLab rjob; red-line: ai4good2_gpu, **gpu≤1** (handover overlap may hold 2), one platform RSI dir mount (deploy remounts existing; other mounts refused), ROLL_0722; `max_gpu_per_lease=1`; release = `rjob stop` (delete opt-in, default off) |
| `rjob-stub` | `RjobRlaunchBackend` (stubs) | **no** | caps-only checklist |
| `local` | `LocalProcessBackend` | yes | unit tests / offline |
