# Compute adapter contract (pluggable outer side)

The RSI core and AgentGate speak only **lease / wait / entry / connect / release**.
Concrete schedulers (mock-rjob, real rjob, local, docker, …) plug in behind
`ComputeBackend`. This document is the reusable contract; `RjobRlaunchBackend`
is the first *real* outer-side demonstration.

## Surface

For physical or stateful environments, `EnvironmentAdapterBridge` validates
and delegates an existing object that implements `reset`, `observe`, `act`,
`snapshot`, `restore` and `close`. This keeps simulator, browser, robot and
device-specific code outside the RSI kernel.

`AdapterRegistry.validate(kind, adapter)` performs the same fail-fast method
check for compute, environment, evaluation, artifact and serving adapters.
Registration remains explicit; the registry never imports an arbitrary user
module just because it appears in a task manifest. Hosts that want packaged
third-party adapters may explicitly call `AdapterRegistry.load_entry_points()`
for the `multivac_rsi.adapters` group. Entry-point names use `kind/name`, and the
loaded factory still passes the same contract validation before use.

`HarnessAdapterBridge` supplies the AgentHarness surface expected by the
runtime—`workspace`, `tools`, `session`, `run_turn`, and `resume`—around older
open-source harnesses that only expose `start`, `stop`, and `run_turn`.

`ModelServingAdapterBridge` provides the same validation/delegation pattern for
deploy, health, infer, handover and stop, so vLLM, SGLang, a hosted endpoint or
a physical serving controller can be selected by configuration.

`SourceCandidateAdapter` is the shared source-patch boundary for solver/code
tasks. It validates entrypoint, UTF-8 Python syntax, size, forbidden imports
and required symbols, then freezes the bytes through `ArtifactStore` with a
SHA-256 receipt. The task evaluator still owns benchmark semantics.

| Op | Agent / CLI | Gateway | Backend |
|---|---|---|---|
| request | `multivac-rsi lease request` | AuthZ + capabilities check | `provision` |
| wait | `lease wait` | poll until READY | `status` |
| entry | `lease entry` | public `MachineEntry` only | optional `machine_entry` |
| connect | `lease connect` / `connect` | Session + denylist + ledger | `open_channel` → `SessionChannel` |
| exec/put/get | `lease exec/put/get` | sandboxed paths | `exec` / `copy_in` / `copy_out` |
| release | `lease release` | receipt + ledger | `destroy` |

## Hard rules

1. **Honest `capabilities()`** — declare only what you actually enforce. Unknown
   meters return `None` (never `0`). Missing network/mount/session support
   causes **rejection**, never silent downgrade to another backend.
2. **No silent medium fallback** — plan compile refuses a backend with
   `supports("lifecycle") is False` unless `allow_fallback=True`.
3. **Secrets stay in the adapter** — SSH keys, SATs, registry passwords never
   appear in `MachineEntry`, gate JSON, agent workspace, artifacts, or git.
4. **AuthZ** — AgentGate / `Requester.AGENT` cannot touch HEVAL/JUDGE leases;
   lease ops check requester ownership.
5. **Mounts are policy** — adapters must refuse host workspace / GPFS when they
   declare `read_only_mounts=False` / `read_write_mounts=False`.


## Resource ceilings (Host / PolicyGateway)

For offline libraries requiring local TCP IPC, rjob has an opt-in
`offline_loopback=true` with `enforce_network_policy=true`. It declares
`capabilities().offline_loopback`, adds only the namespace bootstrap NET_ADMIN
capability for offline leases, enables lo in the new namespace, and then clears
research-process capabilities through the existing boundary. Open-network
leases do not receive this added capability. No external interface or route is
created; a setup failure refuses execution. Default offline behavior is retained.
This backend setting is not an Agent LeaseSpec field. Actual CPU/library-cache
and localhost/no-external-route evidence is retained in
`docs/evidence/2026-10-09-offline-loopback-real-worker.json`; it does not establish
GPU/model or general adversarial isolation acceptance.

Unified run-level ceilings live on ``BudgetSpec`` (not a second config tree).
The gateway **rejects** over-limit requests — never silently clamps GPU or
concurrency. Backend ``capabilities().max_gpu_per_lease`` remains an additional
capability check.

| Field | Test default | Meaning |
|---|---|---|
| `max_gpu_per_lease` | **1** | Single `lease request` GPU ceiling |
| `max_concurrent_gpus` | **4** | Sum of `spec.gpu` over non-terminal occupying leases (Dean 2026-09-19) |
| `max_cpu_per_lease` | none | Single `lease request` CPU ceiling (`null` sets none) |
| `max_concurrent_leases` | 4 | Concurrent lease count (existing) |
| `max_concurrent_weight_sets` | **3** | Weight-set directories the run keeps on disk at once, counted by inode |
| `lease_count` / `gpu_s` | (budget) | Run meters (existing) |

`max_concurrent_weight_sets` is held at `train.submit`, not in the gateway: the
run gives up its own unprotected weight products first and the submission is
refused only when none of the rest may be given up, naming each holder. What it
keeps is the newest candidate no evaluation has settled on, the selected one,
the current best, a reference arm, anything an evaluation or a deployment lease
still holds, the base it trains from, and any base snapshot; a generation none
of those hold is given up. Measured at the default of three: thirty training
rounds of thirty admitted, with scores rising and with scores falling. A run
gives up only products of its own -- a child run's are counted and left to the
child's own guard -- and a run asked for a candidate the budget removed is told
so by name, in the process that removed it and after a resume.

The default is also the working set a run that trains holds at a submission:
the base it adopted, the current best candidate and the newest one
(`multivac_rsi.weight_sets.WEIGHT_WORKING_SET`). A configuration that trains
and declares less is refused when it is checked, naming that number, and so is
a child that cannot be carved it. The reference arm every weights
configuration declares is the training base's own bytes, so with an
`artifact_object_store` the two snapshots are hard links to one payload and
count as one set; without one they are two, and a run that trains then needs
four.

So there is nothing left over to divide, and **a run that puts another run
below it declares a larger ceiling**: a child's bound is its parent's ceiling
less what the parent's subtree holds outside that child, counting a set shared
across that line once. Measured in the two-layer weights shape: at four, with
the upper layer holding one set, the lower run is carved three and completes
thirty rounds of thirty in both score directions, with the whole tree never
above four.

A resume does not re-resolve what the budget released. Every verification a
restart runs over retained weight bytes reads the run's own eviction ledger
first, and treats an artifact that ledger names, and that is not on disk, as
released rather than as missing: the research preflight's retained terminal
operations and their manifest inputs, the evaluation handoff registry it
rebuilds from them, and the Broker's own retained checkpoint. A retained
terminal operation is restored with that output recorded as released
(`outputs_given_up`), and asking for it -- including through `base_job_id` --
is refused by the budget's name. A missing output nobody recorded, or one whose
digest, size or path differs from the seal, still refuses the restart; the
ledger excuses "gone", never "different". Measured end to end: a run that
reached its ceiling over three generations resumes through
`run_from_config(resume=...)` in the default `terminal` mode and trains a
fourth, where before it stopped in the preflight with a bare missing-file
error naming neither the budget nor the row that recorded it.

Reject code: `resource_limit`. Role `max_gpu` and backend caps still apply;
the effective ask must satisfy **all** layers.

**Policy (Dean 2026-09-19):** `max_gpu_per_lease=1`, `max_concurrent_gpus=4`
by default. Prefer few GPUs in normal operation; Host may hold multiple
`Role.DEPLOY` leases for handover (overlap of 2 is the common case) up to the
run's ceiling. Agent still cannot request or release deploy. Limits stay in
PolicyGateway — not Kernel / RecursiveSubject / the harness main loop.

**Platform ceiling (user rule, 2026-11-19): at most eight single GPUs per run.**
`multivac_rsi.spec.PLATFORM_MAX_CONCURRENT_GPUS = 8` is a platform limit on one
run, not a site value, and the one place the number lives.
`max_concurrent_gpus` above it is refused where the budget is read, so a task
package declaring more fails the check-only launch; with
`max_concurrent_eval_gpus` the two sum to at most it, the work side counted
at the `max(max_concurrent_gpus, 2)` the deploy handover allows (so
`max_concurrent_gpus=1` with `max_concurrent_eval_gpus=7` is refused: the
handover would make it 2 + 7 = 9); and the gateway's
one-scoring-GPU-past-the-ceiling allowance (a single 1-GPU `heval` lease)
never passes it. A run at the default of 4 therefore may take that one
scoring GPU as the fifth (before, the gateway wrote its own 4 and gave none).

**Overlap exception when concurrent is deliberately lowered:** if a run sets
`max_concurrent_gpus=1`, same-RSI deploy→deploy overlap may briefly raise
the effective ceiling to `max(conc, 2)`. With the default concurrent=4 this
exception is usually a no-op. `gpu>1` on one lease is still rejected.

Tests: `tests/test_resource_limits.py`, `tests/test_deploy_handover.py`.

### Authorized phase note (2026-09-18 / 2026-09-19)

Dean authorized **GPU=1** real-rjob Harness smoke under per-lease=1 (still
**zero mounts** for that smoke). Adapter `RjobRlaunchBackend.max_gpu_per_lease`
default raised **0→1** so Capabilities are honest. Gateway concurrent ceiling
is now **4** (2026-09-19); requesting `gpu=2` on one lease or a 5th concurrent
GPU must surface `resource_limit` (never silent clamp). Evidence (gpu1 smoke):
`artifacts/real-rjob-harness-smoke-gpu1/`.

### Default RSI directory (2026-09-18)

Dean set one default mount, only in `RjobRlaunchBackend`. The platform creates
a new child of `/mnt/shared-storage-user/account/rsi/` and mounts that child
as `gpfs://gpfs1/account/rsi/<new>:/workspace/mount_space`, with
`--custom-resources brainpp.cn/fuse=1`. The lease command has no mount
argument. The agent cannot choose the GPFS path. `test_mount`, the parent
`rsi` directory, and `/mnt/shared-storage-user/account` stay refused. Other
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
(platform write — not model self-report), which generation the harness is
attached to, and the health-checked `serve_url` (`GenerationRegistry`).
Stopping the previous generation has exactly one allowed path:
`PolicyGateway.handover_stop` / `Host.handover_stop`, which requires next
generation marked served **and** harness attached to next; then adapter
`destroy` (default `rjob stop`, `delete_job_on_destroy` off). This is not the
model calling `lease.release` on the deploy lease.

### Host model copy + vLLM serve (locked stage)

Host orchestration (`Host.copy_base_model_into`, `Host.request_deploy`,
`Host.launch_vllm_serve`, `Host.mark_generation_served`):

1. Copy base weights **from an explicit source** (`source=` or env
   `RSI_BASE_MODEL_SOURCE`) **into** `allocate_weight_dir` →
   `/workspace/mount_space/self/<generation>/` (Host-side `shutil.copytree`
   only). There is **no** platform MiniCPM default; smokes/docs may show
   `/mnt/shared-storage-user/account/rsi/models/models--openbmb--MiniCPM5-2B`
   as an **example** only. Do **not** mount the parent `rsi/models` tree; the
   agent never sees the parent.
2. Deploy image must be passed explicitly (`image=` or env `RSI_DEPLOY_IMAGE`).
   Example used in smokes (not a welded platform default):
   `registry.example/project-gpu/account_image:ROLL_0722`.
3. Start vLLM on the deploy worker (`python -m vllm.entrypoints.openai.api_server`
   by default; argv injectable). Health-check `GET /v1/models` or `/health`
   (injectable URL opener) **before** `mark_served`; record `serve_url` on the
   generation.
4. The configured run path binds a served generation as the Agent's Driver
   through a managed model service (`driver_service`, whose backend is not
   fixed to vLLM -- see [managed model services](MANAGED_DRIVER_SERVICES.md));
   the Agent reaches it only through the budgeted Driver proxy. Self-iteration
   (`self_iteration.subject: driver_weights`) checks that the service serves
   the generation model and marks it served / harness attached.
5. Handover: within one run each generation is a configured session in
   `generations/gen<k>`; the next generation deploys the promoted checkpoint
   and the previous deploy lease is released when its generation closes.
   `gateway.handover_stop` remains for an overlapping second deploy of the
   same RSI id (stop, not delete). See `docs/HARNESS_SELF_IMPROVEMENT.md` §9.

Helpers live in `multivac_rsi.serve`. Unit tests mock adapter/session/exec; no real
GPU or docker required. Real rjob smoke remains a later step.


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

CLI shape checked on `control-host` with `rjob stop -h` and `rjob delete -h`
(2026-09-18, **help only** — no new job was submitted, and `stop` was not
run against a live job). Both commands take a positional job-name list.
`stop` also accepts optional `--force`; the adapter does **not** pass it.

## Session channel

If `sessions=True`, `open_channel` returns a `SessionChannel` (e.g.
`SshSessionChannel`). The gateway wraps it in `Session` (command denylist +
ledger). Interactive attach is **never** Host `bash -i`.

## Registering an adapter

```python
from multivac_rsi.compute.backends import register, get_backend
register("my-backend", MyBackend)
backend = get_backend("my-backend", **kwargs)
```

Canonical capability `name` should match `ExecutionMedium` /
`plan_compile` aliases (rjob → `rjob-rlaunch`).

## Reference implementations

| Registry id | Class | Lifecycle | Notes |
|---|---|---|---|
| `mock-rjob` | `MockRjobBackend` | yes | local staging; `protocol=local` |
| `rjob` | `RjobRlaunchBackend` | yes | real PJLab rjob; charged group, image, SSH gateway/namespace/user and GPFS mapping are required options from the site profile (no defaults); red-line: **gpu≤1 per lease** (Gateway concurrent default 4; Host may hold multiple deploys for handover), one platform RSI dir mount (deploy remounts existing; other mounts refused); `max_gpu_per_lease=1`; release = `rjob stop` (delete opt-in, default off) |
| `local` | `LocalProcessBackend` | yes | unit tests / offline |

## Configured resource template addendum

Trusted plugins can compile launch resource templates via
`LeaseSpec.from_config(configuration, timeout_s=..., label=..., rsi_id=...)`.
The configuration declares `role` / `image` along with resources such as GPU,
CPU, memory, and disk; request deadline, label, and RSI identity are bound by
the caller and cannot be overridden by resource configuration. Numeric values
must satisfy type, range, and finiteness checks. Policy fields such as
`network`, `privileged`, and `host_path` are rejected; isolation and
permissions for a role are still derived by the Gateway from `TaskSpec`. This
method does not inspect task, model, or compute backend names.

AI4AI's `replay_leases` uses this contract to compile `TRAIN` and `HEVAL`
separately, and the resource settings enter the evaluation fingerprint. Its
single-GPU and fixed-role requirements belong to the task plugin; the public
`LeaseSpec` continues to support other roles and GPU counts.
