# PJLab Compatibility Layer Adapter Design

This document maps local `pjlab-rjob` and `pjlab-sandbox-ops` workflows onto `multivac_rsi.compute.backend.ComputeBackend` in the Python package `multivac_rsi`. The objective is for the Multivac-RSI core to see only a unified work container and execution results, while all command, lifecycle, and file-transfer details of `rjob` and Brainbox/OpenSandbox remain encapsulated inside the adapter.

## Adapter Boundary

```text
Multivac-RSI Core / WorkContainer
          │ ComputeBackend
          ▼
PJLab Adapter
  ├─ rjob/rlaunch adapter
  └─ Brainbox/OpenSandbox adapter
          │
          ▼
Live job / replica / sandbox instance
```

The adapter must run on a Linux control host with access to the corresponding control plane. The `rjob` adapter typically runs on `control-host`, operating the H cluster via `rjob submit/get/logs/events/exec/stop` (`rjob delete` is not the default release action); never allow a Windows agent process to concatenate raw `rjob` shell commands directly. Use base64 encoding or file uploads for multi-line remote scripts to avoid PowerShell, CRLF, and nested shell-quoting issues.

**Isolation takes precedence over mount convenience.** Never expose the agent's live workspace, host directories, or shared GPFS root directly to `rjob` via `--mount`. The compatibility layer must establish a per-lease isolated staging area or object-storage boundary and copy in only the inputs explicitly selected by the agent; outputs must likewise pass through controlled export and cryptographic hash verification. If a cluster can only provide mounts that cannot be isolated, declare that mount capability unsupported rather than lowering the isolation boundary for operational convenience.

## `rjob` / `rlaunch` Mapping

### Capability Declaration

`capabilities()` must derive from actual cluster configuration rather than guessing from incoming requests. Recommended initial declaration:

```text
name                 = rjob-rlaunch
max_gpu_per_lease    = cluster-confirmed upper limit
gpu_types            = set of GPU models actually requestable on the cluster
network_modes        = WHITELIST / OPEN (do not declare NONE without true network-none isolation)
read_only_mounts     = true (when --mount supports read-only bind mounts)
read_write_mounts    = true (when GPFS per-lease staging is writable)
sessions             = true (only when --enable-sshd is active and SSH channels route through the adapter)
exclusive            = true only when the scheduler guarantees exclusive allocation
measures_gpu_time    = true only when reliable metrics/billing records exist
measures_gpu_idle    = true only when nvidia-smi/DCGM is continuously sampled
may_queue            = true
may_preempt          = true
supports_pools       = true (when gpu pool maps cleanly to cluster/quotatype)
```

Return `false` or `None` for any capability that cannot be proven so that the Unified Gate (`Agent Gate`) rejects unsatisfiable leases upfront instead of silently degrading guarantees.

### `ComputeBackend` Method Mapping

| Method | `rjob` Implementation | Operational Notes |
|---|---|---|
| `provision` | Generate a unique job name, execute `rjob submit`, and map `image`/`gpu`/`cpu`/`memory`/`timeout`/`env` to CLI arguments | Never mount the live workspace or shared GPFS root; permit only adapter-created per-lease isolated staging directories, enforcing read-only or read-write access per policy |
| `status` | Run `rjob get <name>` and parse `Pending`/`Running`/`Succeeded`/`Failed` | `get` is the single source of truth for job state; do not treat missing log streams during early startup as job failure |
| `exec` | Run `rjob exec <replica> -- argv`, or direct-pod SSH using keys held exclusively inside the adapter | Execute and account for each command individually; on timeout, terminate the remote command and return `timed_out` |
| `copy_in` | Copy agent-selected inputs into lease `/job` via isolated staging or a controlled upload channel | Never send binary payloads over text pipes; the adapter must validate that destination paths do not escape `/job`; never expose the host workspace as a live mount |
| `copy_out` | Export from lease `/job` into an isolated collection area before handing off to the host artifact store | Perform path validation and hash verification before export; raise `FileNotFoundError` when the source path is missing, and raise `BackendError` strictly for infrastructure failures |
| `logs` | Run `rjob logs <name> --tail/--since` or stream from log files | Empty logs during initial job startup are normal; query `status` first before concluding a job failed |
| `usage` | Query pod metrics API; sample GPU idle time via `nvidia-smi` or DCGM where available | Return `None` when reliable measurements are unavailable—never report unknown metrics as `0` |
| `destroy` | Default to `rjob stop <name>` (stops workload while **preserving job records**); run `rjob delete <name>` only when adapter `delete_job_on_destroy=True` (disabled by default); skip calling `rjob` when `keep_job_on_destroy=True` | The Multivac-RSI subject sees only `lease`/`release`. Switching backends changes only adapter configuration while Unified Loop semantics stay invariant. `keep_job_on_destroy=False` **no longer** implies `delete`. GPU caps and zero-mount rules live in the compatibility layer (`ResourceLimits` / `Capabilities` / role policy), not in the Kernel |
| `open_channel` | After `--enable-sshd`, establish direct-pod SSH with keys retained strictly inside the adapter | The `Session` layer continues enforcing command denylists, per-command ledger accounting, and idle-GPU reclamation; raw SSH keys must never be returned to the agent |

### Lifecycle and Error Classification

```text
REQUESTED → QUEUED → PROVISIONING → READY → RUNNING
                                      │
                                      ├─ scheduler preemption → FAILED(infra)
                                      ├─ wall timeout          → TIMEOUT(charged)
                                      └─ explicit release      → RELEASED
```

`rjob get` failures, scheduler outages, preemption, credential errors, or control-plane unavailability classify as `BackendError` / `INFRA_FAILURE` and must not deduct from the agent's GPU budget. User code failures, missing file paths, and non-zero command exit codes are preserved as `ExecResult` or `FileNotFoundError`.

## Brainbox / OpenSandbox Mapping

The sandbox workflow splits into two distinct resource objects: an immutable `Environment` and a runnable `Sandbox` instance. The adapter must track both IDs internally; if a creation response is lost, it must reconcile by listing against the unique name before deciding whether to retry, rather than blindly creating duplicate instances.

### Capability Declaration

Recommended conservative initial declaration:

```text
network_modes     = OPEN / WHITELIST (confirmed against provider/project configuration)
read_only_mounts  = false (unless explicitly supported by the provider)
read_write_mounts = false (a file transfer API does not equate to a host mount)
sessions          = false, or a pseudo-session executing one command per exec call
exclusive         = false (whenever exclusive GPU/host tenancy cannot be guaranteed)
measures_gpu_time = false (when the provider exposes no GPU billing field)
gpu_idle          = false
may_queue         = true
may_preempt       = true
```

### Method Mapping

| Method | Sandbox Implementation | Operational Notes |
|---|---|---|
| `provision` | `sandboxctl sandbox create --image ... --name ... --cpu ... --memory ... --lifecycle-minutes ...` | `Environment` settings (`image`, `entrypoint`, `resources`, `ports`, `volumes`) are immutable; use a deterministic hash/name to reuse exact-match `Environment` objects |
| `status` | `sandboxctl sandbox status --id ...` | Distinguish creation, queuing, `Running`, command failures, and application failures; an HTTP/API success response does not mean the workload succeeded |
| `exec` | `sandboxctl sandbox exec --id ... --command ... --command-timeout ...` | Default entrypoint is a bounded `sleep <N>` (`N` derived from lifecycle duration and optionally capped by `placeholder_max_s`); command timeouts must map to `ExecResult.timed_out` |
| `copy_in` | `sandbox upload` (`write` may be used for small text files) | Route binaries through `upload`; archive directories locally before uploading |
| `copy_out` | `sandbox download` | Download to a temporary file and replace atomically before handing off to the artifact store for hash verification |
| `logs` | Provider log endpoint, or agent-managed log files inside the sandbox retrieved via `download` | Do not assume `rjob` streaming log semantics; when streaming logs are unavailable, return an empty iterator and rely on `status`/`exec` results |
| `usage` | Provider billing/usage API | Typically provides wall-clock time only; return `None` for `gpu_s` and `gpu_idle_s` |
| `destroy` | Default to `sandbox stop` to preserve audit records; permanent deletion requires an explicit `delete` option | `stop` is the default cleanup action—never treat `delete` as an ordinary lease release |
| `open_channel` | Persistent shells are generally not provided; each `run()` invokes `sandbox exec` independently | Declare `sessions=true` only when the provider explicitly guarantees persistent interactive channels |

### Sandbox Lifecycle

```text
Environment ensure/create
        ↓
Sandbox create (202)
        ↓
wait Running
        ↓
exec / upload / download
        ↓
renew (when needed; rotates access token)
        ↓
stop (default)
```

Calling `renew` issues a fresh SAT / access token. The adapter must discard the old token and reconnect command and file clients; no token may ever be written to logs, manifests, or `ArtifactRef` metadata.

## Work Container Selection

Use the two backend families for the physical execution blocks best suited to each:

```text
rjob/rlaunch:
  Long-running GPU training and cluster-scheduled execution blocks; GPFS serves
  strictly as isolated per-lease staging, never as a direct mount of the live workspace

Brainbox/OpenSandbox:
  Initialization work containers, CPU toolchains, short tasks, lightweight tests,
  and reusable environments

Local backend:
  Unit testing and offline development; explicitly labeled dev-open with no isolation claim
```

A multi-stage Multivac-RSI Unified Loop compiles down as follows:

```text
Initialization         → Isolated Sandbox instance
Training execution     → Isolated rjob job/replica
Testing / observation  → Sandbox or dedicated rjob inference job
Diagnosis / refinement → Agent work container + code/model candidates

Data boundary:
  real workspace → controlled export → per-lease staging → isolated unit
  isolated unit  → hash-checked export → artifact/result boundary
```

The compatibility layer must not leak these four physical placement choices into the Multivac-RSI core; the core simply requests a work container and executable tool entry points.

## Agent-Built Images and Docker Capabilities

Enabling custom environments never means handing the host Docker socket to the agent. Instead, the compatibility layer exposes three independently declarable capabilities:

```text
image.build       Agent supplies a Dockerfile/context to build an isolated image
container.run     Agent runs its custom-built child container inside an isolated runtime
image.push        Host/adapter pushes the image to a controlled registry using host-held credentials
```

`image.build` does not imply `container.run`. A deployment may provide rootless BuildKit/Buildah/Kaniko builds without nested Docker execution, or provide a Sandbox that runs pre-built images without building them. All three capabilities must appear independently in the capability catalog.

Security boundaries:

- Never mount the host `/var/run/docker.sock`, live workspace, shared GPFS root, or registry passwords into agent containers.
- Build contexts come exclusively from an isolated directory inside the agent work container or a controlled upload stream; build outputs return as an immutable image digest.
- Registry credentials stay exclusively on the host or in a trusted registry sidecar; the agent receives only the image reference.
- Networking, mounts, privileges, and resource limits of child containers remain governed by compatibility-layer policy; instructions inside a `Dockerfile` cannot escalate privileges.
- Image builds and container runs use ephemeral per-lease storage, cleaning up layer caches and containers when the lease ends.

On the `rjob` side, prefer pre-built builder images equipped with rootless BuildKit or Buildah. Only when Docker-in-Docker or KVM is genuinely required should `--privileged true` and `--enable-sshd` be used inside a dedicated isolated pool—with zero live-environment mounts, isolated internal daemon storage, and outbound networking disabled by default.

On the Sandbox side, nested Docker is not assumed by default. When a provider has no native image builder, declare `image.build=false`, build the image via a dedicated isolated builder job, and then instantiate the Sandbox from the resulting image digest.

```text
Agent work container: authors Dockerfile and build context
        ↓ controlled upload
Isolated builder: builds image and returns digest
        ↓ controlled registry push (optional)
rjob / Sandbox runtime: runs image for evaluation or testing
```

## Mock Compatibility Layer (For Local Practice and Testing)

Before live `rjob` / `sandboxctl` adapters are deployed, use the local mock backends to exercise lease lifecycles and isolation rules (**without** invoking real cluster CLIs):

- `MockRjobBackend` (registry name: `mock-rjob`)
- `MockOpenSandboxBackend` (registry name: `mock-sandbox`)

See `docs/MOCK_PJLAB.md` for details and `scripts/mock-pjlab-smoke.sh` for the smoke-test script. `RjobRlaunchBackend` and `HarborSandboxBackend` in the stubs module deliberately keep `supports("lifecycle") is False` so capability-declaration and plan-compilation rejection tests remain covered.

## Implementation Sequence

1. Implement a unified `CommandTransport` that normalizes `control-host` SSH, `rjob` CLI, and `sandboxctl` CLI invocations into `(exit_code, stdout, stderr, timed_out)`.
2. Implement `rjob` `provision`/`status`/`exec`/`destroy`, covering 0-GPU and single-node GPU leases first.
3. Add per-lease GPFS staging `copy_in`/`copy_out`, followed by `usage` (returning `None` whenever reliable measurement is unavailable).
4. Implement Sandbox `Environment`/`Sandbox` reconciliation, `exec`, `upload`/`download`, and `stop`.
5. Add standalone image builder and runtime capabilities, starting with rootless builders before considering dedicated Docker-in-`rjob` builders.
6. Wire both adapters into `CompatibilityLayer.open_work_container()`, keeping `WorkContainerSpec` focused purely on resource shape.
7. Validate state transitions, timeouts, path traversal checks, reclamation, and capability rejections under a shared backend conformance test suite, supplemented by image-digest, registry-credential, and privileged-boundary tests.
8. Implement the persistent agent runner last; do not burden the first adapter revision with agent protocol handling, internal evaluation logic, or reflection loops.

## Security and Operational Rules

- Execute `rjob` commands on `control-host`; never leak P-cluster Slurm assumptions into the H-cluster adapter.
- Persist job and sandbox IDs inside the adapter, never exposing SSH keys, SAT tokens, or registry passwords to the agent.
- Whenever a creation request returns an indeterminate outcome, reconcile against the unique resource name before deciding whether to retry.
- Normal lease release on `rjob` executes `rjob stop` (preserving job records). Permanent `rjob delete` runs only when `delete_job_on_destroy` is explicitly enabled on the adapter (disabled by default). On 2026-09-18, only `rjob stop -h` and `rjob delete -h` were verified on `control-host`—**no** new job was submitted for that check, and no live job was stopped.
- Switching backends changes only adapter configuration (including `stop`/`delete` policy, GPU caps, and mount policy); `Kernel`, `RecursiveSubject`, and `HarnessExecutor` Unified Loop semantics remain unchanged.
- Write generated training datasets to fresh paths and verify hash, row count, and sample records before use so active `jsonl`/`gzip` readers are never overwritten in place.
- Every capability declaration must be honest; reject leases upfront whenever requested network, mount, session, exclusive-tenancy, or usage-accounting capabilities cannot be guaranteed.
