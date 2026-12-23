# Compute Backends as SCP-Lab Devices (Compute Profile Design)

Status: Implemented (Section 9). Referenced upstream version: SCP-Lab v0.1.0
(`InternRobotics/SCP-Lab`, schema `scp-lab.*.v0.1`).

## 1. Goals and Boundaries

Unify `ComputeBackend` as a specialization of the SCP-Lab device protocol: **a compute backend
instance is an SCP-Lab device** (for example, `rjob-project` or `docker-local`), its operations
are capabilities of that device, and leases/handles are resources created and managed inside the
device—not devices themselves.

- Adopt SCP-Lab objects and state machines: `DeviceConfig`, `DeviceDescriptor`, `DeviceState`,
  `ExecutionRequest`, `ExecutionRecord`, and error codes.
- The SCP-Lab v0.1 runtime does not meet compute backend requirements (single-execution
  exclusivity, in-memory-only records, stdio-only transport), so Multivac-RSI ships its own
  runtime implementing this profile and extends the protocol as specified in Section 7.
- The gateway (`PolicyGateway`) remains the sole policy decision point. Callers of the device
  are the gateway and Host services, not the Agent; Agents continue to pass exclusively through
  the gateway and Agent Gate (`AgentGate`).
- Out of scope for this document: external MCP/HTTP exposure (see Section 7.8). See Section 8 for
  interactive sessions and Section 7.11 for Agent direct SSH.

## 2. Object Mapping

| SCP-Lab | Current state in Python package `multivac_rsi` | Notes |
|---|---|---|
| `DeviceConfig.device_id` | None (backends have no instance name) | Newly added; supplied by site profile / run config, e.g., `rjob-project` |
| `DeviceConfig.backend` (`module:function`) | run config `compute.backend` (registered name, e.g., `rjob`) | Registered names remain supported and resolve to `multivac_rsi.compute.backends:<factory>` |
| `DeviceConfig.options` | run config `compute.options` + site profile `rjob_*` | Made required with no platform defaults in `55be904` |
| `DeviceConfig.connection` | `ssh_gateway`, `identity_file`, etc. in backend options | Can be migrated incrementally; credentials remain inside the adapter only |
| `DeviceDescriptor.device_class` | — | Fixed to `compute_backend` |
| `DeviceDescriptor.model_id` | `Capabilities.name` | e.g., `rjob-rlaunch`, `local-process` |
| `DeviceDescriptor.backend_id` | Backend class | e.g., `multivac_rsi.compute.backends.rjob_rlaunch:RjobRlaunchBackend` |
| `DeviceDescriptor.descriptor_revision` | — | SHA-256 of resolved options (credentials stripped) + adapter source digest; fixed after construction |
| `DeviceDescriptor.capabilities[]` | `ComputeBackend` methods | See Section 3 |
| `Capabilities` (GPU ceiling, network modes, mounts, ...) | `Capabilities` | Partially encoded as `input_schema` constraints; the rest live in the `compute` extension field (7.3) |
| `DeviceState` | No aggregate state; each handle has a `BackendState` | See Section 4 |
| `ExecutionRecord` | Synchronous return value / `ExecutionObservation` | See Section 5 |
| Intra-device resource | `Handle` (lease) | Referenced via arguments (7.5) and released by `compute.release` |

## 3. Capability Set

Every capability's `capability_id` starts with `compute.`; `access_level` is partitioned by the
caller's scope of control. Capabilities marked *optional* appear in the descriptor only for
backends that declare the corresponding Multivac-RSI capability.

| capability_id | Backend method | Level | Inputs (`input_schema` highlights) | Result (`result_schema` highlights) |
|---|---|---|---|---|
| `compute.provision` | `provision` | L3 | `lease_id`, `spec` (`LeaseSpec` fields), `policy` (`Policy` fields, caller-restricted per 7.6), `requester`, `task_id`, `run_id` | `handle` |
| `compute.status` | `status` | L3 | `handle` | `state` |
| `compute.exec` | `exec`; when `channel` is set, `run` on an interactive session channel | L4 | `handle`, `argv`, `env` (sensitive per 7.9), `timeout_s`, `channel` (optional, `session-…`) | `exit_code`, `stdout`, `stderr`, `duration_s`, `timed_out` |
| `compute.copy_in` | `copy_in` | L3 | `handle`, `src` (Host path), `dst` (in-unit path) | `{}` |
| `compute.copy_out` | `copy_out` | L3 | `handle`, `src` (in-unit path), `dst` (Host directory) | `{}` |
| `compute.logs` | `logs` / `agent_logs` | L3 | `handle`, `since`, `audience` (`host`/`agent`) | `lines[]` |
| `compute.usage` | `usage` | L3 | `handle` | `Usage` fields; `null` = unmeasured (must not be `0`) |
| `compute.release` | `destroy` | L3 | `handle` | `final_state`, `usage`, `resource_released` |
| `compute.session_entry` *optional* | `machine_entry` (when `sessions` is true) | L3 | `handle`, `lease_id` | `host`, `port`, `user`, `protocol`; contains no keys/secrets |
| `compute.attach` *optional* | `attach_resource` (retention) | L3 | `handle`, `resolved_sha256` (both trusted fields) | `handle`, `resolved_sha256`; registers the handle as a device resource |
| `compute.workspace.restore` *optional* | `prepare_workspace_restore` | L3 | `path` (trusted), `role` | `{}` |
| `compute.runtime.install` *optional* | `install_platform_runtime` | L3 | `handle`, `archive` (trusted), `sha256`, `destination` (trusted) | Command result |
| `compute.execution_begin` *optional* | tracked `begin_execution` | L4 | `handle`, `request_id`, `argv`, `env`, `timeout_s` | `execution_id`, `request_sha256` |
| `compute.execution_lookup` *optional* | `lookup_execution` | L3 (query) | `handle`, `request_id` | `execution` or `null` |
| `compute.execution_observe` *optional* | `observe_execution` | L3 (query) | `handle`, `execution_id`, `request_sha256` | `state`, `result` |
| `compute.execution_cancel` *optional* | `cancel_execution` | L4 | Same as above | Observed state (does not assume cancellation completed) |
| `compute.ssh_grant` *optional* | `ssh_grant` (`direct_ssh`, 7.11) | L4 | `handle`, `grant_id`, `public_key` | `user` |
| `compute.ssh_revoke` *optional* | `ssh_revoke` | L3 | `handle`, `grant_id` | `record` (unit-side session record) |

`ensure_platform_rsi_dir` is pre-deployment directory setup on the Host; it bypasses the gateway
and is not a device capability.

Conventions:

- `compute.provision` succeeds and returns `handle` as soon as the scheduler **accepts** the
  request, without waiting for `RUNNING`; queueing and startup are observed via `compute.status`
  and device state (`may_queue` backends may remain `pending` for extended periods). Provisioning
  itself therefore never holds the runtime for long durations.
- `compute.exec` blocks synchronously until the command finishes and is non-cancellable. When a
  backend declares `tracked_executions`, long-running commands go through
  `compute.execution_begin/lookup/observe/cancel`: each backend method maps one-to-one to an
  execution record, idempotency on `request_id` is guaranteed by the backend (`TrackedExecutions`
  is unchanged), and `execution_begin` returns immediately once the backend binds the command
  identity.
- A command returning a non-zero exit code is a **succeeded execution** with `exit_code != 0` in
  the result, not `failed`; `failed` indicates an infrastructure failure only (consistent with
  SCP-Lab's rule that querying a failed execution still returns an OK transport response).
- `compute.copy_out` when the source file does not exist → `failed` with
  `error.code = "source_not_found"` (caller responsibility); all other transfer failures →
  `backend_error`.
- `compute.copy_in/out` support cancellation and progress reporting when the backend declares
  `transfer_control` (7.10), with `progress = {bytes_done, bytes_total}`. On `local`: cancellation
  removes partially written targets. On `rjob` (restricted tar stream): downloads unpack only
  after the stream completes, so cancellation leaves nothing behind; uploads stream-write inside
  the unit as data arrives, so cancellation may leave a partial target, identical to a failed
  upload.
- Every `handle` passed as a capability argument must belong to a resource created by this device
  and not yet released (7.5).

## 4. Device State

| `DeviceState.state` | Condition |
|---|---|
| `idle` | Scheduler is reachable and active executions are below the concurrency limit |
| `busy` | Active executions have reached `max_concurrent_executions` (7.1) |
| `unavailable` | Scheduler or control plane is unreachable (e.g., `rjob` CLI failure, Docker daemon absent) |
| `needs_attention` | At least one `unknown` execution exists, or a resource has an unconfirmed release (e.g., `rjob stop` failed) |

`values` under `observation` (`kind = device_reported`):

- `resources`: `{handle: {state, lease_id, role, created_at, released, release_unconfirmed,
  run_id}}`, where `state` is the last observed `BackendState`
  (`pending/starting/running/exited/gone/preempted`), or `null` if never observed.
- `active_run_ids`, `unreleased_resources`.

On `BackendObservationError`, the device state becomes `unavailable` and does **not** overwrite
the last known state of any resource (preserving the rule in `docs/COMPUTE_OBSERVATION.md`).

## 5. Execution Statuses and Error Codes

| Multivac-RSI condition | `ExecutionRecord.status` | `error.code` |
|---|---|---|
| Normal return (including non-zero exit code and `timed_out`) | `succeeded` | — |
| `BackendError` (infrastructure failure) | `failed` | `backend_error` |
| Query capability (`status/logs/usage`, does not occupy device) hits `BackendObservationError` | `failed` | `observation_unavailable` |
| Side-effecting capability hits `BackendObservationError` / outcome unconfirmable | `unknown` | `observation_unavailable` |
| Rejected by adapter's own check (`ValueError`, `PermissionError`, `LeaseRejected`) | `failed` | `backend_rejected` |
| Adapter raises any other non-`BackendError` exception | `unknown` | `backend_error` |
| Untrusted caller sets an `x-scp-caller` field | Rejected | `caller_not_trusted` (7.6) |
| Execution was still in flight when runtime restarted | `unknown` | `execution_interrupted` |
| Unsatisfied capability (`Capabilities.unsupported` non-empty) | Rejected without creating a record | `invalid_arguments`, `details.reasons` |
| `handle` does not belong to this device or is already released | Rejected | `unknown_resource` (7.5) |
| Resource preempted by scheduler | Subsequent capability calls: `failed` | `preempted` |
| Cancellation confirmed | `cancelled` | — |

Queries have no side effects, so a failure is simply `failed`; side-effecting calls may have
already taken effect and must be recorded as `unknown`. `unknown` executions are never retried
automatically (reusing the same `idempotency_key` returns the original record); affected
resources remain allocated and put the device into `needs_attention` until confirmed by the
backend.

Completion evidence `completion_evidence.kind`: `scheduler_submission` (provision),
`scheduler_record` (status/release, with scheduler job name and final state in `details`),
`command_result` (exec), `transfer_complete` (copy, with transferred byte count in `details`; no
separate digest is computed for large files), and `mock_trace` (mock backend).
`physical_completion_verified` is always `false`.

## 6. Gateway and Existing Contracts

- `PolicyGateway`'s lease state machine, budgets, timeouts, idle reclamation, and secret injection
  remain unchanged. At construction time it wraps the backend in `ComputeDeviceRuntime` (device ID
  `compute:<run_id>`) and `RuntimeBackend` (`gateway.device`, `gateway.backend`), turning every
  backend call into a device execution record; `call` re-raises the backend's original exception
  on failure, keeping gateway behavior unchanged. `Host.create` places the durable journal at
  `<run_dir>/compute_device.jsonl` (a protected Host path).
- Optional methods on `RuntimeBackend` (`machine_entry`, `agent_logs`, tracked methods,
  retention, `ssh_*`, etc.) are present only when implemented by the wrapped backend, preserving
  the gateway's `getattr`-based capability probing; methods outside this profile delegate directly.
- `Capabilities.unsupported()` checks are handled jointly by `input_schema` constraints in the
  descriptor and the `compute` extension field; the gateway still performs a pre-submission check
  (rejecting rather than downgrading).
- `TrackedExecutions` (`docs/TRACKED_COMPUTE_EXECUTIONS.md`) and retention
  (`ResourceRetentionBackend`) become the persistence and idempotency mechanisms of this profile
  rather than a separate parallel contract.

## 7. Protocol Extensions (Implemented in Multivac-RSI and Proposed Upstream to SCP-Lab)

Extensions on descriptors, states, and records use formal field names (intended for upstream
proposal), while annotations inside `input_schema` use `x-scp-*` keywords (upstream
`input_schema` already permits arbitrary keys). The extended schema version is labeled
`multivac_rsi.scp-lab-compute.v0.1`; once extension fields are stripped, records must still pass
upstream v0.1 schema validation (enforced as conformance tests).

Extensions fall into two categories, handled differently during conformance testing:

- **Field extensions** (new fields such as `max_concurrent_executions` and `active_run_ids`):
  simply stripped before validation.
- **Value extensions**: the upstream schema pins `DeviceState.scope` to the constant
  `this_server_process` and restricts `execution_mode` to
  `schema_validation/official_simulation/mock/hardware`, so the new values in items 2 and 3 cannot
  pass validation merely by stripping fields. Accordingly, persistence scope is placed in a new
  field `DeviceState.durability` (leaving `scope` at the upstream constant); `execution_mode =
  compute` is projected to `hardware` for conformance validation (both require backend-confirmed
  resource release). `active_run_ids` is emitted alongside upstream `active_run_id` (the latter
  set to the earliest unfinished execution or `null`).

1. **Concurrency**: `DeviceDescriptor.max_concurrent_executions` (integer, or `null` for
   unlimited); `Capability.occupies_device` (defaults to `true`, `false` for query capabilities);
   `DeviceState.active_run_ids` (superseding single-valued `active_run_id`). `device_busy` is
   returned only when the concurrency limit is reached.
2. **Persistence**: Execution records, idempotency keys (request fingerprints), and the resource
   table are written to a durable journal (in v1, the runtime's own append-only JSONL, fsynced per
   entry, ignoring a truncated trailing line; merging with `retention_journal` happens in Step 4);
   new field `DeviceState.durability = "durable_journal"` (`scope` unchanged). Only
   side-effecting capabilities are journaled (queries mutate nothing and need not survive
   restarts); results exceeding 64 KiB store only a digest summary. On process restart, unfinished
   executions transition to `unknown / execution_interrupted`; tracked commands are re-observed
   via the gateway's existing `TrackedExecutions.restore` and `compute.execution_lookup/observe`,
   and resources are re-attached via `compute.attach`. Memory retains the 1,000 most recent
   completed records (`unknown` records are never evicted), and idempotency keys share the same
   lifetime.
3. **Execution mode**: `execution_mode` adds `compute`—affecting real resources without physical
   actuation; like `hardware`, it requires backend confirmation of resource release
   (`device_released` is not treated as released-by-software). `DeviceDescriptor.compute` carries
   `Capabilities` declarations that cannot be expressed as JSON Schema constraints (`exclusive`,
   `may_queue`, `may_preempt`, `measures_gpu_time`, `protected_runtime`, `offline_loopback`,
   `retained_workspace_restore`, etc.).
4. **Capability-level cancellation**: `Capability.cancellation_supported`, overriding the
   device-level field of the same name (enabled for tracked `compute.exec` and, when the backend
   declares `transfer_control`, `compute.copy_in/out`; the device-level field is true if any
   capability supports cancellation).
5. **Intra-device resources**: The `input_schema` annotation `"x-scp-resource": "compute.lease"`
   marks parameters referencing resources created by the device; the runtime validates ownership
   and non-released status; adds error code `unknown_resource`; `ExecutionRecord.resource_released`
   indicates that the resource (not the device) has been released.
6. **Caller-restricted parameters**: The annotation `"x-scp-caller": "trusted"` marks fields that
   may only be set by a trusted caller (the gateway), such as `policy.*` and `requester`. Any
   external exposure layer must strip or reject these fields.
7. **Error codes**: Upstream `ExecutionError.code` is a free-form string, with the upstream
   runtime using `backend_error`, `backend_unavailable`, `device_busy`, `invalid_arguments`,
   `unknown_capability`, `unknown_device`, `unknown_run`, `cancellation_unsupported`, `timeout`,
   etc. This profile additionally defines `observation_unavailable`, `preempted`,
   `source_not_found`, `unknown_resource`, `caller_not_trusted`, and `execution_interrupted` (see
   Sections 3 and 5); conformance tests do not depend on upstream recognizing them.
8. **Transport and authentication**: v1 supports in-process calls only; external MCP/HTTP exposure
   requires defining authentication and enforcement of 7.6 first, to be designed separately.
9. **Sensitive parameters**: The annotation `"x-scp-sensitive": true` marks parameters whose
   values must never enter execution records or logs (`policy.env`, `env` on `compute.exec`). The
   backend receives the raw values; `request.arguments` and `effective_arguments` store only
   `{redacted: true, sha256, keys}`. Idempotency fingerprints are computed in memory over raw
   values, while the journal stores only the fingerprint.
10. **Transfer control**: When a backend `supports("transfer_control")`, `copy_in/copy_out` accept
    `control: TransferControl`, invoking `control.check()` per chunk (raising `TransferCancelled`
    upon cancellation) and `control.progress(bytes_done, bytes_total)`. `local` transfers in
    1 MiB chunks; `rjob`'s restricted tar stream (`SshSessionChannel.run_io(control=…)`) reports
    per chunk and terminates SSH via a watchdog on cancellation or timeout; the service-account
    `scp` path does not declare `transfer_control`. The runtime passes `control` only when the
    method signature accepts it.
11. **Agent direct SSH**: When role policy sets `direct_ssh` (which requires `allow_session`) and
    the backend declares `Capabilities.direct_ssh`, the Agent logs into the unit's own `sshd`
    using a self-generated per-lease key: `compute.ssh_grant` installs the public key (with a
    forced command that records the session), the connection is a byte stream relayed by the Host
    through Agent Gate (`AgentGate`) (`lease.ssh_tunnel`, excluded from execution records), and on
    lease termination or `compute.ssh_revoke` the public key is removed and the unit-side session
    record retrieved. See `docs/DIRECT_SSH.md` for details.
12. **Devices and backend-declared capabilities**: `Capabilities.devices` declares devices
    available inside the unit (from the closed vocabulary
    `multivac_rsi.compute.devices.KNOWN_DEVICES`: `kvm`, `container`), exposed in the descriptor
    as `compute.devices`. Role policy `devices` requires specific devices; during gateway
    construction (`Host.create`), missing backend devices are rejected immediately
    (`DeviceRequirementError`), and `Capabilities.unsupported` checks again prior to provisioning.
    A backend may also declare capabilities outside this profile via `device_capabilities()`
    (`scp_profile.declared_capability`: IDs of the form `compute.<name>.<action>`, must require
    `handle`, tagged with `declared_by_backend`) and implement
    `call_device_capability(id, arguments)`. The runtime journals and validates `handle` ownership
    as usual; the gateway restricts invocation to the Host, only against the Host's own leases,
    and populates `handle` itself (`ComputeClient.call_device_capability`).

## 8. Resolved Decisions and Open Questions

- **Interactive sessions** (resolved): The `SessionChannel` returned by `open_channel` remains
  in-process inside the runtime (`RecordedChannel`, registered as `session-<12 hex>`), wrapped by
  the gateway into an audited `Session`; every command within the session executes as a
  `compute.exec` (`channel = session-…`, `env` must be empty) and produces the same execution
  record as a standalone command. Roles requiring true interactivity (PTY, `scp`, `rsync`) use
  direct SSH instead (7.11). `compute.session_entry` returns connection endpoint metadata only
  (no credentials) and is provided solely by backends that declare `sessions` and implement
  `machine_entry`.
- **Large file copies** (resolved): Progress reporting and cancellation are supported; see 7.10.
- **Scope of `descriptor_revision`** (resolved):
  `sha256(profile, backend_id, non-secret options, adapter source file sha256)`. Non-secret
  options include site configuration such as image-to-interpreter mappings
  (`worker_python_by_image`); options whose names contain
  `identity/key/token/secret/password/credential/transport` are excluded from both the descriptor
  and the revision digest. The revision is fixed for the lifetime of a runtime instance; after a
  configuration or adapter change, a new process receives a new revision, old execution records
  retain their original `descriptor_revision`, and preexisting resources re-attach via retention's
  `resolved_sha256` (`attach_resource`) rather than being reconstructed under the new
  configuration.
- **Upstream collaboration**: Deferred for now.

## 9. Implementation Steps

Status: Steps 1–4 are implemented. Code: `multivac_rsi.compute.scp_profile`,
`multivac_rsi.compute.device_runtime`, `multivac_rsi.compute.direct_ssh`; tests:
`tests/test_scp_compute_profile.py` (runtime), `tests/test_scp_conformance.py` (per-adapter
descriptors and upstream conformance, gateway records, tracked executions, sessions, `rjob`
transfer control), `tests/test_direct_ssh.py` (end-to-end with a real `sshd`). Required fields of
upstream v0.1 are transcribed directly in tests without vendoring the full upstream schema.

1. Models and schema: module `multivac_rsi.compute.scp_profile`, covering descriptor construction
   (generated from `Capabilities` and resolved options), capability schemas, and
   `ExecutionRecord`/`DeviceState` dataclasses; upstream v0.1 schema rules transcribed/vendored
   for conformance testing. Introduces neither an `scp-lab` package dependency nor `pydantic`.
2. Runtime: `ComputeDeviceRuntime` wraps any `ComputeBackend`, providing
   `list/describe/state/submit/get/cancel` and implementing concurrency, durable journaling,
   idempotency, and resource ownership.
3. Gateway migration: route gateway calls through the runtime; behavior remains unchanged and all
   existing tests pass.
4. Adapters: `local`, `docker`, `mock-rjob`, and `rjob` emit descriptors; conformance tests cover
   descriptors and execution records across every backend.
5. Optional: external MCP exposure (depends on 7.6 and 7.8).

## 10. Onboarding a New Device

Take `rjob-container` (`multivac_rsi.compute.backends.rjob_container`) as an example: a
privileged `rjob` unit with `/dev/kvm` and Docker available inside the unit, allowing an evaluator
to launch nested containers within a single lease.

**Writing the backend**. Implement `ComputeBackend` in a class; this example subclasses the `rjob`
adapter (read-only reuse, leaving `rjob_rlaunch.py` untouched). `capabilities()` returns its own
`name` (the descriptor's `model_id`) and `devices`, `device_capabilities()` returns
`compute.container.run/exec/copy_in/copy_out/stop/remove` (`multivac_rsi.compute.containers`),
and `call_device_capability` invokes the Docker CLI inside the unit (`argv` constructed by
builders in `docker.py`). The container daemon starts on demand: first attempting `dockerd`, then
falling back to site-provided `dockerd_fallback_args` (such as `--iptables=false --bridge=none`).
Docker commands execute as Host-trusted commands (like `install_platform_runtime`, bypassing the
research process boundary); ordinary `compute.exec` calls remain inside the research boundary,
while nested containers form the boundary for code running inside them.

**Registration**. Without modifying Python package `multivac_rsi`, the run configuration loads it
via a plugin reference, identical to a third-party device:

```json
"plugins": {"compute": ["rjob-container = multivac_rsi.compute.backends.rjob_container:RjobContainerBackend"]}
```

Then set `"rjob-container"` in `compute.backend` or in the evaluator's own
`container_compute: {backend, options}`. All deployment values reside in the site profile
(`{site:container_device_charged_group}`, `..._namespace`, `..._private_machine`,
`..._ssh_namespace`, `..._image`), with zero defaults in the backend; the launcher also binds the
site's `rjob` access path (gateway, user, GPFS) to it (`launch_example.RJOB_SITE_BACKENDS`).

**Declaring task requirements**. Role policy specifies `devices: ["container"]` (or `["kvm"]`);
the WildClaw evaluator calls `require_devices(("container",), caps.devices)` during `prepare` and
constructs its evaluation Host under that role during `bind`; OSWorld likewise requires its
`container_compute` to provide `("container", "kvm")` during `prepare`, running the VM inside a
nested container in the unit without checking for `kvm` on the control host.

**General options for nested containers** (`compute.container.run`, platform feature, free of task
names): mounts support `read_only` (e.g., read-only VM disks); `env` carries non-secret
configuration (never credentials—credentials pass via `exec` stdin or `copy_in`; marked
`x-scp-sensitive` in the descriptor so records retain digests only); besides `none/host/default`,
`network` accepts `container:<name>` to join another nested container's network namespace within
the same unit so both communicate over `localhost` without binding ports on the unit itself (the
unit's `sshd` occupies port 22, preventing QEMU user-mode network port forwarding from using
`host`). `remove` passes `-v` so anonymous volumes declared by the image are deleted along with
the container.

**Hardening options for nested containers** (`compute.container.run`, platform feature, all
optional and off by default). Purpose: when the evaluated process and the evaluation service each
run in their own nested container, the former must not be able to read, fill up, or take down the
latter. Every option strictly narrows privileges—there is no `cap_add`, `privileged`, or extra
device exposure:

| Option | Effect |
|---|---|
| `entrypoint` | Replaces the image's built-in `ENTRYPOINT`; `""` clears it so `command` runs directly. Runner images set `rsi-agent-runner` as their entrypoint, which rejects arbitrary commands as invalid arguments unless cleared |
| `add_hosts` | `[{host, ip}]`, written into the container's `/etc/hosts`. May only be set on a container that owns its network namespace; containers joining it (`container:<name>`) share the same hosts file. Both the device and Docker itself reject `add_hosts` on a joining container |
| `read_only_rootfs` | Mounts the container root filesystem read-only |
| `tmpfs` | `[{path, size_mb, exec?, mode?}]`, size-bounded in-memory filesystems; defaults to `noexec`, setting `exec` only when extracted native modules must be loaded (e.g., DSH's `koffi.node`) |
| `ulimits` | `{nofile|nproc|core|cpu|fsize|memlock|stack: {soft, hard}}` |
| `cap_drop`, `no_new_privileges`, `user` | Drops Linux capabilities, blocks privilege escalation, and switches UID/GID |

The device validates all of these values on the callee side as well, rather than relying solely on
the gateway's schema.

**Host data directories for the unit** (plugin option): `host_data_dirs` on `rjob-container`
lists Host directories under the site's GPFS base directory, mounted into the unit at identical
paths (`--mount=<gpfs uri>:<path>`) for read-only consumption by nested containers. Because `rjob`
mounts themselves are not read-only, protection relies on filesystem permissions combined with
read-only mounts into the nested containers.

**Core changes discovered while onboarding** (general findings, not specific to this device):
(1) `Capabilities.devices`, role/`Policy` `devices`, and gateway preflight checks—previously the
platform had no concept of intra-unit devices; (2) the profile previously lacked an extension
point for backend-specific capabilities, prompting the declared-capability mechanism in 7.12
(`scp_profile`, `device_runtime`, `gateway.call_device_capability`, `ComputeClient`); (3) running
trusted commands inside a unit previously required calling private `rjob` methods—a public hook
`RjobRlaunchBackend.run_trusted` was added (additive only, not a profile capability, excluded from
execution records); and (4) the launcher binds site `rjob` fields by backend name, so new `rjob`
devices must be listed in `RJOB_SITE_BACKENDS`.

**Measured constraints** (on a privileged unit in a live deployment): `/dev/kvm` is present;
`/proc/sys` is writable, causing the research process boundary to reject `proc_runtime_writes`,
which must therefore be disabled on this device (with it disabled, the credential probe still
passes: reading `/.auth` is denied); the unit image must bundle Docker and QEMU
(`docker/container-device/Dockerfile`); nested `overlay` mounts fail, so the daemon runs with
`dockerd_args: ["--storage-driver=vfs"]`; pulling from the site container registry inside the
nested daemon requires credentials (anonymous pulls return 401): `registry_credential_file` points
to an existing Docker `config.json` on the control host (site value
`container_device_registry_credential`), streamed into the unit over stdin without entering logs.

**Isolating the daemon from research code**. Inside the unit, research commands run as UID 0 with
all Linux capabilities dropped (`process_boundary`), making them subject to ordinary DAC file
permissions; Landlock does not mediate Unix domain socket `connect`, so Landlock alone cannot
block access. Every daemon endpoint—API socket, exec root (`containerd` socket and `runc` state),
data root, registry credentials, and the `copy_in/copy_out` staging directory (`staging/`, read
and written via trusted tar streams over `RjobRlaunchBackend.run_trusted_io`)—is placed under a
single `daemon_root` (default `/var/lib/rsi-docker`, which must lie outside writable research
roots) owned by a distinct UID (`65534`) with mode `0700`. The daemon and Host-trusted commands
(root with capabilities retained) can traverse it; research code cannot even list names inside the
directory. Verified on a privileged unit inside the research boundary: `docker.sock`, all
`containerd` sockets, the credential file, and directory listings all return `EACCES`;
`docker -H … version` fails with permission denied, and no abstract Unix sockets exist inside the
unit; the identical probe run as a trusted command reaches every endpoint and
`compute.container.*` operates normally; listing and writing the staging directory likewise return
`EACCES`, round-trip copies succeed, and nothing is staged under `/tmp`. Residual surface:
research code can still send signals to the daemon (same UID), which can cause denial of service
only.
