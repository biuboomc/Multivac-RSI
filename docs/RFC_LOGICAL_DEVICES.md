# RFC: Logical Devices and Controlled Interaction

**Status:** Proposal for implementation and review. Baseline is Multivac-RSI mainline `d3f369dd`, 2026-12-15. This document defines the design and acceptance criteria; phased implementation begins with PR 1.

**Recommendation: merge a narrow initial slice first.** While preserving the existing compute path, have a lease-free read-only data source and a device backed by an existing compute lease share the discovery, authorization, and audit entry points. Once validated, OSWorld and SpatialRT can migrate on two separate branches.

## 1. Design Boundaries

The four degrees of freedom from the paper remain unchanged. A logical device is a concrete realization of a Medium. Devices declare external capabilities to the platform, and the Host decides which calls are permitted and which results are visible for a given run. Within the Unified Loop, `Observe` is a research step, `Observation` is information delivered to a specific role, and `Monitor` records execution traces. The three may be linked or used independently.

| Concept | Responsibility in This Design |
|---|---|
| `DeviceSpec` | Determines at scheduling time whether a node provides capabilities such as KVM, EGL, or containers. Retains module `multivac_rsi.devices` and existing public exports |
| `LogicalDevice` | An individually bindable external system with a stable identifier and capability descriptor—for example, a compute backend, desktop environment, simulator, or read-only data source |
| `Component / Collection` | A single device versus a set of independently selectable devices. A collection handles discovery and selection only and cannot grant group-wide permissions. A cluster exposing a single backend remains a `Component` |
| `Capability` | A concrete operation a device can perform. `observe / act / collect / execute / manage` are the initial families; permissions and method signatures must never be inferred from family names |
| `Access mode` | How a specific capability is accessed. `managed` invokes Host-controlled operations; `leased` runs Agent code within approved resource and data boundaries. A single device may offer both modes |
| `Observation` | Provenance, modality, transforms, and delivery constraints for visible data. Screenshots, videos, and trajectories are data; only a system that independently supplies such data needs to be registered as a device |

Device classes use extensible strings. Retain `compute_backend` for CPU and GPU backends. Additional examples include `environment`, `simulator`, `dataset`, `sensor`, and `service`. The core must never branch its scheduling logic on class names, task names, or model names. The initial release introduces no network services, physical hardware control, or general-purpose remote command proxies.

## 2. What Code Is Reused and What Stays in Place

The [existing SCP-Lab compute specification](SCP_LAB_COMPUTE_PROFILE.md) is an internal profile implemented by Multivac-RSI on top of SCP-Lab v0.1 objects. Do not claim that the upstream protocol already covers all extensions below.

| Current Entry Point | Implementation Requirement |
|---|---|
| `src/multivac_rsi/compute/scp_profile.py` | Reuse descriptor, state, and execution-record versions along with existing Schema subsets. The existing `declared_capability` requires an active handle and `compute` namespace and cannot be used for lease-free data sources |
| `src/multivac_rsi/compute/device_runtime.py` | Incrementally extract validation, generic execution records, and journaling primitives. `ComputeDeviceRuntime`, `RuntimeBackend`, resource recovery, and transport remain owned by the compute implementation. Never expose `call()` (which defaults to `trusted=True`) directly to the Agent |
| `src/multivac_rsi/compute/gateway.py` | `PolicyGateway` continues to own compute admission, authorization, resource ownership, and billing. Existing backend instances and leases are bound once; logical devices must not layer a second resource allocation tier on top |
| `src/multivac_rsi/task_actions.py` | Reuse the run-bound `TaskActionRegistry` and existing freeze, execute, and lookup flows. Every operation has exactly one executor |
| `src/multivac_rsi/observation/` | Retain `Source`, `Channel`, `Transform`, `Delivery`, `Plan`, preflight validation, and held-out seal checks. Devices may supply a `Source` but cannot unilaterally decide audience visibility |
| `src/multivac_rsi/host.py`, `src/multivac_rsi/agent_gate.py` | The Host binds devices at startup, and the Unified Gate (`AgentGate`) accepts only authorized requests. Formal evaluation remains owned by `EvalBroker`; scoring and access to sealed held-out data are never exposed as generic device calls |

Introduce `src/multivac_rsi/logical_devices/` to hold strictly protocols, discovery and runtime binding, device call dispatch, and generic execution records. Task-specific implementations live in their respective extension packages. The dependency direction runs from concrete device implementations toward shared contracts; shared contracts never import concrete tasks. Extract shared helpers only once a second real device implementation motivates them, rather than duplicating the entire compute runtime upfront.

## 3. From Declaration to Effective Permissions

### 3.1 Discovery and Binding

1. Discover trusted factories via the dedicated entry point group `multivac_rsi.logical_devices`. `LogicalDeviceRegistry` resolves the requested `Component` or `Collection` member. Registration name collisions, selection of nonexistent members, and duplicate device IDs are all rejected at startup.
2. The task package declares permitted capabilities, data sources, audiences, and maximum scope. The run configuration selects devices and access modes while narrowing upper bounds. The site configuration supplies concrete backends, resources, and credentials. The Agent cannot specify import paths, supply credentials, or register new implementations at runtime.
3. The Host resolves device descriptors and computes intersections partitioned by audience, recursion level, purpose, and data split. Capabilities and scopes are intersected; numeric limits take the minimum. Missing authorization defaults to denial. Explicit privilege escalation requests, missing required capabilities, inconsistent descriptors, or unenforceable isolation cause startup to fail naming the offending configuration key—automatic fallback or silent degradation is prohibited.
4. `Host.bind_devices(registry)` executes at most once before Agent startup. It records the member list, descriptor revisions, non-sensitive policy summary, and observation plan digest. Bindings on an active run cannot be hot-swapped. Resuming a run verifies digests and refuses privilege expansion or automatic replay whenever verification cannot be completed.

**Effective grant = device capabilities ∩ site policy ∩ task ceiling ∩ run selection ∩ current identity and phase grant.** A device's capability descriptor proves only what the device is technically capable of doing. `outer_agent` and `inner_model` are observation audiences validated independently from compute lease roles, process identities, and recursion levels.

**Minimal initial Python contracts** (illustrative signatures; all are in-process Host interfaces). A factory's `members()` returns only the public member index. Single-component providers expose one member and allow `member` to be omitted; collections require explicit selection. Factories must never allocate compute during discovery. `open()` receives only parameters resolved from trusted site configuration.

```python
class DeviceProvider(Protocol):
    def members(self) -> Mapping[str, Mapping]: ...
    def open(self, member: str, options: Mapping) -> LogicalDevice: ...

class LogicalDevice(Protocol):
    def describe(self) -> Mapping: ...
    def state(self) -> Mapping: ...
    def close(self) -> None: ...

class ManagedOperations(Protocol):
    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping) -> OperationRef: ...
    def lookup(self, ctx: CallContext, operation_id: str) -> OperationRef: ...
```

`CallContext` is constructed by the Host and carries the run, identity, level, scope, request identity, revision, and any authorized service references required. `OperationRef` associates a Host-reserved operation ID with underlying receipts and status. Devices offering only `leased` capabilities do not implement `managed` dispatch; at bind time they must resolve to existing lease entry points and SDKs. Declaring a capability without a matching executor fails preflight. `close()` must be idempotent and reclaim only resources owned by this binding without tearing down shared compute backends.

### 3.2 Descriptor and Binding Contract

Continue using `scp-lab.device-descriptor.v0.1`, `scp-lab.device-state.v0.1`, and `scp-lab.execution.v0.1`. The table below lists added constraints and local extension fields and does not replace full SCP-Lab objects. Generic protocol conformance tests and compute-profile compatibility tests are kept separate.

| Location | Required Content and Semantics |
|---|---|
| Internal device descriptor | `device_id`, `device_class`, `descriptor_revision`, `capabilities[]`, and profile-mandated metadata. The revision digest covers implementation version, non-sensitive configuration, capability schemas, and collection membership changes |
| Per capability | `capability_id` is a stable device-unique identifier, accompanied by `version`, `input_schema`, `result_schema`, and `completion_criteria`. Local extensions `family` and `access_modes` specify operation category and permitted access modes |
| Optional capability attributes | `observation_sources` enumerates sources available for explicit binding; `cancellation_supported` and recovery capabilities default to `false`. When distinct access modes carry different parameter or result semantics, assign distinct `capability_id` values |
| Run binding | `device_id`, `provider`, optional `member`, and `grants[]`. Each grant specifies `capability_id`, `mode`, `audience`, and `split`, plus optional supported `limits`. Identity and data splits always originate from trusted context |
| Agent-facing descriptor | Lists only public capabilities, parameters, result schemas, limits, availability, and invocation modes authorized for the caller's identity. Never leaks raw descriptors, resource handles, backend addresses, host paths, hidden tasks, or state from other runs |

The snippet below illustrates a proposed run configuration fragment. Individual tasks include only their respective entries, and preflight validates them against task ceilings and site configuration.

```json
{
  "logical_devices": [
    {
      "device_id": "desktop",
      "provider": "osworld",
      "grants": [
        {
          "capability_id": "desktop.collect",
          "mode": "managed",
          "audience": "outer_agent",
          "split": "synthetic",
          "limits": {"max_tasks": 8, "max_steps": 30, "max_parallel": 2}
        }
      ]
    },
    {
      "device_id": "sim",
      "provider": "spatialrt",
      "member": "nav3d",
      "grants": [
        {
          "capability_id": "sim.collect",
          "mode": "leased",
          "audience": "outer_agent",
          "split": "train"
        }
      ]
    }
  ]
}
```

`provider` and `member` are illustrative names under the new interface. Task types, roles, and valid splits are enforced during binding; the core contains no hardcoded special cases for OSWorld or SpatialRT.

## 4. Public Interface on the Unified Gate (`AgentGate`)

**Unify the authorization boundary while preserving distinct execution granularities.** Every new capability grant is decided by the Host. Published file reads, step-by-step evaluator adapter injection, and high-frequency simulator calls inside an active lease do not require per-frame remote RPCs. Do not claim that every in-lease SDK call is individually audited by the platform.

| Operation | Request Fields (omitting existing Gate envelope) | Response |
|---|---|---|
| `device.list` | None | Device IDs and public classes discoverable by the current caller |
| `device.describe` | `device_id` | Authorized capability view and `descriptor_revision` |
| `device.call` | `device_id, capability_id, expected_descriptor_revision, request_id, arguments` | Submits `managed` operations only. Returns `operation_id, status`, plus a validated `result` or artifact reference if already completed |
| `device.state` | `device_id`, optional `operation_id` | Without `operation_id`, returns restricted device state. With `operation_id`, returns operation status and visible receipts strictly for operations the caller is authorized to query |

`device.call` cannot invoke raw `compute.*`, evaluation adjudication, internal device-management hooks, or arbitrary Python modules. For `leased` capabilities, `describe` reports the existing `lease.*` entry points, approved SDKs, and resource constraints. Calling the wrong entry point is rejected with a message naming the proper entry point rather than implicitly provisioning resources. Documentation and CLI updates land together across `src/multivac_rsi/gate_ops.py`, `src/multivac_rsi/activity/gate_places.py`, and their corresponding tests.

**Minimal request example** for the Phase 1 read-only fixture. `sample-7` is a Host-published sample reference and must never be interpreted as a filesystem path.

```json
{
  "op": "device.call",
  "device_id": "practice",
  "capability_id": "dataset.read",
  "expected_descriptor_revision": "revision-from-describe",
  "request_id": "read-007",
  "arguments": {"sample_id": "sample-7"}
}
```

**Minimal receipt example**, showing only the data payload of a successful response.

```json
{
  "operation_id": "op-007",
  "status": "succeeded",
  "result": {"artifact_ref": "artifact-007"}
}
```

Both requests and results are validated against the active binding: unknown top-level fields are rejected, and parameter objects default to `additionalProperties: false`. `request_id` is a non-empty string, and retries must not reuse the same `request_id` to express a different intent. Capability schemas permit only supported JSON Schema keywords; unrecognized validation constraints are rejected at load time. `x-scp-caller`, `x-scp-resource`, and `x-scp-sensitive` must be enforced explicitly by the runtime rather than delegated solely to a generic JSON validator. `trusted`, caller identity, Host paths, underlying handles, visibility scopes, and splits can never be injected by the Agent.

### 4.1 Execution and Recovery

- Verify the active run, recursion level, caller identity, operation grant, and budget first; validate descriptor revision and input arguments second; dispatch last. Unbound devices, cross-run accesses, and invisible objects return a uniform restricted error so they never leak whether hidden resources exist. Denials emit audit events as well.
- Persist request identity before causing side effects. The idempotency key combines platform run ID, recursion level, caller identity, `device_id`, and `request_id`; the fingerprint covers `capability_id`, descriptor revision, canonicalized arguments, and frozen input digests. An identical key and fingerprint return the original operation; an identical key with a different fingerprint returns a conflict error. Both concurrent duplicate submissions and post-restart retries must be tested.
- Operation states follow `accepted → running → succeeded / failed / cancelled`. When an outcome is indeterminate, mark the operation `unknown` and block re-dispatch until reconciled with the original executor. A lookup timeout does not imply execution failure or resource release. Cancellation, resumption, and hard deadlines are advertised only when genuinely supported by the underlying device.
- Device calls are not a standalone billing unit. Logical operations link to existing lease receipts and metered proxy usage: GPU wall time continues to be settled by `PolicyGateway`, and model invocations continue to be metered through existing model access paths. Shared leases record references without double-counting, and unmeasured metrics remain explicitly unknown. A single logical device call may link to multiple underlying execution records.
- Reuse `DeviceJournal` write primitives. Existing compute journals cover only compute operations, while the Unified Gate (`AgentGate`) additionally logs grants, denials, publications, and result digests. Keep platform run IDs, logical `operation_id` values, and SCP execution-record run IDs distinct. Persist only approved metadata fields, artifact references, resource receipts, durations, and revisions—raw arguments and raw results must never be written to disk by default. Separate the Host's private ledger from Agent-readable views.

## 5. Observation and Data Publication

Binding a device may expose candidate observation sources, **but discovery never implies automatic publication**. Tasks explicitly bind provenance, audience, modality, transforms, and delivery via [Observation declarations](OBSERVATION.md); runtime configuration may only narrow those bounds. Existing manifest and `observations.json` semantics are preserved. New device-backed sources in v1 adapt to the existing `Source` interface rather than maintaining parallel enforcement rules across devices and configuration files.

1. `workspace_file` delivers strictly approved materials to `outer_agent`. `step_request` delivers per-step task inputs to the model under evaluation. `session_inline` delivers data strictly to the active evaluated session instance. Inputs authorized for `inner_model` are never automatically exported into the research workspace.
2. Sealed held-out materials are never mounted into training or research environments. Any task requiring isolation fails preflight if required splits, fingerprints, or isolation primitives are missing. Content-digest deduplication detects only registered byte-identical copies and is no substitute for workspace, mount, and network isolation.
3. The audience of a derived observation cannot exceed the intersection of allowed audiences across all its inputs, and it inherits their provenance and split labels. Task-permitted aggregate feedback is produced strictly by the independent evaluation pipeline. Reverse-publishing raw evaluation data through transforms, logs, error messages, caches, or `Monitor` is prohibited.
4. Artifacts returned by a device are published only after the Host validates ownership, path confinement, media type, byte size, and recipient role. Artifact references re-verify authorization on read. If execution succeeds but publication is denied, the Host retains the private execution receipt, returns a publication failure to the caller, and does not automatically re-run the operation.
5. In-lease tensors may remain local to the in-lease SDK. Publishing tensors into the workspace requires an explicitly supported export format and size cap; never smuggle arbitrary tensors through image channels.

## 6. Two Concrete Migration Paths

### OSWorld · managed

Baseline: existing task documentation `examples/task_packages/osworld_harness/agent_protocol_weights.md` and run configuration `examples/run_configs/self_osworld_weights_27b.json`.

- `desktop.collect` maps to the existing `cua_rollout`. Submission and execution represent distinct intents: `arguments` takes either `phase=submit` with a workspace-confined `path`, or `phase=execute` with a frozen `method_id`. The two phases use distinct `request_id` values, and execution remains bound to the frozen manifest and candidate; they must not be collapsed into auto-execution. Legacy `action.*` calls and the new `device.call` entry point share the operation store, identity checks, and underlying executor.
- `screen` observations are restricted to `inner_model`. Practice recordings and self-collected trajectories from synthetic rollout batches retain distinct provenance tags. Sealed held-out recordings are never published. Fingerprint screening, frozen inputs, offline VMs, concurrency and step caps, candidate validity checks, and model token metering are all preserved.
- Test shared Driver models, on-demand served models, and trained candidates separately. Do not promise zero additional GPU usage in every configuration. Timeouts currently halt dispatching new tasks and must not be claimed to preempt in-flight VM tasks. The initial migration does not expose live interactive desktop control, cancellation, or mid-episode checkpoint resumption.

### SpatialRT · leased

- Reuse existing training leases, read-only SDK mounts, and `lease.exec`. The Host selects the permitted training environment from the active binding, while `reset/step` and batched rollouts inside the lease remain local in-process calls. When a run carries multiple bindings, lease requests must explicitly name the authorized device rather than auto-selecting a broader union.
- Wherever arbitrary code execution is granted, `collect` describes SDK usage intent. Approving this mode necessarily authorizes running user code inside the isolated lease environment. When policy permits only a single fixed collection operation without general code execution, provide a `managed` implementation or reject the binding rather than granting a general shell.
- Claim only verified `leased` modes in v1. Nav3D provides batched RGB-D; IsaacLab provides dual-view RGB-D internally, though offline collection scripts may export only the primary view; RoboCasa VLA uses RGB plus proprioceptive state. Verify dictionary keys, tensor shapes, dtypes, and exported manifest schemas empirically per track.
- Training leases never mount test or validation materials. Isolation must never be asserted solely on the basis of an SDK `split` argument. Lease expiration, abnormal exit, duplicate release, and artifact retrieval all flow through existing compute authorization and receipt mechanisms.

## 7. Implementation Sequence, Acceptance, and Exit Criteria

| Deliverable | Scope | Required Pre-Merge Evidence |
|---|---|---|
| PR 1 · Runtime Binding | Protocols, registry, `Component`/`Collection`, preflight intersection, four Gate operations, read-only `dataset` fixture, restricted view over existing compute descriptors | Lease-free read succeeds; selecting the same member as a standalone component vs. collection member yields identical bindings; unbound calls, spoofed identities, privilege escalation, revision mismatch, and Schema violations are rejected; existing configurations that select no logical devices behave identically |
| PR 2 · Shared Execution Records | Extract validation and journaling helpers proven across two device types; wire `Monitor`, operation ownership, idempotency, and observation publication | Concurrent duplicate submissions execute once; post-interruption recovery does not re-dispatch; reads leak no hidden metadata; each lease is billed once; compute-profile conformance and existing test suites pass |
| PR 3A · OSWorld | Migrate `managed` rollout collection per Section 6 | Identical frozen input across legacy and new entry points executes a single batch; parity verified against legacy trajectory manifests, token tallies, and failure semantics; sealed held-out samples are rejected without booting a VM; real VM validation logged separately |
| PR 3B · SpatialRT | Migrate `leased` environment access per Section 6 | Per-track observation and export verification; proof that training leases have zero mount path to held-out materials; GPU smoke test, abnormal exit handling, and resource reclamation produce receipts |
| PR 4 · Extensions & Handover | μ-Bench audio, data-source, and camera examples; complete documentation, runtime skills, and sample run configs | Adding a new device requires zero edits to core dispatch; simulated conformance vs. real hardware/service verification status labeled separately |

PR 3A and PR 3B may proceed in parallel once PR 2 stabilizes the shared interfaces. Run regressions against local fixtures and mock backends first; schedule real GPUs, VMs, and external APIs separately. Capabilities not empirically verified must not be marked as supported in default configurations or user-facing documentation.

**Regression entry points:** Run inside the repository's standard test environment. The suites below are existing baseline regressions; new contracts must add dedicated positive and negative test cases.

```powershell
python -m pytest tests/test_scp_conformance.py tests/test_scp_compute_profile.py tests/test_compute_devices.py tests/test_gate_ops.py tests/test_reviewed_task_actions.py
python -m pytest tests/test_observation_module.py tests/test_observation_derived.py tests/test_observation_session_inline.py tests/test_evaluation_observation_boundary.py
python -m pytest tests/test_b79a2_osw_self_rollout.py tests/test_osworld_held_out_fingerprints.py tests/test_osworld_trajectory_export.py tests/test_osworld_token_tally.py tests/test_spatialrt_plugin.py tests/test_spatialrt_robocasa_vla.py
```

**Migration rules:** Never mutate bindings or container images of active runs. New device bindings are enabled explicitly per run; on binding failure, refuse startup rather than silently falling back to legacy paths. `train.*` and `infer.*` retain their domain semantics. Two entry points share an internal executor only when they represent the exact same underlying capability—never maintain two parallel authorization, state, or billing stacks. Keep existing public commands alive during migration; decide whether to deprecate redundant entry points separately only after task packages have migrated and equivalence acceptance has passed. Rollbacks affect subsequent new runs only, while in-flight executions clean up according to their original receipts.

**First deliverable:** PR 1 should include one readable lease-free data source, one existing compute backend exposing only authorized status, and a shared discovery-and-denial test suite. Downstream task migrations must not be a prerequisite for validating this core path.
