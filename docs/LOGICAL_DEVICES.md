# Logical Devices & Controlled Interaction

> A **Logical Device** is an external entity that exposes a set of capabilities through a Host-controlled interface.

This guide documents the implemented Logical Device subsystem specified in [RFC_LOGICAL_DEVICES.md](RFC_LOGICAL_DEVICES.md).

## 1. Core Concepts

- **Component vs. Collection**:
  - A **Component** provider exposes a single member (`len(provider.members()) == 1`); run bindings may omit `member` or pass it explicitly with identical behavior.
  - A **Collection** provider exposes multiple selectable members (for example `spatialrt` exposing `nav3d`, `isaaclab`, `robocasa_vla`, or a multi-camera sensor rig). Collection bindings **must** explicitly select `member` — wildcard grants across a Collection are rejected at bind time.
- **Capabilities & Access Modes**:
  - Capabilities declare a family (`observe`, `act`, `collect`, `execute`, `manage`) and permitted access modes (`managed` or `leased`).
  - **`managed`**: invoked through `AgentGate` via `device.call` with strict JSON Schema validation, descriptor revision pinning, fsync-backed pre-side-effect idempotency, and Host-gated artifact publication.
  - **`leased`**: executed inside an approved compute lease via existing `lease.request` / `lease.exec` / `lease.release` entry points. Calling `device.call` on a `leased` capability is refused with `wrong_access_mode` and points to the permitted lease entry points without auto-allocating compute.
- **Fail-Closed Binding & Permission Intersection**:
  - Effective authority is strictly `device ∩ site ∩ task ∩ run`, with numeric limits clamped by `min`.
  - Reserved namespaces (`eval.*`, `compute.lease.*`), missing executors, unsupported JSON Schema keywords, unknown top-level fields, `x-scp-caller: "trusted"` / `x-scp-resource` injection, hot-swapping live bindings, and resume digest mismatches are all rejected fail-closed.
- **Observation Discovery vs. Publication**:
  - Binding a device discovers its declared `observation_sources` (`published: false`), but **never auto-publishes**.
  - Publication requires an explicit `ObservationBindingRule` checked by `ArtifactPublisher` (ownership, path confinement, no symlinks, content-digest sealing via `multivac_rsi.observation.sealing`, extension/size limits, and audience authorization).
  - `step_request` and `session_inline` deliveries cannot be granted to `outer_agent`.

## 2. AgentGate Operations (`device.*`)

| Operation | Required / Optional Fields | Behavior |
|---|---|---|
| `device.list` | *(none)* | Lists devices visible to the caller's audience with `device_id`, `device_class`, and `descriptor_revision`. |
| `device.describe` | `device_id` | Returns projected authorized capabilities, limits, input/result schemas (trusted/resource fields stripped), `descriptor_revision`, and invocation guidance. |
| `device.call` | `device_id`, `capability_id`, `expected_descriptor_revision`, `request_id`, `arguments` | Dispatches a `managed` capability with concurrent deduplication and restart-safe idempotency. Returns `operation_id`, `status`, and validated `result` / `artifact_refs` / `lease_refs`. |
| `device.state` | `device_id`, optional `operation_id` | Without `operation_id`, returns restricted `scp-lab.device-state.v0.1` state. With `operation_id`, reconciles non-terminal/`unknown` operations via `lookup()` for the owning caller only. |

## 3. Writing a New Logical Device Plugin (Zero Core Edits)

New devices plug into `LogicalDeviceRegistry` via the `multivac_rsi.logical_devices` Python entry-point group without modifying `src/multivac_rsi/logical_devices/`:

```toml
[project.entry-points."multivac_rsi.logical_devices"]
my_device = "my_package.logical_device:MyDeviceProvider"
```

Implement three lightweight protocols from `multivac_rsi.logical_devices.contracts`:
1. `DeviceProvider` (`members()`, `open(member, options)`) — discovery must never allocate compute.
2. `LogicalDevice` (`describe()`, `state()`, `close()`) — `close()` must be idempotent and never close shared Host services.
3. `ManagedOperations` (`submit(ctx, capability_id, arguments)`, `lookup(ctx, operation_id)`) — implement only for devices supporting `managed` capabilities; `leased`-only devices omit `ManagedOperations` and declare `leased_entry.operations`.

Reference implementations:
- Built-ins: `src/multivac_rsi/logical_devices/builtins.py` (`ReadOnlyDatasetProvider`, `ComputeStatusDeviceProvider`)
- OSWorld (`managed`): `plugins/multivac-rsi-evals-osworld/src/multivac_rsi_evals_osworld/logical_device.py`
- SpatialRT (`leased` Collection): `plugins/multivac-rsi-evals-spatialrt/src/multivac_rsi_evals_spatialrt/logical_device.py`
- μ-Bench Audio (`managed`): `plugins/multivac-rsi-evals-mubench/src/multivac_rsi_evals_mubench/logical_device.py`
- Example Camera & Standalone Data Source: `examples/logical_devices/camera_device.py`, `examples/logical_devices/datasource_device.py`

## 4. Run Configuration Examples

All example configurations declare optional top-level `logical_devices` entries validated at load time by `RunConfig.load()`:
- `examples/run_configs/logical_devices_osworld_managed.json`
- `examples/run_configs/logical_devices_spatialrt_leased.json`
- `examples/run_configs/logical_devices_mubench_audio.json`

## 5. Verification Status Matrix (Simulated vs. Real Device)

Every device below explicitly separates **Simulated / Fixture Verified** status from **Real Hardware / VM / Live GPU Verified** status (RFC §7):

| Provider / Device | Access Mode | Topology | Simulated / Fixture Verified | Real Hardware / VM / Live GPU Verified | Notes |
|---|---|---|---|---|---|
| `dataset.readonly` (`ReadOnlyDatasetProvider`) | `managed` | Component / Collection | **Passed** (`tests/test_logical_devices_pr1.py`) | N/A (in-process read-only data) | Lease-free; split isolation verified. |
| `compute.status` (`ComputeStatusDeviceProvider`) | `managed` + `leased` view | Component | **Passed** (`tests/test_logical_devices_pr1.py`, `pr2.py`) | **Passed** on local process `PolicyGateway` | Reuses bound `PolicyGateway`; single lease settlement verified. |
| `osworld` (`desktop.collect`) | `managed` | Component | **Passed** (`tests/test_logical_devices_pr3a_osworld.py`) | **Pending separate live VM schedule** | Shared executor with `cua_rollout`; shared driver / base target / candidate paths + held-out zero-VM refusal verified in fixture harness. |
| `spatialrt` (`sim.collect`) | `leased` | Collection (`nav3d`, `isaaclab`, `robocasa_vla`) | **Passed** (`tests/test_logical_devices_pr3b_spatialrt.py`) | **Pending separate live GPU schedule** | Per-track obs/action/export contracts (incl. `isaaclab` primary-view-only `save_frames`), mount isolation, and `PolicyGateway` lease exec/abnormal-exit/release verified in fixture harness. |
| `mubench` (`audio.observe`, `audio.collect`) | `managed` | Component (`duplex_audio`) | **Passed** (`tests/test_logical_devices_pr4_extensions.py`) | **Not yet live-tested** (`simulated_fixture`) | Plugs in with zero core dispatch changes; blocks `validation`/`unseen`/`heldout` splits. |
| `examples/logical_devices/camera_device.py` | `managed` | Component / Collection | **Passed** (`tests/test_logical_devices_pr4_extensions.py`) | **Not physical camera hardware** (`simulated_fixture`) | Reference sensor example with `ArtifactPublisher` gating. |
| `examples/logical_devices/datasource_device.py` | `managed` | Collection | **Passed** (`tests/test_logical_devices_pr4_extensions.py`) | N/A (reference dataset catalog) | Lease-free batch sampling with `max_batch_size` clamp. |
