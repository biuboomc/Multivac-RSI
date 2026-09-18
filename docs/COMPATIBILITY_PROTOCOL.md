# Compatibility protocol (v1)

The compatibility layer is the boundary between the small RSI core and real
instances.  It exposes capabilities and mutable targets, and supplies the
work container in which the agent can compose its own tools and workflow.

```python
class CompatibilityLayer(Protocol):
    def describe(self, scope: TargetScope | None = None) -> CompatibilityView: ...
    def open_work_container(self, spec: WorkContainerSpec | None = None) -> WorkContainer: ...
```

`CompatibilityView` contains an honest backend capability declaration, an
optional feature set (for example `image.build`, `image.push` or
`container.run`), a resource map, and the target descriptors visible under the
current scope.  A target descriptor is deliberately small: an id, free-form
kind label, availability, observability, mutability, the operations it
supports, required resource keys, and optional adapter metadata.  Callers use
`select_viable_targets` to intersect scope with resource/capability filters.

## Targets

`TargetMode.OPEN` exposes all available registered targets.  `TargetMode.FIXED`
filters the same catalog through a human-provided allow-list.  Fixed mode is a
configuration of open mode, not a second kernel.

Availability is dynamic.  A target that needs a capability the backend lacks
(for example, weights when no GPU trainer exists) is simply unavailable or is
rejected by the adapter with a typed reason.

## Work container

`WorkContainer` is a small wrapper around the existing compute lease.  It
provides `exec`, `put`, `get` and `logs` while keeping backend handles and
credentials private.  Its default strict-policy role is `WORKER`, which has no
implicit host/archive mounts; adapters must still reject any direct mount of a
real workspace.  Existing host-side improvers remain supported; moving the
agent process itself into this unit is a later runner concern.

When the compatibility view advertises `image.build` or `container.run`, the
agent context may also expose the optional `DockerRuntime`.  It runs Docker CLI
inside the isolated work container, defaults child containers to
`--network=none`, and never accepts host bind mounts.  `image.push` remains an
adapter/registry operation; credentials are not part of the agent context.

## Physical partitioning

The logical blocks are not physical scheduling units.  An adapter may fuse
steps that share a medium and trust boundary, or split them when they cross a
process, container, node, API or human-approval boundary.  Cross-medium data is
passed through adapter-defined artifacts or messages; the core does not impose
what the agent must store.


Scheduler verbs such as `rjob stop` versus `rjob delete`, GPU ceilings, and
mount policy are adapter (or Host budget / role-policy) settings. Replacing
a backend replaces that configuration. It does not change the kernel cycle:
the subject still only sees a work container and lease/release.

### Plan compilation (Iteration 8)

`rsiplat.plan_compile.compile_cycle_plan` turns a `LogicalCycleIntent` plus the
available backends into an ordered `ExecutionPlan`.  Each compute step carries
the chosen `backend_id` (`Capabilities.name`).  Stub adapters
(`RjobRlaunchBackend`, `ApptainerSlurmBackend`, `KubernetesBackend`, …) must
return `supports("lifecycle") is False` so the compiler raises
`MediumUnsupportedError` instead of pretending they can run.  Silent medium
downgrades are forbidden unless the caller passes `allow_fallback=True`.
`Host.compile_cycle_plan` is a thin helper; execution still uses
`InnerLoop` / `WorkContainer` / `KernelCycleImprover`.
