# Three Kinds of Registration; Everything Else Is Configuration

Facing `Multivac-RSI`, only **three things count as registration**:

1. **Device registrations** — integrating a compute substrate, where one backend is one device;
2. **Library registrations** — adapting an external library onto the platform's `Unified Loop`;
3. **Algorithm registrations** — `multivac_rsi.loop_operations`.

Everything else a user writes is **configuration**: task packages, run configurations, and the machine-local site profile. Picking the name of an already-registered plugin is not registering it. Earlier documentation in this repository referred to many configuration choices as "registration"; this page corrects that terminology.

This document describes the entry point and current state of each of the three kinds of registration, and closes with two numbers: how many entry-point groups the codebase actually reads by group name, and how many `pyproject.toml` declares. Those two numbers differ, and the exact gap is accounted for below.

## 1. Device registrations

A compute backend is a device. Whatever you connect implements the single protocol in `src/multivac_rsi/compute/backend.py`: `provision` / `lease` / `wait` / `exec` / `logs` / `put` / `get` / `release` / `usage`, plus an honest `capabilities()` declaration. The gateway compares the resolved policy against that capability declaration and refuses unsupported requests rather than silently degrading (`src/multivac_rsi/compute/gateway.py`). Nothing above it — gateway, leases, services, or the `Unified Loop` — knows whether the device underneath is a sibling Docker container, an Apptainer job on Slurm, an `rjob`/`rlaunch` pod, a Kubernetes Pod, a sandbox service, or a containerless training API call.

There are two integration paths, and both are device registrations:

* In-process registration: `multivac_rsi.compute.backends.register("name", factory)`;
* Entry-point group `multivac_rsi.backends`: dynamically auto-discovered (`available()` / `get_backend()`) by `src/multivac_rsi/compute/backends/__init__.py` (`ENTRY_POINT_GROUP`), allowing a run configuration to reference installed extension backends directly by name in `compute.backend` without repeating them in `plugins.compute`; `plugins.compute` remains supported for explicit allowlisting or loading a backend bundled inside a task package via `plugin_reference`.

The platform's built-in backends live in `_BUILTINS` (`builtin_backends()`) in `src/multivac_rsi/compute/backends/__init__.py`, named `local` and `docker`; scheduler backends such as `rjob`, `rjob-container`, `rjob-gpu-render`, `mock-rjob`, and `mock-sandbox` are provided via entry points by standalone plugin distributions (such as `plugins/multivac-rsi-runtime-rjob/`). Neither extension entry points nor `plugins.compute` may shadow those built-in backend names. `pyproject.toml` declares nothing under `multivac_rsi.backends` — this group is a pure extension point for backends not shipped in core.

The named device-capability vocabulary for units and hosts (`src/multivac_rsi/compute/devices.py`) is extensible in the same way: built-in devices `kvm`, `container`, and `egl` are defined in `BUILTIN_DEVICE_SPECS`, while additional device specifications (`DeviceSpec`) can be registered in-process via `register_device_spec()` or dynamically discovered through the pure-extension entry-point group `multivac_rsi.devices` (which `pyproject.toml` likewise leaves undeclared). Remote devices without local device nodes and without a custom `detector` default to undetected (fail-closed) in `detect_host_devices()`.

### Today there is only one device class

Every backend is wrapped as an SCP-Lab device with a uniform device descriptor, state machine, execution journal, and error codes, recording execution events to `<run_dir>/compute_device.jsonl` (`src/multivac_rsi/compute/scp_profile.py`, `device_runtime.py`; see [SCP-Lab Compute Device Profile](SCP_LAB_COMPUTE_PROFILE.md) for the protocol).

The device class is defined in `DEVICE_CLASS` in `src/multivac_rsi/compute/scp_profile.py` with the value `compute_backend`. **This is the only device class that exists in the platform.** By design, the device layer could describe other things — a laboratory instrument, a robotic arm, a simulator — but that is an architectural allowance, not a verified fact: a second device class has never been integrated, so that generality has never been exercised by any run. Readers of this layer should treat it according to what it actually carries today: a compute backend.

## 2. Library registrations

A library registration adapts an **external library** onto the platform's `Unified Loop` so that its components line up with the platform's execution slots. Adaptation happens at the **library** level, not the individual algorithm level: once a library is adapted, every algorithm inside that library becomes usable without writing a separate adapter per algorithm.

Which contract a library binds to is determined by what it does (`ROLES` in `src/multivac_rsi/library_catalog.py`): `train`, `infer`, `eval`, `perf`, `base`, or `algorithm`. The platform itself installs none of these libraries: when a run selects an adapter, a Host-side preparation step installs that adapter's dependencies into its own pinned image ([Framework Image Preparation](FRAMEWORK_IMAGE_PREPARATION.md)). Consequently, the catalog is not an inventory of "what is installed where," but a catalog of "what a configuration can ask for by name," each carrying an honest status.

For per-library status, see [Library Support Matrix](LIBRARY_SUPPORT.md); for aggregate counts and current blockers, see [Delivery State](DELIVERY_STATE.md). The catalog and documentation are kept aligned by `tests/test_library_catalog.py`, and every entry claiming a code-backed status must have an entry point that actually resolves.

### Managed model services are the same kind of registration

Spinning up an OpenAI-compatible endpoint as a "managed model service" for a run's Driver is also a library registration. The contract is `ManagedModelService` in `src/multivac_rsi/driver_services/contract.py`, which is agnostic to any serving library: the `DEPLOY` lease, weight transfer, staging of the platform runtime, address observation, readiness polling, process identity binding, request-bound probing, fixed one-token settlement, and audited receipt all live inside the contract. Only the parts genuinely specific to the serving library remain for the implementation: the `argv` that launches its server, how its model listing confirms the configured context length, and the probe proving that it enforces that bound.

Adding another serving library therefore means adding one entry-point line under `multivac_rsi.driver_services` pointing to a `ManagedModelService` subclass, with zero changes to the platform. Today two are registered: `managed-vllm` and `managed-sglang`. See [Managed Driver Services](MANAGED_DRIVER_SERVICES.md).

## 3. Algorithm registrations

Algorithm registration is the entry-point group `multivac_rsi.loop_operations` (`OPERATION_GROUP` in `src/multivac_rsi/loop_runner.py`). An algorithm object is an operation placed at [a position in the improvement loop](IMPROVEMENT_LOOP_STEPS.md).

This group was originally **left empty on purpose**: the platform provides the pipeline, not the search method. The algorithms that have run on top of it — RSIHub's hill climb, FlashRSI's OPRO, RSIHub's hyperagents — are selected from task or algorithm packages using the `package:` form of `plugin_reference` and ship alongside the task rather than with the platform (see [Plugin References](PLUGIN_REFERENCES.md) and `examples/algorithm_packages/`).

Today the group contains **one** entry, solely because something that was not an inherent platform capability had previously been hardcoded as one: layering. `src/multivac_rsi/loop_operations/layer.py` is that single entry, registered under the name `layer`. This is not an exception to the rule above — it is the rule itself: an algorithm that happens to ship with the platform is still registered where algorithms are registered and selected through the exact same mechanism as operations bundled in a task package. What would violate the rule is stuffing **methods** into core for convenience — a mutation operator, a selection rule, or a gate policy. There are none today.

### Two adapted baseline algorithms live in `loop_operations/` and are **deliberately unregistered**

Three additional modules reside under `src/multivac_rsi/loop_operations/` and **do not appear in any entry-point group**:

| Module | What it is |
| --- | --- |
| `rsihub.py` | RSIHub's nine stages. Loop positions are determined not by stage names, but by `loop_structure.RSIHUB_STAGE_POSITIONS`: `select` / `rollout` / `analyze` fill `observe`, `mutate` fills `change`, `novelty` / `validate` sit on `change->experiment`, and `reflect` / `gate` / `record` sit on `experiment->observe`. |
| `flashrsi.py` | FlashRSI's coarse-grained `evolve`. A **single execution** spans all three positions — `observe`, `change`, and `experiment` (`covers`) — rather than being invoked three separate times. |
| `part_edit.py` | The shared helper both algorithms need and neither should duplicate: a candidate part is often a **directory**. EPFL's solver part is `solver/`, and the checker runs `sh {solver}/run.sh`, so dropping a single text file in place submits an unrunnable candidate. This module rewrites the single file named by configuration inside the part and submits a copy of the entire part directory. |

**Why they are not registered.** The comment on `multivac_rsi.loop_operations` in `pyproject.toml` states that this group should stay empty — the platform provides the pipeline, not the method. An adapted external baseline algorithm is the very definition of a "method," and registering it would break the rule in the previous section for the first time. Instead, the two validation run configurations address their code directly via the **importable attribute** form of [Plugin References](PLUGIN_REFERENCES.md), for example:

```json
{"name": "select", "plugin": "rsihub.select"}
```

(`examples/run_configs/val_epfl6_rsihub.json`, `val_epfl6_flashrsi.json`). To this day, the group still contains **only `layer`** — countable directly in `pyproject.toml`.

**What runs of those two algorithms did and did not demonstrate** is documented in item 6 of the [AC001 Release Notes](RELEASE_NOTES.md). The short version: the loop mechanism executed end-to-end, those runs do not establish the scientific merit of either algorithm, and counting receipt rows as candidate count would overstate the search volume.

## Everything else is configuration

Every difference between one run and another lives in three artifacts:

| Artifact | What it specifies | Where it lives |
| --- | --- | --- |
| Task package | What the task is, how it is scored, and what the Agent is allowed to see | `examples/task_packages/<task>/`; see [Task Package](TASK_PACKAGE.md) for the format |
| Run configuration | Which plugins, budgets, Agent, and loop topology this run uses | `examples/run_configs/`, with reusable fragments in `examples/config_fragments/` |
| Site profile | Local cluster directories, gateway addresses, image registries, and credential file paths | `$XDG_CONFIG_HOME/multivac-rsi/site.json`, one per machine, never committed to any checkout |

All of the items below are **selection points inside configuration**, not a fourth category of registration, and documentation should stop calling them registrations:

* Which evaluation plugin a task uses (`multivac_rsi.task_evaluations`);
* Which task setup a task uses (`multivac_rsi.task_setups`);
* Which harness engine the Agent uses (`agent.harness`);
* Which request-bounds check the Driver uses (`multivac_rsi.driver_bounds`);
* Which review rule the Monitor uses (`multivac_rsi.monitor_reviews`);
* Which activation policy the layer algorithm uses (`multivac_rsi.layer_activations`, which is **that algorithm's own** group rather than a platform-wide selection point).

## Entry-point groups read by code vs. declared in `pyproject.toml`

These two counts differ, and that fact needs to be stated explicitly so readers of `pyproject.toml` do not mistake it for the complete list.

**Entry-point groups read by group name in code: 17.** How this was counted: every `"multivac_rsi.*"` string literal used as an entry-point group name under `src/` was located and traced at each call site.

| Group name | Where code reads it | Entries declared in root `pyproject.toml` |
| --- | --- | --- |
| `multivac_rsi.runtimes` | `compute/backends/__init__.py` (`CANONICAL_ENTRY_POINT_GROUP`, canonical runtime auto-discovery), `run_config.py` | 0 |
| `multivac_rsi.backends` | `compute/backends/__init__.py` (`ENTRY_POINT_GROUP`, legacy-compatible auto-discovery), `run_config.py` | 0 |
| `multivac_rsi.runtime_deployments` | `compute/deployment_hooks.py` (`CANONICAL_ENTRY_POINT_GROUP`, canonical deployment/placement hooks) | 0 |
| `multivac_rsi.backend_deployments` | `compute/deployment_hooks.py` (`ENTRY_POINT_GROUP`, legacy-compatible deployment/placement hooks) | 0 |
| `multivac_rsi.devices` | `compute/devices.py` (`ENTRY_POINT_GROUP`, dynamic device specification extensions) | 0 |
| `multivac_rsi.adapters` | `adapters.py`, `run_config.py`, `evaluation_execution.py` | 0 |
| `multivac_rsi.task_setups` | `run_config.py` | 2 |
| `multivac_rsi.task_evaluations` | `ENTRY_POINT_GROUP` in `task_evaluation.py` | 1 (`layer`; all scorers live in their own distributions under `plugins/`) |
| `multivac_rsi.trainers` | `TRAINER_ENTRY_POINT_GROUP` in `training_runtime.py` | 0 (3 entries in `multivac-rsi-trainers-builtin`) |
| `multivac_rsi.evaluation_adapters` | `ADAPTER_GROUP` in `evaluation_runtime.py` | 0 (14 entries in `multivac-rsi-evals-frameworks`) |
| `multivac_rsi.driver_services` | `run_config.py` | 2 |
| `multivac_rsi.driver_bounds` | `driver_transport.py` | 2 |
| `multivac_rsi.monitor_reviews` | `MONITOR_REVIEW_GROUP` in `monitor.py` | 1 |
| `multivac_rsi.loop_operations` | `OPERATION_GROUP` in `loop_runner.py` | 1 |
| `multivac_rsi.harness_engines` | `ENTRY_POINT_GROUP` in `harness_engine.py` | 0 |
| `multivac_rsi.layer_activations` | `ACTIVATION_GROUP` in `loop_operations/layer.py` | 0 |
| `multivac_rsi.agent_profiles` | `ENTRY_POINT_GROUP` in `agent_profiles.py` (dynamically loads `agent.profile` preset extensions) | 0 |

**`multivac_rsi.*` groups declared in `pyproject.toml`: 6** — `loop_operations`, `task_setups`, `task_evaluations`, `monitor_reviews`, `driver_bounds`, and `driver_services`. Those 6 section headers (plus `console_scripts`) are what appear in an installed `src/multivac_rsi.egg-info/entry_points.txt`.

The remaining 11 — `multivac_rsi.runtimes`, `multivac_rsi.backends`, `multivac_rsi.runtime_deployments`, `multivac_rsi.backend_deployments`, `multivac_rsi.devices`, `multivac_rsi.adapters`, `multivac_rsi.trainers`, `multivac_rsi.evaluation_adapters`, `multivac_rsi.harness_engines`, `multivac_rsi.layer_activations`, and `multivac_rsi.agent_profiles` — are **pure extension points**: the codebase reads them, while the core platform ships zero entries inside them.

**Evaluation plugins do not belong to the core platform.** Under `multivac_rsi.task_evaluations`, core ships only `layer` (a selection role, not a scorer); GPQA, AIME, Harbor, AAR, ai4ai, solvers, and framework adapters are separate distributions under `plugins/<dist>/`, each with its own `pyproject.toml`, discovered by the platform solely through entry points just like any third-party plugin. In the source tree, `plugins/` is a location (analogous to `site-packages`), not a central registry table; inside a frozen snapshot, their distribution metadata is generated alongside core metadata by `multivac_rsi.snapshot_metadata`. See Section 7 of [Evaluation Plugin Groups](EVALUATION_PLUGIN_GROUPS.md) for details.

**A `0` in the right-hand column means "core ships nothing in this group," not "nothing reads this group."** That distinction must be explicit because it recently misled a reader into concluding from the `0` in `pyproject.toml` that `multivac_rsi.adapters` does not exist. It does exist and is actively read — `AdapterRegistry.load_entry_points` in `multivac_rsi/adapters.py` queries that group name by default, and `evaluation_execution.py` filters the selected entries from it. If an external distribution registers an adapter under `multivac_rsi.adapters`, a run configuration can select it by name today without changing a single line of code in this repository — which is the exact purpose of the original four zero-entry groups (`backends`, `adapters`, `harness_engines`, and `layer_activations`): the first two let external distributions register their own backends and adapters, while the latter two each have a specific structural reason explained below.

### Why harness engines are declared in code while the entry-point group is additive

The harness engines bundled with the platform are declared in code in `BUILTIN_ENGINES` inside `src/multivac_rsi/harness_engine.py`: `claude-code`, `codex`, `dsh`, `opencode`, and `pi`. The entry-point group `multivac_rsi.harness_engines` is **strictly additive** — external distributions use it to install an engine not shipped with the platform. Any entry in that group colliding with a built-in engine name is rejected, so declaring the built-in engines in `pyproject.toml` as well would only cause the Python package `multivac_rsi` to reject its own metadata.

This rule is not a stylistic preference; doing it the other way prevents runs from starting at all: **an entry-point group cannot reach the worker.** The platform must resolve `agent.harness` in two places, neither of which naturally carries installed distribution metadata:

* The controller runs from a `git archive HEAD` snapshot mounted on `PYTHONPATH`; `src/multivac_rsi.egg-info` is gitignored, so `git archive` does not emit it (it is now generated into the snapshot post-archive by `multivac_rsi.snapshot_metadata`, as explained in the next section; the worker constraint below is unaffected, and that is where this requirement stands permanently).
* The worker runs from the protected runtime bundle, every member of which must reside strictly inside `src/multivac_rsi/` (`src/multivac_rsi/protected_runtime.py`, `src/multivac_rsi/compute/runtime_install.py`), a boundary that by design excludes `src/multivac_rsi.egg-info/`.

A table written only in distribution metadata is a table that never reaches the code that needs it. A table written inside a Python module travels wherever the module travels. Missing this once caused **every run to halt on its very first line** with `ValueError: unknown harness`.

Running `python -m multivac_rsi.harness_engine` prints the full registry along with each engine's requirements.

### Distribution metadata in a snapshot is generated, not committed

`src/multivac_rsi.egg-info` is a build artifact listed in `.gitignore`, so `git archive` never writes it. Because the controller executes out of an extracted `git archive HEAD` snapshot on `PYTHONPATH`, `importlib.metadata` **could not find the distribution for the Python package `multivac_rsi`** inside the tree the controller was actually running; every "group read by code" in the table above resolved to 0 entries, and startup halted at the first validation check:

```
ValueError: plugin selection requires exactly one multivac_rsi.task_setups:configured; found 0
```

This is not hypothetical. Out of 130 `platform-snapshot-*` directories under the snapshots root of our deployment, **only one** contained `src/multivac_rsi.egg-info`, copied in by hand; every recent successful run had executed off that single tree. (That directory contained 365 entries total, the rest being other files; snapshots must be counted by matching `platform-snapshot-*`, so `ls | wc -l` returning 365 was not the snapshot count.) `verify_snapshot` later learned to reject such snapshots — rightly so, because the tree the controller was running did not match the commit it reported — **without anything replacing that metadata**, leaving newly archived snapshots unable to launch a single run.

`multivac_rsi.snapshot_metadata` now generates it: reading the snapshot's own `pyproject.toml`, it writes `PKG-INFO`, `entry_points.txt`, and `top_level.txt` prior to `chmod -R a-w`. On this repository, the `entry_points.txt` it generates is **byte-for-byte identical** to the file written by `setuptools`.

**How "generated" is distinguished from "hand-copied."** The dividing line is that generated bytes are a pure function of the commit and can be recomputed and compared at any time; hand-edited files cannot. Accordingly, `verify_snapshot` no longer treats that directory as "unexpected untracked files," but instead recomputes the expected bytes from the snapshot's own `pyproject.toml` and compares every file byte for byte:

- Bytes match -> it is the generated metadata; verification passes.
- Bytes differ, or any extra file appears under that directory -> reported like any other modification and startup is refused. The hand-copied directory was rejected for exactly this reason (it also carried `requires.txt` and `dependency_links.txt`, and its `PKG-INFO` did not match the generated form). As a bonus, this check catches "metadata out of sync with the adjacent source tree" — something no previous check could observe.
- **Missing** metadata files are not treated as an error: snapshots archived before this mechanism existed have none of them, and rejecting them would merely relocate the blocker rather than clear it. Instead, legacy snapshots are completed in place (`complete_metadata`), and only after `verify_snapshot` has already verified every archived source path byte for byte.

To state the guarantee precisely: this proves that "this tree = that commit + the metadata deterministically generated from that commit," not "nobody ever touched the filesystem." A file whose bytes are identical to the generated output **is** the generated output regardless of who wrote the bytes; for a deterministic derived artifact, distinguishing provenance beyond byte identity is neither possible nor necessary.

### Should these tables live in entry-point metadata or in code like harness engines?

**Conclusion: in-code tables are the destination; generated snapshot metadata is the bridge.** Today we use the bridge because five validation runs were blocked on this exact gap.

The argument in the preceding section ("an entry-point group cannot reach the worker") rests on two legs, and generating snapshot metadata removes only one of them — halfway:

* **The controller leg is gone.** Snapshots now carry generated metadata, so the controller can resolve entry points.
* **The worker leg remains, and generating metadata can never fix it.** Every member of a protected runtime bundle must live inside `src/<package>/` (the Python package `multivac_rsi` or a plugin's own package), which by design cannot hold `*.egg-info/`. Consequently, evaluation adapters on the worker do not rely on entry points: the controller resolves `module:attr` and passes it to the worker, while the code itself travels with the digest-verified runtime bundle.

Therefore: any group that **the worker must resolve on its own** can never receive distribution metadata no matter how it is generated, and must be an in-code table — that is why `harness_engine.BUILTIN_ENGINES` exists, and not a single word of its rationale comment changes. Any group **resolved only on the controller** (`task_setups`, `task_evaluations`, `driver_services`, `driver_bounds`, `monitor_reviews`, `loop_operations`) can make do with generated metadata today.

"Good enough for today" is not the same as "right." Reshaping those six groups after `harness_engine` — **declaring core's own entries in code while continuing to read the entry-point group additively** for external distributions — delivers both properties at once: the table travels with the module, and the extension point stays open. Once done, `pyproject.toml` declares zero entries in those groups, snapshots need zero generated metadata for core plugins, `verify_snapshot` returns to checking "purely a `git archive`," and the entire metadata exception above (along with the correctness surface it must maintain) disappears. A table written only in metadata cannot follow the code that needs it; an exception in verification is a surface that must be kept bug-free forever.

**Why this refactor was not done immediately.** It is straightforward in principle but wide in blast radius: six groups, twenty-three entries across core and bundled plugins, and every call site that loads them (`task_evaluation.ENTRY_POINT_GROUP`, `monitor.MONITOR_REVIEW_GROUP`, `loop_runner.OPERATION_GROUP`, `driver_transport`, `run_config`). In particular, `[scorer]` / `[selection]` roles in `task_evaluations` currently piggyback on `EntryPoint.extras` in entry-point syntax, so moving to an in-code table first requires an explicit in-code representation of plugin roles. None of that should be improvised while unblocking a release — doing so only manufactures a second release blocker. When the refactor is scheduled, this section records its rationale.

That `EntryPoint.extras` piggyback also leaves a loophole that should be closed alongside the refactor: role checking currently boils down to a `selection_free` attribute on the class, meaning a plugin registered with `[scorer]` whose `bind()` registers nothing at all would still pass validation. Today that loophole is unexploited (eight of nine entries, i.e., every `[scorer]`, genuinely bind a scorer), **verified by manual audit rather than guarded by a permanent test** — see item 8 in [Known Issues](KNOWN_ISSUES.md).

### `multivac_rsi.layer_activations` belongs to the layer algorithm itself

This group is used by the `multivac_rsi.loop_operations.layer` algorithm object to resolve custom activation policies beyond its two built-in policies. The platform's `pyproject.toml` has never declared entries in it and still does not. Like `multivac_rsi.harness_engines`, it is read additively for policies supplied by external distributions. Because it is not a platform-wide selection point, it does not constitute a fourth category of registration either.

### Observation Channel Extension Groups (`observation_sources`, `observation_deliveries`, `observation_transforms`)

`src/multivac_rsi/observation/` keeps its security kernel (`roles`, `sealing`, `capabilities`, `plan`, `derived`) and zero-dependency built-ins (`workspace_files`/`environment_step`/`instance_files`; `workspace_file`/`step_request`/`session_inline`; `identity` transform; PNG/JPEG/WebP, WAV/FLAC/MP3/OGG, MP4/WebM/MKV sniffers) in core so core-only installs work with zero plugins.

Three pure-extension entry-point groups (undeclared in the root `pyproject.toml`, auto-discovered dynamically via `plugin_reference.installed(...)` and `snapshot_metadata.py`) allow external or workspace distributions to extend observation sources, media sniffers/deliveries, and transforms fail-closed (refusing core shadowing, duplicate entry-point names, and non-conforming objects):

- `multivac_rsi.observation_sources` (`ObservationSourcePlugin`): registers custom source origins (`origin`, `modalities`, `requires_paths`, optional `validate_source(raw, label)` without overriding `id`/`modality`/`origin`/`visible_to`/`paths`).
- `multivac_rsi.observation_deliveries` (`ObservationMediaSnifferPlugin` / `ObservationDeliveryPlugin`): registers bounded-prefix (`<=256B`) media sniffers/media types or custom channel deliveries while core retains non-bypassable enforcement of `sealing.refuse_sealed()`, symlink refusal, single-channel claim, and budgets.
- `multivac_rsi.observation_transforms` (`Transform`): registers channel transforms validated at declaration time (`declared_transform()`) and executed during workspace indexing (`index_observations()`) with `PROVENANCE_FIELDS` (`transform`, `definition_sha256`, `input_sha256`) and mandatory output sealing checks.

The task-neutral reference plugin distribution `plugins/multivac-rsi-observation-builtin` registers `artifact_files` (`observation_sources`), `audio_opus` and `video_quicktime` (`observation_deliveries`), and `text_excerpt` and `video_keyframes` (`observation_transforms`).
