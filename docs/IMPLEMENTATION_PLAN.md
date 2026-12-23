# General-Purpose RSI Platform Implementation Plan

> **The following items referenced in this plan are not present in this repository** (verified 2026-11-08). The criterion is that "a referenced path that does not exist cannot serve as evidence"; the only place in the repository where this rule is enforced automatically is `check_citations` in `scripts/harness_availability_probe.py`, which guards only the single document it generates itself and **does not cover this file**, so the items below were audited manually:
> the scripts `scripts/e2e-option-a-nonstub-smoke.sh`, `scripts/e2e-recursive-rsi-smoke.sh`, and `scripts/e2e_option_a_nonstub_smoke.py` (there are no Option-A or recursive runners under `scripts/`), the unit test `tests/test_recursive_subject.py`, and the paths cited as evidence `artifacts/option-a-codex-model-connect/`, `artifacts/real-rjob-harness-smoke/`, and `artifacts/recursive-rsi-smoke/`. **Every "evidenced" claim resting on those paths lacks verifiable evidence in this tree.**
> What still exists are `scripts/e2e-real-rjob-gate-smoke.sh`, `scripts/e2e-real-rjob-harness-smoke.sh`, `scripts/e2e-real-rjob-harness-smoke-gpu1.sh`, and `scripts/e2e-nonstub-rjob-full-loop.sh`; the `artifacts/...` directories they write are **runtime artifacts** that do not ship with releases, rather than stale citations.

## Design Baseline

The goal is to build a domain-agnostic RSI platform for Multivac-RSI. The core defines only the minimal workflow; real-world models, code, tools, data, compute, and executors plug in through the compatibility layer.

```text
Initialize → Execute → Test / Observe → Brainstorm / Reflect / Improvement Plan → Loop
```

Humans set the goal. Whether the final goal has been achieved is determined by an external evaluator invisible to the agent. Internal tests may be built by the agent itself, supplied by humans, or a combination of both.

## Core Principles

1. **Separation of core and instance**: The core defines *what to do*; the compatibility layer defines *how to interface with reality*.
2. **Initialization is not creation ex nihilo**: The agent inventories existing resources and reorganizes resources, sets up its harness, tests, logging, and workflow inside the provisioned work container.
3. **Agent autonomy over workplace facilities**: The platform does not mandate a memory system, logging format, artifact store, test framework, or record schema; the agent builds them on demand.
4. **Open improvement targets**: The compatibility layer exposes the currently available improvable targets, and the agent chooses among them; humans can restrict the target set using a fixed allow-list.
5. **Independent external evaluation**: External test sets, evaluators, and final release judgments never enter the agent-visible surface.
6. **Partitioning by medium**: Three logical blocks do not equal three physical blocks. Execution splits when crossing processes, containers, nodes, APIs, or trust domains; within the same medium, blocks may be fused or further split along resource and failure boundaries.
7. **Recursive reuse of the same kernel**: The RSI process at any level can itself become the target of the next RSI level.
8. **Optional and isolated image capabilities**: `image.build`, `container.run`, and `image.push` are declared separately; handing the host Docker socket, the real host workspace, or registry credentials to the agent is prohibited.

## Current Code Foundation

Retain and continue reusing the existing infrastructure:

```text
ComputeBackend / PolicyGateway / Lease state machine
LocalProcessBackend and subsequent Docker, Slurm, rjob, and k8s adapters
VerifyService / Candidate
FeedbackChannel / Budget
ArtifactStore / Archive / Ledger   ← host-owned optional (not mandatory in the RSI kernel)
```

These modules serve as the compatibility layer and runtime foundation rather than mandatory new RSI semantics.
`Artifact` / `Archive` / `Ledger` are still wired by the Host and exposed to the agent client, but are marked **host-owned optional**: the agent may build its own workspace records, while legacy paths are retained for now (see Phase 7).

## Completed Foundational Scaffolding

- `workcontainer.py`: Work container wrapper hiding backend handles and providing `exec/put/get/logs`.
- `initialization.py`: Agent initialization protocol and `InitializationResult`.
- `kernel.py`: Minimal `Execute → Test/Observe → Reflect/Improve` kernel.
- `targets.py`: `OPEN` / `FIXED` improvement target catalog and filtering.
- `compatibility.py`: Compatibility layer `describe()` / `open_work_container()` protocol.
- `Host.initialize_agent()`: Creates the work container and invokes agent initialization.
- `InnerLoop(..., initializer=...)`: Runs initialization prior to entering the loop.
- `AgentContext.compatibility` and `AgentContext.work`: Expose the capability view and work container to the agent.
- `docs/RSI_CORE.md`: Kernel specification.
- `docs/COMPATIBILITY_PROTOCOL.md`: Compatibility layer protocol specification.

The legacy host-side improver API remains compatible; see CI or local `pytest` for the full test suite.

## Subsequent Implementation Phases

For image families and build milestones, see [IMAGE_PLAN.md](IMAGE_PLAN.md).

### Phase 1: Executor for the Unified Loop (Open-Source Harness)

The centerpiece is the RSI Unified Loop (Initialize → Execute → Test/Observe → Reflect/Improve), not the Host chatting with an agent. dsh / Codex / OpenCode / Pi are simply **open-source executors borrowed for the execute beat**; `run_turn` is the contract by which the loop invokes an executor for one turn of work and collects a `HarnessTurnResult`.

What must be solved:

- Launching the selected executor inside an isolated `WorkContainer` (packaging, process lifecycle, timeout reclamation);
- The **loop ↔ executor** invocation contract (not a Host ↔ agent chat session layer);
- Keeping external evaluation (HEVAL) and secrets outside the boundary invisible to the executor;
- Ensuring executor exceptions do not crash the loop (recorded in the ledger, halting cleanly on consecutive errors or budget exhaustion).

**Harness choice (settled):** Not tied to any single vendor product. Pluggable at runtime via adapters, and **must be open-source**. The platform specifies only the isolated work container, execution/information boundaries, and how the loop invokes the executor. Concrete models, tools, skills, sessions, and storage are supplied by the chosen open-source harness and its workspace configuration; no harness core is forked into this repository.

Wiring: `ThreeBlockKernel` execute = `HarnessExecutor` (`RSI_HARNESS` selects the engine); `KernelCycleImprover` drives one three-block cycle per `InnerLoop.step`. Legacy host-side `Improver` implementations (such as toy scripts) remain supported as a compatibility execution mode.

**Iteration 1 (real observe/improve semantics, wired):**
- Default `WorkspaceObserver`: runs internal checks from `.rsi/checks.json` / `RSI_INTERNAL_CHECKS` inside the workspace and produces a typed `Observation`; does not request HEVAL.
- **Product default = free exploration** (inside the harness session; outer budget, lease, and hidden HEVAL). The Host does not treat `InnerLoop` as the primary product path. `KeepGoalImprover` / `--own-loop` are marked deprecated; `TemplatePlanImprover` has been moved to module `multivac_rsi.runner.legacy_improve` (not exported from the top-level package).
- `PassThroughObserver` / `NextPlanImprover` remain available; unknown harness names are still rejected.

**Iteration 2 (work-container execute, wired; control-host `:full` smoke PASSED):**
- When `ctx.work` is ready, `HarnessExecutor` invokes `python -m multivac_rsi.runner.main` via `WorkContainer.exec` and parses JSON into `HarnessTurnResult`; when no container is present, it falls back to in-process execution.
- Optional: `WorkspaceObserver` runs checks inside the container; timeouts and exec failures map to `status=error` so the loop halts safely.
- Requests no HEVAL and forwards no host secrets to `exec`. Covered by `LocalProcessBackend` unit tests; control-host `:full` image smoke passed (image `7cdc9d222a98`).

**Iteration 3 (cycle persistence, wired):**
- Each completed `KernelCycleImprover.step` appends a lightweight `Observation` + `ImprovementPlan` (plus execution summary) to workspace `.rsi/cycles.jsonl` and refreshes `.rsi/last_cycle.json`; this is agent-visible workplace state, distinct from the host `ledger.jsonl`.
- The deprecated `legacy_improve.TemplatePlanImprover` (test/transition use only) can read recent cycle summaries for deterministic enrichment; the product path does not depend on it.
- Library API: `read_cycles(workspace) -> list[CycleRecord]`, `persist_cycle`, `format_history_for_prompt` (in module `multivac_rsi.runner.cycle_history`).
- Writes no host secrets and requests no HEVAL; `PassThroughObserver` / `NextPlanImprover` remain available.

### Phase 2: Agent-Owned Workplace

For self-referential harness iteration (configuration/plugin surface first, isolated builder for engine rebuilds), see [HARNESS_SELF_IMPROVEMENT.md](HARNESS_SELF_IMPROVEMENT.md).

Make initialization genuinely responsible for setting up the working environment:

- Discovering tools and resources exposed by the compatibility layer;
- Selecting or constructing internal tests;
- Choosing whether to create logs, memory, candidate management, and experiment records;
- Generating the first executable improvement plan.

The platform checks only whether initialization enables a cycle to begin, not which internal implementation the agent chose.

**Iteration 4 (workplace initializer, wired):**
- Default `WorkplaceInitializer` / `default_workplace_initializer()`: writes `.rsi/inventory.json` (short inventory of compatibility-layer targets/features/backend, with no host secrets), seeds `.rsi/checks.json` if missing (defaulting to `python -m compileall`), ensures `.rsi/` and an empty `cycles.jsonl` exist (**without** truncating existing cycle history), and writes `.rsi/initial_plan.json` along with `InitializationResult.state["plan_prompt"]`.
- `KernelCycleImprover(seed_from_workplace=True)` pulls the prompt for the first execute turn from `.rsi/initial_plan.json`; `Host.bootstrap_workplace()` provides a thin wrapper.
- Usage: `InnerLoop(host, KernelCycleImprover("stub"), initializer=WorkplaceInitializer())`.
- `NoopInitializer` remains available; does not request HEVAL.

**Iteration 5 (`DockerSiblingBackend`, wired):**
- Real minimal `DockerSiblingBackend` (`compute/backends/docker.py`): drives **sibling** containers from the host side via `docker` / `sudo -n docker`; does **not** mount `docker.sock` into the agent container; no `--privileged` and no host network; runs with `--cap-drop ALL` + `no-new-privileges`.
- Image: `LeaseSpec.image`, falling back to environment variable `RSI_RUNNER_IMAGE` (default `multivac-rsi-agent-runner:full`). Long-lived units run a bounded `--entrypoint sleep <N>` (`N` = lease duration + 600s, optionally capped lower by `placeholder_max_s`; see module `multivac_rsi.compute.placeholder`), followed by `exec` / `docker cp` / `rm -f`.
- Compatible with the existing `WorkContainer` / `CompatibilityLayer.open_work_container` / `KernelCycleImprover` path: swapping the backend on the Host is sufficient to execute inside a real Docker work container.
- `usage().gpu_*` and `Capabilities.measures_gpu_*` honestly report unmeasured (thin implementation).
- Unit tests mock `argv` and state transitions; integration tests run only when `DOCKER_AVAILABLE=1` and a daemon is reachable.

### Phase 3: Target Discovery and Open Mode

Extend `TargetDescriptor` strictly with capability metadata that is genuinely needed:

- Whether it is observable;
- Whether it is mutable;
- Whether required resources are available;
- Which operations are supported.

Target kinds are not pre-enumerated. Code, weights, harnesses, prompts, data, test pipelines, scheduling policies, and the RSI process itself are all registered through the compatibility layer.

`FIXED` mode simply applies a human allow-list filter over the `OPEN` catalog.

**Iteration 6 (target capabilities, wired):**
- `TargetDescriptor` adds `observable` / `mutable` (retaining existing `available` / `operations` / `requires`); `kind` remains a free-form adapter tag, **not** a hardcoded enum.
- Helpers: `resources_satisfied`, `is_viable`, `select_viable_targets`, `pick_selected_target`, `TargetCatalog.viable`. Resource keys come from compatibility-layer `resources`; non-empty `requires` referencing unknown resources are rejected.
- `WorkplaceInitializer` / `build_inventory` persist capability fields into `.rsi/inventory.json`; `build_initial_plan` lists only viable (`mutable` + resources satisfied) targets.
- Optional: `KernelCycleImprover` / deprecated legacy `TemplatePlan` record a deterministic preferred target ID in `ImprovementPlan.meta["selected_target"]` (no HEVAL).
- `FIXED` = allow-list ∩ `OPEN(available)`; unit tests cover allow-list, `OPEN`, resource-unavailable, and backward-compatible constructors.

### Phase 4: Concrete Runners for the Three-Block Kernel

Turn the three blocks from conceptual protocols into replaceable runtime units:

```text
Execute
  → Test / Observe
  → Brainstorm / Reflect / Improve
```

**Partially complete (Iteration 1):** `observe` defaults to `WorkspaceObserver`; on the `improve` side, Host `InnerLoop` scaffolding can still be wired (deprecated `KeepGoal` / legacy `TemplatePlan`), but **the primary product path is free exploration inside the harness**, without relying on the Host to author the next turn. Blocks hand off via `Observation` / `ImprovementPlan`; implementations remain replaceable.

**Partially complete (Iterations 2–4):** Work-container execute and checks are wired; control-host `:full` smoke passed; cycle history persists to `.rsi/cycles.jsonl` for multi-turn inspection; default `WorkplaceInitializer` scaffolds the agent workplace and produces the initial plan.

Remaining: Running an end-to-end improvement closed loop with a non-stub executor inside an isolated work-container / control-host `:full` (Iteration 5 provides the host-side `DockerSiblingBackend`; end-to-end non-stub runs still depend on control-host images and credentials).

### Phase 5: Recursive RSI

Add a recursive Subject wrapper:

```text
Level 0: Improve the target algorithm or Agent
Level 1: Improve Level 0's workflow
Level 2: Improve Level 1's improvement process
Level n: Improve Level n-1's RSI process
```

Every level reuses the same initialization and three-block kernel. Whether and which lower-level results a higher level saves and observes is decided by the higher-level agent itself; the platform provides only optional access channels.

**Iteration 7 (`RecursiveSubject`, wired):**
- `RecursiveSubject` in module `multivac_rsi.recursive`: wraps a lower-level `Improver` (typically `KernelCycleImprover`) as both an improvable target and an isomorphic `Executor`; does **not** introduce a second set of loop semantics.
- Higher-level `Execute` = up to `child_cycles` invocations of child `step`; optional channel `read_child_cycles` reads the lower level's `.rsi/cycles.jsonl` (used at the higher-level agent's discretion).
- Free-form `TargetDescriptor.kind` (default `rsi-process`); `TargetCatalog.register` and `FIXED` allow-lists can include recursive subject IDs.
- Depth cap `max_depth` (default 2); parent `BudgetView` gates every child step before execution; requests no HEVAL and injects no host secrets into the child workplace (following existing rules).
- `KernelCycleImprover(executor=subject)` reuses the identical `Improver` shape; `ThreeBlockKernel(subject, ...)` can also be wired directly.
- **Single-level E2E verification (2026-09-18, PM queue #3)**:
  `bash scripts/e2e-recursive-rsi-smoke.sh` →
  `artifacts/recursive-rsi-smoke/`.
  **Evidenced**: L0 = `KernelCycleImprover(HarnessExecutor("stub"))` wrapped by `RecursiveSubject` and driven by L1 `KernelCycleImprover(executor=subject)` completed "1 outer cycle wrapping inner child steps"; the `read_child_cycles` observation channel was exercised; L1 wrote the `.rsi/l1_meta_improve.json` trace; the main path remains `HarnessExecutor`.
  **Not evidenced**: Cross-level rewriting of lower-level `Improver` flow/configuration, real stacks at level ≥ 2, live CLI, or real rjob / control-host runs. Unit tests: `tests/test_recursive_subject.py`.

### Phase 6: Compatibility-Layer Adapters and Block Compilation

Compile logical workflows into physical execution plans:

- Local processes;
- Docker / containers;
- GPU training jobs;
- Slurm / rjob / k8s jobs;
- Remote training or inference APIs;
- Human confirmation gates.

Cross-medium transitions use adapter-defined messages or artifact references; same-medium steps can be fused or split. Adapters must declare capabilities honestly and fail explicitly when requirements cannot be met—no silent degradation.

**Iteration 8 (plan compile, wired):**
- Module `multivac_rsi.plan_compile`: compiles `LogicalCycleIntent` → `ExecutionPlan` / `PlanStep` via `compile_cycle_plan(...)`; steps follow
  `open_work → execute_harness → observe_checks → reflect_improve → persist_cycle` (with optional `human_confirm` / cross-medium transfer).
- Inputs: logical three-block preferences + available `ComputeBackend`/`Capabilities` + `NetworkMode` / image / GPU; outputs bind `backend_id` (`Capabilities.name`).
- **Explicit rejection**: raises `MediumUnsupportedError` when a requested medium is missing or lacks `supports("lifecycle")`; does **not** silently fall back from Docker→local or rjob→local by default (requires `allow_fallback=True`).
- Stub backends (`rjob` / `slurm` / `k8s` / ...) honestly report `supports("lifecycle") is False`; `LocalProcess` and `DockerSibling` report `True`.
- Thin wrapper: `Host.compile_cycle_plan(...)`; execution subsequently runs through the existing `InnerLoop` / `WorkContainer` / `KernelCycleImprover` without rewriting the kernel.
- Requests no HEVAL.

### Phase 7: Verification and Migration

- Add conformance tests covering work containers, initialization, target catalogs, and the three-block kernel;
- Keep existing toy examples and the legacy `Improver` API working;
- Provide adapter examples for at least one local CPU backend, one fake GPU backend, and one remote API stub;
- Gradually demote existing host-owned Artifact/Archive/Ledger services to optional capabilities;
- Defer removing legacy paths until end-to-end execution of the agent process inside a work container is complete.

**Iteration 9 (conformance + adapter examples, wired):**
- `assert_platform_conformance(host_factory)` in module `multivac_rsi.conformance`: checklist covers `WorkContainer`, `WorkplaceInitializer`, `TargetCatalog`/`TargetDescriptor`, `ThreeBlockKernel` / `KernelCycleImprover`, and classic `Improver.step` (without `KernelCycleImprover`). Pytest entry point: `tests/test_conformance_platform.py`.
- Adapter examples documentation: `docs/ADAPTER_EXAMPLES.md` (`LocalProcessBackend` CPU, `tests/fakes.FakeGpuBackend`, `TrainingApiBackend` / `rjob` and other remote stubs).
- Documentation marks Artifact / Archive / Ledger as **host-owned optional**; legacy paths are **not** deleted yet (deferred until agent-in-container E2E is further solidified).
- Backend-level conformance remains in `tests/conformance/test_backend_conformance.py`.

**Iteration 10 (control-host `:full` non-stub Option A, convergence progress 2026-09-17):**
- **Credible model-side connect (evidenced)**: `artifacts/option-a-codex-model-connect/` — `model_initiated_gate_ops=true`, `last_connect_credible=true`, `lease_id=lease-c40629aa8214`, `initiated_from=model-via-multivac-rsi-cli`; `gate_audit` records `request→wait→connect→release`. Reproduction: `RSI_CODEX_SANDBOX=danger-full-access STEPS=1 bash scripts/e2e-option-a-nonstub-smoke.sh`.
- **Sandbox residual**: `workspace-write` AF_UNIX `connect` to `agent.gate.sock` fails with `EPERM`; acceptance temporarily used `danger-full-access` (still model CLI, not `ConnectCli`).
- Channel: Mac → `control-host` → `sudo docker` running `multivac-rsi-agent-runner:full`.
- Scripts: `scripts/e2e-option-a-nonstub-smoke.sh` + `e2e_option_a_nonstub_smoke.py` (**defaults to `HARNESS=codex`**; `RSI_PROMPT` injectable; Codex timeout raised to ≥600s by default).
- **`bwrap` baked into image**: `vendor/bin/bwrap` → `/opt/harness/bin/bwrap`; smoke test adds `--cap-add=SYS_ADMIN --security-opt seccomp=unconfined` for Codex. Standalone ping: Codex `workspace-write` can write files (`hello.txt`). Manual test: inside `bwrap`, `multivac-rsi lease request` reaches the workspace gate socket and appends to `gate_audit.jsonl`.
- **Observability**: Host `gate_audit.jsonl`; `last_connect` copied into artifacts; summary fields `model_initiated_gate_ops` / `last_connect_credible` (an empty `lease_id` does not count as verification).
- **Skill/prompt**: `multivac-rsi-compute` seeded into `stub`/`opencode`/`codex`; Codex `AGENTS.md` + prompt reminder; gate socket placed at `workspace/.rsi/agent.gate.sock` (visible inside the sandbox).
- **Codex UDS**: Root cause was `workspace-write` defaulting to `network_access=false`, under which seccomp rejects `connect(2)` (`EPERM`). Minimal relaxation: keep `workspace-write` + `sandbox_workspace_write.network_access=true` (see `docs/CODEX_SANDBOX_GATE.md`); `danger-full-access` is no longer the default. Smoke test removed the `do_connect.sh` scaffolding in favor of step-by-step `multivac-rsi` CLI calls.
- **Hardening in progress (model side)**: workspace `.rsi/do_connect.sh` + stronger `AGENTS.md`/prompt; disallow false verification with empty `lease_id`; Codex turn timeout ≥900s; summary includes reproduction command.
- **Honest gaps**: When artifacts still show `last_connect_credible=false`, document the cause and next steps; `ConnectCli` is not the primary path; **no claims** of `DockerSibling` or real `rjob` here.

**Phase 7 Remaining (Deferred):**
- Remove or extract legacy mandatory Host Artifact / Archive / Ledger paths;
- Consistently verify the **model-initiated** full lifecycle under non-stub harnesses (auditing exists; sustained green runs still needed);
- True isolated `DockerSibling` E2E on a Docker-capable host;
- Production-grade `rjob` / `Slurm` / `k8s` adapters (stubs already honestly refuse `lifecycle`; real `rjob` authorized separately below).

## Explicit Boundaries for v1

v1 does not require:

- Agents to save every execution result;
- Centralized platform management of agent memory or logs;
- A uniform set of test metrics across all domains;
- Every improvement target to support weight training;
- A fixed MetaRSI-style three-tier hierarchy;
- Immediate completion of production-grade Docker/Slurm/rjob backends.

v1 must guarantee:

```text
The compatibility layer provides a working environment and capability view
The agent can complete initialization
The three-block kernel can execute iteratively
External goal evaluation remains invisible to the agent
OPEN and FIXED target policies are enforced
Existing infrastructure and tests do not regress
```

## Current Design Consensus (Conceptual Layer)

- The RSI core stays minimal, expressing only the cyclic semantics of "initialize, execute, test/observe, brainstorm/reflect/improve".
- Inside an isolated work container provisioned by the compatibility layer, the agent organizes available resources and sets up its own tools, tests, and workflows.
- The platform provides entry points to real-world capabilities without prescribing how the agent records, remembers, tests, or persists state.
- Improvement targets remain open; human-specified fixed targets are merely a restriction configuration over the open target set.
- An agent may build images and run Docker containers, provided this happens inside an isolated builder/runtime with no access to the real host environment or host Docker privileges.
- `rjob`, sandboxes, local processes, and similar mechanisms are simply distinct physical execution adapters; the logical kernel remains decoupled from physical partitioning.
- Humans define the goal, the agent iterates using internal tests, and hidden external evaluation renders the final judgment on goal attainment.
- The RSI process at any level can serve as the observation and improvement target for a higher RSI level.
- The Agent Runner harness is pluggable and must be open-source (e.g., DeepSeek Harness, Codex); the platform does not lock into a single harness product, providing only isolation boundaries and Host channels.


## Resource ceilings (Host gate, 2026-09-17 / 2026-09-19)

- ``BudgetSpec.max_gpu_per_lease`` default **1**; ``max_concurrent_gpus`` default **4** (Dean 2026-09-19)
- PolicyGateway hard-rejects (`resource_limit`); no silent clamp
- Host may hold multiple deploys for handover up to concurrent=4; per-lease still 1
- When concurrent deliberately set to 1, deploy→deploy overlap may hold 2
- Tests: `tests/test_resource_limits.py`, `tests/test_deploy_handover.py`
- Real rjob Harness smoke may use gpu=0 or gpu=1 per lease (2026-09-18)

## Real rjob via Unified Gate (`AgentGate`, authorized 2026-09-17)

- Adapter: `RjobRlaunchBackend` in module `multivac_rsi.compute.backends.rjob_rlaunch` (registry `rjob`)
- Contract: `docs/ADAPTER_CONTRACT.md`; safety: `docs/TEST_SAFETY.md`
- Red-line: `project_gpu` / gpu≤1 / zero mounts / ROLL_0722 / enable-sshd / destroy after smoke
- Host CLI smoke: `bash scripts/e2e-real-rjob-gate-smoke.sh` → `artifacts/real-rjob-gate-smoke/` (passed 2026-09-17)
- Harness main-path smoke: `bash scripts/e2e-real-rjob-harness-smoke.sh` → `artifacts/real-rjob-harness-smoke/` (`path=harness_executor`; not Host CLI)
- Stub remains `rjob-stub` (`supports("lifecycle") is False`); mock-rjob unchanged
- **Harness main path evidenced:** `artifacts/real-rjob-harness-smoke/` (lease-82c3cac42419; residual: HOSTNAME/NO_GPFS probe text harvest)
- **Never claimed without new auth:** GPFS mounts, GPU>1, HEVAL/JUDGE paths, holding workers without approval. GPU=1 is authorized (2026-09-18); GPU>1 is not.
