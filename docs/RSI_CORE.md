# RSI core (v1)

The v1 core is intentionally small.  It defines a workflow, not a domain
implementation:

```
initialization → execute → test/observe → brainstorm/reflect/improve → repeat
```

There is **no** commander Host chatting to an agent. Open-source harnesses
(`dsh` / `codex` / `opencode` / `pi` / `stub`) are only interchangeable
**executors** for the execute step via `run_turn`.

## Initialization

Initialization is a bootstrap/recomposition step.  The agent receives a work
container plus a view of resources exposed by a compatibility layer.  It may
organize existing models, code, tools, data and compute, and build the harness,
tests and workflow it needs.  The platform does not prescribe a memory system,
log format, artifact store or test framework.

The only readiness condition is that the agent can start one cycle.  The
agent's `InitializationResult.state` is optional metadata owned by the agent.

### Default workplace bootstrap

`WorkplaceInitializer` (via `default_workplace_initializer()` or
`Host.bootstrap_workplace()`) is the reference agent-owned setup:

* `.rsi/inventory.json` — short compatibility inventory (targets, features,
  backend name); **no** host secrets / HEVAL
* `.rsi/checks.json` — seeded with `python -m compileall` only when missing
* `.rsi/cycles.jsonl` — created empty if absent; **never** wiped on re-init
* `.rsi/initial_plan.json` + `state["plan_prompt"]` — first execute prompt

Wire with `InnerLoop(..., initializer=WorkplaceInitializer())`.
`KernelCycleImprover` seeds its first plan from `.rsi/initial_plan.json` when
`seed_from_workplace=True` (default). `NoopInitializer` remains available.

## Improvement targets (capabilities)

Compatibility adapters register targets; the core does **not** hardcode kinds.
Each `TargetDescriptor` advertises `observable`, `mutable`, `available`,
`operations`, and `requires`. `select_viable_targets` / `pick_selected_target`
filter by scope (OPEN or FIXED allow-list), resource availability, and
capability flags. `WorkplaceInitializer` writes these fields into
`.rsi/inventory.json`. Deterministic planners may stamp
`ImprovementPlan.meta["selected_target"]` when a viable target exists.

## Three blocks (actual cycle semantics)

Wiring lives in `ThreeBlockKernel` + `KernelCycleImprover`
(`src/rsiplat/runner/loop_exec.py`). One `InnerLoop.step` runs one cycle.

### Execute

> **Primary path (design A, 2026-09-17):** the model lives in the harness and
> drives compute via the unified platform CLI (`rsiplat lease …` / `rsiplat connect`)
> talking to a Host-side Unix JSON **agent gate**. Flow: **request → wait (machine
> entry) → connect → release**. The gate holds SSH/session keys; the model never
> receives private keys. See `docs/AGENT_CLI.md`. Host gates budget/policy and
> maps to backends; never expose `rjob` / `sandboxctl` to the model.

Wire the primary path into the kernel with `RSI_EXECUTE_MODE=connect-cli`
(`ConnectCliExecutor` via `build_executor` / `KernelCycleImprover`). That path
does **not** call `work.exec(runner --prompt)`; it writes agent-visible
`.rsi/connect_marker.txt` and `.rsi/last_connect.json` so observe / cycle
persistence still apply. Demonstrable smoke:
`bash scripts/e2e-connect-harness-smoke.sh` (local or `RSI_E2E_BACKEND=mock-rjob`).

### Execute (legacy host-driven)

`HarnessExecutor` (default when `RSI_EXECUTE_MODE` is unset / `legacy-prompt`)
selects an engine via `RSI_HARNESS` (default `stub`) and calls `run_turn` with
the current plan prompt (`ImprovementPlan.prompt`, string, or env `RSI_PROMPT`).
Unknown harness ids are rejected. The harness is not the loop. **Kept for
kernel tests / agent-runner image — not the primary agent compute surface.**

* If `AgentContext.work` is set: start-if-needed, then run
  `python -m rsiplat.runner.main --harness … --prompt …` via
  `WorkContainer.exec`, parse JSON stdout into `HarnessTurnResult`. Timeouts
  / exec failures map to `status=error` (no host secret env is forwarded).
* If no work container: in-process `harness.start(workdir=…)` + `run_turn`
  (host-local / unit-test path).

Timeout override: `RSI_EXEC_TIMEOUT_S` (default from work spec / 300s).
Container workdir: `RSI_CONTAINER_WORKDIR` (default `/workspace`).

### Test / Observe

Default: `WorkspaceObserver`.

* Combines the `HarnessTurnResult` with zero or more **agent-visible**
  internal checks.
* When a work container is ready, checks run via `work.exec`; otherwise as
  local subprocesses in the workspace.
* Check sources (first match wins for discovery): constructor `checks`, else
  env `RSI_INTERNAL_CHECKS` (JSON list), else `<workspace>/.rsi/checks.json`.
* Each check is `{ "name", "argv": [...], "timeout_s"? }`.
* Returns a typed `Observation` (`execution`, `checks`, `summary`, `ok`, …).
* **Never** requests hidden HEVAL. Host-side HEVAL remains outside the
  agent-visible workflow and is authoritative for the human-defined goal.
* Legacy `PassThroughObserver` (observation ≡ execution) remains available.

### Reflect / Improve

Default: `TemplatePlanImprover` — deterministic next `ImprovementPlan`
(prompt + rationale) from the `Observation`. No model vendor is hard-coded.

Optional:

* `StrategyPlanImprover(PlannerStrategy)` — inject any planner that returns
  an `ImprovementPlan` (must **not** nest `KernelCycleImprover`).
* `ExecutorPlanImprover` / `planner_via_executor=True` — one extra
  `run_turn` on the **same** already-started executor to refine the prompt
  (no second `start`, no nested cycle). Falls back to the template on error.
* Legacy `NextPlanImprover` still returns the observation unchanged.

The next cycle’s execute prompt is `_next_plan = last.improvement`. Executor
errors (`HarnessTurnResult.status != "ok"`) stop the improver safely when
`stop_on_executor_error=True` (default).

### Cycle persistence (agent workplace)

After each completed `KernelCycleImprover.step`, a light record is appended to
`<workspace>/.rsi/cycles.jsonl` and mirrored to `.rsi/last_cycle.json`. This is
**agent-visible workplace state**, not the host ledger:

* Fields: cycle index, ok, summary, execution status/error, check name/ok/exit,
  plan prompt/rationale — no host secrets, no HEVAL payloads.
* Library API: `read_cycles(workspace) -> list[CycleRecord]` (also
  `persist_cycle`, `format_history_for_prompt` in `rsiplat.runner.cycle_history`).
* `TemplatePlanImprover` reads recent lines to mention prior pass/fail in the
  next deterministic prompt (`use_history=True` by default).

Disable with `KernelCycleImprover(..., persist_cycles=False)` or
`TemplatePlanImprover(use_history=False)`.

## DockerSiblingBackend (host-side isolation)

Iteration 5 adds a real minimal `DockerSiblingBackend` (`compute/backends/docker.py`).
It runs on the **host** and drives sibling containers via `docker` /
`sudo -n docker` — the agent never receives the Docker socket. Wire it like
`LocalProcessBackend`:

```python
from rsiplat.compute.backends.docker import DockerSiblingBackend, default_runner_image
from rsiplat.workcontainer import WorkContainerSpec

host = Host.create(task, DockerSiblingBackend(), run_dir)
host.initialize_agent(
    initializer,
    work_spec=WorkContainerSpec(image=default_runner_image()),  # RSI_RUNNER_IMAGE or :full
)
# then InnerLoop / KernelCycleImprover as usual — execute goes through WorkContainer.exec
```

## Physical plan compilation (Iteration 8)

Logical three blocks are not a schedule.  Use
`compile_cycle_plan(LogicalCycleIntent(...), backends)` (or
`Host.compile_cycle_plan`) to obtain an `ExecutionPlan` of physical steps
bound to a backend id.  Unsupported media raise `MediumUnsupportedError`
(stubs refuse `lifecycle`); there is no silent Docker→local swap unless
`allow_fallback=True`.  Then run the existing `InnerLoop` /
`KernelCycleImprover` path — the compiler does not replace the kernel.

## What still runs only inside the control-host `:full` container

Local pytest + `stub` cover cycle semantics on the host/box, including the
LocalProcessBackend work-container path (`work.exec` → runner.main JSON).
DockerSiblingBackend unit tests mock the CLI; a live daemon smoke is optional
(`DOCKER_AVAILABLE=1`). The following still need the agent-runner `:full`
image on **control-host** (Docker) for non-stub harnesses:

* Real CLI/SDK `run_turn` for `dsh` / `codex` / `opencode` / `pi`
* Image-baked tools and proxy toward host mihomo
* End-to-end RSI loop with a non-stub harness and workspace surface restore

See `docs/AGENT_RUNNER_IMAGE.md` and `docs/IMPLEMENTATION_PLAN.md`.

## Recursive use

Any running RSI process can be the subject of another RSI.  The same three
blocks and initialization contract are reused at every level.  A fixed root
evaluator, authority boundary and resource policy remain outside the
agent-controlled write surface.

### RecursiveSubject (Iteration 7)

`rsiplat.recursive.RecursiveSubject` is the thin composition wrapper:

```python
from rsiplat.recursive import RecursiveSubject
from rsiplat.runner import KernelCycleImprover
from rsiplat.loop import InnerLoop

l0 = KernelCycleImprover("stub")
subject = RecursiveSubject(l0, level=1, max_depth=2, child_cycles=2, target_id="rsi-l1")
catalog.register(subject.descriptor())  # kind defaults to "rsi-process" (free label)

# Same Improver / three-block shape — only Execute changes:
l1 = KernelCycleImprover(executor=subject)
InnerLoop(host, l1, max_steps=1).run()
```

* **Execute** at level *n* = up to `child_cycles` of the wrapped child's
  `step(ctx, i)`.  No second loop language.
* **Optional channel**: `subject.read_child_cycles(ctx)` reads the child's
  agent-visible `.rsi/cycles.jsonl`.  The platform offers the channel; the
  higher agent decides whether to use it.
* **Depth**: construction raises `DepthLimitExceeded` when `level > max_depth`
  (default max_depth=2).  Nested subjects must have strictly lower child level.
* **Budget inheritance**: parent `ctx.budget.remaining().exhausted` gates each
  child step before it runs.
* **Boundaries**: `heval_requested` is always false on this path; HEVAL leases
  remain rejected at the gateway; host secrets are not injected into the child
  workplace beyond existing work-container rules.

## Host-owned optional services (Phase 7)

`ArtifactStore` / `ArtifactClient`, `Archive` / `ArchiveClient`, and `Ledger`
remain wired on `Host` for compatibility with toy examples and existing tests.
They are **host-owned optional** helpers — not required RSI-core semantics:

* Agents may keep their own records under the workplace (for example
  `.rsi/cycles.jsonl`) instead of (or in addition to) host Archive/Ledger.
* Platforms may omit or replace these services once agent-in-container e2e is
  solid; **old import paths are not deleted in Iteration 9**.
* HEVAL and host secrets stay outside the agent-visible surface regardless.

See also `docs/ADAPTER_EXAMPLES.md` and `rsiplat.conformance.assert_platform_conformance`.

