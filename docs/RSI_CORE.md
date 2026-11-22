# RSI core (v1)

> Historical design snapshot. InnerLoop and Host planner implementations have
> been deleted; there is no legacy entry point. See REPOSITORY_RESTRUCTURING.md
> for the current Agent-owned runtime and removed interfaces.
>
> **Checked 2026-11-08: things this page names that are not in the repository.**
> `KernelCycleImprover` and `KeepGoalImprover` appear in **no** file under `src/`,
> so the L0/L1 wiring written below cannot be constructed as written. The smoke
> commands `bash scripts/e2e-harness-gate-smoke.sh`,
> `bash scripts/e2e-connect-harness-smoke.sh`,
> `bash scripts/e2e-option-a-nonstub-smoke.sh` and
> `bash scripts/e2e-recursive-rsi-smoke.sh` name scripts that are **absent** —
> do not try to run them. The evidence directories
> `artifacts/option-a-codex-model-connect/`, `artifacts/option-a-codex-ww-net/`,
> `artifacts/real-rjob-gate-smoke/`, `artifacts/real-rjob-harness-smoke/` and
> `artifacts/recursive-rsi-smoke/` are absent too, so every **Verified** /
> **passed** / **proven** line below that rests on them has **no citable
> evidence** in this repository. `docs/skill/` does not exist either. For what
> is actually wired today read [WIRED_CAPABILITIES.md](WIRED_CAPABILITIES.md)
> and [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

The v1 core is intentionally small.  It defines a workflow, not a domain
implementation:

```
initialization → execute → test/observe → brainstorm/reflect/improve → repeat
```

There is **no** commander Host chatting to an agent. The registered harness
engines are only interchangeable **executors** for the execute step via
`run_turn`. The one place they are named is
`multivac_rsi.harness_engine.BUILTIN_ENGINES` -- `claude-code`, `codex`, `dsh`,
`opencode`, `pi` -- and `claude-code` is not open source, so it is refused
unless `RSI_ACCEPTED_PROPRIETARY_HARNESSES` names it. `opencode` and `pi` are
adapted and registered and have since been exercised on the main path, each
with one run among the four R20 accepted; what has been run, and how it was
counted, are in `docs/HARNESS_AVAILABILITY.md` and `docs/RELEASE_NOTES.md`.
There is no `stub` engine.

This page is a historical snapshot of the v1 core. The settled shape of the
release is three user-facing registrations -- device, library, algorithm -- with
everything else configuration (`docs/REGISTRATIONS.md`), and the loop is three
blocks with six definable positions (`docs/IMPROVEMENT_LOOP_STEPS.md`).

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


### Opening brief (product hard step)

Harness start **must** inject ``.rsi/opening_brief.md`` as the first user
message (via ``HarnessExecutor`` / ``runner.main`` + ``prepare_turn_prompt``).
The brief names ``.rsi/inventory.json`` and skills entry paths
(``docs/skill/``, ``harness/<id>/skills/``). Inventory seeding without this
inject is incomplete.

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
(`src/multivac_rsi/runner/loop_exec.py`). One `InnerLoop.step` runs one cycle.

### Execute

> **Product Option A (weld-back, 2026-09-17):** main agent = **model + harness**
> (no third brain). Execute = persistent/resumable **harness session** on the
> same workspace (`.rsi/` + `harness/<id>/`). That agent **itself** requests
> machines via `multivac-rsi lease|wait|connect|release` through the Host Unix JSON
> **agent gate** (`RSI_AGENT_GATE` injected when the harness starts). The gate
> holds SSH/session keys; the model never receives private keys. See
> `docs/AGENT_CLI.md`. Host gates budget/policy and maps to backends; never
> expose `rjob` / `sandboxctl` to the model.

`build_executor` / `KernelCycleImprover` **default** to `HarnessExecutor`
(`RSI_HARNESS`, default `stub`). Unset `RSI_EXECUTE_MODE` means harness.
`legacy-prompt` raises (no silent Host prompt-feed resurrection). Platform
skill `multivac-rsi-compute` is seeded into stub / opencode surfaces.

Product default is **free exploration** inside the harness session (budget /
lease / hidden HEVAL as the outer shell). Host does **not** stage InnerLoop
turns as the product path. Deprecated scaffolding (`KeepGoalImprover`,
`--own-loop`, `legacy_improve.TemplatePlanImprover`) must not be taught as the
main path — see `docs/MIGRATION_NEUTRAL_DEFAULTS.md`.

Product smoke (harness-side lease→connect→release, not Host ConnectCli):
`bash scripts/e2e-harness-gate-smoke.sh` (local or `RSI_E2E_BACKEND=mock-rjob`).

Interactive CLI attach (`multivac-rsi connect <id>`) is Session-mediated inside the
lease (not Host `bash -i`); see `docs/AGENT_CLI.md`.

Timeout override: `RSI_EXEC_TIMEOUT_S` (default from work spec / 300s).
Container workdir: `RSI_CONTAINER_WORKDIR` (default `/workspace`).
Harness may run in-process or via `work.exec(python -m multivac_rsi.runner.main --prompt …)`
with gate env injected (no host secret dump).

### Execute (ConnectCliExecutor — scaffold / smoke only)

`ConnectCliExecutor` is **not** the product main path. Use
`RSI_EXECUTE_MODE=connect-cli` or construct it explicitly for Host-side
scaffold demos (`bash scripts/e2e-connect-harness-smoke.sh`). It still writes
agent-visible `.rsi/connect_marker.txt` / `.rsi/last_connect.json`.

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

**Product default:** free exploration inside the harness session. The agent
uses optional skills (`multivac-rsi-compute`, `multivac-rsi-eval`, `multivac-rsi-observe`,
`multivac-rsi-iterate`) under a fixed outer shell (budget / lease / hidden HEVAL).
Host does **not** rewrite the next execute prompt or stage InnerLoop beats as
the product story.

**Deprecated / non-product (Host InnerLoop scaffolding):**

* `KeepGoalImprover` — retained in code; marked deprecated; do not teach as main path.
* `KernelCycleImprover` + `InnerLoop` — transitional / tests / recursive wrap.
* `TemplatePlanImprover` — moved to `multivac_rsi.runner.legacy_improve`; not in
  `multivac_rsi.runner` `__all__`. Host-written next `ImprovementPlan` only for
  legacy tests.
* `python -m multivac_rsi.runner.main --own-loop` — flag retained; help marks deprecated.

Env `RSI_AGENT_OWNED_LOOP` only affects that Host scaffolding (unset /
truthy → deprecated KeepGoal wiring). `0`/`false` / `agent_owned=False` does
**not** auto-wire `TemplatePlanImprover` (Host-written next prompt is shelved);
legacy tests must pass `improver=TemplatePlanImprover()` explicitly. See
`docs/MIGRATION_NEUTRAL_DEFAULTS.md`.

Optional (also non-product scaffolding unless you inject them explicitly):

* `StrategyPlanImprover(PlannerStrategy)` — inject any planner that returns
  an `ImprovementPlan` (must **not** nest `KernelCycleImprover`).
* `ExecutorPlanImprover` / `planner_via_executor=True` — one extra
  `run_turn` on the **same** already-started executor to refine the prompt
  (no second `start`, no nested cycle). Falls back to legacy template on error.
* Legacy `NextPlanImprover` still returns the observation unchanged.

When Host InnerLoop scaffolding is used, the next cycle’s execute prompt is
`_next_plan = last.improvement`. Executor errors
(`HarnessTurnResult.status != "ok"`) stop the improver safely when
`stop_on_executor_error=True` (default).

### Cycle persistence (agent workplace)

After each completed `KernelCycleImprover.step`, a light record is appended to
`<workspace>/.rsi/cycles.jsonl` and mirrored to `.rsi/last_cycle.json`. This is
**agent-visible workplace state**, not the host ledger:

* Fields: cycle index, ok, summary, execution status/error, check name/ok/exit,
  plan prompt/rationale — no host secrets, no HEVAL payloads.
* Library API: `read_cycles(workspace) -> list[CycleRecord]` (also
  `persist_cycle`, `format_history_for_prompt` in `multivac_rsi.runner.cycle_history`).
* Deprecated `legacy_improve.TemplatePlanImprover` (tests only) may read recent
  lines to mention prior pass/fail (`use_history=True` by default).

Disable with `KernelCycleImprover(..., persist_cycles=False)` or
`legacy_improve.TemplatePlanImprover(use_history=False)` (non-product).

## DockerSiblingBackend (host-side isolation)

Iteration 5 adds a real minimal `DockerSiblingBackend` (`compute/backends/docker.py`).
It runs on the **host** and drives sibling containers via `docker` /
`sudo -n docker` — the agent never receives the Docker socket. Wire it like
`LocalProcessBackend`:

```python
from multivac_rsi.compute.backends.docker import DockerSiblingBackend, default_runner_image
from multivac_rsi.workcontainer import WorkContainerSpec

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

Local pytest + `stub` cover cycle semantics on the Grok Bot box (no Docker
daemon there). Non-stub Option A smoke is run on **control-host** via Mac SSH:

```bash
# on control-host, after syncing this tree — prefer codex first (script default)
bash scripts/e2e-option-a-nonstub-smoke.sh
# or explicit:
HARNESS=codex STEPS=2 bash scripts/e2e-option-a-nonstub-smoke.sh
```

**Delivered (2026-09-17):** Model-side `multivac-rsi` CLI connect proof on
control-host (`multivac-rsi-agent-runner:full`). Earlier credible run used
`danger-full-access` + `do_connect.sh` helper
(`artifacts/option-a-codex-model-connect/`). Follow-up targets
`workspace-write` + `sandbox_workspace_write.network_access=true` (not
danger-full-access by default), stepwise CLI (no `do_connect.sh` scaffold),
and `RSI_WORKDIR` harvest. See `docs/CODEX_SANDBOX_GATE.md`. ConnectCli is
not the product path. **Not** claiming DockerSibling / real rjob.

**Verified (2026-09-17):** `artifacts/option-a-codex-ww-net/` —
`workspace-write` + `network_access=true`, stepwise CLI (no `do_connect.sh`),
credible `lease-ea51082a0ae1`, `hung_after_connect=false`. See
`docs/CODEX_SANDBOX_GATE.md`.

**Still residual:**

* Codex turn can still hang if the model wanders (mitigated: forbid
  `lease.status`, DONE stop hint); watch `hung_after_connect`
* Reliable `opencode` / `dsh` / `pi` NewAPI turns
* DockerSiblingBackend live daemon smoke on a Docker host
* Real rjob via AgentGate — **Host CLI smoke passed** (`artifacts/real-rjob-gate-smoke/`, lease-0e6b3acb63ed). **HarnessExecutor main path passed** (2026-09-17): `artifacts/real-rjob-harness-smoke/` — `path=harness_executor`, `model_initiated_gate_ops=true`, lease-82c3cac42419, `codex_sandbox=workspace-write` + `network_access`, stepwise CLI (no do_connect.sh). Residual: connect HOSTNAME/NO_GPFS probe text not always harvested into last_connect (connect itself ok). Red-line: `docs/TEST_SAFETY.md`
* Real sandboxctl (requires separate Dean authorization)

See `docs/AGENT_RUNNER_IMAGE.md`, `docs/AGENT_CLI.md`, and
`docs/IMPLEMENTATION_PLAN.md`.

## Recursive use

Any running RSI process can be the subject of another RSI.  The same three
blocks and initialization contract are reused at every level.  A fixed root
evaluator, authority boundary and resource policy remain outside the
agent-controlled write surface.

### RecursiveSubject (Iteration 7)

`multivac_rsi.recursive.RecursiveSubject` is the thin composition wrapper:

```python
from multivac_rsi.recursive import RecursiveSubject
from multivac_rsi.runner import HarnessExecutor, KernelCycleImprover
from multivac_rsi.loop import InnerLoop

l0 = KernelCycleImprover(executor=HarnessExecutor("stub"))  # product path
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

**E2E smoke status (2026-09-18, PM queue ③):** one-layer wrap+execute **proven**
on box-local stub — `bash scripts/e2e-recursive-rsi-smoke.sh` →
`artifacts/recursive-rsi-smoke/` (`summary.json`, `SUMMARY.md`,
`workspace-evidence/cycles.jsonl`, `l1_meta_improve.json`).

* **Proven**: L0 = `KernelCycleImprover(executor=HarnessExecutor("stub"))`;
  L1 = `KernelCycleImprover(executor=RecursiveSubject(l0))`; one L1 cycle
  drove N child L0 steps; observation channel `read_child_cycles` used;
  L1 wrote a meta improve trace. Product path remains **HarnessExecutor**
  (not ConnectCli-only / legacy-prompt).
* **Not proven**: cross-layer rewrite of the child Improver's process/config;
  depth ≥ 2 live stack; live CLI engines; real rjob / control-host / GPU>1.

## Host-owned optional services (Phase 7)

`ArtifactStore` / `ArtifactClient`, `Archive` / `ArchiveClient`, and `Ledger`
remain wired on `Host` for compatibility with toy examples and existing tests.
They are **host-owned optional** helpers — not required RSI-core semantics:

* Agents may keep their own records under the workplace (for example
  `.rsi/cycles.jsonl`) instead of (or in addition to) host Archive/Ledger.
* Platforms may omit or replace these services once agent-in-container e2e is
  solid; **old import paths are not deleted in Iteration 9**.
* HEVAL and host secrets stay outside the agent-visible surface regardless.

See also `docs/ADAPTER_EXAMPLES.md` and `multivac_rsi.conformance.assert_platform_conformance`.

## Configured worker-resident continuation

When a task declares `extra.iteration_stop`, `runner.main` may keep the same
Harness session alive through `iteration_session`. The continuation scheduler
is benchmark-neutral: it reads optional `.rsi/iteration_policy.json` templates
from task configuration and otherwise uses neutral prompts about the current
workspace and projected feedback. It never names a benchmark, model, training
framework or candidate kind. `EvalBroker` publishes the same aggregate-only
`.rsi/iteration_status.json` contract for every task, so attempts, wall-time,
score and `agent_decides` can use one runtime path.

`score` ends research once one candidate's primary metric reaches `threshold`
(at or below it when that metric is minimized), after at least `min_attempts`
evaluations; optional `max_attempts` and `wall_s` cap it as in the other modes.
From then on `EvalBroker` refuses new submissions and reports the attempt as
`target_attempt_id`; the session ends once the Agent has read that feedback and
selected a candidate, and a layer stack does not hold that round for review.
Before that, an Agent that writes `{"stop": true}` is told the policy and the
session continues, up to `RSI_SCORE_STOP_RETRIES` times in a row (default
`RSI_AGENT_CONTINUATION_RETRIES`). With no `max_attempts` or `wall_s`, only the
run budget ends research short of the target.
