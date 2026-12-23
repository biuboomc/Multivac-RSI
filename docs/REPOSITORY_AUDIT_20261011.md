# Repository Structure, Design Gaps, and Reproduction Failure Audit

Audit date: 2026-10-11. Code baseline: `repro/platform-consolidation` / `04fcb03`. Active experiments were paused for this audit: we inspected source code and existing run artifacts only, without launching models, training jobs, or evaluations, and without deleting any code or experiment directories. This document is an architectural and operational audit report; it does not imply that the restructuring proposed below has already been implemented.

## Conclusion

The repository contains reusable protocols, execution boundaries, and working physical backends, yet it is not yet a Multivac-RSI platform that external researchers can operate reliably through configuration alone. Subsequent development piled task migrations, infrastructure diagnostics, legacy run compatibility, and product features simultaneously into a single distribution package without first stabilizing the shortest end-to-end product path. Raw test counts, isolated GPU lease successes, and historical benchmark scores were overused as proxies for overall platform readiness. This is primarily a failure of implementation and acceptance sequencing rather than a limitation of the underlying agent models or user goals.

"Everything as configuration" should mean that shared platform mechanisms are stable, users select implementations and parameters through configuration, and domain-specific behavior lives inside plugins. It does not mean every novel task requires only JSON with zero adapter code, nor does hiding task-specific Python special cases behind a plugin name constitute genuine generalization.

## 1. Actual Directory Layout

Git-tracked file inventory (excluding caches, virtual environments, and untracked files): `src` contains 180 files, including 169 Python modules totaling 38,670 lines; `tests` has 184 files; `scripts` has 63; `docs` has 275; `examples` has 112; and `artifacts` has 148. Codebase size by itself is not evidence of failure—the problem is that module responsibilities and execution paths have not converged.

```text
rsi-platform-posttrain/                 # Current platform consolidation worktree
├── src/rsiplat/
│   ├── kernel.py, loop.py, initialization.py, targets.py
│   │                                    # Original three-stage loop and target/init abstractions
│   ├── run_config.py, task_package.py, run_intent.py, plan_compile.py
│   │                                    # Configuration loading, assembly, freezing, and run intent
│   ├── agent*.py, tool_rpc.py, gate_relay.py
│   │                                    # Agent tools, worker processes, and control-plane entry points
│   ├── runner/                          # Harnesses, active session loops, SDK adapters, resume, skills
│   ├── compute/                         # Lease protocol, policy gateway, local/docker/rjob backends
│   ├── evaluation_backend.py, evaluation_runtime.py, evaluators/
│   │                                    # New evaluation lifecycle, library adapters, and composition
│   ├── eval_broker.py, eval_contract.py, eval_backends.py
│   │                                    # Broker, legacy profile/scorer adapters, and compatibility paths
│   ├── task_setups/                     # Preparation, binding, final-eval, and resume code for 5 tasks
│   ├── score_backends/                  # Extensive task-specific scoring, GPU execution, and provenance checks
│   ├── driver_*.py, managed_driver.py   # Model invocation proxy, metering, and local Driver service
│   ├── host.py, budget.py, execution_accounting.py
│   │                                    # Host assembly, budgets, and accounting ledgers
│   ├── monitor.py, ownership.py         # Method/evidence checks, trajectories, and ownership auditing
│   └── recursive*.py, run_resume.py, protected_runtime.py
│                                        # Recursion, run resumption, and privilege boundary support
├── examples/task_packages/              # Task declarations, briefs, evaluation assets, and trainers
├── examples/plugins/, examples/vllm_driver_bounds/
│                                        # Custom plugin and local model-serving reference examples
├── scripts/                             # Mix of task launchers, audits, legacy paths, and smoke scripts
├── tests/                               # Contract, regression, and fixture tests
├── docs/                                # Design docs, progress logs, plans, historical sign-offs, evidence
├── artifacts/                           # Historical run evidence committed into Git
├── docker/                              # Container build contexts and runtime assets
└── runs/, build/, dist/, .venv/         # Local run/build directories (predominantly gitignored)
```

The user-designated `rsi/source` and `rsi/runs` storage layout on remote storage should be preserved. Keeping isolated per-run directories is fine; the real issue is that preparing a new run still depends on out-of-repo operator scripts and historical configurations rather than being reproducible from a single clean release entry point.

## 2. Actual Product Execution Path

```text
rsiplat-run configuration
  -> RunConfig.check + TaskPackage
  -> TaskSetup.prepare_package
  -> ComputeBackendResolver + Host
  -> Prepare public workspace / optional local Driver service
  -> Allocate Agent worker; TaskSetup.bind_worker binds evaluation
  -> runner.main -> run_owned_session -> Harness/Driver
  -> Agent invokes AgentGate lease / connect / eval tools
  -> PolicyGateway / ComputeBackend executes authorized work
  -> EvalBroker / EvaluationBackend evaluates, Monitor audits, feedback projects
  -> Agent continues / stops / selects final candidate
  -> Fixed final-evaluation protocol (if declared by task) and resource reclamation
```

This configured entry point no longer dispatches research rounds by branching directly on the names of the five benchmarks, which is a solid architectural foundation. Having the Host execute agent-requested compute calls or run a fixed final evaluation protocol does not mean usurping the agent's research decisions.

However, `ThreeBlockKernel`, the legacy `InnerLoop`, `iteration_session`, and `own_loop` all remain alive simultaneously. In practice, the configured product entry point runs `own_loop`, whereas the original three-stage kernel functions mainly as a test and compatibility composition. The codebase has not yet drawn a sharp separation among the single supported product path, legacy compatibility paths, and diagnostic tooling.

Furthermore, `own_loop` requires the agent to emit its next-turn continuation at the end of every turn via `.rsi/agent_next.json` or message metadata, terminating with `continuation_missing` whenever that payload is absent. That is a custom platform session protocol rather than something equivalent out of the box to a freely exploring autonomous agent. While the Host must not paper over missing continuations by scripting research steps on the agent's behalf, continuation handling should be solved systematically through resilient Harness adaptation and generic session-state management rather than repeatedly appending reminders to task briefs.

## 3. Gaps Against User Goals

| User Goal | Existing Foundation | Actual Gap and Codebase Evidence |
|---|---|---|
| Minimal, domain-agnostic Unified Loop | Execute / Test-Observe / Reflect-Improve protocol in `kernel.py`; new config-driven entry point | Multiple loop and compatibility modes coexist; generic skill file `runner/skills_data/rsiplat-compute.md` embeds MiniCPM, Pack-1, and historical session specifics |
| Everything as configuration | `TaskSpec`, `RunIntent`, `RunConfig`, plugin entry points, frozen snapshots | `TaskSetup` generates lengthy task workflows and paths in Python; configuration is split across `extra`, inventories, task briefs, and plugin `options`; a single source of truth is still lacking, and merely adding config fields does not equal clean configurability |
| Frictionless bring-your-own compute and physical environments | `ComputeBackend`, `Capabilities`, `Resolver`, working `local`/`docker`/`rjob` backends | `agent_cpu.py` hardcodes a PJLab registry image fallback; multiple task setups and runners assume fixed workspace layouts; external users still have to understand internal wiring |
| Evaluation libraries pluggable just like compute backends | New `EvaluationBackend` lifecycle (`evaluate`/`status`/`wait`/`cancel`/`resume`/`receipt`/`usage`); `lm-eval`, Inspect, custom command/group support | Legacy `ScoreBackend` and new `EvaluationBackend` coexist; `eval_backends.py` still branches on GPQA / AI4AI / Gödel names to pick compatibility policies; Harbor / OpenCompass legacy slots contain fixtures/stubs rather than real library integrations |
| Autonomous agent reruns | New execution path no longer lets Host author candidate/research continuations; fixed final evaluation stays on the control plane | Tool descriptions, error diagnostics, asynchronous job dependencies, and turn-continuation mechanics lack thorough end-to-end validation; legacy Host-driven scripts remain in tree, muddying historical sign-off claims |
| Monitor and trajectory replay | `monitor.py` provides admission checks, anti-cheat auditing, evidence validation, and Host-owned redacted journals | Field presence does not prove rationale truthfulness; audit logs do not equal replayable execution; N-layer worker recursion still lacks full end-to-end live verification |
| Modification scope as a hard boundary | `RolePolicy`, `TargetScope`, and process/path boundary enforcement modules | Parts of target scoping remain declarative only; `dev-open` tests prove neither physical isolation nor exhaustive enforcement of permitted mutation surfaces |
| Five benchmark reproductions on one unified platform | Task setup/scoring code and historical scores exist for all five tasks | Heavy task-specific code ships inside the core platform package, and plugins couple tightly to private Host internals; full end-to-end sign-off across all five tasks on the latest public runtime stands at 0 |
| Out-of-the-box usability for external researchers | `README.md` and example configurations | `README.md` still quotes outdated claims (61 tests, local-only entry point); multiple architecture and ownership docs are stale; launching runs still depends on operator helper scripts; zero first-run validation by an external user |

Having domain-specific code inside domain plugins is completely reasonable. The real architectural violations are shared platform paths branching on benchmark names, site-specific physical defaults leaking into core modules, plugins reaching into private Host attributes, and users still needing to bypass public entry points to assemble a run.

Additional finding: Gödel's setup in `task_setups/godel.py:149` instantiates a standalone evaluator `Host` without wiring the newer shared `accounting_host=root` mechanism; its solver-model budget and agent-driver budget are declared separately, requiring a unified definition of how total run accounting is supposed to aggregate them. Localized shared-budget fixes landed for AI4AI and AIME must not be advertised as unified five-task completion.

## 4. Why Even Minimal Reproduction Remains Unstable

### 4.1 Failure to Prove the Shortest End-to-End Chain First

The disciplined engineering sequence should have been: prove training/execution and scoring semantics independently in the task adapter -> verify the deterministic toolchain once through the exact public Unified Gate interface -> have the agent complete one real candidate submission and receive projected feedback -> have the agent autonomously improve in a second round -> only then scale out to five rounds and the remaining four benchmarks.

Instead, before that minimal single-task loop was dependable, work proceeded simultaneously across migrations, budget accounting, historical crash recovery, permission boundaries, local Driver serving, multiple benchmarks, and hundreds of unit/contract tests. Each live run uncovered one broken link, prompted a point patch, and hit the next broken link on the following run—steadily increasing local test counts without a corresponding increase in end-to-end run reliability.

### 4.2 Training and Reproduction Semantics Were Not Verified Up Front

While the earlier GPQA progression from `37/100` to `39/100` reflected genuine evaluation scoring, the legacy trainer consumed only row `0` of the synthesized dataset, meaning "five evaluated candidates" did not prove full-dataset training. Only a subsequent standalone GPU verification of `16` rows across `16` optimizer steps exposed and corrected that bug. Similarly, AIME has shown `10/30` -> `11/30` but still requires complete training-provenance verification, while recalculating AI4AI on fixed `Formal413` showed no score gain. Improving benchmark scores is not a prerequisite for proving platform loop closure, whereas sound training, candidate packaging, and scoring semantics are mandatory.

### 4.3 Excessive Platform Assembly Burden Placed on the Agent

Today the agent is expected to juggle baseline prerequisites, lease requests and polling, worker topology, model and dataset filesystem paths, candidate freezing, required submission metadata fields, asynchronous job polling, lease reclamation, final candidate selection, and inter-turn continuation files. Autonomous research does not require forcing the language model to hand-manage every low-level transport detail without error on every turn. The platform can expose typed, high-level execute / submit / wait primitives through the Unified Gate (`Agent Gate`) while leaving hypothesis generation, inputs, action selection, and stopping decisions entirely to the agent; infrastructure-level transport orchestration is not Host micromanagement of research.

### 4.4 Mismatch Between Contract Test Coverage and Product Usability

Running 612 selected Linux contract tests provides real regression value, yet it is neither full-repository acceptance nor a measure of live end-to-end agent completion rates. Fakes/fixtures, static schema checks, isolated single-lease GPU smoke tests, and checkpoint retention tests each verify one narrow local invariant. The public configuration entry point, live tool schemas, physical resource paths, valid candidate artifacts, feedback projection, and autonomous multi-turn continuation all have to succeed together along one unbroken evidence chain. Prior status reports did not emphasize that distinction sharply enough.

### 4.5 Legacy Compatibility and Development Clutter Intruding into the Product

Seven local git worktrees currently exist; the GPQA worktree still carries an unresolved cherry-pick conflict from `04fcb03` (`DU docs/REPRO_MIGRATION_MATRIX.md`), and the main worktree has an untracked `uv.lock`. On the remote host, the deployed code sits at `b11462e` while main-branch `HEAD` has advanced by subsequent documentation commits—so differing `HEAD` SHAs alone do not imply divergent runtime code, yet release identity, branch synchronization, and run provenance need an explicit manifest. Repeatedly cherry-picking shared fixes across per-task branches has compounded verification complexity.

## 5. Latest Run Evidence: A Larger Driver Did Not Fix Interface Misuse

Run ID: `gpqa-local-driver-20261011-d0f4ab340e`, driven by `Qwen3-30B-A3B-Thinking-2507`.

- The controller has exited, and both the local Driver service and the scheduler workers associated with this run have stopped; nothing was restarted during this audit.
- The agent report recorded `ok=false, stop=agent, turns=1, completed_attempts=0`.
- Cumulative ledger tokens totaled `2,266,430` (including managed probes); this aggregate figure must not be misread as a single-response output length or a direct US-dollar bill.
- Baseline evaluation eventually finished with `accuracy=0.37`.
- Multiple candidate submissions were rejected due to missing `rationale` / `changed_surface` fields or because the baseline evaluation had not yet completed; training lease requests also hit the concurrent lease cap of `4`.
- One candidate evaluation was admitted and subsequently failed validation with `dry-run marker is not a trained checkpoint`; genuine model training cannot be claimed for that run.
- Both the full trajectory and native checkpoints were preserved intact.

Taken together, these facts show both that the agent mishandled the operational workflow in the current environment and that the tool surface, asynchronous waiting, and error-recovery experience presented to the agent have not undergone sufficiently rigorous end-to-end validation. Swapping in larger models, raising lease quotas, or appending further warnings to task prompts cannot substitute for fixing the operational interface. Because we have not yet reconstructed every native training shell command line by line, this audit draws no speculative conclusions beyond the recorded artifacts about how the dry-run marker was produced.

During the audit we also found a lingering CPU worker from `2026-09-22` (`rsi-agent-cpu-0922-4528799`) still in `Running` state; per the user's pause directive, we stopped it and verified its transition to `Stopped` without deleting any historical files.

## 6. Target Structure and Convergence Order (Not Yet Implemented)

```text
core/                 # Lifecycle, config types, candidate and stopping semantics (zero task/vendor code)
runtime/              # Agent session loop, Unified Gate tools, worker and control-plane assembly
compute/              # Stable compute protocol and standalone backend plugins
evaluation/           # Single evaluation lifecycle protocol, library plugins, and composition
monitor/              # Trajectories, auditing, and leak-safe feedback projection
drivers/              # Driver interface/transports, local and remote implementations
plugins/tasks/        # Task-specific preparation, training/solver protocols, and scoring adapters for the 5 tasks
examples/             # Minimal user configurations and custom plugin templates
tests/                # Contract tests + public-entry-point E2E tests (fixtures never counted as real reproductions)
docs/                 # Unified current architecture and status; historical docs indexed separately
legacy/               # Legacy Host loops, legacy scorers, and old launchers removed from default release paths
```

Convergence sequence: first define the single supported product execution path and public interfaces for each module, producing an explicit migration inventory for existing files; next strip benchmark- and vendor-specific assumptions out of core defaults so task plugins consume Compute, Evaluation, and Monitor strictly through public APIs; consolidate the legacy and new evaluation and loop entry points; wrap low-level transport mechanics into clean primitives without scripting research decisions; and prove one benchmark end to end through the shortest public configuration path before scaling across all five. Physical file moves and sweeping rewrites are deliberately deferred until a dependency migration plan is locked down, avoiding yet another transitional compatibility layer.

This audit commit adds only this report plus status banners on entry and historical documents; no runtime code was modified, no refactorings or test runs were executed, and the pending worktree cherry-pick was left untouched. The next engineering phase must narrow scope around this audit rather than continuing experiment-driven patch accumulation.

## Evidence Pointers

- Foundational principles: `docs/RSI_CORE.md`, `docs/ARCHITECTURE.md`.
- Complete user goals: `docs/superpowers/plans/2026-10-08-platform-work-goals-and-plan.md`.
- Configured execution path: `src/rsiplat/run_config.py:241`, `runner/main.py`, `runner/own_loop.py:79`.
- Task/site coupling in shared code: `runner/skills_data/rsiplat-compute.md:11`, `agent_cpu.py:29`, `eval_backends.py:52`.
- New evaluation protocol: `evaluation_backend.py:117`, `evaluation_runtime.py:57`.
- Example internal task coupling: `task_setups/godel.py:149`, `:168`.
- Remote artifacts for the audited run: `/mnt/shared-storage-user/account/rsi/runs/gpqa-local-driver-20261011-d0f4ab340e/{agent_process/report.json,gate_audit.jsonl,ledger.jsonl,heval/broker_state.json,heval/evaluation_runs/*/backend_state.json}`.
