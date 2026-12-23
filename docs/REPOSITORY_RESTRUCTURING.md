# Platform Restructuring: Responsibilities, Migration Checklist, and Acceptance Sequence

> Latest user decision: do not retain the legacy Host research loop, do not maintain backward compatibility with legacy experiment formats, and do not expose legacy entry points.
> The Batch 1 migrations in the table below record an intermediate historical step; the trailing sections of this document reflect the latest deletion outcomes.

This effort covers repository restructuring and local verification only; live experiments remain paused. For the audit baseline, see
[2026-10-11 Repository Audit](REPOSITORY_AUDIT_20261011.md). Existing experiment artifacts and frozen snapshots are not deleted.

## Design Constraints

- The primary Agent decides what to modify, issues execution requests, continues research based on feedback, and makes the final candidate selection.
- The Host handles configuration assembly, resource execution, permissions, budgets, fixed evaluation, and auditing; it never authors or supplements research decisions.
- Shared platform mechanisms do not recognize specific benchmarks, model names, image registries, or cluster addresses.
- Configuration selects implementations and parameters; domain logic is supplied by task plugins, and physical infrastructure differences are handled by backends.
- Do not introduce a bespoke loop per task, and do not replace complex code with an even more complex universal configuration language.
- Establish a single stable public execution path first, then expand task coverage and recursive capabilities.

## Module Responsibilities and Dependency Direction

| Module | Retained Responsibilities | Responsibilities to Remove or Stop Adding |
|---|---|---|
| `TaskSpec`/`RunIntent`/`RunConfig`/`TaskPackage` | Task intent, resource policy, plugin selection, run assembly, and freezing | Task-specific workflows; multiple sources silently overriding the same parameter |
| `runner`/`agent_worker`/`agent_process` | Persistent Agent session, tool publication, execution/recovery, and stop protocol | Host authoring next-turn research prompts; model names dictating the task loop |
| `ComputeBackend`/`PolicyGateway`/`AgentGate` | Public resource protocol, policy admission, execution, and reclamation | Generic layer hardcoding PJLab images; treating every backend as `rjob` |
| `EvaluationBackend`/`EvalBroker` | Evaluation lifecycle, candidate freezing, feedback permissions, and final evaluation | Branching on task names; library-specific execution details; Host selecting candidates |
| `Monitor`/`Budget`/`Artifact` | Audit events, cumulative budgets, artifact identity, and safe projection | Synthesizing rationales on the Agent's behalf; substituting fields/markers for actual completion |
| `task_setups`/`score_backends` | Current task implementations pending migration into standalone task plugins | Accessing private Host/Broker fields; reinventing resource or budget paths |
| `drivers` | Unified Driver descriptors, request/metering accounting, and remote or local implementations | Conflating Driver identity with target identity; special-casing task or model names |

The dependency flow must be: task configuration selects plugins → assembly layer injects public services → Agent initiates requests →
public services invoke backends → results and feedback return to the Agent. Core protocols must never import domain task implementations in reverse.
The legacy evaluation compatibility catalog currently resides in the bundled adapter layer and ships with the package; moving task branches out in Batch 1 does not yet constitute full extraction into standalone distribution packages.

## Single Canonical Execution Path

`multivac-rsi-run` → configuration validation and freezing → plugin prepares shared environment and binds evaluation →
Agent Runtime/Harness → Agent public tools → Compute/Evaluation/Monitor →
Agent reads feedback, continues turns, and makes selection → declared fixed final protocol → resource reclamation.

`ThreeBlockKernel`/`InnerLoop` are retained only as composition/compatibility APIs and must not serve as an alternative primary product path.
`iteration_session`, legacy Host launchers, and close-loop scripts must be evaluated item by item, marked legacy,
and retired from default product entry points. Do not move files first only to paper over dependency issues with a proliferation of import shims.

## Migration Checklist and Sequence

| Order | Work Item | Status | Acceptance Criteria |
|---|---|---|---|
| 1 | Strip task, model, image, and historical Session details from generic skills | Modified in Batch 1 | Skills document public tools only; task requirements come from `task-view`/inventory |
| 1 | Remove cluster image fallbacks from generic worker | Modified in Batch 1 | Explicit `worker.image` or operator environment required; missing values rejected before resource provisioning |
| 1 | Stop CLI substitution with Agent image; Gate validates role images per configuration | Modified in Batch 1 | Omitted images resolved by Host; explicit mismatched images rejected; custom backends may use their supported image identifiers |
| 1 | Move task branches of legacy evaluation policies into adapter compatibility catalog | Modified in Batch 1 | Legacy feedback/weight admission contracts preserved; public resolver contains no task-name conditionals |
| 2 | Authoritative configuration source table and normalization | Pending | Duplicate declarations with conflicting values rejected; brief generated from normalized task view |
| 2 | Evaluation convergence | Pending | New plugins use `EvaluationBackend` exclusively; legacy `ScoreBackend` given explicit deprecation horizon and entry boundary |
| 2 | Boundary between task plugins and Host public services | Pending | All five tasks refrain from reading or writing private Host/Broker state; shared budget accounting consistent |
| 3 | Generic execution operation encapsulation; lease ownership, reuse, and reclamation | Pending | Agent chooses actions; platform handles transport mechanics; duplicate provisioning fixed structurally rather than by inflating concurrency limits |
| 3 | Harness continuation/stop protocol convergence | Pending | Protocol never patched via task prompts; Host never generates research continuation turns |
| 4 | Minimal closed loop on a single task | Live runs paused; not yet executed | Standalone training/evaluation verification → public entry point verification → live two-turn feedback-driven improvement by Agent |
| 5 | Migration and unified acceptance of remaining four tasks | Pending | Identical runtime differing only in configuration and plugins; each task retains provenance evidence for training/execution and scoring |
| 6 | Hard modification boundaries, live library coverage, recursion/recovery, first external run | Deferred | Accepted against full delivery goals; platform completion is not declared merely because the first task passes |

## Batch 1 Compatibility Changes

- `agent_cpu.AGENT_RUNNER_IMAGE` and its pinned digest are no longer exported. Deployments must use an existing
  `worker.image` or pass an explicit image; callers invoking the legacy CPU helper directly may also set
  `RSI_AGENT_RUNNER_IMAGE`. No PJLab image is selected automatically.
- Any image explicitly specified by the Agent is forwarded verbatim to the Host. Omitted images are resolved via the Host's `lease_images`;
  existing compatibility handling for `extra.train_image` is preserved for Batch 1, while conflicting values continue to be rejected.
- When configuration locks a role image, the Agent may only use the exact same reference or the same full SHA256 digest.
  Unlocked image syntax is validated by the selected backend rather than guessed inside the Gate from backend class names.
- Unused helpers serving only legacy registry or training-image assumptions have been deleted without introducing replacement fallbacks.
- Configuration updates have followed suit: the four task packages exposing raw compute resources now declare explicit `lease_images`;
  three existing remote examples retain explicit `agent.worker.image`; AAR remains a reviewed action.
  For configuration locations, per-task mappings, and missing standard examples, see
  [Launch Configuration Guide](../examples/run_configs/README.md). Static validation passed across all five task packages and four existing configurations,
  and 61 related local tests passed; no live runs were executed.
- Legacy GPQA/AI4AI/Gödel policy bindings remain in the adapter compatibility catalog without altering evaluation datasets,
  scoring formulas, or hidden-feedback permissions. Legacy and modern evaluation lifecycles have not yet been merged.

## Verification Boundaries

Local tests neither request physical GPUs nor invoke live model APIs. Windows cannot exercise Unix domain sockets or
test cases requiring symlink creation privileges; historical wheel tests require `pip` and prebuilt wheels and do not constitute evidence
for this source-level refactoring.

Batch 1 source regression: across 19 selected modules, 162 passed, 23 skipped, and 2 deselected;
an additional GPQA task configuration / CLI public entry point contract test recorded 1 passed. Skips were primarily due to the absence of
Unix domain socket support on Windows; the two deselected cases respectively required Windows symlink privileges and
a local `pip` executable not installed in the test environment (used to validate historical wheels). Linux verification is not claimed on this basis.
`git diff --check` passed, and scans of generic skills for legacy task- or cluster-specific strings returned zero matches.
No new images were built, no remote deployments were performed, no compute resources were requested, and no models were invoked.

Each batch reports strictly: what changed, which special cases were eliminated, what compatibility was retained, what was verified,
and what remains unfinished. Experimental results, task reproduction, and platform usability are accepted independently.

## Remaining Historical Compatibility Costs

| Path | Still Affects New Runs? | Next Step |
|---|---|---|
| `EvalBroker.__post_init__` unconditionally resolves legacy policy | Yes; modern evaluations also enter the initialization compatibility path | Have modern `EvaluationBackend` own candidate and projection contracts directly; route legacy profiles explicitly through a legacy bridge without auto-detection |
| `runner.main.select_loop_mode` falls back to `host_orchestrated` when omitted | Configured product entry enforces `agent_owned`, but direct legacy runner invocations can still enter it | Default canonical entry exclusively to the Agent path; isolate the Host loop explicitly as a legacy entry point |
| Coexistence of `extra.train_image` and `lease_images.train` | Yes; task adapters still read the legacy field | Normalize and reject conflicts at the assembly boundary so adapters read a single public role configuration |
| `TaskSetup` accessing private Host/Broker fields | Yes | Expose public state/service interfaces first, then migrate plugin calls without adding per-task Host entry points |
| Legacy workspace / native checkpoint / snapshot recovery | Entered only on explicit resume, though the code remains in the package | Preserve historical evidence while isolating migration readers from current runtime recovery; make no claim that legacy runs pass recovery acceptance under new code |
| Legacy launchers and Host close-loop scripts | Not the default `multivac-rsi-run` entry point, but still directly executable | Inventory callers and retained use cases, mark as legacy, and phase out of distributed entry points |
| Cherry-picking shared code across multi-task branches | Development/release overhead rather than part of Agent research | Consolidate platform work exclusively on the main shared branch while keeping old task branches as historical evidence; stop blindly syncing outdated migration code |

No compatibility aliases were added for deleted image constants or CLI substitution helpers. Moving task policies into the
adapter directory in Batch 1 merely clarified boundaries and must not be represented as zeroing out historical technical debt. The next batch prioritizes converging authoritative configuration
sources and canonical session entry points before eliminating modern evaluation's reliance on legacy policies.

## Batch 2: Direct Deletion Without Compatibility Entry Points

- Deleted `InnerLoop`, `KernelCycleImprover`, Host continuation-prompt generators, legacy recursion wrappers, legacy
  `iteration_session`, and `legacy_improve`; canonical entry points execute Agent-owned sessions exclusively.
- Deleted legacy policies, the `ScoreBackend` registry, answer-session scoring, and historical closing formats.
  `EvalBroker` must bind an explicit `EvaluationBackend` or modern `EvaluationAdapter`; permission filtering,
  Monitor auditing, candidate freezing, and Agent-submitted final selection are retained.
- Deleted legacy workspace collector recovery, historical evaluation Python source reloading, and named legacy Formal mounts.
  Current recovery requires native checkpoints, fully recorded workspace bindings, and matching evaluator identity.
- Current resume manifests and Broker state use format `v2`; legacy formats are rejected outright without automatic conversion.
- Removed legacy progress mirroring and legacy CLI loop flags. Progress writes exclusively to `.rsi_iteration_status.json`; authoritative progress for configured runs
  continues to be read through the Unified Gate (`AgentGate`), and the Agent decides whether to continue turns.
- Deleted compatibility reads of `extra.train_image`; the three training task configurations and adapters now uniformly use
  `extra.lease_images.train`. Presence of the legacy field is rejected prior to resource provisioning.
- Deleted launchers, smoke scripts, and test cases serving only retired paths. Abstract `ThreeBlockKernel`,
  `TargetScope`, `Monitor`, public Compute interfaces, and current multi-worker recursion configuration remain intact.
- Rebuilt the Docker-build input wheel offline from clean source, verifying that deleted modules are absent and key source files
  match the repository. `Dockerfile` no longer embeds hardcoded PJLab proxy URLs. No images were built/deployed and no live runs were executed.

Existing experiment directories, raw datasets, model weights, and Git history are left untouched. Those files are historical records rather than live platform compatibility
features; legacy runs will not be resumed through the new codebase.

The next step is converging public service interfaces for task plugins and configuration assembly, investing zero further effort in legacy format migration.

Batch 2 verification: full local regression recorded 1374 passed and 69 skipped (Windows platform capabilities and uninstalled
optional Godel dependencies), with 1 upstream deprecation warning during tar extraction. Subsequent removal of the last orphaned wrapper code,
documentation updates, and package rebuild passed 128 tests across affected task, entry point, configuration, and distribution package checks.
All four current launch examples passed `RunConfig.check`. Added rejection tests for legacy resume manifests and legacy Broker
states, alongside wheel checks confirming the absence of retired modules and source consistency for active modules. No claim is made regarding physical
GPU or paper-benchmark acceptance; live runs remain paused.

## Batch 4: Five-Task Launch Configurations and Parameter Checks

Added standard `RunConfig` files for AI4AI and AAR, documenting historical deployment provenance, assets pending verification, and AAR judge mapping
differences. All five tasks plus the local ARC example pass structural validation and `TaskSetup`/`DriverService` parameter checks; these checks are not treated
as backend, asset, budget, or scientific research acceptance.

Added an explicit `--check-plugins` flag that imports trusted factories and inspects Python call signatures without invoking constructors
or lifecycle hooks; standard `--check` continues without importing plugins. Run startup now validates this same
parameter contract before instantiating the compute backend, ensuring missing or unknown keyword arguments fail before backend creation. No task-name branches or legacy interface shims were added.

The initial full regression run recorded 1377 passed, 69 skipped, and 1 failed; the sole failure came from an older test expecting the compute
plugin to load first. After updating that test's assertion to reflect the earlier parameter-validation order, all 38 related entry point, compute, and package contract tests passed.
No production source code was altered for that assertion. The wheel was rebuilt offline from clean source and diff checks passed. Live runs remain paused,
with no resource provisioning, model invocations, or remote deployments.

## Batch 5: Agent Final Selection and Session Closing

Removed `request_final`'s fallback behavior of implicitly selecting the most recent candidate, requiring an explicit string `attempt_id`; the CLI
correspondingly requires `--attempt-id`. Safe progress status now exposes `selected_attempt_id`, and reading or publishing a selection no longer marks
evaluation feedback as read. Deleted the legacy prompt-only continuation helper and the dead `stop=None` branch.

`EvalBroker` continues to cap new evaluation submissions; when the evaluation limit is reached without a final selection, the Runner continues honoring Agent-authored
continuations so the Agent can compare feedback and submit a final choice, without generating Host prompts or granting extra evaluation quota.
Voluntary stopping without a selection returns `selection_missing`; Driver failures take precedence over evaluation-limit completion checks.
Wall-clock and total budget deadlines terminate execution as before, and the Runner verifies candidate selection through the Gate before reporting run success.

Added local protocol tests using a live Broker and frozen candidate artifacts: after two evaluations, a third submission is rejected, and the Agent-authored
third session step selects the Round 1 artifact while subsequent workspace edits leave its frozen contents unaffected. This provides scripted Harness
protocol evidence rather than autonomous model research or paper reproduction acceptance. Failure, timeout, and missing-selection paths are also covered.
Full local regression now stands at 1385 passed and 69 skipped, with 1 existing tar extraction deprecation warning. The wheel was rebuilt
offline and diff checks passed. No training jobs, model APIs, cluster workloads, or image deployments were executed.

## Batch 6: Unified Evaluation Receipt Boundary (2026-10-12)

The public `validate_evaluation_receipt` helper verifies receipt types, declared protocol fingerprints, frozen candidate digests,
all declared metrics, finite numeric values, and JSON serializability, returning an immutable copy. Synchronous Adapters and native asynchronous
Backends share this exact validation inside `EvalBroker`; thread-bridge execution and recovery of completed receipts enforce the same contract.
A native backend reporting `completed` does not automatically make its receipt acceptable. Unfinished candidates and references restored during recovery
are re-validated against the active configuration when their receipts are read.

`EvalBroker` deep-freezes evaluation targets and passes independent JSON copies to factories and scorers; the thread bridge validates receipts against the pre-execution
immutable target so a plugin mutating its local copy cannot alter the validation baseline. Synchronous invocations
now also receive a Host-generated `execution_context`. The command wrapper no longer overwrites explicitly supplied empty or mismatched
identities and clears any stale current receipt upon failure. No task- or library-specific branches were added to the Kernel.

Deleted the unreferenced `restore_completed_code_attempt` method, closing the legacy path that injected `dataset_scores` directly;
restoration of current candidates, handles, and receipts remains intact. Updated plugin integration documentation and wheel source-consistency checks.
Added 17 boundary test cases covering synchronous mismatched identities/types/metrics, native candidate and reference protocol mismatches,
recovery validation, plugin config mutation, thread-bridge baseline mutation, explicit mismatched command identities, and stale receipt clearing.
Final full regression recorded 1402 passed and 69 skipped, with 1 existing tar extraction deprecation warning. No live runs or deployments were performed.

Standalone backend invocations without declared identity validate only known structural fields and do not count as fixed-protocol acceptance evidence. Verification of
real task assets and environments across all five tasks, live library integration, live Agent closed-loop runs, isolation, full-scale budgets, and multi-layer RSI remains pending.

## Batch 7: Startup Capability Negotiation and Configuration Ownership (2026-10-12)

Cleaned up residual ownership settings in the configuration layer: `EvaluationConfig` and `RunIntent` now accept `agent_owned` exclusively, with default values and
`TaskPackage` compilation defaults unified to Agent ownership; legacy Host and hybrid ownership modes are rejected at configuration load time.
Task index `ownership` fields now reflect the current architecture, preserving prior evidence classifications under `historical_evidence_ownership`,
and all five task acceptance statuses are explicitly marked `pending`. The index validator reports actual row counts rather than hardcoding five entries.

`EvaluationBackend` registry assembly and direct Broker binding now share capability negotiation: plugins must provide complete
lifecycle methods alongside well-typed, immutable `capabilities`. Misconfigured operation names, duplicate requirements,
invalid types, or incompatible API versions are rejected before plugin instantiation. `async` execution mode automatically requires `asynchronous` capability so asynchronous Agent requests
cannot bypass synchronous declarations; raw synchronous callables cannot satisfy full backend lifecycle requirements. Feedback modes unsupported by the Broker
are rejected at bind time. Valid capability declarations do not imply that the underlying execution environment has been independently verified.

Removed the fixed three-member enum for `modality`, accepting any non-empty user label negotiated against the backend's declared support set; added
simulation tests confirming that custom domains integrate without Kernel modifications while undeclared modalities are rejected.
No task-, model-, library-, or cluster-name branches were added, nor any legacy-mode compatibility shims.

Added 34 capability and configuration boundary checks; final full local regression recorded 1436 passed and 69 skipped, with 1 existing
tar extraction deprecation warning. All six launch examples passed structural and plugin parameter checks, and task index validation passed.
The wheel was rebuilt offline from clean source. Live runs remain paused, with no resource provisioning, model requests, or remote deployments.

## Batch 8: Evaluation Observation Contract and Candidate Library Selection (2026-10-12)

Standardized validation of backend handles, `status`/`wait`/`cancel` observations, and resource usage reporting. Invalid observations leave pending jobs intact;
`resume` may attach only to the original handle, and terminal states cannot regress or mutate. Cancellation executes according to negotiated capabilities. Composite evaluation
observation timeouts continue waiting on the original underlying task—fixing a bug where observation timeouts were misclassified as component failures—while component configurations are frozen and
share unified receipt validation without adding task- or library-specific branches.

Added 27 observation boundary checks, 8 reusable backend conformance checks, and 1 composite-wait regression test. Reference
fixtures run controlled CPU subprocesses to verify that cancellation, recovery, and waiting do not trigger duplicate scoring, without invoking models.
Rebuilt the wheel from clean source; full local regression recorded 1472 passed and 69 skipped, with 1 existing tar
extraction deprecation warning. Live third-party libraries, models, and cross-process runtime recovery remain unverified.

Added `OPEN_SOURCE_ADAPTER_CANDIDATES.md` comparing candidate frameworks for training, inference, and evaluation, defining the boundary
between container images and platform adapters, environment dependency conflicts, selection phases, and acceptance order. Public training plugins are not yet implemented.
Next, the user selects the initial library stack for adapter implementation and testing; no resource requests, live runs, or remote deployments were performed.

## Batch 9: Configuration Adaptation for the Selected lm-eval Plugin (2026-10-12)

Following the user's selection of LlamaFactory + vLLM + `lm-evaluation-harness`, audited the official `v0.4.9.2`
CLI and extended the `lm-eval` plugin to support `samples`, `gen_kwargs`, `include_path`, prompt templates, `device`, and
`system_instruction`. Native configuration rejects unknown fields, invalid types, and conflicting sampling flags; `model_args`
uses the official JSON format bound to the submitted candidate, interpolating only generated placeholder slots while preserving literal commas, quotes, and braces inside file paths and generation
arguments. Custom task directories are verified against configured digests before and after scoring,
explicit `samples` specifications must match actual evaluated item counts, and receipts record requested sample indices. Item counts are not treated as dataset identity proofs.

Added 39 configuration and identity boundary checks plus 8 public lifecycle conformance
checks against native `lm-eval` result payloads; the latter execute controlled CPU subprocesses without importing `lm_eval` or invoking models. Rebuilt the wheel from clean source
and added the `lm-eval` plugin to wheel source-consistency checks; full regression recorded 1519 passed and 69 skipped,
with 1 existing tar extraction deprecation warning. All library-specific logic resides strictly inside the plugin, with zero task-specific Kernel branches.

This does not constitute integrated acceptance of the three-library stack. The `image` field alone does not launch containers and still relies on the configured Python interpreter's
execution environment; unified container-image execution assembly, `TrainingAdapter`, and inference assembly remain to be implemented. No
candidate libraries were installed, no GPUs were requested, no models were invoked, and no remote deployments were performed; all five reproduction acceptances remain `pending`.

## Batch 10: Configured Compute Evaluation Execution (2026-10-12)

Added the public `ComputeEvaluationAdapter`, whose explicit `execution` configuration wires synchronous scoring plugins onto
the Host-injected `ComputeAdapter`: requesting `HEVAL` resources, waiting for readiness, staging frozen candidates, assets, and platform
source archives, assembling the scorer inside the worker, retrieving receipts, and releasing resources. `command`, `lm-eval`, and `Inspect` share the exact same
assembly helper, which user-supplied synchronous scoring plugins can likewise reuse; there are no task- or scheduler-name branches. Workers
receive only serialized configuration and staged files, never Host context objects. The platform source digest must be bound in configuration; inputs
are verified before and after scoring, and custom assets bind to worker-local paths by logical name rather than inheriting Host interpreter paths.

Resource readiness observation timeouts and transient observation errors continue waiting on the original lease, aborting only when the configured total readiness deadline expires.
Once scoring has started, jobs are never automatically resubmitted. Lease release failures block score publication. The thread bridge captures measured resource usage from the scorer's `usage()`
method—including usage incurred by failed scoring runs—and completed-run recovery preserves original measured usage while unknown usage remains `null`.
Current state schemas explicitly require the `measured_usage` field without legacy-format compatibility shims.

Added 23 configuration and live CPU end-to-end checks covering `command`/`lm-eval` output parsing, controlled native
CLI argument routing, completed recovery without rescoring, scoring failures, mid-run candidate/asset tampering, lease release failures, missing
context rejection, invalid resources/roles/configurations, and readiness observation failures versus configured deadlines. The CLI runner acts as a protocol fixture
with no live `lm_eval` model execution. Rebuilt the wheel from clean source; full regression recorded 1542 passed and
69 skipped, with 1 existing tar extraction deprecation warning. Added `CONFIGURED_COMPUTE_EVALUATION`
documentation covering configuration and boundaries, and included the new execution module in wheel source-consistency checks.

`LocalProcessBackend` provides no OS-level isolation and ignores container image tags; this batch does not verify container runtime isolation or remote execution isolation.
No GPUs were requested, no candidate libraries were installed, no models were invoked, and no remote deployments occurred. `TrainingAdapter`, inference assembly,
live three-library integration, and the five benchmark tasks remain pending acceptance and will continue to be built exclusively across public interfaces and plugins.

## Batch 11: Public Training Plan and Initial LlamaFactory Adapter (2026-10-12)

Added `TrainingCapabilities`, `TrainingAdapter`, `TrainingPlan`, and `training` registry assembly.
Immutable plans bind `ArtifactRef` inputs, recipes, commands, environment variables, package dependencies, `TRAIN` resource specs, and executor digests;
`TrainService.run_plan` reuses the existing `ComputeClient`, `PolicyGateway`, budget accounting, and `ArtifactStore`.
The worker validates input digests and dependency versions, binds worker-local paths, executes training, and collects outputs, recording provenance and
plan digests on the resulting candidate. Resource waiting was extracted into a shared Compute readiness helper so training and evaluation share identical observation and deadline
semantics without introducing a separate scheduler or Host research loop. `env` variables continue passing through `PolicyGateway` and cannot bypass policy filtering.

Audited the LlamaFactory plugin against the official CLI module entry point and JSON configuration file arguments, declaring full-parameter SFT and DPO support only.
Model, dataset, and output paths alongside training stage flags are bound by the plugin and re-verified during `train`, rejecting manually rebound plans;
the plugin validates dataset registries and complete weight-file structures, refusing to accept partial LoRA adapter outputs as standalone full models.
Library-specific CLI flags, source assumptions, and output validation remain encapsulated inside the plugin, keeping the Kernel free of model-, task-, or training-library branches.

Added 13 live CPU-process protocol checks covering both SFT and DPO recipe requests, input freezing, invalid recipes,
resource release on execution failure, `fixed_recipe` rejection of arbitrary plans, manual rebinding rejection, lease reuse across observation timeouts, and
rejection of partial LoRA outputs. Fixture metadata and dummy weight files serve protocol verification only and do not represent live LlamaFactory training.
Rebuilt the wheel from clean source with source-consistency coverage for the new modules; full regression recorded 1555 passed and
69 skipped, with 1 existing tar extraction deprecation warning. Configuration and contract details are documented in `CONFIGURED_TRAINING_ADAPTERS`.

This iteration exposes a synchronous Host-side assembly API not yet wired into unified launch configurations or the Agent CLI; mutable recipe
field policies, asynchronous status/recovery, and comprehensive Monitor training receipts follow in subsequent batches. No GPUs, models,
candidate library installations, or remote deployments were used; live three-library integration and the five task reproductions remain `pending`.

## Batch 12: Configured Recipe Mutation Permissions (2026-10-12)

Added the public `TrainingRecipePolicy`, freezing `base_recipe` and `mutable_fields` prior to run startup. Plan compilation
requests accept JSON Pointer patches exclusively, authorizing edits against decoded path segments; unauthorized fields, parent-object
replacements attempting to bypass leaf-level permissions, parent/child path conflicts, and non-finite numeric values are rejected, defaulting to zero mutable fields when omitted. Compiled plans bind the policy digest,
applied patches, and requested model/dataset identities, cross-checking the plugin-returned plan against declared capabilities. Training library hyperparameter names are never enumerated
inside the Kernel. Full Agent CLI entry points and model/dataset selection scopes remain for subsequent assembly.

Hardened `TrainingPlan` `ArtifactRef` and metadata schema validation; LlamaFactory re-verifies the dataset registry at execution time so
callers cannot bypass `prepare` via hand-crafted recipes. Synchronous registry assembly rejects plugins declaring asynchronous or in-flight recovery
capabilities so unimplemented capabilities cannot leak through. Added 11 public permission checks and 1 dataset-declaration bypass check.

Full regression surfaced a Windows `ConnectionAbortedError` in an existing Driver identity-rejection test:
the proxy returned HTTP `400` and closed the socket before draining an authenticated, valid, length-bounded request body. Fixed the proxy to consume
that validated frame before returning the identity rejection, leaving early rejections for unauthenticated or invalid-length requests unchanged and forwarding nothing upstream.
Existing identity, retry, and budget tests pass with zero live model calls. Rebuilt the wheel from clean source and
added `driver_proxy` to wheel source-consistency checks. Final full regression recorded 1567 passed and 69 skipped,
with 1 existing tar extraction deprecation warning. No GPUs, models, library installations, or remote deployments were used.

This remains Host-side compilation and protocol verification and makes no claim that the Agent training loop, three-library stack, or five tasks
have passed acceptance. Next steps continue unifying launch configurations, Agent action bindings, and the training lifecycle.

## Batch 13: Configured Agent Training Entry Point (2026-10-12)

Added `training` assembly to unified `run_config`: before the Agent session starts, startup freezes base models and static assets, binds recipe
mutation policies, and attaches the submission workspace. The Agent operates training via the Gate's `train.describe`/`submit`/`status`/`wait` endpoints and matching CLI
subcommands, with asynchronous execution managed by the public `TrainingAction`; the Host neither synthesizes training data nor authors next-turn research decisions.
This entry point coexists alongside existing `TaskAction` definitions without displacing other tasks' operations. Actors cannot submit arbitrary plans,
resource specs, container images, or Host filesystem model paths; only workspace-relative request files, dataset paths, and policy-authorized recipe patches are accepted.

Callers must supply a stable `request_id`: resubmitting the same ID reuses the existing job only when inputs match identically, whereas mutating dataset contents under the same ID is rejected.
Observation timeouts keep the underlying job running without resubmission. When configured, runs may reference a `base_job_id` produced by a completed training job within the same run,
binding the parent candidate and inheriting its weights without altering the Agent's own Driver. Source directories forbid path traversal and symlinks, and frozen artifacts enforce
configured byte limits; OS-level guarantees against adversarial concurrent writes or filesystem quota exhaustion are not claimed.

Job completions and failures write structured Monitor events and state evidence while scrubbing arbitrary `stderr` from public failure payloads; the service retains
lease receipts per plan and reports incurred resource usage even when library output validation fails. On Host shutdown, authorized in-flight training jobs drain before
resources are released. In-flight and terminal recovery are not yet implemented, so the canonical `resume` entry point explicitly rejects runs configured with `training`.
Training completions return artifact references only—weights are neither automatically exported into the Agent's writable directory nor auto-submitted to evaluation.

Added 12 passing local checks plus 1 check skipped on Windows due to symlink privileges, exercising the real CLI over an
authenticated TCP Gate across two sequential training requests, idempotency versus mutation rejection, recipe-policy and Host-research-request rejection, failed-job usage reporting,
pre-startup binding, authorized parent-model chaining, and observation timeouts. Production ML libraries and models were not executed; fixtures provide
CPU protocol verification only. Rebuilt the wheel from clean source and added the new modules plus Host/Gate/CLI changes to wheel source-consistency
checks; full regression recorded 1579 passed and 70 skipped, with 1 existing tar extraction deprecation warning.

Next steps continue with secure training-artifact handoff to evaluation, inference/serving assembly, and training recovery. No GPUs, live
Agent/model calls, candidate library installations, or remote deployments were performed; three-library integration and the five task protocols remain pending acceptance.

## Batch 14: Ownership-Verified Training Artifact Submission to Evaluation (2026-10-12)

Introduced the trusted server-granted `CandidateArtifactBinding` type: `EvalBroker` verifies source digests and byte sizes first,
re-freezes and re-verifies the payload inside its own `ArtifactStore`, and then enters the standard pipeline for `kind` validation, budget accounting, Monitor metadata and
anti-tamper checks, asynchronous scoring, receipt validation, and feedback projection. Network requests cannot supply raw artifact references directly or
substitute bound paths. Monitor logs record candidate provenance in `provenance` metadata rather than fabricating Agent workspace paths.
Training and evaluation may operate backed by separate `ArtifactStore` instances without treating store-local IDs as globally resolvable identifiers.

Added `train.evaluate` for the Agent, accepting only a completed training job from the active run, a stable `attempt_id`, and
the Agent's own submission rationale and target metadata. Training plugins declare evaluation-compatible artifact representations, rejecting submissions when incompatible with asynchronous evaluation targets;
duplicate requests observe the existing attempt without allowing task or metadata substitution under the same identity. Unacknowledged submissions
are never automatically retried, and neither training nor scoring auto-selects a final candidate or initiates a subsequent turn. Model weights are never materialized into Agent-writable
directories; evaluation consumes a private frozen copy while the Agent Driver remains completely separate.

Added 6 local end-to-end checks exercising the real CLI across two training jobs, two fixed evaluations, feedback reads, and explicit final candidate selection,
plus rejection of unknown jobs, identity rebinding, raw artifact references, source tampering, and mid-freeze mutations. Scoring
uses a controlled CPU protocol fixture rather than live model metrics or autonomous LLM Agent research. Rebuilt the wheel from clean source
and added the `candidate` module to source-consistency checks. Full regression recorded 1585 passed and 70 skipped,
with 1 existing tar extraction deprecation warning. No GPUs were requested, no models were invoked, no libraries were installed, and no remote deployments occurred.

Live library/model compatibility, vLLM inference assembly, training recovery, remote isolation, and the five fixed benchmark protocols remain pending acceptance.
This batch neither narrows the platform's overall delivery goals nor treats scripted pipeline tests as autonomous Agent research acceptance.

## Batch 15: Initial Target Batch Inference Plugin (2026-10-12)

Added `InferenceAdapter`, `InferenceCapabilities`, and `inference` registry assembly, with the vLLM plugin owning
engine and sampling configuration, package version checks, input identity hashing, and native output parsing. `InferService` reuses the existing
`INFER` resource role, budget accounting, compute execution, and artifact collection, adding CPU, RAM, disk, GPU memory, Python interpreter, and
`env` configuration while sharing the common Compute readiness observation mechanism. No Driver rebinding or training-library/task research branches were introduced.

Text batch requests accept unique item IDs and prompts only, loading model weights and tokenizers from the submitted checkpoint; the worker
verifies model digests, input items, and dependency versions before and after execution while checking original prompt ordering and completion counts. The Host independently re-verifies model,
input, and protocol identities alongside item IDs, generated text strings, and measured token counts, ensuring malformed outputs never return as successes. The synchronous batch
interface rejects asynchronous or long-lived serving capability declarations and makes no claim of persistent serving or VLM support.

Added 11 CPU protocol checks using explicit vLLM module and package-metadata fixtures across live subprocesses, covering
configuration and input rejections, version mismatches, mid-run model tampering, prompt-order violations, invalid text payloads, and lease release guarantees. No
live vLLM engine or neural model was invoked. Rebuilt the wheel from clean source and expanded wheel source-consistency checks; full regression
recorded 1596 passed and 70 skipped, with 1 existing tar extraction deprecation warning. Documentation is available in
`CONFIGURED_INFERENCE_ADAPTERS.md`.

Currently exposed as a Host-side service interface not yet wired to the Agent inference CLI, configured serving, or recovery; live container-image/model compatibility,
the three-library model loop, and the five task protocols remain `pending`. No GPUs were requested, no libraries were installed, and no remote deployments occurred.

## Batch 16: Enforcing Artifact Content Byte Limits During Copy (2026-10-12)

An audit found that byte-size limits on training request and dataset directories were previously checked only after copying completed, allowing oversized temporary
payloads to be written to disk first. Added `max_bytes` enforcement directly inside `ArtifactStore.add_path`, sharing a remaining content-byte budget across the entire directory tree,
checking byte counts incrementally during reads, and aborting before oversized bytes hit disk. POSIX platforms traverse directory trees via file descriptors without following symlinks, while non-POSIX platforms use
portable copy routines guarded by explicit symlink and file-type checks. Training request and dataset snapshots now route through this streaming copy budget without adding library- or
task-specific special cases.

Failure cleanup verifies that temporary staging directories reside inside the target `ArtifactStore` and removes only the unregistered snapshot from the failed attempt; read-only files or subdirectories
do not block cleanup. Snapshots within budget preserve identical content digests without needing legacy-format shims. Content-byte
limits do not cap inode counts, directory entry metadata, or filesystem block allocation overhead, and the portable Windows path makes no claim of
POSIX `openat`-equivalent kernel isolation against adversarial concurrent path-swap races.

Added 11 artifact boundary checks and 1 training entry point check covering exact-limit payloads, multi-file cumulative totals, mid-copy source growth,
write-budget enforcement, partial-write cleanup, read-only file cleanup, invalid/zero limits, and verification that rejected submissions create no training jobs. Rebuilt the wheel
from clean source and added the `artifacts` module to source-consistency checks; full regression recorded 1608 passed and
70 skipped, with 1 existing tar extraction deprecation warning. No GPUs, models, library installations, or remote deployments were used.

Agent inference CLI entry points, serving, recovery, live models/images, and the five task reproductions remain to be implemented and accepted.

## Batch 17: Configured Agent Inference Requests and Trained Model Handoff (2026-10-12)

Extended canonical run configuration with `inference`, binding plugin environments, pinned base-model names and digests, optional in-run trained
model sources, workspace input directories, and concurrency/byte limits. The Agent submits batch jobs via `infer describe`/`submit`/`status`/`wait`,
selecting only a logical model name and workspace input file without being able to rebind container images, engine flags, compute resources, or its own Driver.
`CandidateCatalog` permits trusted startup assembly to register custom model-source resolvers while keeping public mechanisms agnostic to specific libraries or tasks;
completed training model sources have their ownership and frozen artifacts verified by `TrainingAction`.

Training and inference now share `workspace_inputs` snapshotting. `OperationJobs` provides stable job IDs, asynchronous state tracking,
Monitor auditing, bounded observation waits, and graceful shutdown draining; duplicate submissions with identical bindings observe the original execution, and observation timeouts
never trigger resubmission. Plugin result projections must be JSON objects and are barred from overriding reserved public status or identity fields. Zero Host-authored continuation turns exist.

CPU protocol checks cover the live CLI and Gate, input and environment boundaries, duplicate requests, immutability of public status fields,
startup bindings, and end-to-end model-digest handoff where the Agent submits a training job and subsequently runs inference against the resulting checkpoint. Explicit
LlamaFactory and vLLM test doubles were used; no claim is made regarding live model compatibility or scientific benchmark performance.

Current recovery explicitly rejects runs configured with training or inference operations, as neither in-flight nor terminal job recovery is wired yet; resource usage from failed inference jobs
is accounted in `PolicyGateway`, while public failure-receipt projection remains to be surfaced. Output byte limits are checked after plugin result projection rather than acting
as streaming memory caps. Serving, multimodal inputs, live three-library closed loops, the five benchmark protocols, and N-layer RSI remain pending acceptance.
No GPUs were requested, no libraries were installed, no models were invoked, and no remote deployments occurred. Rebuilt the wheel from clean source and expanded package
source-consistency contracts; full regression recorded 1625 passed and 70 skipped, with 1 existing tar extraction deprecation warning.
An initial regression pass triggered a frozen-digest mismatch because source files were edited mid-run; rerunning the full suite after freezing source files passed cleanly.

## Batch 18: Request-Scoped Resource Evidence for Failed Inference (2026-10-12)

Added an isolated receipt-capture scope to `InferService` that records the exact lease receipts produced at the `Compute.release` boundary for each individual operation.
When plugin command execution, output schema validation, file staging, or result parsing fails, the Agent can still inspect incurred resource
usage and lease release status; failed jobs never return partial predictions or artifacts and never expose raw Python exception tracebacks publicly. No library-name
branches, model-digest-keyed shared receipt caches, or double-billing paths were introduced.

`ReceiptCapture` adheres to the shared Compute contract: repeated release calls on the same lease never double-count usage; across multiple leases,
durations sum while peak metrics take the maximum, and any missing measurement renders the corresponding aggregate field unknown (`null`). Rejections prior to resource provisioning report `usage=null`
with an empty receipt list; release failures lacking a backend receipt likewise refrain from claiming zero consumption. The `PolicyGateway` ledger remains the single authoritative budget record.

`OperationJobs` now allows trusted assembly to register failure projections subject to the same invariant that public status and identity fields cannot be overridden.
Agent query responses and `state.json` retain complete receipt records alongside `null` fields. Because Monitor's list projection truncates deeply nested
objects, resource evidence is emitted as per-lease release events followed by a terminal summary event, without widening visibility of private diagnostic data.

Added checks covering request-scoped receipt isolation, idempotent duplicate releases, unknown-metric aggregation, command/validation/parse/transport failures,
pre-provisioning rejections, non-leakage of private diagnostics, and prevention of failure projections spoofing success states. CPU protocol fixtures do not prove
live vLLM, model, container-image, or scientific task acceptance. Recovery, serving, and the five benchmark acceptances remain pending.
No libraries were installed, no compute was provisioned, and no remote deployments occurred. Rebuilt the wheel from clean source and expanded package contracts;
full regression recorded 1633 passed and 70 skipped, with 1 existing tar extraction deprecation warning.

Next steps unify training receipt scoping by removing plan-digest-keyed failure receipt lookups—preventing independent requests sharing identical plans
from overwriting one another's receipts—followed by designing the research-operation recovery contract for the new runtime. Existing Agent session and
workspace recovery does not imply training or inference jobs are recoverable, so the `resume` gate remains closed for now.

## Batch 19: Shared Request-Scoped Receipts Across Training and Inference (2026-10-12)

Migrated `TrainService` to the same isolated receipt-capture scope used by `InferService`, deleting the shared plan-digest-to-receipt
cache and `receipt_for_plan` lookup. `TrainingAction` now reads succeeded or failed resource usage directly from the active request scope,
preserving per-lease receipts and Monitor release events; plan content digests are no longer conflated with execution instance identities.
An Agent may execute the exact same compiled plan under distinct `request_id`s, and a pre-execution rejection on a subsequent request will never inherit resource consumption from an earlier run.

Training terminal state, candidate bindings, measured usage, and lease receipts are published atomically under a single lock so concurrent observers never see job completion before usage accounting settles.
Unknown usage metrics remain `null`; `PolicyGateway` remains sole owner of cumulative budget deduction, and presentation projections never bill twice. No library-, task-,
or compute-backend branches were added, nor any Host-driven automatic retries or legacy receipt compatibility paths.

Added tests executing the exact same typed plan across a sequence of success, pre-execution rejection, and second success—verifying
empty failure receipts, distinct lease IDs, and non-overwriting of prior job state—plus verification that Monitor release
events on output-validation failures match public failure receipts. Targeted checks across training, inference, and artifact-to-evaluation handoff passed; rebuilt the
wheel from clean source, with full regression recording 1635 passed and 70 skipped, plus 1 existing tar extraction deprecation warning.
No libraries were installed, no GPUs were requested, no models were invoked, and no remote deployments occurred.

A recovery audit confirmed that Compute currently supports workspace-retention reconstruction only and lacks an in-flight research-execution reattachment contract,
while Agent session recovery does not encompass training or inference jobs. Subsequent batches must persist operation inputs, policy digests, model
provenance, and execution identities, verify terminal artifacts, declare in-flight backend reattachment capabilities, and deduplicate post-recovery budgets.
The `resume` rejection for configured research services cannot yet be lifted, and re-running original commands from scratch must never masquerade as recovery.

## Batch 20: Pre-Execution Operation Manifests and Cold-Read Artifact Verification (2026-10-12)

Added public `OperationEvidence` to exclusively publish a Host-private manifest prior to execution, binding the `request_id`,
semantic `binding`, startup configuration and runtime permission digests, request `payload`, and typed input artifacts. Training manifests persist the complete
compiled plan and parent candidate identity, while inference manifests persist the resolved model identity; job state and Monitor submission events record the manifest SHA-256 digest, exposing only
the digest to the Agent. Pre-existing manifests lacking a registered terminal outcome block overwrite re-execution, and oversized manifests fail prior to execution according to the configurable
`max_manifest_bytes` limit. Zero task-name or library-name branches and zero legacy experiment manifest shims were introduced.

A fresh-reader verifier checks manifest digests, operation kinds, startup authorization, and every retained input artifact from disk. `ArtifactStore` cold reads
now support safe nested relative paths, and both hot and cold reads re-verify entry types, byte sizes, content digests, and symlink-free boundaries so
recovery cannot be tricked into accepting directories or symlinks where regular files were frozen. Subsequent Agent workspace edits cannot alter frozen requests. Host-private manifest `fsync`
does not constitute a distributed filesystem transaction or power-loss recovery guarantee, and canonical `resume` continues rejecting research operations.

Added checks covering fresh-reader cold verification, post-submission workspace mutations, config/manifest/input tampering, prevention of re-execution on uncommitted manifests,
byte-limit enforcement, corrupted artifact metadata, and nested relative filenames; CLI tests verify persisted training
plans and inference model declarations on disk. Targeted suite recorded 90 passed and 3 skipped; full regression recorded 1647 passed and 71 skipped,
with 1 existing tar extraction deprecation warning. Rebuilt the wheel from clean source with package contracts covering the new module.
No models, GPUs, dependency installations, or remote deployments were used.

The full recovery design and remaining evidence requirements are documented in `RESEARCH_OPERATION_RECOVERY.md`: next steps persist provisioning and
execution identities alongside sealed terminal evidence, restore typed plans, candidates, and evaluation `handoff` records, and then wire explicit backend
`attach`/`observe`/`get`/`release` primitives with cumulative budget reconciliation. Pre-execution manifests alone do not mean job recovery is active.

## Batch 21: Sealed Terminal Evidence and Host-Level Completed Operation Recovery (2026-10-12)

Extended `OperationEvidence` with write-once terminal evidence files binding the original pre-execution manifest, final outcome, and typed output
artifacts. Job `state` and Monitor completion events record `terminal_sha256`; `max_terminal_bytes` is configurable and
defaults to `8388608`. If terminal evidence publication fails, the job never reports early success—instead transitioning to `unresolved` without automatic resubmission.

The Host layer can now explicitly restore sealed completed or failed training and inference operations. Recovery validates all pre-execution manifests, terminal records, input and output artifacts,
lease receipts, and Ledger settlements before populating active registries; any unfinished, missing, or conflicting record aborts recovery immediately. Training recovery
reconstructs typed plans while verifying executor digests, recipe policies, capabilities, and candidate/parent provenance; inference recovery re-verifies
authorized model provenance and parses retained output artifacts through a new `project_artifact` plugin hook without invoking `run` or fabricating
synthetic execution receipts. Original `request_id`s, candidate digests, and result identities remain invariant, and duplicate submissions simply observe the restored terminal state.

Ledger verification distinguishes authoritative lease settlements from subsequent diagnostic entries so diagnostics cannot clobber settled receipts, cross-checking aggregate usage totals. Auditing
uncovered a bug where repeated `PolicyGateway` `release` calls dropped previously measured `usage`; `PolicyGateway` now preserves the original receipt from the first settlement while ensuring duplicate
releases never bill twice. Zero library- or task-specific branches govern failure handling, recovery, or research decisions.

CPU protocol checks against fresh Host/`ArtifactStore` instances and the live CLI verified recovery of succeeded and failed training and inference jobs,
preserved candidate identities, budget start timestamps, zero new leases on duplicate post-recovery requests, and rejection of tampered results, artifacts, ledgers, or unfinished
states—plus transitions to `unresolved` on evidence-write failure and recovery of original settlements after infrastructure errors. All 32 targeted
recovery, anomaly, and inference checks passed; full regression recorded 1659 passed and 71 skipped, with 1 existing tar
extraction deprecation warning. Rebuilt the wheel from clean source with source-consistency checks covering the Gateway receipt fix.

Canonical native `resume` still rejects runs configured with research operations: joint startup prechecks, Agent session restoration, model catalogs,
evaluation `handoff` state, and Driver bindings are not yet assembled together and must not be unlocked merely because the Host-level API passes. In-flight job
reattachment still requires backend contracts, and all five task reproductions remain pending acceptance. No models, GPUs, installations, or remote deployments were used.

## Batch 22: Recovery Assembly for Startup Sources and Evaluation Handoffs (2026-10-12)

Added public `startup_sources` persistence: configuration factories freeze base-model and static-asset references at initial launch while preserving inference model
`Candidate` identities. Host recovery reloads those frozen references and catalog entries rather than re-reading live filesystem source paths, allowing prior results
to remain readable with unchanged model IDs even if original external model files were moved or removed. Startup bindings must be complete and match configured digests;
no legacy source-format fallbacks or live-path re-import workarounds are provided.

Added public `EvaluationHandoffs` to exclusively persist handoff intent and candidate bindings before calling `EvalBroker`, sealing an
`ack` record once accepted. Removed `TrainingAction`'s previous in-memory and summary-file handoff cache; recovery verifies training job ownership and cross-checks
candidate provenance and method metadata via `EvalBroker`'s new `submission_identity` query. If crash interruption occurred after Broker acceptance but before `ack` sealing, recovery simply observes the existing
`attempt` without resubmitting or rescoring. Unaccepted handoffs remain `unresolved`, whereas sealed `ack` records whose corresponding Broker entry is missing or conflicting
abort recovery. Submission acknowledgment (`ack`) remains distinct from scoring completion, and final candidate selection still requires an explicit Agent request.

Auditing also revealed that an initialized `EvalBroker` previously wrote no disk `state` prior to the first evaluation submission, preventing clean recovery if interrupted before Round 1 evaluation. Initial
Broker setup now persists an explicit empty state immediately, while pre-existing state requires explicit `resume` and forbids silent re-initialization overwrite.
Zero task-name branches, Host-driven research retries, or legacy experiment format shims were added.

Added checks covering post-launch removal of external startup sources, recovery across configuration factories, fresh Hosts, and the CLI, startup identity conflicts,
recovery of acknowledged and lost-`ack` evaluations, non-resubmission of unknown acknowledgments, and rejection of Broker metadata conflicts.
Targeted recovery and native-path suites recorded 32 passed and 1 skipped. Rebuilt the wheel from clean source; full
regression recorded 1670 passed and 71 skipped, with 1 existing tar extraction deprecation warning.
Joint prechecks for canonical native `resume`, in-flight job reattachment, and the five task acceptances remain unfinished.
No live model/GPU runs, dependency installations, or remote deployments occurred.

## Batch 23: Canonical Native Terminal Research Recovery and Startup Prechecks (2026-10-12)

Lifted the blanket `resume` rejection for runs configured with `training` or `inference`, wiring a read-only research recovery precheck into canonical startup.
Before instantiating compute backends or provisioning a new Agent worker, startup verifies original frozen startup sources, typed plans and recipe policies, all terminal research
records and artifacts, original budget `start` timestamps and Ledger settlements, evaluation handoffs, and frozen Broker candidates—reusing the exact same recovery validators
rather than introducing a looser precheck path. Unfinished jobs, missing files, tampered digests, or conflicting identities abort startup without authorizing re-execution.

Added Host-private checkpoint binding and static submission-identity verification to `EvalBroker`, with handoff records storing actual checkpoint locations and
protocol digests rather than assuming every deployment uses a uniform checkpoint directory layout. Once the new Agent worker becomes ready, the Host restores and re-verifies
the Broker, model catalog, training and inference registries, and evaluation handoffs before resuming the native Agent
session. Lost-`ack` handoffs reconcile against and observe the original Broker submission while preserving original feedback visibility, frozen candidates, and budget deadlines. Final selection
remains an explicit Agent action, with zero Host-authored research turns, task-name branches, or legacy format shims.

Canonical entry-point CPU tests cover full end-to-end training → evaluation → interruption → resumed feedback read → explicit final selection, trained-checkpoint
inference recovery, and lost-`ack` handoff recovery, alongside pre-backend rejection of unfinished jobs, handoff conflicts, tampered training inputs, and tampered Broker candidates.
Targeted native and handoff suites recorded 32 passed and 1 skipped. Rebuilt the wheel after freezing source files;
full regression recorded 1677 passed and 71 skipped, with 1 existing tar extraction deprecation warning.

In-flight job reattachment, interruptions prior to provisioning confirmation, and Host-managed local Driver reconstruction remain rejected pending backend contracts.
Live Agent sessions, production ML libraries/models/images, physical isolation, and the five scientific benchmark acceptances remain unfinished; no live models,
GPUs, library installations, or remote deployments were executed.

## Batch 24: Optional Compute Execution Identity and Original Command Observation (2026-10-12)

Added library- and scheduler-agnostic `ExecutionRequest`, `ExecutionHandle`, `ExecutionObservation`, and
`ExecutionTrackingBackend` contracts. Backend `Capabilities` explicitly declare `tracked_executions`; backends lacking this capability
reject tracked execution calls outright rather than emulating them via synchronous `exec`. `PolicyGateway` and `ComputeClient` enforce existing lease authorization,
policy-filtered `env`, and timeouts while binding a stable execution ID to command inputs so subsequent observations preserve original execution identity; unconfirmed launches perform read-only `lookup` only.
In-flight tracked executions forbid overlapping tracked commands or synchronous `exec` calls on the same resource, and terminal execution states can never revert to `running`.

Host-only execution checkpoints omit raw command strings and `env` payloads, allowing trackers to reconstruct read-only observation handles against matching `backend` and resource identities.
This primitive alone is not yet lease reattachment or canonical in-flight recovery; training and inference services have not switched over yet, and existing in-flight `resume` rejections remain enforced.
Subsequent batches must persist provisioning intents and lease bindings, wire backend `attach`, reconcile original clocks and budgets, and connect service-level output collection.

Live CPU subprocess conformance tests use atomic counter files to verify single-execution guarantees across lost launch acknowledgments and fresh tracker instances,
covering observation errors, input/handle mismatches, overlap rejections, role boundaries, and checkpoint redaction privacy.
Targeted Backend and existing recovery checks recorded 40 passed, while an additional interface/configuration suite recorded 36 passed. Rebuilt the
wheel from clean source; full regression recorded 1682 passed and 71 skipped, with 1 existing tar extraction deprecation warning.
No models/GPUs, environment installations, or remote deployments were used.

## Batch 25: Original Lease Reattachment Interface and Constraints (2026-10-12)

Added the optional `ResourceRetentionBackend` contract alongside Host-only lease `checkpoint` and `restore` primitives.
Reattachment validates matching task ID, `run` ID, `backend` identity, resource `handle`, and permission digest; remaining lease deadlines deduct elapsed wall-clock interruption time,
while backward clock jumps, already-settled Ledger leases, conflicting checkpoints, and invalid execution digests are rejected.
No task-name branches, Host research loops, or legacy format shims were added. Lease checkpoints exclude raw commands and `env` variables.

CPU fixtures running persistent child processes within a shared backend service verify that a fresh `PolicyGateway` instance observes the original running command
with an execution count of `1`, honors the original lease deadline, and returns idempotent receipts across duplicate releases. This fixture does not prove cross-process persistence in production cluster backends or
fencing against split-brain legacy controllers. Automatic transactional persistence of provisioning intents, training/inference service reattachment, and canonical in-flight recovery remain pending.
No model/GPU experiments, environment installations, or remote deployments were executed.
After freezing source files, rebuilt the wheel from a clean directory; full regression recorded 1702 passed and 71 skipped,
with only the existing tar extraction deprecation warning. The user's pre-existing `uv.lock` was left untouched and excluded from this batch.

## Batch 26: Persistence of Original Compute Provisioning and Execution Intent (2026-10-12)

Host-private `control/compute_leases` now stores write-once provisioning, lease, and execution-identity records, while the Ledger
records corresponding SHA-256 digests and sequence numbers. Tracked commands persist a `prepare` record flushed to disk before invoking `begin`; lost launch acknowledgments recover observation via the persisted execution ID.
Recovery validates the original `RunAuthority`, the unbroken hash/sequence chain, and original provisioning intents, rejecting missing, tampered, or uncommitted records rather than falling back to stale
checkpoints or re-issuing commands. Interrupted synchronous commands/sessions and unconfirmed `provision` requests remain explicitly marked `unresolved`.

Configuration adds only `TaskSpec.extra.compute_retention.max_checkpoint_bytes`, with zero task-name
branches, Host research loops, or legacy experiment format shims. Repeated polling of unchanged states avoids redundant disk writes, whereas any single record exceeding the byte cap
or failing atomic publication halts further execution. The interface remains a Host-only Python API; the Agent has zero read access to the `control/` directory.
Shared-service CPU fixtures verify automatic journaling, lost-acknowledgment recovery, single-execution guarantees, and ledger/directory permission boundaries.
Shared root ledgers isolate resource indices per `RunAuthority`, backed by additional tests for multi-execution scopes, byte-limit rejections, and orphaned records.
Production backend persistence/fencing, release confirmation recovery, training/inference service reattachment, and live five-task acceptance remain pending.
Targeted compute-evidence and execution-contract suites recorded 39 passed, and existing Gateway/Host/budget suites recorded 55 passed.
Rebuilt the wheel from frozen source; full regression recorded 1716 passed and 71 skipped, with 1 existing tar warning.
No model/API/GPU experiments, library installations, or remote deployments were launched.

## Batch 27: Shared Command Collection Path for Training and Inference (2026-10-12)

Added explicit `sync` versus `tracked` execution mode configuration for `train` and `infer` under `TaskSpec.extra.service_execution` (defaulting to
`sync`); selecting `tracked` against a compute backend that does not declare tracked-execution support fails prior to Host startup and resource provisioning rather than silently falling back.
Compiled training plans, helper scripts, and inference runs share a single execution-policy runner where lost acknowledgments or transient observation errors query the original execution ID only.
Artifact collection proceeds exclusively after observing a genuine `completed` terminal state, bounded by the original lease deadline; receipt-capture contexts
bind to the frozen execution policy so post-startup mutations to configuration dicts cannot alter runtime execution behavior.

Zero task-name branches, Host research loops, or Driver/Target conflations were introduced. CPU protocol doubles exercise SFT/DPO
training artifact collection alongside inference output and receipt capture; live ML libraries and neural models were not executed. Production Backend execution persistence,
joint cold recovery of in-flight service operations and compute leases, idempotent provisioning confirmation, and release confirmation remain to be implemented.
Service and library protocol suites recorded 47 passed; Agent entry point and existing recovery suites recorded 51 passed and 1 skipped;
execution-policy configuration and live CPU collection tests recorded 11 passed. Rebuilt the wheel from frozen source; full regression
recorded 1727 passed and 71 skipped, with 1 existing tar deprecation warning. No live model/API/GPU runs or remote deployments occurred.

## Batch 28: Persistent Binding Between Operations and Original Leases/Executions (2026-10-12)

Added generic `OperationComputeBindings` with typed cross-references flushed exclusively to disk and anchored via a Ledger `NOTE` before any compute lease request or command is issued,
recording the parent operation `manifest` digest, authority scope, requested lease spec, `resolved` resource digest,
and semantic plus concrete execution digests while omitting raw `argv` and `env` secrets. Training and inference share `ReceiptCapture` binding integration,
Monitor logs request lifecycle transitions and evidence digests only, and public job states expose path-redacted `compute_bindings` summaries.

Terminal operation recovery no longer trusts receipts in isolation: it cross-checks complete original compute bindings, Ledger `NOTE` anchors, and receipt lease ownership,
rejecting missing, tampered, orphaned, misattributed, manifest-deleted, or cross-lease borrowed receipts.
A single operation may bind multiple sequential leases while duplicate execution requests against the same bound lease neither rewrite records nor re-dispatch commands.
Zero benchmark-name branches, Host research loops, or legacy format converters were added.

Canonical joint reattachment of in-flight operations, production Backend identity/isolation, and provisioning/release confirmation recovery remain unfinished.
This batch performed CPU protocol development and verification only, with zero live model/API/GPU runs or remote deployments.
Binding, evidence, and receipt suites recorded 23 passed and 1 skipped; Agent entry point and existing recovery suites recorded 50 passed and 2 skipped.
Rebuilt the wheel from frozen source; full regression recorded 1737 passed and 71 skipped, with 1 existing tar warning.
Ownership metadata alone does not enforce runtime access control on service leases; operational authorization for service resources follows in the next batch.

## Batch 29: Operational Authorization for Service Resources (2026-10-12)

Training, inference, and environment services now execute under Host-minted service access scopes, with each operation binding delegating an isolated per-operation sub-scope.
`PolicyGateway` rejects attempts by generic Agent compute clients to operate on service-owned leases, cross-operation lease borrowing, and service attempts to hijack raw Agent-owned
leases. Scopes strictly narrow existing role permissions rather than escalating privileges, and `service_scopes.roles` allows configuration to extend scope enforcement to custom user services.
Deferred contexts and adapter hooks remain supported; interactive sessions re-verify access scopes on every command, ensuring new connections never inherit stale authorization.

Lease `owner` descriptors are anchored in the Ledger prior to `provision` and preserved across lease checkpoints. Recovery verifies both the original `owner` identity and
permission digest, preventing ownership metadata from being stripped or rewritten to expose a service lease to raw Agent commands; only explicit Host rebinding mints a fresh runtime
capability handle while invalidating prior handles. Public lease descriptions and forged fields sent over `AgentGate` cannot function as access credentials.
Zero benchmark branches, Host research loops, or legacy experiment format shims were added.

This batch verifies `PolicyGateway` API authorization; production Backend controller fencing, OS-level container isolation, and canonical joint recovery
of in-flight operations remain pending. No live model/API/GPU experiments, library installations, or remote deployments occurred.
Service authorization, session, and Agent entry point suites recorded 69 passed, while retained-resource and research recovery suites recorded 48 passed.
Updated one fault-recovery test to verify both rejection of unauthorized generic Agent release calls and idempotent original receipt return on authorized Host release without
double billing (39 related tests passed). With source frozen and the runtime wheel synchronized, final full regression
recorded 1765 passed and 71 skipped, with 1 existing tar extraction deprecation warning.

## Batch 30: Original Execution Prechecks and Original Artifact Collection (2026-10-12)

Added `OperationExecutionRecovery` to discover in-flight resources from operation `manifest`s and the Ledger, validating complete compute bindings,
unsettled leases, `owner` scopes, resource specs, concrete and semantic command digests, and execution `tracker` state—re-verifying invariants immediately prior to `attach`.
Recovery reattaches strictly to the original lease and execution handles while rebinding service access capabilities, never provisioning fresh resources or re-dispatching commands. Partial attachment verification failures never
report success, repeated calls within the same Host preserve active capability handles, and tracked commands require unambiguous unique IDs.

Extended the shared execution-policy runner with `collect` so normal execution and post-reattachment recovery share identical artifact-collection paths for training plans, while inference likewise
collects outputs directly from the original execution. Zero input re-uploads, command resubmissions, Host research turns, or benchmark branches exist.
CPU protocol doubles confirm that a fresh Host instance collects SFT, DPO, and batch inference outputs produced by an already-running child process while resource provision and command execution counts stay at `1`.
This is not yet canonical in-flight `resume`: wiring operation registries, Adapter output validators, native Agent sessions, and
receipt/terminal sealing together—alongside production backends and live neural models—remains pending acceptance.
Targeted in-flight execution, service, and existing recovery suites recorded 41 passed; after freezing source and rebuilding the wheel, full regression
recorded 1777 passed and 71 skipped, with 1 existing tar extraction deprecation warning. No live model/API/GPU
experiments, library installations, or remote deployments were conducted.

## Batch 31: In-Flight Registry and Adapter Validation Assembly (2026-10-12)

Added explicit Host-side `restore_running` entry points to the training and inference registries: recovery first validates persisted job state, pre-execution `manifest`s,
model and input scopes, authorized recipe patches, resource specs, and compute bindings before reattaching to the original lease and invoking `collect`.
Shared platform code delegates strictly to plugin collection and validation hooks, keeping library-specific rules such as managed output paths encapsulated inside Adapters.
Normal execution and in-flight recovery share identical LlamaFactory and vLLM input/output validators with zero benchmark-name branches.

Receipt-capture contexts restore original `compute_bindings`, and registries seal write-once terminal records under the original `job_id`. Subsequent Agent `status`/
`wait` queries and downstream model selections read the recovered outputs seamlessly, duplicate requests under the same ID trigger zero re-execution, and output validation failures release leases cleanly without
publishing invalid candidates. CPU protocol doubles verify single-execution counts, scope ownership, terminal sealing, and negative tampering rejections.

Canonical `run_from_config` native prechecks and worker-readiness assembly have not yet enabled this mode, so public
`resume_running` capability reporting remains `false`. Production Backends, Drivers, and the five live scientific benchmark acceptances remain unfinished;
no live model/API/GPU runs, library installations, or remote deployments occurred in this batch.
In-flight registry protocol tests recorded 6 passed, and recovery/handoff/authorization suites recorded 30 passed; after freezing source and
rebuilding the wheel, full regression recorded 1783 passed and 71 skipped, with 1 existing tar extraction deprecation warning.

## Batch 32: Configured In-Flight Research Recovery (2026-10-12)

Extended `RunResume` to explicitly select `research_recovery=terminal` or `tracked`, recording the chosen mode in the persisted resume
`request` and Monitor audit log. Before instantiating backends, the canonical entry point runs the read-only research-evidence precheck, then verifies
that the configured compute backend declares both `tracked_executions` and `ResourceRetentionBackend` support prior to provisioning a replacement Agent worker; once the worker is ready, startup re-verifies in-flight
operations and collects their results through the training and inference registries. Shared layers remain completely agnostic to benchmark or library names, leaving library output checks inside
Adapters. Original research commands are never re-dispatched and no Host research loop exists.

Joint CPU protocol tests exercise end-to-end recovery from an in-flight training job and in-flight inference job through resumed Agent feedback inspection and explicit final candidate selection, confirming request deduplication, preserved
lease receipts, deducted lease deadlines, and consistent cumulative budgets. Backends lacking retention or tracking capabilities fail cleanly before replacement worker
provisioning. `workspace_relative` normalizes logical relative paths so Windows `Path` separators never mismatch POSIX
research manifest paths. Targeted recovery suites recorded 45 passed and 1 skipped.

Current production cluster Backends do not yet implement the in-flight reattachment contract, and dynamic Gate endpoints or mutated environment variables appropriately cause permission-fingerprint checks
to reject reattachment rather than weakening verification or writing secrets to disk. Host-managed local Drivers and the five live scientific benchmark acceptances remain unfinished.
No live model/API/GPU runs, library installations, or remote deployments occurred.
Rebuilt the runtime package after freezing source; full regression passed (1864 items collected, including environment-skipped items),
retaining only the existing tar extraction deprecation warning.

## Batch 33: Configured Service Resource Entry Points and Five-Task Migration Audit (2026-10-12)

Restricting access to already-provisioned service leases alone would not stop an Agent from provisioning a separate raw lease to bypass controlled training recipes or review gates.
Added `TaskSpec.extra.service_only_roles` to restrict designated resource roles exclusively to Host-minted service contexts
during Agent-initiated provisioning, rejecting direct `ComputeClient` or `AgentGate` lease requests prior to Backend `provision`.
Configured services still bill against the Agent requester, preserving role permissions, concurrency/resource caps, and cumulative budgets, while public
owner metadata cannot spoof runtime access capabilities. Lease reattachment during recovery enforces preserved service-role restrictions identically.

Agent `describe` responses now expose `request_routes`, accompanied by reusable configuration snippets under `examples/config_fragments`.
Custom user services and worker roles validate under the exact same policy without task-name or training-library branches.
Two-round training, evaluation handoff, and in-flight job recovery all pass CPU protocol verification with `service_only_roles` enabled; related
Gateway, service-authorization, and CLI suites passed, and the rebuilt runtime wheel passed package contract checks.
Targeted checks for this batch totaled 82 passed and 2 skipped; a full-repository regression rerun was omitted for this incremental check.

Added `FIVE_TASK_PUBLIC_INTERFACE_MIGRATION.md`, auditing each of the five benchmark tasks against current source code across entry points,
evaluation paths, and remaining migration gaps. Because the five existing `run_configs` did not yet bind public training/inference adapters, their
raw-lease task briefs were left unaltered and `service_only_roles` was not prematurely enabled where it would break current configurations. Next steps migrate GPQA first,
validate arbitrary authorized training methods via PostTrainBench, and preserve Formal replay and AAR review-gate semantics.
No live model/API/GPU experiments, library installations, or remote deployments occurred, and five-task completion is not claimed.

## Batch 34: GPQA Migration to the Public Training Interface (2026-10-12)

GPQA no longer exposes a hardcoded trainer script or raw `TRAIN` lease commands to the Agent. The task now requires a configured `training` service,
driving data synthesis, fine-tuning, and checkpoint handoff through `train.describe`/`submit`/`wait`/`evaluate` while keeping all compute provisioning
strictly triggered by Agent research requests. `TaskSetup` declares service dependencies via `required_research_services`,
validated by generic startup prior to Backend instantiation while task-specific invariants remain encapsulated inside the GPQA plugin. Zero
GPQA- or LlamaFactory-name branches were added to shared platform code. Training Adapters now declare an `input_contract` projected directly to the Agent.

GPQA startup verifies that `training` and the baseline evaluation share the exact same base-model path and cross-checks the actual baseline model directory-tree digest against
the declared training base-model digest. `path_identity` reuses `ArtifactStore` hashing and symlink-boundary checks in
read-only mode without duplicating multi-gigabyte weight directories. GPQA now enables `service_only_roles` on `TRAIN` and `INFER`, retiring the legacy fixed trainer script,
its orphaned unit tests, legacy raw-lease task brief instructions, and historical operational scratch notes in `task_spec`.

The sample GPQA `training` configuration selects LlamaFactory full-parameter SFT (1 epoch, seed `23`, single GPU with 8 CPUs and 128 GiB RAM),
allowing the Agent to iterate purely on training data and optionally chain off completed checkpoints within the run—an explicit adaptation from the historical LoRA recipe.
Model tree SHA-256 digests, exact library versions, chat templates, and training container image references retain explicit operator placeholders so the example cannot be
mistaken for a ready-to-launch live run without fabricating asset digests. The task `README` documents operator preparation steps.

Canonical entry-point CPU protocol tests pass baseline evaluation plus 5 training rounds against the 100-question evaluation protocol through explicit Agent final selection,
and confirm pre-Backend rejection of missing services or mismatched base-model bindings alongside pre-training rejection of baseline digest mismatches.
ML libraries and inference engines use explicit protocol doubles rather than constituting scientific reproduction evidence. Production environments,
live Drivers/models, and migration of the remaining four tasks remain pending acceptance; no installations or live runs occurred.
After freezing source and rebuilding the runtime wheel, full regression passed (1877 items collected, including environment-skipped items),
retaining only the existing tar extraction deprecation warning.

## Batch 35: Generic Method Bundles and PostTrainBench Migration (2026-10-12)

Added the generic `python_method` training Adapter: the Agent edits method code and auxiliary data inside configured writable workspace roots,
and the public training service freezes the method bundle and invokes the declared `entrypoint` with standardized `model`, `recipe`, and `output`
arguments. Algorithms, package dependencies, environment variables, output checkpoint requirements, and compute specs are all declared via configuration, keeping both the Adapter and shared services agnostic
to benchmark names. This preserves full algorithmic code-modification freedom without constraining PostTrainBench to fixed SFT hyperparameter tuning.

Introduced `TrainingPlan.v2` adding digest-bound `output_subdir` collection so shared services collect strictly the declared output subdirectory; `v1` plans are rejected without automatic
up-conversion. Normal execution and in-flight `collect` recovery share identical plan, recipe, and output validators while preserving original operation identities across receipts and budgets.
CPU checks verify custom-named output subdirectories, iterative code/data revisions, lease release on output validation failure, and in-flight
execution reattachment with atomic execution counts confirming zero duplicate runs on recovery.

Migrated the AIME (PostTrainBench) task to `train.submit`/`wait`/`evaluate`, providing the baseline starter implementation at `methods/starter/run.py`
while allowing the Agent to author and select alternative authorized training methods. Every training job starts cleanly from the initial base model, cross-checking the baseline directory-tree
digest against the training base-model declaration; legacy `train_image` and `train_python` parameters on `TaskSetup` moved into top-level
`training` configuration. Workspace inputs, base-model provenance, complete `final_model` weight validation, and the official 30-problem AIME evaluation protocol remain strictly isolated.
`TRAIN` and `INFER` roles enforce `service_only_roles`, and the Host runs fixed evaluation exclusively on candidates explicitly submitted by the Agent.

Canonical entry-point CPU tests exercise baseline evaluation, two distinct code-and-data training methods, feedback reads, explicit final
selection, and final evaluation protocol execution on the chosen checkpoint. Trained weights and scorers use explicit CPU doubles with no live MiniCPM weights,
official vLLM inference, GPUs, or external API runs; container images, library versions, model digests, and production isolation still require live acceptance.
After freezing source and rebuilding the runtime wheel, full regression passed (1888 items collected, including environment-skipped items),
retaining only the existing tar extraction deprecation warning.

## Batch 3: Public Task Plugin Interfaces and Overall Delivery Goal

Task plugins now inspect candidate selection outcomes exclusively through `Host.evaluation_session()` and the read-only `EvalBroker.selected_attempt_id`
property instead of accessing private Host or Broker attributes. When no candidate has been selected,
`selected_payload_path()` raises an explicit error rather than allowing read helpers to silently fall back to the latest attempt; final selection continues to be recorded solely via
the Agent's `request_final` request. No task-name branches or legacy interface compatibility shims were added.

Added `PLATFORM_DELIVERY_GOAL.md` defining shared platform modules, the five validation tasks, current implementation status, and
final acceptance criteria, explicitly marking the original planning baseline table as a historical snapshot. Filling out remaining standard launch configuration examples follows in subsequent batches.
Across eight affected test modules, 70 tests passed, followed by a clean full local regression pass (1441 items collected, including existing environment-skipped items)
retaining only the existing tar extraction deprecation warning. Rebuilt the Docker-build input wheel offline from clean source, with package contract
checks verified inside the full regression run. No compute resources were requested, no models were invoked, and no live experiments were launched.
