# Configuring Evaluation Backends

The evaluation target in a Task Package determines the evaluator. `Host.from_task_package()` uniformly assembles configuration, the Broker, evaluation backends, and the Monitor; the Agent submits frozen candidates, queries progress, reads feedback, and selects results through the Gate. Both synchronous submission and handle-returning asynchronous submission are supported. For live-library acceptance records, see [Progress Record](PLATFORM_PROGRESS_2026-10-08.md).

## Built-in Backends

`command` executes a configured command and reads a `metrics` JSON receipt. `lm_eval_harness` can invoke the official `python -m lm_eval` directly and parse its native output directory, or execute a custom wrapper command. The runtime environment is responsible for dependencies; the platform does not install packages automatically. The official CLI path validates the split actually used by the native task definition and records both the effective sample count and the task version.

Below is an evaluation target configuration snippet to place inside the `targets` array of an existing evaluation config:

```json
{
  "id": "main",
  "modality": "llm",
  "adapter": "lm_eval_harness",
  "backend_api_version": "multivac_rsi.evaluation_backend.v1",
  "execution_mode": "async",
  "required_capabilities": ["asynchronous"],
  "suite": "arc_easy",
  "split": "test",
  "candidate_kind": "final_model",
  "feedback": "aggregate",
  "metrics": [{"id": "arc_easy.acc,none", "direction": "maximize", "public": true}],
  "evaluator_runtime": {
    "fingerprint": "evaluator-image@sha256:<actual-image-digest>",
    "python": "/evaluation_env/bin/python",
    "model_args": {"device": "cpu", "dtype": "float32"},
    "limit": 2,
    "batch_size": 1,
    "seed": "23,23,23,23",
    "timeout_s": 7200
  }
}
```

This remains a configuration snippet that must be inserted into an existing task package with the actual environment path and fingerprint substituted. The verified environment is lm-eval 0.4.9.2, Transformers 4.57.6, and HF Hub 0.36.2; Transformers 5.2 in the original ROLL environment is incompatible with this version of lm-eval. Evaluating two ARC items demonstrates interface execution only, not five-task reproduction. Task names, splits, prompts, and metrics must be verified against the actual library version and research protocol.

Native CLI configuration has been extended with the following capabilities aligned with the official `v0.4.9.2` interface (verified via local protocol checks in this round without re-running the live library):

- `model_args` is passed as a JSON object; `pretrained` is bound to the submitted candidate and cannot be overridden. Commas, quotes, or braces in the model path do not alter argument semantics. `model=vllm` selects the library's internal vLLM model backend, though this alone does not prove that vLLM/MiniCPM can be loaded.
- `samples` is a `{"task_name": [<item_index>, ...]}` object whose indices must be unique and non-negative; it cannot be set at the same time as `limit`. Receipt validation checks the effective item count for the corresponding task and persists `requested_samples`. Requested indices and item counts are part of execution evidence, not independent certification of raw dataset identity or per-item answers.
- `gen_kwargs` is a JSON object of generation parameters; `device`/`system_instruction` are passed through to the native CLI. `apply_chat_template` accepts either a boolean or a template name; multi-turn few-shot requires enabling a chat template.
- `include_path` binds a trusted custom task directory and requires `include_path_sha256`. The digest uses the platform's `payload_digest(kind="final_model", answers={}, path=directory)`; source files are verified both before and after scoring, and the receipt retains the digest. The directory may contain YAML definitions and associated processing code without introducing task-name branches into the Kernel. Pinning task source files does not imply external datasets are pinned; data provenance remains bound by the task protocol.

The native runtime rejects unknown fields, mistyped parameters, and invalid timeout/seed/sampling combinations. Newly added CLI capabilities are not obtained by automatically upgrading dependencies; the selected version must support those parameters, and version declarations may be bound via `version`/`dependencies` and checked by the same interpreter. A custom `command` remains an explicitly chosen standalone wrapper protocol; native CLI options are not injected into it automatically.

`fingerprint`/`image` declarations serve as protocol identity; when specified on their own, the adapter still runs a local subprocess under the configured interpreter. You can now explicitly select the shared compute execution layer via `evaluator_runtime.execution.transport=compute` to lease an HEVAL environment, stage frozen inputs, and retrieve receipts. For concrete resource requests, source digests, and asset bindings, see [Configured Compute Evaluation](CONFIGURED_COMPUTE_EVALUATION.md). An initial training/inference plugin assembly is available; a standalone three-library small-model smoke test has verified trained weights, vLLM generation, and lm-evaluation-harness HF scoring. Because that smoke test did not run through a single configured Agent session, it still does not constitute acceptance of a shared Agent closed loop or five-task reproduction; see [Framework Image Preparation](FRAMEWORK_IMAGE_PREPARATION.md).

## Lifecycle and Agent Operations

```bash
multivac-rsi eval submit-attempt --kind final_model --path artifacts/model-001 --async \
  --rationale "Agent chosen change" --changed-surface weights
multivac-rsi eval attempt-status <attempt-id>
multivac-rsi eval wait <attempt-id> --timeout 30
multivac-rsi eval last-result
multivac-rsi eval request-final --attempt-id <attempt-id>
```

A `wait` timeout ends only the current observation call, preserving the original handle and the running evaluation without canceling or re-running it. Querying `attempt-status`/`wait` does not substitute for the Agent reading feedback. `--timeout` is the observation timeout; the evaluator runtime's `timeout_s` defaults to 7200, while the overall task time limit is configured separately.

Versioned backends implement `capabilities/evaluate/status/wait/cancel/resume/receipt/usage` and register under the `evaluation_backend` category. The built-in thread bridge supports asynchronous execution, canceling queued jobs, and resuming completed receipts; it does not support interrupting an already started scorer or reattaching to an in-flight scoring job after a Host restart. Startup fails if a task requires unsupported capabilities. Unmeasured GPU and token usage values are returned as `null`.

Registered backends and backends bound directly to the Broker undergo the same capability negotiation. Capability flags must be booleans, and modality/candidate/feedback sets are frozen as `frozenset` instances of non-empty names—neither the string `"false"` nor a single string may stand in for a set. Configuring `execution_mode=async` inherently requires the `asynchronous` capability without adding it separately to `required_capabilities`; an Agent cannot pass `--async` to bypass a negotiated synchronous restriction.

`required_capabilities` is a list of shared lifecycle operations: `asynchronous`, `cancel_pending`, `cancel_running`, `resume_running`, `resume_completed`. Unknown names, duplicates, invalid types, and unsupported API versions in the list are rejected before plugin construction. Binding a synchronous scorer alone cannot satisfy lifecycle declarations; use a registered `EvaluationBackend` or an explicit thread bridge instead. The Broker projects `aggregate`, `per_task`, or `none` feedback (`eval_broker.FEEDBACK_MODES`), rejecting unsupported feedback modes at bind time rather than discovering after scoring that feedback cannot be returned.

`per_task` emits one row per instance reporting only that instance's own measured value and the benchmark record value it is compared against (`measured_value` / `record_value`); relative scores such as `score`, `ratio`, `gap`, and `relative_gap` are rejected by name—a gap reaching zero reads like a ceiling, whereas the problem's native quantity does not. Three constraints hold simultaneously: the target must declare `per_task` for rows to be projected; final/sealed sessions and sealed profiles reject `per_task` outright; and an unbilled level sees rows only when it explicitly declares `openness.granularity: per_task`, ensuring it can never observe more information than the billed path—only less.

`modality` is a user-extensible non-empty name. `llm`, `vlm`, and `agent` are common labels, while custom physics or simulation evaluations may declare other names; support is determined by backend `capabilities`, and the Kernel defines no domain enumeration.

Metrics retain their native dimensions. The first publicly declared metric is the primary metric; all other metrics are returned independently. `minimum_delta` and `direction` govern primary-metric improvement checks. Implicit composite metrics and `bit`/`per_item` feedback from external adapters are not currently supported.

## Shared Boundary Between Configuration and Receipts

The Broker deep-freezes evaluation configuration. Synchronous scorers, asynchronous backends, and plugin factories receive independent JSON copies and cannot mutate authoritative targets by modifying nested objects. Every candidate or reference invocation carries a Host-generated `execution_context` containing `attempt_id`, `candidate_sha256`, `purpose`, and `requester`. Synchronous and asynchronous paths use the exact same candidate identity rather than substituting training model names or run directories for frozen digests.

The public `validate_evaluation_receipt` function checks the `EvaluationReceipt` type, the configured evaluator fingerprint, the frozen candidate digest, all declared metrics, finite numeric values, and JSON content, producing an immutable copy. The Broker re-verifies native third-party backends rather than trusting self-reported completion; recovered incomplete candidates and references pass through the same validation when their receipts are read. Resuming a completed receipt through the thread bridge likewise validates its structure and numeric values, while identity against the Host's active configuration is still verified by the Broker. Malformed receipts never yield selectable candidates; raw exceptions remain on the Host while the Agent receives only a fixed failure classification.

The legacy `restore_completed_code_attempt` helper has been removed; injecting raw scores to reconstruct completed candidates is not permitted. Current recovery uses recorded candidates, evaluation handles, and actual receipts, without introducing migration entry points for legacy formats.

Metrics returned by plugins must map non-empty string keys to finite Python `int`/`float` values—booleans, numeric strings, and `NaN` are rejected. `metadata` must be a JSON object. Every metric declared in configuration must be present, including private metrics; the Broker subsequently filters feedback according to visibility rules. Standalone backend calls without declared identity can validate only known fields and cannot serve as fixed-protocol acceptance evidence.

The command adapter can wrap a native library's metrics output into a platform receipt: omitted identity fields are bound by the trusted adapter to the configured fingerprint and the current `execution_context`. If native output explicitly supplies identity fields, empty values, wrong types, or mismatched values are never overwritten with defaults. A failed invocation clears the adapter's current receipt rather than returning the previous successful receipt. A fingerprint is an identity consistency check; operators must still verify the actual library version and environment corresponding to it rather than treating an arbitrary string as proof that dependencies are pinned.

## Custom Evaluation Plugins

### Failure Classification

Asynchronous status reports may supply `EvaluationStatus.failure=EvaluationFailure(kind, retryable)`. `kind` supports only `infrastructure`, `candidate`, `evaluator`, `provider`, and `unknown`; `retryable` must be a boolean. When no classification is declared, the Broker returns `unknown`/`false`. Classifications carry no free-form text; raw error messages remain on the control side.

Synchronous library adapters declare failure semantics explicitly via a shared exception that the thread bridge persists onto the original handle:

```python
from multivac_rsi.evaluation_backend import EvaluationExecutionError

raise EvaluationExecutionError(
    private_diagnostic,
    kind="infrastructure",
    retryable=False,
)
```

Do not guess that every `ValueError` or non-zero exit code is a candidate failure; label a specific kind only when the adapter understands the task semantics. Receipt validation failures in the Broker are classified as `evaluator`. The Agent's `attempt-status`/`wait` responses expose only a generic error plus the two allowlisted fields on `failure`. `retryable` is a diagnostic declaration: the platform will not automatically re-run scoring, switch drivers, or synthesize research plans because of it, nor may provider refusals be used for automatic bypass or retry. The built-in thread bridge still does not support resuming failed or in-flight handles, and adding failure classifications does not alter those capabilities.

### Per-Item Outcome Classes

An evaluation score is an average across items (instances, tasks, or sessions). Some items are not actual measurements: a session that times out or submits no answer receives a task penalty (such as `14.0` or `120` in AISLE), while a truncated Agent run receives `0`. Once averaged in, penalties look indistinguishable from measured values—for example, `7.20` in the pKa smoke test came from two `14.0` penalties averaged with two genuine errors of `0.044` and `0.756`.

Plugins can report what happened item by item by placing the record from `multivac_rsi.outcome_classes.summarize(classes, scores, metric=...)` into `metadata["outcomes"]` on the receipt. There are exactly five classes:

| Class | Meaning |
|---|---|
| `scored` | The evaluator measured the submitted answer for this item; the score is a real measurement |
| `rejected` | An answer was submitted, but the checker rejected it under task rules (malformed, out of bounds, unsafe); no measured value |
| `no_submission` | Finished normally without submitting an answer |
| `timeout` | Exceeded the time limit |
| `error` | Failed for any other reason: crash, non-zero exit, checker failure, or container fault |

The summary record stores per-class counts, per-item classes, and the mean of the primary metric computed exclusively over `scored` items (`scored_mean`). Classes are determined by the plugin; the platform never guesses. This record is **strictly an annotation**: receipt metrics, primary metrics, gate checks, promotion decisions, and relative gaps are computed exactly as before without reading it, and Agent feedback projections omit it. Each receipt in `control/result.json` as well as receipt rows in `python -m multivac_rsi.runs` and the web console display it; evaluations without an outcome record show `unclassified`, and inconsistent records show `malformed`. Multi-run comparisons (terminal `C` and web compare) list per-run counts beneath the curves—totals across held-out receipts and totals across all receipts, each noting how many receipts lacked classification records; counts are summed rather than averaged across receipts. Each distinct measurement is counted once: final labels that reuse another label's receipt (`same_candidate.json`) are excluded, and byte-identical reference receipt copies written by adapters (`heval/baseline_receipt.json` in Harbor, GPQA, and OSWorld) are deduplicated by receipt content digest, keeping the final-evaluation copy.

Evaluations currently reporting outcome classes:

| Evaluation | Item unit | Classification rule |
|---|---|---|
| `solver_checker`, `checked_plan_harness` (AISLE, etc.) | Instance / session | Session timeout -> `timeout`, failure -> `error`, missing plan block -> `no_submission`; when a plan is present, classified by the checker |
| WildClaw inner and outer adapters | Task | Runner scored -> `scored`; otherwise `agent_timed_out` -> `timeout`, all else -> `error` |
| OSWorld inner and outer adapters | Task (indexed as `task-001` in receipts without task names; task names live in the sidecar per-task record) | Loop scored -> `scored` (including runs where a mid-flight model request failed after the checker measured); otherwise `timed_out` -> `timeout`, all else -> `error` |
| Harbor (AIME26, etc., both weights and harness modes) | Trial (read from each Harbor trial's `result.json`) | No exception with a reward -> `scored`; `AgentTimeoutError` -> `timeout` (still counted as `0` in accuracy); any other exception -> `error`. Omitted if trial records do not match `n_total` |
| RSIBench GPQA (weights and harness) | Question | Harness session timeout -> `timeout`, failure -> `error`; valid A-D letter -> `scored`; missing `FINAL:` letter -> `no_submission` |

AAR remains `unclassified`: the upstream native composite runner returns only per-benchmark means, confidence intervals, and effective sample counts without explaining why individual samples were excluded by its validity-rate or decontamination rules, so per-sample classes would be guesswork. Classifying AAR requires updating the upstream runner (which is one of the pinned source files in the evaluator fingerprint) to emit per-sample results.

**`checked_plan_harness` invalidates the entire batch only when zero sessions reach the model.** Reaching the model means a session either finished with `ok` or recorded model responses in its native trajectory (`tokens.model_calls` > 0; trajectory events alone do not count because sessions whose requests were all rejected also write events). When not a single session reaches the model, the run is testing the environment rather than the harness and remains an `infrastructure` failure (`retryable: true`: baselines automatically retry up to twice, practice and reference evaluations can be resubmitted by the Agent, and sealed final evaluation directories are never re-run). When sessions reach the model but all time out, a receipt is emitted normally: each instance receives the checker's infeasibility penalty with class `timeout`, matching both the partial-timeout calculation for timed-out instances and upstream AISLE's rule of scoring missing submissions as 0 rather than invalidating the batch. Prior to `2026-11-19`, the invalidation condition was "no session finished with `ok`", which caused the final evaluation of `aisle-pka-smoke-20261118g` to be invalidated in full even though its two sessions had made 47 and 59 model calls respectively. `plan_harness.json` additionally records `sessions_reached_model`.

**`checked_plan_harness` supports parallel evaluations.** The `max_parallel_evaluations` option (default `1`, meaning each evaluation finishes before the next starts, preserving prior behavior) mirrors Harbor's identically named option: up to N submitted evaluations run concurrently while additional submissions queue in FIFO order. Each evaluation uses its own run directory, its own Driver proxy scope, and its own env lease (`session.cpu`, `session.mem_gb`, 0 GPUs), so N concurrent evaluations hold N env leases and run up to N * `session.concurrency` sessions simultaneously. The post-session checker step (which merely copies and validates plans in a few seconds) still runs one evaluation at a time on the evaluation Host. Parallelism does not enter evaluation identity: fingerprints, protocols, and every score remain identical regardless of its value. The plugin declares one evaluation's env lease (0 GPUs) via `required_gpu_leases()`, and startup admission multiplies that by `max_parallel_evaluations` alongside resident leases when checking `max_concurrent_leases` (see [Configured Run Entry](CONFIGURED_RUN_ENTRY.md)).

**Evaluator fingerprints changed accordingly.** Because each evaluator's fingerprint hashes its own source files with SHA256, adding outcome classification records (or session durations) changes the fingerprint even though the scoring algorithm itself is unchanged. `v02/p2-classes-more` updated 7 fingerprints: OSWorld inner `osworld-harness` and outer harness, both Harbor weights and harness (`harbor_evaluation.py`, `harbor_weights.py`), `rsibench-gpqa` and `rsibench-gpqa-harness`, and `checked-plan-harness` (`plan_harness_backend.py`); earlier, `v02/p2-outcome-classes` updated `solver-checker`, `checked-plan-harness`, and both inner and outer WildClaw adapters; `v02/plan-harness-all-timeout` updated `checked-plan-harness` again (for the batch-invalidation condition above), and `v02/plan-harness-parallel` updated it once more (adding the parallelism option across its two source files without changing the scoring algorithm). Within a single run, reference and candidate evaluations share the same code snapshot and are unaffected; however, baseline receipts written before these changes will be rejected as a protocol mismatch by candidates evaluated afterward, requiring the reference to be re-evaluated.

### Additional Facts Alongside Receipts

All of the following are purely additive fields unread by scoring, gate checks, promotion, or Agent feedback:

- `session_seconds` on `checked_plan_harness` receipts: the wall-clock duration in seconds of each evaluated session (`elapsed_s` from the worker row, including timed-out sessions). `per_task.seconds` is unchanged—it measures how long the checker takes to execute the packaged plan program, which simply echoes the plan and therefore always reads `0.0`; because `per_task` enters the Agent's per-item feedback, it was left untouched.
- `held_out.split_reuse` in `control/result.json`: indicates whether a held-out receipt's split was also used during practice (practice splits = splits from all receipts prior to final evaluation plus the evaluation split configured in run intent). When `same_as_practice` is `true` (as with AIME26's `full_30_2026`), the held-out score is effectively a practice score; the `held_out` key name is retained for backward compatibility. Both consoles display a banner stating this at the top of the measured view.
- Trajectory journal (`monitor_trajectory.jsonl`) line fields are still truncated to 240 characters; when the Agent's per-turn reasoning (`declared`, `rationale`) is longer, the full text (up to 16000 characters per entry and 4 MiB total per file, deduplicated within the same process) is written to the sidecar `monitor_trajectory_texts.jsonl`, and the row's `full_text` field records the filename, SHA256 digest, and character count; if limits are exceeded or writing fails, the entry explicitly notes that full text was not saved, and writing the trajectory row itself never fails as a result. Those two fields are redacted against actual secret values held by the controller (module `multivac_rsi.failure_text`, sharing the failure-text redaction rule) rather than truncating on prefixes like `sk-`—the legacy prefix rule truncated benign strings such as `task-07` and `risk-averse` mid-sentence. All other fields retain the prefix-based redaction rule.

### Agent-Requested Reference Model Evaluation

Tasks requiring a matched-protocol baseline may declare `baseline: {"required": true, "reference_id": "public-base", "comparison": "matched_base_model", "metric": "accuracy"}`. Baseline configuration flows from the Task Package into `RunIntent`; during initialization, the Host calls `broker.bind_reference("public-base", pristine_model_path)` to freeze the reference artifact without running scoring. This API currently targets a single primary target's reference artifact and must not be cited as full multi-target baseline assembly.

The Agent triggers asynchronous baseline scoring via `multivac-rsi eval submit-reference public-base` and subsequently reads public aggregate metrics through the same `eval wait`/`attempt-status` commands. The request accepts only the configured reference ID and an optional `--retry-failed` flag—never Host paths, candidates, or protocol overrides. Duplicate requests return the existing handle; a new handle is minted only when the Agent explicitly requests a retry after a definitive failure or cancellation. Post-training candidate submissions that depend on the baseline are rejected until baseline scoring completes. Reference evaluations consume compute and wall time, but they do not count against post-training candidate attempt budgets and cannot be selected as the final training artifact.

The backend receives a Host-constructed `execution_context` with `purpose=reference`, the reference ID, the frozen digest, and the trusted requester; the plugin is responsible for matched-protocol baseline scoring and metric comparison. The GPQA plugin persists the complete baseline receipt and verifies protocol and reference digest consistency on subsequent comparisons. Completed references can resume their original handles; the thread bridge explicitly rejects resuming in-flight references rather than silently re-running them. Component tests for this capability cover weight freezing, failure retry, observation timeouts, and five post-training evaluation counts, which do not substitute for reproduction evidence on real models and real GPUs.

Legacy synchronous plugins use the `evaluation` category, where the factory receives a Host-only `target` and returns `prepare/score/receipt/project_feedback`. Native asynchronous plugins use the `evaluation_backend` category, implementing the lifecycle methods above and returning `EvaluationCapabilities`. Configuring `backend_api_version`, asynchronous mode, or `required_capabilities` selects the lifecycle path.

```python
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.eval_broker import EvalBroker

registry = AdapterRegistry()
registry.register("evaluation", "my-evaluator", my_evaluator_factory)
# Set adapter to "my-evaluator" in the configuration.
broker = EvalBroker.open_from_package(
    package, workroot=agent_workspace, run_dir=host_evaluation_dir,
    adapter_registry=registry,
)
```

`my_evaluator_factory`, `package`, and the directory paths are supplied by the caller's Host entry point. Callers may also invoke `registry.load_entry_points()` explicitly to load installed plugins; task manifests never trigger arbitrary module imports.

Once an external backend is selected, the Broker does not initialize the legacy native scorer. The CLI `--kind` is governed by configuration, and the Host validates candidate kinds. External backends score and select candidates through the Gate's `submit`/`last-result`/`request-final` workflow; the Host handles execution while the Agent originates research changes.

Every attempt uses an isolated output directory. Duplicate IDs, missing configured metrics, or non-finite metric values fail validation; stale receipts cannot be reused to mask evaluation failures on new candidates. Backend feedback continues to be filtered a second time by the Broker according to configuration.

## Reference Entry Point for Autonomous Agent Processes

```python
from multivac_rsi.host import Host
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.agent_process import AgentProcessSpec, run_agent_process

host = Host.from_task_package("/task_package", LocalProcessBackend("/run/units"), "/run/session")
try:
    # JSON config must include harness and driver; specify only the api_key_env name.
    report = run_agent_process(host, AgentProcessSpec.from_mapping(agent_config))
finally:
    host.close()
```

The task must declare `ownership=agent_owned`. The Host launches a standalone runner process once: the initial objective comes from the task brief, and subsequent research prompts come from the Agent's `agent_next.json`. The driver `kind` may be `openai_compatible` or `local_serve`, with `base_url`/`model` independent of the target model; omitting `harness` raises an error.

This reference transport permits only `dev-open`, sharing the filesystem with the Host and providing no isolation. Remote container deployments continue to launch the same runner on `agent_cpu`; this reference process does not imply that remote config assembly, full cumulative budgets, or cross-restart recovery have been accepted. DSH permission modes are configured via its native `DSH_PERMISSION_MODE`; successful tool execution under `dev-open` must not be treated as sandbox support.

The Agent's `lease wait/entry/connect` commands return Gate connection descriptors (lease ID and `protocol=gate`), while actual SSH addresses, ports, and usernames remain held by the Host and compute adapter. `describe` retains resource and capability fields without exposing backend names or free-text notes. For the `rjob` adapter, Agent logs return only worker output while Host logs may still contain scheduler diagnostics; other plugins can implement `agent_logs` to separate these two streams. Interface projection alone does not prove administrative isolation for arbitrary shells; full runtime privilege boundaries require dedicated acceptance testing.

By default, the `rjob` adapter disables automatic Pod service-account token mounting through the control plane's installed SDK, and SSH explicitly disables agent forwarding. Because live H-cluster workers still mount private BrainPP authentication directories, ordinary `exec`/`connect` sessions and file transfers apply inherited Landlock restrictions that block private credential reads and system writes while clearing Linux capabilities. Dual-image tests cover both direct paths and `/proc` root aliases; this does not constitute full network isolation or an adversarial sandbox.

In a Task Package, `extra.compute_backend_options.rjob` can configure control-plane Python, `process_boundary_policy`, `automount_service_account_token`, and `workspace_mode` (integer POSIX permission bits, defaulting to `493` / `0755`). Only newly created adapter workspaces apply `workspace_mode` and override `umask`; binding an existing directory preserves its permissions and rejects symlinks. GPQA uses `511` / `0777` to accommodate container UID mapping on shared storage, requiring operators to configure parent-directory and storage ACLs; that mode itself does not isolate against other cluster users. Enabling token automount is an explicit legacy/dev opt-in offering no credential-isolation guarantee. Platform source code is written into `/opt` only after digest verification through a Host-only installation interface uncallable by the Agent.

`proc_runtime_writes` defaults to `false` and is explicitly enabled for GPQA to support NVIDIA driver thread naming. It permits writes to existing `/proc` files without granting create/delete or additional read permissions; `/proc/sys`, `/proc/sysrq-trigger`, `/proc/irq`, `/proc/fs`, and `/proc/bus` must already be mounted read-only or startup is rejected. Because the permitted scope covers process runtime interfaces, it must not be described as restricting writes solely to thread `comm` or providing full process isolation. Optimizer runs and subprocess CUDA execution have been verified on H200 GPUs with `capabilities=0` and `NoNewPrivs=1`, while write-opens against private credentials and system files remained blocked.

`transfer_temp_root` selects a high-capacity Host staging disk for large artifacts; when unset, the system temporary directory is used, and when set, archive uploads and downloads create and reclaim dedicated temporary subdirectories beneath that root. GPQA's `extra.evaluation_runtime_options` configures `serve_timeout_s=7200` and `triton_cache_manager=same_directory`: the latter uses an optional environment compatibility module to avoid cross-directory `rename` limitations on ABI1 while preserving same-directory atomic publishing, and is included in the evaluator fingerprint. Service health checks poll until the deadline while failing early if the process exits; failed startup logs are retained on the Host before releasing the worker, whereas the Agent sees only the fixed evaluation failure projection.

## Requesting Platform Resources from Evaluation Plugins

Plugins requiring compute resources may declare an explicit keyword-only `runtime_context` parameter on their factory:

```python
def backend_factory(target, *, runtime_context):
    return MyEvaluationBackend(target, runtime_context)
```

`Host.from_task_package` injects an `EvaluationRuntimeContext`: `compute` is a Host-authenticated `ComputeAdapter`, `artifacts` is the artifact adapter, `journal` is the shared Monitor trajectory journal, and `run_dir` is the run directory. An optional `environment` field wraps any `EnvironmentAdapter` supplied by the caller via `evaluation_environment`; lifecycle management of pre-created environments belongs to the caller or plugin, and the CLI does not yet assemble that optional environment declaratively.

Scoring backends call `context.compute.lease/wait/exec/put/get/release/usage` to build resource requests from target configuration and release leases once fixed-protocol execution completes or fails. They do not need to import `rjob` or Slurm clients directly or hold raw scheduler credentials. Callers constructing `EvalBroker` directly may likewise pass `runtime_context` explicitly; startup fails if a factory requires `runtime_context` and none is provided.

Arguments and paths passed to `exec` belong to the leased worker environment—such as `python` inside the container image or an explicit container interpreter path; never assume the Host's `sys.executable` path exists on a worker.

This mechanism is dependency injection for trusted Host plugins, not an isolation boundary against malicious plugins. The context is never serialized into target JSON, Agent projections, or receipts; legacy factories declaring only `**kwargs` do not receive it. Plugin integration contracts and actual cancellation/resumption capabilities must still be verified independently.

Component checks have exercised leasing HEVAL workers via `LocalProcessBackend`, running scoring commands, persisting artifacts, recording Monitor events, and releasing leases while reading usage; this demonstrates plugin-to-compute plumbing without model calls and does not replace live validation with open-source libraries or benchmark reproductions.

## Lifecycle Observation and Plugin Conformance Testing

Every `EvaluationHandle` returned by a backend must bind the declared backend name and the attempt's dedicated output directory; `EvaluationStatus` objects returned by `status`/`wait`/`cancel` must carry that exact handle. `resume` may only reattach to an existing handle and must never launch a new scoring run. Terminal states cannot regress or transition into a different terminal state. An observation timeout in `wait` is not a scoring failure: callers retain the original handle and continue querying the same job rather than resubmitting on timeout. Each component of a composite evaluation obeys this same contract. Invalid observation calls raise `EvaluationObservationError` without marking pending jobs as completed. Cancellation calls must additionally honor the backend's declared queued/running cancellation capabilities.

Usage fields `wall_s`/`gpu_s`/`tokens` must be non-negative measured numbers or `null`, with `tokens` constrained to integers. Unmeasured usage must never be zero-filled. Receipts continue to be validated against frozen candidate digests, pinned protocol fingerprints, and configured metrics.

`tests/conformance/test_evaluation_backend_conformance.py` provides a reusable `EvaluationBackendConformance` test mixin. Plugin test classes subclass it and supply two pytest fixtures: `evaluation_backend_factory` to construct an isolated backend instance (test teardown must close it), and `evaluation_case` providing the following fields:

- `candidate`/`failure_candidate`/`target`: succeeding input, failing input, and target configuration.
- `fingerprint(candidate)`: candidate identity digest, agnostic to candidate file format.
- `release(handle)`: idempotently unblocks execution, including handles that have not yet started or were already canceled.
- `wait_started(handle)`/`started_count(handle)`: waits for actual execution start and counts actual execution starts.
- `unmeasured_usage`/`timeout_s`/`observation_timeout_s`: expected unmeasured usage keys and test timeout bounds.

Fixtures should cap execution concurrency to a single slot so a second request enters `queued`, using a controlled execution gate to verify that observation timeouts, cancellations, and resumptions never trigger duplicate scoring. The bundled reference fixture runs real CPU subprocesses without model calls. These conformance checks verify interface contracts; they do not replace compatibility testing across chosen libraries, container images, models, and benchmarks, nor do they prove cross-process recovery support.
