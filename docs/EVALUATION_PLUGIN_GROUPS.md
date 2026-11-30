# Evaluation plugin groups

Every evaluation is a plugin. GPQA, AIME, Harbor, AAR, solver-checker and the
rest are evaluation plugins, each in its own distribution under `plugins/`
(`multivac-rsi-evals-rsibench`, `-posttrain`, `-harbor`, `-aar`, `-ai4ai`, `-solvers`,
`-frameworks`). None of them is part of the platform: the `multivac_rsi` distribution
registers no scorer, and finds these exactly as it finds a third party's, through
entry points (section 7).

An external evaluation framework (lm-eval-harness, evalscope, lighteval,
inspect_ai, opencompass, ...) is **adapted once**. After that, every task the
framework knows can be selected as an evaluation plugin. One framework gives
one *group* of evaluation plugins. All 14 adapted frameworks are registered as groups via `FrameworkGroupSpec`.

## 1. How a name resolves

A run selects its evaluation in `task_setup.options.evaluation`. A group can be
selected in two ways:

```json
{"plugin": "lm-eval",          "options": {"tasks": ["<task>", "<task>"], ...}}
{"plugin": "lm-eval:<task>",   "options": {...}}
```

* **Canonical form.** The group is an ordinary entry point in
  `multivac_rsi.task_evaluations`:
  `lm-eval = "multivac_rsi_evals_frameworks.lm_eval_group:LmEvalTaskGroup [scorer]"`.
  The tasks are passed as an option. Roles, `--check-plugins` and
  `plugin_reference` all work unchanged.
* **Shorthand.** `GROUP:MEMBER` is short for the canonical form.
  - `task_evaluation.resolve_task_evaluation` resolves `GROUP` as an installed
    entry.
  - It puts `MEMBER` into the option named by the factory's class attribute
    `member_option` (`"tasks"`). Several members can be given, separated by
    commas.
  - It refuses the shorthand when the entry declares no `member_option`, or when
    the options already set that option.
  - A name containing `=` is a configured `name = module:attr` reference. It is
    never treated as shorthand, so the two grammars never overlap.
* **One resolver.** These callers all resolve the name through
  `resolve_task_evaluation`, so a shorthand that loads also passes the
  pre-launch checks:
  - `load_task_evaluation`;
  - the pre-launch option-signature check (`run_config._check_task_evaluation_options`);
  - `RunConfig.evaluated_session_binding`.

No benchmark name appears in platform or group code. The run configuration
gives the member as a string, and the framework accepts or refuses it.

## 2. Which tasks exist: the framework decides

A static task list in multivac_rsi would go stale with every framework release, and
it would become a second authority beside the library. So the framework itself
is asked, inside its own pinned image:

* **Index (optional).** `lm_eval_group.list_tasks(python)` runs
  `lm_eval.tasks.TaskManager().all_tasks` with the image's interpreter. That
  snippet imports only the library. It returns
  `{"library", "version", "tasks"}`.
  - A run configuration pins the listing as `task_index: {path, sha256}`.
  - `prepare` checks the digest and refuses an unlisted task before any lease.
* **No index.** Task names are only checked for form. The library refuses an
  unknown task inside the lease. The attempt then fails, and the platform does
  not.

Any framework with a registry API can use the same pattern: enumerate inside
the image, then pin the digest. Examples are the evalscope benchmark registry,
the lighteval task registry, inspect_ai `list_tasks` and opencompass configs.

## 3. Capabilities per group

A group declares its capabilities once, for all of its members, through the
hooks `evaluation_preflight` already reads:

* `evaluation_capabilities()` returns `multivac_rsi_evals_frameworks.lm_eval_harness.capabilities()`.
  The distribution's `lm_eval_harness` adapter registration
  (`multivac_rsi.evaluation_adapters`) builds the bound backend from that same
  function, so the preflight and the backend cannot drift apart. The values are
  `llm` for modality, and `weights`, `final_model`, and `endpoint` for candidate kinds.
* Each of the 14 groups also exposes `@classmethod def evaluation_shape()` without
  instantiation so `eval_config.adapter_catalog()` discovers shapes dynamically.
* `evaluation_fields()` returns the fields `prepare` sets: `adapter`,
  `modality`, `candidate_kind`, `backend_api_version`, `execution_mode` and
  `required_capabilities`.

A member cannot widen these. A framework whose tasks have different modalities,
such as lmms-eval (`vlm`) beside lm-eval (`llm`), registers two groups. It does
not keep a per-task table.

## 4. How the candidate reaches the framework

The group builds the target and does not run the library itself.

* `adapter` is the framework's existing adapter, `lm_eval_harness`. The old
  path and the group therefore share one adapter and one receipt contract.
* **Weights** (`execution: "compute"`, the default) use the existing
  `evaluation_execution.ComputeEvaluationAdapter`:
  1. It takes one `heval` lease in the group's digest-pinned `image`.
  2. It transfers the frozen candidate, the multivac_rsi runtime and the plugin's
     own packages (`execution.runtime_packages`) to the lease. The plugin
     computes `runtime_source_sha256` over all of them at `prepare`.
  3. It runs the official CLI with `pretrained=<candidate>`. Every scorer
     process the lease starts inherits the job's runtime on `PYTHONPATH`,
     Triton's same-directory cache manager and a per-lease `TRITON_CACHE_DIR`
     (`evaluation_execution.scorer_environment`): under the lease boundary
     (Landlock ABI 1) Triton's own cache cannot rename across directories, and
     the kernels would fall back to CPU. The configuration's `env` still
     overrides each of them; it no longer has to set them.
  4. It returns the receipt and releases the lease.
* **Data the framework reads** (an offline dataset cache) is an `assets` entry
  `{source, sha256}`. A heval lease mounts only its own run directory, so the
  asset is copied into the lease beside the candidate. `{asset:NAME}` in `env`
  names that copy. The digest is checked at `prepare`, before any lease, and
  again after scoring, and it is part of the protocol fingerprint.
  Build the cache with the same data-library version the image runs:
  offline, `datasets` 3.1.0 reads only its own prepared cache
  (`HF_DATASETS_CACHE`), not a hub snapshot.
* `execution: "local"` runs the adapter in the controller's process and is
  **strictly restricted** to host-side trusted API/endpoint scorers
  (`evalscope`, `lighteval`, `opencompass`, `tau-bench`, `ragas`, `deepeval`,
  plus `lm-eval` and `vlmevalkit` only when `candidate_kind == "endpoint"`).
  Weights/code-executing frameworks (`lm-eval` weights/final_model, `lmms-eval`,
  `vlmevalkit` weights/final_model, `inspect-ai`, `swebench`, `promptfoo`,
  `guidellm`, `genai-perf`) enforce `execution: "compute"` with a digest-pinned
  `image`. `api_key_env` is always refused with `execution: "compute"`.
* **`lm-eval` endpoint scoring (`candidate_kind: "endpoint"`).** Supports
  `local-completions`, `local-chat-completions`, `openai-completions`, and
  `openai-chat-completions` (defaulting `model` to `"local-completions"`),
  accepting a frozen endpoint JSON candidate (`{"model", "base_url"}` or
  `{"endpoint": {"model", "base_url"}}`) or static `model_args` (`candidate=None`).
  `base_url` is validated for `http://`/`https://` without embedded credentials,
  and `api_key_env` injects `OPENAI_API_KEY` into the subprocess environment at
  `score()` time only (never recorded in targets, receipts, or logs, and redacted
  from stderr/exceptions).

**Fix this needed.** Before this change, only the workspace-evaluation setup
gave sessions a Host `EvaluationRuntimeContext`. The configured setup gave its
gate, final and report sessions none, and gave the probe session the plugin's
`TaskContext` instead. So no configured run could use the compute transport.
The configured setup now builds the context once (`_evaluation_runtime_context`)
and passes it to every session it opens.

## 5. Broker and receipt flow

The Broker gains nothing new.

1. `prepare` returns target fields:
   - `suite` is the comma-joined task list;
   - `metrics` come from `options.metrics`, or else from the package;
   - `evaluator_runtime` holds the fingerprint, image and native `lm_eval`
     options.
2. The configured setup merges these into the run intent and runs the
   capability preflight.
3. The Broker opens the async backend through `evaluator_for_target`.
4. Each score yields an `EvaluationReceipt` whose metric keys are the library's
   own, `<task>.<metric>,<filter>`. `validate_evaluation_receipt` requires every
   configured metric id to be present.

The protocol fingerprint is a digest over the image, the interpreter, the tasks,
every native option, the environment, the timeout and the task-index digest.
Changing any of them changes the fingerprint.

**Score-only runs.** `score_only: true` together with `baseline_reference: <name>`
makes the group `agentless`:

* `prepare` declares that reference as the session's baseline. The Broker binds
  only the baseline.
* `run_host` scores the reference through the gate session.
* `final` reports its metrics. `ConfiguredTaskSetup.finalize` now hands an
  agentless plugin's `final` the result directly, because there is no Agent
  selection to fall back from.

This makes a pure evaluation run through the normal launch path:
`launch_example.py`, site binding, `--check-plugins`, leases, receipts and the
journal. No Agent and no driver are involved. See
`examples/run_configs/lm_eval_group_score.json` and the generic
`examples/task_packages/framework_task_group`.

## 6. All 14 framework groups (`FrameworkGroupSpec`)

All 14 adapted frameworks are registered under `multivac_rsi.task_evaluations`
(via `lm_eval_group.py` and `framework_groups.py`):

| Group (`<lib>:<member>`) | Adapter | Modalities | Candidate kinds | Default exec | Member binding |
| --- | --- | --- | --- | --- | --- |
| `lm-eval` | `lm_eval_harness` | `llm` | `final_model`, `weights`, `endpoint` | `compute` (`local` for keyed endpoint) | `suite` |
| `lmms-eval` | `lmms_eval` | `vlm`, `llm` | `final_model`, `weights` | `compute` | `suite` |
| `evalscope` | `evalscope` | `llm`, `vlm` | `endpoint`, `weights`, `final_model`, `code` | `local` | `datasets` |
| `lighteval` | `lighteval` | `llm` | `endpoint`, `weights`, `final_model`, `code` | `local` | `tasks` |
| `opencompass` | `opencompass` | `llm` | `endpoint`, `weights`, `final_model`, `code` | `local` | `dataset_abbr` (single) |
| `inspect-ai` | `inspect_ai` | `llm`, `vlm`, `agent` | `code` | `compute` | `suite` |
| `vlmevalkit` | `vlmevalkit` | `vlm` | `endpoint`, `weights`, `final_model`, `code` | `local` (endpoint) / `compute` | `datasets` |
| `swebench` | `swebench` | `agent` | `code` | `compute` | `dataset` (single) |
| `tau-bench` | `tau_bench` | `agent` | `code`, `final_model`, `endpoint` | `local` | `environment` (single) |
| `ragas` | `ragas` | `llm`, `agent` | `code` | `local` | `metric` (single) |
| `deepeval` | `deepeval` | `llm`, `agent` | `code` | `local` | `metric` (single) |
| `promptfoo` | `promptfoo` | `llm`, `agent` | `code` | `compute` | `suite` |
| `guidellm` | `guidellm` | `llm` | `code` | `compute` | `profile.kind` (single) |
| `genai-perf` | `genai_perf` | `llm` | `code` | `compute` | `endpoint_type` (single) |

A new group subclasses `multivac_rsi_evals_frameworks.framework_group.FrameworkTaskGroup`
and declares a frozen `FrameworkGroupSpec` specifying its `group`, `adapter`,
modalities, candidate kinds, execution isolation (`allow_local_execution` /
`local_candidate_kinds`), `native_key` (with `"runtime"` alias), `member_pattern`
(rejecting `..`, leading `/` or `|`, whitespace, quotes, and shell metacharacters),
`member_binding`, and optional `fingerprint_fn` (auto-computing `protocol_fingerprint`
when omitted and validating fail-closed when supplied).

## 7. Evaluation plugins are distributions

No evaluation is the platform's. The core distribution `multivac_rsi` registers one
entry in `multivac_rsi.task_evaluations`, `layer`, which is the selection role of the
platform's own layering and scores nothing. Everything that scores is a plugin
distribution, and this repository carries them as source:

| Distribution (`plugins/<dist>/`) | Package | Registers |
| --- | --- | --- |
| `multivac-rsi-evals-frameworks` | `multivac_rsi_evals_frameworks` | All 14 framework groups (`lm-eval`, `lmms-eval`, `evalscope`, `lighteval`, `opencompass`, `inspect-ai`, `vlmevalkit`, `swebench`, `tau-bench`, `ragas`, `deepeval`, `promptfoo`, `guidellm`, `genai-perf`); 14 evaluation adapters in `multivac_rsi.evaluation_adapters` |
| `multivac-rsi-evals-rsibench` | `multivac_rsi_evals_rsibench` | `rsibench-gpqa-weights`, `rsibench-gpqa-harness` |
| `multivac-rsi-evals-posttrain` | `multivac_rsi_evals_posttrain` | `posttrain-aime-official` |
| `multivac-rsi-evals-harbor` | `multivac_rsi_evals_harbor` | `harbor-weights`, `harbor-harness` |
| `multivac-rsi-evals-aar` | `multivac_rsi_evals_aar` | `aar-sycophancy-native` |
| `multivac-rsi-evals-ai4ai` | `multivac_rsi_evals_ai4ai` | `ai4ai-dpo-formal` |
| `multivac-rsi-evals-solvers` | `multivac_rsi_evals_solvers` | `solver-checker`, `checked-plan-harness`, `godel-solver` |
| `multivac-rsi-evals-harness-support` | `multivac_rsi_evals_harness_support` | nothing: the DSH harness worker and session evidence that `-rsibench` and `-solvers` both depend on, and `served_weights` -- serving a weights candidate on a lease of the round's own, which the `osworld_harness` and `wildclawbench_openclaw` task packages both import for their weights variants |

Entry-point names did not change, so every committed configuration resolves as
before (`tests/test_evaluation_plugins_out_of_core.py` resolves each one).

* **Discovery is the extension mechanism and nothing else.** The platform reads
  `multivac_rsi.task_evaluations` and `multivac_rsi.evaluation_adapters` from every
  installed distribution. No module under `src/multivac_rsi` imports or names a
  plugin module; a static scan holds that. The core's default evaluation
  registry has two adapters of its own, `command` and `evaluation_group`, which
  are transports, not evaluations; every other adapter comes from an installed
  distribution's `multivac_rsi.evaluation_adapters` entry, loaded only when a target
  selects it.
* **Source trees.** A launch runs a `git archive HEAD` snapshot on `PYTHONPATH`,
  which has no distribution metadata. `multivac_rsi.snapshot_metadata` generates the
  `*.egg-info` of the core and of every `plugins/*/pyproject.toml` from the
  committed files, and `verify_snapshot` recomputes them. When `multivac_rsi` is
  imported from a source tree's `src/`, `multivac_rsi.plugin_trees.activate()` puts
  each `plugins/<dist>/src` on `sys.path` directly after it, so a snapshot's
  plugins are that commit's plugins. `plugins/` is a location, like
  `site-packages`, not a list: nothing names the distributions in it, and a
  distribution a user drops there, or installs with `pip`, is treated the same.
* **Workers.** A worker has no distribution metadata either. A plugin names the
  top-level packages its worker code imports; the compute transport
  (`ComputeEvaluationAdapter`, `execution.runtime_packages`) copies them to
  `runtime/<package>/` beside `runtime/multivac_rsi/`, and `runtime_source_sha256`
  is a digest over all of them, checked on both sides. The worker registers the
  adapter from the `module:attr` the controller resolved, so it never needs an
  entry point. Lease-specific bundles (AIME, GPQA, Godel, AAR, the DSH harness
  worker) ship the plugin's package the same way, `src/<package>/...`, and pin it
  in the plugin's protocol fingerprint.
* **Provenance.** At `prepare_agent` the journal records
  `evaluation_plugin_provenance`: the entry point, distribution, version and a
  digest of the plugin's package.
* **Wheels.** Each distribution builds its own wheel from a clean
  `git archive HEAD` (`pip wheel --no-deps plugins/<dist>`). The agent-runner
  image installs only `multivac_rsi`: the Agent's worker never scores. Images that
  score in a worker (GPQA, AIME, the framework images) need no plugin wheel,
  because the transports above carry the plugin's code to the lease, pinned by
  digest, the same way they carry the platform's.

Rejected on the way:

* A list of plugin distributions in the run configuration or in the core: that
  is the "platform's own plugins" list under another name, and a user's plugin
  would have to edit it.
* A vendored, lock-pinned `site-packages` in each snapshot: it duplicates the
  source the commit already has, and needs a second pin to keep the two equal.
* Keeping the plugins as `multivac_rsi.*` subpackages in separate distributions
  (a namespace package): the core's import scan could no longer tell platform
  from plugin by package name, and a worker copying `multivac_rsi` would copy
  whichever plugins happened to be installed beside it.
