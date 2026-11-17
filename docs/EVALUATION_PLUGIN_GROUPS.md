# Evaluation plugin groups

Every evaluation is a plugin. GPQA, AIME, Harbor, AAR, solver-checker and the
rest are evaluation plugins. Today they ship inside the `rsiplat` distribution,
but they are not part of the platform.

An external evaluation framework (lm-eval-harness, evalscope, lighteval,
inspect_ai, opencompass, ...) is **adapted once**. After that, every task the
framework knows can be selected as an evaluation plugin. One framework gives
one *group* of evaluation plugins. `lm-eval` is the first group.

## 1. How a name resolves

A run selects its evaluation in `task_setup.options.evaluation`. A group can be
selected in two ways:

```json
{"plugin": "lm-eval",          "options": {"tasks": ["<task>", "<task>"], ...}}
{"plugin": "lm-eval:<task>",   "options": {...}}
```

* **Canonical form.** The group is an ordinary entry point in
  `rsiplat.task_evaluations`:
  `lm-eval = "rsiplat.task_evaluations.lm_eval_group:LmEvalTaskGroup [scorer]"`.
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

A static task list in rsiplat would go stale with every framework release, and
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

* `evaluation_capabilities()` returns `evaluators.lm_eval_harness.capabilities()`.
  `default_evaluation_registry` builds the bound backend from that same
  function, so the preflight and the backend cannot drift apart. The values are
  `llm` for modality, and `weights` and `final_model` for candidate kinds.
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
  2. It transfers the frozen candidate and the rsiplat runtime to the lease.
     The plugin computes `runtime_source_sha256` at `prepare`.
  3. It runs the official CLI with `pretrained=<candidate>`.
  4. It returns the receipt and releases the lease.
* **Data the framework reads** (an offline dataset cache) is an `assets` entry
  `{source, sha256}`. A heval lease mounts only its own run directory, so the
  asset is copied into the lease beside the candidate. `{asset:NAME}` in `env`
  names that copy. The digest is checked at `prepare`, before any lease, and
  again after scoring, and it is part of the protocol fingerprint.
  Build the cache with the same data-library version the image runs:
  offline, `datasets` 3.1.0 reads only its own prepared cache
  (`HF_DATASETS_CACHE`), not a hub snapshot.
* `execution: "local"` runs the adapter in the controller's process. It is
  meant for tests and for a host that has the library installed.
* **Endpoint scoring is not built.** It would use lm-eval's
  `local-completions` model against a served candidate
  (`candidate_kind: "endpoint"`). That needs a serving lease beside the
  evaluation lease and a way to hand one lease's address to another. It is left
  for the endpoint-scored frameworks (lighteval, evalscope) to share.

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

## 6. The next framework

A new group subclasses `task_evaluations.framework_group.FrameworkTaskGroup`
and supplies four things:

* `adapter` and `group`;
* `capabilities()`;
* `runtime()`, which maps options to the adapter's `evaluator_runtime`;
* `check_runtime()`.

It also adds a listing snippet and one entry-point line. The task, image, lease,
index, fingerprint and score-only handling are shared.

## 7. Moving evaluation plugins out of the core distribution

This change does not move them. Moving them would take the following.

* **Packages.**
  - Create `rsiplat-evals-*` distributions, for example `-rsibench` (gpqa,
    gpqa_harness), `-posttrain` (aime), `-harbor`, `-aar`, `-ai4ai`, `-solvers`
    (solver_checker, plan_harness, godel) and `-frameworks` (the groups plus
    `evaluators/*`).
  - Each one takes its `score_backends/*` modules. That means splitting about
    36 files by owner, and some are shared (`aime_*`, `rsibench_gpqa_*`).
  - `layer` is a selection shim for the platform's own layering, so it stays in
    the core.
* **Entry points.**
  - Each distribution declares its own `rsiplat.task_evaluations` lines, and
    the names stay the same, so committed configurations keep resolving.
  - `registered_roles`, `test_evaluation_registration` and
    `test_plugin_selection` must read every installed distribution, not only
    `rsiplat`.
  - `library_catalog` entry points change module paths.
* **Snapshots.**
  - A launch archives `git archive HEAD`, and that archive has no distribution
    metadata. This is why harness engines are declared in code.
  - Plugin distributions would need one of two things: a vendored, lock-pinned
    `site-packages` in the snapshot, or the `package:` reference form with code
    carried by task packages.
  - The worker bootstrap (`evaluation_execution._BOOTSTRAP`) copies only
    `src/rsiplat`. It would also have to copy, and digest-pin, the plugin's
    package next to `runtime_source_sha256`.
* **Wheel.**
  - `docker/agent-runner/wheels/rsiplat-0.1.0-py3-none-any.whl` shrinks.
  - Images that score in a worker (GPQA, AIME) then need the plugin wheels
    installed, or transferred the way the runtime is.
