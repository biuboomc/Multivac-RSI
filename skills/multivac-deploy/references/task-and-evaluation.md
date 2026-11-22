# The task: package, evaluation, information boundary

A task is configuration, not code. Two files describe it and one line decides
how hard the job is: which evaluation backend scores an attempt.

## The task package

One directory. `manifest.json` is the entry and names the rest:

```text
my_task/
  manifest.json          required entry; names every other file
  task_spec.json         the task, the roles, the budget, the feedback granularity
  opening_brief.md       what the Agent reads first
  agent_protocol.md      the submission contract (named from the run config)
  targets.json           which target ids this package may be run against
  evaluation.json        the unified evaluation configuration
  monitor_rules.json     what a submission must say, and what it may not leak
  baseline/              the program or data an attempt starts from
  checker/               a scorer, when the task carries its own
```

Load it to check it:

```bash
PYTHONPATH=src python3 -c "from multivac_rsi.task_package import load_task_package; print(load_task_package('examples/task_packages/demo_control').agent.to_dict()['package_id'])"
```

Two things in `task_spec.json` decide more than their size suggests:

- **`roles`** — one entry per role (`agent`, `worker`, `infer`, `env`, `train`,
  `deploy`, `heval`, `judge`): network mode, GPU ceiling, mounts, whether a
  session is allowed, the command denylist. `agent_requestable` is the subset the
  Agent may ask for; evaluation roles are never in it.
- **`extra.budget_ceilings`** — the field names a run configuration may only
  *tighten*. `overrides.budget` is replace-semantics, so without this list a run
  can raise its own ceiling. Declaring them is the package author's job, because
  the power to set a ceiling belongs to the side that cannot raise it. Name a
  field that is not on `BudgetSpec` and the package is refused at load.

Red lines the loader and the broker enforce
([details](../../../docs/TASK_PACKAGE.md), [HEVAL isolation](../../../docs/HEVAL_ISOLATION.md)):
the Agent sees goal and budget summaries, allowed targets, the brief, readable
file names, the score backend's **name** and the projected `TaskSpec`. The full
evaluation profile, the data locations, the reference answers the Host holds,
sealed splits, backend implementations, verifier products, the role policy,
secrets and the Monitor rules stay with the Host.

**Say that in those words, not the obvious ones.** `assert_no_host_leak`
(`src/multivac_rsi/task_package.py`) rejects a package whose agent view or opening
brief contains `gold`, `heldout`, `reward.json`, `profile_path` or
`dataset_path` as a substring, anywhere, case-insensitively — `golden` is the
only exemption. So a brief that explains the information boundary with "scored
against a gold answer you do not hold" is refused at load with
`task package agent view must not contain host-only marker 'gold'`, and the
sentence describing the boundary correctly is the sentence most likely to trip
it. The earlier wording of this very paragraph was one of them.

## The unified evaluation configuration

`evaluation.json`, schema `multivac_rsi.evaluation_config.v1`. The Host reads all of
it; the Agent receives only `agent_projection()`.

```json
{
  "schema_version": "multivac_rsi.evaluation_config.v1",
  "config_id": "my-task",
  "benchmark": "My benchmark",
  "ownership": "agent_owned",
  "baseline": {"required": true, "comparison": "matched_reference_solver", "metric": "mean_gap"},
  "targets": [{
    "id": "main", "modality": "program", "adapter": "solver_checker",
    "suite": "My benchmark", "split": "validation",
    "candidate_kind": "solver_program", "feedback": "aggregate",
    "metrics": [{"id": "mean_gap", "direction": "minimize", "minimum_delta": 0.0}],
    "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 6},
    "resources": {"gpu": 0}
  }]
}
```

The fields are fixed concepts: `modality` (`llm` / `vlm` / `agent` / `program`),
`adapter` (which evaluation backend), `suite` and `split`, `metrics` (direction,
minimum delta, which are `public`), `candidate_kind` (`weights`,
`final_model`, `source_patch`, `code`, `answers`, `solver_program`, …),
`feedback` (what is projected to the Agent), `stop`, `resources`,
`input_contract`, `evaluator_runtime` (Host-only image, dependency lock,
fingerprint) and `baseline`.

With `ownership: "agent_owned"` the loader also requires
`task_spec.extra.iteration_stop`. That is a completeness check on the
configuration; ownership itself is settled later, by the harness, the gate, the
Monitor and the evaluator receipt.

## Choosing an evaluation route

In rough order of how much work it is. Read this before writing a plugin.

### 1. `solver-checker` — a program scored by a checker you have

The route the scaffold generates. The source holds `instances/<id>/`,
`checker/`, `references.json`, optionally `splits.json` and a `SHA256SUMS` the
run configuration pins one digest of. Each evaluation leases a fresh unit per
shard, puts the frozen candidate in, then feeds instances one at a time; a
separate lease runs the checker, so candidate code and checker never share a
unit. The checker prints `{"feasible": …, "objective": …}` and the Host turns
that plus the reference value into one instance's score. Infeasible, timed out,
no output and checker failure all score `infeasible_score`.

What of an instance the candidate may read is `options.checker_only`:
instance-relative globs (`answer.json`, `**/answer.json`) that the Host strips
from the copy it stages for the solver lease and for the Agent's `dev` split,
while the checker keeps the whole directory. Its post-copy re-check
(`a checker-only file survived the solver view of <id>`) is dead code: the same
predicate that dropped the files decides what it flags, and a review measured
99 layout and glob combinations without producing it once. Pattern each file at
every depth (`answer.json` **and** `**/answer.json`; `**/` needs a slash, so
alone it misses the top-level file) and read what step 4b says is still
visible. An instance may hold no symlinks, and `check_task_bundle.py` refuses one that
does: staging is `shutil.copytree(symlinks=False)`, so a directory link
delivers its tree under paths no scan of the source sees, a link to a hidden
file carries its bytes past the glob, a link out of the instance carries a
foreign file's bytes in, and a broken link makes the copy raise. A link to an
ordinary file inside the instance behaves, and is refused as a second readable
path every glob would have to cover. **The platform itself refuses links only
while verifying `checksums`** (`source data must not contain links:`), so a
configuration without `checksums` has nothing of the platform's saying this: on
this path the pre-flight script is the only gate, which is why it refuses every
shape and not only the ones that are provably unsafe.

With the list empty, everything in the instance directory is the candidate's to read —
which for any task with a per-instance answer means the task can be solved by
opening it, with every check passing and every score looking excellent.

**The four score modes**, from `metric.score`. Three of them are
lower-is-better once the Host is done with them, whichever way the problem's own
objective points; `metric.objective` (`minimize` or `maximize`) says which way
that is, and `p` below is `infeasible_score`.

| `score` | One instance's score | Pick it when |
|---|---|---|
| `relative_gap` (the default) | `min(p, (objective - reference) / s)` minimising, `min(p, (reference - objective) / s)` maximising, with `s = max(abs(reference), scale_floor)` and `scale_floor` 1e-9 by default | the objective's units are arbitrary and you want "how far off the best known value, in proportion to it" |
| `primal_gap` | `0` when the two are equal; `min(p, 1.0)` when they have opposite signs; otherwise `min(p, abs(objective - reference) / max(abs(objective), abs(reference)))` | MIP-style gaps, where the two values may straddle zero |
| `ratio` | `min(p, objective / reference)` | the objective is naturally a multiple of the reference. It **refuses a zero reference** |
| `objective` | `min(p, objective)` minimising, `max(p, objective)` maximising; the reference is not consulted | the problem's own number is the answer, as with a published record. **Minimising only, today** — see below |

The exception is the fourth mode with `metric.objective: maximize`. Its
per-instance score is then higher-is-better, but the plugin declares the
metric's direction to the broker as `"minimize"` regardless
(`solver_checker.py`), and the broker picks the winning attempt with `min()`
(`eval_broker.py`) — so the run selects the *worst* candidate it measured. A
configuration cannot fix it; negate the objective in the checker and keep the
task a minimisation. `check_task_bundle.py` refuses the combination rather than
letting it reach a launch.

Two consequences to settle *before* writing the checker. A **zero reference**
makes `relative_gap` meaningless — it divides by `scale_floor`, so every gap
saturates at `p` — and makes `ratio` refuse outright, so an objective that can
legitimately be zero wants `objective` mode or a shifted objective. And a
reference equal to what your reference program already achieves scores 0 on
every instance: nothing is wrong with the configuration, and nothing can be
improved. Per instance it is the same trap and harder to see — an instance whose
reference the baseline already reaches contributes a tie to every attempt, and
the split's mean looks healthy.

Three other `options` keys that the instance count decides:
`shards` (an integer 1 to 64, default 1) is how many leases one evaluation runs
concurrently, each taking every n-th instance; `solver.time_limit_s` and
`checker.timeout_s` are per instance, and an instance that overruns scores
`infeasible_score`. None of them is checked against the budget, so a count
raised tenfold wants `task_spec.json`'s `wall_s` and `lease_count` looked at
again.

Selected by `task_setup.plugin: "configured"` with
`options.evaluation.plugin: "solver-checker"`.
[CPU solver tasks](../../../docs/CPU_SOLVER_TASKS.md) walks the five committed
examples.

### 2. The `command` evaluation adapter — one command, one receipt

Registered in the platform's default registry, so nothing needs installing. The
target's `evaluator_runtime.command` is a template; `{candidate}`,
`{candidate_dir}`, `{target}`, `{receipt}` and `{run_dir}` are substituted, and
the command must contain `{receipt}` or it is refused. The command writes a
uniform `receipt.json` holding metrics, a model fingerprint and optional
metadata, and `project_feedback()` projects it to the Agent under the ACL. A
`fingerprint` or an `image` is required. It proves no third-party library is
installed: the real library still has to be verified inside the pinned
evaluator image.

### 3. An existing plugin

`rsibench-gpqa-weights`, `posttrain-aime-official`, `harbor-weights`,
`ai4ai-dpo-formal`, `aar-sycophancy-native`, `solver-checker`, and the framework
adapters for lm-evaluation-harness and Inspect AI. These live in `plugins/<dist>/`
as distributions of their own -- the platform finds them through entry points
exactly as it would find yours. Status per library, honestly:
[evaluation adapters](../../../docs/EVALUATION_ADAPTERS.md),
[library support](../../../docs/LIBRARY_SUPPORT.md).

### 4. Your own evaluation backend

A minimal, installable example is `examples/plugins/json_accuracy`: it scores a
candidate JSON against a Host-private answer key and returns `accuracy`. It
calls no model and runs no candidate code. `examples/plugins/user_process` goes
further and registers both a compute backend and a source-program evaluator.

```toml
[project.entry-points."multivac_rsi.adapters"]
"evaluation_backend/my-evaluator" = "my_package.evaluation:backend_factory"
```

```json
{"plugins": {"adapters": ["evaluation_backend.my-evaluator"]}}
```

`ThreadedEvaluationBackend` gives you `evaluate` / `status` / `wait` / `cancel`
/ `resume` / `receipt` / `usage`. An evaluator that needs GPU, a container or a
physical environment declares a `runtime_context` parameter in its factory and
uses the Compute, Artifact, Environment and Monitor interfaces the Host injects
-- it never holds scheduler credentials, and every resource it takes is released
in a `finally`.

Three rules whatever you write: the answer key and the scorer are Host-trusted
inputs the Agent must not be able to write; the fingerprint binds plugin source,
inputs and answer bytes together; and `execution_context.candidate_sha256` is
injected by the broker, never set by you.

## Reading a score without fooling yourself

Three numbers are easy to confuse, and confusing them is how a run gets
over-reported:

1. **The feedback (gate) score** is on the split the Agent optimises against.
   It is submitted over and over. In the trajectory it is `aggregate` on an
   `event=="submit"` line -- a bare float, not a mapping.
2. **The held-out score** is on the sealed split, produced once per run, in
   `final_evaluation/selected/receipt.json`. The reference re-measured in the
   same run sits beside it; that is the only fair comparison.
3. **A better gate score is not a better task score.** On
   `epfl-lut6-synthesis` the arm that won the gate lost the held-out split, the
   two rankings exactly reversed. The same frozen reference solver scored
   1.5773059818086757 on validation and 1.9255725086499347 on test.

Report the held-out number, with the reference beside it, and say how many runs
it is.

More: [evaluation phases](../../../docs/EVALUATION_PHASES.md),
[evaluation invocation levels](../../../docs/EVAL_INVOCATION_LEVELS.md),
[multi-target evaluation](../../../docs/MULTI_TARGET_EVALUATION.md).
