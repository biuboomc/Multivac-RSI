# Which shipped evaluation fits, and exactly what the Harbor one is missing

The brief asked to reuse `src/rsiplat/task_evaluations/harbor.py` and
`src/rsiplat/score_backends/harbor_evaluation.py` if they fit, and to report precisely what is missing
if they do not, rather than editing them. They do not fit. Nothing under `src/rsiplat/` was changed.

## The Harbor evaluation cannot score this task

`HarborWeightsEvaluation` is a Harbor benchmark run **against served candidate weights**. Four things
block this task, each of them a hard check in the code rather than a matter of taste:

1. **The metric vocabulary is closed and has no place for a colour difference.**
   `score_backends/harbor_evaluation.py` line 21: `METRICS = frozenset({"accuracy", "accuracy_gain",
   "errored_trial_rate"})`, and `register_harbor_evaluation`'s adapter raises `"unsupported Harbor
   metric"` for any target metric outside it. A target declaring `best_delta_e_2000` is refused.
2. **The only candidate kind is weights.** The backend is built with
   `EvaluationCapabilities(name=NAME, modalities=frozenset({"llm"}),
   candidate_kinds=frozenset({"weights"}))`. A program, a plan or an agent harness is not
   representable. There is no `candidate_kind` option on the plugin either; `candidate_source` chooses
   only between `"training_service"` and `"agent"`, and both deliver a weights artefact.
3. **The direction is baked in as maximize.** `HarborEvaluationAdapter.score` computes
   `metrics["accuracy"] = float(scores["harbor_score"])` and
   `metrics["accuracy_gain"] = metrics["accuracy"] - baseline_score`, and `prepare` appends
   `{"id": "accuracy_gain", "direction": "maximize"}` when the configuration has not. There is no
   path by which a minimized primary metric reaches the Broker through this backend. For a CIEDE2000
   task that is not a cosmetic problem: a gain defined as `candidate - baseline` has the wrong sign.
4. **It requires the GPU training route.** `prepare` raises `"Harbor weights training requires the
   configured service-only TRAIN route"` unless `train` is in `task_spec.extra.service_only_roles`,
   and `bind`'s authorizer calls `host.training_action().authorize_artifact(..., require_gpu=True)`.
   `color_001` has no model to train. The task is 2 CPUs and 2 GB by upstream's own `task.toml`.

So the shipped Harbor path answers "is this checkpoint a better terminus-2 agent on this benchmark".
`color_001` asks "is this experiment-design method better", with a minimized continuous objective and
no weights anywhere. Different question, different contract.

**What a Harbor-driven AISLE evaluation would need, if one is wanted later.** Not an edit to
`harbor_weights`; a sibling plugin. Concretely: a candidate kind for an agent harness or a program
rather than weights (`wildclawbench_openclaw` already shows a package shipping its own evaluation
adapter, so this needs no change under `src/rsiplat/` either); a metric declaration read from the
configuration instead of a frozen allow-list, with the direction taken from it; Harbor's
`docker-compose` sibling-service support, since `color_001`'s simulator is a second container reached
by the name `simulator` under an egress sidecar, which is the mechanism that makes the budget binding
upstream; and the `--allow-agent-host` handling for our gateway, because the agent phase's
`allowed_hosts = ["simulator"]` otherwise blocks the model endpoint. That is a real piece of work and
it is the right way to run AISLE faithfully. It is out of scope here and nothing in this package
pretends to be it.

## What does fit: `solver_checker`

`SolverCheckerEvaluation` gives exactly the three things this task needs and Harbor's does not:

- `metric.objective` is `"minimize"` or `"maximize"`, declared in the configuration, validated in
  `__init__`, and reported with the direction attached. `prepare` then normalises the exposed metric
  to `{"direction": "minimize"}` because "Every score mode is oriented so that lower is better",
  which already matches a colour difference.
- `candidate_kind` defaults to `"solver_program"`: an editable directory with a `run.sh`.
- `splits` names dev / validation / test roles, freezes every split into Host-private storage, and
  pins each instance by digest.

`metric.score` is set to `"objective"`, so the score is the absolute CIEDE2000 and nothing is
normalised against a record. `freeze` then deliberately stages no `dev/references.json` -- "An
objective score measures against nothing, so the Agent is handed no reference values: a record we
copied once would be a claim about the state of the art that we would have to keep true." For this
task that is right: 0.236 is upstream's best observed value on this target, not a known optimum, and
committing it as a record would be exactly such a claim.

`require_offline` stays at its default `True`, so the evaluator backend must offer protected offline
execution, which is what keeps the solver from fetching the published answer during scoring.

## The cost: the loop opens

This is the real deviation and it is not small.

Upstream `color_001` is a **sequential decision problem**. The agent proposes one recipe, reads its
Lab and its colour difference, and uses that to choose the next. The whole scientific content is in
that loop, which is why upstream weights convergence efficiency at 20% and why its report measures
"the fraction of new plates improving that target's best ΔE" as the thing that separates methods
(83% for deepseek, 61% for kimi-k3, 34% for hy4, 19% for no-prior Bayesian optimisation).

`solver_checker` invokes the solver **once per instance**: `solver.argv` is a single command line with
`{instance}`, `{output}` and `{time_limit_s}`, and the checker is invoked once afterwards with
`{instance}` and `{output}`. There is no re-invocation with feedback and no channel from checker back
to solver. So within one evaluation the solver gets no observation at all.

Could the loop be kept anyway? Each option was worked through and each fails:

- **Put the simulator in the instance directory and let the solver query it.** The solver owns its
  lease; `freeze`'s own comment says the staged copy is "writable" and that processes are killed when
  the solver exits, so any budget-charging service the solver starts is a service the solver can read
  around. It would read `model_trees.json` directly and brute-force the 1 373 701 recipes of the
  simplex offline. The budget would be decorative.
- **Pass `{checker}` to the solver.** `_PLACEHOLDERS` admits it, but the checker directory is where
  the simulator would have to live, so this is the previous option with extra steps.
- **Reach a simulator service over the network.** `require_offline=True` is the default and the
  protection that makes the scoring lease trustworthy; a host-side budgeted colour service is a new
  platform service, which is a change under `src/rsiplat/` and therefore not mine to make.
- **Ship a package-local evaluation adapter, as `wildclawbench_openclaw` does.** This is the one route
  that could restore the closed loop without touching `src/rsiplat/`, and it is the honest
  recommendation for a follow-up. It was not taken here because a new evaluation backend is only worth
  what its validation is worth, and this work may not launch a run.

So the loop closes one level up: the Agent submits a solver, the gate returns that solver's
best-of-twelve, and the Agent revises. Twelve experiments per trial, several trials per run. What
survives is the design-of-experiments content -- where to place twelve points on a simplex given a
prior you cannot check. What is lost is the within-trial adaptivity, which is most of what AISLE is
for. The package name, `task_spec.extra.protocol_deviation`, the README table and the opening brief
all say "open loop" in those words so that no result from this task is ever read as an AISLE
`color_001` result.

## Why the budget is nonetheless stronger here than upstream

One thing this packaging genuinely improves. Upstream enforces twelve experiments with a service that
counts proposals, and keeps the agent off the weights with a network allowlist -- its own `task.toml`
comment explains that open egress "would let an agent rebuild it or look the answer up". Here the
simulator is never in the solver's lease and never staged to the Agent, so twelve is a structural
property of the evaluation rather than a rule enforced by isolation. A solver cannot spend a
thirteenth experiment because it has nothing to spend it on.

That does not fix the other half of upstream's worry. The answer is public: see `05_UNVERIFIED.md`.

## Checker dependencies, and why the model is converted

Upstream's simulator needs `joblib`, `scikit-learn`, `lightgbm`, `numpy` and `colour-science` at the
five pinned versions in `environment/requirements.txt`, and `joblib.load` on the bundle unpickles
upstream code. Neither belongs in a scoring lease: the evaluator image would acquire five pinned
scientific dependencies whose presence nobody has measured, and the checker would execute a pickle
from a third-party repository every time it scored an attempt.

`prepare_source.py` therefore converts once, at source-preparation time, on a machine where that is
acceptable: it loads the bundle, calls `Booster.dump_model()` on each of the three regressors, and
writes plain JSON. `checker/score.py` walks those trees with the standard library -- a regression
booster's prediction is the sum of its trees' leaf values, and a dump's leaf values already carry the
shrinkage -- and computes CIEDE2000 with a formula adapted from upstream's own stdlib verifier. The
evaluator image then needs nothing but `python3`, which is why the run configuration can use
`{site:agent_runner_image}` and no new solver image had to be built.

The conversion is checked rather than assumed. `prepare_source.py` reproduces every recipe-to-Lab
observation upstream publishes (about a hundred distinct ones) to 1e-9 and every published colour
difference to 1e-6 before it writes anything, and aborts naming the error if one fails. The
colour-difference half of that check is already done and recorded: maximum disagreement 1.42e-14 over
118 pairs (`01_UPSTREAM_RESEARCH.md` section 7). The tree-walk half has not been run, because running
it needs the bundle loaded, and that was out of bounds for this work; see `05_UNVERIFIED.md`.
