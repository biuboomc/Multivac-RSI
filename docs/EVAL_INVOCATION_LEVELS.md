# Invocation levels for evaluation

`src/multivac_rsi/eval_levels.py`, plus one field on `eval_contract.EvalProfile`.
Tests: `tests/test_eval_levels.py`.

"Can the improvement side ask the evaluator cheaply?" looks like one question
and is three. They move independently, so they are three objects.

| Axis | What it decides | Type |
| --- | --- | --- |
| Openness | which set is visible, at what granularity, which metrics | `Openness` |
| Access volume | what is a *billed* attempt, candidates per call, repeats per task | `AccessVolume` |
| Products / refusals | certified verdict, overlap screen, cross-mode refusal | `EvaluatorProducts` |

An `InvocationLevel` is one named combination of the three plus the receipt root
it writes under. Three are built in: `probe`, `gate`, `sealed`.

## The probe, and why it is not a bigger budget

`stop: {mode: attempts, max_attempts: 15}` is why a population algorithm cannot
run here: OPRO, EvoPrompt, GEPA, ADAS, DarwinX and the rest need hundreds of
candidate evaluations. Raising `max_attempts` is the wrong fix, because it
changes what an official run means.

A probe is a *separate invocation that is not billed*. `billed_attempts()`
counts only billed calls, so 300 probes plus 3 attempts is 3 attempts against a
15-attempt task — that is the test that holds this.

Two constraints are easy to miss and are enforced in `InvocationLevel`'s
constructor, not left to callers:

* **It must not write the official receipt path.** `OFFICIAL_RECEIPT_ROOTS` is
  `heval`, `formal_evaluation`, `final_evaluation` — the run-directory roots
  real receipts live under today. An unbilled level with a receipt root inside
  any of them is refused. Probes write under `probe_evaluation`.
* **It must not use the sealed profile**, or the seal is void.

So a probe binds to the **training** profile. `resolve_probe_profile()`
**refuses** when no profile declares `purpose: train`, because the alternative
— quietly probing the gate set unbilled — is an openness change nobody asked
for. A caller may pass `allow_gate_fallback=True` to make that choice
explicitly, and the resolution then carries `fallback=True` so the probe receipt
records which set was hit. A sealed profile is never returned, fallback or not.

`AccessVolume.max_calls` exists because unbilled is not free: a probe still
costs compute, so a level can cap its calls without those calls becoming
attempts (`call_budget_refusal`).

## Three sets from the profiles that already exist

`task_package.py`'s `eval_profiles` has always been a `tuple[EvalProfile, ...]`
with `primary` just `[0]`, and `multivac_rsi_evals_ai4ai/ai4ai.py` already uses
`eval_profiles[1]` in production as the sealed one (with
`evaluator_fingerprint`, a selection-intent file that may not differ from the
original, `expected_rows=413`, and `audit_final_replays`). The only thing added
here is a field saying what each profile is **for**:

```json
{ "benchmark_key": "gpqa", "purpose": "train", ... }
```

`EvalProfile.purpose` defaults to `""`, and `profile_purpose()` then falls back
to what a position means in the one package that relies on it: `[0]` is the
gate, anything after it is sealed. Nothing becomes a training profile by
accident — a package has to say so. That is also why the probe refuses rather
than falls back: today *no* package declares a training profile, and the honest
statement is "declare one", not a silent default.

### The positional fallback is wrong for one existing package

`examples/task_packages/godel_gpqa_drop` declares
`["eval/gpqa.json", "eval/drop.json"]`: two benchmarks, no seal. The positional
fallback calls `drop` sealed, which it is not. No package declares `purpose`
yet and nothing reads `profile_purpose()` in the run loop, so the mislabel is
latent rather than live — but it means the fallback is a convenience for the
ai4ai shape (`eval/proxy.json` then `eval/formal.json`) and not a general rule.
`sealed_by_position()` returns the profiles that are sealed only because of
their index, which is the list that has to declare `purpose` before any level
is bound to them.

## Already present, not rebuilt

* **avg@k** is `EvalProfile.official_eval.n_attempts` (Harbor's AIME26 baseline
  is 0.358 avg@4). `AccessVolume.effective_repeats(profile)` defers to it and
  only overrides when the level says a number.
* **the per-metric `public` flag** is `eval_config.MetricGoal.public`.
  `Openness.visible_metrics()` intersects with it, so naming a non-public
  metric in `public_metrics` cannot publish it. The flag can only take a metric
  away.

## Per-task scores are a migration, not a switch — and five packages migrated

Per-task feedback means declaring `EvaluationTarget.feedback: per_task`.
`targets_needing_per_task()` produces the list of targets that have not rather
than guessing it, and `granularity_refusal()` stops a per-task level from
serving an aggregate target, which would otherwise hand back a fabricated
breakdown. GEPA and RSIHub's `gepa` are the algorithms that were blocked on it.

`EvalBroker` now performs the mode (`eval_broker.FEEDBACK_MODES`) and the five
solver-checker packages whose scored split holds more than one instance declare
it: `epfl_lut6_synthesis`, `iea37_wind_layout`, `miplib2017_primal`,
`roadef2020_rte_maintenance`, `roadef2026_segment_routing`. The ten `fewshots`
packages do not: each scores one instance with `score: objective`, where the
aggregate already *is* the measurement and `solver_checker.extra_metrics`
already reports `measured_value` / `record_value`.

Three rules hold the mode in place:

* **A row is the instance's own figure, never a relative score.**
  `eval_broker.per_task_rows()` admits `measured_value`, `record_value`,
  `feasible`, `note` and `seconds`, and refuses `score`, `ratio`, `gap`,
  `relative_gap` and their relatives *by name*. A gap of zero reads as a
  ceiling, which is the defect that was closed by making `measured_value` /
  `record_value` reportable for a one-instance split; this is that disclosure at
  every instance, and the refusal is what stops it coming back per instance.
* **A sealed set is not read per instance.** A session with
  `final_protocol=True`, or one bound to a profile whose purpose is `sealed`,
  refuses `per_task` outright — the twin of the rule that such a session
  performs no unbilled level.
* **The billed path is never narrower than an unbilled one.** The gate projects
  what the *target* declares, because the gate level is the one the broker
  performs and `_validated_levels` refuses a second billed level. An unbilled
  level reads its own `openness.granularity`, so it can see less than the gate
  and never more; a probe that declared `aggregate` gets aggregate.

## What the evaluator adds, and what it refuses

* `certify()` — a verdict against a declared threshold, from a level that
  declares it certifies. Certification is the evaluator's job; what is *done*
  about the verdict belongs on the experiment-to-observe connection of the loop.
* `overlap_screen()` — which evaluation items also appear in the declared
  training data. It unlocks no algorithm; it unlocks believing the number. It
  screens *declared* ids, so it depends on training data being a declared
  improvement object (`multivac_rsi.improvement_object`).
* `cross_mode_refusal()` — two scores are comparable when the profile, the
  level and the isolation mode all match. Anything else is two measurements
  wearing one number. This is the precondition for the unrestricted-mode path.

## The three sets are three sessions, not three levels

A broker session is bound to **one** evaluation target: `evaluation_target` is
frozen in `__post_init__`, the backend is negotiated once against it, and every
scoring path sends that one target. `_bind_levels` says so in as many words.
So the gate set and the sealed set are two sessions, and that is what makes the
safety semantics structural rather than checked: an unbilled level cannot reach
the sealed set because its session does not evaluate the sealed set.

`_validated_levels` only accepts an **unbilled** added level, because being
billed in a broker *is* being in its `_history` and only the gate path appends
there. `SEALED_LEVEL` is billed, so it can never be an added level — the sealed
measurement is the billed path of a session of its own.

### `EvalBroker.open_final` and the designated candidate

`open_final(target, receipt_root=...)` opens that session: Host-only, no
unbilled level may be bound to it (`probing a sealed set voids the seal`), and
its receipt root must be one of `OFFICIAL_RECEIPT_ROOTS`. It keeps no separate
state file — its state *is* the receipt tree, which is also what a resumed Host
restores from.

Into it goes a `DesignatedCandidate`, which is the operation that did not exist
before and the reason the run's own final measurement went around the broker:
an ordinary submission resolves `path` under the **Agent's** workspace, and the
candidate a final protocol measures is a frozen artifact in the *producing*
session's Host-private storage. It carries two identities of the same bytes:

* `recorded_sha256` — `payload_digest` as the producing session recorded it
  (`SubmitRecord.payload_sha256`, or a bound reference's digest). The final
  session **recomputes it and refuses a mismatch**. This is what makes "the
  artifact finally evaluated is the one that passed the gate" a mechanism.
  Before it, `configured.finalize` wrote a `candidate_sha256` into the receipt
  context that nothing compared.
* `candidate_sha256` — the identity the configured evaluator fingerprints, so
  `validate_evaluation_receipt` can compare it against the receipt's
  `model_fingerprint`. Usually the same digest; `multivac_rsi_evals_rsibench/gpqa_harness.py`
  uses the ArtifactStore digest instead, which is a different function of the
  same bytes. Defaults to `recorded_sha256`.

Its receipts go to `<receipt root>/<label>`, which is exactly where every run
has put them, so `final_evaluation/*/receipt.json` keeps reading old and new run
directories alike. `configured.finalize` uses it with `final_evaluation`,
`multivac_rsi_evals_ai4ai/ai4ai.py`'s Formal phase with `formal_evaluation`, and the
only module that hands an evaluation backend a receipt directory is now
`eval_broker.py` itself (plus `evaluators/group.py`, which composes components
inside a directory a submission already gave it). A test holds that list.

## Not done here

An unbilled level is still bound only through a task setup's own options, and
`resolve_probe_profile` still refuses a package that declares no training
profile rather than falling back silently. Per-task feedback is performed now,
but it is still declared per task package (above), it is produced only by the
`solver_checker` evaluator, and `UnifiedEvaluationConfig.execution_target()`
refuses to compose it across an evaluation group: a group namespaces its
members' metrics and per-instance rows have no such namespace, so composing
them would report one member's instances as the group's.
