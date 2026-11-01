# Invocation levels for evaluation

`src/rsiplat/eval_levels.py`, plus one field on `eval_contract.EvalProfile`.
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
with `primary` just `[0]`, and `task_evaluations/ai4ai.py` already uses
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

## Per-task scores are a migration, not a switch

Per-task feedback means changing `EvaluationTarget.feedback` away from
`aggregate`, and the published packages — p006 and p008 among them — are
`aggregate`. `targets_needing_per_task()` produces that list rather than
guessing it, and `granularity_refusal()` stops a per-task level from serving an
aggregate target, which would otherwise hand back a fabricated breakdown. GEPA
and RSIHub's `gepa` are the algorithms blocked on this, and the block is
configuration, not work.

## What the evaluator adds, and what it refuses

* `certify()` — a verdict against a declared threshold, from a level that
  declares it certifies. Certification is the evaluator's job; what is *done*
  about the verdict belongs on the experiment-to-observe connection of the loop.
* `overlap_screen()` — which evaluation items also appear in the declared
  training data. It unlocks no algorithm; it unlocks believing the number. It
  screens *declared* ids, so it depends on training data being a declared
  improvement object (`rsiplat.improvement_object`).
* `cross_mode_refusal()` — two scores are comparable when the profile, the
  level and the isolation mode all match. Anything else is two measurements
  wearing one number. This is the precondition for the unrestricted-mode path.

## Not done here

Nothing in the evaluation broker calls these levels yet: `eval_broker.py` still
has one path, and every submitted attempt is billed. This is the contract and
its refusals; threading `level=` through `eval.submit_attempt`, the broker and
the receipt writers is a separate change, and it is what an actual OPRO or
EvoPrompt integration will need first.
