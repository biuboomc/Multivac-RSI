# The operator call contract — superseded by the platform's own

**This document is superseded.** The contract it describes is now
`src/multivac_rsi/loop_runner.py`, and this file is kept for the one thing it still
says that the module cannot: that the contract had to be invented here first,
and what it cost to invent it.

## What this document was for

`multivac_rsi.loop_structure.Operation` carried a `plugin` string, declared `inputs`
and `outputs`, a `fanout`, a placement and a `performer`. What it did not
carry — and what nothing else in the platform stated — was **what a
loop-operation plugin is called with and what it must return**. There was no
ABC, no result dataclass, no file contract, and no entry-point group. Nothing
executed a `LoopStructure` at all: `steps()` was reached only from `step_ids()`
in its own module, which had no caller either.

So this acceptance harness invented the whole contract in order to run four
algorithms written against three other projects' shapes, and its existence was
gap **F2-5**.

RSIHub states its equivalent in `library/PROTOCOL.md`: one ABC per stage
(`pick`, `rollout`, `analyze`, `mutate`, `assess`, `reflect`, `decide`,
`annotate`), a result dataclass each, an `OperatorContext` with ten named
fields, a subprocess contract over environment variables (`EVOLVE_WORKSPACE`,
`EVOLVE_CHECKOUT`, `EVOLVE_RUN_DIR`, `EVOLVE_GENID`, `EVOLVE_PARENT`,
`EVOLVE_ROUND`, `EVOLVE_STAGE_TIMEOUT_S`, `EVOLVE_OPERATOR_TIMEOUT_S`), a
`--config` JSON argument, and a normative list of files
(`parents.json`, `rollout/summary.json`, `gate.json`, `record/fields.json`, …).
"Files, not classes, are normative."

## What the platform adopted, and why key for key

`multivac_rsi.loop_runner` adopts the contract below **unchanged in its key names**.
That was deliberate rather than lazy: by the time the platform had a runner,
this contract was already executing real operators against a real objective in
five completed CPU jobs, so renaming its keys would have been a second
invention rather than the adoption of the first.

| `ctx` key | what it is | owner now |
| --- | --- | --- |
| `step` | the `Step.id` the platform rendered, e.g. `round/3/change/0` | platform |
| `position` | the `Position` value this operation sits at | platform |
| `round` | the lap number | platform |
| `options` | the operation's own nested `options`, unread by the platform | platform |
| `inputs` | **exactly the operation's declared inputs**, by name | platform |
| `run_dir` | the run directory | platform |
| `state` | the run's mutable state: `archive`, `rows`, `parents`, `staged`, `policy`, `credit` | the run |
| `ledger` | the `improvement_object.VersionLedger` | the run |
| `declaration` | the resolved `ObjectDeclaration` for the primary object | the run |
| `objects` | every declared object by id | the run |
| `bench` | the epfl6 objective, now the run's Host + `EvalBroker` sessions | the run |
| `levels` | the configured `InvocationLevel`s by name | the run |
| `splits` | the train / gate / sealed split names | the run |
| `record_result` | bind one evaluator result to one version | the run |
| `stage_candidate` | materialise, version and surface-check a candidate | the run |

The six platform-owned keys are `multivac_rsi.loop_runner.RESERVED_CALL_KEYS`, and a
run may not take one of those names for a handle of its own. Everything in the
second group is passed through untouched, which is why the contract has a
pass-through at all: the platform cannot know what an algorithm needs, and must
not become a list of what it has seen so far.

## The three things that changed, and are improvements rather than renames

**`inputs` is now the declared inputs and nothing else.** This harness handed
every operator the whole accumulated bag of everything any earlier step had
returned. An operation that declared `inputs: ["rollout"]` therefore received
its evidence *by coincidence*, under a name nothing checked, and when the name
was absent `.get()` returned a default. That is how
`rsihub_hill_climb_table_positions.json` — whose stage table scheduled
`analyze` before the `rollout` it reads — completed cleanly, exit 0, job
`Succeeded`, zero warnings, with an empty observation and `evidence: none` in
all three rounds. `LoopRunner.hand_over` raises instead, and only an
operation's **declared** outputs enter the lap's pool, so
`LoopStructure.unproduced_inputs()` and the runtime hand-over agree about what
a step produces.

**A coarse-grained operation is a designed case.** This document said
"`Performer.HUMAN` and `Performer.AGENT` operations are logged and skipped" and
said nothing at all about an operation that does several phases in one call,
because nothing could say it: an operation was a value inside exactly one
position's list. `Operation.covers` maps each covered position to the outputs
that account for it, the operation runs **once**, and `PositionCredit` records
per covered position that position's own step id and those names. OPRO is the
case this was for.

**A `newloop` is executed.** A nested cycle is run as another lap whose `path`
is the outer step's id, so layering needs no mechanism beside the loop.

## Where the scores come from

`bench` keeps its key and its call shape — `evaluate(solver_dir, split,
level=..., billed=...)` returning a result with `mean_lut_ratio`,
`feasible_rate` and `split` — because that shape has been exercised by runs on
record. What it no longer is, is a local scorer. `epfl6_objective.py` opens the
task package's own registered solver-checker evaluation, a `Host` for it, and
one `EvalBroker` per evaluation collection; every number an operator sees comes
back from `EvalBroker.submit_attempt`. Three consequences for an operator
author:

* **`levels` is honoured by the platform, not by the harness.** A level the run
  configuration did not declare is refused by the broker, an unbilled level
  writes under its own receipt root and is billed by nothing, and the billed
  gate submission is an attempt with a receipt that counts against the task's
  `max_attempts`.
* **`per_instance` is the platform's rows.** The epfl6 package declares
  `feedback: per_task`, so `EvalBroker` projects one row per instance and
  `epfl6_objective.py` fills `per_instance` from `last_result()["per_item"]`
  (billed) or the call's own `per_task` rows (unbilled). A row is the
  instance's **own** measured LUT-6 count and the best-known count it is
  measured against; `score` stays `None`, because a per-instance relative score
  reads as a ceiling once it reaches zero and is the number this channel
  replaced. The rows the old harness produced came from reading the checker's
  stdout itself — that was the bypass. Two conditions still hold: an unbilled
  level sees rows only when its own `openness.granularity` is `per_task` (a
  level can narrow disclosure, never widen it), and the **sealed** collection
  declares `aggregate`, because per-instance detail of the sealed set is the
  seal's contents.
* **A split is evaluated in full.** An invocation level names a split
  (`eval_levels.Openness`) and the frozen protocol verifies a split's instances
  are exactly the frozen set, so `names=` is refused for anything but the whole
  split. `library/guardrail.minibatch_improvement` asks for the probe split and
  reports the minibatch size it would have liked.

`splits` names one collection each: an unbilled level binds the **train**
collection and no other, the **gate** collection answers the billed round
score, and the **sealed** collection is opened only after the loop ends. A
broker session is bound to one evaluation target, which is why there are three
sessions rather than one session with three levels.

## What is still not honoured, and is not a convention problem

* The non-inline placement is **refused** rather than run inline. RSIHub runs
  operators as subprocesses precisely so that workspace code is never imported
  into the framework; the platform declares the value and implements it
  nowhere, which is gap **F2-7**. Refusing says so. Running inline said
  nothing.
* `fanout` above 1 is **refused** rather than run once. `Step.id` has no
  coordinate for the *n*-th sibling of a fanned-out operation, so eight
  siblings would record the same `produced_by` — gap **F1-6**.
* `Performer.HUMAN` and `Performer.AGENT` are executed through
  `multivac_rsi.human_step` when a desk is given, and recorded as **not performed**
  when it is not. Credited positions come only from work that happened.
