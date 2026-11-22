# The improvement loop, divided into positions

`src/multivac_rsi/loop_structure.py` declares the positions,
`src/multivac_rsi/loop_runner.py` executes them, `run_config.py` lets an ordinary
configured run carry one, and `src/multivac_rsi/loop_operations/layer.py` is the
one algorithm object this distribution registers in `multivac_rsi.loop_operations`.
Tests: `tests/test_loop_structure.py`, `tests/test_loop_runner.py`,
`tests/test_run_config.py`.

## The structure

Three blocks form a cycle: **observe → change → experiment → observe**. One lap
is what the platform calls a round today.

The middle block is **change**, not "improve". What it produces is a
*candidate*, and whether that is an improvement is not known until the
experiment (FlashRSI calls it a proposal, RSIHub calls it mutate; neither
presumes). And the whole cycle is already called the improvement loop, so
naming one block the same thing collides.

Two kinds of position can be defined:

* **fill** — which operations compose the inside of a block;
* **connection** — operations done *between* blocks. Three of them:
  observe→change, change→experiment, experiment→observe, the last closing the
  cycle.

Six positions. `CYCLE_ORDER` is one lap through them, and
`LoopStructure.steps(round)` renders that lap as identifiable steps.

## The two properties that matter more than the division

### Freedom is declared, not inferred

`loop.positions` is a **total** declaration: all six positions are declared, or
`parse_declared_loop` refuses the configuration and names the ones it left out.
Each position takes one of three forms.

| form | meaning |
|---|---|
| a list of operations | the original form, unchanged |
| `{"performer": "agent"}` | the Agent performs this position, through a desk |
| `{"nobody": "<reason>"}` | deliberately no one, and the reason is recorded |

`experiment` is `FRAMEWORK_OWNED_POSITION`, so its spellings are
`{"framework": "<reason>"}`, a list, or coverage by a coarse operation anchored
elsewhere. `{"nobody": ...}` is refused *there* because the harness evaluates
the candidate in every lap and deposits `FRAMEWORK_OWNED_OUTPUT`, so "nobody"
would be false; `{"performer": "agent"}` is refused there because the verdict
is the framework's. `{"framework": ...}` is refused at the other five, where
nothing framework-owned happens. A list may hold no operations: an empty list
is the omission this declaration replaces, written out.

**This replaces "freedom is the absence of operations",** which was one name
for three different intents — *the algorithm genuinely names nothing here*,
*this position is the Agent's*, and *the configuration forgot it*. Nothing
could tell them apart, and three things that should have agreed did not:
`free_positions()` said the agent acted at every unfilled position;
`LoopRunner.perform_outside` had no desk to act through, because `outside_desk`
is passed by nothing on the host path; and the Agent in fact acted **after**
`loop_finished`, outside the structure. The measured cost is on record —
`ac001-val-gepa-20261106a` ended `ok: true / stop: selected` and the selected
attempt was the free Agent's `solver/map.py` work at gate 1.2793, while GEPA's
own four candidates (1.4729, 2.1155, 1.4142, 1.4050) were not selected, so no
algorithm arm on record is a clean measurement of the algorithm.

So the queries now answer from the declaration:

* `free_positions()` is **the positions declared `nobody`** and nothing else.
  It no longer claims the agent acts there.
* `agent_drives(position)` is true when the declaration gives the position to
  the Agent — the `{"performer": "agent"}` form, or a list every one of whose
  operations is performed by `Performer.AGENT`.
* `missing_positions()` is what neither of those can say: the positions nothing
  has declared. `is_total` is the same answer as a boolean.
* `reason_for(position)` is the recorded reason.

**Nothing is inferred from an absence anywhere**, including by
`agent_drives()`. An earlier version of it answered true for a structure that
declared nothing at all, on the grounds that the undivided loop is the Agent's
— the same conflation, moved one level up, because "nothing is written here"
still cannot tell *the Agent drives* from *nobody has said*. So
`LoopStructure.empty()`'s two meanings are now two constructors:

* **`empty()`** is the structural zero: nothing declared, nothing inferred.
  `agent_drives()` is false everywhere, `missing_positions()` is all six,
  `steps()` is empty. It is for a cycle **deliberately elided** —
  `loop_operations.layer.own_level` replaces the cycle below with it, because
  that lap is walked by that layer's own Agent in its own process, and saying
  "the Agent drives all six positions" of a cycle this process is not walking
  would be false rather than merely uninformative.
* **`all_free()`** is the undivided loop, stated: the five operator positions
  are declared `{"performer": "agent"}`. **Five, not six** —
  `FRAMEWORK_OWNED_POSITION` is declared `framework`, because it is
  framework-owned in an agent-driven run too: the Agent decides *when* to call
  `eval.submit_attempt`, and the framework then runs the billed evaluation and
  reaches the verdict. `is_agent_driven` is true either way, because nothing
  holds a list of operations, so a host skips the loop runner exactly as
  before — which is why the platform still needs no "the agent decides the
  order" operation and why "agent-driven stays first-class" is something the
  tests *verify*. `RunConfig.loop_structure()`,
  `InstructionBreakdown.loop_structure()` and the base cycle of a layer stack
  (`loop_operations.layer.declare`) all resolve to this.

A configuration with **no `loop` block** is not an omission inside a
declaration, so it is not refused: 54 of the 58 committed run configurations
have none, and they resolve to `all_free()`. What is refused is a `loop` block
that declares some positions and says nothing about the rest — and only there,
because `with_operations()` and `empty()` build partial structures on purpose
and `from_dict` reads nested and stored ones. A structure built through the
constructor is not a configuration: the ones
`loop_operations.layer.level` builds declare two positions, and the other four
are neither `nobody` nor the Agent's but simply undeclared, so they appear in
`missing_positions()` and in neither `free_positions()` nor `agent_drives()`.
For a layered run that changes only what the records say — four positions that
used to be reported free are now reported undeclared, and nothing reads either
in control flow.

**An agent-declared position is a step.** `LoopStructure.at()` synthesises the
one operation that declaration means — performed by `Performer.AGENT`, naming
no plugin, declaring nothing — so `steps()` yields it and the runner reaches
it. Since 2026-11-06 `loop_host` passes a desk
on the main path, so in a run the position is handed over and records a number
or a declined answer. A runner built without one -- a caller that passes no
`outside_desk=`, which is what the unit tests do -- records `performed=False`
with the note *this position is the Agent's and no desk was passed to this
runner*. What changed first is that the row says one thing instead of being
unreadable; what changed next is that in a real run there is a row with a
value in it. A position declared `nobody`, one a coarse operation covers, and
one nothing declares all still contribute no step.

**The `stages` form is total too, and needs `positions` beside it to be.** The
nine stage names reach four of the six, and the vocabulary has no word for the
other two, so a stage-named loop declares those in the position vocabulary
alongside. Naming both keys is still refused for the reason it always was —
they would place the same operation twice — and that reason is now exactly what
is checked: beside `stages`, `positions` may hold only the forms that place no
operation. A list there is refused with the same message.

**Absent is not the same as covered.** The positions exist for an algorithm
that wants to control each phase separately, and that is one legitimate shape
rather than the only one. FlashRSI's OPRO does its baseline evaluation, its
re-ranking selection and its probe evaluations inside one `evolve()`, so it
genuinely observes and genuinely experiments — as one unit of work. Before
`Operation.covers`, "empty" therefore meant two opposite things in one
representation: *nobody is here, so the agent acts freely*, and *an algorithm
is already doing this work from somewhere else, so nobody else should*. See
"A coarse-grained algorithm is a designed case" below; the fix is not a third
name for empty.

### The structure is recursive

A `newloop` operation is another whole three-block cycle whose observation
object is the lower loop's trajectory and results. So layering is not a
special mechanism — it is this same structure applied to another kind of
object, and three layers is two nestings (`LoopStructure.depth`). This is why
`loop` has to be a kind of improvement object
(`improvement_object.ObjectKind.LOOP`).

`LoopRunner` executes a `newloop` by running its structure as another lap whose
`path` is the outer step's id, so a nested step reads
`round/1/change/0/round/1/observe/0` and the recursion in the runner is the
recursion in the declaration. `layer_operation()` is the common shape: a
`newloop` that *covers* whole positions of the cycle it sits in, which is what
an agent layer above a running loop does.
`examples/algorithm_packages/rsihub_hill_climb_layered.json` is the whole
`hill_climb` cycle as the `newloop` of one upper-cycle operation, and it ran as
`looprunner-layered-20261103a`: `depth` 2, six nested steps under
`round/1/change/0`, the upper `change` and `experiment` fills credited to that
one operation.

**`layers.py` no longer exists.** The algorithm half of it is
`src/multivac_rsi/loop_operations/layer.py`, the one entry this distribution
registers in `multivac_rsi.loop_operations`: `declare()` renders a configured stack
as nested `LoopStructure`s, and the coordinator executes **one lap of its own
level** per round boundary, so a boundary is the `experiment->observe` step of
a declared cycle rather than a mechanism of its own. What stayed, as
`src/multivac_rsi/layer_link.py`, is the part that is not an algorithm: the wire
protocol between a run and the run above it, installing a harness into a bound
workspace, and the ssh grants. The table at the end of this document records
what that convergence moved and the one thing it could not.

It also makes the single-layer / multi-layer comparison structural: the two
arms differ by one nested operation and nothing else, same runner, same splits,
same budget, started together. The four defects that invalidated the ai4ai
comparison — budget 300 vs 30, starts 12 hours apart, 20.2h vs 8.3h, dead for
7h45m unnoticed — cannot be introduced by configuring one arm differently from
the other, because there is only one thing different to configure.

## "stage" is not a primitive

It is one naming convention for positions. RSIHub's nine stages land in **four
of the six**:

| stage | position |
| --- | --- |
| `select` / `rollout` / `analyze` | observe fill |
| `mutate` | change fill |
| `novelty` / `validate` | change→experiment |
| `reflect` / `gate` / `record` | experiment→observe |

**Three of those were wrong until a run disproved them**, and the corrections
are from the run, not from a second reading of the names. `rollout` was at
`experiment`: it runs the parent and produces the evidence `analyze` and
`mutate` consume, and `CYCLE_ORDER` puts `experiment` after `change`, so there
it ran *after* the mutation it was supposed to inform. `validate` was at
`experiment`: it is one phase with `novelty`, on the uncommitted diff, before
any evaluation. `reflect` was at `observe`: it comes after the certified score,
so there it was scheduled into the next lap and attributed to the wrong round.
A config built from the wrong table exited 0 and reported `Succeeded` with
empty `feedback` and `evidence: none` in every round. Do not re-derive this
table by reading the stage names.

Two positions no stage fills, for two different reasons:

* `experiment` — `FRAMEWORK_OWNED_POSITION`. What happens there is "evaluate
  the candidate", which is framework-owned in both RSIHub and FlashRSI and a
  stage name in neither; the harness runs it. The middle block is not an
  operator position, and `Performer` has the matching hole.
* `observe→change` — simply unnamed. No stage is the hand-off from having
  observed to deciding what to change: RSIHub's `analyze` produces the analysis
  and `mutate` consumes it directly, with nothing between them. That is not a
  hole in the structure, but it is no longer allowed to pass in silence either
  — a stage-named configuration says what happens there in the position
  vocabulary, because the nine have no word for it. This one was already
  unfilled, so the old claim that the nine landed "without remainder" was wrong
  about it from the start.

`from_stages()` is a *translation*, not a second mechanism, and
`stage_position()` refuses a tenth name by telling you to name the position.
There is therefore no choice to make about whose granularity to build on, and
no stage names to adopt.

## What a step consumes is now checked

`Operation.inputs` used to be stored, serialised, parsed and never looked at.
Nothing compared a declared input against what an earlier step produces, which
is exactly why the wrong stage table ran clean: `analyze` consuming `rollout`
two steps *before* `rollout` produced it was accepted without a word.

`LoopStructure.unproduced_inputs()` walks `CYCLE_ORDER` — the order a lap runs
in — and names every input no earlier step produces, separating a name nothing
produces from a name produced too late to be read. `__post_init__` refuses such
a structure. A name that really is in hand when the lap begins — handed over
from outside the loop, or left by the previous lap, since this is a cycle — is
declared in `LoopStructure.available`. That field is the whole difference
between "this comes from before" and "nobody noticed".

**And the hand-over is now the declared one.** The static check was only half
of it: the harness that executed the loop handed every operator the whole
accumulated bag of everything any earlier step had returned, so an operation
that declared `inputs: ["rollout"]` got its evidence *by coincidence*, under a
name nothing checked. `LoopRunner.hand_over()` passes exactly the declared
inputs, by name, and raises when one is absent; only an operation's **declared**
outputs enter the lap's pool, so the two halves agree about what a step
produces. `lap(carried=…)` and `laps()` are how one lap begins with what the
last one ended holding, which is `experiment→observe` doing its job rather than
an epilogue in the runner.

The acceptance criterion from the design — writing RSIHub's `hill_climb` and
FlashRSI's OPRO as two sets of values for one configuration, with no branch in
the code named after either — is a test:
`test_two_algorithms_are_two_sets_of_values_for_one_configuration`. There is no
`if algorithm == ...` anywhere in this module.

## What an operation says about itself

| field | why |
| --- | --- |
| `performer` | `agent`, `plugin` or **`human`** — one step done by a person is only sayable because positions exist |
| `plugin` / `newloop` | exactly one; a newloop operation *is* a nested cycle |
| `inputs` / `outputs` | declared, so one step can be re-run without a whole lap — and now handed over and checked at run time |
| `covers` | which positions this one operation is answerable for, and through which outputs — the coarse-grained case |
| `fanout` | "do this step once for each of N candidates" — concurrent siblings |
| `placement` | `inline` or `process`; where a step runs is a property of the step |
| `declared_by` | which party supplied it, for `multivac_rsi.declarations` |

## A coarse-grained algorithm is a designed case

`Operation.covers` maps each position an operation covers to **the outputs that
account for it**. The operation is executed **once** — covering is not "the
same operator at three positions", which would be three calls — and
`LoopStructure.coverage()` derives the rest: a position is accounted for by
some operation, possibly one anchored elsewhere. That is also why a coarse
operation makes a declaration total without naming the positions it covers —
`declared_positions()` counts them, and declaring such a position `nobody` as
well is refused, because only one of the two statements can be true.

What `covers` could never say is the other half: whether a position **no**
operation accounts for is the Agent's, deliberately empty, or overlooked. The
three declaration forms say that, and `free_positions()`, `agent_drives()` and
`missing_positions()` read them — the per-position answers `is_agent_driven`
cannot give.

What `covers` must not become is one `run()` per algorithm, which would be
indistinguishable from not adapting the algorithm at all. So:

* every name in `covers` has to be one of the operation's own `outputs`;
* a covered position that accounts for nothing is refused;
* so is a position two operations claim, a position claimed and filled at once,
  and an operation that covers anything without covering the position it sits
  at.

`loop_runner.PositionCredit` then records, per covered position, that
position's **own** step id — which is what a version records as `produced_by` —
and the names the operation declared itself answerable for there. The standard
this is held to: after a coarse-grained operation runs, the ledger can still
say which position was satisfied and on what evidence, even though the platform
cannot see inside the call.

OPRO is the live case and its own configuration note used to say it could not
be expressed: "the observe fill and the experiment fill are empty although OPRO
does observe and does experiment". `examples/algorithm_packages/flashrsi_opro.json`
now declares `covers = {observe: [selection], change: [candidate], experiment:
[probe_scores]}`, and `library/opro.py` returns the re-ranked history it chose
from and the probe measurement it took beside the candidate it promoted —
without those two outputs it would not be allowed to claim the two positions.

## Something executes it

`multivac_rsi.loop_runner` is what nothing was: it resolves every operation the
structure names in `OPERATION_GROUP` (`multivac_rsi.loop_operations`) through
`plugin_reference`, nested cycles included, before the first lap; orders the
steps by `CYCLE_ORDER`; hands each one its declared inputs; refuses a step whose
declared outputs did not come back; credits each covered position; and executes
a `newloop` as another lap.

The call contract — one mapping in, one mapping out — is adopted key for key
from `examples/algorithm_packages/PROTOCOL.md`, the contract an acceptance
harness had to invent in order to run anything at all. That was deliberate: by
the time the platform had a runner, those keys were already executing real
operators against a real objective, so renaming them would have been a second
invention rather than the adoption of the first. The platform owns six of them
(`RESERVED_CALL_KEYS`: `step`, `position`, `round`, `options`, `inputs`,
`run_dir`) and passes a run's own handles through untouched.

Three things the runner refuses rather than silently accepts:

| declared | what the runner does |
| --- | --- |
| `fanout` above 1 | refused — `Step.id` has no coordinate for the *n*-th sibling, so every sibling would record the same `produced_by` |
| the non-inline placement | refused — implemented nowhere, and accepting it would claim a capability that does not exist |
| a `HUMAN` or `AGENT` position | executed through `multivac_rsi.human_step` when a desk is given; recorded as **not performed** when it is not, and credited with nothing |

And `StopLap` is how a host ends a lap that is already settled — a guardrail
that refuses a candidate before it is evaluated — with the steps that did run
still recorded and `LapOutcome.stopped` naming the reason.

`run_config` carries `loop`, parsed at load through
`loop_structure.parse_declared_loop` (positions, or RSIHub stage names, not
both), and `check()` resolves its operations with the other plugin selections.
Until that field existed only an algorithm package could declare positions, so
the mechanism was unreachable from an ordinary configured run.

### It has run

Three CPU jobs on 2026-11-03, one round each, on the epfl6 objective
(`artifacts/loop-runner/HANDOFF.md`). The baseline came out at 1.577306 on the
gate split in each, which is the number already on record for this task, so the
objective is the task's own and not a re-implementation.

| job | what it executed |
| --- | --- |
| `looprunner-hillclimb-20261103a` | six operators over three positions; `analyze` handed `['rollout']`, `mutate` handed `['parents', 'observation']`, `record` handed `['gate']` |
| `looprunner-opro-covers-20261103a` | one `change` operation covering observe, change and experiment — run once, credited three times |
| `looprunner-layered-20261103a` | `depth` 2: the whole `hill_climb` cycle as a nested lap under `round/1/change/0` |

`examples/algorithm_packages/run_algorithm.py` no longer walks the loop; it
calls `LoopRunner` and keeps only a host's half (the objective, staging a
candidate, the framework-owned evaluation, the archive) through `before_step`,
`after_step` and `StopLap`.

**One thing those runs show that is still open.** The framework-owned
evaluation at `EXPERIMENT` appears in `steps.jsonl` as `round/1/experiment/0`
with `performer: framework`, and it is credited with **nothing**: no operation
sits there, `Performer` has no value for the platform itself, and so the lap
reports `experiment` as free even in a run where the platform evaluated a
candidate there. The same hole shows from the other side in a loop whose
`record` step consumes the verdict — nothing declares that verdict as an
output, so it has to be named in `available`. That is `FRAMEWORK_OWNED_POSITION`
and the matching hole in `Performer`, now visible in a run rather than only in
a docstring.

## What a configured loop carries on its own

Until 2026-11-05 a configured loop could carry only the operations that read
and record. An operation was handed `evaluate`, the workspace, the ledger and
the objects, and **no way to reach a model at all**, so an operation that
*proposes* a candidate -- RSIHub's `mutate` does, FlashRSI's `evolve` does --
had nothing to call. The host had none to lend either: on the configured path
the Agent reaches its model through its harness, so `run_config` never sets
`host.agent_driver`, and it is unset for exactly the runs that would declare an
algorithm.

The first two settings below were each found by a run that stopped on it; the
third is what a run needs in order to stop *deliberately*. All three are
**configuration and not a constant**.

| declared | what it is |
| --- | --- |
| `loop.driver` | The model the loop's own operations call, in the same `AgentDriverSpec` shape `monitor_driver` and `judge_provider` already use. `services["model"]` is that driver wrapped by `AgentContext.wrap_llm` -- the same wrapping the Agent's own handle gets -- so an algorithm's model spend lands on the same budget as an agent's, and an operation cannot buy itself more inference by being an algorithm instead of an agent. Validated when the configuration loads, before the run spends anything, rather than at the step that calls it. With no driver configured the name is a `NoModelConfigured`: falsy, and it raises by name on use, because a `None` would have travelled into the operation and failed as an attribute error on a line that has nothing to do with the cause. The caller resolves `spec.api_key_env` from the environment the site profile's `credential_files` exports, and a named variable that is **unset** is refused by name -- a driver built without a key sends no `Authorization` header at all and the endpoint answers 401, which reads as a rejected key rather than an absent one. |
| `loop.reference_timeout_s` | How long the framework waits for the gate's configured reference. A task may declare a baseline the gate depends on -- epfl6 declares `baseline-solver`, the unmodified reference program -- and `EvalBroker` refuses a candidate until it has a completed attempt for it. In an agent-driven run the Agent does that because its brief tells it to; in a configured loop nobody did, so every lap spent its whole observe and change block and was refused at the gate. This is not an algorithm's decision: every run on such a task needs the reference whatever algorithm is driving, and the framework already owns `FRAMEWORK_OWNED_POSITION`, so it owns the precondition too. `reference_evaluated` submits it as the HOST, waits for it and journals the outcome, once per run; a reference already completed is left alone, because `submit_reference` returns the existing attempt rather than re-spending it. The deadline is configuration because a reference evaluation is a full scoring run of the unmodified program -- epfl6's is a solver over four shards at a 600 s per-instance limit -- so a deadline shorter than the measurement turns a slow reference into a stopped lap. The default is 3600 s (`RunConfig.loop_reference_timeout_s`). |
| `loop.deadline` | When the loop stops because the run's **wall budget** is nearly spent rather than because the research ended -- the one thing a run could not be told before, which is what test-time scaling is. `{"remaining_wall_s": N}` arms it, and `run_configured_loop` compares N against `Budget.remaining().wall_s` **at a round boundary**: never mid-operation, because a half-finished operation has nothing to hand over and killing one mid-flight loses work the run already paid for. Nothing consulted the budget here before -- the only `remaining().wall_s <= 0` check on the main path is in the baseline phase, where it raises. The number is a *reserve* and not an elapsed time, because the hand-over is not free: the fixed final protocol still has to measure the designated candidate on the held-out split, so a loop that ran until the budget was gone would designate a candidate it cannot score. A deadline that arrives ends the loop with `stopped` = `wall_deadline` and journals `loop_wall_deadline_reached` with the reading that caused it, which is how a reader tells it apart from the stop policy closing research (`loop_stop_policy_closed`) and from a lap refusing to continue (which carries that lap's own reason). Finalization then designates the best measured attempt through the path `overrides.unselected_fallback` already used, journalled `deadline_handover_designated`; with nothing scored it designates nothing and the run says so, because designating an unmeasured candidate would attach a selection claim with no measurement behind it. Declaring no `loop.deadline` is every run before this. |

### The framework asks the operation about its own candidate

A `candidate` output may be a mapping rather than a bare path, and two of its
keys are the operation's statements about its own work. Both are read by the
framework at the gate submission:

* **`changed_surface`** -- the submission field a task may require on every
  submission. epfl6 requires it, and the framework-owned submission said
  neither it nor a rationale, so the first configured-loop run on that task was
  denied at its first evaluation. The framework does not know which surface an
  operation changed and must not guess: a field the task requires is a
  statement about the candidate, and a guessed one would be the platform
  vouching for work it did not do. When the task requires it and the candidate
  states none, the lap stops with a message naming the repair, **before** the
  evaluator is called.
* **`repeats_earlier`** -- the framework declines a submission its own
  anti-cheat rule would refuse. Sending a payload the platform already knows it
  will refuse teaches nobody anything, and the refused attempt reads on the
  record as an algorithm trying to cheat when what happened is that it ran out
  of new candidates. Those are different facts. The lap stops either way; what
  changes is that the reason is accurate, a `loop_candidate_repeats` row says
  so, and no refused attempt is on the official record. The field is an
  *answer*, so its absence is not a refusal: a candidate that says nothing is
  submitted exactly as before.

This is not the platform learning an algorithm's vocabulary. In both cases the
rule being satisfied is the platform's own -- a task's required submission
field, and the monitor's own anti-cheat rule.

### A step row carries what the operation said, not only its names

A step row used to record `outputs` as a sorted list of **names**. When the
question was whether `mutate`'s retry had fired -- an operation's own statement
about its own work -- the record could not answer it, and it had to be inferred
from the monitor's refusal and from `candidate_sha256` being absent from a
receipt. An operation's statements are the evidence a research record is for.

So the row also carries `stated`: the **declared** outputs as values. Only the
declared ones, never `produced` -- an operation's undeclared half is not part of
what the loop promised anybody, and the lap's pool already excludes it.

**The cap announces itself.** A value over `STATED_CHARS` (4000) is recorded as
`{truncated_chars, head}` rather than quietly shortened, and a value `json`
cannot render is named by its type instead of being dropped, so "this was a
handle" stays distinguishable from "it said nothing". That is a direct reaction
to the trajectory journal's then-silent eight-item cut on list fields, which
made a nine-operation lap read as an eight-operation one and produced a
confident wrong reading -- [Known Issues](KNOWN_ISSUES.md) section 6, closed on
2026-11-11 by giving that cut the same kind of declaration this shape has. The change is
additive: every existing assertion on a step row reads `outputs`, `inputs`,
`satisfied`, `performer` or `note`, and all of them still hold.

### `FRAMEWORK_OWNED_OUTPUT`: the verdict is not an outside name

`loop_structure.FRAMEWORK_OWNED_OUTPUT` (`"gate"`) is the name the
framework-owned evaluation deposits, and `unproduced_inputs` counts it as
produced at `EXPERIMENT`. Nothing an operator declares produces it, so an
operation that reads the verdict -- `reflect`, `gate` and `record` all do -- had
to declare it `available`. Every existing caller did exactly that, with a
comment admitting it: calling the verdict "available" said it came from outside
the loop, which it did not. The structure was stating something false about
where the name came from.

### Two adapted competitor algorithms, deliberately not registered

`src/multivac_rsi/loop_operations/rsihub.py`, `flashrsi.py` and `part_edit.py` are
RSIHub's nine stages, FlashRSI's single coarse `evolve`, and the part-editing
step both needed and neither should state twice (a part is often a *directory*,
so an operation staging one text file would stage something unrunnable). They
are **not registered as entry points**, because `pyproject.toml`'s comment on
the `multivac_rsi.loop_operations` group says that group is meant to stay empty --
the platform provides the pipeline, not the methods -- and an adapted competitor
algorithm is exactly a method. The two configurations name the code by
importable attribute instead, which `plugin_reference` already supports. The
group still holds only `layer`. Full table and reasoning:
[three kinds of registration](REGISTRATIONS.md).

Feedback between laps travels in `services["state"]`, not as a declared input: a
name a later position produces is not in hand when the lap begins, so declaring
it fails the first lap outright, and calling it `available` would again say it
came from outside the loop.

**What the runs of these two show, and what they do not**, is
[AC001 release notes](RELEASE_NOTES.md) disclosure 6. In one sentence: the
mechanism runs, and the runs say nothing about either algorithm's value.

## The boundary view was too narrow

Today the view handed over at a boundary carries four keys: `round`,
`activations`, `last_activation_round`, `rounds`. That is enough to decide "how
many rounds have passed" and nothing else.

`widen_boundary_view()` adds `score_history`, `last_score`, `best_score`,
`cost`, `last_verdict` and `step`, and the layer algorithm's boundary step builds the
view through it. The widening is **purely additive** and the test for it is
parameterised over both built-in activation policies and four views, asserting
each policy decides *the same* on the narrow and the widened view — because
`schedule` and `stalled` read only `round`, `rounds` and
`last_activation_round`.

The step the widened view names is
`L<k>/round/<n>/experiment->observe/0`: the round boundary **is** the
experiment-to-observe connection, which is also why no new trigger point is
needed to produce a version there. `cost` comes from `budget.remaining()` and
is absent rather than fatal when unreadable — a boundary must not stall because
accounting hiccuped.

## Not reached: the rest of the re-anchoring

The main cost of this feature is re-anchoring, not the division. Three things
hang off the round, and only one of them is done:

| anchor | state |
| --- | --- |
| `BUILTIN_ACTIVATIONS`' `schedule` and `stalled` test only `int(view["round"])` | **unchanged**, by design — they keep working, and a step-aware policy can now be written because the view carries the step, which is now the lap's own `Step.id` rather than one built by hand |
| `control/layer/history.json` is shaped `rounds[].score` | **not done**. Re-shaping it to steps is a migration of a file live runs are writing. `control/layer/laps.jsonl` is new beside it and is shaped by steps |
| the layer boundary is `layer_boundary_held` / `layer_boundary_released` | **not done**. Still one boundary per round, not one per position |

A runner now walks a `LoopStructure` (above), but the three anchors below it
are untouched: the boundary is still one per round, not one per position, so a
step-aware activation policy is writable and nothing writes one.

What converging the layer mechanism onto the `newloop` operation moved, and
the one thing it could not:

| what it was | what it is |
| --- | --- |
| a layer is a child run (`child_runs`, `base_config` / `base_patch`) | the child run is still how the layer below is executed, and it is now **declared** as a `newloop` operation covering the upper change and experiment fills. The nested cycle a layer run *executes* is `LoopStructure.empty()` (`own_level()`), because the lap of the layer below is walked in that layer's own process; what it produced arrives through `available` |
| `BUILTIN_ACTIVATIONS` decide at `layer_boundary_held` on a view keyed by `round` | they decide inside the registered operation, at the `experiment->observe` step, on the same widened view — whose `step` is now the lap's own `Step.id`, `L2/round/3/experiment->observe/0` |
| `activations.jsonl` is the layer's own journal | unchanged, and `LapOutcome.to_dict()` now carries, per boundary, the steps, what each was handed, and which positions it satisfied |
| an entry in `multivac_rsi.task_evaluations` that evaluates nothing | kept as the **selection** a layered configuration has always written, so a configuration that ran before still expresses the same experiment. It holds no layering logic: it calls `declare()` and hands the result to the algorithm object |
| its own entry-point group `multivac_rsi.layer_activations` | the algorithm's own selection point, read additively, and still not declared by the platform's `pyproject.toml` — which it never was |

**The one thing that could not move is the recursion being inside one lap.** A
layer stack is one operating-system process per layer: L(k-1) has its own
Agent, its own gate and its own evaluation session, so Lk's runner cannot walk
its positions. The recursion is across processes, and `layer_link.py` is where
it crosses. That is why the nested cycle is declared and not executed here, and
why claiming it is executed would have been exactly the stub this change was
for avoiding.

Whether layering **helps** is a separate and open question. None of the above
is evidence about it.

**One of the three performers is now executed.** `multivac_rsi/human_step.py` runs a
position whose performer is `HUMAN` — it opens the request where a person or an
external system can reach it, waits to a configurable deadline, and records
`returned`, `declined` or `unreturned`. It accepts an `AGENT` position too, and
refuses a `PLUGIN` one, because a plugin runs on the platform's clock and the
desk exists for work that does not. So `human_operation()` has a caller at
last, and since 2026-11-06 the runner reaches it on its own: `loop_host` passes
`OutsideDesk(<run_dir>/loop/desk)` and an `answer` for the agent position on the
main path, and the loop's own declared driver (`loop.driver`) answers it -- one
finite number is recorded, anything else is recorded as a declined answer with
the reason it was declined. What is still missing is narrower and is in
`KNOWN_ISSUES.md`: a loop whose only declarations are `nobody` and the Agent's
has no scheduled work, so the host skips it and the desk is never reached. See
`docs/DSH_INSTRUCTION_PATH.md`.

That execution path is also why `Performer` staying closed costs the `HUMAN`
case nothing. Work done outside the platform does not need a fourth value: an
experiment deployed for real *is* `HUMAN`, since the platform decides neither
when it returns nor whether what it reports is true, and it is paid for in the
world rather than in GPU-seconds. `Operation.by_a_person` names such a position
and `LoopStructure.waits_on_a_person` finds one at any depth, so a runner can
know before it commits a lease that this loop holds a step it does not drive.

That is **not** a claim that the three values are sufficient. They are not: the
platform itself, evaluating a candidate, has no name among them — a harness
running the evaluation from the driver is neither the agent, nor a registered
plugin, nor a person. That is the same hole `FRAMEWORK_OWNED_POSITION` marks,
seen from the performer side, and it is open. It is recorded separately from
the `HUMAN` path because closing it is not a prerequisite for that path.

One thing in this module is still declarable and does nothing.
`Placement.PROCESS` is implemented nowhere: a configuration asking for it is
parsed, and then `LoopRunner.perform` refuses it when the lap reaches that
step. It is not quietly run inline, which is what the enum's own docstring
claimed until 2026-11-04. It is kept so existing configurations still
deserialise.

The test that guards this used to assert only that no module under
`src/multivac_rsi/` other than `loop_structure.py` mentions the name `Placement`.
That is still true and still asserted, but it never carried the weight it
looked like it carried: `loop_runner` reads `operation.placement.value` without
naming the class, so the name count was satisfied while the runner was already
reading the enum. The test now asserts the refusal itself, by running a
`process` step and expecting `LoopRunError`.

`is_agent_driven` is still one boolean for the whole loop, true only when no
position holds a list of operations, and it was deliberately **not** widened to
the new declaration forms. What reads it is asking "is there scheduled work
here": `loop_host` decides whether to run the loop at all, and `run_config`
whether to resolve operators. A loop that declares positions `nobody` or the
Agent's has no scheduled work, so true is the right answer — and what a host
*does* with an agent-declared position is the desk, which `loop_host` now
passes on the main path. The consequence to know is unchanged and is in
`KNOWN_ISSUES.md`: a loop whose only declarations are `nobody` and the Agent's
is agent-driven, so the host skips the loop, those positions record nothing and
the desk is never reached. The desk serves a loop that is run, which means one
that also holds scheduled work.

What a partly declared loop needs instead is `free_positions()`,
`agent_drives(position)` and `missing_positions()`. The first two are
coverage-aware — a position a coarse-grained operation covers is neither free
nor the Agent's, even though no operation sits in it, because the work there is
already being done and running the agent as well would do it twice.
