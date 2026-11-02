# The improvement loop, divided into positions

`src/rsiplat/loop_structure.py`, plus a widened boundary view in `layers.py`.
Tests: `tests/test_loop_structure.py`.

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

### Freedom is the absence of operations

A block with no fill runs the agent. `LoopStructure.empty()` — all three blocks
and all three connections empty — is exactly today's behaviour:
`is_agent_driven` is true and `steps()` returns **nothing**, so no step is
scheduled and the agent still decides when to call `eval.submit_attempt`.

That is why the platform needs no "the agent decides the order" operation, and
why "agent-driven stays first-class" is something the tests *verify* rather
than something the code special-cases. Removing an operation returns the
freedom; it is not a mode you switch.

### The structure is recursive

A `newloop` operation is another whole three-block cycle whose observation
object is the lower loop's trajectory and results. So layering is not a
special mechanism — it is this same structure applied to another kind of
object, and three layers is two nestings (`LoopStructure.depth`). This is why
`loop` has to be a kind of improvement object
(`improvement_object.ObjectKind.LOOP`).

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
  observed to deciding what to change, and an unfilled position is not a hole:
  freedom is the absence of operations. This one was already unfilled, so the
  old claim that the nine landed "without remainder" was wrong about it from
  the start.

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
| `inputs` / `outputs` | declared, so one step can be re-run without a whole lap |
| `fanout` | "do this step once for each of N candidates" — concurrent siblings |
| `placement` | `inline` or `process`; where a step runs is a property of the step |
| `declared_by` | which party supplied it, for `rsiplat.declarations` |

## The boundary view was too narrow

Today the view handed over at a boundary carries four keys: `round`,
`activations`, `last_activation_round`, `rounds`. That is enough to decide "how
many rounds have passed" and nothing else.

`widen_boundary_view()` adds `score_history`, `last_score`, `best_score`,
`cost`, `last_verdict` and `step`, and `layers.py`'s `_boundary` now builds the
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
| `BUILTIN_ACTIVATIONS`' `schedule` and `stalled` test only `int(view["round"])` | **unchanged**, by design — they keep working, and a step-aware policy can now be written because the view carries the step |
| `control/layer/history.json` is shaped `rounds[].score` | **not done**. Re-shaping it to steps is a migration of a file live runs are writing |
| the layer boundary is `layer_boundary_held` / `layer_boundary_released` | **not done**. Still one boundary per round, not one per position |

And no runner walks a `LoopStructure`: nothing iterates `steps()`, dispatches
each operation and hands the declared inputs over. Dividing the round into
executed steps is still the next change and the expensive one.

**One of the three performers is now executed.** `rsiplat/human_step.py` runs a
position whose performer is `HUMAN` — it opens the request where a person or an
external system can reach it, waits to a configurable deadline, and records
`returned`, `declined` or `unreturned`. It accepts an `AGENT` position too, and
refuses a `PLUGIN` one, because a plugin runs on the platform's clock and the
desk exists for work that does not. So `human_operation()` has a caller at
last; what is still missing is the runner that would reach it on its own,
rather than a caller passing it one operation and one `Step`. See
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

Two other things in this module are declarable and do nothing.
`Placement.PROCESS` is implemented nowhere — `Placement` appears in no module
under `src/rsiplat/` except `loop_structure.py`, so a configuration asking for
it runs inline like everything else. It is kept so existing configurations
still deserialise, and a test fails if another module starts reading
`Placement`, so the docstring cannot quietly become false. And
`is_agent_driven` is one boolean for the whole loop, true only when nothing at
all is scheduled; `free_positions()` is what a partly scheduled loop needs, and
says which positions the agent still has.
