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

It is one naming convention for positions. RSIHub's nine stages land in the six
positions without remainder:

| stage | position |
| --- | --- |
| `select` / `analyze` / `reflect` | observe fill |
| `mutate` | change fill |
| `novelty` | change→experiment |
| `rollout` / `validate` | experiment fill |
| `gate` / `record` | experiment→observe |

`from_stages()` is a *translation*, not a second mechanism, and
`stage_position()` refuses a tenth name by telling you to name the position.
There is therefore no choice to make about whose granularity to build on, and
no stage names to adopt.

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

That execution path is also why `Performer` staying closed costs nothing. Work
done outside the platform does not need a fourth value: an experiment deployed
for real *is* `HUMAN`, since the platform decides neither when it returns nor
whether what it reports is true, and it is paid for in the world rather than in
GPU-seconds. `Operation.by_a_person` names such a position and
`LoopStructure.waits_on_a_person` finds one at any depth, so a runner can know
before it commits a lease that this loop holds a step it does not drive.
