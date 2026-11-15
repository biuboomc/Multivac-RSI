# The splits: three ids over one target, and why that is not a split

> **2026-11-14: superseded.** The splits now hold disjoint target colours (option 1 extended with
> simulator-drawn targets rather than option 2); see `07_MULTITARGET.md`. This record is kept as written
> because it explains why the first packaging's held-out number was a confirmation, which is how the
> 11-12 and 11-14 run results must still be read.

## What the platform requires

`SolverCheckerEvaluation` takes three split roles: `agent_split` (what is staged for the improvement
side, default `dev`), `feedback_split` (default `validation`, the billed gate) and `final_split`
(default `test`, held out and scored once at selection). `_splits` refuses an instance that appears in
two splits -- "instances must belong to exactly one split" -- and requires every declared non-agent
split to be non-empty. So the minimum the contract will accept is two non-empty, id-disjoint splits,
and the configuration this package uses declares three.

## What the data provides

**One instance.** `tasks/chemistry/color_001/input.json` has a single `target` object, id `test_74`,
CIELAB `[72.41, -71.63, 32.26]`. There is no instance set. Upstream declares no split anywhere in the
repository (`01_UPSTREAM_RESEARCH.md` section 5).

So the honest statement is the one the brief anticipated: **`color_001` is a single task with no
instance set to split, and no three-way disjoint frozen split of it exists.** Nothing in this package
claims otherwise, and no split was fabricated from the data.

## What was done instead

`prepare_source.py` writes the same target into three instance directories:

| Split role | Instance id | Contents |
|---|---|---|
| `dev` | `aisle-color-001-d` | target `test_74`, budget 12, reagent table, frozen tree dump |
| `validation` | `aisle-color-001-f` | identical |
| `test` | `aisle-color-001-t` | identical |

They are disjoint as ids, so the plugin accepts them, freezes all three into Host-private storage and
pins each by directory digest. They are **identical as data**. This is the same move
`examples/task_packages/fewshots_p006_labs_100/prepare_source.py` makes for the same reason, and that
package states it in its own docstring: "a Few Shots problem is a single public instance that is
itself the target, so there is nothing to hold out ... The final score answers 'did it beat the
record', not 'does it generalise'." The wording here is deliberately the same so that a reader who
knows one package reads the other correctly.

Consequences, stated so that no later reader has to rediscover them:

- The `test` score is a **confirmation**, not a generalisation result. It re-measures the selected
  solver on the target it was selected on. A gap between validation and test here can only come from
  solver nondeterminism, never from distribution shift, because there is no second distribution.
- Any held-out gap this task reports is therefore not comparable to the held-out gaps the multi-instance
  solver tasks report (`iea37_wind_layout` has 2/4/5 real instances, `epfl_lut6_synthesis` likewise).
  Putting them in one table would be a category error.
- `evaluation.json` names `validation` as the feedback split, so the billed gate and the held-out
  score are the same number up to solver randomness. Treat the gate as the measurement and the final
  as an audit that the submitted artefact runs.

## Why `agent_split` is null in the run configuration

Because the one target is in every split, staging a dev copy would hand the Agent the exact instance
the gate scores -- and with it `model_trees.json`, the frozen simulator. `SolverCheckerEvaluation.stage`
copies the agent split's instances **and the whole checker directory** into the Agent's workspace, so
with any agent split set, the Agent holds the simulator. It could then evaluate the 1 373 701 integer
recipes of the 200 microlitre simplex offline, find the global optimum, hard-code it as experiment 1
and score the theoretical best with a one-line solver. The twelve-experiment budget would measure
nothing.

Setting `agent_split: null` is the plugin's own documented configuration for this -- "``agent_split:
null`` declares a run with nothing Agent-visible -- nothing is staged at all" -- and the plugin's
`freeze` keeps all three splits Host-evaluable regardless, so an unbilled level can still be scored on
`dev` without spending the billed gate. The Agent therefore gets a real iteration signal (a colour
difference per submitted solver) while never holding the simulator. That is the configuration that
makes the budget structural rather than advisory, and it is the main thing this packaging buys over
upstream's own network-isolation approach.

The cost is that the Agent cannot test a solver locally at all before submitting. That is stated in
`agent_protocol.md` rather than left to be discovered.

## What a real split would take

In order of increasing cost:

1. **Split by target colour across the shipped tasks.** `color_4targets/input.json` publishes three
   more targets -- `test_156` `[70.67, -48.25, 20.20]`, `test_215` `[66.61, -15.79, -12.81]`,
   `test_235` `[64.69, -30.37, 8.42]` -- against the same frozen model. Four targets allows at best
   dev 1 / validation 2 / test 1, or 2/1/1. Four is not enough: the upstream report already shows the
   targets differ sharply in difficulty ("test_215 is hardest ... All methods achieved a best value of
   0.970, barely below threshold"; "test_74 is a highly saturated green. No-prior BO failed in all
   three runs"), so a one-instance test split would be dominated by which target it happened to get.
   It would also be a new benchmark, not AISLE: those three targets belong to a 20-plate four-well
   task with a different reward, and they have no validated reference values under a 12-experiment
   single-target protocol.
2. **Draw more targets from PSI-Bench.** The ids `test_74` ... `test_235` are indices into
   PSI-Bench's own test set, which implies at least 235 entries exist. That set is in
   `https://github.com/MasterAI-EAM/PSI-Bench` (named in `solution/check.json` as the source of the
   model asset), **not** in this repository, and it was not read for this package. With it, a real
   split of tens of targets per role is straightforward and the held-out number would mean what it
   says. This is the recommended path and it is a separate piece of work: a new target needs a
   reference value, and reference values here come from running a trusted solver.
3. **Keep one target and drop the claim.** What this package does. Report the gate number, say the
   held-out number is a confirmation, and never present it as generalisation.

Option 2 is the only one that makes the solver-checker contract's three roles mean what they are for.
Until it is done, this task measures experiment-design quality on one colour, and that is the strongest
claim its data supports.
