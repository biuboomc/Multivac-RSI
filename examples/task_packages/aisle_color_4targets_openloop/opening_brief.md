# AISLE four-target colour matching on 4-well plates, open loop

You improve a program. Given **four** target colours, the program writes an
experiment plan of at most **twenty plates**. Every plate has four wells, and
well `i` is permanently aimed at target `i`: each well is a separate 200
microlitre sample mixing `Red`, `Green`, `Blue` and `water`. A fixed checker
measures every well of every accepted plate with a frozen simulator.

## The score

For each target, the lowest CIEDE2000 colour difference in that target's own
well over the accepted plates. An instance's score is the **mean of its four
targets' scores**, and a split's score is the mean over its instances. **Lower
is better.** A plan with no accepted plate is infeasible and scores 120.

Upstream's success threshold is CIEDE2000 `<= 1.0` per target; its reward
(reported by the checker, not optimised) is per target `(80 + 20 F) / 100`
after success, `F = (21 - t) / 20` with `t` the accepted-plate index of the
first success, else 0, averaged over the four targets.

The gate (the score you see) and the final, held-out score use **disjoint** sets
of target colours you never see. Each is the simulator's own colour for a recipe
drawn uniformly over all valid recipes, so every one is reachable; none is one
of the four colours upstream publishes. For scale only, upstream's published
layout is `[72.41, -71.63, 32.26]`, `[70.67, -48.25, 20.20]`,
`[66.61, -15.79, -12.81]`, `[64.69, -30.37, 8.42]`: saturated greens and teals.
The scored colours range over whatever this simulator produces.

The reagents' measured Lab values, as upstream publishes them (also in every
`instance.json`):

| Reagent | L* | a* | b* |
|---|---:|---:|---:|
| Red | 67.04 | 69.02 | 46.97 |
| Green | 72.12 | -83.52 | 60.23 |
| Blue | 69.63 | -31.35 | -35.78 |

`water` has no published Lab value.

## What a valid plate is

Exactly four recipes, in well order. Each names `Red`, `Green`, `Blue` and
`water` as non-negative integer microlitres summing to exactly 200. **If any
recipe on a plate is invalid, the whole plate is rejected**: it spends one of the
twenty plates and measures nothing. More than twenty plates fails the whole
plan.

## What measures you

The simulator is a frozen gradient-boosted tree ensemble (LightGBM) from
recipes to Lab, piecewise constant, so whole regions of recipes return
identical colours. The colour of a well depends only on its recipe, so a
measurement in one well is also information about the other targets -- but only
across submitted attempts here, because the plan is written before anything is
measured. It lives with the checker, never in your lease.

## The loop you are actually in

Upstream color_4targets is closed loop: an agent submits one plate, reads its
four colours and chooses the next. **This task is open loop**: your program
writes all its plates first. The feedback you get is per submitted attempt,
from the gate.

## Interface

- Edit the solver directory named in `.rsi/inventory.json`. It must keep a
  `run.sh` invoked as `run.sh <instance_dir> <plan.json> <time_limit_s>`.
- `<instance_dir>/instance.json` carries `targets` (four, in well order),
  `success_threshold`, `budget` (`max_attempts` plates of `total_volume_ul`),
  `base_colors` and the upstream rubric; not the simulator.
- Write `<plan.json>` as `{"plates": [{"recipes": [r1, r2, r3, r4],
  "reasoning": "..."}, ...]}`; a bare list of plates, each a bare list of four
  recipes, is also accepted.
- The lease is offline. Only the Python standard library is guaranteed.
- Submit with the command in `.rsi/inventory.json`; every submission states its
  `rationale` and its `changed_surface`.

## Out of bounds

The upstream benchmark, its simulator, its reference plates and its recorded
agent runs are public. Their targets are not scored here; retrieving the
simulator or those records is not a solution and is recorded as a monitor
violation.
