# Research protocol

Read `.rsi/inventory.json` and `multivac-rsi eval task-view`. The inventory gives the exact solver command
line, the time limit, the CPU and memory per instance and the checker command line.

This task is **open loop**, and that is a deviation from the benchmark it comes from. Upstream
AISLE `color_001` is closed loop: an agent proposes one recipe, reads its colour difference and
chooses the next. Here the solver writes all twelve recipes before any of them is measured, so the
only adaptive loop is the one you are in: submit a solver, read its score, revise. A number from this
task is not comparable with an AISLE `color_001` number.

The candidate is a solver directory. It keeps a `run.sh` invoked as
`run.sh <instance_dir> <plan.json> <time_limit_s>` and writes the plan to `<plan.json>`:

```json
{"experiments": [{"recipe": {"Red": 50, "Green": 50, "Blue": 50, "water": 50}, "reasoning": "..."}]}

The four parts above are an equal split, chosen because it is a
format example and must not also be an answer to any target.
```

A bare list of recipe objects is accepted too. At most `budget.max_attempts` (twelve) entries; a
thirteenth fails the whole plan rather than being ignored. Each recipe names exactly `Red`, `Green`,
`Blue` and `water` as nonnegative integer microlitres summing to `budget.total_volume_ul` (200). A
recipe that breaks those rules is rejected: it spends one of the twelve and yields no sample.

`<instance_dir>/instance.json` carries `target` (the CIELAB triple and the success threshold),
`budget`, `base_colors` (the published reagent Lab table) and `upstream_rubric`. It does **not** carry
the simulator: the frozen LightGBM tree dump sits with the checker, outside your lease, which is what
makes the twelve-experiment budget enforceable rather than advisory.

**The target changes from instance to instance.** Your program is run once per target colour and a
split's score is the mean of the per-target scores. The gate (`validation`) and the held-out final
(`test`) use **disjoint** sets of target colours, and neither set is shown to you. Each scored target
is the simulator's own colour for a recipe drawn uniformly over all valid recipes, so every one is
reachable; none is one of the targets upstream publishes. A program has to read the target at run time
and plan for it: anything tuned to particular colours is measured on colours it has not met.

**There is no development split staged.** This run sets the solver-checker `agent_split` to null, so
there is no `dev/instances/` and no `dev/checker/` to run locally. Staging a dev split also stages the
checker directory, and the checker directory holds the simulator; with it, twelve experiments would be
a formality. Everything you are given about an instance is in the opening brief and in the instance file
your program reads, and the only measurement channel is submission.

First request `multivac-rsi eval submit-reference baseline-solver`, wait on its ID with
`multivac-rsi eval wait <ID> --timeout 30`, and read the baseline metrics. Submit your program with
`multivac-rsi eval submit-attempt --kind solver_program --path solver --async`, wait on the returned ID and
read `multivac-rsi eval last-result`. Later submissions need your own `--rationale` and
`--changed-surface solver`.

The primary metric is `mean_best_delta_e_2000`: per target, the lowest CIEDE2000 colour difference
over the plan's accepted samples, averaged over the split's targets. **Lower is better.** A target whose
plan has no accepted sample at all is infeasible and takes the configured infeasible score (120) in that
mean; `feasible_rate` is the fraction of targets with a feasible plan. The gate reports the split's
aggregate only, not per-target values. Per target, the checker also
computes, Host-side and never optimised, `success` (best `<= 1.0`), `convergence_iteration` (the 1-based index
of the first accepted sample at or under the threshold), `accepted_samples`, `rejected_proposals`,
`delta_e_series` and `upstream_reward` (AISLE's own gated 80/20 score). `upstream_reward` is not the
objective on purpose: it is 0 for every plan that has not yet reached 1.0, which is most plans early
on, and a metric that is 0 everywhere gives an improvement loop nothing to climb.

Each target's score is the **minimum** of up to twelve measurements, not their mean. An extremum has much wider
spread than an average over the same draws, and this checker is deterministic, so one fixed solver
reports one number and looks more precise than the design quality that number estimates. Before you
read a difference between two of your own designs as real, make one design stochastic over its seed
and measure the spread of its best-of-twelve. `development_records/04_BEST_OF_12_VARIANCE.md` gives
the reasoning.

There is no internet access and packages cannot be installed: the solver must be self-contained in the
solver directory (at most 64 MB, no links) and may use only the Python standard library. Do not look
for the Host-private instances, the frozen tree dump or the upstream benchmark repository. Follow the
configured stop policy and select a completed attempt with
`multivac-rsi eval request-final --attempt-id <ID>`; the platform then scores the baseline and the selected
solver on the held-out test split, whose target colours are disjoint from the gate's: the final number
measures whether your method transfers to colours it was not selected on. After each harness turn write `.rsi/agent_next.json` as
`{"prompt": "your next action"}` or `{"stop": true}`.
