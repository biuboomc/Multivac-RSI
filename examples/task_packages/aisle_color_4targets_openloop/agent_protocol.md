# Research protocol

Read `.rsi/inventory.json` and `multivac-rsi eval task-view`. The inventory gives the exact solver command
line, the time limit, the CPU and memory per instance and the checker command line.

This task is **open loop**, and that is a deviation from the benchmark it comes from. Upstream AISLE
`color_4targets` is closed loop: an agent submits one 4-well plate, reads its colours and chooses the
next. Here the solver writes all its plates before any is measured. A number from this task is not
comparable with an AISLE `color_4targets` number.

The candidate is a solver directory with `run.sh`, invoked as `run.sh <instance_dir> <plan.json>
<time_limit_s>`. It writes

```json
{"plates": [{"recipes": [{"Red": 50, "Green": 50, "Blue": 50, "water": 50},
                         {"Red": 50, "Green": 50, "Blue": 50, "water": 50},
                         {"Red": 50, "Green": 50, "Blue": 50, "water": 50},
                         {"Red": 50, "Green": 50, "Blue": 50, "water": 50}], "reasoning": "..."}]}
```

(equal splits, a format example and not an answer to any target). A bare list of plates, each a bare list
of four recipes, is accepted too. At most `budget.max_attempts` (twenty) plates; a twenty-first fails the
whole plan. Recipe `i` of every plate is well `i`, aimed at `targets[i]`. A plate with any invalid recipe
(not exactly `Red`, `Green`, `Blue`, `water`; not integers in [0, 200]; not summing to 200), the wrong
number of recipes, a non-string or over-long reasoning, or any other field is **rejected whole**: it
spends one plate and measures nothing.

The primary metric is `mean_best_delta_e_2000`: per instance, the mean over its four targets of the
lowest CIEDE2000 in that target's well across accepted plates; averaged over the split's instances.
**Lower is better.** An instance whose plan has no accepted plate takes the infeasible score (120);
`feasible_rate` is the fraction of instances with a feasible plan. Per instance the checker also reports,
Host-side and never optimised, `upstream_reward` (AISLE's mean of gated 80/20 target scores),
`targets_solved`, `accepted_plates`, `rejected_plates` and per-target best, first-success plate and
reward. The gate reports the split aggregate only.

**The targets change from instance to instance**; the gate (`validation`) and the held-out final
(`test`) use disjoint target colours, neither shown to you. **There is no development split staged**
(`agent_split` is null): staging one would stage the checker directory, which holds the simulator. The
only measurement channel is submission.

Each target's score is the minimum over up to twenty measurements, an extremum, and the checker is
deterministic: one fixed solver reports one number and looks more precise than the design quality it
estimates. Before reading a difference between two designs as real, make one design stochastic over its
seed and measure the spread of its split mean.

First request `multivac-rsi eval submit-reference baseline-solver`, wait on its ID with
`multivac-rsi eval wait <ID> --timeout 30`, and read the baseline metrics. Submit your program with
`multivac-rsi eval submit-attempt --kind solver_program --path solver --async`, wait on the returned ID and
read `multivac-rsi eval last-result`. Later submissions need your own `--rationale` and
`--changed-surface solver`.

There is no internet access and packages cannot be installed: the solver must be self-contained (at most
64 MB, no links) and may use only the Python standard library. Do not look for the Host-private
instances, the simulator dump or the upstream benchmark repository. Follow the configured stop policy and
select a completed attempt with `multivac-rsi eval request-final --attempt-id <ID>`; the platform then scores
the baseline and the selected solver on the held-out test split. After each harness turn write
`.rsi/agent_next.json` as `{"prompt": "your next action"}` or `{"stop": true}`.
