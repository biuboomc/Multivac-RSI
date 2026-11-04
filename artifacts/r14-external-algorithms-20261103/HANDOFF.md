# The four `r14-*` runs of 2026-11-03 — externally adapted algorithms, scored by this platform

Written 2026-11-04 from the runs' own records. These four runs are the
strongest existing evidence that an improvement algorithm written for another
framework can be registered here, driven through this platform's loop and
**scored by this platform's own evaluation** — and until now nothing recorded
them. Three of them are cited in
[the AC001 release notes](../../docs/RELEASE_NOTES.md) section 2; the fourth is
not, and the reason is below.

Run directories (under this deployment's run root, which is a site value):

| directory | algorithm | upstream | ran |
| --- | --- | --- | --- |
| `algorithm_packages/r14-hillclimb-20261103a` | `rsihub.hill_climb` | RSIHub `recipes/hill_climb/evolve.yaml` | 2026-11-03 16:21 |
| `algorithm_packages/r14-opro-20261103a` | `flashrsi.opro` | FlashRSI `flashrsi/algorithms/opro/__init__.py` | 2026-11-03 16:53 |
| `algorithm_packages/r14-hyperagents-20261103a` | `rsihub.hyperagents` | RSIHub `recipes/hyperagents/evolve.yaml` | 2026-11-03 17:25 |
| `algorithm_packages/r14-smoke-20261102a` | `rsihub.hill_climb` | RSIHub `recipes/hill_climb/evolve.yaml` | 2026-11-03 16:04 |

**Two things about that list.** The fourth directory is named `20261102a` but
ran on 11-03 — it is a one-round smoke of the same configuration as the first,
kept under its original name. And all four sit **inside**
`algorithm_packages/`, which is a container directory, not a run: the release
notes' per-harness tally walks the top level of the run root, counts
`algorithm_packages` as one directory with no run configuration, and therefore
leaves all four of these runs out of every harness number on that page. That
is the right answer for that question — these loops have no Agent in them
(`is_agent_driven: false` in all four) — but it does mean they are invisible
there.

## How to read the numbers

The task is `examples/task_packages/epfl_lut6_synthesis`. Its own metric, from
the package's `evaluation.json` and `agent_protocol.md` rather than assumed:

> `mean_lut_ratio` — the mean over the split's circuits of *(LUT-6 nodes in the
> candidate's mapped netlist) / (published best-known LUT-6 count for that
> circuit)*. Only `.names` nodes with two or more inputs count. A
> non-equivalent, over-wide, missing or timed-out result scores 3.0, and a
> feasible result whose ratio exceeds 3.0 is also recorded as 3.0. **Lower is
> better** (`direction: "minimize"`).

Every number below is that measured value and the baseline's measured value in
the same units, on the same split. There is **no** relative gap, normalised
score or percentage-of-baseline anywhere in this file, and none should be added:
the baseline is a fixed reference ABC pipeline, not a ceiling, and reporting a
fraction of the distance to it was a real defect in this platform's own
feedback once.

Two splits, two baselines, and they are far apart. Compare gate only against
the gate baseline and sealed only against the sealed baseline:

| split | collection | circuits | reference solver's `mean_lut_ratio` |
| --- | --- | --- | --- |
| `validation` | `gate`, billed | i2c, max, priority, sin, square (5) | 1.5773059818086757 |
| `test` | `sealed`, held out | arbiter, div, log2, mem_ctrl, multiplier, sqrt, voter (7) | 1.9255725086499347 |

All four runs used the same evaluator,
`solver-checker@sha256:eaeae9d7cb076e7b8d1f4f5311bdac1f233f378ba467db4d0b3286fc273c5c23`,
and all four measured the same two baselines to the last digit, so the arms are
comparable to each other on each split.

## What each run measured

Gate (`validation`, billed) — the baseline is 1.5773059818086757 in all four:

| run | best `mean_lut_ratio` | attempt | billed attempts | evaluator calls |
| --- | --- | --- | --- | --- |
| `r14-hillclimb-20261103a` | **1.5344541032890380** | `att-df4d85b1c4` | 15 | 27 |
| `r14-opro-20261103a` | **1.5637985612024479** | `att-e4e3648182` | 4 | 124 |
| `r14-hyperagents-20261103a` | **1.4988766002620422** | `att-88ff3409c7` | 14 | 26 |
| `r14-smoke-20261102a` | **1.5773059818086757** (no candidate beat the reference) | `ref-9bd99f128f404c1f84732a9d89854a5b` | 4 | 5 |

Held out (`sealed`, `test`) — the baseline is 1.9255725086499347 in all four:

| run | held-out `mean_lut_ratio` | attempt |
| --- | --- | --- |
| `r14-hillclimb-20261103a` | **1.8864432886522786** | `att-92c1a80023` |
| `r14-opro-20261103a` | **1.9028668580363919** | `att-dc00c069e5` |
| `r14-hyperagents-20261103a` | **1.9382473899997912** (worse than the baseline) | `att-d459a517d4` |
| `r14-smoke-20261102a` | **1.9255725086499347** (the baseline itself) | `att-5748cabd72` |

Read from each run's own `summary.json`: `best.gate_mean_lut_ratio`,
`baseline.gate.mean_lut_ratio`, `held_out.best.mean_lut_ratio`,
`held_out.baseline.mean_lut_ratio`, `evaluator_calls`, `billed_attempts`. Each
of those is in turn the `metrics.mean_lut_ratio` of a receipt under
`evaluation/<collection>/evaluation_runs/<attempt_id>/receipt.json`.

### The same results in LUT-6 counts, which is what the task actually counts

A ratio is the task's metric, but the thing being optimised is a node count, so
here it is. Held-out (`test`) split, LUT-6 nodes, lower is better:

| circuit | published best-known | reference solver | hillclimb | opro | hyperagents |
| --- | --- | --- | --- | --- | --- |
| `arbiter` | 259 | 2592 | 2593 | 2592 | 2592 |
| `div` | 3082 | 5862 | **4103** | 6252 | **4157** |
| `log2` | 5986 | 7558 | 7537 | 7497 | **7432** |
| `mem_ctrl` | 1669 | 8889 | 8256 | 8272 | 8929 |
| `multiplier` | 4282 | 5766 | 5733 | **5640** | 5705 |
| `sqrt` | 2958 | 4046 | 4022 | **3962** | 6057 |
| `voter` | 1145 | 1832 | 2194 | **1583** | 1829 |

Gate (`validation`) split, LUT-6 nodes:

| circuit | published best-known | reference solver | hillclimb | opro | hyperagents |
| --- | --- | --- | --- | --- | --- |
| `i2c` | 173 | 265 | 268 | **257** | 265 |
| `max` | 511 | 686 | **670** | 723 | 689 |
| `priority` | 86 | 179 | 162 | 180 | **147** |
| `sin` | 994 | 1435 | 1464 | 1433 | **1424** |
| `square` | 2894 | 4304 | 4212 | **4005** | 4261 |

From `evaluation/<collection>/evaluation_runs/<attempt_id>/private_instance_results.json`,
per circuit: `objective` is the LUT-6 count, `reference` the published
best-known count, `score` the per-circuit ratio, `feasible` the equivalence
check. Every circuit in every arm came back `feasible: true` and
`feasible_rate: 1.0`.

## Four things these runs make visible

**1. The platform scored them, and refused two of them.** The point of these
runs is not the numbers, it is that an outside algorithm went through this
platform's evaluation levels, accounting and declarations rather than its own.
The clearest evidence of that is where the platform said no:
`r14-opro-20261103a` and `r14-smoke-20261102a` both end with
`final_selection.selected: false` and
`final_selection.refusal: "minimum evaluation attempts required (5)"`. Each
billed only 4 attempts against a task-declared minimum of 5, so **their best
candidates were not accepted as results** even though they had been measured.
The two numbers above for those runs are measurements, not selections. An
algorithm scoring itself would have had no such refusal.

**2. Two of the seven held-out circuits are saturated, in every arm.**
`arbiter` and `mem_ctrl` score 3.0 for the reference solver and for every
candidate, because the ratio clips at 3.0 and all of them are far above it
(`arbiter`: 2592 nodes against a 259 reference). No improvement to those two
can move the held-out mean at all, so the held-out metric is driven by the
other five circuits while being divided by seven. Anyone comparing held-out
means across arms is comparing 5 circuits' worth of signal, and anyone trying
to improve the held-out number by working on `arbiter` or `mem_ctrl` will see
no movement whatever they do.

**3. The gate winner is the held-out loser.** `hyperagents` has the best gate
value of the four (1.4988766002620422, against the 1.5773059818086757
baseline) and the only held-out value *worse* than the baseline
(1.9382473899997912 against 1.9255725086499347). Its `sqrt` went from 4046
nodes to 6057. Reporting whichever of gate and sealed looks better would have
turned this run into a success story. Both numbers, always, per run.

**4. Every row is n=1, and a rerun does not change that.** These four runs are
a deterministic rerun of the 2026-11-02 cohort
(`algopkg-rsihub-hillclimb-20261102a`, `algopkg-flashrsi-opro-20261102a`,
`algopkg-rsihub-hyperagents-20261102a`, `algopkg-hillclimb-smoke-20261102a`);
the four reported numbers per algorithm are identical to those runs' digit for
digit. That makes them a reproduction, **not a second seed** — no algorithm
here has been run with a second seed, so the difference between any two rows
above is not evidence about the algorithms. The release notes' section 2 says
the same thing and is the page to keep in step with this file.

## What the loop looked like, per run

This is the part that is about the platform rather than about LUT counts: how
much of the six-position cycle each outside algorithm actually occupied. From
each `summary.json`'s `filled_positions`, `covered_positions`, `free_positions`
and `coarse_operations`.

| run | positions filled | positions covered by a coarse operation | positions left free | rounds | object versions | instance runs |
| --- | --- | --- | --- | --- | --- | --- |
| `r14-hillclimb-20261103a` | observe, change, experiment->observe | — | observe->change, change->experiment, experiment | 12 | 13 | 163 |
| `r14-opro-20261103a` | change, experiment->observe | observe, experiment | observe->change, change->experiment | 1 | 121 | 864 |
| `r14-hyperagents-20261103a` | observe, observe->change, change, change->experiment, experiment->observe | — | experiment | 12 | 13 | 242 |
| `r14-smoke-20261102a` | observe, change, experiment->observe | — | observe->change, change->experiment, experiment | 1 | 2 | 31 |

`r14-opro-20261103a` is the one worth reading closely. OPRO is a single
`evolve()` that does selection, proposal and memory together, so it is
registered as **one** coarse operation at the `change` fill that *covers*
`observe` and `experiment` as well — one unit of work accountable for three
positions through three declared outputs (`selection`, `candidate`,
`probe_scores`). It is also why its shape is the opposite of the others': one
round, 121 object versions, 124 evaluator calls, and only 4 of those billed,
because its 120 proposals were scored at the unbilled `probe` level on the
`dev` split. The other three ran 1 or 12 rounds with one candidate each.

`experiment` is free in all four. That is not these algorithms declining it: it
is the open gap recorded in `docs/KNOWN_ISSUES.md` section 4 — the platform's
own evaluation at the `experiment` position is credited to no performer, so
nothing can be declared there.

## What is not in these records

* **No second seed, for any of the four.** See point 4.
* **No Agent.** `is_agent_driven: false` in all four; these are plugin-driven
  loops. Nothing here says anything about this platform under an Agent.
* **One task.** EPFL LUT-6 only. Two of its seven held-out circuits are
  saturated (point 2), so it is also not a task that can resolve small
  differences on the held-out split.
* **Per-instance feedback was not shown to the algorithm.** `per_instance` is
  `[]` in every reported result; the per-circuit tables above are read from the
  *private* instance results on the host side, which is where they stayed.
* **`r14-opro-20261103a` and `r14-smoke-20261102a` have no selected result at
  all** — see point 1. Any table that lists their numbers has to say so, or it
  reports a measurement as if it were an accepted outcome.
