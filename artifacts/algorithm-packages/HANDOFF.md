# Handoff: outside-algorithm registration runs on epfl6

Written before the first submit so that a job found running by somebody else can
be identified without this session. Every job below is an **algorithm
registration probe**, not an epfl6 arm: it exists to find out whether rsiplat's
loop/object/level/declaration machinery carries an algorithm written against
somebody else's shape. Do not pool its numbers with the epfl6 single-layer and
layered arms another session is running.

## How to see the jobs

    source /etc/profile.d/ssh-init.sh
    KUBEBRAIN_NAMESPACE={site:cpu_namespace} rjob get <job-name>
    KUBEBRAIN_NAMESPACE={site:cpu_namespace} rjob logs <job-name> --tail 200

`{site:cpu_namespace}` is the CPU namespace named in the deployment's site
profile (`examples/sites/<profile>.json`, `values.cpu_namespace`); the literal
value is deliberately not written here.

A job submitted with `--namespace=<that namespace>` is **invisible to a plain
`rjob list`**; the env var above is required.

## How to read a result

Each job writes a run directory on shared storage, named after the job:

    <runs_root>/algorithm_packages/<job-name>/

| file | what it holds |
| --- | --- |
| `submit.json` | job name, config, passthrough args — written at submit time |
| `summary.json` | the whole run: structure, declarations, every round, `best`, `held_out` |
| `steps.jsonl` | one line per loop step, as the step id the platform rendered |
| `archive.jsonl` | the RSIHub-shaped archive the `record` operator appends |
| `versions/` | the `improvement_object.VersionLedger` for the run |

The headline numbers are in `summary.json`:

* `baseline.gate.mean_lut_ratio` — generation zero, the task package's own
  `baseline/run.sh`, scored on the gate split.
* `best.gate_mean_lut_ratio` — the best accepted candidate on the gate split.
* `held_out.baseline.mean_lut_ratio` and `held_out.best.mean_lut_ratio` — the
  same two on the sealed `test` split, which no operator may read.

`mean_lut_ratio` is **minimised** (lower is better). The comparison point from
an earlier four-layer epfl6 run is 1.9256 -> 1.4008 on the held-out split.

**A single job is n=1.** None of these runs repeats a seed, so a difference
between two of them is not evidence of an effect.

## The jobs

| job name | algorithm | config | what it stresses |
| --- | --- | --- | --- |
| `algopkg-hillclimb-smoke-20261102a-78982044` | RSIHub `hill_climb`, 1 round, no held-out split | `examples/algorithm_packages/rsihub_hill_climb.json` | the whole path end to end, cheaply; also proves `yosys-abc` exists in the worker image |
| `algopkg-rsihub-hillclimb-20261102a-10357885` | RSIHub `hill_climb`, 12 rounds | same | all five required RSIHub stages + `analyze`; the control condition |
| `algopkg-flashrsi-opro-20261102a-16658725` | FlashRSI OPRO | `examples/algorithm_packages/flashrsi_opro.json` | one monolithic operator, and a large unbilled probe-level evaluation volume |
| `algopkg-rsihub-hyperagents-20261102a-23475864` | RSIHub `hyperagents` | `examples/algorithm_packages/rsihub_hyperagents.json` | several candidates per round, a judge/validate stage, and a second improvement object (the loop's own operator policy) |

| `algopkg-table-positions-20261102a-6340388` | RSIHub `hill_climb`, 3 rounds, placed by the platform's own RSIHUB_STAGE_POSITIONS | `examples/algorithm_packages/rsihub_hill_climb_table_positions.json` | the mapping table itself: stage-named, so `loop_structure.from_stages` chooses every position |
Rows are added as jobs are submitted; a row with no `rjob get` state was planned
and may never have been submitted.

## Why these run in a worker at all

The control host has no ABC. Every epfl6 candidate *is* an ABC command script,
and the checker proves equivalence with ABC `cec`, so the objective cannot be
evaluated on the control host at all. The worker image is the one
`examples/run_configs/epfl_lut6_synthesis_configured.json` pins for its
evaluator workers, so a candidate scored here is scored by the same ABC build
as a candidate scored by a platform run. `run_in_worker.sh` refuses to start
when `yosys-abc` is missing, because without it every candidate scores
`infeasible_score = 3.0` and a broken image looks exactly like a bad algorithm.

## Results, as measured 2026-11-02

All five jobs ran to completion. `mean_lut_ratio` is minimised. The sealed
split is `test`, which no operator may read; the gate split is `validation`.

| algorithm | gate: baseline -> best | sealed: baseline -> best | evaluator calls | billed |
| --- | --- | --- | --- | --- |
| RSIHub `hill_climb` | 1.577306 -> 1.534454 | 1.925573 -> **1.886443** | 27 | 15 |
| FlashRSI OPRO | 1.577306 -> 1.563799 | 1.925573 -> **1.902867** | 124 | 4 |
| RSIHub `hyperagents` | 1.577306 -> 1.498877 | 1.925573 -> **1.938247** | 26 | 14 |

**Every row is n=1.** No seed is repeated, so no difference between two rows is
evidence of an effect, and none of these is comparable with the 1.9256 -> 1.4008
of the earlier four-layer run, which had a different budget and an agent in the
loop.

Two things in the table are worth more than the numbers:

* The sealed baseline came out at **1.925573** in all five runs, which is the
  1.9256 already on record for this task. The objective here shells out to the
  package's own `checker/score.py`, so that agreement says the harness measures
  the task's own metric and not a re-implementation of it.
* `hyperagents` has the **best** gate score and the **worst** sealed score --
  the only arm that ended up worse than the baseline on held-out data. It is
  also the only arm whose gate operator carries a tolerance (0.02 against
  `hill_climb`'s 0.0), so it accepted candidates slightly worse than their
  parent. One run proves nothing; it is the right thing to look at first if
  anyone repeats this with seeds.

OPRO's row is the one that exercised the level machinery: 124 evaluator calls
of which **4 were billed**, against a task declaring `max_attempts: 15`. The
other 120 were probe-level evaluations on the train split.

### The mapping-table control

`algopkg-table-positions-20261102a-6340388` ran the same recipe with every
stage placed by `loop_structure.RSIHUB_STAGE_POSITIONS` instead of by hand. It
succeeded, exit 0, no warning -- and in all three rounds `analyze` produced an
empty `feedback` and `mutate` recorded `evidence: none`, because the table
schedules `analyze` (which declares `inputs=['rollout']`) two steps before
`rollout` produces it. Compare the hand-placed arm, where the same mutate step
recorded `evidence: cavlc: 112 LUTs vs best-known 46, ratio 2.4348 ...`.

## Submitting another one

    PYTHONPATH=src python3 examples/algorithm_packages/submit_rjob.py \
        examples/algorithm_packages/<config>.json \
        --name <job-name> --site examples/sites/<profile>.json [--rounds N]

`submit_rjob.py` reads the charged group, the namespace, the GPFS mount and the
image out of the site profile and the task run config, so no deployment value
is written into a committed file. It caps the job at 4 CPUs.
