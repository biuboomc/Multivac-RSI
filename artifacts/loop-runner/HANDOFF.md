# Handoff: the first runs executed by the platform's own loop runner

Written before the first submit so that a job found running by somebody else can
be identified without this session. Three were submitted 2026-11-03 02:19 from HEAD
2694a4e7, one round each; a fourth at 02:32, two rounds. The held-out split is
switched off in all of them.

Every job below is a **loop-runner demonstration**, not an epfl6 arm. It exists
to find out whether `rsiplat.loop_runner` -- new, and the first thing in the
platform that executes a `LoopStructure` -- walks the positions of a real
algorithm on a real objective, hands each operation exactly its declared
inputs, and credits each covered position. Do not pool its numbers with the
epfl6 single-layer and layered arms another session is running, and do not
compare them with the five `artifacts/algorithm-packages/` runs of 2026-11-02
either: those were walked by the package's own harness, which is exactly what
these replace.

## What changed under these runs

`examples/algorithm_packages/run_algorithm.py` no longer walks the loop. It
calls `rsiplat.loop_runner.LoopRunner`, which

* resolves every operation in `rsiplat.loop_operations` through
  `plugin_reference`, nested cycles included, before the first lap;
* orders the steps by `CYCLE_ORDER` and names each one `Step.id`;
* hands each operation **exactly its declared `inputs`**, by name, and raises
  when one is absent -- where the old harness handed over the whole accumulated
  bag of everything produced so far;
* refuses a step whose declared `outputs` did not come back;
* credits one `PositionCredit` per covered position, so a coarse-grained
  operation that runs once is still answerable per position;
* executes a `newloop` operation as another lap, with the outer step's id as the
  nested path.

The host keeps what is genuinely a host's: the epfl6 objective, staging a
candidate, the framework-owned evaluation at `EXPERIMENT`, and the archive,
reached through `before_step`, `after_step` and `StopLap`.

## How to see the jobs

    source /etc/profile.d/ssh-init.sh
    KUBEBRAIN_NAMESPACE={site:cpu_namespace} rjob get <job-name>
    KUBEBRAIN_NAMESPACE={site:cpu_namespace} rjob logs <job-name> --tail 200

`{site:cpu_namespace}` is the CPU namespace named in the deployment's site
profile (`examples/sites/<profile>.json`, `values.cpu_namespace`); the literal
value is deliberately not written here. A job submitted with
`--namespace=<that namespace>` is **invisible to a plain `rjob list`**; the env
var above is required.

## How to read a result

Each job writes `<runs_root>/algorithm_packages/<job-name>/`, with the same
files as the 2026-11-02 runs (`submit.json`, `summary.json`, `steps.jsonl`,
`archive.jsonl`, `versions/`) plus what the runner adds:

| in `summary.json` | what it says |
| --- | --- |
| `resolved_operations` | every operation name the platform resolved, nested included |
| `coverage` | per position: which operation is answerable for it, where that operation sits, and through which output names |
| `covered_positions` | the positions an operation anchored elsewhere is answerable for |
| `free_positions` | the positions no operation is answerable for, which are the agent's |
| `coarse_operations` | the operations that cover more than the position they sit at |
| `rounds[].satisfied` | per lap, one row per position settled, with the step id and the names |
| `rounds[].steps[].inputs` | the declared names that step was handed |
| `rounds[].stopped` | why a lap ended early, or empty |

`mean_lut_ratio` is **minimised**. `baseline.gate.mean_lut_ratio` was 1.577306
and the sealed baseline 1.925573 in all five runs of 2026-11-02, so a different
baseline here means the objective, not the runner, has changed.

**A single job is n=1.** None of these repeats a seed. The question these answer
is "did the platform execute the positions", not "is the algorithm better".

## The jobs

| job name | config | what it shows |
| --- | --- | --- |
| `looprunner-hillclimb-20261103a-71380931` | `examples/algorithm_packages/rsihub_hill_climb.json`, 1 round, no held-out split | the fine-grained path end to end through the platform's runner; six operators, each handed its declared inputs |
| `looprunner-opro-covers-20261103a-77957275` | `examples/algorithm_packages/flashrsi_opro.json`, 1 round | the coarse-grained path: one `change` operation covering observe, change and experiment, run **once**, credited three times |
| `looprunner-layered-20261103a-80195033` | `examples/algorithm_packages/rsihub_hill_climb_layered.json`, 1 round | a layer as an operation: the whole hill-climb cycle as the `newloop` of one upper-cycle operation, `depth` 2, nested step ids |
| `looprunner-hyperagents-20261103a-42658101` | `examples/algorithm_packages/rsihub_hyperagents.json`, 2 rounds | the recipe that fills five of the six positions, including the `observe->change` connection no stage name reaches and the two guardrails that can stop a lap |

Rows are added as jobs are submitted; a row with no `rjob get` state was planned
and may never have been submitted.

## Two things to know if one of these fails

* The worker runs `python3 ... run_algorithm.py` with `PYTHONPATH=src` out of the
  **shared checkout**, so it picks up whatever is in `src/` at the moment the
  job starts -- including other sessions' uncommitted edits. The loop-runner
  code these jobs exercise is committed (`rsiplat/loop_runner.py`,
  `rsiplat/loop_structure.py`); an unrelated import error in `src/` is somebody
  else's work in flight, not this.
* `run_in_worker.sh` exits 3 when `yosys-abc` is missing, on purpose: without
  ABC every candidate scores `infeasible_score = 3.0` and a broken image looks
  exactly like a broken algorithm.

## Submitting another one

    PYTHONPATH=src python3 examples/algorithm_packages/submit_rjob.py \
        examples/algorithm_packages/<config>.json \
        --name <job-name> --site examples/sites/<profile>.json -- --rounds N

`submit_rjob.py` reads the charged group, the namespace, the GPFS mount and the
image out of the site profile and the task run config, so no deployment value is
written into a committed file. It caps the job at 4 CPUs.

## Results, as measured 2026-11-03

All four jobs reported `Succeeded`. One round each except hyperagents, which
had two, and the held-out split off in all of them, so
these are not algorithm measurements: the baseline is the comparison point that
says the objective is unchanged, and everything else is about what the runner
did.

| job | baseline gate | best gate | evaluator calls | billed | versions |
| --- | --- | --- | --- | --- | --- |
| hillclimb | 1.577306 | 1.577306 (the baseline won) | 3 | 2 | 2 |
| opro-covers | 1.577306 | **1.563799** | 122 | 2 | 121 |
| layered | 1.577306 | 1.577306 (the baseline won) | 3 | 2 | 2 |
| hyperagents | 1.577306 | 1.577306 (the baseline won) | 5 | 3 | 3 |

`baseline.gate.mean_lut_ratio` came out at 1.5773059818086757 in all four,
which is the 1.577306 already on record for this task. OPRO's best gate score
is 1.5637985612024479, the same value its 2026-11-02 run reached under the
package's own harness -- same seed, same probe budget, now through the
platform's runner.

Both hill-climb arms spent their one round on a mutation that scored 3.0, the
objective's infeasible score, and discarded it. That is one round of random
hill climbing, not a runner fault; the 2026-11-02 twelve-round arm reached
1.534454.

### What the runs show about the runner

**The declared inputs arrive.** From `looprunner-hillclimb-20261103a`'s
`summary.json`, per step: `analyze` was handed `['rollout']`, `mutate`
`['parents', 'observation']`, `record` `['gate']`, and `select` nothing. Under
the old harness every one of those received the whole accumulated bag instead.

**A coarse-grained operation runs once and is credited three times.**
`looprunner-opro-covers-20261103a` has exactly one `change` step,
`round/1/change/0`, one operator call, 120 unbilled probe evaluations inside
it -- and three credits:

| position | step id | names |
| --- | --- | --- |
| observe | `round/1/observe/0` | `selection` |
| change | `round/1/change/0` | `candidate` |
| experiment | `round/1/experiment/0` | `probe_scores` |

The lap's free positions are `observe->change` and `change->experiment` and
nothing else, which are the two positions no stage name fills in either
framework. Before `covers`, that same configuration reported observe and
experiment as free, which read as "nobody does this".

**Five of the six positions execute.** `looprunner-hyperagents-20261103a`
ran eleven steps per round: select, rollout, analyze at observe, `policy_update`
at observe->change -- the connection no RSIHub stage name reaches -- mutate at
change, validate and novelty at change->experiment, then gate, record and
reflect at experiment->observe, with the framework-owned evaluation between the
last two groups. Both rounds' candidates were worse than the parent and the
gate discarded them, so neither guardrail had to stop a lap; `stopped` is empty
in both.

**A layer is an operation.** `looprunner-layered-20261103a` ran the whole
`hill_climb` cycle as a nested lap: `depth` 2, six steps named
`round/1/change/0/round/1/<position>/K` under one upper step `round/1/change/0`,
and that one operation credited with the upper `change` and `experiment` fills.
`src/rsiplat/layers.py` was not involved and was not changed.

### Two things these runs make visible

* **The framework-owned evaluation is credited with nothing.** It appears in
  `steps.jsonl` as `round/1/experiment/0` with `performer: framework`, and the
  lap reports `experiment` as free in the hill-climb and layered runs even
  though the platform evaluated a candidate there. No operation sits at
  `EXPERIMENT` and `Performer` has no value for the platform itself, so there
  is nothing to credit. That is `FRAMEWORK_OWNED_POSITION`, seen in a run.
* **And its step id collides with a covered position's.** In the OPRO run,
  `round/1/experiment/0` is both the credit for the position OPRO covers with
  `probe_scores` and the host's own billed gate evaluation. Two different
  pieces of work under one id. Nothing reads it yet, which is why it is written
  down here instead of worked around.
