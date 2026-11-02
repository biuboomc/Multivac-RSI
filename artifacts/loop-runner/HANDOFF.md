# Handoff: the first runs executed by the platform's own loop runner

Written before the first submit so that a job found running by somebody else can
be identified without this session. All three were submitted 2026-11-03 02:19
from HEAD 2694a4e7, one round each, with the held-out split switched off.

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
