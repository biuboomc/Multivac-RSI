# Research protocol

Read .rsi/inventory.json and `multivac-rsi eval task-view`. Each instance directory holds `instance.json` (official JSON instance); the solver
writes `solution.txt` with one `<intervention> <start>` line per intervention. The inventory gives the exact solver command line, time limit, CPU and memory per
instance and the checker command line.

Public development data is in `dev/instances/<id>/`, the checker in `dev/checker/` and reference
objectives in `dev/references.json`: the best objective found in the ROADEF/EURO 2020 challenge for each
instance, with 15 to 90 minutes per instance. Run the solver and checker yourself in your worker or in requested
`worker` leases, for example:

```
sh solver/run.sh dev/instances/A_01/instance.json scratch/A_01.txt 300
python3 dev/checker/score.py dev/instances/A_01 scratch/A_01.txt
```

The checker prints one JSON line with `feasible` and `objective`. Keep scratch output in `scratch/`.

First request `multivac-rsi eval submit-reference baseline-solver`, wait on its ID with
`multivac-rsi eval wait <ID> --timeout 30`, and read the baseline metrics. Submit your program with
`multivac-rsi eval submit-attempt --kind solver_program --path solver --async`, wait on the returned ID and
read `multivac-rsi eval last-result`. It reports the aggregate metrics and, in `per_item`, one row per
feedback instance: that instance's own measured value, the record it is measured against, whether it was
solved and how long it took. Use it to see *which* instances you are losing on -- there is no per-instance
relative score, because the problem's own figure is the one that does not read as a ceiling.
Later submissions need your own --rationale and --changed-surface solver.
The primary metric is `mean_gap`: mean per-instance relative gap (objective - reference) / |reference|, capped at 1; an infeasible, missing or timed-out solution scores 1. Lower is better; `feasible_rate` is reported alongside.

There is no internet access and packages cannot be installed: the solver must be self-contained in
`solver/` (at most 64 MB, no links) and may use only the task image (Python 3.12 with numpy). Do not look for the
Host-private instances or results. Follow the configured stop policy and select a completed attempt with
`multivac-rsi eval request-final --attempt-id <ID>`; the platform then scores the baseline and the selected
solver on the held-out test split. After each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} or {"stop":true}.
