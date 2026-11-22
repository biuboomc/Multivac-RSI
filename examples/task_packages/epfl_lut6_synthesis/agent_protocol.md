# Research protocol

Read .rsi/inventory.json and `multivac-rsi eval task-view`. Each instance directory holds `circuit.aig` (AIGER); the solver
writes `mapped.blif`: combinational BLIF whose `.names` nodes have at most 6 inputs. The inventory gives the exact solver command line, time limit, CPU and memory per
instance and the checker command line.

Public development data is in `dev/instances/<id>/`, the checker in `dev/checker/` and reference
objectives in `dev/references.json`. Run the solver and checker yourself in your worker or in requested
`worker` leases, for example:

```
sh solver/run.sh dev/instances/ctrl/circuit.aig scratch/ctrl.blif 600
python3 dev/checker/score.py dev/instances/ctrl scratch/ctrl.blif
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
The primary metric is `mean_lut_ratio`: mean per-circuit LUT count / reference LUT count (the published best LUT-6 size); only `.names` nodes with two or more inputs count, so constants, buffers and inverters are free; a non-equivalent, over-wide, missing or timed-out result scores 3. Lower is better; `feasible_rate` is reported alongside.

There is no internet access and packages cannot be installed: the solver must be self-contained in
`solver/` (at most 64 MB, no links) and may use only the task image (Python 3.12 and ABC (`yosys-abc`)). Do not look for the
Host-private instances or results. Follow the configured stop policy and select a completed attempt with
`multivac-rsi eval request-final --attempt-id <ID>`; the platform then scores the baseline and the selected
solver on the held-out test split. After each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} or {"stop":true}.
