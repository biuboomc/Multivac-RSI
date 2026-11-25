# Research protocol

Read .rsi/inventory.json and `multivac-rsi eval task-view`. Each instance directory holds `net.json`, `tm.json`, `scenario.json` (official instance files); the solver
writes `srpaths.json` as `{"srpaths": [{"d": demand, "t": slot, "w": [waypoints]}]}`. The inventory gives the exact solver command line, time limit, CPU and memory per
instance and the checker command line.

Public development data is in `dev/instances/<id>/`, the checker in `dev/checker/` and reference
objectives in `dev/references.json`. Run the solver and checker yourself in your worker or in requested
`worker` leases, for example:

```
sh solver/run.sh dev/instances/setA-01/net.json dev/instances/setA-01/tm.json dev/instances/setA-01/scenario.json scratch/setA-01.json
python3 dev/checker/score.py dev/instances/setA-01 scratch/setA-01.json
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
The primary metric is `worst_instance_mlu`: the highest, over every instance in the split, of that instance's maximum link utilisation over all slots -- the problem's own figure, not a gap to any reference. An instance the official checker rejects, or that times out or writes nothing, scores 2.0, which is worse than any feasible answer, so one such instance makes the whole attempt the worst it can be. Only the worst instance moves this number: improving nine instances and leaving the tenth where it was changes nothing. `mean_instance_mlu` (the mean over the same per-instance figures) is reported beside it and is never optimised, so you can tell "everything improved" from "one case moved"; per-instance values are in `eval last-result`, and the instance to look at is the one with the highest value. The time limit reaches the solver through RSI_TIME_LIMIT_S. Lower is better; `feasible_rate` is reported alongside.

There is no internet access and packages cannot be installed: the solver must be self-contained in
`solver/` (at most 64 MB, no links) and may use only the task image (Python 3.12 with numpy and networkx, g++ and make). Do not look for the
Host-private instances or results. Follow the configured stop policy and select a completed attempt with
`multivac-rsi eval request-final --attempt-id <ID>`; the platform then scores the baseline and the selected
solver on the held-out test split. After each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} or {"stop":true}.
