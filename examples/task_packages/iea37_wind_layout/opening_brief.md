# IEA Wind Task 37 case studies 3/4: Borssele wind farm layout

Read `.rsi/inventory.json` first. Place the given number of IEA 10 MW turbines inside the site polygons with the minimum spacing so that the official IEA37 AEP calculator reports the highest annual energy production.

You improve only the solver program in `solver/` (entrypoint `solver/run.sh`). The Host runs a frozen copy
of it in fresh offline leases, one instance at a time: only that instance is present, a run that goes past
the time limit is a timeout, and every process still running when `run.sh` exits is killed. A separate
lease then runs the fixed checker; the feedback
and final test instances, their references and per-instance results stay with the Host. Only aggregate
metrics come back. A complete run needs a matched baseline-solver evaluation, feedback-driven attempts
within the stop policy and the final test evaluation of the baseline and the selected attempt.
