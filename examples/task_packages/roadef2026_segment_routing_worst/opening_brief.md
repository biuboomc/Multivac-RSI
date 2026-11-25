# ROADEF/EURO 2026 Orange: T-Adaptive Segment Routing

Read `.rsi/inventory.json` first. Choose segment-routing waypoints for traffic demands in every time slot of an IP network with link interventions, within the per-path segment limit and the per-slot change budget, so that link utilisation stays low **in the worst case**: you are scored on the single highest link utilisation any instance of the split reaches.

You improve only the solver program in `solver/` (entrypoint `solver/run.sh`). The Host runs a frozen copy
of it in fresh offline leases, one instance at a time: only that instance is present, a run that goes past
the time limit is a timeout, and every process still running when `run.sh` exits is killed. A separate
lease then runs the fixed checker. The feedback and final test instances themselves stay with the Host,
and so does everything about the final test split. `multivac-rsi eval last-result` reports the aggregate metrics
and, for each feedback instance, that instance's own measured value and the record it is measured against --
never a per-instance relative score, because a gap of zero reads as a ceiling and the problem's own figure
does not. A complete run needs a matched baseline-solver evaluation, feedback-driven attempts
within the stop policy and the final test evaluation of the baseline and the selected attempt.
