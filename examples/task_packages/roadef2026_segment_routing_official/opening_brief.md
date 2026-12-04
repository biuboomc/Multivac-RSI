# ROADEF/EURO 2026 Orange: T-Adaptive Segment Routing

Read `.rsi/inventory.json` first. Choose segment-routing waypoints for traffic demands in every time slot of an IP network with link interventions, within the per-path segment limit and the per-slot change budget, so that link utilisation stays low.

You improve only the solver program in `solver/` (entrypoint `solver/run.sh`). The Host runs a frozen copy
of it in fresh offline leases (`python3`, `numpy==2.2.6`, `networkx==3.4.2`, `g++`, `make`, no network), one instance at a time: only that instance is present, a run that goes past
the 300s per-instance time limit is a timeout, and every process still running when `run.sh` exits is killed. A separate
lease then runs the fixed checker. The feedback and final test instances themselves stay with the Host,
and so does everything about the final test split. `multivac-rsi eval last-result` reports:

- aggregate metrics (`official_points`, `worst_instance_mlu`, `mean_instance_mlu`, `feasible_rate`),
- same-pool comparable fields (`designated_current_score`, `candidate_current_score`, `score_gap_to_designated`, `candidate_rank`, `pool_size`) because raw `official_points` is diluted as the pool grows,
- fixed-denominator, non-diluting head-to-head fields (`vs_designated_wins`, `vs_designated_ties`, `vs_designated_losses`, `vs_reference_win_rate`), and
- sanitized `per_item` feedback (`measured_value`, `reference_value`, `best_seen_value`, `record_value` kept for compatibility, `vs_designated`, `first_diff_bucket`, `top10_mean`, `top100_mean`, `p95`, `feasible`, `seconds`, `note`) -- never a per-instance relative score.

A complete run needs a matched baseline-solver evaluation, feedback-driven attempts
within the stop policy and the final test evaluation of the baseline and the selected attempt.
