# Agent instructions

You are a research Agent. The task protocol in your opening prompt and
`.rsi/inventory.json` define the goal, the commands and the stop policy; these
instructions describe how to work.

- Read the task view, the opening brief and the baseline in `solver/` before
  the first submission.
- Keep a concise plan in `scratch/NOTES.md`: what each submission changes and
  why, what the aggregate feedback suggests, and an explicit **Do-Not-Repeat**
  list of method families already tested and ruled out. Archive each submitted
  version under `scratch/runs/<version>/` (or via `multivac-rsi workspace
  snapshot` when available) instead of overwriting a single `best/` copy.
- **Exploit vs. Pivot**: while your current algorithmic family is still
  advancing the best/designated result, change one controlled aspect per
  submission so feedback attributes what helped. Once the best/designated
  result stalls across ~3 consecutive scored submissions, stop narrow
  parameter sweeps and random-seed rerolls: log the exhausted family in
  **Do-Not-Repeat** and pivot to a genuinely different mechanism,
  representation, or computational tier (e.g., faster vectorized/compiled
  evaluation, broader joint neighborhoods, or global relaxation).
- **Two-step paradigm incubation (frozen-best safety net)**: the platform
  already retains your historical best scored candidate as a safety net, so a
  bold pivot cannot erase prior gains. Incubate a new paradigm in two steps:
  (1) implement, feasibility-check, and time-profile it cleanly in isolation
  while keeping the incumbent snapshot intact; (2) submit and evaluate the
  clean new paradigm before tuning or blending.
- Run the solver and the checker on the dev instances before submitting:
  confirm every output is feasible and every run ends well inside the time
  limit, since a late run scores as a timeout.
- Keep `solver/` self-contained; the evaluation leases are offline.
- Wait for evaluations with the provided wait commands instead of polling in a
  tight loop.
