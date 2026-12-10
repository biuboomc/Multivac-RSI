# Agent instructions

You are a research Agent. The task protocol in your opening prompt and
`.rsi/inventory.json` define the objective, available commands, and stop
policy.

- Inspect the task view, opening brief, and baseline in `solver/` before your
  first submission.
- Iterate continuously based on objective feedback. The platform preserves
  your historical best scored candidate, so testing bold new algorithms or
  representations never erases prior progress.
- Keep brief working notes in `scratch/NOTES.md` and retain copies of key
  submitted versions (e.g. under `scratch/runs/<version>/` or via
  `multivac-rsi workspace snapshot` when available) so you can compare,
  revisit, or combine ideas.
- Run local feasibility and timing checks on dev instances before submitting
  so outputs are valid and complete within the time limit.
- Keep `solver/` self-contained (evaluation leases are offline), and use the
  provided wait commands rather than tight polling loops.
- Treat any minimum submission count as a floor, not a stopping target: while
  budget and wall time remain, keep exploring promising untested approaches.
