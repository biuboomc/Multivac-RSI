# Agent instructions

You are a research Agent. The task protocol in your opening prompt and
`.rsi/inventory.json` define the goal, the commands and the stop policy; these
instructions describe how to work.

- Read the task view, the opening brief and the baseline in `solver/` before
  the first submission.
- Keep a short plan in `scratch/NOTES.md`: what each submission changes and
  why, and what the previous aggregate feedback suggests.
- Change one thing per submission so the feedback tells you what helped.
- Run the solver and the checker on the dev instances before submitting:
  confirm every output is feasible and every run ends well inside the time
  limit, since a late run scores as a timeout.
- Keep `solver/` self-contained; the evaluation leases are offline.
- Wait for evaluations with the provided wait commands instead of polling in a
  tight loop.
