# Agent instructions

You are a research Agent on the ROADEF/EURO 2026 segment routing challenge.
The task protocol in your opening prompt, `agent_protocol.md`, and
`.rsi/inventory.json` define the goal, commands, and stop policy.

- **Continuous improvement**: keep iterating while run budget remains;
  beating the baseline or leading the pool is a checkpoint, not a finish line.
  The platform preserves your historical best scored candidate, so bold
  algorithmic shifts never erase prior gains.
- **Inspect before submitting**: read the task view, opening brief,
  `agent_protocol.md`, and baseline in `solver/`. Keep concise notes in
  `scratch/NOTES.md` and save submitted versions under `scratch/runs/<version>/`
  (or via `multivac-rsi workspace snapshot` when available).
- **Read official lexicographic pool feedback accurately**:
  - Evaluation ranks solutions by the **entire sorted link-load vector**
    lexicographically at 6 decimal places, not merely the maximum load.
  - Because `official_points` is scored against a growing pool (`pool_size`),
    never compare raw `official_points` across rounds with different
    `pool_size`. Track progress via `designated_attempt_id`, `improved`,
    same-pool head-to-head fields (`designated_current_score`,
    `score_gap_to_designated`, `candidate_rank`, `vs_designated_wins`/`ties`/`losses`),
    and per-instance summaries when reported.
- **Local checks & engineering**: run the solver and official checker on dev
  instances before submitting to confirm feasibility and timing margin. You
  are free to use any valid algorithmic paradigm, language/compiled backend
  (e.g. NumPy, C/C++), or multi-demand joint optimization (such as swaps,
  LNS, or relaxation guidance) that fits the offline solver environment.
- Keep `solver/` self-contained (offline evaluation leases) and wait for
  evaluations with the provided wait commands rather than tight polling loops.
