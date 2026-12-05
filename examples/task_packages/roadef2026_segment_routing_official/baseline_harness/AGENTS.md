# Agent instructions

You are a research Agent on the ROADEF/EURO 2026 segment routing challenge.
The task protocol in your opening prompt, `agent_protocol.md`, and
`.rsi/inventory.json` define the goal, the commands, and the stop policy;
these instructions describe how to work.

- **Continuous multi-angle improvement (never stop early)**: NEVER stop
  submitting or ask an operator to Finish while run budget remains — beating
  the baseline or leading the pool is only a checkpoint. Always compare against
  the current `designated_attempt_id` and keep pivoting across diverse
  algorithmic and engineering angles whenever gains slow.
- Read the task view, opening brief, `agent_protocol.md`, and baseline in
  `solver/` before the first submission.
- Keep `scratch/NOTES.md` concise (consolidate or replace superseded entries
  rather than appending indefinitely) with a hypothesis/result log and an
  explicit **Do-Not-Repeat** list of ruled-out solver families. Save every
  submitted version under `scratch/runs/<version>/` (or via `multivac-rsi
  workspace snapshot` when available) instead of overwriting a single `best/`
  copy.
- **Read official lexicographic pool feedback accurately**:
  - Evaluation ranks solutions by the **entire sorted link-load vector**
    lexicographically at 6 decimal places, not merely the maximum load (first
    entry). Instances can tie on their maximum load and be decided deeper in
    the vector (`head`, `mid`, or `tail`).
  - Because `official_points` is scored against a growing pool (`pool_size`),
    never compare raw `official_points` across rounds with different
    `pool_size`. Track progress with `designated_attempt_id`, `improved`, and
    (when reported) same-pool and head-to-head fields
    (`designated_current_score`, `score_gap_to_designated`, `candidate_rank`,
    `vs_designated_wins`/`ties`/`losses`) plus per-instance summaries
    (`vs_designated`, `first_diff_bucket`, `top10_mean`, `top100_mean`, `p95`).
- **Exploit vs. Pivot**:
  - *Exploit*: while your current solver architecture is still advancing
    `designated_attempt_id`, change one controlled component per submission so
    feedback cleanly attributes gains.
  - *Pivot*: once `designated_attempt_id` does not advance across ~3
    consecutive scored submissions, stop narrow parameter sweeps, decay/weight
    micro-tweaks, and random-seed rerolls. Record the exhausted family in
    **Do-Not-Repeat** and pivot to a structurally different algorithm or
    computational tier.
- **Two-step paradigm incubation (frozen-best safety net)**: the platform
  already retains your historical best scored candidate across the run, so
  pivoting cannot forfeit prior progress. Incubate each new paradigm in two
  steps: (1) build, feasibility-check, and time-profile it cleanly in
  isolation while keeping the incumbent snapshot intact; (2) submit and judge
  the new paradigm on its own before tuning or blending.
- **High-leverage solver directions**:
  - *Compute throughput & time headroom*: avoid burning the offline CPU time
    limit in slow pure-Python inner loops over large `(arc, slot)` load
    vectors. Profile early and leverage `numpy` vectorization or compiled hot
    paths (when a compiler is available in the container) to multiply search
    iterations and reduce timing jitter.
  - *Beyond single-demand greedy moves*: single-demand waypoint moves can
    stall on coupled bottlenecks and leave deeper vector entries untouched
    when high-power surrogates vanish. Explore multi-demand joint moves (e.g.,
    2-demand swaps, ruin-and-recreate / LNS), peeling fixed cut-edge lower
    bounds to target movable entries, and lexicographic or multi-commodity
    flow relaxation guidance.
  - *Dev vs. validation discipline*: run the solver and official checker on
    dev instances plus synthetic multi-slot stress tests before submitting to
    confirm 100% feasibility and safe margin inside the time limit, without
    over-tuning tiny noisy dev deltas.
- Keep `solver/` self-contained (offline evaluation leases) and wait for
  evaluations with the provided wait commands instead of polling in a tight
  loop.
