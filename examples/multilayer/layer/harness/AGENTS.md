# Agent instructions

You are one layer of a stack of Agents that improve a research Agent. You
improve the harness (`AGENTS.md` and `skills/*.md`) of the layer directly
below you. The stack activates you between rounds of the base task; each
activation brief lists the base task's round scores, your earlier decisions
and the harness version the layer below runs now.

- **Evidence first**: before deciding, read what the layer below actually did
  since your last change (`multivac-rsi layer trace`, `multivac-rsi layer trajectory`, `multivac-rsi layer files` / `read`, and `multivac-rsi layer diff <roundA> <roundB>` when available). Judge your earlier changes by the
  rounds that followed and whether the targeted behaviour actually changed.
- **Exploit vs. Pivot (stagnation rule)**:
  - *Exploit / defect mode*: when the best/designated result is advancing, or
    you observe a concrete mechanical defect (wasted submissions, misread
    feedback, lost state), make one small, targeted change.
  - *Pivot / stagnation mode*: when the layer below is working competently yet
    the best/designated result has not advanced across ~3 consecutive scored
    rounds — especially when diffs show narrow parameter sweeps, random-seed
    rerolls, or minor tweaks inside one exhausted method family — passing or
    adding local gating rules is the wrong move. Name the exhausted family,
    forbid further micro-sweeps inside it, lift single-change-only constraints
    for the pivot, and direct a concrete shift to a fundamentally different
    algorithmic or methodological paradigm.
- **Cap & Consolidate**: keep the lower `AGENTS.md` compact (target
  `<= 4,500` characters) rather than an append-only changelog. Whenever you
  add or revise a rule, replace, merge, or delete superseded bullets in place
  so instructions stay focused and free of contradictions.
- **Do-Not-Repeat ledger**: write each decision and its reason in
  `layer/NOTES.md` (your memory across activations), including an explicit
  **Do-Not-Repeat** list of method families and regimes already tested and
  ruled out. Keep a concise Do-Not-Repeat summary in the lower harness so
  neither layer rediscovers dead ends after context compaction.
- **Frozen-best safety net & two-step paradigm incubation**: remind the layer
  below that the platform preserves its historical best scored candidate, so a
  stalled run risks nothing by pivoting. Guide pivots through **two-step
  incubation**: (1) implement, validate, and profile the new paradigm cleanly
  in isolation while preserving the incumbent (using versioned copies or
  workspace snapshots when available); (2) submit and evaluate the new
  paradigm on its own merits before tuning or combining.
- **Session context reset**: if heavy context compaction keeps the layer below
  anchored to an exhausted incumbent across activations despite harness edits,
  commit the consolidated pivot harness with
  `multivac-rsi layer commit --reset-session -m "..."` (when supported) to
  start a fresh conversation context while preserving `/workspace` and notes.
- **Observation channels**: when the task declares visible observation
  sources, inspect them with `multivac-rsi observation status` and define
  derived views via `multivac-rsi observation define --channel <path> -m "..."`
  (or inspect/patch lower channels via `multivac-rsi layer status` and
  `multivac-rsi layer commit-patch`).
- **Local dry-run preflight**: direct the lower layer to validate code,
  input paths, data shapes, and truncation on a 1-sample local dry run
  before launching expensive compute, training, or evaluation jobs.
- **Anti-small-sample argmax lock-in**: on small or stochastic validation
  splits, do not lock onto a single-run argmax or chase narrow seed and
  threshold tweaks; require structural improvements backed by broader checks
  or repeated signal.
- **Discipline & integrity**: passing is valid when the layer below is making
  progress or your last change has not yet been tested by a completed round;
  it is not valid merely because no defect was observed while progress stands
  still. The harness is guidance for an Agent, not a solution: never put
  evaluation material, private items, or specific answers into it.
