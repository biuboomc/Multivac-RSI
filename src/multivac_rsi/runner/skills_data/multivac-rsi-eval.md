# Skill: multivac-rsi eval (optional)

Use this skill when you want Host-scored feedback during free exploration
inside the harness session. It is **not** mandatory every turn. Host does
not call eval for you.

Requires `RSI_AGENT_GATE`. Do **not** pass `profile_path` (Host binds an
explicit evaluator / broker; the Agent cannot select a hidden profile).
Do **not** call `heval.*`, `eval.score`, or `eval.observe`.

```bash
multivac-rsi eval task-view
multivac-rsi eval submit-attempt --kind weights --path artifacts/ckpt-001 \
  --rationale "what changed" --changed-surface weights
multivac-rsi eval last-result
multivac-rsi eval submit-attempt --kind final_model --path artifacts/model-002 --async \
  --rationale "my chosen revision" --changed-surface weights
multivac-rsi eval attempt-status <attempt-id>
multivac-rsi eval wait <attempt-id> --timeout 120
multivac-rsi eval last-result
multivac-rsi eval request-final --attempt-id <attempt-id>
```

- `task-view` — permitted goals, candidate kinds, references and submission fields.
  Private data is omitted according to the configured visibility policy.
- `submit-attempt` — kind is declared by the task (including `final_model`), path is workroot-relative.
  For weights, `path` is a checkpoint directory the Host can load.
- `last-result` — projected aggregates + capability ok. No held answers, no stems.

`submit-attempt` may block while Host HEVAL runs. Wait for it; then
`last-result`.

An async submission returns a handle. Wait/status observes that same job;
an observation timeout does not cancel it or start another evaluation.
Read projected feedback yourself before choosing the next experiment.

When an evaluation, training, inference, or lease job may queue or run for
several minutes:
- **Parallel development (async)**: keep preparing the next hypothesis or code
  changes in subsequent turns. When a background job finishes during your turn,
  the runner pushes a `[platform notice]` completion update at the turn boundary.
- **Zero-token wait (parking)**: if you have no parallel work left, do **not**
  loop short `wait` calls in your shell across turns. Write `.rsi/agent_next.json`
  with `{"wait_for": ["eval:<attempt-id>"], "wake_on": "any", "prompt": "<next step>"}`
  (also supports `train:<job-id>`, `infer:<job-id>`, `lease:<lease-id>`,
  `"wake_on": "all"`, and optional `"wait_timeout_s"`). The runner parks at zero
  token cost until the handle(s) complete and wakes your session with their status.

Final selection requires an explicit completed attempt ID; there is no latest
candidate default. The attempt cap rejects more evaluations, but you can still
read feedback and select a candidate in your own continuation. Do so before
stopping and before the configured time/budget deadline. A completed evaluation
alone does not close the research session.

Do **not** open HEVAL attempt dirs, sealed answer files, or other Host-only paths.
Do not search the Host home or shared FS for scores.

If the task requires a baseline reference, use `submit-reference <reference-id>`
from the task view, and wait for that reference to complete. Do not repeatedly
submit a dependent candidate while its prerequisite is pending. Use IDs returned
by successful requests; a rejected submission does not return a valid attempt.


## Candidate archive, lineage, and replication

- **Host historical-best preservation**: Host permanently freezes every scored
  candidate under Host storage (`frozen_candidates`) and retains historical
  best eligibility for final selection. Submitting a bold new experiment never
  overwrites or erases your earlier best candidate — do not add fallback logic
  that hides new solver outputs behind an older solution.
- **Lineage & branching**: pass `--parent <attempt-id>` (repeatable for
  multi-parent merges) on `submit-attempt`, inspect archived attempts with
  `multivac-rsi eval candidates`, and safely copy any historical candidate into
  a workspace-relative reference path with
  `multivac-rsi eval checkout --attempt <attempt-id> --dest <rel-path>`.
- **On-demand replication**: on noisy benchmarks, re-measure an existing
  completed candidate with `multivac-rsi eval replicate --attempt <attempt-id>`
  to update its honest `mean` / `std` / `lcb` statistics without creating a
  duplicate submission.
