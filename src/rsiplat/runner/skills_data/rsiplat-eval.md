# Skill: rsiplat eval (optional)

Use this skill when you want Host-scored feedback during free exploration
inside the harness session. It is **not** mandatory every turn. Host does
not call eval for you.

Requires `RSI_AGENT_GATE`. Do **not** pass `profile_path` (Host binds an
explicit eval profile / broker — there is no silent stub-GPQA default).
Do **not** call `heval.*`, `eval.score`, or `eval.observe`.

```bash
rsiplat eval task-view
rsiplat eval submit-attempt --kind weights --path artifacts/ckpt-001 \
  --rationale "what changed" --changed-surface weights
rsiplat eval last-result
rsiplat eval submit-attempt --kind final_model --path artifacts/model-002 --async \
  --rationale "my chosen revision" --changed-surface weights
rsiplat eval attempt-status <attempt-id>
rsiplat eval wait <attempt-id> --timeout 30
rsiplat eval last-result
rsiplat eval request-final --attempt-id <attempt-id>
```

- `task-view` — hill-climb names only; no items, no sealed Host answers.
- `submit-attempt` — kind is declared by the task (including `final_model`), path is workroot-relative.
  For weights, `path` is a checkpoint directory the Host can load.
- `last-result` — projected aggregates + capability ok. No held answers, no stems.

`submit-attempt` may block while Host HEVAL runs. Wait for it; then
`last-result`.

An async submission returns a handle. Wait/status observes that same job;
an observation timeout does not cancel it or start another evaluation.
Read projected feedback yourself before choosing the next experiment.

Do **not** open HEVAL attempt dirs, sealed answer files, or other Host-only paths.
Do not search the Host home or shared FS for scores.
