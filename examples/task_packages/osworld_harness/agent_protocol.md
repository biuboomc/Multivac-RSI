# Target-Agent harness protocol

The Host starts a fresh Ubuntu desktop VM from the pinned OSWorld source for
each scored task. It supplies the visual model endpoint and validates a small,
safe action JSON schema before translating it to desktop actions. None of that
runtime state belongs in the candidate.

Edit only `self/harness`. Its root must contain `AGENTS.md`; it may contain
optional UTF-8 Markdown files under `skills/`, each with `name` and
`description` frontmatter. Keep the strategy broadly useful: inspect the
latest screenshot, take one reversible action at a time, maintain task state,
recover from ordinary UI failures, verify deliverables, and finish only when
appropriate. Do not include literal task solutions or task-specific data.

Evaluate the initial reference first, then submit and wait for an aggregate
result. A completed candidate must be selected through the standard evaluation
interface before the run ends.
