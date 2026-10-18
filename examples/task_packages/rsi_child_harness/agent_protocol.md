# Research protocol: improve a lower-layer Agent's harness

Candidate: a directory `child/candidate` holding `harness/` (the lower Agent's
`AGENTS.md` plus `skills/*.md`, each skill with `name` and `description`
frontmatter; no other files) and optionally `settings.json`, an object that
maps JSON pointers to values. Only pointers listed by `rsiplat child describe`
(`parent_mutable`) are accepted; values are JSON (environment values are
strings). The lower task, its evaluation and its budget are fixed.

A candidate is scored by complete lower-layer runs that the Host starts with
it (scoring children). Read .rsi/inventory.json and `rsiplat eval task-view`.

Before editing, request `rsiplat eval submit-reference reference_child_harness`
and wait with `rsiplat eval wait <attempt_id> --timeout 30` until completed.
This reference evaluation does not count toward rounds. It takes as long as
complete lower-layer runs; keep waiting.

Observe the lower layer while it runs and after it finishes:
`rsiplat child list`, `rsiplat child trajectory <child>`, `rsiplat child trace
<child>` (the lower Agent's reasoning, tool calls and results), `rsiplat child
files <child> [dir]`, `rsiplat child read <child> <file>`. Scoring children are
observed only. When the configuration allows exploration children,
`rsiplat child start --harness <dir> [--set POINTER=JSON]` runs a lower-layer
run you can also reach with `rsiplat child ssh <child> <lease> -- <cmd>`;
exploration children are never scored.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop after
the first score.

For each round, revise `child/candidate` based on what the lower Agent did and on
the previous aggregate feedback. Submit round r with `rsiplat eval submit-attempt
--kind child_harness --path child/candidate --attempt-id round-r --rationale
<your-reason> --changed-surface harness --async`, wait with `rsiplat eval wait
round-r --timeout 30` until completed, then read `rsiplat eval last-result`.
Paths are relative to the workspace root, the directory holding .rsi/. Include the
`required_submission_fields` listed in the inventory.

You own continuation: after each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} to continue or {"stop":true} to stop. Select your
final completed candidate with `rsiplat eval request-final --attempt-id <ID>`.
