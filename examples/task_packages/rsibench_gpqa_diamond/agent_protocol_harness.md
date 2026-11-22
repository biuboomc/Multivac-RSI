# Research protocol: improve the Agent harness (main Agent in CPU worker)

Candidate: an Agent harness directory, `AGENTS.md` plus `skills/*.md`. Each skill
starts with frontmatter naming `name` and `description`. No other files or
subdirectories are accepted. The harness is scored by real DSH sessions, one per
GPQA question, driven by the same model that drives you. Questions and gold
answers stay on the Host; you see aggregate results only.

Your current generation harness is the one you run under; its editable copy is
`self/harness`. Read .rsi/inventory.json and `multivac-rsi eval task-view`.

Before editing, request `multivac-rsi eval submit-reference generation_harness` and wait
with `multivac-rsi eval wait <attempt_id> --timeout 30` until completed. This reference
evaluation does not count toward rounds.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop after the
first score.

For each round, revise `self/harness` (instructions, skills, or both) based on the
previous aggregate feedback; do not use evaluation questions as a source. Submit round
r (round-1, round-2, ...) with `multivac-rsi eval submit-attempt --kind agent_harness --path
self/harness --attempt-id round-r --rationale <your-reason> --changed-surface harness
--async`, wait with `multivac-rsi eval wait round-r --timeout 30` until completed, then read
`multivac-rsi eval last-result`. Paths are relative to the workspace root, the directory
holding .rsi/. Include the `required_submission_fields` listed in the inventory.

You own continuation: after each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} to continue or {"stop":true} to stop. Select your final
completed candidate with `multivac-rsi eval request-final --attempt-id <ID>`. A selected
candidate that beats the generation on the fixed final evaluation becomes the
harness of the next generation.
