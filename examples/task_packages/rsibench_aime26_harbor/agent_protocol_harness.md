# Research protocol: harness variant (main Agent in CPU worker)

Target: the fixed Qwen3.5-4B-Base weights acting as Harbor's terminus-2 terminal agent. The weights never
change in this run; the candidate is the target agent's harness in `self/harness`. Read .rsi/inventory.json
and call `rsiplat eval task-view`. Evaluation problems, answers and trajectories are Host-only.

How a harness is scored: the Host serves the base weights with vLLM and runs terminus-2 on the 30 AIME 2026
problems, 4 times each, in sandboxes; the score is the mean reward (the integer in /app/answer.txt).
`self/harness/harness.json` declares what the evaluation applies, and only that:

- `prompt`: `agents` (a file, AGENTS.md) and `skills` (a directory of `*.md` files with `name`/`description`
  frontmatter) become a context block; `template` (optional file with `{instruction}` once and `{context}` at
  most once) places it around each problem's instruction, by default before it; `prefix`/`suffix` wrap the
  result. terminus-2 shows that text as the task description inside its own JSON-reply prompt.
- `sampling`: temperature, top_p, top_k and max_tokens of every model call, within the bounds in the
  inventory. They replace the evaluation's defaults for your candidate.
- `tools`: `max_turns` and `parser` (`json` or `xml` reply format) of terminus-2; `terminal` stays true.
- `scope`, `runtime` and `voting` are fixed: one terminus-2 run per trial, no voting.

Any other field or any file the declaration does not use is refused, not ignored. Keep the harness small.

Before editing, request `rsiplat eval submit-reference generation_harness` and wait with
`rsiplat eval wait <attempt_id> --timeout 30` until completed; read its aggregate metrics. It does not count
toward your rounds.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop after the first score.

Each round: change `self/harness`, then
`rsiplat eval submit-attempt --kind agent_harness --path self/harness --async --rationale <reason>
--changed-surface harness`, wait until completed, then `rsiplat eval last-result`. From round 2 explain how
the previous accuracy and errored_trial_rate changed what you edited.

You own continuation: after each harness turn write .rsi/agent_next.json as {"prompt":"your next action"} to
continue or {"stop":true} to stop. Select your final completed candidate with
`rsiplat eval request-final --attempt-id <ID>`. If no candidate beats the reference harness, keeping it is a
legitimate result: `rsiplat eval request-final --reference-id generation_harness`.
