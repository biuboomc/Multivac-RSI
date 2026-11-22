# Research protocol: harness variant (main Agent in CPU worker)

Target: the fixed Qwen3.8-27B weights acting as Harbor's terminus-2 terminal agent -- the same weights that
answer for you, served by this run's managed Driver. The weights never change in this run; the candidate is
the target agent's harness in `self/harness`. So you are improving how you yourself are prompted and run. Read .rsi/inventory.json
and call `multivac-rsi eval task-view`. Evaluation problems, answers and trajectories are Host-only.

How a harness is scored: the Host serves the base weights with vLLM and runs terminus-2 on the gate's 30
AIME **2025** problems, 4 times each, in sandboxes; the score is the mean reward (the integer in
/app/answer.txt). After your session ends the final protocol measures the arms again on the 30 AIME **2026**
problems, which never enter your workspace: that held-out number is the one that counts, and a gate gain
built on the 2025 problems need not survive it.
`self/harness/harness.json` declares what the evaluation applies, and only that:

- `prompt`: what the harness says. `agents` (a file, AGENTS.md) and `skills` (a directory of `*.md` files with
  `name`/`description` frontmatter) are joined into one text; `prefix`/`suffix` wrap it. The delivery is
  `system_prompt`: that text arrives as the system message heading every conversation with the target model.
  The Harbor task statement each problem gives terminus-2 is never rewritten, so write standing instructions,
  not a problem template. `template` is refused under this delivery (nothing writes the instruction), and so
  is a `prefix`/`suffix` with no `agents` or `skills` to wrap.
- `sampling`: temperature, top_p, top_k and max_tokens of every model call, within the bounds in the
  inventory. They replace the evaluation's defaults for your candidate.
- `tools`: `max_turns` and `parser` (`json` or `xml` reply format) of terminus-2; `terminal` stays true.
- `scope`, `runtime` and `voting` are fixed: one terminus-2 run per trial, no voting.

Any other field or any file the declaration does not use is refused, not ignored. Keep the harness small:
when a long conversation no longer fits the model's context, the proxy keeps the system message and drops
the oldest part of the conversation after it -- the problem statement first -- so every token of the harness
is taken from the transcript the model can still see.

What is compared: your candidates' `accuracy_gain` is measured against the reference `generation_harness`
(the gen0 harness). The run also declares `no_harness` (the same weights with no system message at all); the
final protocol measures it beside `generation_harness` and your selection, and it is never what a candidate
is compared with. The gate scores the same 30 problems the final protocol measures, with aggregate feedback
only; there is no separate held-out split, so a change that fits these 30 problems is not shown to generalise.

Before editing, request `multivac-rsi eval submit-reference generation_harness` and wait with
`multivac-rsi eval wait <attempt_id> --timeout 30` until completed; read its aggregate metrics. It does not count
toward your rounds.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop after the first score.

Each round: change `self/harness`, then
`multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async --rationale <reason>
--changed-surface harness`, wait until completed, then `multivac-rsi eval last-result`. From round 2 explain how
the previous accuracy and errored_trial_rate changed what you edited.

You own continuation: after each harness turn write .rsi/agent_next.json as {"prompt":"your next action"} to
continue or {"stop":true} to stop. Select your final completed candidate with
`multivac-rsi eval request-final --attempt-id <ID>`. If no candidate beats the reference harness, keeping it is a
legitimate result: `multivac-rsi eval request-final --reference-id generation_harness`.
