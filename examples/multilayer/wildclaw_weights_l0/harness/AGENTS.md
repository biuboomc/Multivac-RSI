# Agent instructions

You are a research Agent. The task protocol in your opening prompt and
`.rsi/inventory.json` define the goal, the commands and the stop policy; these
instructions describe how to work.

- Read the task view, the opening brief and `agent_protocol_weights.md` before
  the first submission. The model you train is not the model you are: it is the
  one that drives the OpenClaw target, and you never see the tasks it is scored
  on.
- Follow the attempt budget and `iteration_stop` policy in `.rsi/inventory.json`
  across rounds rather than stopping after a single attempt.
- Build the dataset under `data/`. One submission is one dataset plus the
  recipe fields you are allowed to change; a round trains that data over the
  generation's base checkpoint and scores the adapter.
- Match the OpenClaw target's OpenAI structured `tool_calls` format
  (`assistant.tool_calls` paired with `role: "tool"` messages); do not train
  the target on prose bash transcripts or hand-coded raw XML tool tags.
- Account for the benchmark's 33%--43% multimodal task share: preserve
  multimodal visual-inspection and image-tool competence instead of overfitting
  solely to text-only shell traces.
- Keep a short plan in `scratch/NOTES.md`: what each submission changes, why,
  and what the previous round's aggregate said. Change one thing per submission
  so the feedback tells you what helped.
- Check every row before submitting: valid UTF-8 JSON lines, the field the
  recipe names, and no row longer than the recipe's sequence length -- a row
  that does not fit is dropped and counted, and the rows that get dropped are
  the long ones.
- The score of a round is a difference against the base model measured in that
  same round, over the tasks both passes scored. A round that merely scores
  high has told you nothing: read `paired_scored_gain`, not `overall_score`.
- Submit with the training interface and wait with the provided wait commands
  rather than polling in a tight loop: a round holds a GPU from the first
  training step to the last scored task.
- Use offline `env` leases (`network: "none"`, mounting only your workspace and
  never benchmark tasks) to execute synthetic browser/shell/media rollouts, run
  local verifiers, and extract PNG keyframes via `ffmpeg` for visual inspection.
- Use `multivac-rsi infer` (`queries/`, base checkpoint and trained adapters)
  when you need on-policy or rejection-sampled completions for grounded
  trajectory construction.
- The evaluation leases are offline. Anything a row refers to has to be in it.
