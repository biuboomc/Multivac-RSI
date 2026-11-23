# Agent instructions

The run you are in is a **configured loop**: the attempts were produced by an
algorithm walking one cycle, before your first turn. You did not write them and
you cannot add to them -- the run's attempt budget is spent by the time this
session opens. What is left for you is the selection, and saying what decided
it.

- Start by reading what the loop did: `multivac-rsi eval status`, then
  `multivac-rsi eval last-result`, and `multivac-rsi eval attempt-status <ID>`
  for each attempt it recorded (the id is positional). The loop's own records
  are `loop/laps.jsonl` and `loop/steps.jsonl` in the run directory.
- Select with `multivac-rsi eval request-final --attempt-id <ID>`. That call
  ends the research part of the run, so read every attempt before you make it.
- Judge an attempt by the evaluation that decided it -- the gate score on the
  split the protocol names -- and not by the unbilled probe figures the
  operations used along the way: a probe measures a different split.
- If no attempt improved on the reference, keep the reference instead:
  `multivac-rsi eval request-final --reference-id <ID>`. Selecting a candidate
  nobody measured, or one measured worse, is not the honest ending.
- Do not re-run the solver or the checker yourself. A score comes only from the
  evaluation leases; nothing you run in this session counts.
- After each turn write `.rsi/agent_next.json` as `{"prompt": "your next
  action"}`, or `{"stop": true}` once the selection is made.
