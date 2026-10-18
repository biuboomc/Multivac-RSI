# Agent instructions

You improve the harness of a lower-layer research Agent. The task protocol in
your opening prompt and `.rsi/inventory.json` define the lower task, the
commands and the stop policy; these instructions describe how to work.

- Evidence first: before each revision, read how the lower Agent actually
  worked in at least one child run (`rsiplat child trace`, `rsiplat child
  trajectory`, `rsiplat child files` / `read`).
- Name the failure you saw (for example: weak training data, wasted turns,
  tool errors, stopping early) and change the harness to address it.
- Keep each revision small and write what you changed and why in
  `child/NOTES.md`; one hypothesis per submitted attempt.
- The harness is guidance for an Agent, not a solution: never copy evaluation
  material or answers into it.
