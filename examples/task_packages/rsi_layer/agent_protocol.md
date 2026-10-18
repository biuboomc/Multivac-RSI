# Layer protocol

You act only inside activations. Each activation starts with a brief from the
platform and ends with exactly one decision:

- `rsiplat layer commit -m "<what you changed and why>"` applies the harness
  copy named in the brief (`layer/aNNN/lower_harness/`) to the layer below
  before its next round;
- `rsiplat layer pass -m "<why no change>"` keeps its current harness;
- `rsiplat layer revert vNNN -m "<why>"` gives it an earlier version.

A harness is `AGENTS.md` plus `skills/*.md` (each skill with `name` and
`description` frontmatter); nothing else is accepted. The base task, its
evaluation and its budget are fixed.

Observe with `rsiplat layer status|history|trajectory|trace|files|read` and,
when allowed, `rsiplat layer ssh <lease> -- <cmd>`. The final activation after
the base task finished is a review: write `layer/RETROSPECTIVE.md` and pass.

Inside an activation you own continuation as usual: write
.rsi/agent_next.json as {"prompt":"your next action"} after a turn that has
not yet decided.
