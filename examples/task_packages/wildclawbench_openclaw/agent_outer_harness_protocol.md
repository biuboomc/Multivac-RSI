# Outer-harness RSI Agent protocol

Your research object is the outer DSH profile at `self/harness`, not the
OpenClaw target harness directly. The profile must contain `AGENTS.md` and may
contain flat `skills/<name>.md` files with skill frontmatter.

The Host has already fixed the inner OpenClaw seed and the WildClawBench task
selection. For every candidate you submit, it will create a fresh downstream
DSH builder under your outer profile; that builder edits a fresh copy of the
inner seed once, and then the Host scores the resulting target harness on the
same Host-bound task profile. You cannot and should not edit the inner seed,
task data, evaluator code, provider configuration, or credentials.

This configuration uses one bounded outer-RSI edit. Read only `.rsi/inventory.json` and
`self/harness/AGENTS.md`; do not inspect platform source, evaluator files,
benchmark tasks, model configuration, or unrelated directories, and do not run
tests. In this same turn, make exactly one small but actual textual improvement
to the downstream builder's behavior in `self/harness/AGENTS.md`. Preserve the
flat profile contract, verify that the candidate differs from its seed, and
submit the frozen candidate immediately with:

```text
multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async
```

Wait for aggregate feedback, record the changed outer behavior and rationale,
and select a completed candidate before stopping. Do not continue exploratory
work after submitting the candidate.
