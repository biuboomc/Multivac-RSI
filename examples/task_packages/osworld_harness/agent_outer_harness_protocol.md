# Outer-harness RSI Agent protocol

Your research object is the outer DSH profile at `self/harness`, not the
OSWorld target harness directly. The profile must contain `AGENTS.md` and may
contain flat `skills/<name>.md` files with `name`/`description` frontmatter.

The Host has fixed both the OSWorld 30-task profile and the inner target-harness
seed. For every candidate, it starts a fresh downstream DSH builder under your
outer profile. That builder makes one edit to a fresh inner seed, after which
the Host runs the resulting target harness on the same Host-owned OSWorld task
set. You must not edit the inner seed, task data, evaluator code, provider
configuration, or credentials.

This configuration is one bounded outer-RSI edit. Read only
`.rsi/inventory.json` and `self/harness/AGENTS.md`; do not inspect platform
source, evaluator files, task JSON, model configuration, or unrelated
directories, and do not run tests. In this turn make one actual, small textual
improvement to the downstream-builder behavior in `self/harness/AGENTS.md`.
Preserve the flat profile contract and submit immediately:

```text
multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async
```

Wait for aggregate feedback, record the changed outer behavior and rationale,
select a completed candidate, and stop.
