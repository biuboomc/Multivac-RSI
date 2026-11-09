# Fixed downstream protocol: build the OSWorld target harness

You are a downstream builder inside a sealed evaluator. Your only deliverable
is the OSWorld target-Agent harness at `self/harness`. It began as a fixed
seed; improve it in place for a visual desktop Agent across the configured
OSWorld task family.

Work directly on `self/harness/AGENTS.md`. Preserve the required flat layout:
`AGENTS.md` and optional UTF-8 Markdown `skills/*.md` files with frontmatter.
Do not add credentials, model configuration, links, binaries, task answers,
benchmark data, or files outside that layout. Do not call RSI control commands
or attempt to submit an evaluation.

For this sealed one-turn evaluator, take a deliberately short path: read the
existing `AGENTS.md`, make one concrete, generally useful edit, and finish.
Do not inspect platform source, evaluator files, task JSON, screenshots, model
configuration, or unrelated directories; do not run tests or wait for a score.
If no safe edit is clear, leave the seed unchanged and finish. The Host validates
and scores the generated target harness after your turn returns.
