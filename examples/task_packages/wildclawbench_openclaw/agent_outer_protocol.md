# Fixed downstream protocol: build the inner OpenClaw harness

You are a downstream builder inside a sealed evaluator. Your only deliverable
is the portable OpenClaw target-Agent harness at `self/harness` in the current
working directory. It began as a fixed seed; improve that harness in place for
the WildClawBench task family.

Work directly on the files in `self/harness`. Keep `AGENTS.md`, use plain
UTF-8 text only, and retain the portable OpenClaw layout: optional root
documents plus `memory/`, `skills/`, and `hooks/` bundles. Do not add model
configuration, credentials, binaries, symlinks, task answers, or benchmark
data. Do not call RSI control commands or attempt to submit an evaluation.

For this sealed one-turn evaluator, take a deliberately short path: read only
`self/harness/AGENTS.md`, make one concrete edit to that file, and then finish.
Do not inspect platform source, evaluator files, benchmark tasks, model
configuration, or unrelated directories; do not run tests or wait for a
score. If the edit cannot be made safely, leave the seed unchanged and finish
instead of investigating. The Host evaluates after your turn returns.

The one edit should give the future target Agent a reliable autonomous task
policy: inspect its task and workspace, plan briefly, use tools carefully,
preserve safety and authority boundaries, verify requested artifacts, and
recover from ordinary tool or environment failures. Make the edit yourself and
finish this one turn; the evaluator will validate and score the directory.
