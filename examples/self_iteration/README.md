# Self-iteration examples

`gpqa_harness_gen0/` is the initial (generation 0) Agent harness used by
`examples/run_configs/self_harness_gpqa.json`: `AGENTS.md` plus `skills/*.md`
with `name`/`description` frontmatter. A run seeds it into the Agent's own DSH
profile and into the writable candidate `self/harness`. When a selected
candidate beats the generation on the fixed final evaluation, it is promoted to
`<run_dir>/self_iteration/generation/harness` and a child run started with
`--parent-run <run_dir>` uses it as its generation.

`examples/run_configs/self_weights_gpqa.json` iterates the Driver weights
instead: the managed vLLM Driver serves the generation model, the Agent trains
it, and a promoted checkpoint is what the child run's Driver serves.
