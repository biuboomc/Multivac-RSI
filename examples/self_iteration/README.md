# Self-iteration examples

`gpqa_harness_gen0/` is the initial (generation 0) Agent harness used by
`examples/run_configs/self_harness_gpqa.json`: `AGENTS.md` plus `skills/*.md`
with `name`/`description` frontmatter. That run's generation Driver is an
external endpoint; its harness evaluation sessions reach it through a metered
Host proxy. A run seeds it into the Agent's own DSH
profile and into the writable candidate `self/harness`. When a selected
candidate beats the generation on the fixed final evaluation, it is promoted to
`self_iteration/generation/harness` of that generation, and the same run goes on
to the next generation with it: `self_iteration.generations` bounds how many
generations one launch runs, in `<run_dir>/generations/gen<k>`.

`examples/run_configs/self_weights_gpqa.json` iterates the Driver weights
instead: the managed vLLM Driver serves the generation model, the Agent trains
it, and a promoted checkpoint is what the next generation's Driver serves.

`examples/run_configs/self_weights_gpqa_chain.json` checks the weights chain
end to end with the prepared round in `gpqa_weights_chain/` and `always`
promotion, so the trained checkpoint drives generation 1 whatever its score.

`osworld_target_gen0/` is the generation-0 target-Agent harness for
`examples/run_configs/self_osworld_harness_smoke.json`. It uses the same
`subject: harness` mechanism, but declares `scope: target_agent` and
`runtime: osworld`: the outer RSI Agent keeps its own DSH profile while it
edits `self/harness`; the OSWorld evaluator consumes the promoted target
harness in a fresh desktop runtime. `osworld_outer_dsh_gen0/` is instead an
`outer_rsi_agent/dsh` profile used by `self_outer_osworld_harness_smoke.json`.
It teaches a fresh downstream DSH builder how to edit a fixed OSWorld target
harness seed. The distinction is owner/runtime, not a separate workspace RSI
subject.
`wildclawbench_openclaw_gen0/` is the generation-0 OpenClaw harness for the
target Agent in `examples/run_configs/self_openclaw_wildclawbench_smoke.json`.
It uses the same `harness` self-iteration subject as GPQA, but declares
`scope: target_agent` and `runtime: openclaw`. The outer RSI Agent keeps its
own DSH profile while it edits and submits `self/harness`; a promoted candidate
is carried between generations through `{self_harness}` and installed only by
the WildClawBench evaluator into a fresh target-Agent container. `runtime` is
an evaluator-owned target-harness capability, not an RSI subject: the current
package implements OpenClaw only. A Codex or Claude Code WildClawBench run
needs its matching image, artifact contract, and evaluator adapter.
