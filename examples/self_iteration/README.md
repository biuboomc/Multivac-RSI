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

By default the chain stops at the first generation that promotes nothing.
`self_iteration.on_not_promoted: "continue_from_incumbent"` keeps it going
from the best so far instead: the next generation starts again from the
incumbent (the last generation that promoted, or the chain's starting
generation before any did), never from the rejected candidate, until
`generations` is used up. It needs `after_final` promotion and `generations`
> 1, and works for either subject. For the AISLE color_001 harness run, say:

```json
"self_iteration": {
  "subject": "harness",
  "initial": {"model": {"path": "{site:base_model_qwen3_8_27b}", "sha256": "..."},
              "harness": "../self_iteration/aisle_harness_gen0"},
  "promotion": {"mode": "after_final", "reference": "generation_harness",
                "metric": "mean_best_delta_e_2000", "direction": "minimize", "min_delta": 1.0},
  "generations": 5,
  "on_not_promoted": "continue_from_incumbent"
}
```

The run directory `gen<k>` is then a slot in the budget, while the generation
index (`lineage.json` `generation.index`, and `depth`) moves only on a
promotion: a retry has the same index and parent as the slot it replaces. Since
the reference on the final protocol is the generation being driven, a retry is
again measured against the incumbent, on `validation`; the `test` report target
still decides nothing. `control/self_iteration/chain.json` records per slot its
`parent`, `generation_index`, `promoted` and `gain`, and
`continued_from_incumbent` on a rejected slot the chain went on from; its
`incumbent` is the best so far, and `stop` is `max_generations` (or
`generation_failed` / `controller_signal`).

`examples/run_configs/self_weights_gpqa.json` iterates the Driver weights
instead: the managed vLLM Driver serves the generation model, the Agent trains
it, and a promoted checkpoint is what the next generation's Driver serves.

`examples/run_configs/self_weights_gpqa_chain.json` checks the weights chain
end to end with the prepared round in `gpqa_weights_chain/` and `always`
promotion, so the trained checkpoint drives generation 1 whatever its score.

`examples/run_configs/self_adapter_gpqa_chain.json` is that same chain in the
adapter weights form (`self_iteration.weights.form: adapter`): the generation
is a fixed base model plus a LoRA adapter, the promoted artifact is the adapter
alone, the managed vLLM Driver serves base + adapter under one served model
name, and generation 1 continues training from generation 0's adapter. It reuses
`gpqa_weights_chain/`'s prepared round. `docs/ADAPTER_SELF_ITERATION.md` is the
whole configuration surface, including what a large base model needs: real
files rather than a Hugging Face cache snapshot of symlinks, and no copy of it
into the Agent workspace.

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

`aisle_harness_gen0/` is the generation-0 harness shared by the four AISLE
harness runs, `examples/run_configs/aisle_<task>_self_harness.json`
(color_001, color_4targets, color_safety, pka_estimation). Its subject is
`harness` at the default `outer_rsi_agent/dsh` scope, as for GPQA, but the run
Driver is the generation's own model: `self_iteration.initial.model` names the
Qwen3.8-27B checkpoint through `{site:base_model_qwen3_8_27b}` and the
`managed-vllm` Driver service serves it, so the Agent that edits the harness
and the evaluated sessions that the harness drives are the same model. The
evaluation plugin is `checked-plan-harness`: one DSH session per instance under
the candidate harness writes a JSON plan, and the task's own checker scores it.
Gate feedback is per instance on each package's `practice` split, promotion is
decided on `validation`, and `test` is a `final.report_targets` entry that
decides nothing. The managed Driver's image is the site value
`gpu_vllm_qwen3_5_lora`: vLLM 0.32.0, which serves the 27B base and a LoRA
adapter together on one H200.
