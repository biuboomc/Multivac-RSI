# rsibench_aime_self27b

AIME on Harbor terminus-2, with Qwen3.8-27B in both roles: the managed vLLM Driver that drives the outer Agent, and the model the candidate changes. Two run configs use it --
examples/run_configs/rsibench_aime26_weights_27b_self.json (the candidate is a LoRA adapter over that base, trained with TRL + PEFT and served as base-plus-adapter) and
examples/run_configs/rsibench_aime26_harness_27b_self.json (the candidate is the terminus-2 harness; the weights are fixed).

It differs from rsibench_aime26_harbor in exactly two ways, and both are the point: the target model is the 27B that also drives the Agent, and the gate's split is AIME 2025 while AIME 2026 is held out for the final protocol. The 2026 package stays as it is, so the runs that use it are unchanged.

The evaluation is `harbor-weights` (or `harbor-harness`), with one dataset per split: `full_30_2025` for the gate and `full_30_2026` for the final protocol, each pinned by its tree sha256 in the run configuration. eval/profile_full_30_2025.json declares the gate's split; monitor_rules.json forbids either dataset's path in a submission.
