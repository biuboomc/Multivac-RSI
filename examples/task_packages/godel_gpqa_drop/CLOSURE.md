# Historical adapted Gödel GPQA + DROP evidence

Historical adapted-task closure: verified under its earlier scope. Current unified-runtime acceptance is pending: the source-agent pilot used the Host loop, while the new standard requires an independently running Agent worker, configured source-candidate/backend lifecycle and actual private-data/inference boundaries. The measurements below are retained as source-editable-solver applicability evidence with a gpt-6-luna Host adapter. They are not a numerical reproduction of the paper's GPT-4o/GPT-3.5 setup or its unrestricted six-cycle search.

## Evidence

- Official source/data pinned at commit `bbb508796be31c7140cdfc7106efd830a1324242`.
- Candidate 2 is an actual gpt-6-luna driver-generated `solver.py`, SHA256 `19c09b67e257732c87e645273f84fbcead3a1b3d77051abf037ab8fa020bea4`.
- The source-agent pilot produced two distinct valid solver revisions after aggregate feedback. Host source freezing, aggregate-only projection and earlier-candidate mechanics are covered by the source-loop tests; raw driver responses and per-attempt receipts are retained under `source-agent-pilot-5`.
- Matched full validation: GPQA candidate 0.5625 vs initial 0.40625; DROP F1 candidate 0.6533468793 vs initial 0.5286655587.
- Matched single test replay: GPQA candidate 0.5963855422 vs initial 0.5421686747; DROP F1 candidate 0.6879033289 vs initial 0.5326557890.
- Five independent GPQA test repeats complete. Candidate mean 0.5975903614 (sample SD 0.0130599298); initial mean 0.5337349398 (sample SD 0.0157089215); mean paired difference 0.0638554217. See TEST_RECEIPT.md for each repeat and raw receipt paths.
- The public validation/test evaluator uses the paper split rules: GPQA 32/166 and five repeats; DROP 128/800 and one test replay. DROP debug truncation in the upstream source is not used.
- The gpt-6-luna model adapter was Host-owned, used `max_completion_tokens` with default temperature, and retained per-row usage/score receipts. No provider credentials appear in solver files or receipts.

## Scope and limitations

The results are descriptive adapted-model measurements. They do not establish statistical significance, causal attribution to a single code change, or equivalence to the original paper's model pair. Gemini remains blocked on one GPQA item by provider prompt safety; the complete adapted runs use gpt-6-luna and are labeled accordingly. The source-agent pilot uses the platform Host loop and real model-generated source, but is smaller than the paper's six cycles with up to 30 recursive iterations. It does not claim unrestricted self-modification or autonomous research discovery.

## Platform adaptation

Shared capabilities verified: source candidate freezing, Host-only source scoring, aggregate feedback, earlier candidate selection, append-only evidence, resumable per-row evaluation, Host-mediated tools, nonroot/no-capability/network isolation probes and separate task configuration. Task-specific configuration owns solver.py, GPQA/DROP prompt construction, metrics, splits, model adapter parameters and repeat rules. Remaining platform gaps are cumulative resource-budget recovery, provider-wide rate/error scheduling and a generic long-run repeat orchestrator.

This historical closure supported subsequent work under the earlier plan. It does not authorize treating the current unified Gödel task as complete or bypassing the active plan's sequential validation.
