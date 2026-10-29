# Gödel GPQA + DROP progress

Status: active preparation and evaluator validation; no research-task closure yet.

## Verified

- Official repository pinned at commit `bbb508796be31c7140cdfc7106efd830a1324242`.
- Dataset hashes: GPQA `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305`; DROP `7a58d35552dc476699d87ee8af0254f63e9f00f5a7f6b8b033e11c933157e186`.
- Paper-scale protocol is explicit: GPQA validation 32/test 166 with five test repeats; DROP validation 128/test 800 with one test evaluation. The upstream debug code's extra DROP truncation to 20 is not used by this task package.
- `solver.py` source screen rejects network/filesystem imports and requires `solve(task, model_call)`.
- Host-only `godel_solver` backend is registered and refuses answer-file fallback. Source scorer projects only the profile-bound aggregate metric.
- Full validation split fixed-callback smoke passed on the pinned data: GPQA 32 rows, DROP 128 rows. Metrics from the fixed `A` callback were GPQA 0.25 and DROP F1 0.0. This is a split/grader validation receipt, not a model baseline or research result; retained at `control-host:/home/account/godel-private/offline-validation-stub.json`.
- Shared DPO platform mechanisms and isolation primitives are merged from `f8c5b73`; the merged Linux regression passed with four skips. The file-RPC and nonroot/H-worker probes are infrastructure evidence only.
- Host source-loop integration now passes with two frozen `solver.py` revisions: source bytes are copied into Host-owned immutable submission paths, only aggregate feedback is projected, and an earlier candidate can be selected after both feedback reads. This is a mocked Host runner test (`tests/test_godel_source_loop.py`), not a model trajectory.
- Real Gemini adapter smoke passed on two GPQA and two DROP rows. A larger GPQA validation attempt was stopped by a provider `prompt_blocked` 400 at request index 7, plus one transient 502/EOF. The retry logic handles transient transport errors; prompt-blocked rows remain incomplete. See PROVIDER_LIMITATIONS.md. No full model baseline is claimed.
- A real two-attempt source-agent pilot using gpt-6-luna completed on a 2+2 validation slice. Attempt 1 scored GPQA 0.5 / DROP F1 1.0; attempt 2, after receiving the first aggregate feedback, scored GPQA 1.0 / DROP F1 0.8333. Distinct source hashes, raw driver responses and per-attempt receipts are retained under `/home/account/godel-private/source-agent-pilot-5`; see PILOT_RECEIPT.md. This is genuine model-mediated source iteration, but not paper-scale closure.
- Full adapted Host baselines now exist with gpt-6-luna: GPQA validation 32 rows at 0.40625 and DROP validation 128 rows at F1 0.528665558710163. These are initial-solver baselines and not final test scores.
- Candidate 2 full GPQA validation scored 0.5625 (18/32) under the same gpt-6-luna protocol. Its matching DROP replay encountered repeated 502/EOF around request 73 and was stopped without a partial metric.
- The incremental DROP replay resumed from its retained row receipt and completed all 128 rows: candidate 2 F1 0.653346879272044 versus baseline F1 0.528665558710163. Candidate 2 therefore has matched full validation results on both tasks; paper-scale test evaluation remains pending.
- Matched single-replay test evaluation is now complete: GPQA candidate 0.5963855422 versus baseline 0.5421686747 on 166 rows; DROP candidate F1 0.6879033289 versus baseline F1 0.5326557890 on 800 rows. Per-row receipts are retained; see TEST_RECEIPT.md. Five GPQA repeats and final provenance review remain.
- All five GPQA test repeats are complete. Candidate mean 0.5975903614 (sample SD 0.0130599298), baseline mean 0.5337349398 (sample SD 0.0157089215), mean paired difference 0.0638554217. See TEST_RECEIPT.md; these are descriptive adapted-model measurements, not a formal significance claim.

## Pending before technical closure

1. Launch a Host-mediated Gemini driver with a fresh credential process, while keeping the API key outside the Agent/solver worker. No credential-bearing process is currently available on H-dev, so no model baseline is claimed.
2. Run the initial solver baseline on public validation under the actual model adapter, then give only aggregate GPQA/DROP feedback to the Agent.
3. Capture at least two genuine Agent-authored `solver.py` revisions and immutable source submissions, with public feedback between attempts and explicit final selection.
4. Re-run the selected source from the clean pinned checkout, then evaluate full GPQA 166 and DROP 800 with the paper repeat rules. Retain raw per-repeat receipts and matched initial-policy baseline.
5. Review the actual Agent trajectory, source provenance, tool-call usage, evaluator boundary, and resource ledger before closing. A model-tool smoke or fixed callback cannot close this task.
