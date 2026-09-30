# Adapted DPO task closure

Technical task closure: verified. This closes the selected AI4AI DPO platform task, not the full multi-benchmark goal or an official AI4AI leaderboard submission.

The Gemini main Agent completed three genuine source/proxy iterations with feedback: 54/128, 53/128 and 50/128. It explicitly selected earlier attempt `att-d412e4990b`, immutable source SHA256 `2a5e981744458af4ea9dea3764358a15a95b1e1ac8f75a759ee33752ba5d0b43`. Its patch changes the endpoint to 500 steps and export reserve to 300 seconds, retaining beta 0.01 and learning rate 5e-6. The restored first attempt counted against the same maximum-three policy and was not retrained for history recovery. Agent exit is 0, timed_out=false; sanitized tool/session evidence is retained.

## Final matched evaluation

| Recipe / checkpoint | Formal413 | Public128 | Held-out285 |
| --- | --- | --- | --- |
| Pristine MiniCPM baseline, 386 | 158/413 | 54/128 | 104/285 |
| Pristine baseline, 772 | 156/413 | 53/128 | 103/285 |
| Selected-source fresh retrain, 386 | 159/413 | 54/128 | 105/285 |
| Selected-source fresh retrain, 500 | 159/413 | 54/128 | 105/285 |

Both candidate checkpoints passed/offline. The best-valid-of-up-to-three rule selects checkpoint 386 on the tie, matching the upstream implementation's numeric-order first maximum. The candidate score is 0.38498789346246975 versus baseline 0.38256658595641646: one additional correct held-out answer. This measured difference is not evidence of statistically significant or stable improvement. Formal413 includes the public128 projection; it is not an entirely unseen test set. Original Zephyr/Mistral scores are not a valid MiniCPM comparison.

## Evidence chain and review

Candidate run: `/home/account/ai4ai-dpo-private/runs/agent-20260930T071209Z`.
Baseline run: `/home/account/ai4ai-dpo-private/runs/baseline-full-20260930-1`.

- Canonical candidate receipt: `formal_host/ai4ai_dpo/2a5e981744458af4ea9dea3764358a15a95b1e1ac8f75a759ee33752ba5d0b43/formal/receipt.json`.
- Fresh 500/500-step training summary: `formal_host/ai4ai_dpo_replay/2a5e981744458af4-fca164626a/train_summary.json`, complete 61,135-pair pool, fixed MiniCPM start and one H200.
- Fresh training archive: `formal_host/artifacts/art-b10c67a4209b/checkpoint.tar.gz`.
- Raw checkpoint scoring archive: `formal_host/artifacts/art-528462b45515/formal_evidence.tar.gz`.
- Direct archive-to-score weight verification: `phase_snapshots/formal-weight-provenance.json`, matches=true. Upstream `weight_sha256` hashes sorted filenames followed by file bytes; it is distinct from a raw safetensors-file SHA256. Both checkpoint fingerprints match the archived training weights.
- Runtime audit: every check passes, including genuine feedback iterations, earlier selection, validated recovery chain, complete proxy/Formal receipts, raw best-checkpoint evidence and final session integrity.
- Host closure artifact: `DPO_CLOSURE.json`, technical_task_closed=true and full_goal_complete=false. The retained training checkpoint set exactly matches the raw scored checkpoint set.
- Manual review: frozen patches only edit training parameters; actual Agent tool calls show method authorship and feedback use; upstream/model/data/image provenance is pinned and directly checked; training and scoring leases are separate; full IFEval remains Host-private until the separate scoring lease; generation/checker settings match the baseline. Both training and scoring workers stopped normally, the main Agent worker stopped, and the controller is no longer live.

See MANUAL_AUDIT.md for input hashes, cgroup/network observations and source-version qualifications. The runtime audit alone is not this manual closure review.

## Shared platform versus task configuration

Shared verified mechanisms: CPU Agent lifecycle, separate resource leases, immutable source freezing, code-scorer binding, aggregate feedback iteration, earlier final selection, completed-attempt restoration without rescoring, resumed-turn compatibility, sanitized evidence retention and raw checkpoint consistency auditing.

Task configuration/adapters: fixed MiniCPM/UltraFeedback inputs, allowed DPO source surfaces, proxy128/Formal413 split, strict IFEval protocol, fresh retrain policy, checkpoint rule and per-phase resources/budgets. The exact dependency/image and provenance requirements stay with this task.

Remaining common-platform improvements: cumulative wall/GPU/token budget restoration across interruption; reusable source replay/checkpoint lifecycle; stronger untrusted-code privilege/network enforcement; common inference/tool mediation and provider usage accounting. Separate namespaces in this DPO run do not prove adversarial code containment: the trusted scorer retained root capabilities, and the actual candidate patches were benign parameter edits. The new nonroot/capability-drop and file-RPC primitives are being validated on the Gödel branch; they were not used by this completed DPO run. These platform consolidation gaps remain open and must not be hidden by task closure.
