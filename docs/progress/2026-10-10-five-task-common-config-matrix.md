# Five-task runtime matrix, 2026-10-10

This is the current configured-runtime evidence, not a declaration that the
overall platform plan is complete. Each task has its own `repro/*` branch and
run directory. Shared changes enter `repro/platform-consolidation` and are
verified before a new task snapshot is used.

| Task | Shared platform path exercised | Task configuration and adapter | Current evidence / remaining acceptance |
| --- | --- | --- | --- |
| RSIBench GPQA Diamond | RunConfig → Agent worker → Gate TRAIN → frozen weights → async EvaluationBackend → Monitor → Agent feedback/final choice | MiniCPM, synthetic JSONL, fixed one-step SFT trainer, `seed23_random_100`, five attempts, aggregate/invalid-answer feedback | Five Agent-owned rounds completed; 100-item base 0.37, selected round 3 0.39; required native trace retained. Each round's data and selected tensors differ. Training-content exclusion and full recipe are not independently established by hashes alone. |
| PostTrainBench AIME 2025 | Same worker/Gate/candidate lifecycle with `final_model` and official evaluator | MiniCPM post-train, full-model submission, 30 official AIME items, no AIME2025 training data | Agent evaluated two candidates, selected first at 11/30 versus 10/30 base; second scored 0/30. A Host-only exact-overlap audit found zero verbatim or embedded AIME2025 problems in both receipt-bound training files; paraphrase/indirect leakage remains unproven. |
| Gödel GPQA+DROP | Same Agent/evaluation/Monitor lifecycle with source-solver candidate | Solver code is the object; GPQA and DROP retain separate metrics and repeat rules | Gemini run `godel-20261010-bb68a8a4a1`: Agent selected candidate 3 at GPQA 0.96875 / DROP F1 0.886071 versus 1.0 / 0.88458 reference; 1,226 native records and frozen source identity audited. Separate Luna/temperature-1 run `godel-20261010-3d82488e30`: Agent selected candidate 2 at 0.90625 / 0.90264 versus 0.78125 / 0.51737 reference; 1,374 native records and feedback order audited. Both fixed full-test replays terminated with provider failures; matched formal scores remain unavailable. Protocols and results remain separate. |
| AI4AI Formal | TaskSetup registered on consolidated runtime; source candidates, proxy and fixed Formal replay | Agent-authored method/source change, proxy feedback, fresh retrain and Formal/IFEval gate | Two Luna/Responses runs ended without a candidate because the model repeatedly supplied invalid optional escalation arguments, despite verified startup guidance. Gemini run `ai4ai-20261010-bbe3951fcf` autonomously submitted two patches: first completed fresh proxy retrain/128 IFEval items at 0.4296875; second failed when exit cleanup killed its lease. Agent stopped on insufficient API quota. No final selection or current Formal score. Cleanup order is now regression-tested; recharge requires a separate new run. Current task worktree is `repro/ai4ai-formal-shared`; historical checkouts remain retained. |
| Anthropic AAR sycophancy | Common reviewed-method action, Host-only TRAIN/HEVAL leases, candidate freeze, async evaluation and Monitor | Three pinned integrity checks, seven-input native suite, private judge mailbox, matched full-model baseline and capability gate; original `gpt-4`/`gpt-4o` identities map to configured judge models | First baseline failed because five genuine prompts exceeded the 20k Host limit. Limit is now explicit and protocol-bound. New run `aar-20261010-98f1bd425f` uses 65536 chars and Agent-submitted baseline; terminal judge counts are 343 completed / 13 failed out of 356. Agent stopped on insufficient API quota. No completed baseline, reviewed method, candidate or final score yet. |

The common loop, candidate/evaluation lifecycle, Host resource mediation and
Monitor belong in the platform. Dataset selection, model/trainer, solver
surface, method integrity rules, judge identities, metric direction and
official evaluator belong in task packages and adapters. The AAR integration
exposed two reusable platform needs: a Host-only exact lease mount path for
private evaluator IPC and matching a submitted candidate to a completed
reviewed-method artifact. Both are implemented and contract-tested. The Gödel
failure exposed a common native JSONL parser defect, now fixed for future
runs without retroactively changing the failed report.

The LLM library path now has a real, pinned `lm-evaluation-harness` ARC Easy
test/2 adapter replay with a candidate-bound receipt. It establishes one LLM
runtime slice, not full benchmark coverage. Inspect AI now has a native
task/tool/scorer bridge with real library and subprocess receipts verified
with mockllm and a real Gemini API single-sample smoke (one native tool call, accuracy 1.0, 221 tokens). Research Agent library iteration acceptance is still
open. The Inspect VLM path now has a real Gemini image-input smoke, one native image and match.accuracy=1.0 with 1218 actual tokens; it is a synthetic fixture, not an official benchmark. The GPQA, Gödel, AIME and AAR task branches accepted
the shared candidate-receipt change and their selected tests passed. The
historical AI4AI checkout has an older Broker without the current evaluator
module; its failed direct cherry-pick was aborted. A separate AI4AI Formal
worktree now starts from the consolidated runtime and retains the historical
checkout. Shared evaluator changes were propagated into the other task branches;
AAR-specific files were intentionally excluded from branches that do not own
that plugin, rather than importing an incomplete AAR dependency tree.

Remaining platform-wide gates include real VLM/Agent open-source library
coverage, durable cumulative budgets and running-handle recovery, enforced
runtime isolation negative tests, recursive RSI with safe Monitor replay, and
an external user's first run with their own Compute and Evaluation adapters.
