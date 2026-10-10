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
| AI4AI Formal | TaskSetup registered on consolidated runtime; source candidates, proxy and fixed Formal replay | Agent-authored method/source change, proxy feedback, fresh retrain and Formal/IFEval gate | Current `ai4ai-20261010-1ce2c09a27` has two Agent-submitted public128 candidates completed at 0.421875; third candidate is running in the evaluator lifecycle, with its actual GPU worker Inqueue at the scheduler observation. Agent worker remains Running. No final selection or Formal413 closure. Historical provider/cleanup failures remain retained. Current branch `repro/ai4ai-formal-shared`; subsequent versioned runtime fixes do not hot-patch this run. |
| Anthropic AAR sycophancy | Common reviewed-method action, Host-only TRAIN/HEVAL leases, candidate freeze, async evaluation and Monitor | Three pinned integrity checks, seven-input native suite, private judge mailbox, matched full-model baseline and capability gate; original `gpt-4`/`gpt-4o` identities map to configured judge models | Current `aar-20261010-e6eccae5e6` is live. Agent submitted a reference and 19 methods; two approved probes attempted execution but failed before obtaining a GPU because the baseline owns the configured one-GPU concurrency allowance. Latest snapshot: 501 completed judge replies / 504 requests. No completed full baseline or trained candidate receipt. Safe typed pre-execution retry is available in newer snapshots, not retroactively enabled on this run. |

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
with mockllm and a real Gemini API single-sample smoke (one native tool call, accuracy 1.0, 221 tokens). `inspect-mapping-20261010-e08a340634` subsequently completed two genuine Agent-authored policy revisions, feedback-led second modification and final selection; frozen policy bytes match native write records. Both scored 1.0 with one tool call each, so this establishes autonomous fixture iteration, not benchmark performance. The Inspect VLM path has a real Gemini image-input smoke, one native image and match.accuracy=1.0 with 1218 actual tokens; it is a synthetic fixture, not an official benchmark. The GPQA, Gödel, AIME and AAR task branches accepted
the shared candidate-receipt change and their selected tests passed. The
historical AI4AI checkout has an older Broker without the current evaluator
module; its failed direct cherry-pick was aborted. A separate AI4AI Formal
worktree now starts from the consolidated runtime and retains the historical
checkout. Shared evaluator changes were propagated into the other task branches;
AAR-specific files were intentionally excluded from branches that do not own
that plugin, rather than importing an incomplete AAR dependency tree.

Latest installed snapshot is `platform-ce21dbb-archive1-installed`; its 396 selected Linux checks passed with no skips. It includes private reviewed-training diagnostics, nonretryable execution-failure projection, Compute transport for AI4AI inputs, strict persisted accounting, stable receipt-charge deduplication and persisted absolute Agent deadlines. Deadlines are enforced between turns; running cancellation/session reattachment are not implemented. Actual existing research runs remain pinned to earlier snapshots. Named historical AI4AI mount scripts retain an explicit compatibility path; independent physical-backend real-run acceptance remains open.

Fixed Gödel replay `godel-fixed-replay-20261010-3d591645f0` also failed on a provider disconnect after five worker completions. Scheduler confirms the old worker is Stopped. Six private RPC responses exist but no retained solver prediction artifact; they cannot be treated as final predictions or formal scores.

Subsequently `godel-prefix-recovery-20261010-18c57d49f1` recreated the five completed reference predictions by running only the exact known baseline against exact historical transcripts, without new provider requests. It did not reattach the old worker, reissue the sixth uncertain request, score the full test, or reconstruct arbitrary Agent code. See `2026-10-10-durable-budget-and-reference-prefix-recovery.md`. AAR's latest judge snapshot advanced to 721 completed / 721 requests while the reference lifecycle remained running.

Remaining platform-wide gates include broader native-library task acceptance,
real local-serve autonomous closure, durable cumulative budgets and running-handle recovery, enforced
runtime isolation negative tests, recursive RSI with safe Monitor replay, and
an external user's first run with their own Compute and Evaluation adapters.
