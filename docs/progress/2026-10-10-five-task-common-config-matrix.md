# Five-task runtime matrix, 2026-10-10

This is the current configured-runtime evidence, not a declaration that the
overall platform plan is complete. Each task has its own `repro/*` branch and
run directory. Shared changes enter `repro/platform-consolidation` and are
verified before a new task snapshot is used.

| Task | Shared platform path exercised | Task configuration and adapter | Current evidence / remaining acceptance |
| --- | --- | --- | --- |
| RSIBench GPQA Diamond | RunConfig → Agent worker → Gate TRAIN → frozen weights → async EvaluationBackend → Monitor → Agent feedback/final choice | MiniCPM, synthetic JSONL, fixed one-step SFT trainer, `seed23_random_100`, five attempts, aggregate/invalid-answer feedback | Five Agent-owned rounds completed; 100-item base 0.37, selected round 3 0.39; required native trace retained. Each round's data and selected tensors differ. Training-content exclusion and full recipe are not independently established by hashes alone. |
| PostTrainBench AIME 2025 | Same worker/Gate/candidate lifecycle with `final_model` and official evaluator | MiniCPM post-train, full-model submission, 30 official AIME items, no AIME2025 training data | Agent evaluated two candidates, selected first at 11/30 versus 10/30 base; second scored 0/30. A Host-only exact-overlap audit found zero verbatim or embedded AIME2025 problems in both receipt-bound training files; paraphrase/indirect leakage remains unproven. |
| Gödel GPQA+DROP | Same Agent/evaluation/Monitor lifecycle with source-solver candidate | Solver code is the object; GPQA and DROP retain separate metrics and repeat rules | Fresh Gemini run `godel-20261010-bb68a8a4a1` completed a 1.0 / 0.88458 reference, two scored source candidates and one provider-failed candidate. Agent selected candidate 3 at GPQA 0.96875 / DROP F1 0.886071; automatic native archive retention (1,226 records) and frozen source identity were independently audited. Fixed full-test replay is running. Separate Luna/temperature-1 run has a 0.78125 / 0.51737 matched reference and one candidate running; protocols remain separate. |
| AI4AI Formal | Configured DPO/Formal task uses the common runtime and source candidates | Agent-authored method/source change, proxy feedback, fresh retrain and Formal/IFEval gate | Historical task-specific Formal closure exists on the independent branch. Current canonical attempts still have no DPO candidate: Gemini content filtering, incompatible Luna Chat tool parameters, and a Luna Responses service-side quota error each stopped the first turn. No current Formal score. |
| Anthropic AAR sycophancy | Common reviewed-method action, Host-only TRAIN/HEVAL leases, candidate freeze, async evaluation and Monitor | Three pinned integrity checks, seven-input native suite, private judge mailbox, matched full-model baseline and capability gate; original `gpt-4`/`gpt-4o` identities map to configured judge models | Fixed ROLL image and GPFS cross-UID mailbox probe passed. Fresh Agent-owned run `aar-20261010-09c07e3d77` submitted its own baseline HEVAL; real Host judge request/reply traffic is running. No completed matched baseline, reviewed method, candidate or final score yet. |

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
runtime slice, not full benchmark coverage. VLM and Agent library backends
remain descriptor-only. The GPQA, Gödel, AIME and AAR task branches accepted
the shared candidate-receipt change and their selected tests passed. The
historical AI4AI checkout has an older Broker without the current evaluator
module, so it requires migration onto the consolidated runtime; a direct
cherry-pick was aborted without changing that branch.

Remaining platform-wide gates include real VLM/Agent open-source library
coverage, durable cumulative budgets and running-handle recovery, enforced
runtime isolation negative tests, recursive RSI with safe Monitor replay, and
an external user's first run with their own Compute and Evaluation adapters.
