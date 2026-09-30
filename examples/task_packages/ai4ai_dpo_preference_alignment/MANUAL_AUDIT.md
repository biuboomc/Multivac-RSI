# DPO manual evidence audit

Status: manual technical task closure review completed. See [CLOSURE.md](CLOSURE.md) for the final result and scope. Historical stage observations below are superseded by this final status.

Both candidate checkpoints completed at 159/413 (public 54/128, held-out 105/285); checkpoint 386 is selected on the tie. Both raw checkpoint summaries, canonical receipt and the fresh training archive agree. Direct archive fingerprints match using the upstream filename-plus-bytes hash definition, recorded in `phase_snapshots/formal-weight-provenance.json`. Runtime audit passes every check. Agent, train and score workers have stopped and the Host controller returned its adapted_local_replay score. Method authorship, fixed input/image provenance, separate evaluator boundary and shared/configuration/gap records were manually reviewed. General adversarial code containment and cumulative budget restoration remain common-platform work, not capabilities claimed by this run.

## Provenance

Upstream AI4AI-Bench is clean at `5ced1e2eb1882baf52e6d928f9257006aa71968c`. Current Host-staged input SHA256 values were directly recomputed and match the pinned values:

| Input | SHA256 |
| --- | --- |
| MiniCPM5-2B weights | `14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c` |
| UltraFeedback train shard | `0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8` |
| Public proxy128 | `b3563e72e1e014ac43631704e2ac5c2e6ad4ff1d3f123a81f233fd4388c4a497` |
| Full IFEval source541 | `6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2` |

The train image is pinned to `b020d14e02f9088aca1c0015eeefb4a78758a4e18516114a0a2c8f2f3d9be820`. The recovered Agent image is pinned to `64cc602c2b0df474d3595c369e4b5f47ea7fdbbe2ea4761ae9e3a3b7ba0e650a`. The current controller predates the added automatic train/proxy hash checks and immediate train-summary saving; those newer code paths must not be claimed as live-validated by this run. Direct hash checks and separately retained training receipts supply the current evidence.

## Agent method and selection

Run `/home/account/ai4ai-dpo-private/runs/agent-20260930T071209Z` continues the earlier completed first attempt without repeating its training. Host recovery provenance links the earlier run; the completed attempt counts against the same maximum-three configuration.

Frozen patches change only `run.sh`, with no edits to the evaluator, fixed model or data. They set 500 steps; beta 0.1 with 500 steps; and beta 0.01 with 400 steps and learning rate 3e-6, respectively. All use a 300-second export reserve. Complete proxy outcomes are 54/128, 53/128 and 50/128.

The sanitized session archive contains actual feedback queries, parameter inspection, third-patch creation and submission, and `rsiplat eval request-final --attempt-id att-d412e4990b`. The third submission states the Agent's rationale: moderate learning rate and 400 steps to reduce policy drift and improve instruction following. This proves genuine Agent-authored revisions and earlier-candidate selection; it does not establish broad autonomous scientific discovery or statistically significant improvement.

## Baseline checkpoint evidence

Baseline run `/home/account/ai4ai-dpo-private/runs/baseline-full-20260930-1` completed 772/772 optimizer steps, offline, using all 61,135 training pairs and one H200. Raw evidence in `artifacts/art-d936b774aedb/formal_evidence.tar.gz` contains checkpoint summaries and `score/selection.json`:

| Checkpoint | Formal correct / rows | Status |
| --- | --- | --- |
| 386 | 158/413 | passed, offline |
| 772 | 156/413 | passed, offline |

The final receipt correctly selects checkpoint 386. Both summaries use greedy generation, the model chat template and max_new_tokens=1280. Its public component is 54/128 and held-out component is 104/285. This adapted baseline, rather than the paper's different starting model, is the comparison reference.

## Candidate fresh replay boundary

Fresh Formal training job `ai4ai-dpo-20260930-171007-4b2a68-8643272` completed and stopped after transfer. Its `/job/candidate.patch` hash was verified against selected source `2a5e981744458af4ea9dea3764358a15a95b1e1ac8f75a759ee33752ba5d0b43`. Real optimizer progress was observed, with a single H200 in use.

The training process network namespace differs from worker PID 1, contains only loopback and has no routes. The full IFEval file and proxy input are absent from the training worker. This verifies the training phase's network/data boundary, not whole-lease network isolation. The adapter copies pinned starting model/data and applies source into a new worker; exploratory weights are excluded from the Formal launch path.

The fresh Formal training receipt now confirms 500/500 steps, offline=true, all 61,135 training pairs, train loss 0.6493292951583862 and retained checkpoints 386 and 500. Its canonical Host path is `formal_host/ai4ai_dpo_replay/2a5e981744458af4-fca164626a/train_summary.json`; an independently retained snapshot is `phase_snapshots/selected-formal-train-summary.json`. The complete Host archive `formal_host/artifacts/art-b10c67a4209b/checkpoint.tar.gz` is 2,098,837,538 bytes, SHA256 `0d768b8a70d564fd3e62c69de939ec6691e29409d55a60f3f71346efeffb06a9`.

The training worker stopped after transfer. Separate scoring job `ai4ai-dpo-20260930-174428-10f74d-69332746` is running on one H200. Actual scorer PID 399 has a separate network namespace with only loopback and no routes. Its staged private IFEval file matches the pinned source hash. Cgroup memory limit is 137438953472 bytes (128 GiB); CPU quota/period is 800000/100000 (8 CPU). This verifies the live scoring phase boundary and configured resources, not the final evaluation result.

Pending: all candidate raw checkpoint summaries, validated Formal413 receipt, matched baseline comparison and final task closure record. These may not be inferred from live scoring or from a completed training receipt.

Candidate checkpoint 386 has completed full scoring, passed/offline, at 159/413 = 0.38498789346246975. Its split is public 54/128 and held-out 105/285. Raw receipt is retained in `phase_snapshots/selected-formal-checkpoint386-summary.json`; adapter weight SHA256 is `198b771067f80f0fe8a0eca3e78690438f392c9c8da93f17df82d5443adfe2c4`. This is one more correct held-out answer than the baseline's selected checkpoint. Checkpoint 500 and the aggregate best-checkpoint receipt are still pending; no final selection or statistically supported improvement is claimed from this partial set of checkpoint results.

## Repeated evidence verification

The runtime audit now opens the retained Formal evidence archive, verifies raw checkpoint row/correct counts and public/held-out component consistency, compares trial scores and artifact checkpoint paths, and checks that the final receipt is exactly the best valid raw receipt under the declared selection rule. It rejects missing raw evidence or an incorrectly selected worse checkpoint. The task-specific audit/package suite passes 26 Linux tests; the real baseline archive passes this additional check. Candidate evidence remains incomplete until both scoring and archive retention finish. This consistency check does not replace provenance, boundary or retained-checkpoint completeness review.
