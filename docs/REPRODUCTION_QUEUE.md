# RSI reproduction queue

Work proceeds sequentially on separate branches. This is a milestone queue, not a calendar estimate. A runtime smoke test does not close a reproduction.

| Order | Target / branch | Verified status | Required work before moving on |
| --- | --- | --- | --- |
| 1 | RSIBench GPQA Diamond / `repro/rsibench-gpqa-diamond` | Five-round real platform loop closed; scores 0.33, 0.33, 0.30, 0.35, 0.35 on seed23_random_100 | Preserve closure evidence. No matched base comparison exists, so do not claim scientific improvement. |
| 2 (active) | AI4AI DPO preference alignment / `repro/ai4ai-dpo` | Full baseline completed: 158/413. Three real proxy attempts: 54/128, 53/128, 50/128. Agent explicitly selected the first and exited successfully. Fresh Formal retrain completed 500/500; checkpoint archive retained; separate offline scoring worker is running. | Finish Formal413; audit raw checkpoint selection and matched baseline comparison; finalize shared/configuration/platform gaps. |
| 3 | Gödel GPQA + DROP / `repro/godel-gpqa-drop` | Branch prepared; official paper read and upstream/data downloaded at pinned commit; dedicated execution pending | Restore paper-scale DROP validation (current upstream truncates 128 to 20); expose editable solver/Agent logic; isolate evaluator; run feedback-driven source revisions; full GPQA and DROP evaluation plus matched baseline; record platform adaptation. No MiniCPM training wrapper. |
| 4 | PostTrainBench AIME 2025 / `repro/posttrainbench-aime2025` | Branch prepared; dedicated task closure pending | Confirm task protocol and final_model contract; adapt MiniCPM training; run Agent training revisions; evaluate final_model on AIME 2025 with the frozen protocol and matched baseline; record platform adaptation. |
| 5 | Anthropic AAR sycophancy / `repro/aar-sycophancy` | Upstream assets and preliminary screening exist; chosen sycophancy holdout has a CUDA/cuDNN blocker | Confirm chosen task contract; repair holdout runtime; validate baseline; run Agent interventions and held-out evaluation; record platform adaptation. Auxiliary prompt-injection screening does not close sycophancy. |
| 6 | Shared-platform consolidation | Changes currently live on feature branches | Reconcile contracts and integrate verified shared capabilities; move benchmark specifics into task packages/configuration; run regression and replay checks; publish a capability/configuration/gap matrix. |

## Current DPO execution order

1. Completed: full pristine baseline training and separate Formal scoring, pinned Agent image, three feedback-driven proxy attempts, explicit earlier-candidate selection, and final Agent evidence retention. Recovery preserved the completed first attempt without retraining it.
2. Active: replay selected immutable patch `att-d412e4990b` from pristine model/data; finish separate Formal413 scoring with the latest-at-most-three checkpoint rule and retain checkpoint selection evidence. Existing controller and GPU job must be checked before any resubmission.
3. Pending: compare against baseline 158/413 under matched conditions; manually audit provenance, evaluator boundaries, Agent reasoning and resource budgets. Technical closure does not require beating the baseline, but any improvement claim requires supporting evidence.
4. Pending: complete the shared/configuration/platform-gap record, then begin the dedicated Gödel branch. Subsequent targets remain sequential.

## Deliverables required for every target

- Task package and configuration on its own branch.
- Real run evidence: Agent trajectory, candidate artifacts, feedback, final selection, and frozen evaluation receipts.
- Baseline comparison or an explicit documented limitation; never infer improvement from successful execution.
- Three-way adaptation record: shared platform capability, task-specific configuration/plugin, and missing platform capability with its implementation/verification status.

## Shared platform boundary

The platform owns main-Agent lifecycle, resource leases, artifact freezing, evaluator isolation, feedback publication, final selection, configurable stopping budgets, recovery, and evidence retention. Task packages own candidate type (data, source code, or weights), permitted edits, training/solver commands, datasets/splits, metrics, checkpoint selection rules, and task-specific budgets. Only validated reusable changes should be promoted into the platform core.
