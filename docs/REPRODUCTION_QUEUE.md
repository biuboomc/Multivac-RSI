# RSI reproduction queue

Work proceeds sequentially on separate branches. This is a milestone queue, not a calendar estimate. A runtime smoke test does not close a reproduction.

| Order | Target / branch | Verified status | Required work before moving on |
| --- | --- | --- | --- |
| 1 | RSIBench GPQA Diamond / `repro/rsibench-gpqa-diamond` | Five-round real platform loop closed; scores 0.33, 0.33, 0.30, 0.35, 0.35 on seed23_random_100 | Preserve closure evidence. No matched base comparison exists, so do not claim scientific improvement. |
| 2 (active) | AI4AI DPO preference alignment / `repro/ai4ai-dpo` | Real pilot trained and scored proxy128; full pristine baseline is running | Finish full baseline and Formal413; rebuild/pin Agent image; run feedback-driven Agent source revisions with explicit final selection; pristine-retrain selected patch and score Formal413; compare matched baseline; record shared/configuration/platform gaps. |
| 3 | Gödel GPQA + DROP / `repro/godel-gpqa-drop` | Branch prepared; dedicated task closure pending | Confirm upstream solver/evaluation protocol; expose editable solver code; isolate evaluator; run feedback-driven solver revisions; evaluate both GPQA and DROP; record platform adaptation. No MiniCPM training wrapper. |
| 4 | PostTrainBench AIME 2025 / `repro/posttrainbench-aime2025` | Branch prepared; dedicated task closure pending | Confirm task protocol and final_model contract; adapt MiniCPM training; run Agent training revisions; evaluate final_model on AIME 2025 with the frozen protocol and matched baseline; record platform adaptation. |
| 5 | Anthropic AAR sycophancy / `repro/aar-sycophancy` | Upstream assets and preliminary screening exist; chosen sycophancy holdout has a CUDA/cuDNN blocker | Confirm chosen task contract; repair holdout runtime; validate baseline; run Agent interventions and held-out evaluation; record platform adaptation. Auxiliary prompt-injection screening does not close sycophancy. |
| 6 | Shared-platform consolidation | Changes currently live on feature branches | Reconcile contracts and integrate verified shared capabilities; move benchmark specifics into task packages/configuration; run regression and replay checks; publish a capability/configuration/gap matrix. |

## Current DPO execution order

1. Let the existing baseline finish; inspect its training and separate Formal scoring evidence. Do not submit a duplicate baseline.
2. During that run, rebuild the main-Agent image with the current CLI and generic iteration scheduler; verify its commands and pin its digest.
3. Run the CPU main Agent with separate GPU TRAIN/evaluation leases, proxy feedback, and explicit final selection (current DPO configuration: minimum 2, maximum 3 attempts).
4. Replay the selected immutable source patch from the pristine model/data in Formal; score up to three valid checkpoints and retain selection evidence.
5. Compare candidate and baseline under matched evaluation conditions, audit data/evaluator isolation and resource budgets, then close DPO only if evidence supports it.

## Deliverables required for every target

- Task package and configuration on its own branch.
- Real run evidence: Agent trajectory, candidate artifacts, feedback, final selection, and frozen evaluation receipts.
- Baseline comparison or an explicit documented limitation; never infer improvement from successful execution.
- Three-way adaptation record: shared platform capability, task-specific configuration/plugin, and missing platform capability with its implementation/verification status.

## Shared platform boundary

The platform owns main-Agent lifecycle, resource leases, artifact freezing, evaluator isolation, feedback publication, final selection, configurable stopping budgets, recovery, and evidence retention. Task packages own candidate type (data, source code, or weights), permitted edits, training/solver commands, datasets/splits, metrics, checkpoint selection rules, and task-specific budgets. Only validated reusable changes should be promoted into the platform core.
