# RSI reproduction queue

Work proceeds sequentially on separate branches. This is a milestone queue, not a calendar estimate. A runtime smoke test does not close a reproduction.

| Order | Target / branch | Verified status | Required work before moving on |
| --- | --- | --- | --- |
| 1 | RSIBench GPQA Diamond / `repro/rsibench-gpqa-diamond` | Five-round real platform loop closed; scores 0.33, 0.33, 0.30, 0.35, 0.35 on seed23_random_100 | Preserve closure evidence. No matched base comparison exists, so do not claim scientific improvement. |
| 2 | AI4AI DPO preference alignment / `repro/ai4ai-dpo` | Technical task closure verified. Three real proxy attempts; earlier source selected; fresh Formal candidate 159/413 versus matched baseline 158/413. Both candidate checkpoints scored; raw archive/weight provenance and manual review completed; workers released. | Preserve CLOSURE.md evidence and explicit limitations. One additional answer is not a stable-improvement claim. Shared isolation/budget consolidation gaps remain open. |
| 3 (active) | Gödel GPQA + DROP / `repro/godel-gpqa-drop` | Official source/data pinned. Model-tool Docker probe, nonroot H-worker kernel/GPFS probes and 25 combined tests verified; benchmark runs pending. | Integrate verified shared DPO mechanisms; build provider/public-evaluation adapters and isolated Agent/solver launch; genuine source iterations and full GPQA/DROP final evaluation with matched baselines. No MiniCPM training wrapper. |
| 4 | PostTrainBench AIME 2025 / `repro/posttrainbench-aime2025` | Branch prepared; dedicated task closure pending | Confirm task protocol and final_model contract; adapt MiniCPM training; run Agent training revisions; evaluate final_model on AIME 2025 with the frozen protocol and matched baseline; record platform adaptation. |
| 5 | Anthropic AAR sycophancy / `repro/aar-sycophancy` | Upstream assets and preliminary screening exist; chosen sycophancy holdout has a CUDA/cuDNN blocker | Confirm chosen task contract; repair holdout runtime; validate baseline; run Agent interventions and held-out evaluation; record platform adaptation. Auxiliary prompt-injection screening does not close sycophancy. |
| 6 | Shared-platform consolidation | Changes currently live on feature branches | Reconcile contracts and integrate verified shared capabilities; move benchmark specifics into task packages/configuration; run regression and replay checks; publish a capability/configuration/gap matrix. |

## Next execution order

1. DPO completed its fresh replay, both checkpoint scores, matched comparison and manual provenance review. Preserve the evidence instead of repeating training.
2. Continue the dedicated Gödel branch, using separate GPQA and DROP task instances and the new controlled-tool/isolation primitives. Integrate the verified common DPO loop mechanisms before benchmark execution.
3. Close both Gödel task instances with genuine Agent source revisions, baselines, full final receipts and the shared/configuration/platform-gap record.
4. Proceed to PostTrainBench, AAR and shared consolidation sequentially. The full multi-benchmark goal remains open.

## Deliverables required for every target

- Task package and configuration on its own branch.
- Real run evidence: Agent trajectory, candidate artifacts, feedback, final selection, and frozen evaluation receipts.
- Baseline comparison or an explicit documented limitation; never infer improvement from successful execution.
- Three-way adaptation record: shared platform capability, task-specific configuration/plugin, and missing platform capability with its implementation/verification status.

## Shared platform boundary

The platform owns main-Agent lifecycle, resource leases, artifact freezing, evaluator isolation, feedback publication, final selection, configurable stopping budgets, recovery, and evidence retention. Task packages own candidate type (data, source code, or weights), permitted edits, training/solver commands, datasets/splits, metrics, checkpoint selection rules, and task-specific budgets. Only validated reusable changes should be promoted into the platform core.
