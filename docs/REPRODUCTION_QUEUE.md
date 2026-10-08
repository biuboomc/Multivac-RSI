# Shared platform consolidation queue

The five benchmark adaptations now have separate evidence branches. The next
work item is consolidation of verified common capabilities and explicit gaps;
benchmark-specific task packages remain the source of truth for their own
protocols.

See `docs/PLATFORM_CONSOLIDATION.md` for the capability/configuration matrix.

| Order | Target / branch | Current state |
| --- | --- | --- |
| 1 | RSIBench GPQA Diamond / `repro/rsibench-gpqa-diamond` | Five-round worker-resident loop closed; adapted score sequence retained. |
| 2 | AI4AI DPO / `repro/ai4ai-dpo` | Formal/proxy closure and provenance audit retained. |
| 3 | Gödel GPQA + DROP / `repro/godel-gpqa-drop` | Adapted source-agent closure and repeat receipts retained. |
| 4 | PostTrainBench AIME 2025 / `repro/posttrainbench-aime2025` | ROLL runtime adaptation closure and official evaluator receipts retained. |
| 5 | Anthropic AAR / `repro/aar-sycophancy` | Adapted GPU Instance B closure retained; paper-scale equivalence remains out of scope. |
| 6 | Shared platform consolidation / `repro/platform-consolidation` | Capability/configuration/gap matrix is the active work item. |

No row claims that an adapted runtime reproduces the original paper's model,
scale or statistical improvement.
