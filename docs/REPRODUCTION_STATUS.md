# Reproduction status

The benchmark branches are intentionally independent. The entries below point
to the authoritative closure material; a technical closure is not a claim of
paper-scale numerical reproduction.

| Task | Branch | Closure evidence | Result / limitation |
| --- | --- | --- | --- |
| RSIBench GPQA Diamond | `repro/rsibench-gpqa-diamond` | `artifacts/rsibench-gpqa-five-round-20261003-luna-fixed4/closing_status.json` | Five full weight HEVAL rounds; scores 0.33, 0.33, 0.34, 0.31, 0.32. No matched base comparison. |
| AI4AI DPO/Formal | `repro/ai4ai-dpo` | `examples/task_packages/ai4ai_dpo_preference_alignment/CLOSURE.md` | Formal candidate 159/413 vs matched baseline 158/413; one answer is not a stable-improvement claim. |
| Gödel GPQA + DROP | `repro/godel-gpqa-drop` | `examples/task_packages/godel_gpqa_drop/CLOSURE.md` | Source-agent revisions and repeated GPQA/DROP replays; adapted model/loop scale. |
| PostTrainBench AIME 2025 | `repro/posttrainbench-aime2025` | `examples/task_packages/posttrainbench_aime2025/RUN_PROGRESS.md` and `artifacts/posttrain-aime-roll/` | Official evaluator receipts under the ROLL runtime; not the upstream vLLM environment. |
| Anthropic AAR sycophancy | `repro/aar-sycophancy` | `docs/EVAL_MONITOR_AAR_CHECKLIST.md` | Adapted GPU Instance B closes P3.7–P3.10; not paper-scale leaderboard reproduction. |

For review, the branch refs and evidence paths are more authoritative than a
single aggregate score. New platform changes must preserve these task-specific
protocols and rerun the affected branch's contract checks.

The machine-readable adaptation manifest is
`examples/task_packages/platform_task_registry.json`; validate it with
`scripts/validate_platform_task_registry.py` before changing shared contracts.

## Registry cross-check

The current consolidation branch has been cross-checked against all five
independent branch refs. Each registered branch exists, its registered closure
evidence is present in that branch, and the branch contains Monitor evidence
(method/evidence/trajectory). This is a provenance check; it does not replace
rerunning a benchmark evaluator after a shared-runtime change.

| Task | Branch ref | Closure evidence | Monitor evidence |
| --- | --- | --- | --- |
| RSIBench GPQA Diamond | present | present | present |
| AI4AI DPO/Formal | present | present | present |
| Gödel GPQA + DROP | present | present | present |
| PostTrainBench AIME 2025 | present | present | present |
| Anthropic AAR sycophancy | present | present | present |
