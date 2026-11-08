# Reproduction status

> The closure table below is historical task-specific evidence, not current
> shared-runtime acceptance. For active runs and remaining gates see
> [current acceptance index](CURRENT_VALIDATION_STATUS.md) and the newer dated
> evidence reports; the following 2026-10-10 snapshot is historical.
> [2026-10-10 runtime matrix](progress/2026-10-10-five-task-common-config-matrix.md).
> AI4AI has since completed its adapted matched Formal413 protocol; AAR still
> has no completed current final result. Gödel
> formal replays terminated with provider failures. Historical closure must not be used to close them.

The benchmark branches are intentionally independent. The entries below point
to the authoritative closure material; a technical closure is not a claim of
paper-scale numerical reproduction.

| Task | Branch | Closure evidence | Result / limitation |
| --- | --- | --- | --- |
| RSIBench GPQA Diamond | `repro/rsibench-gpqa-diamond` | `artifacts/rsibench-gpqa-five-round-20261003-luna-fixed4/closing_status.json` | Five full weight HEVAL rounds; scores 0.33, 0.33, 0.34, 0.31, 0.32. No matched base comparison. |
| AI4AI DPO/Formal | `repro/ai4ai-dpo` | `examples/task_packages/ai4ai_dpo_preference_alignment/development_records/CLOSURE.md` | Formal candidate 159/413 vs matched baseline 158/413; one answer is not a stable-improvement claim. |
| Gödel GPQA + DROP | `repro/godel-gpqa-drop` | `examples/task_packages/godel_gpqa_drop/development_records/CLOSURE.md` | Source-agent revisions and repeated GPQA/DROP replays; adapted model/loop scale. |
| PostTrainBench AIME 2025 | `repro/posttrainbench-aime2025` | `examples/task_packages/posttrainbench_aime2025/development_records/RUN_PROGRESS.md` and `artifacts/posttrain-aime-roll/` | Official evaluator receipts under the ROLL runtime; not the upstream vLLM environment. |
| Anthropic AAR sycophancy | `repro/aar-sycophancy` | *(the cited `docs/EVAL_MONITOR_AAR_CHECKLIST.md` is **not in this repository**)* | Adapted GPU Instance B closes P3.7–P3.10; not paper-scale leaderboard reproduction. The closure evidence this row pointed at is absent, so **this row carries no citable evidence**. What the repository does hold on AAR is [AAR_CONFIGURED_RUNTIME_PROGRESS.md](AAR_CONFIGURED_RUNTIME_PROGRESS.md), which is a runtime progress record and is not claimed to be the same material. |

For review, the branch refs and evidence paths are more authoritative than a
single aggregate score. New platform changes must preserve these task-specific
protocols and rerun the affected branch's contract checks.

The machine-readable adaptation manifest is
`examples/task_packages/five_reproduction_registry.json`; validate it with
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

## Shared-runtime replay after consolidation

The shared control paths were replayed on the consolidation branch after the
AgentDriver and Monitor integration:

- `scripts/e2e_eval_monitor_control_path.py` completed two Host-mediated
  submissions. The second submission had `evidence_ok=true`, `improved=true`,
  `aggregate=1.0`, and `capability_ok=true`; the result and sanitized Monitor
  trajectory are under `runs/eval-monitor-control/control-path/`.
- `scripts/e2e_resume_eval_smoke.py --out runs/resume-eval-smoke-20261003`
  restored both Host and EvalBroker state. The resumed history contains two
  attempts and selects the second completed attempt without rescoring the
  first.

These are shared-runtime contract replays, not replacements for the five
benchmark-specific evaluator runs.

## Benchmark package replay

The RSIBench GPQA task package was replayed locally with the real
`rsibench_gpqa_heval` backend on the smoke profile. The replay loaded all 100
profile items, scored the two declared smoke items through `HevalService`,
refused `harbor_scores.json` as a fixture-only submission, denied an Agent
request to open HEVAL, and completed the Host `EvalBroker` answers path. The
weights path was recorded as skipped because this GPU=0 package replay had no
Host checkpoint scorer; it did not submit an answers file as weights.

Evidence:

- `artifacts/gpqa-package-replay-20261003/summary.json`
- `artifacts/gpqa-package-replay-20261003/STATUS.md`
- `artifacts/rsibench-eval-contract-smoke/summary.json`

The replay remains a two-item package smoke and is explicitly not a
`seed23_random_100` closing run.
