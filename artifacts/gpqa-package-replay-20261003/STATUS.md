# STATUS — RSIBench GPQA Diamond package subset smoke

Time: 2026-10-03 22:27:37 +0800 CST (Asia/Shanghai) → 2026-10-03 22:27:37 +0800 CST (Asia/Shanghai)
tip: `7b7412aafe9f2d17941ddb853636661fc93d52b4`
package: `D:\test_for_skill\rsi-platform-posttrain\examples\task_packages\rsibench_gpqa_diamond`
score_backend: `rsibench_gpqa_heval` (RsibenchGpqaHevalBackend)
subset: ['gpqa_001', 'gpqa_004'] (n=2)
full-profile pathway: seed23_random_100 ≈100 — **NOT package-1 closing**

## Proven
- load_task_package + assert_no_host_leak on agent_package_view / agent_task_view / opening_brief / boundary
- ScoreBackend → HevalService (fixture harbor_scores.json refused)
- EvalBroker.open_from_package answers path; weights path skipped (no Host weights_scorer)
- AGENT HevalService.open denied
- harness=none

## NOT proven
- Full seed23_random_100 (~100) pathway / NOT package-1 closing
- E2B / Tinker / paid Harbor cloud runner
