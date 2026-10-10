# Verified filesystem boundary and common deployment

Date: 2026-10-11. Full platform acceptance remains incomplete.

Real zero-GPU preflight native-fs-preflight-20261011-2559b3cbba, scheduler
native-fs-6ceb808a0f19-86768274, ailab-project, Succeeded:
- boundary_abi=1;
- nested-directory link failed errno18/EXDEV;
- same-parent link succeeded with actual content verification;
- synthetic private-path read denied;
- synthetic outside-write-root write denied.
This reproduces the structural native DSH publication failure. It is a narrowly
scoped boundary probe, not full multi-task/adversarial isolation acceptance.
The preceding independent preflight d4eb4b2b2b failed because its run directory
was mode0700 and the worker lost DAC override after privilege drop. Its files
remain. The successful run used traversable0755 root and synthetic0777 work
paths. No existing experiments/assets were chmodded or removed.

Fresh local loop local-qwen-loop-20261011-69eeb6ee54 used an aligned
/workspace/mount_space cwd, local immutable Qwen driver, separate real Gemini
Inspect target, output128000, timeout7200, and current frozen bridge fingerprint.
Host changed only startup/environment information, not a candidate or research
continuation. Controller1889029 and its worker reached READY; final report is
ok=false, continuation_missing, zero completed attempts. Native trace retained.
The Agent tried to read eval.task_view as a file and tried native write for
system_policy.txt and .rsi/agent_next.json; both writes reproduced EXDEV.
An environment note directing supported shell writes did not cause the Agent
to use that route. This is not a compatibility fix or autonomous closure.
Do not repeat the same run with cosmetic prompt changes. Next must provide and
preflight a real compatible file tool (same-directory publication), or a
supported alternative harness with genuine native trace evidence; retain the
full two-candidate/feedback/final-choice goal and private-path protections.

Commit de3dfd5d6836d40af4c71919801d91bffa68b7f9 installed immutably as
source/runtime/platform/platform-de3dfd5-archive1-installed.
Wheel SHA256361be5b40f9d20d841835498fbf07ace2934dc42b82161038b939801258fe7b9.
Committed LF archive and wheel Python bytes matched. This deployment adds
value-free initial-run failure frames; existing AAR/AI4AI processes retain
original installed code and evaluator identities. No Linux broad checker was
run this turn; the generated checker is available for future relevant checks.

Common diagnostics synchronized to active five task branches:
AAR21efdb1, AI4AI27c6025, AIMEc9045db, Godel3596cae, GPQA5601c88.
Each worktree passed38 tests in test_run_config.py and test_run_resume.py;
these are the same scope on five branches, not190 independent coverage claims.
Retained untracked uv.lock files were not modified.

Latest initial observation confirmed AAR controller1883211 alive, candidate
benchmark job Running; AI4AI controller1878358 alive, successor score job
ai4ai-formal-20261011-025354-ba0812-35478504 Running. No final metrics/selection
receipt newly observed for AAR and no Formal summary for AI4AI. Godel question6
remains shelved. Local Qwen service is Running with its original4h wall bound.
The five final audits, real local-driver closure, full isolation, recursive RSI
and external first-user/custom-backend acceptance remain open.
