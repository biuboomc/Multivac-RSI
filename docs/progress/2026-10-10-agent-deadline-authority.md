# Persisted Agent deadline authority

Previous turn classification: progress (durable accounting, five-task branch sync, actual zero-provider reference-prefix reconstruction). Overall platform goal remains incomplete.

Implementation commit `ce21dbb1f4920530929a201903d36e7364eea25a` exposes Budget's persisted run origin and deadline. Configured Agent transport injects an absolute run deadline plus a wall-time iteration deadline derived from that same origin. A restarted worker receives the original deadline; Agent-editable workspace inventory cannot extend it. Missing persisted timing refuses configured startup.

The Agent-owned loop checks the earliest applicable deadline before a model turn and after the turn completes. It reports `wall_time` for the configured iteration deadline and `budget_exhausted` for the run resource deadline. An expired run starts zero new turns; unreachable progress is reported as unknown rather than invented zero. Attempts/Agent-decides research modes do not gain an extra iteration or turn cap. Existing explicit legacy callers without frozen timing retain process-local timing.

This enforces turn boundaries. It does not cancel a running harness/model request at the exact deadline, restore the prior native session, reattach a worker or evaluator, or combine separate Host budgets. Those remain required for full goal acceptance. Provider generation allowance and 7200-second timeout are unchanged.

Validation: main affected Windows selection 86 passed, 1 POSIX skip. Four task worktrees passed 62 applicable configured-loop/budget/transport tests each; GPQA worktree passed its 60 applicable tests. Installed Linux selected regression `runs/platform-linux-contracts-20261010-7375849341`: 396 passed, no skips or failures, no provider calls/GPU allocations. This is not whole-repository or new five-task formal acceptance.

Immutable runtime `/mnt/shared-storage-user/account/rsi/source/runtime/platform/platform-ce21dbb-archive1-installed`; wheel SHA256 `0f1ac094b8b65e71b929303ed90cc22ca221e7b77bdc61c4a17e0cc55474062d`. Built from committed LF archive, all Python source/wheel bytes checked, critical installed runtime/deadline files checked identical. Branch heads: AI4AI `c0a31a1`, AAR `11958e1`, AIME `80dd42a`, Gödel `fc0d512`, GPQA `35bd8e2`. Existing running snapshots were not changed.

Scheduler now confirms AI4AI third private GPU job `ai4ai-formal-20261010-174550-2c2d0f-51066013` Running, after earlier Inqueue observations. Both AAR workers remain Running, and its reference lifecycle is not yet complete despite 721 completed judge responses. No new final task metric/selection established this turn.

User asked to clarify the Gödel uncertain-request recovery choice. Explanation supplied: retain five verified reference rows, optionally reissue only the sixth row with conservative original-budget accounting; the lost request may already have been charged. The user has not yet selected a recovery policy. Do not reissue that request based on elapsed time or automatic goal continuation alone.
