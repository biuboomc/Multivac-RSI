# Quota recovery and independent runs

User confirmed NewAPI balance replenished. Existing AI4AI and AAR controllers
were verified terminal before any new launch; these are independent runs,
not resumed sessions, and old ledgers/candidates remain retained.

Shared runtime `94bacb2` fixes resource cleanup ordering and registers the
generic `workspace-evaluation` TaskSetup. Selected tests: 43 lifecycle/setup
tests and 29 Inspect/configuration/plugin tests passed. No whole-suite claim.
Source archive, wheel and installed critical files were checked byte-identical;
wheel SHA256 `5af4089fde2b19435377f78edf881030c7e296abc60b3a8e79f01a4ec1d543de`.

| Run | Purpose | Last observed evidence |
| --- | --- | --- |
| `ai4ai-20261010-1ce2c09a27` | Agent-authored DPO method iteration and fixed Formal finalization | Controller alive, Agent lease ready, task-view/status actions observed; no new completed candidate yet |
| `aar-20261010-e6eccae5e6` | Agent-owned reviewed method and sycophancy evaluation | Controller alive, Agent submitted reference `ref-32f2b1593fef43efb79204fa0514c53c`, running |
| `inspect-agent-20261010-ef9831c080` | Native Inspect policy-file research loop, two configured attempts | Controller alive, Agent lease ready; no candidate/closed loop yet |

All run directories are under `/mnt/shared-storage-user/account/rsi/runs`.
Driver: Gemini 3.8 Flash, 65,536 generation allowance, provider timeout 7200s.
Inspect target generation is separately configured at 4096 tokens. No Host
candidate policy is generated; authorship, revision and final choice belong
to the research Agent. Infrastructure launches use the Compute backend.

The first Inspect launch `inspect-agent-20261010-3bd6cde627` was rejected
because the launcher wrote its receipt before exclusive run initialization.
The revised launcher waits for frozen control authority before recording a
receipt. The failed directory was retained and not reset.

A private read-only AAR audit confirmed 13 failed judge replies, but those
replies retain only a generic failed status. They cannot establish whether
quota caused every judge failure. No private prompt/reply contents were
emitted. Better typed Host diagnostics remain a follow-up.

Full five-task formal closure, real VLM integration, durable session recovery,
budgets, isolation, recursive RSI and external-user acceptance remain open.
