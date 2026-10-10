# Durable budget and fixed-reference prefix recovery

The previous goal turn was progress (private execution evidence, portable input transport, deployment and Linux validation). The full platform goal remains active and incomplete.

## Accounting change

Commit `c3225ca` stops silently ignoring malformed persisted accounting entries, including a truncated final line. Invalid/nonfinite/negative costs, invalid charged flags, duplicate JSON keys and damaged start timestamps refuse recovery. Appends flush and fsync before publishing an in-memory entry; an uncertain write blocks further charging in that controller until recovery.

Lease receipts deduplicate by their stable lease identity. Token receipts optionally declare a stable `charge_id`; repeat deliveries of the exact same receipt neither append nor debit again, including after a new controller process loads the ledger. Conflicting receipts for the same identity refuse recovery. Diagnostic `ref` is not an idempotency key: distinct ordinary LLM calls with the same ref still debit separately. Callers must supply a genuine stable logical request identity, not reuse an ID for different provider calls.

Scope: this does not reattach workers, prevent a provider from processing an uncertain network request, merge separate Host budgets, or provide multiple concurrent controller writers. Existing live snapshots remain pinned. Damaged ledger repair still needs authoritative receipts; the platform does not trim or rewrite damaged user accounting automatically.

## Gödel recovery evidence

Commit `a73feb9` reconstructs only the unchanged, pinned platform reference program. It refuses arbitrary Agent solver code, missing or mismatched RPC receipts, changed prompts and non-contiguous completed prefixes. A fresh native solver process consumes only the exact historical successful responses. The failed/uncertain request is excluded; no provider credential or fresh provider call is used. This is reference transcript reconstruction, not original-worker resume or runtime isolation acceptance.

Actual predecessor: `godel-fixed-replay-20261010-3d591645f0`, terminal failed; original scheduler worker is Stopped. Its protocol permits three model calls per row. Five responses succeeded; the sixth request (row index 5) has a failure response after transport disconnect.

Actual reconstruction: `runs/godel-prefix-recovery-20261010-18c57d49f1`. Five native reference predictions were recreated with source SHA256 `a78977569f71500b1b972733a00503a01d3c60ebf27299d506033040c343867a`; prediction SHA256 `611bc075c93ee125a97af19848398295759c672a9caddcab7695cf88b23ff831`. New provider calls 0; GPU jobs 0; research modifications 0. Failed request was not reissued, and no metrics were published. User selection of the uncertain-request recovery policy is pending: conservative allowance accounting plus one reissue inside the original budget, or retain failure without reissue. Per-row call limits and original deadline must remain bound if a recovery continuation is implemented.

## Validation and deployment

Windows budget tests: 21 passed, including a separate controller process receiving an already-recorded receipt. Related Host/Gateway/authority/resource checks passed before the additional process test. Five task branches each passed the same 21 budget tests. The new reference-replay fixture has one POSIX execution check skipped on Windows and five rejection cases passed.

Installed Linux checks: `runs/platform-linux-contracts-20261010-527d16cca8`, 330 passed, zero skips/failures. Zero real provider calls or GPU allocations in that selected regression; not a whole-repository acceptance claim.

Immutable runtime: `/mnt/shared-storage-user/account/rsi/source/runtime/platform/platform-a73feb9-archive1-installed`; wheel SHA256 `1cfe986015f6326a67d184c825ebdcd5c2d9a835408af23b496b05b42933f0ec`. All Python source/wheel bytes checked before transfer; critical installed budget/recovery and existing task files checked identical. Branch heads: AI4AI `e13b92e`, AAR `0714660`, AIME `ed2cecb`, Gödel `0351854`, GPQA `34371f2`.

Latest live observation: AAR controller/Agent worker remain live, reference running, 721 completed judge responses / 721 requests. This is not the final seven-suite baseline receipt. AI4AI third attempt remains running in the evaluator lifecycle; previous scheduler query showed its GPU worker Inqueue. No new full task closure was established this turn.
