# Budget recovery after a preexecution infrastructure failure

The AI4AI retained run `ai4ai-20261010-1ce2c09a27` has three completed
proxy evaluations and no selected candidate. Its first native continuation
failed before worker READY because the scheduler authentication environment
was absent. The next launcher sourced the required environment but stopped
before creating a retry episode: budget restoration reported a conflicting
charge identity. Neither failure proves a resumed research loop.

The gateway records both an infrastructure-failure lease receipt and a
diagnostic event under the same lease ID. The receipt contains queue,
provisioning and usage metadata. The diagnostic is uncharged, has zero wall,
GPU and token usage, and has empty data. Budget restoration previously
classified both as lease receipts, causing a conflict and potentially counting
the diagnostic as another lease.

The proposed common Kernel fix excludes only this exact diagnostic shape
from charge identity and lease accounting. Entries with any cost, charged
status or metadata remain subject to existing receipt accounting and conflict
checks. It does not rewrite, remove or sanitize historical ledger records.

Regression coverage restores a failed receipt plus diagnostic, checks that
the original ledger bytes remain unchanged, preserves prior token usage,
counts one lease, and verifies receipt replay does not append another charge.
Additional cases ensure nonzero usage, metadata and charged entries cannot
bypass conflicts by resembling diagnostics.

Local verification completed with exit code zero:
`uv run pytest tests/test_budget_resume.py tests/test_host_context_restore.py tests/test_run_resume.py -q`.
Pytest reported a Windows cache write permission warning, not a test failure.
A successful remote continuation remains unproven. The original evaluator snapshot must remain pinned. Gödel
question six remains explicitly held and must not be reissued.
