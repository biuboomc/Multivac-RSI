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

## Remote deployment and preflight

Common fix commit: `bf46d4fb5e80f08cc0b8ba886b5ba4ca711d65b9`.
Installed runtime: `source/runtime/platform/platform-bf46d4f-archive1-installed`.
Wheel SHA256: `0671c779f2ba6e0918abfd6750f3f7c08a41908e8893eb5065ba3d767bb9f2e8`.

`operator_recovery/restored_services_preflight_bf46d4f.json` reports successful
service binding, three restored evaluations, no selected attempt, preserved
parent tokens and deadline, restored Formal Host and verified Formal assets.
The evaluator remains the original fingerprint
`ai4ai-dpo@sha256:6d05a58905a0792c12b66885e59f0f7571fceaa22bf9053b8d3361527943645d`.
No model, lease or evaluation was launched during preflight. Full ledger bytes
did change because Host binding appended its zero-cost `run.authority` audit
note; this is distinct from Budget.resume's byte-preserving accounting load.
The diagnostic inspection reports that last entry as NOTE, charged false,
zero wall/GPU/tokens and authority metadata. Historical receipts were retained.

The explicit preexecution retry now has a new launcher record
`operator_recovery/resume_bf46d4f_launcher.json`, controller PID `1878358`.
The controller was observed alive and created `retry-0001`. Scheduler job
`rsi-20261010-232741-43bdd7-61964434` was observed Running. At that observation,
there was no worker READY marker or Agent report yet. This is infrastructure
progress, not evidence of resumed research or completed Formal selection.
Credentials passed through non-echoing stdin into process environment only.
The next controller inspection observed the retry worker READY with lease
`lease-3ca78d94de9a`, controller still alive, no terminal exception, and no
Agent report yet. Native restoration and research continuation still require
their own evidence; READY alone proves neither.
