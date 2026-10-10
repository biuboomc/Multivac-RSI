# Explicit AI4AI recovery evidence selection

The configured audit now accepts `--episode` as an explicit path below the
original run's `control/resumes`. It does not search for a successful report or
overwrite the original failure. A failed recovery binding fails the audit.

Checks cover the recorded failed predecessor, checkpoint archive and native
session identity, last submitted input digest, original and successor workspace
bindings, explicit safe preexecution retry, Monitor continuation request,
terminal worker outcome, matching episode/Agent reports, successor checkpoint
retention, and exact extension of the predecessor native records. The existing
submission, feedback, frozen candidate, final selection and Formal checks remain
required. These are retained-record consistency checks, not proof against an
attacker able to replace control-plane records.

The final complete audit test file passed 28 tests on Windows, including a valid
successor archive containing a modified predecessor prefix. Decoder fixtures deliberately use an
identity decoder and are not real zstd/runtime evidence.

The updated audit was copied to
`source/runtime/ai4ai_configured_audit_recovery_20261011.py` on control-host with
SHA256 `0dccd64c8b3dd7c2ec9f44f3123fab73214e8b182df471b40419f4dc934d6ed1`.
Real verification exposed two fixture assumptions: RunConfig serializes worker
settings in `agent.worker`; the outer Host report appends `task_finalization`.
The corrected audit compares the Agent report separately from Host Formal
provenance, without dropping the workspace or checkpoint checks.

The real native audit verified 522 command/result pairs, all three successful
submissions and their feedback, and the final selection. It retained its result
at `control/recovery_native_audit_20261011.json`. The full read-only configured
audit then returned `runtime_consistency_passed=true`: all 11 checks passed,
including matched baseline and selected fresh Formal artifact verification.
Existing receipts are reused; no new training or evaluation was requested.
Scheduler inspection confirmed all jobs identified for this run are Stopped.
Research acceptance and hard execution isolation remain unproven.

The original run is `ai4ai-20261010-1ce2c09a27`; the explicit episode is
`control/resumes/0a00e0462f3b9852b885d3461a86b5af27cc8865b0238402e87f0b21bf0772d1/retry-0001`.
The 413-item strict IFEval result is 0.387409200968523 for both baseline and
selected candidate, i.e. zero measured gain. Runtime closure and research
improvement must continue to be reported separately. The full platform goal
and remaining five-task/isolation/recursive/external-user acceptance remain open.
