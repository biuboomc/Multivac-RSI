# Reviewed action resource feedback

The previous goal turn made concrete progress: public Compute workspace
bindings were committed/deployed and 215 selected Linux checks passed.
The full platform goal is still active and incomplete.

Private read-only classification confirmed both AAR `test-007` and `test-013`
failed with a GPU-concurrency-limit rejection. The baseline HEVAL occupies
the single GPU permitted by the frozen task budget. Neither training method
ran. The live configuration and historical failure records remain unchanged.

The new shared implementation distinguishes safe finite failure codes from
private exception text. Reviewed action status includes phase, kind, code,
retryability and persisted execution-attempt count. `LeaseRejected` now carries
an explicit retryable flag for temporary GPU/lease occupancy. Per-lease GPU,
permission, capability and exhausted-budget rejection do not become retryable.

Only a trusted executor's `TaskActionPreExecutionError` certifying rejection
before any side effect permits retry of an approved method. AAR wraps only its
initial resource request this way. Raw later lease rejection does not permit
replaying partial training. Host performs no automatic retry; Agent must call
execute again, and the same frozen closure/approval must still validate.
Completion remains idempotent. Terminal restoration retains failure metadata
and attempt count; historical failures without typed metadata remain
non-retryable. This does not add running-session reattachment capability.

Selected checks: 69 passed over action/gateway/resource/training/setup/startup
contracts; an affected 25-test selection subsequently passed after capability
and AAR executor assertions. Selections overlap and are not whole-repository
acceptance. Tests verify live-source edits are excluded from a retry, denied
and partially executed methods are not repeated, and restored counters are
not reset. Real Agent use of these new failure codes is still unverified.

This code has not yet replaced the live AAR runtime. Do not claim those
existing failed actions can retry under the new behavior. Deployment,
task-branch propagation and real retry verification remain follow-ups,
alongside the original formal closures, remaining physical-backend coupling,
budgets/recovery, isolation, recursive replay and external-user acceptance.
