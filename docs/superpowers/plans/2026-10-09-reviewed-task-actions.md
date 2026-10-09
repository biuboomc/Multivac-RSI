# Configured reviewed task actions

This is required for tasks that gate execution before training, including AAR.
It is shared infrastructure; task semantics and reviewer prompts stay in plugins.

1. Add a run-scoped action registry. Trusted TaskSetup binds named handlers;
   AgentGate/CLI exposes only declared submit/execute/status/wait operations.
   No Agent-supplied backend, Host path, command or approval is accepted.
2. Implement a reviewed-method handler: detach the full method closure through
   ArtifactStore, bind frozen policy/reviewer/executor identities, asynchronously
   review the frozen bytes, and execute only an approved, unchanged closure after
   a separate Agent request. Each method executes once; observations never restart.
3. Persist private receipts and project fixed public fields only. A review denial
   is different from review infrastructure failure. No missing reviewer, malformed
   approval or missing required code can become an automatic approval.
4. Preserve honest capabilities: terminal receipt restoration can be supported;
   running review/execution reattachment and cancellation require actual backend
   support and must not be advertised by the initial threaded bridge.
5. Bind in Host before Agent execution. Task policies exclude raw TRAIN where it
   would bypass this channel. Candidate evaluation must also require an execution
   receipt matching the submitted output, so arbitrary CPU-produced weights do
   not bypass the reviewed training path.
6. Test closure mutation, store tampering, rejection/failure, repeat execution,
   public projection, gate/CLI dispatch and policy denial using local fixtures.
   These are not AAR real monitor/GPU acceptance.
7. AAR separately connects all original monitor requirements, protected native
   seven-benchmark runner, judge RPC, fresh matched baseline and final capability
   gate. Generic action plumbing does not replace those task requirements.
