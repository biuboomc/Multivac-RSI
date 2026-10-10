# User source-solver evaluation contract

The failed real first-user example demonstrated a candidate mismatch: the
research object is program source, but only answer JSON is frozen. Keep the
original failed runs and duplicate checks. The next code work package is:

1. Add a user-installed evaluator entry point accepting `code` candidates. Keep
   task-specific source invocation and input conversion in the example plugin;
   do not add a triangular-number branch to Kernel/Broker/Monitor.
2. Bind evaluator identity to its implementation, fixed public input bytes and
   fixed answer-key bytes. Validate this identity before accepting a job and
   validate the frozen source digest before/after scoring. Do not pass gold to
   the candidate program or expose it in projected feedback.
3. Use explicit EvaluationRuntimeContext to request a Host HEVAL CPU lease through
   the user's selected Compute plugin. Transfer the frozen source and public
   inputs, execute a fixed argv contract accepting input/output file arguments,
   retrieve and verify the actual JSON output artifact, then release in finally.
   This is fixed scoring execution in response to an Agent submission, not Host
   creation or selection of a research method. Dev-open limitations remain explicit.
4. Return source candidate identity, original accuracy metric, actual execution
   handle and output artifact identity in a typed receipt; expose only configured
   aggregate feedback. Invalid/missing outputs and infrastructure failures must
   remain distinct, with retained evidence and no invented scores.
5. Change the generated task configuration to `code`, requiring Agent-authored
   source submission, feedback-led source revision and final choice. Distinct
   source versions can produce identical scores; identical source retries remain
   rejected. Do not lower the two-attempt minimum to make the task pass.
6. Test actual installed plugin loading, input/output transfers, source/asset
   tampering, malformed output, execution failure and release on failure. Then
   run a real driver session using the same unified configuration entry and audit
   native source writes, frozen programs, real execution outputs, feedback order
   and final choice. Scripted infrastructure tests alone cannot close acceptance.

The existing answers-json evaluator remains available as a separate user example.
Changing this source task is an adapter correction, not a change to any of the
five paper task protocols or to already frozen experiment authority.
