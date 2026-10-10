# Source evaluation on user-provided Compute

The installed user_process example now registers a separate evaluation backend
entry point, `evaluation_backend.source_solver_accuracy`, and its generated task
selects `code` candidates. The existing answers-only json_accuracy example remains
available. This change is entirely in user example/plugin code; Kernel, Broker,
Compute and Monitor task branches were not changed.

The evaluator binds its implementation, fixed public inputs and answer key to a
protocol fingerprint. It checks the source against the Broker's frozen digest,
snapshots the exact public input bytes, requests a Host HEVAL CPU lease through
EvaluationRuntimeContext, transfers source/input, executes the fixed argv contract,
retrieves a real content-addressed output artifact, validates its hash/size/types,
and checks source/assets again before returning accuracy. Only inputs are passed
to the program; the scoring answer key is not in argv or copied into the unit.
The dev-open backend does not provide hard filesystem/process isolation, so this
does not prove hostile programs cannot reach private Host files.

Typed receipts bind source SHA256, actual execution lease, input SHA256 and output
ArtifactRef. Monitor links source/execution/output; only configured aggregate
metrics are projected. Different source implementations can obtain identical
answers and scores; duplicate source rejection and the minimum of two completed
attempts remain intact. Host execution is fixed scoring requested by a submission,
not a Host-authored research iteration.

Candidate execution failures and missing/invalid outputs are categorized candidate;
changed scoring assets are evaluator; Compute and storage failures are infrastructure.
An acquired lease is released in finally, including failures. No failed execution
receives a fabricated zero or successful scoring receipt.

The selected Windows tests passed 43 cases, including real CPU evaluation of two
different programs with identical outputs/scores, source/asset tampering before and
after execution, infrastructure failure, missing/malformed/type-invalid output,
scope rejection and generated task startup. Tests independently rehash retrieved
output artifacts and compare frozen source identities in actual stored receipts.
These are scripted integration and error-boundary checks, not Agent-autonomy proof.

Actual installed-wheel/Linux verification and a fresh real Agent session using this
source task are still required. Old failed answers-task runs, package snapshots and
native traces are retained. None of the five paper task protocols were changed;
AAR credentials and Gödel's shelved question are unchanged. The full platform goal
remains open, including five-task final audit, hard isolation, recovery/recursive
workers and real external-user acceptance.
