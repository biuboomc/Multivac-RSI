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

The final selected Windows tests passed 44 cases, including real CPU evaluation of two
different programs with identical outputs/scores, source/asset tampering before and
after execution, infrastructure failure, missing/malformed/type-invalid output,
scope rejection and generated task startup. Tests independently rehash retrieved
output artifacts and compare frozen source identities in actual stored receipts.
These are scripted integration and error-boundary checks, not Agent-autonomy proof.

The changes were synchronized to all five task branches; each separately passed
the same 44-test selection. Example version is 0.2.0, source commit
`d8b98ba978b56a9372cfe51a80808e5f4b62532a`.
The wheel was built from committed LF bytes and checked against source; its SHA256
is `844e0bcd086b9a1549c1717f8271d4102b383ad3233e4d6481381964fd3f34b0`.
The source archive SHA256 is
`117404056492538f40fafe47257090bb4906bb711e0f510d589f3d28ac5909cd`.

Actual installed-wheel/Linux verification passed at
`runs/user-source-contract-20261011-19984edbc1/installed_source_contract.json`,
using common runtime platform-463d0de-archive1-installed. Both distinct sources
were executed via HEVAL Compute, independently rehashed outputs matched, both
accuracy receipts were 1.0, and all resources were terminal. This helper explicitly
marks real_driver_called=false and agent_autonomy_verified=false.

The local Qwen real source task at
`runs/user-agent-plugins-20261011-e58a767361/run` ended continuation_invalid with
zero attempts. The temporary driver
`local-qwen-driver-a7259c235082-71764761` was deleted after terminal confirmation;
all files and models were retained. A new gpt-6-luna / Responses run at
`runs/user-source-api-20261011-5da0b1a1e1/run` used the user's previously supplied,
authorized credential via non-echoing stdin, output128000, timeout7200, and no GPU.
It ended continuation_missing with zero attempts. Its native trace has 32 tool
calls, repeatedly including sandbox_permissions, and no successful evaluation.
The model acknowledged SDK rejection of requesting its existing permission mode.
This is a tool protocol compatibility failure, not evaluator acceptance.

The earlier secure-path question is no longer a prerequisite: the credential
provided directly in the conversation was reused under its existing authorization.
Values were not saved in launch files or echoed. A noninteractive SSH stdin bridge
could not accept input and its uncredentialed bootstrap was stopped before launch;
the successful PTY bridge disabled echo before receiving the key.

AAR's new checkpoint preflight also returned a real workspace-binding failure:
`operator_recovery/successor_checkpoint_preflight_20261011.json`, using the
recorded runtime platform-123f2ec-archive1-installed, with zero new leases, model
calls or evaluations. Its legacy run does not bind the successor checkpoint's
workspace through the original root metadata. Extend explicit recovery provenance
using the retained predecessor episode; do not rewrite old binding records or
substitute an unrelated collector receipt.

Real source-task Agent closure remains required after a supported SDK tool schema
adaptation. Old failed answers/source-task runs, package snapshots and
native traces are retained. None of the five paper task protocols were changed;
AAR's fixed authority and Gödel's shelved question are unchanged. The full platform goal
remains open, including five-task final audit, hard isolation, recovery/recursive
workers and real external-user acceptance.
