# Cold SDK restore: completed session and a new independent request

Actual probe `sdk-identity-cold-restore-20261011-6264c55d02` used installed
DSH0.1.5rc1, the optional coordinate identity extension, strict proxy and the same
Host budget. First SDK process1927859 completed turn1/step1 and closed. A native
session checkpoint was content-hashed, decoded and bound to minimum_seq16.
Second SDK process1927876 used the existing native restore transport, then received
a new independent diagnostic prompt. Native receipt records agents.resume,
created_new_session=false, same session_id and restored_seq17. Independent ps
after both contexts exited found neither process alive.

All9 checks passed: both turns completed, only2 requests/upstream calls, distinct
SDK processes, preserved coordinate identity, existing session/history restored,
first6-token settlement retained and final12-token total. Python independently
derived expected IDs from session/turn/step/provider/model. Restored request was
turn2/step1, not reset turn1. Generation allowance128000 remained configured.
The upstream was scripted; paid_model_calls=0, research_acceptance=false and no
GPU lease was allocated. Host/proxy/ledger stayed live while SDK processes changed.

This proves cold SDK continuation after a completed prior turn. The restore
transport appends a new identified user message and opens a new turn; it is not
a retry of an interrupted model request. It does not prove Host/worker restart,
in-flight SSE recovery, lost-response replay, side-effect dedup, auxiliary calls
or real provider bounds. These distinctions are part of the acceptance contract,
not grounds to mark the full recovery/platform goal complete.

Earlier runs retained separately:8f44440495 failed the observer's sequence scan
because native session header metadata lacks seq. The corrected observer filters
integer-sequenced events;08f7b902c8 passed8 checks without PID evidence. The final
6264c55d02 additionally froze a public process.pid marker module and proved two
SDK processes. No failed evidence or old research episode was overwritten.

Generality review: no Kernel or task-specific changes. This combines existing
public restore/accounting contracts with an optional SDK extension. Native SDK
schema and coordinates stay adapter concerns. Different clients must prove their
own identity/persistence behavior instead of inheriting this SDK's guarantee.
The full five-task/common-runtime objective remains active.
