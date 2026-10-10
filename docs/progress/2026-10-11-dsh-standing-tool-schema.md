# DSH standing-policy tool schemas

Common commit f838be4 adds the optional `RSI_DSH_ESCALATION_FIELDS=native|disabled`
interface configuration. Native remains default. Disabled uses the inspected
SDK 0.1.5rc1 public Tools/Agents seams: digest-bound loader extension, per-Agent
tool schema shadowing, and a monotonic denial guard. Tools declaring escalation
fields have those fields removed from their advertised parameters; forged fields
are rejected, not silently stripped and executed. Legitimate calls retain original
execute/output callbacks, caller identity and cancellation. Domain justification
fields of unrelated tools are preserved.

No preset, filesystem/network policy or approval grant was changed. Unknown
configuration modes and changed patch/module bytes fail closed. Selected Windows
schema/harness/Node tests passed 32 tests. The common code was synchronized to all
five task branches. Immutable runtime is platform-f838be4-archive1-installed,
wheel SHA256 45fad7a2f3f50fa98fd499ae44ed0982afde9205860319361185b9e291a1a179.

Actual installed SDK probes used a scripted loopback provider, with zero external
model calls and research_acceptance=false. In
`runs/standing-tools-sdk-20261011-a53f1ac025`, all four requests saw schemas without
the escalation fields and forged arguments were denied. The original executor
also refused ordinary workspace-write commands because this Host has no usable
sandbox backend. This is preserved fail-closed behavior, not OS canary isolation
proof. The initial probe
`standing-tools-sdk-20261011-540b5ecb90` did not retain detailed SDK events and its
report remained incomplete; it was not rewritten as success.

The separate explicit dev-open probe
`runs/standing-tools-sdk-20261011-56e6a60451` verified actual allowed file IO, absent
fields, and forged-call refusal, with its report ok=true. It also demonstrated
that danger-full-access can write outside the workspace, as expected; it does
not close private-data isolation. Both probes retain actual diagnostics/events.

A fresh real gpt-6-luna / Responses run is
`runs/user-source-api-20261011-1aac130b05/run`, controller1901571, output128000,
timeout7200, explicit disabled mode, common runtime f838be4 and source example
plugin d8b98ba/version0.2.0. The launch script authored zero research candidates.
The existing user credential was passed via non-echoing stdin and stored only in
process memory; launch configuration contains the environment-variable name.

The session completed normally: ok=true, stop=attempts, turns1,
completed_attempts2, returncode0. One SDK turn contained the entire model/tool
loop; two outer turns were not required. Agent submitted `att-171645301e`, read
its actual 1.0 feedback, wrote a revised source program, submitted
`att-a756acb9ba`, read its actual 1.0 feedback and explicitly chose the second.
The revised program adds a dedicated function, input checks and UTF-8 handling;
its parsed AST differs, not only filename/whitespace.

The retained native audit at
`run/control/source_native_sequence_audit_20261011.json` passed all 11 consistency
checks. Actual native calls/results were paired by returned call IDs. The two
submissions were background Bash jobs; their exact returned job handles were
matched to job_output results, rather than treating a launch as an ACK. Source
submission positions were 55/116, feedback95/142, and the exact revised source
write106. Candidate hashes matched stored receipts, actual output artifacts were
independently rehashed, authority/retention identities matched, and final choice
correlated to both native commands and Agent Gate events. Initial audit logic
without background-job correlation failed its submission checks; this was an
auditor coverage issue, not a rewritten Agent run or new scoring request.

This is a real autonomous user-plugin source task acceptance on dev-open Linux,
not research improvement, hard isolation, live reconnect, or five-paper closure.
Both sources scored1.0. The installed example/plugin flow used the shared Kernel
and configuration entry; the compatibility change is generic Harness glue.
The original source-task failures are retained. No GPU service was launched for
this API run. The full five-task/isolation/recovery/recursive/external-user goal
remains active; Gödel's sixth question remains shelved.
