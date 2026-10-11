# Driver-request budgets and cooperative stop

Status: implementation required. Trigger: real AAR SDK usage is not reaching the shared LLM ledger; the existing finite run budget therefore did not stop model calls. This work is part of P0-C in the full 2026-10-08 goal, not a new definition of completion.

## Required behavior

Every driver model request, including tool-loop steps, retries and compaction calls, passes through a trusted control-plane budget boundary before it reaches a remote provider or local serve. Driver and target identities remain separate. Kernel does not branch on Gemini, Luna, MiniCPM, rjob or a benchmark. Provider normalization, streaming and model limits belong to the driver transport plugin.

Preserve configured output allowance (Luna 128000, Gemini 65536) and timeout7200. Reject a request that cannot fit its reserved token bound; do not silently lower its generation allowance. A zero LLM budget permits non-LLM verification tasks but permits no driver request. Finite-budget enforcement must not be falsely advertised by an unmetered harness.

## Work packages

1. Add durable reservations and settlement to shared Budget. Reserve a declared conservative request bound atomically before dispatch. Pending/unknown requests retain their reservation across restart. Reject conflicting reuse of an identity, duplicate settlement, invalid/nonfinite counters, settlement beyond the admitted bound, and corrupted ledger state. Keep operation-specific budget availability separate from completion of already admitted compute/evaluation work.
2. Add a driver transport service selected by run configuration. Existing `AgentDriverSpec` selects provider/local endpoint, protocol, identity, allowance and timeout. A trusted service holds upstream credentials, assigns request IDs and normalizes provider usage; Agent tools cannot create billing receipts or release reservations. User transports declare metering/bounded-input/streaming/cancellation capabilities. Refuse startup when the run requires a capability the transport cannot provide.
3. Route DSH provider traffic through that service for both Chat Completions and Responses, preserving tool events and streaming bytes. Bound input and output conservatively before upstream dispatch; input-bound strategy must be explicit and actually enforced, not an approximate tokenizer presented as a hard bound. Local serve uses the same boundary, with declared usage normalization. Network enforcement and credential isolation remain separately verified backend requirements; a proxy alone does not prove bypass is impossible on dev-open workers.
4. Persist exact settlements once. Reasoning output is already included in completion/output; cached tokens are normalized without counting the same provider input twice. Terminal API usage is authoritative for the new transport. Failure before dispatch releases reservation; sent-but-disconnected/usage-missing requests retain uncertain reservations and do not automatically retry. Repeated delivery of the same receipt must not charge twice; a new upstream request is a new charge.
5. Integrate budget termination into the harness/coordinator. Budget exhaustion stops new model requests, allows already admitted evaluator work to finish, and records a typed stop reason. Use supported Agent cancellation and persistence flush; retain a complete final native prefix before worker release. Test abort while streaming and while a tool/evaluation is pending. If capture fails, retain the error and refuse a fabricated recovery checkpoint.
6. Reconcile historical runs only from explicitly selected, validated native/usage evidence. Bind run/session, archive digest, request/attempt or native sequence, and original budget. Distinguish SDK normalized usage, provider receipts, missing usage and invoices. Never rewrite the original historical usage as if it had been enforced. Do not resume exhausted AAR using ledger0; do not reissue Gödel request6.

## Code areas and checks

- `budget.py`, `tests/test_budget_resume.py`: admission/settlement/replay/concurrency/crash-state contracts; no restart can reset held reservations or cumulative charges.
- `agent_driver.py`, `agent_process.py`, `run_config.py`, driver-service plugin: configuration/capabilities, service startup and independent driver/target identity.
- `runner/engines.py`, `own_loop.py`, DSH loader/provider glue: actual request-boundary gating, typed exhaustion and cooperative stop, generation allowance retained.
- `runner/native_checkpoint.py`, `run_resume.py`: stopped-stream/checkpoint behavior and refusal of missing/invalid successor prefixes.
- Protocol tests: synthetic streaming fixtures with real Responses/Chat usage, cached input, reasoning, compaction, successful HTTP with failed diagnostic write, and disconnect after dispatch. Tests must ensure diagnostic failure never resends the upstream request.
- Installed SDK smoke with a local scripted provider and no external API calls: multiple tool-loop requests, exhausted budget blocks the next upstream call, complete retained native checkpoint, exact usage receipts and no duplicate charges on recovery.
- Real fresh bounded driver run only after those checks pass. Retain original failed runs; do not modify their fixed evaluator protocols or research candidates. Verify current task branches receive common code before final five-task acceptance.

## Acceptance and scope

Evidence must show a request blocked before upstream dispatch, durable measured/uncertain usage across controller restart, valid cooperative-stop native state, and terminal resource receipts. A unit test of `charge_tokens()` or a final SDK aggregate alone cannot satisfy per-request enforcement. This work must progress through the trusted transport and actual harness loop rather than stop at an accounting-only utility.

After the accounting/cancellation gate is verified, finish AAR native scoring/final audit within the legal budget and checkpoint rules, then return to the complete five-task/isolation/evaluation-library/recursive/external-user requirement matrix. Raising an old run's budget requires an explicit new user configuration; do not infer it from replenished NewAPI balance.
