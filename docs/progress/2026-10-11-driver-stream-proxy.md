# Streaming request accounting and scoped HTTP proxy

This continues the full platform objective. It does not yet close configured DSH metering, cooperative checkpoint capture, or five-task acceptance.

## New implementation

`driver_streams.py` parses OpenAI-compatible SSE across arbitrary byte/UTF-8 and LF/CRLF boundaries. Chat requires a valid usage event and complete DONE marker. Responses requires completed/failed/incomplete terminal status with consistent usage. Creation/delta events cannot become final usage. Conflicting identities/receipts, duplicate JSON keys, malformed counters and oversized frames poison the parser; an earlier valid-looking fragment cannot be reused afterward.

`BudgetedDriverRequests.execute_stream()` reserves and durably dispatches before calling the sender, forwards exact original bytes, and settles measured input/output once. A disconnect before terminal usage retains the full uncertain reservation; a disconnect after a valid terminal receipt retains the known charge. Failed/incomplete responses can still have known billable usage. Sender cleanup and persistence failure never trigger a resend. Admission is lazy at first iteration, which must happen before a successful HTTP response is committed.

`OpenAICompatibleDriver.stream_request()` implements the actual HTTP streaming sender for both local serve and remote compatible APIs. It requires the request-budget transport, selected model and stream mode, rejects ambiguous JSON request keys, and preserves the serialized body. Generation allowance is not lowered. Event/chunk byte limits are separate transport bounds, not estimates of token usage. Streaming usage is authoritative in the request ledger; the legacy complete-only DriverUsage counter does not measure this new raw-stream entry point.

`DriverStreamProxy` supplies an authenticated SSE endpoint for harness providers that own their HTTP clients. Callers receive a fresh scoped credential; only the Host sender uses the upstream credential. It admits only the selected protocol/model. The model-list endpoint is local metadata and makes no upstream model request. Request-body length/encoding limits and socket timeouts bound ingress. Budget rejection returns HTTP402/budget_exhausted before successful stream headers or any upstream send. Provider exception bodies are not exposed. Shutdown stops acceptance and waits for accepted request handlers to account/finish.

The proxy's existence does not prove physical network isolation, input-token bounds or secret isolation against an unconfined process. A transport must actually provide its conservative total-request bound. These are separate capabilities and verification gates.

## Tests

Selected Windows checks passed **174 tests**, with **1 POSIX-only skip**, in14.87s:
stream/request budgets, budget recovery, driver clients, provider error/refusal classification, configured runs and run recovery.

The stream contracts include one-byte UTF-8 fragmentation, multiline SSE, split CRLF, exact byte forwarding, incomplete usage, malformed/changed IDs, conflicting usage, downstream close, network error after terminal usage, failed responses with usage, persistence failure after response, and no duplicate dispatch after restart.

Real loopback HTTP tests verify both proxy protocols, credential separation, body preservation, pre-dispatch denial and unchanged max_output_tokens128000. These servers are scripted fixtures, not real LLMs. They make zero external model calls and allocate no GPU. Their declared request bounds apply only to those fixed providers; no production bound or SDK autonomy is inferred.

## Remaining integration

1. Register/configure the trusted driver transport and its actual bound capability; connect it to the unified Host startup and worker relay without exposing upstream keys.
2. Route actual DSH internal streaming requests through this endpoint and validate the installed SDK using a scripted provider. A Python client stream test cannot prove the SDK uses the proxy.
3. Bind SDK logical request/retry identity to durable admission. The proxy currently assigns a new admission for each HTTP POST; it does not yet deduplicate a provider SDK retry across separate HTTP requests. Our sender does not retry, but a harness may. Unknown usage must not cause an uncontrolled paid retry.
4. Propagate typed budget termination to the autonomous loop and verify complete native checkpoint retention on the actual SDK. Do not use the prior operational shutdown as proof; its checkpoint capture failed.
5. Build/install this updated source and run relevant Linux/SDK checks before a fresh paid Agent run. Do not modify the exhausted AAR ledger or resume it merely because its legacy token counter is zero.

AAR was reobserved live on controller1902754 / native evaluator582 with285 requests and285 replies, accepted candidate att-1f4047630c still running, no final selection/native receipt. The Agent remains terminal with checkpoint_capture_error and its worker stopped. Ongoing fixed evaluation is separate from these zero-external-call contracts. Gödel request6 remains shelved. The original five-task, permission/isolation, library, recursive and external-user scope remains active.
