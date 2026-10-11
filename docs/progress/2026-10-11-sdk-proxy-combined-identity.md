# Actual SDK and strict budget proxy: completed response lost in transit

Run `sdk-proxy-combined-20261011-77762d34a8` combined installed DSH0.1.5rc1,
the optional identity client, strict DriverStreamProxy and durable request ledger.
A controlled relay consumed the first successful/settled proxy response but
returned503 to the SDK. SDK retry carried the same identity and exact body;
the proxy refused409 without contacting upstream again. A subsequent independent
SDK turn carried a new ID, completed and settled normally.

All7 checks passed: retry refusal, identical retry ID/body, new-request success,
two upstream calls, two charges,6 tokens after the first logical call and12 after
both. The original allowance128000 was retained. Upstream responses and the
token bound were fixture-owned; no paid model/GPU or research iteration occurred.
This is real SDK/proxy/ledger integration, not a production provider bound proof.
First SDK finish=error is intentional: no completed response replay is implemented.
Do not report the lost-response episode as successfully recovered.

The SDK fixture selected bounded native retry mode normal/maxRetries1. This
avoided the previous always-mode fixture convention becoming a production
retry loop. Current refusal gets a typed driver_request_already_sent classification
only from the Host-selected structured proxy scope. Agent-owned loop preserves
that failure reason; it does not silently create a new research request or stop
as if the Agent chose to finish. Windows17 relevant classification/transport/
refusal checks passed. Plain text or another scope cannot impersonate refusal.

Generality review: the common error decoder understands a transport outcome,
not model/task semantics. Native client mechanics remain optional plugin code.
No existing research run was reset, resumed or silently configured. Cold restore,
completed response replay, tool-effect dedup, auxiliary/Responses/multisession
acceptance and real provider request bounds remain required. The full goal stays
active; these integration checks do not replace the five final reproductions.

Current runtime521a9b6 repeated combined SDK/proxy verification in independent
run `sdk-proxy-combined-20261011-e57f911366`: all8 checks passed, including actual
SDK error decoded as driver_request_already_sent for the selected proxy scope.
Installed Linux common/task checks passed467 in
`process-identity-contracts-20261011-c6a79eb71e`. Runtime wheel SHA256:
`4a248ded9021178c31cdf63803c90f4ea23b13c1a72288f11bebc1a33b3967d1`.
Code and evidence synchronized to five task branches. The SDK client extension
remains opt-in; existing research episodes were not patched or restarted.
