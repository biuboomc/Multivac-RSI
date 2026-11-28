# Configured Host model clients

`configured_model_client(host, driver_spec, transport)` is a trusted Host context
manager. Agent stream proxies and Host-side Monitor clients now use the same
bound-plugin negotiation, deployment/process guard, token admission, measured
settlement and uncertain-use reservation. It yields the existing
`OpenAICompatibleDriver`; it does not change model selection, prompt semantics
or generation limits and does not expose credentials to a worker.

The transport uses the existing `budgeted_proxy` configuration envelope, though
the trusted direct-client context does not create a network proxy. Supply an
explicit `bounds_plugin` and immutable evidence options; optionally select this
Host's registered `service_binding` and process identity guard. Unknown routes
still require independently reviewed request bounds. A missing terminal token
receipt retains its conservative reservation, rather than reporting zero use.

AAR can opt into this client with `task_setup.options.monitor_transport` while
keeping its configured `monitor_driver`. Bound capability failures happen
before the monitor makes a provider call. The task setup owns the context and
closes it during cleanup. The old transport remains for historical compatibility;
it does not satisfy the final cumulative-use acceptance requirement.

This is a common mechanism usable by other task plugins. AAR can also select
`judge_transport`; all mapped judge models negotiate before HEVAL allocation,
and the native provider retains its YES/NO suffix, temperature0, output allowance
and separate provider-attempt journal. Each actual request additionally uses the
root token admission/settlement path. Missing terminal usage aborts without a
paid retry and retains its conservative reservation. Legacy transports remain
for historical compatibility and do not prove all-role metering.

The interfaces and failure paths are tested; fresh AAR acceptance still requires
verified route-bound evidence for its fixed monitor/judge models. Neither complete
all-role accounting nor a fresh AAR experiment is claimed. Fixed judge models
and prompts have not been replaced with the temporary Agent Driver.

## Request purpose, client disconnects and partial settlement (11-16)

`configured_model_client(..., purpose=NAME)` stamps `purpose` on every
token-request ledger row the client writes (reserved through settled). The
Agent's proxy uses `agent`, harness evaluations (`plan_harness`,
`gpqa_harness`) use `harness_evaluation`, and `budgeted_endpoint` uses its own
`purpose` argument (default `evaluator`). Rows written earlier, or by a client
opened without a purpose, carry none. `Budget.token_accounting()` sums settled
tokens by purpose (`by_purpose`, `unattributed`, `total`, `partial_settlements`),
`monitor_result.json` records it as `token_accounting`, and the console's usage
projection adds `tokens_by_purpose` and `partial_settlements`.
The Agent's proxy also stamps `client`, a tag naming the connection a request arrived on (12 hex characters; the ledger accepts `[a-z0-9]{4,32}`), on the admitting `reserved` row only; rows carry no format version, so a row written before this field existed, or by any caller other than the proxy, simply has none, and its only readers are the ledger's integrity rule (which refuses the tag on any later state or in any other shape) and the duplicate-dispatch comparison, which leaves it out so that a resend from a new connection is still refused as the same request (409 `request_already_sent`) instead of being read as ledger corruption.

Before either path forwards a Messages request, the proxy removes any
`thinking` block whose `signature` is the empty string and journals one
`driver_unsigned_thinking_block` event for the whole request, summing the
blocks it found (`found_blocks`, `dropped_blocks`, `kept_blocks`,
`thinking_chars_total`, `roles`, `reasons`, `first_message_index`,
`last_message_index`). One row per request and not per block: such a block
comes back on nearly every reply and the harness resends every one it has
accumulated, so a row per block grows with the square of the conversation
(measured 2026-11-24: 343 blocks over about 29 settled calls, the per-request
count climbing 1, 2, 3, ... 19) without saying anything the sums do not. A
gateway can return such a block -- one character of text, `thinking_tokens` 0
in the same receipt -- and then refuse every later request that resends it with
400 `invalid_request_format`; since the harness must keep the block as part of
the assistant turn and the history only grows, the session cannot recover
(measured 2026-11-23: five answers, then 58 refusals in an hour). Dropping the
block from that same history is answered normally. A block with a non-empty
signature is never touched, a request with nothing to drop is forwarded byte
for byte, and a turn made only of such blocks is left alone, because an empty
content list is a different refusal; that case is journaled with `dropped`
false and `reason` `turn_would_be_empty`.

When a `DriverStreamProxy` client goes away mid-reply (a write to it raises
`BrokenPipeError`, `ConnectionResetError` or `ConnectionAbortedError`), the
proxy reports `client_disconnect: true` and the journal event is
`driver_client_disconnect` (`driver_proxy.failure_event`), not
`driver_upstream_failure`. The stream is settled instead of being left
`uncertain`: with the counters the provider had streamed when the client left
(`settlement: partial_stream`; Messages streams report input up front and
cumulative output in each `message_delta`), or with the request's reserved
bound when the protocol counts nothing before its end (`settlement: bound`;
Chat and Responses streams). A stream whose terminal receipt already arrived
settles on that receipt. A `partial_stream` count is what the provider had
reported, so it can be lower than what the provider bills for tokens generated
after the last counter. Any other early close (Host shutdown, upstream error)
still leaves the request `uncertain` at its full bound. In a run with a token
cap, an `uncertain` request refuses every later request as `usage_unresolved`;
a settled disconnect does not.
