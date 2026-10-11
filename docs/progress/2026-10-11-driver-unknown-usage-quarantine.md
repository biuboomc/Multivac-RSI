# Unknown-usage quarantine for proxy requests

The proxy now refuses a new dispatch while its shared Budget contains any uncertain driver-request usage. It also refuses an identical operation/payload binding while an earlier request is reserved/dispatched. These checks run under the same Budget lock as admission, persist through ledger replay, and do not depend on the SDK preserving an HTTP request ID or body during retries.

The policy is intentionally conservative for the shared budget: independent changed requests are also blocked until uncertain usage is explicitly settled. It is not a guessed zero charge, an automatic reservation release, or a new paid retry. Once a prior request completed and settled, an identical payload can be a legitimate new generation and is admitted normally. Stable logical request-ID deduplication remains a separate requirement for completed-response replay.

The generic Budget option is explicit; the scoped driver proxy always enables it. Rejection returns HTTP400/usage_unresolved before a new upstream dispatch. No provider message/body is exposed. User/Host reconciliation must provide actual terminal usage or preserve the uncertain reservation; it cannot clear it by pretending the request was never sent.

Selected Windows stream/request/driver/budget checks passed112 tests. They cover uncertain usage with changed body after restart, identical in-flight requests, and repeated legitimate completed requests. `scripts/probe_dsh_driver_budget.py --fault-mode truncated` adds a zero-paid-call actual-SDK scenario: a provider stream closes without terminal usage, then the SDK attempts another turn. The probe must show one upstream request, no settlement,64 tokens held and a valid complete native checkpoint. It is not accepted until actually executed on the installed corrected runtime.

Uniform startup/worker assembly, production bound capability, completed SDK retry identity, and trusted typed stop classification remain open. The full platform objective remains unchanged; do not resume the exhausted AAR run or reissue Gödel request6.
