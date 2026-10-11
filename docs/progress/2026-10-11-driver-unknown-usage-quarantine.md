# Unknown-usage quarantine for proxy requests

The proxy now refuses a new dispatch while its shared Budget contains any uncertain driver-request usage. It also refuses an identical operation/payload binding while an earlier request is reserved/dispatched. These checks run under the same Budget lock as admission, persist through ledger replay, and do not depend on the SDK preserving an HTTP request ID or body during retries.

The policy is intentionally conservative for the shared budget: independent changed requests are also blocked until uncertain usage is explicitly settled. It is not a guessed zero charge, an automatic reservation release, or a new paid retry. Once a prior request completed and settled, an identical payload can be a legitimate new generation and is admitted normally. Stable logical request-ID deduplication remains a separate requirement for completed-response replay.

The generic Budget option is explicit; the scoped driver proxy always enables it. Rejection returns HTTP400/usage_unresolved before a new upstream dispatch. No provider message/body is exposed. User/Host reconciliation must provide actual terminal usage or preserve the uncertain reservation; it cannot clear it by pretending the request was never sent.

Selected Windows stream/request/driver/budget checks passed112 tests. They cover uncertain usage with changed body after restart, identical in-flight requests, and repeated legitimate completed requests. `scripts/probe_dsh_driver_budget.py --fault-mode truncated` adds a zero-paid-call actual-SDK scenario: a provider stream closes without terminal usage, then the SDK attempts another turn.

The actual installed-SDK fault probe passed in
`sdk-driver-budget-proxy-20261011-4bdfa9b8ad`, using immutable
`platform-1de86f6-archive1-installed`. Wheel SHA256 is
`af1525e6ae303431127e9d8849913b67552be741ea3347eac9eb4204636e6fe7`.
Exactly one request reached the scripted provider; its wire allowance stayed
128000. No settlement was invented, the full64-token reservation remained,
and64 tokens were available from the original128 budget. The second actual SDK
turn returned error without another upstream request. The complete native
checkpoint validated at minimum_seq27, archive SHA256
`dad0fd4095956c217423f14ec2f6b98af32fd9d83a7a1c4fa5ac8664546cbe0d`.
The probe made no external model call, allocated no GPU and has
research_acceptance=false. This is evidence for SDK uncertainty quarantine,
not typed platform stop classification or a real Agent research acceptance.

Uniform startup/worker assembly, production bound capability, completed SDK retry identity, and trusted typed stop classification remain open. The full platform objective remains unchanged; do not resume the exhausted AAR run or reissue Gödel request6.
