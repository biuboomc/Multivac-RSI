# Durable driver-request admission: first implementation

Part of the full platform goal and the request-budget/cooperative-stop implementation plan. This does not close DSH tool-loop metering or resume the exhausted AAR run.

## Implemented behavior

`budget.py` now stores versioned `llm_request` reservation events and measured `llm` settlements. A Host-owned request progresses through reserved, dispatched, uncertain, settled/overrun or released states. A conservative transport-enforced **total input plus output bound** is reserved atomically before dispatch; this is separate from the provider's configured generation allowance.

Pending and uncertain bounds reduce available tokens and survive controller restart. Only a request never dispatched can be released. A replayed dispatch returns false, so transport code cannot send the same logical request twice. Repeated identical settlements are idempotent; changed identities, bounds, references, amounts, invalid transitions and corrupted history refuse recovery. Reservation metadata is explicitly versioned to avoid misinterpreting legacy `request_id` diagnostics.

Actual usage exceeding an admitted bound is still charged and retained. That bound violation freezes subsequent admission, including after restart. It is not discarded as an invalid receipt. NaN/boolean/negative configured budgets cannot bypass comparisons; a zero token budget denies model requests while leaving non-LLM work possible. Append/fsync uncertainty keeps the ledger fail-closed. There is one active Host ledger writer; this is not a distributed multi-writer locking implementation.

`driver_requests.py` supplies the generic Host request boundary. It binds an opaque request ID to exact operation/payload bytes, durably marks dispatch before the sender callback, and settles normalized terminal provider usage. A sent request with missing/invalid usage or a disconnect retains its whole bound. The component never retries the sender because a response, ledger write, or diagnostic fails.

`OpenAICompatibleDriver` optionally accepts a shared Budget and a required request-bound transport callback. Both local serve and remote compatible API clients use the same path. Responses and Chat Completions usage normalization counts raw input plus output once, including their cache/reasoning subsets. Duplicate response JSON keys, inconsistent/nonfinite usage and missing counters cannot become false zero-cost receipts. Valid usage is settled even if the response later fails its output-content contract.

The AgentContext facade recognizes the same request-budget owner and avoids adding its legacy text-length estimate again. A different or changed owner is refused before the call. Driver budget rejection is recorded as an operation rejection, rather than a provider outage.

## Verification

Selected Windows checks passed **142 tests**, with **2 POSIX-only skips**, in 11.72 seconds:

`test_driver_request_budget.py`, `test_budget_resume.py`, `test_agent_driver.py`, `test_provider_errors.py`, `test_provider_refusal.py`, `test_run_config.py`, `test_run_resume.py`, `test_godel_lease_contract.py`.

They cover concurrent admission/settlement, restart with uncertain usage, identity/payload conflicts, malformed histories, deadline recheck, legacy charges, overrun preservation, malformed provider usage, owner changes, and an fsync failure after receiving a terminal response. The persisted terminal receipt prevents a second network send after recovery.

A real standard-library loopback HTTP test used a fixed scripted provider: two requests consumed 14 of 19 tokens; the third request was rejected before reaching the server. Both admitted wire payloads retained `max_output_tokens=128000`. This is a real HTTP/driver-client contract test, with zero external model calls, not a genuine model/Agent research run. The scripted provider's seven-token request bound does not bound real providers or arbitrary prompts.

The first broadened test command named a nonexistent `test_godel_lease.py` and exited before collection. It was corrected to `test_godel_lease_contract.py`; the test suite itself was not changed to hide that command failure. Existing untracked `uv.lock` remains retained.

Common commit8041ed6 was synchronized to all five task branches. An independent
Linux installation `platform-8041ed6-archive1-installed` passed all144 selected
checks, including both cases skipped on Windows. Wheel SHA256:
`6e287caa146020fd479cba6443204a282d3617441887809a571880a4f0d35d55`.
Run `driver-budget-contracts-20261011-9e7906e9f1` retains the report and logs.
The four imported installed modules were independently compared byte-for-byte
with the committed LF archive. Recovery subprocess fixtures also use identical
committed source; this is not proof all fixture imports originate from the wheel.
No GPU lease or external model call was made by these contracts.

A subsequent compatibility correction accepts null optional cache/reasoning
details without discarding known input/output totals. Null required counters
and contradictory numeric details still refuse a receipt. The relevant Windows
budget/client tests passed79 checks after that correction. Its source is newer
than installed8041ed6; the older Linux result does not cover those four new
nullable-detail cases. The next transport integration must build and validate
the corrected source before a production driver run.

## Required next integration

The bound callback must come from a transport that actually enforces or proves its declared bound; a number or tokenizer estimate is not a hard guarantee. No production bound is fabricated here. Existing clients without Budget retain their legacy behavior and must not be advertised as enforcing finite budgets.

DSH uses its own internal streaming provider. It does **not** call this Python driver's `complete()` for its tool-loop steps. The next work is the trusted transport service and capability/configuration wiring, including streaming terminal usage, local serving, request correlation, and startup refusal when the required metering/bound capability is absent. Then verify the actual installed SDK with a scripted provider before any fresh paid driver run. Cooperative budget termination must retain a complete native checkpoint; the prior AAR transport shutdown failed that requirement.

AAR controller1902754 and native evaluator process582 were still observed live, draining accepted candidate `att-1f4047630c`; the Agent worker is stopped. No new Agent episode, provider call, score override, research edit or selection was made by this implementation. Its old frozen runtime/ledger were not replaced or rewritten. Final evaluation receipt remains absent. Gödel request6 remains shelved. All other five-task, isolation, evaluation-library, recursive and external-user gates remain open under the original objective.
