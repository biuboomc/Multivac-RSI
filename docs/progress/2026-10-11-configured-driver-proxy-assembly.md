# Configured Host driver transport assembly

The optional `agent.driver_transport` configuration now selects a Host-owned scoped budget proxy for local_process and compute_worker. It is validated and frozen with the original Agent selection. Runtime-only driver endpoint, proxy scope and credential replace the upstream credential without changing the original model, protocol, allowance, timeout or frozen run configuration.

Example shape (the named plugin must be installed and actually enforce its bound):

```json
{
  "driver_transport": {
    "kind": "budgeted_proxy",
    "bounds_plugin": "user-enforced-bounds",
    "options": {},
    "listen_host": "0.0.0.0",
    "advertise_host": "CONTROL_HOST_REACHABLE_FROM_WORKER",
    "port": 0
  }
}
```

The address fields describe generic network reachability, not rjob or a cluster convention. Local processes default to loopback. Compute workers require an explicit advertised address and connected runtime role. Local process assembly retains its dev-open-only restriction. This proxy does not itself supply physical network confinement or a worker tunnel.

Bounds providers use explicit entry point group `rsiplat.driver_bounds`. Exactly one selected name must exist. Its factory receives `driver=AgentDriverSpec` and configured options, returns `capabilities()` with version `rsiplat.driver_bound.v1`, `enforced_total_tokens=true`, and a list/tuple of supported protocols, plus callable `bound_request(operation,payload)`. The bound covers total input/output and must be genuinely enforced/proven by the transport. No built-in guessed bound, output-allowance substitution or production provider claim is fabricated. Optional `close()` releases plugin resources.

Unsupported harnesses, invalid/missing plugin selection, unsupported capabilities, missing credentials, invalid local isolation or worker address/network requirements refuse assembly. Capability declaration/validation is not behavioral proof of an arbitrary user plugin; production adapters still need actual contract verification. Existing configurations without driver_transport remain explicitly legacy/unmetered paths and do not gain a false budget-enforcement claim.

Local launch strips the original upstream-key variable from inherited process environment. Compute launch starts from explicitly configured environment. Both receive only the fresh proxy credential and a runtime scope identifier. No credential value is added to the frozen configuration or public progress records. The scoped service closes after the session; admitted request handlers account/drain before teardown.

The DSH bridge decodes its wrapped PI_AI_ERROR only when a structured platform_driver_error envelope matches the Host-selected proxy scope. Arbitrary budget words, foreign scopes, other error codes and ambiguous JSON are not accepted. Autonomous loop outcomes distinguish budget_exhausted and driver_usage_unresolved from turn_error. This is scoped routing/classification under the trusted configured transport; it is not a claim that a dev-open Agent or malicious Host plugin cannot forge local state.

Selected Windows configuration/worker/process/recovery/stream/request/session tests passed172 checks with1 POSIX skip. Earlier positive binding fixtures used the strict default GPU Host; after adding the necessary local isolation refusal,3 fixture cases failed as expected at that earlier guard. The fixtures were corrected to declare local dev-open mode; the guard was not weakened, and the original failed check remains reported. Credential replacement, cleanup on capability failure, worker address refusal, runtime-only overrides and scoped-error classification are covered. These mocks do not prove the entire configured entry point on the actual SDK.

Next: build/install the updated common runtime, exercise the configured local and Compute assembly with installed SDK and a correctly bounded scripted provider, then verify typed stop/report/native checkpoint/resource cleanup. Production enforced-bounds plugins and completed-response SDK retry identity remain open. Do not resume exhausted AAR or reissue Gödel request6. The complete five-task, library, hard isolation, recursive and external-user objective remains active.

Common commitc3ec139 was synchronized to all five task branches and installed
immutably as `platform-c3ec139-archive1-installed`. Wheel SHA256 is
`02d4d1a9d59355db28ad6868e9d26937e221a776727cafe3b4e16b55e5b294e3`.
Independent Linux run `driver-budget-contracts-20261011-a0f97c0a49` passed223
selected contracts, including the POSIX cases unavailable on Windows. Seven
installed modules were verified against committed LF source before execution.
Recovery fixtures also exercise identical source; this is not a claim every
subprocess import originates from the wheel. External model calls/GPU leases
were zero. The ordinary configured SDK entry still needs real protocol
verification; these installed tests include mocks for launch wiring.

The latest actual AAR observation remained pending: controller1902754 and
native evaluator582 live,332 replies/344 requests at the observation, with
no final receipt/selection. Its old frozen runtime was not replaced.
