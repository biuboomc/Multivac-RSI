# Actual SDK budget rejection and complete checkpoint

This is installed SDK/transport evidence, not a paid research run or complete platform acceptance.

## Evidence

Common runtime `platform-a9af8d1-archive1-installed` was installed from the committed LF archive, with wheel SHA256 `4906107fc6b9d2be9afa93176beff556948af8e6dde5e5f905cac09482415d0b`. It includes the previously committed scoped HTTP/SSE transport. The active AAR runtime was not replaced.

The installed DSH0.1.5rc1 SDK used its supported pi-ai provider overlay to connect to the scoped proxy. A local scripted provider emitted two Bash tool calls (`:`), each with fixed64-token terminal usage. The run budget128 admitted exactly those two upstream requests. The next SDK model request was rejected before reaching upstream. Both admitted payloads retained max_tokens128000. The provider's fixed64-token bound is a fixture contract, not a bound for arbitrary real providers.

Initial probe run `sdk-driver-budget-proxy-20261011-c282254a67`:

- upstream requests2, settled ledger entries2, remaining tokens0;
- actual tool/call events for `scripted-call-1` and `scripted-call-2`, with corresponding tool/result events;
- SDK finish_reason `error`,23 returned events;
- complete native checkpoint validated, minimum_seq26;
- checkpoint archive SHA256 `9545d942651dada561945eb6090fbe9430c52e7a9745bf43bc529d9571938154`;
- external model calls0, GPU leases0, research_acceptance=false.

The parameterized public script was then executed independently on the same installed SDK/runtime. Run `sdk-driver-budget-proxy-20261011-5e4b9fc1a2` also passed, with identical request/usage/allowance counts and a valid minimum_seq26 checkpoint. Its archive SHA256 is `af4d960b6086fb2d07d05858dbe04ccaedfc0909e8c71176dca826707db1fe4f`.

This verifies that a normal budget-rejection response allows the SDK to complete a native turn and retain a runnable checkpoint. It differs from the earlier out-of-band operational shutdown of AAR, which preserved an audit trace but failed runnable checkpoint capture. No original failure was rewritten.

## Public diagnostic

`scripts/probe_dsh_driver_budget.py` accepts `--output-root` and optional `--sdk-path`; it has no H-cluster paths or real provider credentials. On a supported Linux SDK installation, with rsiplat importable:

```bash
python scripts/probe_dsh_driver_budget.py --output-root /path/to/independent-runs
```

The probe runs in explicit dev-open/danger-full-access mode, uses only the fixed no-op tool, and retains events/ledger/checkpoint/report in a fresh directory. It does not prove filesystem/network isolation, actual model inference or autonomous research. Its native checkpoint exporter requires the supported Linux zstd runtime.

## Remaining work

The SDK's turn/end error uses `PI_AI_ERROR`; the proxy's structured `budget_exhausted` marker is present in its wrapped message. This does not yet yield the platform's typed `budget_exhausted` stop. Classification must use trusted configured-proxy context, rather than matching arbitrary model/provider text.

Uniform RunConfig/Host/worker assembly, enforced production bound plugins, SDK logical request/retry correlation and typed loop termination remain incomplete. The probe supplies its proxy binding directly through public SDK configuration; it does not prove the ordinary configured platform entry point currently selects it. Unknown-usage/retry failure scenarios also need installed-SDK verification before paid experiments.

AAR accepted candidate att-1f4047630c remains in its original pending evaluation, with285 requests/replies at the last observation and evaluator582 live. Its Agent is stopped; it has no runnable successor checkpoint or final selection. Gödel request6 remains shelved. The full five-task/common-runtime, hard-isolation, evaluation-library, recursive and external-user scope remains active.
