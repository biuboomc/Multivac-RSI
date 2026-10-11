# Configured local Host entry with actual DSH SDK

Common implementation: `4d7ee722a544c978fb42491d96f6985c515b1cc3`.
Immutable runtime: `platform-4d7ee72-archive1-installed`.
Wheel SHA256: `b928cf24eb8fce1755d4f47a9f5d3e3bb211c33c3ef32c473a7f360e165bc16b`.

The public diagnostic now accepts `--configured-entry`. It registers a run-local
entry point in `rsiplat.driver_bounds`, configures `AgentProcessSpec`, constructs
a real Host/gate/ledger, and invokes the normal `run_agent_process` subprocess.
The actual installed DSH 0.1.5rc1 runs its native tool loop. No launch or SDK
method is mocked. An explicit unused fixture evaluator satisfies launch wiring;
evaluation calls, external model calls and GPU leases are zero. This is transport
verification, not a research round or physical isolation acceptance.

The fixed provider ignores input text and declares at most 64 total tokens per
response. Its diagnostic bounds plugin is valid only for that scripted provider;
it is not a production input-token bound. The child PYTHONPATH includes the
identical committed source snapshot as well as the immutable wheel installation;
this does not claim every subprocess import originates from the wheel.

## Evidence

Under `/mnt/shared-storage-user/account/rsi/runs/`:

| Run | Expected stop | Upstream requests | Settlements | Remaining tokens | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| `sdk-driver-budget-proxy-20261011-96fc3a8a9d` | `budget_exhausted` | 2 | 2 | 0 | retained, minimum_seq 26 |
| `sdk-driver-budget-proxy-20261011-f2edaf3f4e` | `driver_usage_unresolved` | 1 | 0 | 64 | retained, minimum_seq 19 |

Both diagnostic reports have `ok=true`, all nine checks true: typed stop,
checkpoint retention, unchanged 128000 generation allowance, no extra upstream
dispatch, exact settlements/remaining budget, unchanged original driver spec,
plugin close, and gate close. Agent session `ok=false`/returncode1 represents
the intentionally induced failure; diagnostic success does not imply research
completion. Proxy close is the synchronous configured-transport context teardown.

Checkpoint SHA256:

- Budget: `25489f12a60e64b1c70807e6799204e33599c749e38c15fb1a9ab9f68a81f1c4`.
- Unknown usage: `b5df79eb9d5bb08e7deabd015e499d09673df30bbc9afe5ce8529d8c4cbdd1ea`.

Windows selected regressions: 32 passed. The default Python lacks pytest;
the repository `.venv/Scripts/python.exe` ran the checks. No dependencies were
installed to work around that difference.

## Actual defects found and repaired

First run `f90ba60e1e` on c3ec139 preserved metering/checkpoint but reported
`turn_error`: the built-in DeepSeek adapter flattened HTTP errors to bare text.
Scoped transport now uses the supported compatible adapter for `max_tokens`
as well as the other wire dialects, preserving structured scope.

Run `2f95ac3199` on 1b7fc53 exposed pi-ai unwrapping the outer `error` object.
The decoder now accepts either scoped envelope form without accepting plain
text or foreign scopes. It skips nested objects in a parsed envelope and rejects
multiple valid envelopes or duplicate keys.

Budget run `61b87b0fd3` on 03b02c6 passed. Unknown-usage run `c7ae4bbf31` retained
reservation/checkpoint but exposed HTTP400 mapped to `INVALID_REQUEST`, rather
than `PI_AI_ERROR`. Both SDK codes now require the same matching typed scope.
All failed diagnostic evidence remains in independent run directories.

These three implementation commits were synchronized to all five task branches;
Gödel task-specific engine changes auto-merged and were preserved. Its sixth
request remains shelved and was not reissued or substituted.

## Remaining full-goal work

Next verify normal Compute-worker assembly using the actual SDK and registered
bounds plugin, including transient credential and resource cleanup evidence.
Production enforceable request bounds and known-response SDK retry identity
remain open; do not launch a fresh paid Agent before the production bound gate.
The common-version five-task acceptance, full training adaptation reports,
LLM/VLM/Agent evaluation library coverage, hard isolation, N-layer RSI/replay/
reconnect, cumulative multi-role budget and external-user path remain incomplete.

AAR observation at epoch1791686596 confirmed original controller1902754 and
evaluator582 live, 525 mailbox replies/537 requests/526 claims, no final receipt
or selected candidate. These are transport counts, not scores. The stopped Agent
has no runnable successor checkpoint; this diagnostic does not repair that run.
