# Configured Compute worker SDK budget proof

Common implementation `c02c89db98665a0a40fe1e2b63deed6233200318` adds
`--worker-launch-json` to the public configured-entry diagnostic. It reuses a
reviewed Compute backend, pinned image and Gate address, creates a separate
Host/ledger/workspace, stages the committed platform snapshot, and invokes
`run_configured_worker` without mocked provision, exec or SDK methods.

Runtime `platform-c02c89d-archive1-installed`, wheel SHA256
`3dee4beaa192d1ad20626e6dbb45b99a5c361f558d43b75535e7b406bb04f797`.
Worker image `rsiplat-agent-runner@sha256:8c3221357e8b806ab89eaedd4db53eeae40464f008db2ab1fc5e51f586b366a9`
in the configured PJLab ailab-project registry.
Each worker requested **0 GPU, 2 CPU, 8GB memory, 20GB disk**. The rjob backend
performed scheduling; the worker ran the actual DSH SDK native tool loop.
No paid model inference, evaluation, training or research candidate was requested.

## Actual evidence

All paths below are under `/mnt/shared-storage-user/account/rsi/runs/`.

| Diagnostic run | Stop | Upstream requests | Settlements | Remaining tokens |
| --- | --- | --- | --- | --- |
| `sdk-driver-budget-proxy-20261011-6cf3cb3f28` | `budget_exhausted` | 2 | 2 | 0 |
| `sdk-driver-budget-proxy-20261011-8f9c56d527` | `driver_usage_unresolved` | 1 | 0 | 64 |

Both `report.json` artifacts have diagnostic `ok=true`, all ten checks true:
typed stop, retained checkpoint, preserved 128000 generation allowance, no extra
upstream dispatch, settlements and remaining budget, original driver preserved,
bounds plugin closed, Gate closed and lease state RELEASED.
The intentionally stopped Agent reports remain `ok=false`/returncode1.

Native checkpoint SHA256/minimum sequence:

- Budget: `ef04da5c54cee9a2ee6e5d620d762d2b07423096dc0d4c7942c343cf697eb6e6`, 26.
- Unknown usage: `1220fb9aace81008ef4705b21d34cb1d7285584e1ca58f80066ab51533cf4fe2`, 19.

Host controller records are `driver-worker-controller-20261011-cff765bf61`
(PID1913313) and `driver-worker-controller-20261011-1d850d33dd` (PID1913541).
Independent observation confirmed both processes exited and scheduler jobs
`driver-entry-proof-20261011-105254-28040f-75833228` and
`driver-entry-proof-20261011-105340-422862-21419250` were Stopped, replicas STOPPED.
No user storage was deleted. Original running experiments were not replaced.

Windows selected regression suite passed122 checks. The first broader invocation
named nonexistent stream test modules and collected no tests; the corrected
selection used `test_driver_stream_budget.py` and `test_driver_request_budget.py`.
Implementation and prior local-entry proof were synchronized to all five branches.

## Scope and remaining gates

This verifies the configured local **and** real Compute-worker launch chains,
native SDK requests through the scoped Host proxy, stops, evidence retention and
resource cleanup. The 64-token bounds adapter remains a diagnostic for the fixed
provider only, not a production API/tokenizer/context bound. The diagnostic uses
dev-open roles and an unused explicit fixture evaluator; it is not physical
isolation acceptance, paid inference or autonomous research evidence. It stages
the committed runtime while image dependencies supply the SDK.

Next implement/verify production enforceable request bounds for configured local
serve/API drivers and resolve known-response downstream-loss retry identity.
No fresh paid Agent run should bypass these gates. The five-task current-runtime
acceptance, training adaptation reports, physical isolation, LLM/VLM/Agent library
acceptance, multi-role budgets, N-layer RSI with safe replay/reconnect and external
user acceptance remain active. Do not treat these two diagnostics as five-task
reproduction completion.

AAR original evaluation was independently observed live at epoch1791686961:
controller1902754 and native evaluator582,614 replies/626 requests/615 claims,
no final native output or selected candidate. These are mailbox counts, not
scores. The stopped Agent's missing runnable checkpoint is not repaired by this
new diagnostic. Gödel request6 remains shelved, without model substitution.
