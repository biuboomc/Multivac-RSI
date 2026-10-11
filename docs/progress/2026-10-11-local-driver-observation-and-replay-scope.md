# Local Driver observation and private replay scope

The second local-Driver GPQA episode is
`gpqa-local-driver-20261011-d1601d73b3`, controller PID 1930284, runtime
`46570dd`. Agent successfully wrote its stop decision using the configured
shell composition. It nevertheless concluded that the pending baseline was
stalled and stopped at zero candidates. The retained native session contains
that explicit reasoning; do not replace it with a Host-authored continuation.
Its authorized reference is `ref-4971a9080a1847288d8c4169143676f5`.
Controller still drains that request; this is not a new research round.

Observed interface gap: `eval status` returned iteration counts without listing
the active baseline, while short waits showed pending with little timing
context. New generic status projection lists live evaluation handles, terminal
state, elapsed evaluation-backend time and the configured runtime timeout.
It does not report model/GPU progress or expose private evaluator diagnostics.
Observation timeouts remain separate from operation failure; feedback is not
consumed while a request is pending. Existing Agent stop and selection remain
its own decisions, with the task stop policy determining acceptance.

AI4AI preparation also changed: its offline replay policy now belongs to the
private execution Host, retaining the main Host's configured deployment role
for a connected local Driver. Both fresh and frozen-plugin restoration paths
receive the private replay scope. No offline capability requirement was relaxed.
Nested replay budgets remain separate in the current implementation; this
change does not close the outstanding all-role cumulative budget requirement.

Generality review:

* Lifecycle/timing is a common Broker mechanism, not a GPQA wait heuristic.
* Offline replay is a task-plugin execution requirement, not a Kernel switch
  based on benchmark or Driver model name.
* PJLab examples explicitly select the already-supported shell file-tool
  composition. Neither filesystem isolation nor native SDK code is weakened.
* A live service, a retained checkpoint or passing contracts does not prove
  an Agent-owned five-round research loop.

Commits: `1262198`, `3bb6074`, `8c5e766`, `dd09b05`. Latest immutable runtime
`platform-dd09b05-archive1-installed`, wheel SHA256
`23511bd1fd6f2ee71fbf83b2dfe869eddbc2fa7cbcc4c6c54793d517a575b9fd`.
Linux checks `platform-linux-contracts-20261010-1737e2e5b6`: 551 passed,
four upstream deprecation warnings, no model calls/GPU allocations.
AI4AI scope/frozen-plugin checks also passed on Windows; actual integrated
local-Driver AI4AI execution remains pending.

Next: finish observing/releasing the existing fixed baseline, then start an
independent GPQA episode with the richer status interface. The five task
acceptance reports and complete goal scope remain open; Gödel request six stays
shelved.

At 07:12:48 UTC, the second baseline completed full100=0.37. Controller PID
1930284 exited and Driver job `rsi-20261011-145810-847055-91261298` was confirmed
Stopped. New independent episode `gpqa-local-driver-20261011-088c4184cb`, PID
1932516, was submitted using runtime `dd09b05` and the richer status interface.
It is preparing services; no candidate or completed round is yet observed.
