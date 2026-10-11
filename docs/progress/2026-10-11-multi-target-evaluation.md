# Multi-target execution and generality review

Authoritative code inspection found UnifiedEvaluationConfig accepting multiple
targets and projecting them to the Agent while TaskPackage synthesized runtime
evaluation from only primary. This was a real execution/configuration mismatch.

Implementation compiles multiple configured targets into an evaluation_group
plugin, retaining one candidate/attempt lifecycle. Each registered evaluator
negotiates capabilities and receives the same frozen artifact/context. Metrics
are qualified by target ID, never averaged. Private component logs/receipts and
usage stay Host-side. Full completion requires all components; mutation or
wrong identity/metrics rejects success. Completed aggregate restoration performs
no scoring; live reconnect and running cancellation are not advertised.

Generality decision: this is a cross-task composition mechanism, not a new
benchmark/library branch. The registry and backend lifecycle already exist.
Kernel compiles configuration and protects projection; task/library plugins
keep data, scoring and environment semantics. A user entry point is tested as a
component without changing group code. No provider, scheduler, model or task
name is used as a dispatch condition. Sequential execution and same artifact
kind are documented capabilities; unsupported compound candidates/stops fail
rather than silently narrowing the objective.

Windows50 focused checks passed: real command subprocesses, independent plugin,
all-target scoring, namespaces, privacy, preflight negotiation, component failure,
candidate mutation, completed restore without dispatch, authority conflict,
configuration and existing lifecycle contracts. This is not official library
acceptance, paid Agent execution or a completed five-task reproduction. Linux
and installed-plugin diagnostic remain to be observed before broader claims.

Existing Inspect AI documentation records real tool/image inputs and a small
Agent-owned loop. Those retained runs require direct receipt re-audit before
updating the current acceptance index; old documentation alone is insufficient.
