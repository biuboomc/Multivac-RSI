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

Subsequent review caught another potential fixed choice: composition itself.
`composition.adapter` now selects a registered user backend, with its reviewed
runtime/policy fingerprint. Declared child targets cannot be overwritten by
runtime options. Default policy rejects unknown knobs instead of ignoring them.
Changed-selector/required-context/no-ignored-option tests raise the current
Windows focused result to55 passed. The custom compositor test proves selection
and contract forwarding, not that an arbitrary user's algorithm scores correctly.

Installed original default runtime7708da0 passed441 Linux common/task checks in
`process-identity-contracts-20261011-d96ac32ea4`; changed selector needs its own
current-runtime Linux verification. All imported modules, including group/config/
runtime/RunIntent, were compared against committed LF source.

Installed public-plugin diagnostic `installed-group-demo-20261011-86f6e4be50`
passed6 checks: independent plugin bytes/entrypoint path, both configured suites,
separate1.0 and1/3 metrics, same candidate digest, distinct protocol fingerprints
and actual component lifecycle records. This is evaluation-only custom-plugin
execution, with zero model calls/GPU leases and research_acceptance=false.
The previous `...-81dfb15ffe` remains failed: no-build-isolation used obsolete
setuptools and produced an empty UNKNOWN wheel despite pip returning success.
A wheel built against declared requirements was byte/metadata/entrypoint checked
before immutable installation; no global environment was modified.
Plugin wheel SHA256:
`13535510a2fc88c1cd3109785ac871e53bd466d1e272608c9cc03b878e4cabf8`.

Existing Inspect AI documentation records real tool/image inputs and a small
Agent-owned loop. Those retained runs require direct receipt re-audit before
updating the current acceptance index; old documentation alone is insufficient.
