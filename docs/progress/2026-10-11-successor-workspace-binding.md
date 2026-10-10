# Successor checkpoint workspace provenance

RunResume now accepts explicit predecessor_episode configuration. It never picks
a session by recency. It checks same-run controlled episode layout, symlinks,
frozen session/workspace, request/Monitor correlation, terminal failed Agent and
controller evidence, original worker binding, retained archive/session digests,
and exact native-record extension of the prior checkpoint. Repeated successor
episodes retain their original root or legacy-collector provenance.

The original collector is validated against its own original checkpoint. It is
not rebound to newer native bytes. Old root metadata conflicts still reject the
resume; original run_config, workspace mapping, failure reports and evaluations
remain retained. The selected predecessor path and derived provenance are written
only into the new continuation claim. Successful/active/unbound predecessors and
modified native prefixes cannot authorize a new worker.

Selected recovery/budget/AAR setup tests passed on Windows; the symlink test was
skipped because this user cannot create a Windows symlink. Fixtures deliberately
use an identity decoder, so they are not proof of actual zstd restore or model
execution. The two-successor test verifies lineage back to the original collector.

A read-only actual AAR preflight of the new validator passed:
`runs/aar-20261010-e6eccae5e6/operator_recovery/successor_episode_preflight_20261011.json`.
It checked the actual retained successor archive, minimum_seq8295, input_seq8185,
and predecessor `control/resumes/b8a592f53ba9de56dcecdf3fde039d0199e3640213ffc2c3c0a1f5bd35373f5b/retry-0002`.
The derived binding source remains explicit_legacy_collector. The preflight made
zero model calls, zero evaluations and zero leases. It did not claim a recovery
episode or start an Agent. The earlier failed preflight remains separately retained.

Next: deploy committed common runtime, verify retained services and cumulative
budget/deadline, then launch a recreated worker under the original frozen AAR
configuration. Agent must decide what to submit next; Host must reuse completed
scores and must not choose or synthesize a research candidate. This does not add
live worker reconnection or close the full platform goal.
