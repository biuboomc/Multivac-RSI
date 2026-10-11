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

Common commit is 854b355, synchronized to all five task branches. Immutable runtime
is platform-854b355-archive1-installed, wheel SHA256
98cdacd9c6d36926688acf68457674d029f1d6a2746a7993d5fbdc947a9c76db.
The selected recovery/budget/AAR setup tests passed all 60 cases on Linux, including
the symlink refusal test skipped on Windows. This still does not prove model or
OS isolation behavior beyond the explicit evidence checks.

The actual retained-service preflight passed and preserved the original deadline,
tokens and one completed candidate. It made zero new model calls/leases/evaluations.
Evidence is operator_recovery/successor_services_preflight_854b355_20261011.json.
The previously authorized key was provided through non-echoing stdin and retained
in process environment only; no credential value was added to launch/config files.

Controller1902754 was launched under the original frozen AAR configuration and
claimed control/resumes/3c3d3f0642a6e16a9997199072fcdc24e8b55fdf04ca98401d99cff3aa363e2e.
Live inspection confirmed the controller and actual worker readiness for
lease-ed80cdc4d2c1. No new completed candidate or final choice is claimed yet.
The original configuration/budget/evaluation records were not overwritten.
Agent must decide what to submit next; Host must reuse completed
scores and must not choose or synthesize a research candidate. This does not add
live worker reconnection or close the full platform goal.
