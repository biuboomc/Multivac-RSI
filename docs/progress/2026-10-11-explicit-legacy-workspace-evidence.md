# Explicit legacy workspace evidence

AAR's original readiness record identifies its session and lease but has no
workspace field. `rsi_mount.json` and the newer submission-workspace projection
are absent. This is missing historical metadata, not evidence of two recorded
workspaces disagreeing. Original records must not be fabricated or overwritten.

`RunResume` now accepts optional `legacy_workspace_evidence` only as an
explicit manifest path. It is used only when no original workspace mapping is
recorded; a conflicting mapping still fails. Evidence must be an independent
collector run receipt under the same runs parent, matching the original run,
retained workspace name, successful zero-GPU/no-model/no-evaluation collection,
session hash and dense sequence count. The checkpoint retention receipt must
independently bind the same collector, archive, session and sequence. The
continuation claim retains the evidence path/hash and derived mapping.

The verified mapping is exposed privately to trusted TaskSetup restoration.
AAR may consume its missing legacy projection from this evidence after
checking its existing package inventory and actual backend mount paths. It
does not create a fake original projection, recreate research files, pick a
method or reset any budget. Backend workspace restoration remains a separate
required capability; this is not old-process reattachment.

Local resume, run-config, AAR legacy staging and credential-diagnostic
selection passed with 53 indicators (exit zero), including wrong workspace,
wrong session, missing/contradictory retention, missing evidence, conflicting
original mapping and wrong task package. Real AAR service binding and research
continuation still require fresh preflight and actual execution evidence.
