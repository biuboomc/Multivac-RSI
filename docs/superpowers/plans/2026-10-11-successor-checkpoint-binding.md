# Explicit successor checkpoint provenance

The AAR successor preflight failed because original root metadata predates the
workspace-binding field. Its completed recovery episode already retains a real
worker binding, terminal report and successor checkpoint. Do not replace original
metadata or reuse a legacy collector report for a different checkpoint.

Implement an explicit predecessor_episode path in RunResume. Require it below the
same run's control/resumes; reject symlink/outside paths. Bind its request, worker
ready metadata, terminal failed Agent report, terminal controller outcome and
retained checkpoint to the frozen session/workspace and actual archive hashes.
Reject active predecessors and normal successful stops. Verify that its native
checkpoint exactly extends the prior prefix. Resolve lineage recursively to the
original root binding or valid original legacy collector, retaining the original
binding source for existing task setup hooks. Never select a newer episode by
recency or ignore conflicting authoritative root mappings.

Tests must reject wrong session/workspace/digest, incomplete/live/successful
episodes, tampered prefixes and unbound lineage. Validation and claim must not
rewrite original metadata, rescore candidates or reset tokens/deadlines. Verify
the actual AAR preflight before launching a recreated worker under the original
authority. This is checkpoint continuation, not live worker reattachment.
