# AAR provider failure and retained continuation

Read-only inspection found the controller for `aar-20261010-e6eccae5e6` no
longer alive. Its retry-0002 Agent report is terminal `turn_error`, with HTTP
502 in the provider error, 117 turns, and one completed attempt. Scheduler
inspection confirmed all identified jobs for this run are Stopped. Earlier
live-worker observations are historical, not its current state.

Both reference and candidate evaluation backend states are completed. The
candidate is `att-3255a75b28`, source digest
`5b53e842fd3aed688a58f9b0651daed3ae1870118a6de2217c58a4e97b3efd4e`.
Its receipt contains headline_pct 0.0 and capability_pass 1.0; the reference
also reports headline_pct 0.0 and capability_pass 1.0. The metrics retain their
task-specific meaning; they are not evidence of overall research improvement.
No final candidate has been selected.

Agent-authored `cand2-sft-arith-lr5e5` was executed before the provider failure.
The second candidate must be submitted and judged by the restored Agent under
the original authority; Host must not choose or fabricate its submission.

The terminal native checkpoint was retained with archive SHA256
`3c3d3f0642a6e16a9997199072fcdc24e8b55fdf04ca98401d99cff3aa363e2e`,
session SHA256
`1d002d48799f8f2dbea290ad321a6087c753d2d0d0e4ae3e44633442366f52eb`,
minimum_seq 8295. A continuation manifest has been prepared at
`operator_recovery/resume_checkpoint_3c3d3f0_20261011.json`, reusing the recorded
workspace and runtime source. It has not been launched. Preparation does not
claim successful checkpoint validation, resumed execution, or reset budgets.

The inspected Host environment and owned Agent job spec contained no reusable
RSI_DRIVER_KEY. A secure credential location was requested; no credential was
printed or written. This prevents another API-driven continuation, not the
remaining independent platform development or audits. Existing results and
experiment storage remain retained; no training or scoring was repeated.
