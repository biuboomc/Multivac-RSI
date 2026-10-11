# Actual GPQA optimizer inputs and AAR driver accounting gap

The full platform goal remains open. No research candidate was authored, scored, or selected by these operational checks.

## Fixed GPQA trainer verification

Separate run `gpqa-trainer-input-proof-20261011-cacd6b1213` completed with `ok=true`, exit code 0, and a released lease. Scheduler `gpqa-trainer-proof-20261011-082305-df80e3-86117400` was independently observed Stopped, active replicas 0. Resources were 1 GPU, 8 CPU, 128 GiB. Common Host/Compute runtime was immutable `platform-854b355-archive1-installed`.

The worker loaded the actual MiniCPM model and the retained Agent-authored first-round synthetic dataset from `gpqa-20261010-f222c346ee`. It executed the existing fixed one-step trainer without changing its algorithm. All eight checks passed: CUDA, source identity, immutable parsed-data digest, independently tokenized input digest, one successful optimizer step, consumed row index 0, finite loss, and a full merged checkpoint with config and safetensors. Loss was 2.688715934753418; LoRA was enabled.

- Trainer SHA256: `97301b2d5965f76ccb873672f8f0bc90cc49a1d8b3e3093ac169b245f8d27fd9`.
- Dataset SHA256: `1722e9a53ecddcfece7dac1bc9051c32cf9ca9ecc26643ec123e696b93157a68`.
- Actual optimizer-input SHA256: `9cb069d377b73704f27b53fa8817bf698c3c9caeae62d576a4c72409d951e024`.
- Retrieved verification ArtifactRef digest: `20c861d0a16e0a1f6b68c3c6fd392757196690c40532dc79ec5749d89c8764b9`, 779 bytes.

The dataset has 16 loaded rows; this one-step recipe consumes only row 0. This verifies the new trainer provenance on a real GPU. It does not retroactively add metadata to old checkpoints, show all 16 rows influenced training, or constitute a new autonomous loop/full evaluation. The checkpoint was verified on the worker; only the proof artifact was retrieved. Provider/evaluation calls: zero. Run logs, proof and ledger remain retained.

The earlier independent run `gpqa-trainer-input-proof-20261011-5b374958c6` failed before training because the launcher had not sourced the cluster SSH initialization. Its ledger retained the actual `brainpp only work in kubebrain environment` submission refusal. The failed lease was released. No failed evidence was overwritten; the successful run sourced `/etc/profile.d/ssh-init.sh` before launching its controller.

## AAR accounting finding and operational budget stop

Run `aar-20261010-e6eccae5e6` has a frozen LLM budget of 12,000,000 tokens. Its ledger had zero charged LLM tokens, even while the DSH native session contained hundreds of millions of SDK-normalized usage tokens. This is a confirmed accounting integration gap, not proof of a currency amount or final provider bill.

The observation follows inspected SDK 0.1.5rc1 `packages/llm/token-meter/src/usage-projection.ts`: assistant settlements use the last reported usage, replacement within the same turn/step replaces the previous bucket, and `llm/retry-started` separates retry attempts. Input, output, cache-read and cache-write are disjoint SDK buckets; reasoning is not added a second time. Unmeasured settlements are counted separately. The observed input bucket alone already exceeds the frozen budget, independent of cache-token interpretation. Native SDK usage is still not an exact invoice or proof that unreported requests were uncharged.

Operational stop receipt:
`operator_recovery/driver_budget_shutdown_retry01_20261011.json`.
It records 373,130,821 observed SDK tokens, ledger 0, and the unchanged 12,000,000 budget. The prior failed probe remains in `driver_budget_shutdown_20261011.json`: it assumed the CLI `--profile` value was a path, whereas the actual SDK profile name is `sdk`. That probe sent no shutdown. The corrected probe bound the exact restored SDK process 245, restoration patch/session and Agent replica, then wrote the transport's supported `shutdown` request to its existing stdin pipe. It sent no research prompt and did not cancel the evaluator. This is an operational workaround, not the finished platform cancellation API.

Subsequent authoritative evidence:

- Agent report terminal: `ok=false`, `stop=checkpoint_capture_error`, returncode 2.
- Agent scheduler `rsi-20261011-075605-907120-66686384` Stopped, active replicas 0.
- Sanitized native trace retained and validated, archive SHA256 `c1f1fd1a74c45e6a210bbf7c3978b6c15e912e5f75e38283057723fa24fe90fd`.
- A runnable successor checkpoint was **not** retained. The checkpoint failure receipt remains; do not call this a safely resumable stop.
- Controller 1902754 remains alive while draining pending evaluation `eval-d23eb106118e4bc18252a0f48032cedd` / attempt `att-1f4047630c`.
- Evaluator native process 582 remains live, its CPU ticks increased; mailbox has 200 requests / 200 replies. Final native receipt and final Agent selection remain absent.

Retention audit: `operator_recovery/driver_budget_stop_retention_audit_20261011.json`, `safe_to_resume=false`. No budget increase, live-ledger rewrite, history reset, new Agent episode, or replacement scoring was performed. The Agent must not resume this exhausted run merely because its incomplete ledger says tokens remain.

## Required next implementation

Prioritize actual driver-request metering, durable request identity/reservations, and a budget gate before every model call; include remote API and local serve, independently of target evaluation. Historical usage reconciliation must require explicit validated evidence and expose unknown usage. Cooperative cancellation must retain terminal native state, with failure kept explicit if capture fails. The implementation plan is `docs/superpowers/plans/2026-10-11-driver-request-budget-and-cooperative-stop.md`.

This supersedes the earlier live-AAR report only for Agent lifecycle and accounting. The accepted second candidate still needs its native evaluation receipt. Five-task common-version acceptance, full GPQA training scope, isolation, library coverage, recursive RSI and external-user acceptance remain open. Gödel request six remains shelved.
