# DPO reproduction evidence

## Current verified state

Technical task closure is now verified; see [CLOSURE.md](CLOSURE.md). Both selected-source Formal checkpoints completed at 159/413 and checkpoint 386 wins the tie under the upstream rule. Matched baseline is 158/413. Full runtime/raw-checkpoint audits and archive-to-score weight fingerprints pass; workers are stopped and the controller exited. The entries below retain the historical progression and do not override this final state.

## Archived observations

The recovered run `agent-20260930T071209Z` completed three proxy attempts: 54/128, 53/128 and 50/128. The Agent explicitly selected the earlier first candidate `att-d412e4990b` (source SHA256 `2a5e981744458af4ea9dea3764358a15a95b1e1ac8f75a759ee33752ba5d0b43`). The CPU worker stopped after successful Agent exit; the final sanitized session archive is retained. The runtime audit passes iteration, recovery, feedback, immutable methods and explicit selection checks.

Controller PID 1290426 remains live; the selected-source training job `ai4ai-dpo-20260930-171007-4b2a68-8643272` has stopped after successful transfer and separate scoring is running. The candidate Formal413 receipt is absent, so DPO remains open. The completed matched baseline selected checkpoint 386 with 158/413 = 0.38256658595641646. Historical entries below describe earlier observations and are superseded by this current-state section.

The selected fresh Formal retrain has now completed 500/500 steps, offline, on all 61,135 pairs (train loss 0.6493292951583862; retained checkpoints 386 and 500). Its full archive was transferred into `formal_host/artifacts/art-b10c67a4209b/checkpoint.tar.gz` and the training job stopped normally. Separate scoring job `ai4ai-dpo-20260930-174428-10f74d-69332746` is running; its scorer has verified disconnected network namespace and cgroup limits of 8 CPU / 128 GiB. Candidate checkpoint 386 has now passed the full Formal413 with 159/413, including public 54/128 and held-out 105/285. Its raw summary is retained in `phase_snapshots/selected-formal-checkpoint386-summary.json`. Checkpoint 500 and the final canonical selected receipt remain pending. The one-correct-answer difference from baseline is not a statistical improvement claim. See MANUAL_AUDIT.md for original evidence paths.

Manual audit of the baseline ArtifactStore archive `artifacts/art-d936b774aedb/formal_evidence.tar.gz` verified both raw checkpoint summaries and `score/selection.json`: checkpoint 386 has 158/413 and checkpoint 772 has 156/413. Both are passed/offline and use the same greedy 1280-token Formal protocol; the aggregate receipt correctly selects 386.

The selected candidate's fresh Formal worker was observed at 156/500 optimizer steps and later with one H200 at 97% utilization. `/job/candidate.patch` SHA256 matches the immutable selected method. Training PID 305 has network namespace `4026548465`, distinct from worker PID 1 namespace `4026548363`; `/proc/305/net/dev` contains only loopback and the route table is empty. Neither `/assets/data/ifeval_final/ifeval_input_data.jsonl` nor `/job/proxy.jsonl` exists on this training worker. These observations verify the current training phase, not the subsequent scoring lease or final result.

## Full adapted baseline

Run: `/home/account/ai4ai-dpo-private/runs/baseline-full-20260930-1`.

The pristine adapted baseline completed 772/772 optimizer steps on all 61,135 UltraFeedback training pairs. Its offline training receipt reports train loss 0.6353195596467028, one visible NVIDIA H200, and retained checkpoints 386 and 772. The checkpoint archive was copied into the Host ArtifactStore before releasing the training lease.

Training job `ai4ai-dpo-20260930-111836-b81eb7-17059840` is stopped after successful checkpoint transfer. Separate Formal scoring job `ai4ai-dpo-20260930-120647-e44c6f-8685959` is running. No final Formal metric is verified yet.

## Main Agent attempt and platform correction

Run: `/home/account/ai4ai-dpo-private/runs/agent-20260930T035855Z`.

The CPU worker called Gemini and executed tools. The Agent independently generated a syntactically valid source patch changing DPO beta from 0.01 to 0.05. It did not submit a successfully scored candidate or select a final patch; controller receipt reports exit code 1, selected=false, formal_run=false. This run does not close DPO.

Later resumed turns reported read-only filesystems. The Codex adapter passed `--sandbox workspace-write` on the first turn but omitted the sandbox policy on `exec resume`, which has no `--sandbox` option. The fix reinforces `sandbox_mode="workspace-write"` via config on resume. The CPU-worker helper now saves ordinary runner stdout/stderr before releasing the lease, including nonzero exits. Harness, CPU worker, and iteration-session regressions pass; the fixed image still needs real resumed-turn validation.

Remaining: real feedback-driven source iterations, explicit final selection, pristine Formal replay of the selected patch, matched baseline comparison, and shared/configuration/platform-gap record.

## Fixed-image run in progress

Run: `/home/account/ai4ai-dpo-private/runs/agent-20260930T042813Z`; controller PID 1284702. CPU job `ai4ai-agent-20260930-122813-2852ec-94714735` is running with the sandbox-fix image. Gemini responses and tools are verified, and `patches/candidate.patch` exists in the dedicated Agent RSI directory. The Agent requested TRAIN lease `lease-1624131100dc`; GPU job `ai4ai-agent-20260930-123905-cc5886-46558103` is running and the Agent connected to inspect its training runtime. No successful proxy feedback or selected final candidate is verified yet.

Historical implementation: the platform source supported selecting an earlier completed candidate via `eval request-final --attempt-id`, with latest as the default. Tests covered earlier immutable payload selection and unknown-ID rejection, and the full Linux suite passed. This capability was not installed in the already-running sandbox-fix image. Current contract (2026-10-11): the Agent must supply an explicit attempt ID; the latest default has been removed. Historical runs do not validate this current contract.

First real source submission is frozen as `att-d412e4990b`. Its Agent-authored patch changes MAX_STEPS from 772 to 500 and DEADLINE_RESERVE_SECONDS from 1200 to 300. Host replay job `ai4ai-dpo-20260930-125453-da0ab8-93895926` is running and preprocessing the complete 61,135-pair training split. Successful optimizer completion and proxy feedback remain unverified. The Agent's earlier manually requested experimental GPU was explicitly released through AgentGate.

The candidate replay has subsequently entered optimizer training (76/500 steps observed, GPU utilization 100%). The pristine baseline's checkpoint-386 Formal receipt is passed/offline with 413 scored rows and 158 correct, score 0.38256658595641646. Checkpoint-772 scoring is running, so the baseline's best-checkpoint selection is not final.

A sanitized live Codex session snapshot containing one session JSONL is retained at `agent_evidence/session_snapshot.tar.gz` in the active run. Collection excludes configuration and shell snapshots and redacts known API/Gate credentials. The generic Host helper now attempts final session collection before worker release and records a visible error if collection fails. Targeted redaction/lifecycle tests and the full Linux suite pass. This already-running controller still needs a final snapshot, since it loaded the previous helper before the change.

That run has now ended. The first candidate completed offline training and the full public proxy, score 54/128 = 0.421875. The Agent read its feedback but later exited with repeated NewAPI/Gemini errors requesting `tool_config.include_server_side_tool_invocations` when built-in and function tools mix. It did not select a final patch or run candidate Formal. The persisted watcher archive is copied to `agent_evidence/session_evidence.tar.gz`. The pristine full baseline finished successfully and selected score 158/413 = 0.38256658595641646; its final `score_receipt.json` and full checkpoint-selection evidence are retained.

Recovery now validates a previous immutable patch, its complete proxy receipt and the observation's aggregate before restoring its history. Completed attempts count against the original iteration limit; a resumed Agent must read restored feedback before revising. No training or scoring is repeated merely to restore that history. Real restored multi-round completion remains pending.

Recovery run `/home/account/ai4ai-dpo-private/runs/agent-20260930T071209Z` is live (controller 1290426; CPU job `ai4ai-agent-20260930-151209-5d5201-31552001`). It has actually restored validated attempt `att-d412e4990b`; the new Agent starts with one completed iteration and the same minimum 2 / maximum 3 policy. Recovery/provenance links and the original audit history remain available; full feedback-driven continuation and final Formal replay are not yet verified.

The recovered Agent read prior feedback through AgentGate, corrected an initially wrong submission path, and submitted a distinct method frozen as `att-816f3f1105`. It changes DPO beta from 0.01 to 0.1 while retaining the prior 500-step endpoint and 300-second export reserve. The source preflight passed and Host GPU replay job `ai4ai-dpo-20260930-152516-e06e09-17342571` is running. This is a real feedback-following second method, but its completed training/proxy receipt and final selection are still pending.

The second method has completed 500/500 offline optimizer steps (train loss 0.5959214981794357; complete 61,135-row pool; one visible H200). Its checkpoint archive is 316,941,887 bytes and proxy scoring has started. The completed training receipt was separately copied to `phase_snapshots/att-816f3f1105-train-summary.json` before score completion. This is not yet a completed proxy iteration or a positive research result.

The second method has now completed the full proxy with 53/128 correct (0.4140625), partial=false. The first method remains 54/128 (0.421875). AgentGate records successful second submission and subsequent feedback reading. The runtime audit confirms two distinct frozen methods, full proxy receipts, a consistent recovery chain and feedback between iterations. No final patch has yet been selected and no candidate Formal413 receipt exists. The one-row proxy difference is a measured result, not a statistical or Formal improvement claim.

After reading the second feedback, the Agent submitted its third source method as `att-157a47e6e8`: beta uses the pristine 0.01, MAX_STEPS=400, LEARNING_RATE=3e-6 and DEADLINE_RESERVE_SECONDS=300. Source preflight passed; replay job `ai4ai-dpo-20260930-161839-1548bc-19982820` is live, with real optimizer progress at 103/400 and GPU utilization 100%. This is the last permitted proxy attempt under the current maximum-three policy. Its complete proxy receipt, the Agent's explicit final source selection, and fresh Formal413 remain pending.

The third method has completed 400/400 offline optimizer steps on the complete 61,135-row pool (train loss 0.6655339905619622; one visible H200; retained checkpoints 386 and 400). Its completed train receipt is retained in `phase_snapshots/att-157a47e6e8-train-summary.json`, and public proxy scoring has started. This remains an unfinished proxy attempt until all 128 rows are scored and the Host validates the receipt.
