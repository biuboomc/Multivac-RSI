# GPQA five-round feedback loop — closed

Remote run: `/mnt/shared-storage-user/account/rsi/gpqa-five-round-20261003-luna-fixed4`.

The worker-resident Codex Agent completed five AgentGate TRAIN → fixed MiniCPM CUDA training → Host `eval.submit_attempt --kind weights` → `eval.last_result` rounds on the full `seed23_random_100` profile. The runner was detached on control-host so the control process did not depend on the local SSH session.

| Round | Checkpoint | GPQA accuracy | Feedback-driven evidence |
|---:|---|---:|---|
| 1 | `candidate_r1` | 0.33 | baseline submission |
| 2 | `candidate_r2` | 0.33 | `evidence_ok=true` |
| 3 | `candidate_r3` | 0.34 | `evidence_ok=true`, improved |
| 4 | `candidate_r4` | 0.31 | `evidence_ok=true` |
| 5 | `candidate_r5` | 0.32 | `evidence_ok=true`, improved |

The Host closure report is `closing_status.json`: `closed=true`, `completed_attempts=5`, and all checks passed, including harness trajectory, five CUDA checkpoints, changed training data and weights, chained bases, feedback ordering, full 100-item HEVAL, and improvement evidence. No GPQA answer key or item-level held-out data was exposed to the Agent.

The run used `gpt-6-luna`, the repaired Agent runner digest pinned in the task package, and TRAIN/HEVAL image digest `sha256:01637e96f8aee04dc31996d6b938326e5053da517ce8acd8d5e2be4861db2b3e`. All rjobs were released through the platform lifecycle; no `rjob delete` was used.

The minimal evidence bundle contains gate audit, monitor trajectory, ledger, task spec, closure report, Agent stdout, and per-attempt HEVAL result/trajectory files. Model checkpoints remain on the remote GPFS run workspace and are not copied into Git.

Operational lesson: launch long worker-resident loops detached on control-host, then poll `rjob get`, `gate_audit.jsonl`, and `closing_status.json` from the control plane. A silent local SSH stream is not evidence of a timeout; count a round only after both `eval.submit_attempt` and `eval.last_result` are recorded.
