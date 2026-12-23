# Agent Ownership Audit

> The task table on this page is a historical migration snapshot and does not represent five-task acceptance on the latest common release.
> For current structural and ownership gaps, see [Repository Audit](REPOSITORY_AUDIT_20261011.md);
> for the latest acceptance entry point, see [Current Validation Status](CURRENT_VALIDATION_STATUS.md).

"Technical closure" only means that the training/execution, evaluation, and evidence chains are complete; it does not automatically mean that the Agent itself decided and executed every round. The Host always retains control over the hidden evaluator, budgets, leases, secrets, and Monitor, whereas an Agent-owned loop additionally requires candidate modifications and next-round decisions to originate from a worker-resident Agent.

## Classification Criteria

A run is labeled `agent_owned` only when all of the following conditions hold simultaneously:

1. The Agent modifies samples, solver code, or training configuration inside a persistent worker workspace;
2. The `AgentHarness` trajectory shows multi-turn continuation within the same Agent session;
3. The Agent initiates training/execution and `eval.submit_attempt` through `AgentGate` (`Unified Gate`), without the Host authoring candidates on its behalf;
4. The Host executes only typed leases, hidden evaluation, Monitor checks, and feedback projection;
5. Subsequent rounds are decided by the Agent after reading projected feedback, or terminated by an explicit task stopping policy.

`audit_agent_owned_run()` separately records and verifies:

- `multi_turn_session`: at least two turns/continuations appear within the same Harness trajectory;
- `candidate_workspace_change`: the Agent produces candidate changes through typed operations in the worker workspace;
- `feedback_driven`: at least one candidate submission occurs after the Agent has read feedback;
- `agent_gate_submit`, `monitor_evidence`, and `evaluator_receipt`.

Consequently, placing a static marker, having the Host generate candidates directly, or submitting only once without reading feedback will all fail the Agent-owned closing gate.

The Host still executes the underlying training jobs and hidden evaluations; that does not constitute the Host substituting for the Agent. What actually changes ownership is whether the Host generates candidates, selects methods, or directly initiates the next round on the Agent's behalf.

## Current Five Tasks

| Task | Current ownership | What the Agent does | What the Host does | Supporting evidence |
| --- | --- | --- | --- | --- |
| RSIBench GPQA Diamond | `agent_owned` | Worker-resident Codex modifies synthetic data, initiates `TRAIN`, submits weights, reads `last-result`, and continues across five rounds | Lease execution, CUDA training, `HEVAL`, Monitor, stopping cap | `repro/rsibench-gpqa-diamond:artifacts/rsibench-gpqa-five-round-20261003-luna-fixed4/STATUS.md` |
| AI4AI DPO/Formal | `agent_source_loop_host_replay` | CPU Agent modifies source patch, submits code, reads proxy feedback, and selects source | Host Formal replay, fresh retrain, final Formal/IFEval | `repro/ai4ai-dpo:examples/task_packages/ai4ai_dpo_preference_alignment/development_records/CLOSURE.md` |
| Gödel GPQA + DROP | `agent_owned_pending` | Current consolidation branch wires in source candidate policy, Host freeze, code scorer seam, and worker-ready config | Live worker Agent trajectory, Host RPC runner, and full benchmark replay still await migration | `examples/task_packages/godel_gpqa_drop/development_records/SOURCE_LOOP_PROTOCOL.md` + `tests/test_godel_source_loop.py` |
| PostTrainBench AIME 2025 | `agent_owned_pending` | Configuration switched to Agent-owned; Agent is expected to generate training data/config, request `TRAIN`, submit `final_model`, and read aggregate feedback | Host retains only leases, `final_model` freeze, official AIME evaluator, Monitor, and receipts; live worker trajectory still pending execution | `examples/task_packages/posttrainbench_aime2025/development_records/RUN_PROGRESS.md` + task package config |
| Anthropic AAR | `host_orchestrated_gpu_adaptation` | Current P3 closure lacks a complete worker Agent candidate loop | `e2e_instance_b_phase3_gpu.py` directly generates rows, runs `TRAIN`, submits weights, and reads results | `repro/aar-sycophancy:scripts/e2e_instance_b_phase3_gpu.py` |

## Implications for Platform Consolidation

Multivac-RSI already provides the `AgentHarness → AgentContext → AgentGate → EvalBroker` backbone required for Agent-owned execution, while task packages can still opt into a Host controller. That choice must remain an explicit configuration rather than being labeled "Agent self-modification" by default.

Converting the remaining three tasks into genuinely Agent-owned loops requires:

- Gödel: move solver modification and `code` submission into the worker Harness, leaving only the scorer on the Host;
- AIME: have the Agent generate training data/configuration and submit `final_model` via a `TRAIN` lease, while the Host binds only the official evaluator;
- AAR: have the Agent read public aggregate feedback, generate next-round training rows, and submit weights through `AgentGate`;
- DPO: retain the existing Agent source/proxy loop while recording parent/stop selection for Formal replay as an explicit Host boundary;
- Record `ownership` and `technical closure` separately in both the registry and the closing gate, prohibiting conflation of the two.
