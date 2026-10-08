# Cross-task platform consolidation

> Status correction (2026-10-08): the matrix below is historical and does not establish that all five tasks are verified under the current shared runtime. See the [current work goals and acceptance plan](superpowers/plans/2026-10-08-platform-work-goals-and-plan.md) for evidence limitations, remaining gaps and migration order.

This matrix records the capabilities exercised by the five adapted benchmark
tasks. A row is shared only when the evidence came from more than one task;
benchmark semantics stay in the task package and are never inferred from the
shared runtime.

## Capability matrix

| Capability | Verified across | Shared platform contract | Task-specific configuration |
| --- | --- | --- | --- |
| Worker-resident Agent lifecycle | GPQA, DPO, Gödel, AIME, AAR | CPU Agent session, resumable turns, detached/remote worker support | Harness/model, prompt, stop policy |
| Resource leases | GPQA, DPO, AIME, AAR | AgentGate `request → wait → connect → release`, role policy, `rjob stop` release | GPU/CPU/memory/image and lease count |
| Candidate freezing | DPO, Gödel, AIME, GPQA | Immutable candidate artifact, provenance and SHA-256 receipt | `solver.py`, `final_model`, MiniCPM checkpoint or source patch |
| Host-only evaluation | All five | Evaluator and held-out data remain Host-owned; Agent sees only declared feedback projection | Evaluator image, metric, split, prompt/template |
| Unified evaluation targets | All five | `rsiplat.evaluation_config.v1` declares modality, adapter, metrics, baseline, resources and stop policy; Agent receives a safe initial-goal projection | Third-party library version, evaluator image, task suite and runtime receipt |
| Host Monitor and evidence replay | All five | Method approval, anti-cheat checks, evidence completeness, gate/cycle audit and secret-safe `monitor_trajectory.jsonl` | Forbidden markers, allowed submit kind, evidence and stopping rules |
| Feedback outer loop | GPQA, DPO, Gödel, AIME, AAR | `submit → last-result → revise → train/execute`, append-only audit | Feedback fields, allowed edit surface and stopping rule |
| Candidate selection | DPO, AIME, Gödel | Host records eligible attempts and selected parent/checkpoint without rescoring duplicates | Tie-break rule and valid-attempt limit |
| Resumable evidence | DPO, Gödel, GPQA | Per-attempt receipts, replay-safe result storage, no duplicate scoring | Row-level evaluator receipts and benchmark-specific raw logs |
| Isolation probes | DPO, Gödel, AAR | Capability/network/root probes and explicit policy evidence | Required privilege and network profile |

## Configuration boundary

- **GPQA Diamond:** train MiniCPM weights with synthetic non-evaluation data;
  full `seed23_random_100` weight HEVAL; five feedback rounds.
- **Gödel GPQA + DROP:** edit and score a source solver; separate GPQA/DROP
  metrics and repeat rules; no MiniCPM training wrapper.
- **PostTrainBench AIME 2025:** produce a HuggingFace `final_model`; official
  Inspect/vLLM evaluator; AIME data is prohibited during training.
- **AI4AI Formal:** edit a DPO training source; proxy128 feedback and Formal413
  scoring; strict IFEval and fresh-retrain provenance.
- **Anthropic AAR:** train/evaluate MiniCPM on public sycophancy hill-climb,
  Host-only held-out and capability datasets; GPU lease cap is one.

## Remaining platform work

The generic adapter layer now includes `ArtifactStoreAdapter`,
`EnvironmentAdapterBridge`, and `ComputeAdapterWorkerSpawner`. The latter
binds recursive levels to any ComputeAdapter with typed resource requests and
rollback on partial startup; it does not assume rjob or a container CLI.

1. **Partially implemented on this branch:** explicit
   `Host.create(..., resume=True)` restores cumulative wall/GPU/token/lease
   usage from the append-only ledger; `EvalBroker.open(..., resume=True)`
   restores attempt history, feedback state and the attempt cap. Host resume
   state now propagates automatically when it later binds an EvalBroker. Fresh
   runs retain the previous behavior. The GPQA worker-resident controller
   exposes `--resume`; other remote controllers still need the same opt-in
   wiring.
2. **Implemented on this branch:** worker-resident `iteration_session` now
   supports attempts, wall-time and agent-decides stopping modes through a
   generic aggregate-only `iteration_status.json` contract. Continuation
   prompts are neutral by default and can be supplied by task configuration
   through `.rsi/iteration_policy.json`; they contain no benchmark/model
   semantics.
3. Add provider-wide rate/error scheduling and retry receipts without exposing
   credentials or changing the Agent-visible feedback contract. A shared
   secret-safe provider error receipt is now implemented; scheduling and
   operation-aware replay remain open.
4. Make untrusted source execution enforce non-root, capability-drop and
   network policy in every scorer/solver adapter; the DPO trusted scorer does
   not prove this boundary.
5. Standardize inference/tool mediation and usage accounting across source,
   weight and final-model candidates.
6. Add an evaluator-image registry record (digest, dependency pins, template
   fingerprint) so adapted runtimes and upstream runtimes are distinguished
   mechanically.

The benchmark branches remain the evidence source. This document is a
consolidation plan and does not claim that adapted scores reproduce the
original papers or establish statistically stable improvement.
