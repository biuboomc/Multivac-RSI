# Multivac-RSI Expected State and Next Action Plan

> Updated 2026-10-08: For the latest work goals, known gaps, implementation sequence, and acceptance criteria, see [Work Goals and Plan](superpowers/plans/2026-10-08-platform-work-goals-and-plan.md). This document is retained as an early design record; its status assessments, layer numbering, Host continuation, and direct `DEPLOY` examples are superseded by the new plan and must not be cited as evidence of current completion.

## 1. Target State

Multivac-RSI is designed as a unified runtime capable of hosting diverse RSI tasks. Models, training frameworks, evaluation libraries, and compute backends can vary across tasks without altering five core boundaries:

1. **The Agent owns the research closed loop**: it reads the initial objective, modifies permitted data samples, solvers, or training configurations, requests compute resources, submits candidates, reads permitted feedback, and decides whether to continue into the next round.
2. **The Host owns the control plane**: budgets, leases, secrets, worker lifecycles, the Monitor, hidden evaluators, candidate freezing, recovery, and audit trails remain strictly under Host control.
3. **Target model and Agent driver are separated**: the Agent driver may be a local vLLM/SGLang service or a remote OpenAI-compatible endpoint, whereas the target model progresses independently through `TRAIN` / `INFER` / `DEPLOY` / `EVAL`.
4. **Evaluation libraries are pluggable**: LLM, VLM, and Agent evaluations integrate through unified configuration and adapters rather than hard-coding any benchmark evaluator into the RSI kernel.
5. **Recursive RSI scales via launch configuration**: the number of RSI layers is declared prior to launch, with each layer running in an isolated Agent worker; Monitor trajectories from a child layer pass through a safe projection before becoming visible feedback to the parent layer.

## 2. Unified Execution Model

### Agent Inner Loop

```text
Read initial objective
  -> Observe permitted feedback
  -> Modify samples / solver / training configuration
  -> Request TRAIN / INFER / DEPLOY via Unified Gate (AgentGate)
  -> Submit candidate
  -> Read EvalBroker projection
  -> Continue or request stop
```

### Host Outer Loop

```text
Load Task Package and Unified Evaluation Config
  -> Spawn Agent worker / Recursive workers
  -> Bind Monitor + EvalBroker
  -> Execute typed leases and Host-only evaluator
  -> Record receipts, trajectories, and budget ledger
  -> Terminate on attempts / wall-time / agent-decides
```

### Multi-Layer Recursive RSI

```text
L2 worker: improves L1's RSI process
      ^ parent-safe Monitor replay
L1 worker: improves L0's Agent / training process
      ^ parent-safe Monitor replay
L0 worker: improves concrete model, solver, or dataset
      v Unified Gate (AgentGate)
Host: spawns workers, executes evaluators, retains full audit trail
```

## 3. Unified Evaluation Configuration

Every task reads `multivac_rsi.evaluation_config.v1` at startup. The configuration declares at least:

- `modality`: `llm`, `vlm`, `agent`;
- `adapter`: evaluation library or platform-native backend;
- `suite` / `split`: benchmark suite and dataset split;
- `metrics`: optimization direction, target value, minimum delta, and weight;
- `candidate_kind`: `weights`, `final_model`, `source_patch`, `code`, etc.;
- `feedback`: permitted feedback granularity (`aggregate`, `per-item`, `pass/fail`, etc.);
- `stop`: attempt limit, total wall-clock budget, or Agent-decided stopping;
- `resources`: GPU, CPU, memory, and evaluator runtime;
- `baseline`: whether baseline matching is required and which comparison metrics apply;
- `ownership`: Agent-owned, Agent source loop + Host replay, or Host-orchestrated.

Registered open-source and native integrations currently cataloged include:

- LLM: `lm-evaluation-harness`, OpenCompass, EvalScope, Inspect AI;
- VLM: OpenCompass, EvalScope, VLMEvalKit;
- Agent: Inspect AI, AgentBench, BrowserGym, SWE-bench, τ-bench;
- Platform-native: RSIBench HEVAL, PostTrainBench, AI4AI Formal, Gödel, AAR.

An adapter catalog is in place, but a catalog descriptor does not imply that a third-party library is installed or verified at runtime. Real integration requires binding an evaluator image, dependency locks, data ACLs, a Host-only scorer, and runtime receipts.

The safe objective projection derived from the configuration is written simultaneously to:

- `TaskSpec.extra["evaluation_goals"]`;
- `.rsi/inventory.json` inside the Agent workspace;
- the first-round opening brief;
- `TaskPackageAgentView.evaluation_goals`.

Evaluator paths, hidden splits, gold labels, credentials, and raw per-item results never enter the projection.

## 4. Current Status

Already in place:

- Technical reproduction closures and dedicated branches for all five benchmark tasks;
- Shared control plane across Host, AgentGate, PolicyGateway, Monitor, and EvalBroker;
- Ledger accounting, budget enforcement, and EvalBroker recovery;
- `AgentDriver` and local serving support;
- `multivac_rsi.evaluation_config.v1`, the adapter catalog, and initial objective projection;
- Layer configuration, worker plans, and Monitor replay projection contracts for Recursive RSI;
- GPQA package evaluator, HEVAL isolation, Monitor control path, and resume replay.

Still partially complete:

- Recursive workers are bound to the generic `ComputeAdapter` contract via `ComputeAdapterWorkerSpawner`, with fake replay smoke tests as well as a real GPU=0 lifecycle smoke through `Host -> PolicyGateway -> ComputeClientAdapter -> LocalProcessBackend`; real backend spawning on `rjob`, Slurm, and Kubernetes is not yet enabled;
- Most third-party evaluation libraries in the catalog remain descriptors and still require runtime adapters one by one;
- Agent ownership is not yet uniform across the five tasks: GPQA is the most complete, DPO runs an Agent source loop with Host replay, and Gödel/AIME/AAR remain primarily Host-orchestrated;
- A unified evaluator image registry, dependency fingerprinting, and cross-task usage accounting still need to be completed.

## 5. Next Action Sequence

### 1. Freeze Launch Configuration and Acceptance Gates

- Make `evaluation_config` and optional `recursive_rsi` the formal entry points of every Task Package;
- Validate `adapter`, `modality`, `candidate_kind`, `stop` policy, `ownership`, and resource caps at startup;
- Emit an immutable `run_intent.json` after launch recording the run's initial objectives;
- Enforce technical closure, Agent ownership, and evaluator receipts together in the closing gate.

**Acceptance criteria**: Any task can reconstruct its initial objectives, layer count, evaluation goals, resource bounds, and stopping policy from a single configuration, and the Agent projection contains zero Host-only fields.

### 2. Complete the Multi-Layer Worker Runtime

- Connect `ComputeAdapterWorkerSpawner` to the full lease lifecycle on `LocalProcessBackend` / mock adapters first, then integrate `RjobRlaunchBackend`, Slurm, and Kubernetes against the same contract;
- Give each level an isolated worker, workspace, Monitor journal, and lease budget;
- Start layers bottom-up and tear them down top-down, releasing layer by layer on failure;
- Restrict parent layers to reading `parent_replay.jsonl` while the Host retains the full child journal;
- Add resume support, failure retries, and orphan-worker cleanup at every layer.

**Acceptance criteria**: A three-layer stub replay spawns three real workers; L1 and L2 read lower-layer aggregate, evidence, and stop projections; gold answers, per-item scores, filesystem paths, and secrets never leak across layers.

### 3. Complete One LLM Evaluator Adapter First

- Integrate `lm-evaluation-harness` or Inspect AI first as the standard text-LLM adapter;
- Encode model paths, prompt templates, batch sizes, generation parameters, dataset splits, and metrics into the evaluator image and configuration;
- Emit unified `ScoreBackend` results, runtime receipts, model fingerprints, and evaluator fingerprints;
- Run a complete Host-only replay on GPQA or AIME.

**Acceptance criteria**: The same `evaluation_config` can swap the target model without modifying the Agent Unified Loop, Monitor, or EvalBroker, and duplicate submissions are deduplicated without re-scoring.

### 4. Integrate a VLM Evaluator

- Select VLMEvalKit or the OpenCompass VLM runner;
- Extend the candidate and input contracts to support image, video, and document artifact references;
- Keep media ACLs and hidden image labels strictly on the Host;
- Map multimodal metrics onto unified metric goals.

**Acceptance criteria**: The Agent sees only permitted multimodal task descriptions and aggregate feedback, and the Host receipt can replay the exact model, dataset, and template fingerprints.

### 5. Integrate an Agent Evaluator

- Select one suite from Inspect AI, BrowserGym, SWE-bench, or τ-bench;
- Incorporate environment snapshots, tool contracts, trajectories, success rubrics, and step budgets into the adapter;
- Record agent trajectories in the Monitor without writing hidden evaluator state into the Agent workspace;
- Support `code` patches, tool traces, and final-answer candidates.

**Acceptance criteria**: The Agent task evaluator executes via unified `eval.submit_attempt`, the Host verifies tool calls, environment state, and final rubrics, and the Agent receives feedback solely at the declared granularity.

### 6. Migrate the Five Reproduction Tasks to Agent-Owned Closure

- Keep GPQA as the reference implementation with its worker-resident five-round closed loop;
- Retain the Agent source/proxy loop for DPO while recording the formal-replay Host boundary in the receipt;
- Move solver modifications and code submissions into the Harness worker for Gödel;
- Move training data/config generation and `final_model` submission into the Agent worker for AIME;
- Move public feedback inspection, training-row construction, and weights submission into the Agent worker for AAR.

**Acceptance criteria**: Each task's closure report simultaneously contains an `AgentHarness` trajectory, a Unified Gate (`AgentGate`) submission, Monitor evidence, a Host evaluator receipt, and explicit ownership; Host scripts must never author candidates or choose next-round methods on the Agent's behalf.

### 7. Final Integration Verification

- Run the same registry, configuration, Monitor, and ownership validators across all five tasks;
- Retain at least one real evaluator receipt per modality;
- Retain three-layer replay and cross-layer recovery evidence for recursive runs;
- Mark integration complete only when technical closure, ownership, evaluation receipts, and information boundaries all pass simultaneously.
