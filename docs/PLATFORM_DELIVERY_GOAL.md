# Platform Delivery Goals and Acceptance Criteria

Updated: 2026-10-12. This document states delivery goals; unchecked items do not imply a complete implementation already exists.

Deliver an open RSI research platform usable by external researchers. Before launch, users select the task objective, modifiable targets, Driver, compute, environment, evaluation, budget, and stopping rules via configuration; the Agent conducts autonomous research and iteration. The platform provides reliable execution, permission boundaries, and replayable evidence.

## Responsibilities and Modules

| Module | Common Responsibility | Configuration or Plugin Variation |
| --- | --- | --- |
| Config / Task Package | Validate and freeze authoritative configuration; project Agent-visible objectives | Data, research targets, permissions, metrics, and stopping conditions |
| Agent Runtime / Driver | Tool sessions, autonomous multi-turn continuation, explicit selection, and stopping | Remote APIs, local serving, prompts, and tool environments |
| Compute / Environment | Capability negotiation, provisioning, execution, waiting, release, and receipts | User physical environments, clusters, containers, and resource interfaces |
| Evaluation | Candidate evaluation, asynchronous status, fixed protocols, feedback projection, and receipts | Custom evaluations, as well as open-source LLM / VLM / Agent evaluation suites |
| Training | Training requests, capability negotiation, job status, artifacts, and usage receipts | Existing training plugins, configuration-driven Agent submission/observation, and evaluation handoff after provenance verification; recovery and live library/model acceptance remain pending |
| Inference / Serving | Batch inference or service deployment, health checks, invocation, and release | Existing `InferenceAdapter` / vLLM text-batch configuration wiring, Agent submission/observation, and selection of completed trained models; unified serving assembly, recovery, and live acceptance remain pending |
| Artifact / Candidate | Frozen candidates, digests, parent versions, and provenance | Data, solvers, weights, or other research artifacts |
| Boundary / Budget | Restrict readable/writable scopes, operations, and cumulative resource usage | User-authorized scopes and backend isolation capabilities |
| Monitor / Recovery | Record trajectories, resources, feedback, version chains, and current-state recovery | Visible fields, retention policies, and replay permissions |
| Recursive RSI | Multi-layer workers, cross-layer trajectory projection, and shared boundaries | Configured layer count, per-layer targets, budgets, and stopping rules |

The Driver and the trained/evaluated Target are independent. The Agent decides what to modify, how to modify it, whether to continue, and which candidate to select; the Host executes only authorized requests and fixed protocols established prior to launch. The Agent never holds cluster management credentials directly. Configuration is no substitute for isolation: when a backend cannot satisfy requirements, it must explicitly reject the run.

Common platform mechanisms do not branch research behavior by names such as GPQA, MiniCPM, ROLL, rjob, or specific service providers. Third-party library commands, environments, and result parsers belong in plugins. Compute and evaluation expose comparable contracts for configuration, capabilities, lifecycle, and receipts.

Resource roles that require mandatory routing through controlled services can restrict direct Agent lease requests via `TaskSpec.extra.service_only_roles`; this works alongside existing service resource access isolation and does not replace physical isolation. For the current execution paths of the five tasks and their public-interface migration gaps, see [FIVE_TASK_PUBLIC_INTERFACE_MIGRATION.md](FIVE_TASK_PUBLIC_INTERFACE_MIGRATION.md).

## Five Validation Tasks

| Task | Validation Path |
| --- | --- |
| RSIBench GPQA Diamond | Agent modifies/synthesizes data → trains MiniCPM → full `seed23_random_100` evaluation on post-training weights |
| Gödel GPQA+DROP | Agent self-modifies solver code → fixed evaluation, without wrapping MiniCPM |
| PostTrainBench AIME 2025 | Post-train MiniCPM → `final_model` → fixed 30 AIME problems |
| AI4AI Formal | Train/modify MiniCPM → close out on fixed Formal metrics |
| Anthropic AAR | Selected sycophancy research task → audited training operations → fixed native evaluation |

Model and training-framework adaptations are permitted, provided reports document every change. Metric improvements and platform acceptance are reported separately. Historical scores do not prove that the current unified runtime passes.

## Current Progress and Implementation Sequence

1. Removed the legacy Host research loop, legacy policies, and legacy format compatibility. Continue converging public plugin interfaces, configuration wiring, and documentation; do not deploy or run live workloads yet.
2. Complete the common path for configurable evaluation and autonomous Agent closed-loop execution. All five tasks now have standard launch examples that pass structural and plugin-parameter checks; continue verifying assets, environments, request upper bounds, and runtime wiring. Record missing evidence explicitly rather than filling in placeholder values.

   Explicit Agent candidate selection, autonomous wrap-up upon reaching turn limits, deeply frozen evaluation configurations, and unified receipt identity/metric verification are now implemented; these reflect common code and local protocol checks and do not replace live research acceptance.
   Evaluation now supports explicit Compute execution configuration: frozen input/source staging, worker scoring, receipt verification, resource release, and usage recovery have passed local CPU checks. Live container images and remote isolation remain unaccepted, and live library/model acceptance for training and inference still requires further implementation. Training now has common synchronous plan execution and CPU protocol checks for the LlamaFactory full-parameter SFT/DPO plugin; standalone small-model live runs across three libraries were added on 2026-10-12, though acceptance through the platform Agent configuration entrypoint and the five-task protocols remains pending.
   `TrainingRecipePolicy` now binds default recipes and modifiable fields into enforceable permissions, compiling edits by field path and recording them in the execution plan. The Agent can now submit and observe training via the `train` CLI, with launch configuration binding model provenance, data directories, and recipe modification permissions; it can explicitly select completed training artifacts to trigger fixed evaluations while preserving provenance, budget tracking, and Monitor verification. Local scripts have verified two-round iteration and explicit final selection, while live Agents/models, recovery, and full backend isolation remain to be implemented or accepted.
   The vLLM text-batch plugin now reuses the INFER resource service, verifying the CPU protocol for frozen inputs, versions, output alignment, and usage accounting; the Agent inference entrypoint and artifact identity handoff from training to inference have passed CLI checks. Failed-inference usage projection is now implemented, isolating receipts per request and recording Monitor resource events; recovery, online serving, multimodal inputs, and live model loading remain unaccepted.
   Training and inference now persist private pre-execution job manifests binding requests, inputs, plans/models, and launch authorization; formal native joint recovery for sealed terminal states, candidates, and budget evidence is supported. Reattachment to in-flight jobs is wired into the formal entrypoint via the explicit tracked mode of `RunResume`, with CPU joint protocol checks verifying original training/inference collection, Agent feedback, and final selection; production Backend reattachment, dynamically injected environment migration, and managed Driver reconstruction remain unaccepted or unopened. For the recovery contract, see `RESEARCH_OPERATION_RECOVERY.md`.
   Configuration factories now preserve and restore launch model/resource identities, evaluation handoff persists intent and verifies the original Broker attempt, and formal native pre-launch joint preflight checks are wired in and passing CPU protocol checks.
3. Once the user resumes live runs, first verify that a real Agent autonomously completes at least two rounds driven by evaluation feedback, then verify all five fixed protocols; each run preserves an isolated directory and frozen configuration.
4. Complete acceptance for permission isolation, asynchronous recovery, cumulative budgets, and resource release, and expand live integration coverage across open-source evaluation suites.
5. Verify configured N-layer RSI: an independent worker per layer, with Monitor providing authorized trajectory replay to the parent layer without expanding child-layer permissions or budgets.
6. Accept documentation, installation, examples, and custom plugin integration against a first-time external user workflow.

## Library Selection and Adaptation Sequence (2026-10-12, User Requirement)

Finish organizing current checks first, then present candidate open-source libraries, dependencies/images, integration costs, and capability trade-offs to the user for selection; begin first-batch test adaptations only after selection. Do not integrate every candidate by default, and do not pick libraries unilaterally and jump into live runs. This staged sequence does not resume paused experiments.

The user selected LlamaFactory + vLLM + lm-evaluation-harness as the first batch. Pinned images for all three environments have been prepared on `control-host` per configuration with receipts recorded; end-to-end model connectivity across training, inference, and evaluation has not yet been accepted, and five-task reproduction remains paused. Neither local `lm-eval` protocol checks nor image CLI checks qualify as acceptance for the three-library combination or five-task reproduction. For detailed evidence and remaining gates, see [Framework Image Preparation](FRAMEWORK_IMAGE_PREPARATION.md).

Training and inference also select plugins via configuration, binding container images as immutable runtime environments. Training plugins own library entrypoints, data/recipe/model contracts, execution lifecycle, and checkpoint receipts; inference plugins own batch inference or serving, model/endpoint identity, decoding, health checks, and teardown. Within authorized bounds, the Agent decides research edits and execution requests; the Host owns configuration wiring, resources, and boundaries. A container image alone cannot substitute for these contracts.

The Agent may use training, inference, and public self-test environments opened by configuration; private fixed evaluation environments remain held by the Host, exposing only permitted evaluation feedback. The Agent does not need cluster management tools or credentials such as `rjob`. The same inference library may serve either the Driver or the Target, but their identities, resources, and budgets must be bound separately and are never interchangeable automatically.

First-batch test adaptations sequentially verify image/version integrity, model and data compatibility, minimal live training and weight artifacts, inference loading, and fixed evaluation receipts, followed by autonomous Agent re-runs. Verify platform mechanics and protocols first rather than treating metric gains as an interface integration prerequisite. Across the five tasks, training is currently still carried primarily by `TaskSetup` / `TaskAction`; GPQA has migrated to the public training configuration and service entrypoint and passes a full five-round suite with explicit CPU doubles; PostTrainBench has likewise migrated to a general Python method bundle preserving code/method edits and a fixed starting point, passing CPU feedback and final protocol suites. Real model, library, and image identities remain to be populated and verified. Execution interfaces for AI4AI and AAR still need convergence; Gödel remains code-candidate evaluation without applying model training. Having a Serving interface also does not imply that arbitrary inference libraries are already integrated and accepted.

Preliminary candidates (inspected via official repositories/READMEs only; not installed, built, or tested):

| Category | Candidates | Selection Rationale |
| --- | --- | --- |
| SFT / DPO | [LlamaFactory](https://github.com/hiyouga/LlamaFactory), [TRL](https://github.com/huggingface/trl) | LlamaFactory favors configuration-driven training; TRL favors Python trainer composition and custom research |
| RL / rollout | [verl](https://github.com/verl-project/verl), [ROLL](https://github.com/alibaba/ROLL) | Distributed RL training/rollout; higher integration dependency and resource orchestration complexity |
| Inference / serving | [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang) | Online serving and batch generation; specific model and hardware support require live testing |
| LLM / general evaluation | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [EvalScope](https://github.com/modelscope/evalscope) | Text benchmarks or multi-category evaluation / performance benchmarking |
| Agent / VLM evaluation | [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai), [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | Tool-use / multi-turn evaluation or dedicated VLM benchmarks |

The candidate list is not a compatibility certification. MiniCPM support, target data formats, algorithms, hardware, and exact image digests must be verified after selection. The existing `ROLL_0722` image may serve as an environment candidate once its contents and digest are inspected; platform implementation must not be coupled to ROLL merely because an image already exists.

## Final Completion Criteria

- [ ] A single formal entrypoint wires all tasks, with no Host research loop or legacy format compatibility.
- [ ] Compute, physical environments, and custom or open-source evaluations can be integrated via user plugins.
- [ ] A live Agent autonomously completes feedback-driven multi-round editing, execution, evaluation, and final candidate selection.
- [ ] All five tasks pass acceptance under their respective fixed protocols on the same common runtime, keeping task differences strictly in configuration and plugins.
- [ ] Hard boundaries, cumulative budgets, recovery, resource release, and Monitor have live acceptance evidence.
- [ ] Multi-layer RSI is configurable with verified cross-layer permissions and trajectory replay.
- [ ] An external user can complete a first task and integrate a custom backend following the documentation alone.

For the full plan, see [Original Work Goals and Plan](superpowers/plans/2026-10-08-platform-work-goals-and-plan.md); historical status statements should be interpreted as of their recorded dates.
