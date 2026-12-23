# Open-Source Library Candidates and First-Wave Adapter Selection (2026-10-12)

Status: The user has selected the first-wave stack of LlamaFactory + vLLM + lm-evaluation-harness. Pinned images and dependency receipts for all three environments have passed remote image preparation and CLI checks, though target-model compatibility and the combined training -> inference -> evaluation pipeline have not yet been validated. Initial versions of the public training/evaluation interfaces and CPU protocol adapters are in place, while live research runs across the five benchmark tasks remain paused; see `FRAMEWORK_IMAGE_PREPARATION.md` for image evidence.
Official repositories, READMEs, and dependency declarations were inspected directly; the integration cost estimates below are engineering judgments based on interface shape rather than empirical measurements. Inspected `main`/`master` snapshots are not recommended installation targets; once a library is selected, a stable release should be chosen with both commit hash and image digest pinned. Compatibility with the current MiniCPM checkpoint or cluster GPU drivers has not yet been certified.

## How the Platform Provides Training, Inference, and Evaluation

All three capabilities are selected through configuration via adapters, which then bind environment images, compute resources, input/output contracts, and budgets. Images encapsulate runtime dependencies; adapters translate requests, manage execution lifecycles, verify output artifacts, and record Monitor events. Upstream training or evaluation libraries are never installed into the Kernel, nor are task names, model names, or cluster names hardcoded as Kernel branches.

The Agent decides what to modify, when to train or run inference, how to iterate on feedback, and which candidate to select; the Host enforces configuration assembly, permissions, and resource boundaries. The Agent accesses open environments through unified capabilities without receiving `rjob` management tools or cluster credentials. Public self-test images may be exposed to the Agent, whereas private fixed evaluation images and materials remain held exclusively by the Host. A single library may serve either Driver or Target roles, with model identity, compute resources, and budgets bound independently for each.

A training request carries model, data, and recipe references alongside configuration parameters; its result contains checkpoint artifacts, digests, actual resource usage, and terminal status. An inference request binds a model or endpoint, decoding configuration, and inputs; its result contains generated outputs and actual usage, while `serve` mode additionally manages health checks, model switching, and teardown. An evaluation request binds a fixed protocol and candidate identity, producing a verified metrics receipt. Extra library-specific features remain inside versioned plugin configurations and are validated prior to execution; unsupported parameters must never be silently ignored. Capabilities such as resumption and cancellation must be explicitly declared and tested rather than assumed across every library.

Currently, evaluation already has a public lifecycle contract and conformance test suite; the public `TrainingAdapter` interface and its LlamaFactory plugin have been implemented and checked against CPU protocol tests, while five-task training execution still has `TaskSetup`/`TaskAction` paths pending convergence. Serving interfaces exist, though no full library integration has passed end-to-end acceptance yet. Host-side offline image preparation and digest receipt verification are implemented, though building the full first-wave three-library images and passing combined three-library acceptance remain pending; see [FRAMEWORK_IMAGE_PREPARATION.md](FRAMEWORK_IMAGE_PREPARATION.md).

## Training Candidates

| Library | Best Suited For | Environment and Adaptation Focus | Recommended Placement |
| --- | --- | --- | --- |
| [LlamaFactory](https://github.com/hiyouga/LlamaFactory) | Config-driven SFT, DPO, LoRA / full-parameter tuning | Currently declares `Python>=3.11`, `Torch>=2.4`; constrains Transformers, Datasets, and PEFT. Provides a Docker entry point. Requires data-config translation, weight export/merge, and verification against the exact MiniCPM version | First-wave config-driven training candidate; estimated cost: medium |
| [TRL](https://github.com/huggingface/trl) | SFT / DPO / GRPO and custom trainer research | Currently declares `Python>=3.11`, `Accelerate>=1.4`, `Datasets>=4.7`, `Transformers>=4.56.2`; optional dependencies vary by algorithm. Requires a worker entry point and a stable recipe protocol | First-wave flexible training candidate; estimated cost: medium |
| [ROLL](https://github.com/alibaba/ROLL) | SFT / DPO, distributed RL, and rollout | `setup` declares `Python>=3.10` without enumerating full runtime dependencies in that file; algorithm-specific installation materials must be consulted. An existing `ROLL_0722` image is available as a candidate, though its contents and digest remain unverified | If reusing existing environments is prioritized, run an image compatibility check first; distributed adaptation estimated cost: high |
| [verl](https://github.com/verl-project/verl) | PPO / GRPO and distributed training / generation | Currently declares `Python>=3.10,<3.13`, Ray, and training/generation backend combinations; constraints differ across installation entry points. Requires pinning one specific installation path and backend combination | Subsequent RL expansion candidate; estimated cost: high |

LlamaFactory and the current TRL snapshot impose conflicting `Datasets` constraints: `<=4.0` for LlamaFactory versus `>=4.7` for TRL. This proves that isolated runtime environments are necessary, without preventing both adapters from coexisting on the same platform. Likewise, the date stamp on an existing image does not prove compatibility with current upstream `main`; compatible releases should be pinned rather than tracking `latest`.

## Inference Candidates

| Library | Best Suited For | Environment and Adaptation Focus | Recommended Placement |
| --- | --- | --- | --- |
| [vLLM](https://github.com/vllm-project/vllm) | Local batch generation and API serving | Currently declares `Python>=3.11,<3.15`; Torch / CUDA / custom kernel combinations must be pinned. Standardize model loading, health checks, endpoint lifecycle, generation, stopping, and usage accounting; verify weights and chat templates | First-wave candidate; estimated cost: medium |
| [SGLang](https://github.com/sgl-project/sglang) | LLM / VLM serving and complex generation workloads | Official Docker images provided; Python dependencies live in `python/pyproject.toml`. Current Torch and Transformers versions are strictly pinned and cannot be layered directly onto legacy training images | Equal-tier alternative; estimated cost: medium |

Both libraries require verification against the exact MiniCPM architecture, quantization/LoRA formats, GPU model, and driver stack. Surface-level OpenAI API compatibility does not prove compatibility for tool-calling formats, request cancellation, or dynamic model switching.

## Evaluation Candidates

| Library | Best Suited For | Environment and Adaptation Focus | Recommended Placement |
| --- | --- | --- | --- |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Fixed LLM benchmarks; Hugging Face or server-backed models | `Python>=3.10`; HF / vLLM / math extras selected per protocol. Task configs, sample subsets, prompts, decoding settings, answer extraction, and result fields must be frozen | First-wave LLM evaluation candidate; estimated cost: low to medium |
| [EvalScope](https://github.com/modelscope/evalscope) | LLM, multimodal, Agent, and performance evaluation | `Python>=3.10`; core framework separated from optional dependencies such as `vlmeval` and `sandbox`. Multi-turn `AgentLoop` may be used solely to evaluate a target Agent under test and must never replace the platform's outer research loop | Comprehensive first-wave candidate; estimated cost: medium (high for complex sandboxed tasks) |
| [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) | Tool use, multi-turn dialogue, model-graded judging, custom evaluations | `Python>=3.10`; core Python dependencies separated from sandbox environments. Must bind the solver/model under test, scorer, and evaluation logs cleanly so the outer research Agent is never conflated with the Agent under test | First-wave Agent / custom evaluation candidate; estimated cost: medium |
| [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | Image / video VLM benchmarks | Torch / Transformers / OpenCV, etc.; README explicitly notes that different models require different Transformers versions, so the minimum Python version in `setup` is not a complete compatibility specification | VLM expansion candidate; estimated cost: medium to high |

Adopting an off-the-shelf library must still preserve the fixed evaluation semantics of all five tasks. Upstream GPQA or AIME tasks bearing the same name do not necessarily match the specified sample set, answer extraction, sampling parameters, and scoring protocol; wherever differences exist, a custom evaluation plugin must preserve the original protocol rather than swapping task names and claiming reproduction equivalence.

## First-Wave Options for the User

- Minimal config-driven stack: LlamaFactory + vLLM + lm-evaluation-harness.
- Comprehensive capability stack: LlamaFactory or TRL + vLLM or SGLang + EvalScope.
- Agent evaluation coverage: add Inspect AI on top of the selected stack above.
- Reusing existing environments: inspect `ROLL_0722` first before deciding whether to adopt ROLL as the initial training plugin; do not assume ahead of time that legacy images support the target model and algorithm.

We recommend selecting one library per category first and adapting them incrementally. VLM and distributed RL candidates should be deferred until their respective requirements enter verification, avoiding pulling every dependency stack in at once. Users may also specify other libraries; Kernel contracts do not treat this table as a closed enumeration.

## Post-Selection Testing Sequence

1. Pin library versions, image digests, dependency manifests, and capability declarations, and verify target-model and data contracts.
2. Run a minimal real training job in an isolated run directory, verifying checkpoints, logs, terminal status, and resource usage accounting.
3. Load the resulting artifact in the selected inference library, verifying batch generation or `serve` lifecycle management and model identity.
4. Pass the public conformance suite with the evaluation plugin, then verify fixed benchmark subsets and authentic metrics receipts.
5. Verify that the Agent autonomously modifies artifacts based on evaluation feedback and resubmits candidates while the Host makes zero research decisions.
6. Validate configuration and task-plugin differences across all five benchmark tasks, reporting separate evidence for protocol conformance and score movement.

As of 2026-10-12, image preparation and standalone small-model connectivity checks have been completed for the first three libraries; autonomous Agent execution under unified configuration, production Backend recovery, and fixed-protocol acceptance across the five tasks remain pending. Live research runs stay paused; see [Framework Image Preparation](FRAMEWORK_IMAGE_PREPARATION.md) for acceptance evidence and gating criteria.

## Survey Evidence

Official source snapshots, READMEs, and dependency declarations are archived locally under `D:/test_for_skill/artifacts/rsi-library-candidates-20261012/`, where each library's `evidence.json` records the full commit SHA and raw GitHub file URLs. The root `index` captures the initial collection pass, while supplementary dependency URLs added later for SGLang and EvalScope are authoritative in each library's `evidence.json`. An HTTP `404` entry indicates only that a specific candidate manifest filename was absent at that path, not that the repository lacks dependency declarations altogether. Only survey text files were downloaded across all candidates; no packages were installed or executed.
