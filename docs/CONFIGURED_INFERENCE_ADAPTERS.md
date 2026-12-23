# Configurable Target Batch Inference

Status: The initial `InferenceAdapter` / `InferenceCapabilities` contract, registry assembly, and vLLM text batch plugin are implemented, reusing `InferService` and wired into both the formal run configuration and the Agent inference CLI. Current automated verification covers CPU protocol fixtures, supplemented by a standalone 2026-10-12 three-library smoke test on H200 that loaded small-model weights trained by LlamaFactory into real vLLM and generated outputs. Top-level platform serving deployment and full five-task scientific acceptance remain unfinished.

## Interface and Responsibilities

The shared plugin interface consists of `capabilities`, `run`, `project_outputs`, and `project_artifact`, with factories registered under the `inference` category. Capabilities declare supported input modalities, asynchronous execution, and serving modes; current batch assembly rejects unimplemented async or serving declarations. User plugins do not require Kernel modifications—library commands and native output conventions live inside `inferencers` plugins.

`InferService` uniformly handles `INFER`-role lease allocation, candidate and input staging, runner execution, artifact collection, resource release, and usage receipts. If resource observation fails transiently, the service continues waiting on the original lease up to its configured deadline rather than spawning a second job. Environment variables still pass through the Gateway and cannot override policy-injected variables. Library dependencies are supplied by the configured container image; prior to startup, `multivac-rsi-images resolve` / `multivac-rsi-images prepare` can build or verify images from configuration, whereas an inference Adapter never installs vLLM at runtime or alters the Driver binding. This batch interface is distinct from `ModelServingAdapter`'s long-lived `deploy`/`health`/`infer`/`handover`/`stop` lifecycle, which requires separate configuration wiring and live verification.

## vLLM Configuration Example

Replace the placeholders below with pinned library versions, pinned container images, and authorized artifacts; there are no built-in default MiniCPM models or cluster paths.

```python
from multivac_rsi.inference_runtime import inference_adapter_from_config

adapter = inference_adapter_from_config({
    "adapter": "vllm_batch", "version": "<pinned-version>",
    "lease": {"image": "<pinned-inference-image>", "timeout_s": 7200,
              "gpu": 1, "cpu": 8, "mem_gb": 128, "disk_gb": 40},
    "python": "python3",
    "engine_args": {"dtype": "auto", "max_model_len": 8192},
    "sampling": {"temperature": 0, "max_tokens": 512, "n": 1},
    "required_input_types": ["text"]
})
result = adapter.run(candidate, items_ref,
                     service=host.agent_context().infer, artifacts=host.artifacts)
```

`candidate` must have kind `WEIGHTS` and carry a single complete model directory `ArtifactRef`. `items_ref` points to a frozen JSON file:

```json
{"items":[{"id":"example-1","prompt":"Full prompt text"}]}
```

Item IDs must be unique, and inputs consist solely of `id`/`prompt` text pairs. By default, no chat template is applied and prompts are never rewritten; prompt semantics are determined by the researcher or a pinned benchmark plugin. When `"chat": {"template_kwargs": {...}}` is configured, each prompt is treated as a single `user` message and rendered through the checkpoint's own chat template (for example, `enable_thinking: false`); `chat` is folded into `protocol_sha256`, and `input_contract` in `describe` reports the active format and fixed sampling parameters. `engine_args` cannot rebind `model` or `tokenizer`, which always come from the submitted checkpoint. Remaining engine and sampling parameters are validated against the pinned library version, failing closed on unknown options rather than silently ignoring them. Multimodal inputs, raw token-ID inputs, and online serving are not currently declared as supported.

`lease` accepts only `image`, `timeout_s`, `gpu`/`gpu_mem_gb`, `cpu`, `mem_gb`, and `disk_gb`, with `role` fixed to `INFER`; the service propagates candidate labels and reserves an additional 120-second resource-collection margin beyond the execution timeout. The configured Python interpreter executes both the runner and the underlying inference library, verifying configured versions and dependencies inside that exact environment rather than inheriting the Host interpreter path.

## SGLang and LMDeploy Configuration

`sglang`, `lmdeploy`, and `vllm_batch` are three inferencers implementing the exact same contract: configuration fields, `items` schema, `predictions.json` identity checks, and `protocol_sha256` construction are identical across all three, with only three differences dictated strictly by the underlying libraries rather than arbitrary design choices.

```python
adapter = inference_adapter_from_config({
    "adapter": "sglang", "version": "<pinned-version>",
    "lease": {"image": "<pinned-inference-image>", "timeout_s": 3600,
              "gpu": 1, "cpu": 4, "mem_gb": 100, "disk_gb": 50},
    "python": "python3",
    "engine_args": {"dtype": "bfloat16", "tp_size": 1, "mem_fraction_static": 0.7},
    "sampling": {"temperature": 0, "max_new_tokens": 48, "n": 1},
    "chat": {"template_kwargs": {"enable_thinking": False}},
    "required_input_types": ["text"]
})
```

`lmdeploy` accepts one additional field, `backend` (defaulting to `turbomind`, with `pytorch` as the alternative); its `engine_args` map to the corresponding `EngineConfig` fields (`tp`, `cache_max_entry_count`, `dtype`, etc.), and its `sampling` maps to `GenerationConfig` fields (`do_sample`, `max_new_tokens`, `temperature`, etc.).

The three library-driven differences are:

- **Execution uses an in-process `Engine` / `pipeline` rather than each library's HTTP server.** A single batch job has no long-lived serving deployment to address, and SGLang's `Engine` and LMDeploy's `pipeline` are the exact core layers wrapped by their respective HTTP servers.
- **Prompt alignment is verified via token counts rather than echoed prompt strings.** Whereas the vLLM worker compares the raw prompt string echoed back by the engine, neither SGLang nor LMDeploy echoes prompts; instead, the worker encodes prompts locally using the checkpoint's own tokenizer and requires the prompt token count reported by the engine to match that exact encoded length, failing the request on any discrepancy. SGLang accepts `input_ids` directly; LMDeploy does not accept raw token IDs and instead takes rendered text with `do_preprocess=False`, so this token-length check simultaneously proves that `do_preprocess=False` did not silently wrap an extra template layer around the input.
- **`sampling.n` is implemented by the adapter rather than delegated to the library.** LMDeploy's `GenerationConfig.n` explicitly documents support for `n=1` only. The worker replicates each item's input `n` times within the same batch and regroups completions by position afterward, guaranteeing identical `n` semantics across all three inferencers independent of version-specific `n` handling.

`chat` likewise carries identical semantics across all three inferencers: a single `user` message rendered by **the checkpoint's own** chat template. Although LMDeploy ships its own conversation-template registry (matching template classes heuristically against model directory names and requiring manual overrides on misses), the adapter deliberately bypasses it—the checkpoint under evaluation is the sole authority on how it must be prompted, not a template guessed from a filename.

For the current verification milestone and remaining gaps of each inferencer, see its respective row in the [Library Support Matrix](LIBRARY_SUPPORT.md).

## Identity, Results, and Scope of Evidence

Both before and after scoring, the worker verifies `ArtifactStore` digests for the model and `items` along with pinned dependency versions; the runner digest and frozen configuration combine into `protocol_sha256` (covering both the container image declaration and runner code). Output count, original prompt ordering, item IDs, completion counts, generated text, and token counts are all verified. The output is a directory artifact containing `predictions.json` with input/model/protocol identities, per-item generated texts, and measured token counts, accompanied by resource usage from the lease receipt. Tokens generated by a Target model are recorded for provenance rather than billed against Driver request budgets, and do not imply enforcement of a separate Target token budget. Unmeasured resource fields remain `null`.

Structural output validation failures never return a valid result; command failures or mutated inputs collect no successful outputs, while compute resources are always released. Passing structural and identity validation does not prove model numerical quality or benchmark scientific validity—tokenizers, model architectures, hardware/drivers, actual container image contents, and sampling semantics still require domain verification. `LocalProcessBackend` provides no isolation and is used strictly for real CPU subprocess protocol tests where the vLLM module and version metadata are explicit test fixtures.

Subsequent milestones cover live model loading, serving assembly, crash recovery, and unified training -> inference -> pinned evaluation model evidence while preserving the five benchmark reproductions and multi-layer `Multivac-RSI` architecture goals.

## Agent Entry Point and Startup Configuration

GPQA's `examples/config_fragments/inference_vllm_minicpm.json` provides a complete inference configuration fragment (covering the MiniCPM base model, training outputs, and the vLLM image from framework image receipts); see [RUN_ACCESS_POLICY.md](RUN_ACCESS_POLICY.md) for how inference access is exposed to a run.

The `inference` section of a formal run configuration comprises `adapter_config`, `models`, `training_outputs`, `input_roots`, and `max_items_bytes` / `max_request_bytes` / `max_result_bytes` / `max_parallel`. `models` maps logical model aliases to pinned `path`/`sha256` entries (relative paths resolve against the configuration file's directory); `training_outputs=true` exposes completed, artifact-verified training outputs produced within the current run and requires `training` to be configured simultaneously. The Agent selects models using pinned aliases such as `initial` or `training/<job_id>`, and can never pass arbitrary Host filesystem paths or raw `ArtifactRef` objects. Selecting an inference model never switches the active Driver.

```json
{"model_id":"training/trial-001","items_path":"queries/items.json"}
```

The Agent writes the request JSON above inside its workspace and invokes:

```sh
multivac-rsi infer describe
multivac-rsi infer submit --path request.json --request-id query-001
multivac-rsi infer status query-001
multivac-rsi infer wait query-001 --timeout 30
```

Submission freezes both the request and the referenced input file, which must reside under one of the configured `input_roots`; cumulative copied bytes are enforced against the configured ceiling. A fixed request ID binds both model content and input semantics: resubmitting an identical request under the same ID simply observes the original job, whereas reusing an ID with different inputs fails. An observation timeout neither terminates nor re-dispatches execution. The Host-side `Unified Gate` (`Agent Gate`) rejects direct research operations invoked from the Host side. For failed jobs, the command's `stdout`/`stderr` tail is always written to Host-private `private_failure.json`; when `failure_feedback: "stderr_tail"` is configured, the Agent sees the exit code and redacted `stderr` tail inside `failure_detail` on failed results (whereas the default `"code"` exposes only the failure code), matching the identically named training option. Successful outputs return normalized predictions, artifact references, and resource receipts; command, transfer, validation, or parsing failures still return the released receipts and measured usage incurred by that request without leaking failed outputs or private exception tracebacks. Requests rejected prior to resource allocation return empty receipts and `usage=null`; if lease release itself fails without returning a receipt, usage is left unknown rather than inferred as zero. The Gateway remains the sole authoritative ledger, and presentation layers never double-charge.

Receipts are isolated per request with no cross-request caching keyed by model/input digests, and duplicate release calls on the same lease within a request never double-count usage. Across multi-lease operations, durations sum while peak metrics take the maximum; any missing measurement renders the corresponding aggregate field unknown (`null`). Monitor logs individual lease-release events alongside a terminal summary so nested receipts are never flattened into truncated text; Monitor omits unknown fields, whereas persisted job state and Agent-visible results preserve explicit `null` values.

Terminal job states are persisted for auditability and formal native terminal recovery; in-flight jobs remain rejected under default terminal recovery and never re-execute the original command. Result byte limits are checked after plugin projection rather than enforced as a streaming memory cap. Graceful shutdown waits for currently active requests to drain, and the Host never auto-starts a subsequent research round.

Before execution begins, an immutable Host-private manifest is persisted, binding the frozen request, inputs, candidate, and startup configuration/authority digest. The Agent sees only `manifest_sha256` and cannot submit its own manifest. `max_manifest_bytes` is configurable (default `4194304`), blocking execution creation if exceeded. An existing unregistered manifest can never be overwritten to force a rerun. For the full terminal recovery specification, see [Research Operation Recovery Contract](RESEARCH_OPERATION_RECOVERY.md).

Both successful and failed terminal outcomes are sealed into `terminal.json` and linked to `state.json` and Monitor via `terminal_sha256`. `max_terminal_bytes` defaults to `8388608` and is configurable; a failure while writing terminal evidence surfaces as `unresolved` without re-dispatching the job. Opening a retained directory on a trusted Host with `restore_terminal=True` requires the original Ledger, sealed terminal records for every job, and consistent configuration and artifacts; recovery reuses original request identities and predictions, with `project_artifact` resolving only retained artifacts without running inference. Formal native `--resume` runs preflight checks before allocating a new Agent worker and re-verifies during service assembly once the worker is ready.

On initial startup, the configured factory persists the pinned model catalog and `Candidate` identities; recovery loads from those retained `ArtifactRef` entries and model IDs rather than re-reading original Host model paths. `training/<job_id>` continues to resolve from recovered, completed training jobs without altering the Driver or implicitly selecting the latest checkpoint. Formal native startup preflight is active today; production in-flight job reattachment, managed Driver reconstruction, and full real-library/model benchmark acceptance remain future work.
