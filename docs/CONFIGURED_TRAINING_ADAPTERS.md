# Configured Training Library Adapters

Status: The common `TrainingAdapter`/`TrainingPlan` abstractions, registry wiring, and `TrainService.run_plan` are implemented. The initial LlamaFactory full-parameter SFT/DPO recipes compile into this unified plan. CPU protocol checks use explicit fixture commands and metadata, and do not represent live acceptance of LlamaFactory, MiniCPM, or GPU execution.

## Scope: Length Filtering and Recipe-Field Rejection Apply Only to the `trl` Adapter

Two behaviors are frequently mistaken for platform-wide guarantees, whereas empirical inspection confirms **both are properties of the `trl` adapter alone** (verified 2026-11-20 in `src/multivac_rsi/trainers/`):

| Adapter | Drops and counts overlong examples | Rejects recipe fields that alter example length |
|---|---|---|
| `trl` | Yes | Yes |
| `llamafactory` | No | No |
| `ms_swift` | No | No |
| `pinned_program` | No | No |
| `python_method` | No | No |

The division of responsibility in the mechanism must be stated clearly so it is not misread as a half-finished platform feature: the `TrainingPlan.length_filter` field, its validation, and the pre-launch lower-bound check `check_training_sequence_length` all live on the platform side (`multivac_rsi/training.py`), whereas **`trl` is the only adapter that populates this field in the plan** (`trainers/trl.py:493`). The other four adapters construct plans without this field, so `TrainService._length_filter_note` returns `None` for them — **not zero dropped examples, but never measured**.

The receipt layer **distinguishes** these two cases deliberately: "never measured" is the **absence** of the `data_length_filter` field, whereas "zero examples dropped" is `{kept: N, dropped: 0}`. The two shapes differ and are pinned by a committed contrast test (`tests/test_training_agent_entry.py::test_a_job_whose_plan_declares_no_filter_reports_no_count`, whose comment explicitly notes `"absent is not measured 0"`).

**However, the reason for absence is not recorded in the receipt**: a reader inspecting a receipt without `data_length_filter` cannot distinguish "this adapter never measures length" from "this plan happened not to declare a filter" unless they independently know which adapter ran. This is likewise a scope statement: if `trl` remains the sole adapter used for weight-updating runs going forward, documenting this fact here for human readers suffices without adding fields to the receipt.

Consequently, neither the "drop and count overlong examples rather than truncating" rule nor the rejection of fields that alter the rendered length of an example (`assistant_only_loss` / `packing` / `chat_template_path` / `skip_prepare_dataset` / `eos_token`) **protects training runs executed through the other four adapters**. Nothing inspects their analogous switches.

This is a **scope statement**, not an open action item: whether to extend coverage depends on whether adapters other than `trl` will be used for weight runs. Anyone launching a weight run on another adapter should read this section first.

## Public Interfaces

`TrainingCapabilities` declares algorithm and lifecycle capabilities; `TrainingAdapter` provides `capabilities`, `prepare`, and `train`. Users can register custom factories under the `training` category of `AdapterRegistry`, while selecting an installed entry point still requires explicit loading. Common platform services contain no training-library commands or task names. Each plan freezes `ArtifactRef` bindings (model, data, recipe, and related inputs), command, environment, dependencies, `TRAIN` resources, metadata, and the platform executor digest; the plan `sha256` binds the complete execution request.

`TrainService.run_plan` reuses the existing `ComputeClient`, `Gateway`, budget accounting, and `ArtifactStore`. Inputs are resolved and validated before resource acquisition; the worker verifies input digests before and after training, checks the library version using the configured interpreter, runs a single command, and collects a non-empty output directory, returning `TrainResult`, candidate provenance, and lease usage. The framework plugin then validates its own output structure. On observation timeouts or transient observation failures, the service waits on the same resource up to the configured deadline without automatically requesting a replacement resource. Lease release executes on both success and failure; if release fails, no successful result is returned.

The library adapter interface itself remains synchronous; outside it, the common `TrainingAction` provides asynchronous Agent submission, status queries, and observation waiting, integrated into the unified launch configuration. Terminal-state restoration and explicit tracked recovery are wired in; this does not claim that all five tasks have migrated to the new interface. `fixed_recipe` mode explicitly rejects arbitrary `run_plan` calls while retaining its existing fixed-command entry point; subsequent migrations must bind plugin entry points according to each task's permitted modification scope rather than invoking the new interface to bypass existing mode constraints. This is not a compatibility layer for legacy Host loops or legacy experiment formats.

## LlamaFactory Configuration and Invocation

Below is a Host-side Python assembly example; environment settings, versions, and prepared data must be populated with real values. Framework dependencies can be installed into a pinned image ahead of launch via `multivac-rsi-images resolve` / `prepare` to produce a preparation receipt (see [Framework Image Preparation](FRAMEWORK_IMAGE_PREPARATION.md)); the training adapter itself never modifies container images.

```python
from multivac_rsi.training_runtime import training_adapter_from_config

adapter = training_adapter_from_config({
    "adapter": "llamafactory",
    "version": "<pinned-installed-version>",
    "lease": {
        "image": "registry.example/llamafactory@sha256:<real-image-digest>",
        "timeout_s": 7200, "gpu": 1, "cpu": 8, "mem_gb": 128, "disk_gb": 40
    },
    "python": "python3",
    "required_algorithms": ["sft", "dpo"]
})
plan = adapter.prepare(
    model=model_ref, data=dataset_ref,
    recipe={"stage": "sft", "finetuning_type": "full", "dataset": "train",
            "learning_rate": 1e-5, "max_steps": 10},
    artifacts=host.artifacts,
)
result = adapter.train(plan, service=host.agent_context().train,
                       artifacts=host.artifacts)
```

`model_ref` and `dataset_ref` are authorized, frozen directory `ArtifactRef` objects; the Agent never receives Host filesystem paths. The model directory contains the initial model, and the data directory supplies `dataset_info.json` together with the corresponding data files in LlamaFactory format. The `dataset` named in the recipe must exist in the frozen dataset registry. Specific SFT/DPO column schemas and MiniCPM compatibility must still be empirically verified against the chosen library and model versions and are not certified by this example.

The default library command invokes `-m llamafactory.cli train <recipe.json>` under the configured interpreter, matching the verified official CLI/JSON argument entry point. Library commands, versions, and dataset formats belong to the plugin; the container image provides library dependencies, and the platform does not install LlamaFactory into the Kernel. Dependency probes run under the configured interpreter and training environment to verify versions both before and after training. The compute role is fixed to `TRAIN`, and `env` passes through `Gateway` validation so policy cannot be bypassed by injecting environment variables.

`model_name_or_path`, `dataset_dir`, `output_dir`, `do_train`, and `overwrite_output_dir` are bound by the plugin: `prepare` rejects user recipes that attempt to override them, and `train` re-verifies them so manual plan tampering cannot bypass the check. Other scientific hyperparameters are passed through to the library for validation, while the Agent entry point further restricts modifiable fields according to launch configuration. The common `TrainingRecipePolicy` freezes `base_recipe` and `mutable_fields`. The Host uses `prepare_training_request` to compile JSON Pointer modifications submitted by the Agent rather than accepting arbitrary whole-recipe replacements. Field permissions are compared segment by segment along the JSON Pointer path, allowing configuration of either a subtree or an individual leaf field; replacing a parent field cannot bypass leaf-field restrictions, and requests mixing parent and child replacements are rejected. By default, `mutable_fields` is empty (nothing is mutable). The compiled plan records the policy digest, applied changes, and original model/data digests. Example:

```python
from multivac_rsi.training import TrainingRecipePolicy, prepare_training_request

policy = TrainingRecipePolicy(
    {"stage": "sft", "dataset": "train", "finetuning_type": "full", "learning_rate": 1e-5},
    ("/learning_rate",),
)
plan = prepare_training_request(
    adapter, policy=policy, changes={"/learning_rate": 2e-5},
    model=model_ref, data=dataset_ref, artifacts=host.artifacts,
)
```

Field names come from user configuration rather than a Kernel allowlist of training hyperparameters. Host-side compilation is now bound to the Agent entry point via configuration; model sources and allowed data-read directories are likewise constrained by the launch configuration. Full backend isolation, artifact publication, and end-to-end evaluation integration remain subject to live verification, so this does not claim complete end-to-end authorization. Synchronous training registry assembly rejects plugins that declare asynchronous or run-recovery capabilities, preventing unimplemented lifecycle capabilities from being advertised to callers.

At present, only `sft`/`dpo` with `finetuning_type=full` is declared; LoRA export is not implemented in this adapter, and adapter weights must not be treated as a standalone full model. Outputs must contain at least `config.json` and non-empty `model*.safetensors` or `pytorch_model*.bin` files; this is a structural check only and does not substitute for inference-loading verification.

## ms-swift Configuration and Invocation

`ms_swift` and `llamafactory` are two trainers implementing the exact same contract because ms-swift accepts the same form of input: `swift sft <config.json>` is its native entry point — `swift.cli.main` reads the first positional argument ending in `.json`, expands each key into `--key value`, and dispatches — so the recipe is a JSON document written out and bound by the adapter rather than an argument vector spliced together per request.

```python
adapter = training_adapter_from_config({
    "adapter": "ms_swift", "version": "<pinned-installed-version>",
    "lease": {"image": "<pinned-training-image>", "timeout_s": 7200,
              "gpu": 1, "cpu": 4, "mem_gb": 100, "disk_gb": 200},
    "python": "python3",
    "required_algorithms": ["sft"]
})
plan = adapter.prepare(model=model_ref, data=dataset_ref, recipe={
    "model_type": "qwen3", "template": "qwen3",
    "tuner_type": "lora", "tuner_backend": "peft", "lora_rank": 8,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "max_steps": 6, "torch_dtype": "bfloat16", "report_to": "none"
}, artifacts=host.artifacts)
```

The adapter binds four fields — `model`, `dataset`, `output_dir`, and `add_version` — and rejects any recipe that sets any of them itself. Three additional behaviors are specific to ms-swift and are documented here so they do not have to be rediscovered on GPU workers:

- **Data is a single file, not a directory.** ms-swift also accepts directories, but along that code path it hands the directory to `datasets.load_dataset` and renames `dataset_infos.json` inside it — mutating an input whose digest was already verified and causing post-execution digest re-verification to fail. A single JSON Lines file is also the path measured under the library lock. It is bound to `/job/training/inputs/dataset.jsonl`, where the file extension matters because ms-swift dispatches local dataset readers by extension.
- **Row validity follows ms-swift's own dispatch rules, not guesswork.** `AutoPreprocessor` selects `MessagesPreprocessor` when it sees `conversation`, `conversations`, or `messages`; selects `AlpacaPreprocessor` when both `instruction` and `input` are present; and otherwise falls back to `ResponsePreprocessor` (requiring one query column plus one response column). The first record failing all three shapes is rejected before any compute resource is requested, with an error message listing all three accepted schemas.
- **`add_version` is pinned to `false`.** Left at its default, ms-swift appends a `v<n>-<timestamp>` subdirectory under `output_dir`, landing checkpoints at a wall-clock-dependent path; once pinned, checkpoints land deterministically at `<output>/checkpoint-<step>`. `validate_result` reads from that path, with structural requirements conditioned on `tuner_type`: `full` requires a complete model, whereas any other tuner requires a PEFT adapter.

`swift rlhf` is a separate execution path that this adapter does not invoke, so `algorithms` declares `sft` only. Two API changes in 4.6.0 are recorded in the library-lock evidence: there is no `swift.llm` (`sft_main` and `SftArguments` are exported from top-level `swift`), and there is no `train_type` (the field selecting the tuner is `tuner_type`). For its current verification depth and remaining gaps, see its row in the [Library Support Matrix](LIBRARY_SUPPORT.md).

## Relationship to Other Modules

Training execution is initiated through `ComputeClient` under the Agent identity, inheriting resource, budget, and role boundaries; the service never calls `rjob` directly and never generates next-round research decisions. Candidate provenance records the model source, training plan digest, algorithm, and parent candidate so downstream inference and evaluation stages can consume it. The Driver remains strictly independent of the training target.

Still required for full closure: live training-state recovery validation, secure artifact publication and evaluation submission in production environments, remote workspace and isolation acceptance, vLLM loading verification, real combinations across the three training libraries, and end-to-end verification of the five fixed evaluation protocols. Local fixture results do not substitute for these acceptances.

## Unified Launch Configuration and Agent CLI

Formal `multivac-rsi-run` configurations may include a `training` block. Below is a representative fragment whose placeholders must be replaced with an actual model directory, `ArtifactStore` digest, version, and container image; configuring this block does not trigger training automatically at launch.

```json
{
  "training": {
    "adapter_config": {
      "adapter": "llamafactory",
      "version": "<pinned-installed-version>",
      "python": "python3",
      "lease": {"image": "<pinned-image>", "timeout_s": 7200, "gpu": 1, "cpu": 8, "mem_gb": 128}
    },
    "model": {"path": "assets/model", "sha256": "<artifact-store-directory-digest>"},
    "recipe": {"stage": "sft", "dataset": "train", "finetuning_type": "full", "learning_rate": 1e-5},
    "mutable_fields": ["/learning_rate"],
    "data_roots": ["data"],
    "allow_model_evolution": false,
    "max_parallel": 1,
    "max_data_bytes": 268435456,
    "max_request_bytes": 65536
  }
}
```

`model` and optional `assets` entries each contain `path` and `sha256`, with `path` resolved relative to the launch configuration directory; digests use the `ArtifactStore` identity format rather than mixing with the evaluation `payload_digest` directory algorithm. The resource role is fixed to `TRAIN`. `assets` supplies fixed supplementary inputs and is forbidden from overriding `model`, `data`, or `recipe`. Custom training factories are loaded from an explicitly selected `training` entry point; built-in adapters use the exact same registration contract.

Binding occurs before the Agent starts and after the evaluation submission workspace is established: default tasks use the Host workspace, whereas worker-hosted tasks use their actual submission workspace. At present, only local entry-point checks have run; remote worker workspace binding awaits live verification. The initial model and fixed assets are frozen and verified at startup, whereas the data request file and dataset directory are frozen at submission time. Size limits are enforced cumulatively by `ArtifactStore` during copying under a shared content-byte budget across the file tree; exceeding the cap aborts the copy and reclaims temporary snapshots, so concurrent growth of a source file cannot cause a copy to write past budget. This is a content-byte budget, not an OS quota over file counts, directory metadata, or disk blocks. POSIX platforms use descriptor-anchored symlink-free traversal; portable Windows paths retain symlink checks without claiming equivalent descriptor-level TOCTOU isolation against adversarial path replacement.

The Agent writes a JSON request file at a path relative to its submission workspace, for example `request.json`:

```json
{"data_path":"data/round1","changes":{"/learning_rate":0.00002}}
```

The Agent then executes:

```bash
multivac-rsi train describe
multivac-rsi train submit --path request.json --request-id trial-001
multivac-rsi train status trial-001
multivac-rsi train wait trial-001 --timeout 30
```

`request_id` is mandatory. Re-submitting the same ID with identical frozen inputs reuses the original job; modifying data or recipe changes requires a new ID. `submit` accepts only a workspace path and request identity, and the JSON payload accepts only `data_path`, `changes`, and an optional `base_job_id`; arbitrary execution plans, images, resources, commands, or Host model paths cannot be passed. `data_path` must reside beneath one of the configured `data_roots`, forbidding absolute paths, path traversal, or symlinks. Underlying filesystem isolation still depends on a validated execution backend; `LocalProcess` is not an adversarial sandbox.

**Held-out fingerprint check** (module `multivac_rsi.heldout_guard`): when an evaluation plugin freezes splits and writes held-out instance fingerprints to `control/heldout_fingerprints.json` (private to the Host and never mounted into the Agent environment), every `train.submit` inspects the frozen data snapshot prior to requesting a training lease: exact strings such as instance IDs, instance-defining numeric sequences (consecutive numbers each falling within tolerance, catching reformatted representations), byte digests of held-out files, and mid-segment base64 image probes (catching images inlined in transcripts). Any match refuses submission immediately; the refusal message reports only which data file triggered and which probe category matched, without echoing any held-out values, while the Host log event `training_data_refused` records the matched instance and split. The `held_out_check` field in `train.describe` reports whether this guard is active. Runs without a fingerprint file behave unchanged.

A timeout on `wait` terminates only that observation call without cancelling or resubmitting the job; the original `job_id` can be observed again. The Host never modifies data or triggers retraining automatically. When `allow_model_evolution=true`, the Agent may specify the `base_job_id` of a completed training job within the current run as the starting model, recording parent lineage on the resulting candidate; this is disabled by default and never alters the Driver model.

Status responses return the candidate `ArtifactRef` and known resource usage (`null` where unknown); failure diagnostics stay on the Host, and public responses never expose raw arbitrary `stderr`. Monitor records Agent submissions, job completions, plan and input identities, and resource usage. Trained weights are neither automatically published into the Agent filesystem nor automatically submitted for evaluation on the Agent's behalf. Instead, the Agent explicitly selects a completed training job to initiate evaluation through the artifact handoff path below. If a launch configuration requests unimplemented live training recovery, the entry point rejects launch explicitly rather than silently rerunning jobs.

## Agent-Selected Evaluation of Training Artifacts

```bash
multivac-rsi train evaluate trial-001 --attempt-id eval-001 \
  --rationale "Select training artifact from this round to validate data changes" --changed-surface training_data
multivac-rsi eval wait eval-001 --timeout 30
multivac-rsi eval last-result
# Subsequent modifications and retraining remain up to the Agent; final selection must also be requested explicitly.
multivac-rsi eval request-final --attempt-id eval-001
```

The `training` configuration binds to the existing evaluation `Broker` without creating a separate scorer or altering the evaluation protocol. The evaluator must be configured as `async`, and `candidate_kind` must match one of the artifact representations declared by the training plugin; the initial LlamaFactory adapter declares `weights/final_model`. When the evaluation target is incompatible, `describe` reports `handoff` as disabled and `evaluate` rejects requests.

Evaluation handoff requests accept only `job_id`, `attempt_id`, `rationale`, and `changed_surface`. The referenced job must have completed within the active training service, which locates and verifies the output artifact itself; callers cannot supply Host paths, raw `ArtifactRef` objects, jobs from other runs, or incomplete candidates. `attempt_id` is mandatory and cannot be rebound to a different job or metadata; duplicate requests that already obtained an acknowledgment observe the same attempt without implicit rescoring. While a submission is still in flight, the service responds with `submission_pending`; when an earlier submission did not return confirmation, it does not resubmit automatically, requiring the caller to observe the original attempt first.

`Broker.submit_artifact` is a trusted server-side interface accepting a `CandidateArtifactBinding` that carries the digested artifact, provenance, and service-resolved Host source path; the network `Agent Gate` does not accept this object. The Broker re-verifies source identity, re-freezes and re-verifies the artifact inside its own `ArtifactStore`, and then routes it through the shared `kind` check, stopping budget, Monitor metadata/anti-cheat checks, receipt verification, feedback projection, and final-selection machinery. `MethodSubmission` does not fabricate fake Agent workspace paths; provenance is recorded directly on the candidate's `provenance` record. Training and the Broker may use separate artifact stores without assuming an `ArtifactRef.id` from one store resolves directly in another.

Input identity checks and copying from private frozen directories do not by themselves prove physical backend isolation; final model loading, real Agent iteration from feedback, container/remote environments, training recovery, and the five benchmark protocols must still be accepted independently.

## Per-Request Training Receipts

Training and inference share `ReceiptCapture` to collect actual per-request resource receipts at the Compute release boundary. Failed receipts are no longer cached and looked up by plan digest; distinct requests sharing the same plan carry independent usage and lease evidence, and pre-execution failures never inherit usage from an earlier request. `Gateway` remains authoritative for billing, while read-only projections never deduct budget.

Agent status responses include `usage` and `resource_receipts`. When no receipt has returned yet, these appear as `null` and an empty list rather than inferring zero consumption; unmeasured metrics remain `null`. Across multiple leases, durations sum and peak values take the maximum, while any missing value renders the corresponding aggregate unknown (`null`). Monitor logs each `training_resource_released` event individually as well as the terminal aggregate usage. Terminal states (succeeded, candidate-ready, or failed) are published atomically under the same lock as their receipts rather than reporting completion first and backfilling accounting later.

If plugin output validation raises an exception, release receipts are still preserved, while the failure returns neither a candidate nor private exception text. This mechanism strengthens resource accounting evidence only; it does not provide automatic recovery, automatic retries, or autonomous research decisions. The Agent still explicitly decides the next round.

Before execution begins, each training request writes an immutable, non-overwritable private manifest capturing the full plan, request, parent candidate, input references, and launch authority digest; the Agent sees only `manifest_sha256`. `max_manifest_bytes` is configurable (default `4194304`), and exceeding it aborts execution creation. On restore, the manifest reader re-verifies every input and authority binding; jobs with sealed terminal evidence can be restored formally, whereas recovering an in-flight job requires explicit `tracked` mode and a backend capable of reattaching to the original resource. See [Research Operation Recovery Contract](RESEARCH_OPERATION_RECOVERY.md).

## Restricting Resource Entry to Authorized Services

Configuring `training.recipe` and `mutable_fields` alone does not prevent an Agent from independently requesting a raw `TRAIN` lease to run arbitrary commands. Tasks that must enforce execution exclusively through controlled service interfaces should configure `TaskSpec.extra`:

```json
{
  "service_only_roles": ["train", "infer"],
  "service_scopes": {
    "train": {"roles": ["train"]},
    "infer": {"roles": ["infer"]}
  }
}
```

A reusable fragment is provided in `examples/config_fragments/research_service_routes.json`. This configuration enters `TaskSpec` and `RunAuthority` prior to launch; it is not a runtime toggle. Direct `AgentGate` `lease.request` calls or `ComputeClient.request` calls reject these roles before Backend provisioning, whereas authorized training and inference services still request resources under the Agent requester identity and remain subject to the original role permissions, recipe policy, budget, and resource caps. `describe.request_routes` lists `direct` alongside available service names without exposing access credentials. The Host retains authority to execute supervision and fixed evaluation protocols under explicit Host credentials; this restriction never transfers research-iteration decisions to the Host.

Custom services can declare their own covered roles under `service_scopes`; `service_only_roles` may select only roles that are already Agent-requestable and covered by at least one configured service. When omitted, direct lease requests remain enabled for tasks that authorize the Agent to experiment with arbitrary training or inference code. API entry-point restrictions do not replace physical sandbox isolation and do not stop an Agent from using other compute roles it has been granted, so tasks must constrain remaining resource permissions in tandem. GPQA has been migrated and enables this restriction. Tasks that still rely on direct `lease` commands must migrate their Agent instructions and execution interfaces first to avoid claiming service-only control on a configuration that cannot execute.

`TrainingCapabilities.input_contract` allows each adapter to declare its expected dataset format and managed fields, projecting them to the Agent through `train describe` without `TrainingAction` branching on library names. `TaskSetup` can declare `required_research_services` and validate cross-service configuration consistency, rejecting missing services before Backend construction.

Terminal job outcomes are additionally sealed in `terminal.json` and linked to runtime state and Monitor records via `terminal_sha256`. `max_terminal_bytes` defaults to `8388608` and is configurable. A trusted Host may explicitly pass `restore_terminal=True` together with the original `Ledger` to restore typed plans, candidates, parent lineage, and original resource receipts; once all retained jobs pass verification, the registry is installed so duplicate requests neither retrain nor double-charge budget. Incomplete evidence is surfaced as `unresolved` or refuses recovery. Native resume and evaluation handoff are wired together in integration tests, while live cluster environments and full models remain subject to operational acceptance.

When restoring via the configured factory, startup-frozen model and asset references are reused directly so missing original Host paths do not trigger re-import. Training-to-evaluation submissions use the common `EvaluationHandoffs` registry, persisting intent prior to submission and sealing the acknowledgment once confirmed; on recovery, the registry cross-checks the Broker's original attempt and candidate provenance, observing the original scoring attempt if the acknowledgment was lost rather than submitting a second time. Unconfirmed original IDs remain `unresolved`, and Broker identity conflicts abort recovery. The native resume entry point validates retained research evidence prior to Backend construction and re-verifies it once the worker is ready; if an earlier evaluation attempt cannot be confirmed, launch is refused rather than silently re-dispatching.

When an in-flight submission call raises an exception during normal execution, that `attempt_id` likewise latches into `unresolved` so ambiguity never turns into duplicate dispatch. The action that unlatches it is **observation**: calling `eval.attempt_status` (or ID-less `eval.status`) runs the exact same identity-verified reconciliation against unacknowledged entries as the recovery path and reports `handoff_reconciled` in the response: `acknowledged` means the Broker did receive the submission, seals the acknowledgment per the Broker's record, and makes any subsequent submission with that ID simply replay the acknowledgment without re-dispatching; `absent` means the Broker holds nothing under that identity, returns `submission_absent` alongside `next_step`, and **permits the exact same binding to be resubmitted once** — which is not a duplicate dispatch because absence on the Broker has been positively observed. That single retry allowance is consumed immediately: if the retry fails again, the entry re-latches and requires another observation before reopening. Refusal messages explicitly name `eval.attempt_status` because an Agent told merely to "observe" cannot tell which observation command clears the latch — in `v02lora-chain-20261116e`, the gen-0 Agent collided with this latch for roughly 240 steps and produced zero candidates across the entire generation. The post-crash recovery path remains stricter: if a retained entry is absent from the Broker during recovery, it stays `unresolved` and does not reopen for resubmission because `validate_retained_sources` has already rejected that state prior to launch.

Trusted evaluation plugins can call `TrainingAction.authorize_artifact(provenance, frozen_path, require_gpu=...)` to verify complete candidate identity, plan, digests, and terminal evidence against the common training registry. When `require_gpu=True`, verification additionally checks released `TRAIN` resource receipts. Here `provenance` comes from the Broker's trusted artifact handoff (`execution_context.artifact_source`); identically named metadata submitted directly by an Agent is never projected as execution authority. Self-written files such as `trainer_meta` or `device=cuda` claims inside a candidate directory cannot prove training provenance.
