# PostTrainBench AIME 2025 progress

Status: task-package preparation and contract validation; no post-training or AIME score closure yet.

## Verified

- Official PostTrainBench pinned at `53685f4eac6cfc64977316af2aaf7fafc515c254`.
- Official task contract read: agent post-trains a fixed base, writes `final_model`, and evaluator runs `src/eval/tasks/aime2025/evaluate.py` through vLLM/Inspect. AIME2025 data is disallowed for training.
- Adapted base model is MiniCPM5-2B, fixed input path `/mnt/shared-storage-user/account/rsi/models/models--openbmb--MiniCPM5-2B`, weight hash `14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c`.
- `posttrain_aime2025` backend is Host-only and rejects answer-file fallback. It validates a `final_model` directory, HuggingFace config, weights and an immutable weight fingerprint.
- Real MiniCPM base passed the final_model contract smoke; reported architecture is `LlamaForCausalLM`. This is a directory/weight check only, not training or AIME evaluation.
- Contract test passes on Linux.
- A real H200 rjob smoke completed 1/1 MiniCPM training step with 8 CPU and 128GiB, using built-in arithmetic auxiliary rows and no AIME2025 data. Receipt records `aime2025_data_used=false`; merged output was archived as `/home/account/posttrain-smoke3/final_model` after a Host permission fix. This proves training/artifact plumbing, not AIME score.
- The official AIME evaluator imports `inspect_ai` and `inspect_evals`; these are not installed in the current control environment, while vLLM is discoverable. No AIME score is claimed until an evaluator-capable image/runtime is staged.
- The platform broker now preserves the Host backend object and passes the exact submitted `final_model` path to a bound PostTrain runner; the weights path cannot fall back to `answers.json`. A Host runner can be injected through `open_from_package(..., backend_kwargs={"runner": ...})`.
- The official upstream invocation is now captured in `scripts/posttrain_run_official_eval.sh`; it requires the upstream `evaluate.py` and emits a runtime receipt plus the official Inspect metrics JSON.
- A pinned Apptainer evaluator recipe and direct requirements are now staged under `docker/posttrain-evaluator/`; they mirror the upstream CUDA/vLLM/Inspect runtime and remain separate from the training worker image.
- Official dependency pins and container source are recorded in EVALUATOR_RUNTIME.md; no substitute grader is being used.
- The first smoke submission was rejected for an unavailable quota group and the second artifact was root-owned; both issues were diagnosed without changing the task contract. The successful run used `project_gpu`, followed by a CPU-only permission repair job.

## Pending before closure

1. Create matched pristine MiniCPM baseline final_model with `scripts/posttrain_make_pristine.py` and evaluate with the official AIME evaluator adapted to the local environment.
2. Run at least two Agent-driven post-training revisions with Host-owned train leases, immutable final_model snapshots and aggregate AIME feedback.
3. Re-evaluate selected final_model and baseline under the same evaluator/template; retain raw Inspect receipts and resource ledger.
4. Review AIME contamination boundary, model provenance, final_model weight fingerprints, Agent trajectory and platform adaptation gaps.

The current Windows workbox cannot resolve the configured `control-host` SSH alias and cannot read the protected SSH identity, so remote evaluator staging and GPU execution remain pending for the next connected control-plane turn. Local branch changes are committed; no benchmark score is reported from them.
