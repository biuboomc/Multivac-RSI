# Framework image preparation and three-library smoke — 2026-10-12

The first selected stack is LlamaFactory + vLLM + lm-evaluation-harness. This is an adapter acceptance step before the five research reproductions. No five-task run was started.

## Configured image delivery

`rsiplat-images resolve` now resolves selected package versions against a digest-pinned base image and produces an offline wheelhouse with SHA256 hashes. `rsiplat-images prepare` installs those wheels in a derived image, checks installed versions and a configured CLI command before publishing, pushes the image, and repeats the checks against the registry digest. Existing digest-pinned images can be selected and checked without rebuilding. `RunConfig.framework_images` embeds the resulting receipt and checks selected training, inference, and compute evaluator image/interpreter/version bindings before the Agent worker is allocated. The builder and registry credentials stay Host-side.

The three verified images and their full wheel/source hashes are in [the image receipt](../evidence/2026-10-12-framework-images.json). Durable wheelhouses, locks, resolver reports, and receipts are in `/mnt/shared-storage-user/account/rsi/source/runtime/framework_images/20261012/` on control-host. The build and smoke configs are in `examples/framework_images/`. The LlamaFactory derivative removes `apex` and vLLM from its base because their installed optional modules conflict with its Transformers version; this is configuration of that environment, not a Kernel branch on LlamaFactory or the benchmark name.

## Real library handoff

Independent test directory: `/mnt/shared-storage-user/account/rsi/runs/framework-trio-smoke-20261012-01`.

| Step | Result | Evidence |
| --- | --- | --- |
| LlamaFactory 0.9.3 | One CPU SFT step on a tiny offline GPT-2 model and four public synthetic rows; complete `model.safetensors` and tokenizer saved | [Training metrics](../evidence/2026-10-12-framework-trio-train.json), `train_loss=2.666625` |
| vLLM development version | One H200 worker loaded the trained full checkpoint and generated 8 tokens; checkpoint tree SHA256 `5b1068ed57de6d0db33222e8aa679b04abf0de835c6a88bb27b2f7b93e5c8b8a` | [Inference result](../evidence/2026-10-12-framework-trio-vllm.json), rjob `rsiplat-trio-vllm-20261012-02-64154297` succeeded |
| lm-evaluation-harness 0.4.13 | HF adapter loaded the same trained checkpoint and scored two public custom arithmetic questions | [Native result](../evidence/2026-10-12-framework-trio-lm-eval.json), `exact_match=0/2` |

The score is expected from a randomly initialized tiny model; it is a protocol result, not a claim of model improvement. The first GPU attempt failed in vLLM V1 multiprocessing despite a working GPU; a separate Torch/NVIDIA probe succeeded, then setting `VLLM_ENABLE_V1_MULTIPROCESSING=0` in the inference environment made the same checkpoint load. The failed rjob is `rsiplat-trio-vllm-20261012-01-61174248`; the diagnostic rjob is `rsiplat-trio-probe-20261012-01-46115679`. The first submit using `project_gpu` was rejected before worker allocation; the authorized workload group was `project_gpu`.

## Remaining acceptance gate

These three library commands were deliberately executed as an infrastructure smoke, not as an Agent research attempt. The next gate is a configured platform run in which the Agent sees the selected training, inference, and public evaluation capabilities, chooses a data/method change, submits a training job, observes its checkpoint and evaluation feedback through the public CLI, and decides whether to continue. The Host must execute the fixed evaluator in the bound HEVAL image and retain identity, budget, Monitor, and recovery receipts. Five-task research resumes only after this public path passes; each of the five then needs its own fixed scientific protocol acceptance.
