# Public Reproducible Framework Images (42 Frameworks)

Every training, inference, serving, evaluation, performance, and base framework supported by Multivac-RSI can be built or pulled directly from public upstream registries, PyPI, and GitHub — with **zero private registry dependencies**.

## 1. Build the shared GPU base (once, for GPU frameworks)

```bash
# Default base: pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel
# (For H200 / CUDA 13, pass --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:25.09-py3)
docker build -f docker/frameworks/Dockerfile.gpu-base --target gpu-base \
  -t multivac-rsi-framework:gpu-base .

# Optional: base + DeepSpeed
docker build -f docker/frameworks/Dockerfile.gpu-base --target training-base \
  -t multivac-rsi-framework:training-base .
```

## 2. Build or pull any of the 42 framework targets

All 42 entries are indexed in [`manifest.json`](manifest.json) with their exact Dockerfile, `--target`, GPU requirement, and upstream official image (when directly pullable).

```bash
# Training (13 targets): llamafactory, ms-swift, axolotl, unsloth, trl,
#   verl, dare, openrlhf, roll, slime, nemo-rl, megatron-lm, litgpt
docker build -f docker/frameworks/Dockerfile.training --target verl \
  -t multivac-rsi-framework:verl .

# Inference & Serving (10 targets): vllm, sglang, tensorrt-llm, lmdeploy,
#   llama-cpp, mlx-lm, ollama, triton-server, ray-serve, tgi
docker build -f docker/frameworks/Dockerfile.inference --target llama-cpp \
  -t multivac-rsi-framework:llama-cpp .

# Evaluation & Perf (13 targets): lm-eval-harness, opencompass, evalscope,
#   lighteval, inspect-ai, vlmevalkit, lmms-eval, harbor, ragas, deepeval,
#   promptfoo, guidellm, genai-perf
docker build -f docker/frameworks/Dockerfile.evaluation --target evalscope \
  -t multivac-rsi-framework:evalscope .
```

> **Official upstream images**: `vllm`, `sglang`, `tensorrt-llm`, `triton-server`, `tgi`, and `ollama` can also be pulled straight from Docker Hub / NGC / GHCR (see `upstream_image` in `manifest.json`) and optionally mirrored into your own registry.
>
> **Axolotl Python path**: the `axolotl` target installs into an isolated venv at `/opt/axolotl-venv/bin/python` (and symlinks `/usr/local/bin/axolotl`) so its `peft`/`transformers` pins never conflict with the base image.
>
> **Apple Silicon (`arm64`)**: CPU targets (`llama-cpp`, `ollama`, `triton-server`, `lm-eval-harness`, `opencompass`, `evalscope`, `lighteval`, `inspect-ai`, `harbor`, `ragas`, `deepeval`, `promptfoo`, `guidellm`, `genai-perf`) run natively on Linux/Mac Docker; for Metal-accelerated `mlx-lm`, install `mlx-lm` directly on macOS host Python. CUDA training/inference targets require an NVIDIA GPU Linux host.

## 3. Pin the image digest for Multivac-RSI

- **Single-host local Docker (`compute.backend == "docker"`)**: no private registry is required — pass the local tag (e.g. `multivac-rsi-framework:llama-cpp`) or its immutable local Image ID (`docker image inspect --format '{{.Id}}' multivac-rsi-framework:llama-cpp` -> `sha256:<64hex>`). The platform automatically resolves and pins local Docker tags to their immutable Image ID at launch time.
- **Multi-node / cluster backends (`rjob`, Slurm, etc.)**: push to your cluster registry and pin `<your-registry>/<repo>@sha256:<digest>` in your site profile or run config.
- **Offline hash-locked wheelhouse builds (optional)**: for air-gapped clusters, use `python -m multivac_rsi.framework_images resolve` + `prepare` with the descriptors under `examples/framework_images/`.
