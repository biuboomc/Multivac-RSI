# 库支持矩阵

平台**不安装任何库**。一次运行在配置里选一个训练/推理/评测适配器，Host 侧的镜像准备步骤
把那个适配器的依赖装进它自己的钉死镜像（见 [框架镜像准备](FRAMEWORK_IMAGE_PREPARATION.md)）。
所以这张表不是一份已安装清单，而是**配置可以指名什么**，每一项带一个诚实的状态。
一条选择项怎么写、以及任务包怎么自带适配器代码，见 [插件引用](PLUGIN_REFERENCES.md)。

这张表由 `src/rsiplat/library_catalog.py` 持有，`tests/test_library_catalog.py` 强制：
凡状态声称有代码的，它的 entrypoint 必须真的能解析；这份文档和那份代码必须列同样的条目。
在此之前的那张表没有任何代码读它，于是 7 个 entrypoint 里有 3 个指向不存在的模块而无人发现。

## 剩下的在等什么

每一条未完成的记录都属于下面三组之一，`tests/test_library_catalog.py` 强制这个覆盖是完整的：
一条既不是已完成状态、又不出现在任何一组里的记录会让测试失败。

这里原本还有一组「只等一次镜像推送」的 12 个库。2026-10-31 它们全部推完了：镜像建好、
按 digest 推进操作者自己的镜像仓库（和 worker 镜像同一个仓库，不是共享的项目仓库），
并且由 `prepare` 把每个发行包的版本从推上去的那个 digest 里读回来核对过，所以它们现在
是 `image_prepared`，不再在等什么——每个 digest 和它探到的版本见
[`evidence/2026-10-31-framework-images-pushed.json`](evidence/2026-10-31-framework-images-pushed.json)。

### 还差一个自带非 pip 组件的基座（3 项）

这三项同样 `library_locked`、同样跑出了真结果，但**它们的真结果是在加过东西的镜像里跑出来的**，所以写不出 prepare 描述符——`FrameworkImageSpec` 只装 pip 发行包：

- `deepspeed` 在 CPU 加速器上建进程组时即时编译 `deepspeed_shm_comm`，镜像里要有 `g++` 和 `libgomp1`。
- `browsergym` 装进来的是浏览器驱动而不是浏览器，要一份浏览器二进制加 chromium 的运行时库（playwright 1.44.0 自己的 `install --with-deps` 在这个基座上直接失败，它写的是 Debian 12 的包名；而装完之后不能 purge 掉发行版 chromium，那会把 `libgobject-2.0.so.0` 一起带走）。
- `ollama` 的 pip 包只是客户端，服务端是 1.5 GB 的 `tar.zst`，和客户端完全不同的版本号。

缺的不是平台能力：`base_image` 本来就可以指任何镜像，`ExistingFrameworkImageSpec`（`kind: "prebuilt"`）还能直接收一个别人建好的镜像。
缺的是**一个建好并推上去、按 digest 钉死的基座**。
注意其中一项已经躺在推好的镜像里了：共用的训练镜像装着 deepspeed 0.19.9，探测也确认了这个版本，
按状态的字面意思它够得上 `image_prepared`。这里仍然把它算作没完成，因为那个镜像里没有 `g++`、
也没有 `libgomp1`，锁记录里那次 ZeRO 的真结果是在另一个加过这两样的镜像里跑出来的——
拿那张回执去给它记一个「镜像就绪」，等于记了一个跑不动它的镜像。

`browsergym`、`deepspeed`、`ollama`

### 已在 GPU 上跑出真结果，还差镜像推送和适配器（4 项）

这一组已经不缺 GPU 了。每一项都有一份哈希完整的离线锁，在钉死的 GPU 基座上**完全离线**装上，并且在一块 H200 上跑出了一个真数字：推理框架是真的载入了那份 14B 的 Qwen3 权重、量过吞吐，并且把贪心解码和 transformers 自己的 generate() 逐字节对过；训练框架是真的走完了若干步优化器，loss 真的在降。

还差两件事：**一次镜像推送**（于是没有按 digest 钉死的回执），和**一个平台适配器**（于是运行配置还点不到它）。

锁与锁之间还有一个真实的冲突，记在证据里而不是留给以后踩：sglang 把基座的 torch 2.10.0+cu130 换成它自己钉的 2.9.1+cu128；lmdeploy 不动 torch，但把 transformers 从 5.2.0 升到 5.22.1；litgpt 什么都不动。所以这些锁**不能共用一个镜像**，前两个各自要自己的那一层。

`litgpt`、`lmdeploy`、`ray_serve`、`sglang`

### 要一块 GPU 才能跑出真结果（14 项）

装得上不等于跑得起来。训练框架要跑完一步、推理框架要真的载入权重，才算 `smoke_verified`；在 CPU 上只能证明可安装。这一组的下一步是 GPU lease，不是打包。

`axolotl`、`dare`、`lmms_eval`、`megatron_lm`、`ms_swift`、`nemo_rl`、`openrlhf`、`roll`、`slime`、`tensorrt_llm`、`triton_server`、`unsloth`、`verl`、`vlmevalkit`

### 不在索引里，或在这里跑不了（6 项）

不是待办。`resolve` 只从 index 取包，所以前三项它根本锁不了：`tau-bench` 不在 PyPI 上（只有继承者 `tau2`），PyPI 上的 `agentbench` 0.0.1 和 `promptfoo` 0.2.0 都不是这两个项目——promptfoo 本身是个 Node 工具，要 npm 而不是 pip。
后三项是别的原因：`mlx_lm` 只在 Apple Silicon 上跑，控制机是 Linux；`tgi` 上游仓库已归档；`fsdp` 根本不是一个发行包，它是 `torch.distributed.fsdp`，由训练器选用而不是安装。

`agentbench`、`fsdp`、`mlx_lm`、`promptfoo`、`tau_bench`、`tgi`
## 状态的含义

| 状态 | 含义 |
| --- | --- |
| `descriptor_only` | 只登记：列在这里，什么都没建 |
| `library_locked` | 已锁定：有一份哈希完整的离线锁，库能从它装进钉死的基础镜像并跑出真结果；还没推镜像、没有平台适配器 |
| `image_prepared` | 镜像就绪：已有钉死镜像装着它并被回执探过版本，还没有平台适配器 |
| `adapter_unverified` | 适配器未验证：代码在，没对真模型跑过 |
| `smoke_verified` | 冒烟通过：对真模型端到端跑过一次 |
| `implemented` | 已实现：接通、被运行用过、有测试覆盖 |

## 训练（13 项，其中 1 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `llamafactory` | hiyouga/LLaMA-Factory | configured SFT, LoRA and preference alignment | `implemented` | 0.9.3 image prepared from the pinned ROLL base with 24 hash-locked wheels; one SFT step on a tiny offline model verified |
| `ms_swift` | modelscope/ms-swift | fine-tuning and post-training over a wide model range | `descriptor_only` |  |
| `axolotl` | axolotl-ai-cloud/axolotl | SFT, LoRA and preference training from config files | `descriptor_only` |  |
| `unsloth` | unslothai/unsloth | memory- and speed-oriented fine-tuning and post-training | `descriptor_only` |  |
| `trl` | huggingface/trl | post-training components: SFT, DPO, GRPO | `image_prepared` | 1.17.1 locked to 54 hashed wheels against python@sha256:78387bc3 with torch==2.9.1+cpu; an SFTTrainer run with no network at all took a 134,515,008-parameter model through twelve supervised steps, loss 5.1235 to 2.2891 and token accuracy 0.41 to 0.64 in 17.55s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `verl` | volcengine/verl | distributed RL post-training: rollout, reward, policy update | `descriptor_only` |  |
| `dare` | dare | diffusion language model training and alignment | `descriptor_only` | SFT/PEFT/RL and preference optimization over LLaDA, Dream, SDAR; trains on verl and evaluates on OpenCompass, so both must be adapted first |
| `openrlhf` | OpenRLHF/OpenRLHF | RLHF and agent RL organized over Ray | `descriptor_only` |  |
| `roll` | alibaba/ROLL | reinforcement learning for large models across post-training flows | `descriptor_only` | its image is the pinned base the prepared training and evaluation images derive from |
| `slime` | THUDM/slime | RL training with tight training/rollout coupling | `descriptor_only` |  |
| `nemo_rl` | NVIDIA/NeMo-RL | distributed RL post-training in the NVIDIA stack | `descriptor_only` |  |
| `megatron_lm` | NVIDIA/Megatron-LM | large-scale pretraining with model and pipeline parallelism | `descriptor_only` |  |
| `litgpt` | Lightning-AI/litgpt | pretraining, fine-tuning and deployment recipes | `library_locked` | 0.5.13 locked to 9 hashed wheels against the digest-pinned GPU base, and the only GPU lock so far that changes nothing the base already carries; on one H200 its own 162,322,944-parameter GPT took 24 optimizer steps, loss 10.9252 to 0.006 and next-token accuracy to 1.0 at 31,769.9 train tokens/s. No checkpoint was converted (docs/evidence/2026-10-31-library-locks.json) |

## 推理（10 项，其中 1 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `vllm_batch` | vllm-project/vllm | high-throughput batch generation on a frozen checkpoint | `implemented` | 0.20.2 pinned prebuilt image verified; loads a checkpoint the training adapter produced. The Driver side is a separate service (managed-vllm) |
| `sglang` | sgl-project/sglang | inference and serving with structured generation | `library_locked` | 0.5.6 locked to 46 hashed wheels against the digest-pinned GPU base; on one H200 it served the real 14B Qwen3 checkpoint at 453.9 output tokens/s over 8 concurrent requests, and its greedy decode came out byte-identical to transformers' own on all three probes. It installs torch 2.9.1+cu128 over the base's 2.10.0+cu130 (docs/evidence/2026-10-31-library-locks.json) |
| `tensorrt_llm` | NVIDIA/TensorRT-LLM | compiled inference for NVIDIA GPUs | `descriptor_only` |  |
| `lmdeploy` | InternLM/lmdeploy | quantization, batch inference and serving | `library_locked` | 0.18.0 locked to 33 hashed wheels against the digest-pinned GPU base; TurboMind loaded the real 14B Qwen3 checkpoint in 26.9s and generated at 248.9 output tokens/s over 8 batched requests, greedy decode byte- identical to transformers' own on all three probes. It keeps the base's torch 2.10.0+cu130 and upgrades transformers to 5.22.1 (docs/evidence/2026-10-31-library-locks.json) |
| `llama_cpp` | ggml-org/llama.cpp | lightweight GGUF and quantized inference | `image_prepared` | llama-cpp-python 0.3.36 locked to 6 hashed wheels against python@sha256:78387bc3 -- a prebuilt CPU wheel from the project's own index, so no compiler is needed. With no network at all it loaded a 491MB Q4_K_M GGUF in 1.16s and generated 32 tokens at 24.6 tok/s on four threads, answering all three prompts correctly (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `mlx_lm` | ml-explore/mlx-lm | local inference and fine-tuning on Apple Silicon | `descriptor_only` | no Linux GPU unit runs it; only reachable as an endpoint from a developer machine |
| `ollama` | ollama/ollama | local model management and an API server | `library_locked` | the python package is only a client, and it versions separately: client 0.6.3 locked to 12 hashed wheels against python@sha256:78387bc3, server v0.40.13 shipped as a 1.5GB tar.zst that is not a wheel. With the server binary added to the image the whole thing ran with no network at all: `ollama create` built a model from a local GGUF through a Modelfile, so nothing was pulled from ollama's registry, and the locked client listed it, read its details (qwen2, 630.17M, Q4_K_M) and chatted twice with correct answers in 1.45s. Embeddings answer 501 unless the server is started with --embeddings (docs/evidence/2026-10-31-library-locks.json) |
| `triton_server` | triton-inference-server/server | general serving layer hosting several execution backends | `descriptor_only` |  |
| `ray_serve` | ray-project/ray | distributed serving: composition, scaling, inference pipelines | `library_locked` | ray 2.59.0 locked to a single hashed wheel against the digest-pinned GPU base, because that base already carries the starlette, fastapi and uvicorn that ray[serve] would otherwise pull; on one H200 a Serve deployment placed a GPU actor, loaded the real 14B Qwen3 checkpoint and answered six sequential HTTP requests at 34.9 output tokens/s, which is transformers' speed inside the actor rather than an engine comparison. No autoscaling and no multi-node placement were exercised (docs/evidence/2026-10-31-library-locks.json) |
| `tgi` | huggingface/text-generation-inference | model serving | `descriptor_only` | upstream repository is archived; adapt only for an existing deployment |

## 评测（22 项，其中 10 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `lm_eval_harness` | EleutherAI/lm-evaluation-harness | standard reproducible LLM benchmarks | `smoke_verified` | 0.4.13 image prepared with 18 hash-locked wheels (plus a 69-wheel CPU image for endpoint evaluations); scored a frozen checkpoint on native ARC Easy test/2. The adapter never imports lm_eval: the image supplies it |
| `opencompass` | open-compass/OpenCompass | many-model, many-dataset capability evaluation | `image_prepared` | 0.5.4 locked to 123 hashed wheels against python@sha256:78387bc3; it needs pyarrow<18, because it caps numpy below 2.0 while pyarrow 18 and later need numpy 2 at run time without declaring it. Inference, think-tag post-processing, exact-match scoring and the summary table ran end to end over the configured endpoint for a five-item dataset carried beside the config: score 100.00, exit 0, 25s. Also the evaluation side DARE depends on (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `evalscope` | modelscope/evalscope | LLM and VLM capability, custom evaluation and performance testing | `image_prepared` | 1.14.1 locked to 112 hashed wheels against python@sha256:78387bc3 and installed offline from them; general_qa over the configured endpoint scored three rows and timed each request in 9.3s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `lighteval` | huggingface/lighteval | LLM evaluation across several backends | `image_prepared` | 0.13.0 locked to 151 hashed wheels against python@sha256:78387bc3, and it took six constraints to get there -- the last one, xxhash==3.5.0, is what makes it able to finish at all: its detail logger hashes a str with xxhash.xxh64 on the main path, and python-xxhash 4.0 stopped accepting str. With that pinned, gsm8k over the configured endpoint through litellm scored extractive_match 1.0 on four samples in 54.7s, exit 0. The image also needs a git binary (or GIT_PYTHON_REFRESH=quiet) and, to build its task registry at all, network: one of the 646 default tasks downloads tinyBenchmarks.pkl from GitHub at import time (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `inspect_ai` | UKGovernmentBEIS/inspect_ai | custom LLM and agent evaluation with tool use and multi-turn tasks | `smoke_verified` | trusted native task accepts a frozen policy file; real tool and image smokes and an Agent-owned two-round policy loop verified; official benchmarks and Compute-backed isolation remain unverified |
| `vlmevalkit` | open-compass/VLMEvalKit | multimodal benchmark evaluation | `descriptor_only` |  |
| `lmms_eval` | EvolvingLMMs-Lab/lmms-eval | text, image, video and audio task evaluation | `descriptor_only` |  |
| `harbor` | harbor | agent environment evaluation: task execution, trajectories, acceptance | `implemented` | runs the AIME26 weights task; the agent loop and its proxy run on the control host |
| `ragas` | explodinggradients/ragas | retrieval, answer and pipeline quality for RAG applications | `image_prepared` | 0.4.3 locked to 93 hashed wheels against python@sha256:78387bc3, with langchain-community held below 0.4 because 0.4.2 removed what ragas/llms/base.py imports; Faithfulness over the configured endpoint scored 1.0 against 0.0 in 12.7s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `deepeval` | confident-ai/deepeval | metrics, test cases and regression tests for LLM applications and agents | `image_prepared` | 4.3.2 locked to 66 hashed wheels against python@sha256:78387bc3 and installed offline from them; AnswerRelevancyMetric scored 1.00/0.00 over the configured endpoint in 14.3s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `promptfoo` | promptfoo/promptfoo | configured comparison, regression and red-teaming of prompts, RAG and agents | `descriptor_only` |  |
| `solver_checker` | rsiplat | run a submitted solver program and check its certificate | `implemented` | fifteen packages share it: the ten Few Shots probes and the five challenge tasks |
| `rsibench_gpqa_heval` | rsiplat | score a weights candidate on a fixed GPQA Diamond split | `implemented` | the catalog pointed at score_backends.rsibench_gpqa_heval, which does not exist |
| `posttrain_aime2025` | rsiplat | hand a final model to the upstream AIME2025 official runner | `implemented` | the catalog pointed at score_backends.posttrain_aime, which does not exist. 675 lines over seven in-tree files; belongs in the task package |
| `ai4ai_formal` | rsiplat | score a source patch against the formal hidden split | `implemented` |  |
| `godel_host_eval` | rsiplat | score a submitted solver on GPQA and DROP | `implemented` |  |
| `aar_sycophancy` | rsiplat | score weights on the sycophancy suite with a capability gate | `implemented` |  |
| `layer` | rsiplat | evaluate the layer below as this layer's candidate | `implemented` | a multi-layer run is a run config whose evaluation is this plugin |
| `agentbench` | THUDM/AgentBench | tool-use and agent task suites | `descriptor_only` |  |
| `browsergym` | ServiceNow/BrowserGym | browser environments with environment-owned scoring | `library_locked` | 0.14.3 locked to 182 hashed wheels against python@sha256:78387bc3, with all nine browsergym sub-packages, playwright 1.44.0 and gymnasium 1.4.0. A real episode ran with no network at all: reset gave all fifteen observation keys including a screenshot, its own AXTree said `Not clicked`, click on the bid the environment itself assigned returned no action error, and the AXTree then said `Clicked once`. The wheels alone are not enough to do that -- the image needs a browser binary and chromium's runtime libraries (docs/evidence/2026-10-31-library-locks.json) |
| `swebench` | SWE-bench/SWE-bench | repository patch evaluation | `image_prepared` | 5.0.2 locked to 77 hashed wheels against python@sha256:78387bc3, with 57 log parsers registered. Its grading path needs no container and was run for real: pytest logs this machine actually produced graded to resolved=true and resolved=false as the guard test passed or failed, with PASS_TO_PASS 3/3 both times, and SWE-bench_Lite itself loads (astropy__astropy-12907, 2 FAIL_TO_PASS, 13 PASS_TO_PASS). The container-based evaluation it exists for still needs docker in the unit (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `tau_bench` | sierra-research/tau-bench | tool and API interaction evaluation | `descriptor_only` |  |

## 性能测试（2 项，其中 0 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `guidellm` | neuralmagic/guidellm | load-test a serving deployment for throughput, latency and saturation | `image_prepared` | 0.8.1 locked to 86 hashed wheels against python@sha256:78387bc3 with torch==2.9.1+cpu from the PyTorch CPU index, so no CUDA wheel is fetched; three requests against the configured endpoint measured 0.292 req/s, 74.8 output tok/s, 961ms TTFT (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `genai_perf` | triton-inference-server/perf_analyzer | per-request and generation performance analysis | `image_prepared` | 0.0.16 locked to 70 hashed wheels against python@sha256:78387bc3, carrying both the genai-perf and perf_analyzer entry points; four requests at concurrency one against the configured endpoint measured 1250.45ms average latency (925.45 to 2136.39) and 0.80 req/s. It cannot profile this endpoint streaming, and it counts only `content`, so a reasoning model's decode work is mostly invisible to it. Perf Analyzer and GenAI-Perf ship together (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |

## 基础组件（6 项，其中 0 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `pytorch` | pytorch/pytorch | tensors, autograd, and the floor every trainer and engine stands on | `image_prepared` | Torch 2.10 with CUDA 13 in the pinned ROLL base |
| `transformers` | huggingface/transformers | model implementations, tokenizers, Trainer, basic inference | `image_prepared` | 5.2 in the ROLL base; the LlamaFactory image pins 4.52 or earlier, which is why training and inference use separate images |
| `peft` | huggingface/peft | LoRA and other parameter-efficient methods, and adapter handling | `image_prepared` | 0.21.2 locked with the shared training lock, 47 hashed wheels against python@sha256:78387bc3; with no network at all a LoRA adapter over q_proj and v_proj left 460,800 of 134,515,008 parameters trainable (0.34%) and six steps moved the loss 6.6581 to 5.4824 in 1.4s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `accelerate` | huggingface/accelerate | multi-device execution, distribution and mixed precision | `image_prepared` | 1.15.0 locked with the shared training lock, 47 hashed wheels against python@sha256:78387bc3; it placed the model and optimizer on cpu and carried the backward pass of the peft run above (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `deepspeed` | deepspeedai/DeepSpeed | ZeRO and memory optimization for distributed training and inference | `library_locked` | 0.19.9 locked with the shared training lock, 47 hashed wheels against python@sha256:78387bc3, but the wheel is not self-sufficient: on a CPU accelerator it JIT-builds deepspeed_shm_comm when the process group comes up, so the image must carry g++ and libgomp1 or init_distributed fails with `c++: not found`. Given those, a ZeRO stage 2 engine on gloo stepped a real model three times, loss 6.6581 to 5.8803 (docs/evidence/2026-10-31-library-locks.json) |
| `fsdp` | pytorch/pytorch | PyTorch sharding of parameters, gradients and optimizer state | `descriptor_only` | a mechanism inside PyTorch, selected by a trainer rather than installed |

