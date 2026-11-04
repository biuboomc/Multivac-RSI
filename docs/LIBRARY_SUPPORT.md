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

### 还差一个自带非 pip 组件的基座（2 项）

这一组原来有四项，2026-10-31 走掉了三项——怎么走的见下面[自带非 pip 组件的镜像怎么做](#自带非-pip-组件的镜像怎么做)。
剩下的 `triton_server` 缺的东西最明确：PyPI 上的 `tritonserver` 2.73.0 只是那个
「in-process Python API」的绑定，`import tritonserver` 直接
`ImportError: libtritonserver.so: cannot open shared object file`。真正的服务端是 NVIDIA 容器里的
一个 C++ 库，任何 Python index 上都没有，所以 `resolve` 再怎么锁也锁不出来——它要的是一个本来就带着
Triton 的基座。它和走掉的那三项还差一层：那三项都已经跑出过真结果，它连 import 都过不去，
所以它要的不只是一个基座，是先有基座、再拿它去跑出第一个真结果。

2026-11-01 `promptfoo` 挪了进来，它卡的地方和 `triton_server` 正好相反，也是这一组里唯一一项
**基座已经不缺了**的：它是个 Node 工具，要 Node >= 22.22.0（这个基座的发行版只打到 20.19.2，
而 0.120.0 是最后一个还收 Node 20 的版本），还要个 C++ 工具链给 better-sqlite3——这些加进去之后，
它用 npm 自己的锁完全离线装上（`npm ci --offline`，620 个包，10 秒），并对配置的端点跑出了真结果：
两个用例、promptfoo 自己的 `contains` 断言、2 通过 0 失败 0 错误。
它到不了 `image_prepared` 不是因为镜像，而是因为**回执认不出它**：`FrameworkImageSpec` 和
`ExistingFrameworkImageSpec` 都按 pip 发行包的版本来标识一个库，`prepare` 用
`importlib.metadata` 把那个版本从镜像里读回来核对，而一个 npm 工具没有这样的版本可读。
所以这一项剩下的是平台的活，不是打包的活：要让框架镜像能描述一个非 pip 的库。

`promptfoo`、`triton_server`

### 已在 GPU 上跑出真结果，还差镜像推送和适配器（5 项）

这一组已经不缺 GPU 了。每一项都有一份哈希完整的离线锁，在钉死的 GPU 基座上**完全离线**装上，并且在一块 H200 上跑出了一个真数字：推理框架是真的载入了那份 14B 的 Qwen3 权重、量过吞吐，并且把贪心解码和 transformers 自己的 generate() 逐字节对过；训练框架是真的走完了若干步优化器，loss 真的在降。

还差两件事：**一次镜像推送**（于是没有按 digest 钉死的回执），和**一个平台适配器**（于是运行配置还点不到它）。

锁与锁之间的冲突记在证据里，而不是留给以后踩。改动基座的只有三项：sglang 把 torch 2.10.0+cu130 换成它自己钉的 2.9.1+cu128；lmdeploy 不动 torch，但把 transformers 从 5.2.0 升到 5.22.1；unsloth 不动 torch 和 transformers，但把 peft 从 0.12.0 升到 0.21.2。其余几项（litgpt、ray_serve、megatron-core、openrlhf）装完之后基座里的版本一个都没变。所以**前三项不能共用一个镜像**，各自要自己的那一层；剩下的可以叠在同一个基座上。

还有一条是关于「装上了」和「跑起来了」不是一回事：unsloth 装得上、也真的训了，但它赖以存在的融合算子和改写过的 autograd 在这个基座上**没有生效**（triton_kernels 和 xformers 版本不对），所以那一次训练实际上等于 peft LoRA，不能拿来给 unsloth 记一个速度。每一项还差什么，逐条写在证据记录的 `not_yet` 里。

`dare`、`lmms_eval`、`ray_serve`、`roll`、`vlmevalkit`

### 适配器已经写好，还差一次真跑（2 项）

这一组是 2026-11-02 新开的，开它的原因本身值得记一笔：`image_prepared` 在
`SETTLED` 里，而比它高一级的 `adapter_unverified` 不在，所以一个库从「镜像好了」
往前走到「适配器写好了」，在这份文档里反而是从「不等什么」掉回「还在等」。
名次是往前的，分组是往后的——这不是记错了，是两处对「算做完了」的定义本来就不一样。

`deepeval` 缺的就是一次真跑，而且缺口很具体。它评的不是权重：DeepEval 的指标评的是答案，
所以候选物是那份冻住的用例文件，结果依赖的「真模型」是判分端点。适配器已经按
`CommandEvaluationAdapter` 的约定写好了，在 `default_evaluation_registry` 里同时注册成
`evaluation` 和 `evaluation_backend`，配置能点到它；契约也测过了——配置层的各种拒绝、
候选物与冻结提交的一致性检查、worker 自己的依赖版本检查，以及用一个桩跑通的一次完整评分
（桩是按答案给分的，不是返回常数，所以 worker 把用例和答案配错了会直接表现成分数不对）。

差的那一步是：那 66 个 wheel 是 cp312 的，而这台控制机只有 Python 3.10，
所以**控制机上没有任何地方能装下这个库**。而 `CommandEvaluationAdapter.score` 是在
本地起一个子进程，这意味着判分那一跑必须发生在带着这个库的那个镜像里，
也就是要一次 lease——不是再写点代码就能补上的。

那一跑要的两个输入在哪，这里记一下，省得下一个人再去翻一遍文件系统：
committed 的那份回执（[`evidence/2026-10-31-framework-images-pushed.json`](evidence/2026-10-31-framework-images-pushed.json)）
里的 registry 是洗过的，真正按 digest 钉死的镜像引用和镜像里那个解释器的路径
（`evaluator_runtime.python` 要的就是它）在部署自己盘上那份**未洗的**回执里：
`{site:rsi_root}/source/runtime/framework_images/20261031/deepeval_432.json`。
判分用的那把 key 则在站点档案的 `credential_files` 里，
适配器只收环境变量名、不收 key 本身。

2026-11-04 `trl` 挪了进来。它缺的那一跑最后是跑成了，但在跑成之前这件事量了三次，
前两次的结论都比第三次大，记在这里是因为中间那两步各自都像是答案。

**第一次。** 2026-10-31 推上去的那个 trl 镜像是从 python:3.12-slim 派生的，那个基座里
openssh 一个包都没有（`dpkg -l | grep -c openssh` 是 0，没有 `/etc/ssh`，没有 sshd 用户），
而 GPU 基座有 openssh 自己的包。rjob 后端要 ssh 进 replica 才能做受限传输，而这次 lease 被拒在
`cannot resolve physical worker interpreter`（job `adpsmoke-trl-20261104-124130-...`：
provisioning 62 秒、worker 报了 `RSI_RJOB_WORKER_OK`，然后被拒）。这读起来就是缺 openssh。

**第二次。** 同一个 CPU 池，换成一个从 GPU 基座派生的、**有** openssh 的 trl 镜像，被拒在
同一段解析的前一步（`cannot resolve trusted worker interpreter`）。两次都是那条 ssh exec
什么都没返回，所以 openssh 的差别是真的差别，但不是原因。

**第三次，这次是原因。** rjob 后端里 `namespace`（往哪个 namespace 提 job）和
`ssh_namespace`（按哪个 namespace 去寻址 pod）是两个独立的选项，而这个站点档案的
`rjob_ssh_namespace` 不是 CPU 池那个 namespace。提到 CPU namespace、却按站点 namespace
去找 pod，那条 ssh 当然连不上——前面两个报错只是最先需要用到这条 ssh 的两个连续步骤。
换到 GPU 池（它的 namespace 就是站点档案里那个）之后，同一个镜像、同一个适配器，lease、
受限传输、exec、释放全部走通了。所以**这不是镜像的性质，是调用方把两个 namespace 配错了**。

仍然成立、而且和上面三步无关的一件事：在这之前没有任何一个 `prepare` 建出来的镜像被 lease 过。
2026-11-02 跑成的那三次适配器 smoke 用的都是 GPU 基座加一个挂进来的离线 venv。所以一条
`image_prepared` 的意思是「有一个按 digest 钉死的镜像带着这个库」，它不等于「一次运行能
lease 到它」；这一次之后，对 GPU 基座派生的镜像来说，后者也量过了。

换到 GPU 基座上重建还差一步，而且也是量出来的：trl 的依赖里 pyarrow 26.0.1 在 import 时要
numpy >= 2.0，这个基座带的是 1.26.4，pip 的 resolver 看不出来，因为 pyarrow 的 metadata
只写 `numpy>=1.16.6`，2.0 这个下限是它 import 时才查的。把 numpy 一起锁进去就建得出来了，
代价是这一层把基座的 numpy 动掉，而基座里 vllm 和 transformer engine 的扩展是按 1.26 编的。

适配器本身已经写好、注册好、测过了（`tests/test_trl_training.py`，24 个用例，真 CPU lease、
库打桩），缺的就是这一跑。

`deepeval`、`trl`

### 不在索引里，或在这里跑不了（7 项）

不是待办。`resolve` 只从 index 取包，所以 PyPI 上的 `agentbench` 0.0.1 不是那个项目这件事，
它自己解决不了。

但「不在 index 上」本身已经不再是一条够用的理由了。tau-bench 同样不在 PyPI 上（在的是继承者
`tau2`），而它现在是 `image_prepared`：从 GitHub 上钉死的那个 commit 克隆、在钉死的基座里用
pip 自己的 build isolation 建出 wheel、和依赖一起哈希进同一个 wheelhouse，然后照常离线装、
推镜像、探版本。做法见下面[从 GitHub 取一个库](#从-github-取一个库)。所以这一组里凡是
「PyPI 上没有」的项，缺的都不是办法，而是有人去走一遍。
（promptfoo 原来也在这一组，理由是它是个 Node 工具、要 npm 而不是 pip，PyPI 上那个 0.2.0 不是它。这条仍然对，但 2026-11-01 它用 npm 自己的锁锁上了、离线装上了、也跑出了真结果，所以它挪到了上面那一组。）
另外两项是别的原因，而且其中一条原来的理由是错的：`tgi` 的上游仓库确实归档了，但 Hugging Face
还在发布它的容器，而且这台机器拉得到（3.3.4 的 amd64 manifest 能解出 digest），所以**归档本身
不是它适配不了的原因**——`ExistingFrameworkImageSpec` 本来就能收一个别人建好的、按 digest 钉死的
镜像。它缺的是一次真的服务结果：TGI 是为 GPU 上的服务写的，这轮没有 GPU 份额，CPU 路径在这里
没验过。`fsdp` 则根本不是一个发行包，它是 `torch.distributed.fsdp`，由训练器选用而不是安装——
在已就绪的训练镜像里核过：torch 2.9.1+cpu 有 FullyShardedDataParallel，而
`importlib.metadata.version("fsdp")` 抛 PackageNotFoundError。所以它没有锁、没有镜像、
也没有适配器可做，`descriptor_only` 就是它的终态，不是待办。

（mlx_lm 原来也在这一组，理由是它只在 Apple Silicon 上跑、而控制机是 Linux。这条已经不成立了：
mlx 0.32.4 发布了 manylinux 轮子，还有一个只在 Linux 和 Windows 上的 mlx-cpu 构建，
所以它挪到了镜像已就绪的那一批，并且真的在这台 Linux 机器的 CPU 上生成了。）

**2026-11-01 更正：这一组在 2026-11-01 早些时候多出来的六项，是按错的问题判的。**
当时问的是「能不能从 index 装」，该问的是「能不能完全离线装上、而且每个产物都带哈希」。
GitHub 就是一条路，控制机上有 mihomo 中继，所以「PyPI 上那个名字是别人的项目」和「job 没有网」
两条都不是阻塞原因——**前者只说明不该走 index，后者只说明该在控制机上取、让 job 离线读**。

真正不能让的是哈希钉死：`git+https://...` 这种 pip 规格没有哈希，所以不用它。改成
**在钉死的那个 commit 上建 wheel**：克隆到确定的 commit，在钉死的基座镜像里（它自带
pip 26.0.1、setuptools 80.10.2，所以不会出现控制机 setuptools 59.6.0 那个 `UNKNOWN-0.0.0`
假 wheel）用同一个解释器建出 wheel，核对它 METADATA 里真实的名字和版本，再把它和从 index 解出来的
依赖一起哈希进同一个 wheelhouse。于是 job 里仍然是
`pip install --no-index --find-links wheels -r requirements.lock`，一个哈希不缺。
**这时 commit 才是版本号**，发行版版本字符串已经不足以说明跑的是什么，所以证据里记的是 commit。

还留在这一组的，是这条路也没能救的：

`axolotl` 是第七项，原因又不一样：它**装得上，但上游钉死的那套依赖自己跑不起来**。0.21.1 的
metadata 同时硬钉 `peft==0.21.2` 和 `transformers==5.20.1`，而 peft 0.21.2 的
`peft/utils/constants.py` 要 `from transformers import BloomPreTrainedModel`——transformers
5.20.1 已经不再暴露这个名字。于是 `axolotl train` 在读配置之前就 ImportError 死掉。
两个 pin 都是 `==`，放宽任何一个都违反它自己的 metadata，所以这不是解析选错了版本，是上游的问题；
没试过的路是换一个更早的 axolotl 版本。

`tensorrt_llm` 是最后一项，它走得比前面几项都远，最后停在两件和它自己无关的事情上。

先说成功的部分：1.2.1 要 `https://pypi.nvidia.com` 加 PyPI **两个 index** 才解得出来（`colored`
只在 PyPI 上），60 个 wheel、约 10 GB，在钉死的基座上**完全离线装上了**（90 秒），
`import tensorrt_llm` 过了，它看得见 H200，链接的是 TensorRT 10.14.1.48。

第一件卡住的事是**它把基座自己的扩展弄坏了**：它用自己钉的 torch 2.9.1+cu128 换掉基座的
2.10.0+cu130，于是基座里按 2.10/cu130 编出来的 `vllm/_C.abi3.so` 和
`transformer_engine_torch...so` 全部 `undefined symbol: c10_cuda_check_implementation`。
这是「什么能和什么共用一个镜像」这个问题最锋利的一个例子：它只能独占一层。

第二件是 engine 根本没建起来。TensorRT-LLM 的 executor worker 会把自己绑到 **CPU 0**，而
rjob 容器的 cpuset 只给了 `[14, 15]`，于是
`OSError: [Errno 22] Invalid argument` → `ValueError: CPU number 0 is not eligible; choose
between [14, 15]` → `RuntimeError: Executor worker returned error`。
（在此之前还踩了两脚：容器里 OpenMPI 默认走 UCX，`ucp_ep_create failed: Address not valid`，
要把 MPI 限到 `OMPI_MCA_pml=ob1`/`self,vader`；而且它用 `mpi4py.futures` 起 worker，
那个机制按**路径**重新 import `__main__`，所以用 stdin heredoc 跑会死在
`FileNotFoundError: /workspace/<stdin>`，脚本必须是磁盘上的真文件。）

所以它缺的不是一块卡——卡已经给过了。它要的是一个让它能绑 CPU 0 的容器，
以及一个不和基座抢 torch 的镜像层。

`agentbench`、`axolotl`、`fsdp`、`nemo_rl`、`slime`、`tensorrt_llm`、`tgi`

## 状态的含义

| 状态 | 含义 |
| --- | --- |
| `descriptor_only` | 只登记：列在这里，什么都没建 |
| `library_locked` | 已锁定：有一份哈希完整的离线锁，库能从它装进钉死的基础镜像并跑出真结果；还没推镜像、没有平台适配器 |
| `image_prepared` | 镜像就绪：已有钉死镜像装着它并被回执探过版本，还没有平台适配器 |
| `adapter_unverified` | 适配器未验证：代码在，没对真模型跑过 |
| `smoke_verified` | 冒烟通过：对真模型端到端跑过一次 |
| `implemented` | 已实现：接通、被运行用过、有测试覆盖 |

## 自带非 pip 组件的镜像怎么做

`FrameworkImageSpec` 只装 pip 发行包，所以当一个库要的东西 pip 根本给不了时，`prepare` 写不出
描述符。这不是平台缺能力：`base_image` 本来就可以指任何镜像，而
`ExistingFrameworkImageSpec`（`kind: "prebuilt"`）可以直接收一个已经建好的镜像，只按 digest 探它
装了什么，不建也不推。2026-10-31 有三个库是这么过去的：各自建好镜像、按 digest 推到操作者自己的
仓库、用 `prebuilt` 核对，然后**在那个 digest 里把这个库的真活再跑一遍**——所以它们的证据比只被
探过版本的那十二个更硬，但它们和那十二个一样还没有适配器。

- `deepspeed`：在 CPU 加速器上建进程组时会即时编译 `deepspeed_shm_comm`，镜像里必须有 `g++` 和
  `libgomp1`，否则 `init_distributed` 直接 `c++: not found`。补上 g++ 14.2.0 和 libgomp1 之后，
  ZeRO stage 2 在 gloo 上把一个真模型推了三步，loss 6.6581 → 5.8803。
  注意共用的那个训练镜像也装着 deepspeed 0.19.9、探测也确认了这个版本——但那个镜像里没有 g++，
  拿它去记一个「镜像就绪」等于记了一个跑不动它的镜像，所以 `deepspeed` 的记录指的是这个镜像。
- `browsergym`：pip 装进来的是浏览器驱动，不是浏览器。要用发行版的 chromium 包补齐运行时库，而且
  **装完不能 purge**——purge 会把 `libgobject-2.0.so.0` 一起带走，playwright 自带的 chrome 随后以
  127 退出。浏览器本体用 `playwright install chromium` 装；playwright 1.44.0 自己的
  `install --with-deps` 在这个基座上直接失败，它写的是 Debian 12 的包名，而基座是 Debian 13
  （`ttf-unifont` 根本没有候选）。补齐之后一次真的 episode 在那个 digest 里跑完：reset 给了全部
  十五个观测键（含截图），AXTree 先说 `Not clicked`，点环境自己分配的那个 bid 没有 action error，
  AXTree 再说 `Clicked once`。读观测要用 `browsergym.utils.obs.flatten_axtree_to_str`，因为
  `axtree_object` 是原始的 CDP 树。
- `ollama`：pip 包只是客户端，而且和服务端的版本号完全不同——客户端 0.6.3，服务端 v0.40.13，
  后者是 1.5 GB 的 `tar.zst`，不是 wheel，放在镜像的 `/opt/ollama` 下。补上之后整条路在那个 digest
  里跑通且完全不出网：`ollama create` 从本地 GGUF 经 Modelfile 建出模型（所以没从 ollama 的
  registry 拉任何东西），锁住的客户端列出它、读到它的细节（qwen2、630.17M、Q4_K_M）、两次对话都答对。
  嵌入要服务端带 `--embeddings` 才有，否则答 501。

三个 digest、各自探到的发行包版本、各自的 `prebuilt` 回执、以及在那个 digest 里跑出来的真结果，
逐条记在
[`evidence/2026-10-31-framework-images-pushed.json`](evidence/2026-10-31-framework-images-pushed.json)；
描述符在 `examples/framework_images/pjlab_{deepspeed,browsergym,ollama}_existing.json`。

## 从 GitHub 取一个库

`resolve` 只从 Python index 取包，所以一个只在 GitHub 上的库看起来锁不了。它锁得了，只是不能用
`git+https://...` 那种 pip 规格——那种规格没有哈希，而「哈希完整的离线锁」是这套东西的全部卖点。
换成这样：

1. 克隆到一个**钉死的 commit**，不是分支。版本号不足以标识它——tau-bench 的 `setup.py` 写的是
   0.1.0，而 0.1.0 这个字符串在它的历史里对应过很多棵树，所以证据里记的是 commit。
2. 在**钉死的基座镜像里**用 `pip wheel . --no-deps` 建 wheel，让 pip 自己拉 build 依赖
   （build isolation）。不要在控制机上建：那里的 setuptools 是 59.6.0，它不报错，但会安静地吐出一个
   叫 `UNKNOWN-0.0.0` 的 wheel。建完**把 wheel 的 METADATA 读回来核对名字和版本**，不要只看文件名。
3. 把这个 wheel 和从 index 解出来的依赖放进同一个 wheelhouse，用 `framework_images lock` 全部哈希。
   于是镜像里仍然是 `pip install --no-index --require-hashes`，一个哈希不缺。
4. 剩下的和任何 pip 库一样：`prepare` 建+推+探，然后在那个 digest 里跑出一个真结果。

`tau_bench` 是按这条路走完的第一个（commit 59a200c6，98 个哈希 wheel）。路上有一件事值得记：
它的依赖里**少一个它自己没声明的包**——litellm 的 completion 路径无条件 import
`litellm.responses.mcp`，所以不额外装 `mcp` 的话，每一次调用都会 `ModuleNotFoundError`。
这和 lighteval 少 `xxhash` 是同一类坑：上游把一个可选依赖用在了主路径上。

## 训练（13 项，其中 3 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `llamafactory` | hiyouga/LLaMA-Factory | configured SFT, LoRA and preference alignment | `implemented` | 0.9.3 image prepared from the pinned ROLL base with 24 hash-locked wheels; one SFT step on a tiny offline model verified |
| `ms_swift` | modelscope/ms-swift | fine-tuning and post-training over a wide model range | `smoke_verified` | 4.6.0 locked to 16 hashed wheels against the digest-pinned GPU base; on one H200 its own swift sft CLI took the real 14B Qwen3 checkpoint through 6 steps fully offline, exit 0 in 103s, and the checkpoint read back as a rank-8 LoRA of 10,485,760 saved parameters. The loss over those six steps is noise, not learning. 4.6.0 has no swift.llm and no train_type: the tuner selector is tuner_type (docs/evidence/2026-10-31-library-locks.json). A platform training adapter now exists, registered in default_training_registry beside llamafactory and built to the same contract, because ms-swift takes the same kind of input: swift sft <config.json> is a real entry point -- swift.cli.main reads a first positional argument ending in .json and expands every key into --key value before dispatching -- so the recipe is one JSON document the adapter writes and binds rather than an argument vector assembled per request. It binds model, dataset, output_dir and add_version. Three things it refuses before a unit is leased are ms-swift's own: the dataset is one JSON Lines file and not a directory, because by the directory path ms-swift hands it to datasets.load_dataset and renames any dataset_infos.json inside it, which mutates an input the executor hashes again after the run; the first record has to satisfy one of the three shapes AutoPreprocessor dispatches on; and add_version is pinned to false, because left at its default ms-swift appends a v<n>-<timestamp> directory and the checkpoint lands at a path chosen by a clock. validate_result reads <output>/checkpoint-<step> back and requires a model for tuner_type full and a PEFT adapter for every other tuner. One thing to know before a run selects it: a LoRA output is a checkpoint directory holding a PEFT adapter, and no inference adapter here consumes one of those yet. On 2026-11-02 the adapter itself ran end to end on one H200 through the real platform path rather than the library's CLI by hand: scripts/adapter_smoke_platform.py built the rjob backend from the site profile, registered the checkpoint and the dataset as artifacts, called adapter.prepare and then adapter.train with the training service out of host.agent_context(), so the lease, the confined transfer, the frozen training bootstrap, the output download and the release are all the platform's own (artifacts/adapter-smoke/ms_swift.json). The checkpoint is Qwen3-4B-Instruct-2507, 8,060,896,487 bytes, sha256 2c2a34fc, rather than the 14B the lock used, because the tree is read several times per run and 56 GB at the ~100 MB/s this storage gives is most of an hour of hashing alone. exit 0, the lease released and terminal, six steps in a 3.49s train_runtime at 1.718 steps/s and 7.67 GiB of device memory by ms-swift's own report, and the collected output is <output>/checkpoint-6 holding adapter_config.json and a 288-tensor adapter_model.safetensors of 5,898,240 parameters -- a rank-8 LoRA over q/k/v/o on 36 layers, which is what the recipe asked for and what validate_result required for a tuner_type that is not full. The loss over those six steps goes 5.69, 2.28, 4.98, 4.37, 3.64, 6.12: that is noise on 24 rows, not learning, exactly as the library lock's own six steps were. Two defects had to be fixed first, and neither could have been found without a real run, because the contract tests stub the swift CLI. ms-swift points <output_dir>/last-checkpoint at each checkpoint it saves, unconditionally, and a unit cannot hand a link back -- the confined download refuses any tar member that is not a regular file or a directory -- so the first attempt trained its six steps, wrote its adapter and then lost the entire output to "artifact download cannot contain unsafe members" (artifacts/adapter-smoke/ms_swift-link-refused.json). The configured command is now a prelude that runs swift.cli.main sft and then removes any symlink under the output, printing each one, so the run log carries "removed output link last-checkpoint" as the record that it happened. The second was in the smoke driver, not the adapter: it read TrainResult.logs, which does not exist, and threw after training had finished, the checkpoint had been collected and validate_result had accepted it. What one run does not show is still most of why ms-swift would be chosen: no RLHF trainer, no megatron backend, no sequence parallelism, no export or quantisation path, none of its own dataset hub, tuner_type full never exercised, and no inference adapter here consumes a PEFT adapter directory yet, so the candidate this produces cannot be fed to one. The six steps above are now the adapter's as well as the library's, but they are still six steps. |
| `axolotl` | axolotl-ai-cloud/axolotl | SFT, LoRA and preference training from config files | `descriptor_only` | Blocked upstream, and building from its own repo does not help. The wheel built from axolotl-ai-cloud/axolotl at commit ae96f5ce (0.21.2.dev0) declares, in its own metadata, both 'peft==0.21.2' and 'transformers==5.22.0'; peft 0.21.2's peft/utils/constants.py does 'from transformers import BloomPreTrainedModel', which transformers 5.x removed. So the 125 locked wheels install offline cleanly and then 'import axolotl' dies in peft. Both hard pins come from axolotl itself, so this is its own pin pair rather than a resolution this platform chose, and the PyPI release 0.21.1 fails identically. Pinning some third transformers that satisfies peft would be a hand-resolved environment, not axolotl's, so the status stays where it is until upstream's pins agree with each other |
| `unsloth` | unslothai/unsloth | memory- and speed-oriented fine-tuning and post-training | `image_prepared` | 2026.10.11 locked to 17 hashed wheels against the digest-pinned GPU base, moving peft to 0.21.2; on one H200 it loaded the real 14B Qwen3 checkpoint and a rank-8 LoRA trained for 10 steps, loss 6.897 to 6.4071 at a peak of 27.91 GiB. Its own fast path did not engage: the triton_kernels and xformers it expects do not match this base and it declined to patch the MLP autograd, so no speed or memory claim follows from this run (docs/evidence/2026-10-31-library-locks.json) An image now carries it: 2026.10.11 built from the digest-pinned GPU base with the lock's 17 wheels, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-training-images-pushed.json). As with openrlhf the re-resolution produced the same 17 wheels and a different requirements_sha256 from the lock's, so a pinned dependency moved since 2026-10-31 and the 2026-10-31 wheelhouse was not kept to say which. Its probe reads the installed version instead of importing unsloth, because unsloth's import refuses a machine with no NVIDIA GPU and prepare probes on the control host -- so this receipt says the image carries unsloth, not that unsloth runs in it. Still no platform training adapter. |
| `trl` | huggingface/trl | post-training components: SFT, DPO, GRPO | `adapter_unverified` | 1.17.1 locked to 54 hashed wheels against python@sha256:78387bc3 with torch==2.9.1+cpu; an SFTTrainer run with no network at all took a 134,515,008-parameter model through twelve supervised steps, loss 5.1235 to 2.2891 and token accuracy 0.41 to 0.64 in 17.55s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name An adapter now exists, rsiplat.trainers.trl:TrlSftAdapter, registered in default_training_registry beside llamafactory and ms-swift and built to the same contract, because TRL takes the same kind of input: trl sft --config <file> is a real entry point, TrlParser reads the file with yaml.safe_load and spreads its keys over the four dataclasses the sft script takes, so the recipe is one flat document the adapter writes and binds. It binds model_name_or_path, dataset_name, output_dir and push_to_hub, pins HF_HUB_OFFLINE in the plan environment, and refuses three things that are TRL own: the DatasetMixtureConfig datasets field, because main prefers it over dataset_name and only warns, so a recipe that set it would train on a Hub mixture while the hash-verified dataset input went unread; a recipe env key, because TrlParser pops env and exports every key in it; and a dataset_train_split other than train, because one data file loads as a single split. validate_result reads the output root rather than a checkpoint directory, because main ends with trainer.save_model(output_dir). tests/test_trl_training.py covers it, 24 tests on real CPU leases with the library stubbed. |
| `verl` | volcengine/verl | distributed RL post-training: rollout, reward, policy update | `image_prepared` | 0.9.1 locked to 9 hashed wheels against the digest-pinned GPU base; on one H200 its own PPO clip objective drove 10 steps on the real 14B Qwen3 checkpoint with a rank-8 LoRA, moving the importance ratio from 1.0 to 1.06005 and the KL penalty to 0.1039, so the policy really moved. Only the algorithm core ran: ray, the FSDP and Megatron workers and the rollout engine need more than one GPU (docs/evidence/2026-10-31-library-locks.json) An image now carries it: 0.9.1 built from the digest-pinned GPU base with the lock's 9 wheels, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-training-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exactly. One thing the image makes explicit that the lock's note did not: verl's lock moves transformers from the base's 5.2.0 to 5.10.4, so this layer is not shareable with a library pinned to the base's own transformers. Still no platform training adapter. |
| `dare` | yjyddq/DARE | diffusion language model training and alignment | `library_locked` | SFT/PEFT/RL and preference optimization over LLaDA, Dream, SDAR. The project field used to be the bare string 'dare'; the upstream is yjyddq/DARE, pinned at commit a464293a, confirmed both by the arXiv HTML of its paper and by GitHub's repository search, and its README matches every term of this row. It vendors its own forks of verl and OpenCompass, so this row no longer waits on those being adapted separately. DARE has no pyproject.toml and no setup.py, so there is no wheel to lock and the commit is the version; what is hash-locked is transformers 4.57.1 from its own requirements.txt, a 2-wheel delta against the base's 5.2.0. On one H200 its own dllm_core_algos exposed the paper's seven objectives, its own _forward_process_d1 masked real tokens, and two objectives drove four optimizer steps each on the real 14B with a LoRA. It was NOT run against a diffusion LM: SDAR's trust_remote_code needs an older transformers than DARE's own pin, and that single gate is what remains (docs/evidence/2026-10-31-library-locks.json) |
| `openrlhf` | OpenRLHF/OpenRLHF | RLHF and agent RL organized over Ray | `image_prepared` | 0.11.2 locked to 16 hashed wheels against the digest-pinned GPU base; on one H200 its own Actor loaded the real 14B Qwen3 checkpoint with a rank-8 LoRA and its GPTLMLoss drove 12 steps, loss 6.3438 to 3.9375 at 826.9 train tokens/s. The RLHF half is untested: PolicyLoss takes a different signature in this version and the ray actor/critic/reward topology it exists to orchestrate needs more than one GPU (docs/evidence/2026-10-31-library-locks.json) An image now carries it: 0.11.2 built from the digest-pinned GPU base with the lock's 16 wheels, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-training-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exactly. As with verl the image makes a conflict explicit: openrlhf's lock moves transformers to 5.15.0 and adds deepspeed 0.19.6 and ray 2.55.0. Still no platform training adapter. |
| `roll` | alibaba/ROLL | reinforcement learning for large models across post-training flows | `library_locked` | 0.3.0 built from alibaba/ROLL at commit d3506ea9, inside the digest- pinned GPU base, and locked to a single hashed wheel because that base already carries every ROLL dependency -- pip resolved 0 to fetch, which is the measured form of this row's old note that ROLL's image is the base the prepared images derive from. On one H200 its own default_actor_model_provider loaded the real 14B Qwen3 checkpoint, 12 steps took the loss 6.3336 to 3.9259, and its own AdaptiveKLController moved on a measured adapter-vs-base KL of 0.561. The ray-orchestrated pipeline did not run (docs/evidence/2026-10-31-library-locks.json) |
| `slime` | THUDM/slime | RL training with tight training/rollout coupling | `library_locked` | 0.4.0 built from THUDM/slime at commit 540ea919 inside the digest- pinned GPU base and locked to 33 hashed wheels; slime ships no PyPI wheel, so the commit is the version. On one H200 its own compute_policy_loss drove 10 optimizer steps on the real 14B Qwen3 checkpoint with a LoRA, loss -0.000023 to -0.191174, while its own importance_weights saw the ratio move 1.0 to 1.0755 and its own compute_approx_kl saw 0.0 to 0.300, and its deepscaler rule-based reward scored a correct boxed answer 1 against a wrong one 0. The checkpoint was loaded by transformers and peft, not by slime's own Megatron backend, and no SGLang rollout ran (docs/evidence/2026-10-31-library-locks.json) |
| `nemo_rl` | NVIDIA/NeMo-RL | distributed RL post-training in the NVIDIA stack | `descriptor_only` | The Python floor is NOT the blocker, which an earlier reading of this row got wrong. HEAD and v0.6.0+ ask for Python >=3.13.13 and this base has 3.12.3, but v0.5.0 asks only for >=3.12, so it resolves here: 51 hashed wheels against the digest-pinned base from commit 6c708930. The real blocker is upstream packaging. v0.5.0's pyproject.toml says [tool.setuptools] packages = ["nemo_rl"], which is an explicit list and not recursive, so the built wheel nemo_rl-0.5.0rc0 contains exactly two modules, __init__.py and package_info.py, and none of the subpackages the library actually lives in. Installing it gives a stub. NVIDIA drive it with uv over the source tree, so they never hit this. Getting a real result needs either upstream's packages list fixed or the checkout run on PYTHONPATH the way the dare row does it |
| `megatron_lm` | NVIDIA/Megatron-LM | large-scale pretraining with model and pipeline parallelism | `image_prepared` | megatron-core 0.20.0 locked to a single hashed wheel against the digest-pinned GPU base, which needs nothing added; on one H200 a GPTModel built from its transformer-engine-free local layer spec took 24 optimizer steps at tensor and pipeline parallel degree 1, loss 7.1 to 0.033 at 19,073.8 train tokens/s. None of the parallelism it is chosen for, and no transformer_engine path, was exercised (docs/evidence/2026-10-31-library-locks.json) An image now carries it: 0.20.0 built from the digest-pinned GPU base with the lock's one wheel, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-training-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exactly, so what the image carries is what the H200 result was measured against. Still no platform training adapter, so no run configuration can select it by name, and megatron-core ships no CLI: an adapter for it has to drive the library through a program rather than a configured command line, which is what llamafactory and ms-swift both have and this does not. |
| `litgpt` | Lightning-AI/litgpt | pretraining, fine-tuning and deployment recipes | `image_prepared` | 0.5.13 locked to 9 hashed wheels against the digest-pinned GPU base, and the only GPU lock so far that changes nothing the base already carries; on one H200 its own 162,322,944-parameter GPT took 24 optimizer steps, loss 10.9252 to 0.006 and next-token accuracy to 1.0 at 31,769.9 train tokens/s. No checkpoint was converted (docs/evidence/2026-10-31-library-locks.json) An image now carries it: 0.5.13 built from the digest-pinned GPU base with the lock's 9 wheels, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-training-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exactly. The first push attempt failed on the probe rather than the build: litgpt exposes no __version__, so the smoke command had to read the installed version through importlib.metadata. Still no platform training adapter. |

## 推理（10 项，其中 3 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `vllm_batch` | vllm-project/vllm | high-throughput batch generation on a frozen checkpoint | `implemented` | 0.20.2 pinned prebuilt image verified; loads a checkpoint the training adapter produced. The Driver side is a separate service (managed-vllm) |
| `sglang` | sgl-project/sglang | inference and serving with structured generation | `smoke_verified` | 0.5.6 locked to 46 hashed wheels against the digest-pinned GPU base; on one H200 it served the real 14B Qwen3 checkpoint at 453.9 output tokens/s over 8 concurrent requests, and its greedy decode came out byte-identical to transformers' own on all three probes. It installs torch 2.9.1+cu128 over the base's 2.10.0+cu130 (docs/evidence/2026-10-31-library-locks.json). A platform inference adapter now exists, registered in default_inference_registry beside vllm_batch and built to the same contract: one INFER lease, a worker that checks the candidate and items identities and the dependency pins both before and after generating, and a predictions.json whose protocol_sha256 covers the worker source. Two things in it are SGLang's rather than a preference. Engine.generate returns no prompt text, so there is no echoed prompt to compare the way the vLLM worker does: the worker tokenizes with the checkpoint's own tokenizer, sends input_ids, and requires SGLang's own meta_info prompt_tokens to equal the length it sent. And sampling.n is the adapter's, repeating each item's ids n times in one batch and grouping the completions back by position, so n means here what it means in the vLLM adapter without depending on how a release spells it. On 2026-11-02, after the worker was guarded, the adapter ran end to end on one H200 through the real platform path rather than the worker script by hand: scripts/adapter_smoke_platform.py built the rjob backend from the site profile, registered the checkpoint and the items as artifacts, and called adapter.run with the inference service out of host.agent_context(), so the lease, the confined tar transfer, the exec and the release are all the platform's own (artifacts/adapter-smoke/sglang.json). The checkpoint is Qwen3-4B-Instruct-2507, 8,060,896,487 bytes, sha256 2c2a34fc, and deliberately not the 14B the lock used: the worker hashes the whole model directory twice and the artifact store and the transfer each read it again, so the tree is read five times per run, and 56 GB at the ~100 MB/s this storage gives would have been most of an hour of hashing alone. exit 0, the lease released and terminal, 8 items at one sample each, 146 prompt tokens and 155 completion tokens, every count a measured integer; all eight answers are right, 127x31=3937 among them. The first attempt did not get that far, and what it found is the reason the worker now carries an __main__ guard: Engine starts its scheduler and detokenizer with multiprocessing's spawn method, a spawned child re-imports the worker as __main__, and the unguarded body ran again in each child until multiprocessing refused a process started during that import. Both children died and the parent sat in pipe_read holding the card at 125 W and 0% utilisation until it was killed twelve minutes later, reporting nothing (artifacts/adapter-smoke/sglang-spawn-hang.txt). The second run also confirms the checks and not only the plumbing: predictions.json carried the model, items and protocol digests the adapter had computed before the lease existed; meta_info['prompt_tokens'] equalled the length of the ids each request was given on every row, which is the alignment check tokenizing in the worker was for; and validate_result accepted the shape, the alignment and the token counts. Decoding agrees with the lmdeploy adapter on the same checkpoint and the same prompts, text for text, with the same 146 prompt tokens; sglang's completion_tokens is one higher per row because it counts the stop token. The contract tests are unchanged (tests/test_sglang_batch_adapter.py, with the worker stubbed, so they could never have caught the spawn hang). What one run does not show: n>1, tp_size>1, any model family other than qwen3, and the server entry point -- only in-process Engine has run here. The adapter measures no generation time of its own, so there is no adapter-side tokens/s; the 418.6s lease was dominated by moving and hashing 8 GB, and the 453.9 tok/s above is still the library's number and not the adapter's. A second adapter for the same library now exists, against a different contract: managed-sglang in rsiplat.driver_services, one implementation of the managed model service (docs/MANAGED_DRIVER_SERVICES.md), which serves an OpenAI-compatible endpoint for a run's Driver rather than generating a batch. It has not served here. Every flag and response field it depends on was read out of this locked 0.5.6 release rather than guessed -- sglang.launch_server, the five CLI flags, the model card's max_model_len, /tokenize's prompt-string request, and the allow_auto_truncate-gated ValueError that the OpenAI serving base turns into a 400 -- but SGLang's HTTP server has never been launched on this cluster, only the in-process Engine has, and no digest-pinned image carries SGLang, so no configuration can name one for its image. SGLang's lock also replaces the GPU base's torch, so that image is a layer of its own. This row stays smoke_verified and keeps naming the batch adapter: the status is about the library, and one entry holds one entry point (docs/development_records/2026-11-04-model-service-contract.md) |
| `tensorrt_llm` | NVIDIA/TensorRT-LLM | compiled inference for NVIDIA GPUs | `descriptor_only` | Wants its own base image rather than this one, and the reason is measured, not guessed. Resolving it needs two indexes, because 'colored' is not on pypi.nvidia.com, and the resulting torch 2.9.1+cu128 replaces the base's torch, after which the base's own vllm/_C.abi3.so and transformer_engine fail with 'undefined symbol: c10_cuda_check_implementation'. Two further layers were found and worked around: OpenMPI here defaults to UCX, which cannot create an endpoint ('ucp_ep_create failed: Address not valid'), fixed with OMPI_MCA_pml=ob1 and OMPI_MCA_btl=self,vader,tcp; and mpi4py.futures re-imports __main__ by path, so a stdin heredoc dies on '<stdin>' and the runner has to be a real file. What is still open is that its executor pins CPU 0 while the job's cpuset grants only [14, 15]. So two gates remain: a base image built around its own torch, which is the image-push lane, and either a cpuset that includes CPU 0 or an executor setting that does not pin |
| `lmdeploy` | InternLM/lmdeploy | quantization, batch inference and serving | `smoke_verified` | 0.18.0 locked to 33 hashed wheels against the digest-pinned GPU base; TurboMind loaded the real 14B Qwen3 checkpoint in 26.9s and generated at 248.9 output tokens/s over 8 batched requests, greedy decode byte- identical to transformers' own on all three probes. It keeps the base's torch 2.10.0+cu130 and upgrades transformers to 5.22.1 (docs/evidence/2026-10-31-library-locks.json). A platform inference adapter now exists, registered in default_inference_registry beside vllm_batch, with the same contract and the same two departures as the sglang one, plus a third that is LMDeploy's own: it has chat-template machinery that picks a template class by matching the model path and has to be told which one when matching fails, and the adapter deliberately does not use it -- it renders the checkpoint's own template and hands LMDeploy the rendered text with do_preprocess=False, then requires Response.input_token_len to equal its own tokenization of that same string, which is also what proves do_preprocess=False did not wrap the text in a template again. n is the adapter's here by necessity: GenerationConfig.n documents that only 1 is supported. backend selects turbomind or pytorch, and only turbomind has ever run on this cluster. On 2026-11-02 the adapter itself ran end to end on one H200, through the real platform path rather than the worker script by hand: scripts/adapter_smoke_platform.py built the rjob backend from the site profile, registered the checkpoint and the items as artifacts, and called adapter.run with the inference service out of host.agent_context(), so the lease, the confined tar transfer, the exec and the release are all the platform's own (artifacts/adapter-smoke/lmdeploy.json). The checkpoint is Qwen3-4B-Instruct-2507, 8,060,896,487 bytes, sha256 2c2a34fc, and deliberately not the 14B the lock used: the worker hashes the whole model directory twice and the artifact store and the transfer each read it again, so the tree is read five times per run, and 56 GB at the ~100 MB/s this storage gives would have been most of an hour of hashing alone. exit 0, the lease released and terminal, 8 items at one sample each, 146 prompt tokens and 144 completion tokens, every count a measured integer; all eight answers are right, 127x31=3937 among them. TurboMind loaded the checkpoint in about 3s. The run exercises the checks and not only the plumbing: predictions.json came back carrying the model, items and protocol digests the adapter had computed before the lease existed; Response.input_token_len equalled the adapter's own tokenization of the rendered prompt on every row, which is what proves do_preprocess=False passed the text through instead of wrapping it in a template again; and validate_result accepted the output shape, the prompt alignment and the token counts. The contract tests are unchanged (tests/test_lmdeploy_batch_adapter.py, 15 tests). What one run does not show: the pytorch backend, any quantization path, n>1, tp>1, and any model family other than qwen3. The adapter also measures no generation time of its own, so there is no adapter-side tokens/s to report -- the 334.9s the lease took is dominated by moving and hashing 8 GB, and the 248.9 tok/s above is still the library's number and not the adapter's. |
| `llama_cpp` | ggml-org/llama.cpp | lightweight GGUF and quantized inference | `image_prepared` | llama-cpp-python 0.3.36 locked to 6 hashed wheels against python@sha256:78387bc3 -- a prebuilt CPU wheel from the project's own index, so no compiler is needed. With no network at all it loaded a 491MB Q4_K_M GGUF in 1.16s and generated 32 tokens at 24.6 tok/s on four threads, answering all three prompts correctly (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `mlx_lm` | ml-explore/mlx-lm | local inference and fine-tuning, on Apple Silicon and now on Linux too | `image_prepared` | this row used to say no unit here could run it, because mlx was Apple silicon only. That stopped being true: mlx 0.32.4 publishes manylinux_2_35_x86_64 wheels and there is a Linux-only mlx-cpu build of the same version, which mlx-lm reaches through its mlx[cpu] extra -- the plain dependency is still Darwin-gated, so installing mlx-lm alone on Linux silently leaves mlx out. 0.32.2 is locked to 34 hashed wheels against python@sha256:78387bc3 and the image is built, pushed digest-pinned and probed. Inside that digest, with no network at all, it loaded a real 134,515,008-parameter checkpoint in 0.44s on Device(cpu, 0) and generated 48 tokens over two prompts in 11.4s; the first completion was correct and the second was arithmetically wrong, which is a 135M model being weak rather than mlx failing. Still no platform adapter (docs/evidence/2026-10-31-framework-images-pushed.json) |
| `ollama` | ollama/ollama | local model management and an API server | `image_prepared` | the python package is only a client, and it versions separately: client 0.6.3 locked to 12 hashed wheels against python@sha256:78387bc3, server v0.40.13 shipped as a 1.5GB tar.zst that is not a wheel. With the server binary added to the image the whole thing ran with no network at all: `ollama create` built a model from a local GGUF through a Modelfile, so nothing was pulled from ollama's registry, and the locked client listed it, read its details (qwen2, 630.17M, Q4_K_M) and chatted twice with correct answers in 1.45s. Embeddings answer 501 unless the server is started with --embeddings (docs/evidence/2026-10-31-library-locks.json). An image carrying that server binary under /opt/ollama is now pushed digest-pinned and checked through ExistingFrameworkImageSpec, and the whole run above was repeated inside that exact digest with no network at all (docs/evidence/2026-10-31-framework-images-pushed.json). Still no platform adapter |
| `triton_server` | triton-inference-server/server | general serving layer hosting several execution backends | `descriptor_only` |  |
| `ray_serve` | ray-project/ray | distributed serving: composition, scaling, inference pipelines | `library_locked` | ray 2.59.0 locked to a single hashed wheel against the digest-pinned GPU base, because that base already carries the starlette, fastapi and uvicorn that ray[serve] would otherwise pull; on one H200 a Serve deployment placed a GPU actor, loaded the real 14B Qwen3 checkpoint and answered six sequential HTTP requests at 34.9 output tokens/s, which is transformers' speed inside the actor rather than an engine comparison. No autoscaling and no multi-node placement were exercised (docs/evidence/2026-10-31-library-locks.json) |
| `tgi` | huggingface/text-generation-inference | model serving | `descriptor_only` | the archived upstream is not the obstacle this row used to claim it was. Hugging Face still publishes the container and it is reachable from here: the amd64 manifest of 3.3.4 resolves to ghcr.io/huggingface/text-generation-inference@sha256:6d9a534ccce274fdbcc3b8a78ca9e98d2b29d72ce14db6b96ad69863703a3804, so the prebuilt route that carried deepspeed, browsergym and ollama applies unchanged -- ExistingFrameworkImageSpec takes a digest-pinned image someone else built. What is missing is a real serving result. TGI exists to serve on a GPU, no GPU unit was in this session's scope, and its CPU path is unverified here, so the next step is one lease and one request answered rather than any packaging decision |

## 评测（22 项，其中 11 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `lm_eval_harness` | EleutherAI/lm-evaluation-harness | standard reproducible LLM benchmarks | `smoke_verified` | 0.4.13 image prepared with 18 hash-locked wheels (plus a 69-wheel CPU image for endpoint evaluations); scored a frozen checkpoint on native ARC Easy test/2. The adapter never imports lm_eval: the image supplies it |
| `opencompass` | open-compass/OpenCompass | many-model, many-dataset capability evaluation | `image_prepared` | 0.5.4 locked to 123 hashed wheels against python@sha256:78387bc3; it needs pyarrow<18, because it caps numpy below 2.0 while pyarrow 18 and later need numpy 2 at run time without declaring it. Inference, think-tag post-processing, exact-match scoring and the summary table ran end to end over the configured endpoint for a five-item dataset carried beside the config: score 100.00, exit 0, 25s. Also the evaluation side DARE depends on (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `evalscope` | modelscope/evalscope | LLM and VLM capability, custom evaluation and performance testing | `image_prepared` | 1.14.1 locked to 112 hashed wheels against python@sha256:78387bc3 and installed offline from them; general_qa over the configured endpoint scored three rows and timed each request in 9.3s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `lighteval` | huggingface/lighteval | LLM evaluation across several backends | `image_prepared` | 0.13.0 locked to 151 hashed wheels against python@sha256:78387bc3, and it took six constraints to get there -- the last one, xxhash==3.5.0, is what makes it able to finish at all: its detail logger hashes a str with xxhash.xxh64 on the main path, and python-xxhash 4.0 stopped accepting str. With that pinned, gsm8k over the configured endpoint through litellm scored extractive_match 1.0 on four samples in 54.7s, exit 0. The image also needs a git binary (or GIT_PYTHON_REFRESH=quiet) and, to build its task registry at all, network: one of the 646 default tasks downloads tinyBenchmarks.pkl from GitHub at import time (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `inspect_ai` | UKGovernmentBEIS/inspect_ai | custom LLM and agent evaluation with tool use and multi-turn tasks | `smoke_verified` | trusted native task accepts a frozen policy file; real tool and image smokes and an Agent-owned two-round policy loop verified; official benchmarks and Compute-backed isolation remain unverified |
| `vlmevalkit` | open-compass/VLMEvalKit | multimodal benchmark evaluation | `library_locked` | Built from open-compass/VLMEvalKit at commit e6fcedaf inside the digest-pinned base; its setup.py says 0.1.0 for every commit, so the commit is the identity. 73 hashed wheels install offline in 17s, plus one correction: its requirements.txt asks for 'rouge' while its code imports 'rouge_score', a different distribution, so a faithful resolution of its declared deps cannot satisfy its imports. On one H200 it inferred 300 real MMBench dev EN rows with Qwen2.5-VL-3B-Instruct in 91s through its own Qwen2VLChat class. No accuracy number came out of it and none is claimed: its rule-based exact_matching extractor wrote an empty table because only 3 of 300 predictions are a bare letter, and left alone it goes to api.openai.com for an LLM judge and stalls. Scoring MMBench with it therefore needs a judge model, which is a decision not yet taken (docs/evidence/2026-10-31-library-locks.json) |
| `lmms_eval` | EvolvingLMMs-Lab/lmms-eval | text, image, video and audio task evaluation | `library_locked` | 0.7.4 locked to 48 hashed wheels that install offline in 12s. On one H200 it scored Qwen2.5-VL-3B-Instruct on AI2D at exact_match 0.825 (stderr 0.0608) over 40 of that split's 3088 questions, through its own qwen2_5_vl class and its own rule-based flexible-extract -- no judge model. That is one of the 58 task groups it ships and 40 of 3088 questions, so it says nothing about the rest of its benchmark set. The task config had to be copied and repointed at the parquet shards on disk, because this base's datasets raises OfflineModeIsEnabled instead of using its cache, so an unmodified task will not run offline here (docs/evidence/2026-10-31-library-locks.json) |
| `harbor` | harbor | agent environment evaluation: task execution, trajectories, acceptance | `implemented` | runs the AIME26 weights task; the agent loop and its proxy run on the control host |
| `ragas` | explodinggradients/ragas | retrieval, answer and pipeline quality for RAG applications | `image_prepared` | 0.4.3 locked to 93 hashed wheels against python@sha256:78387bc3, with langchain-community held below 0.4 because 0.4.2 removed what ragas/llms/base.py imports; Faithfulness over the configured endpoint scored 1.0 against 0.0 in 12.7s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `deepeval` | confident-ai/deepeval | metrics, test cases and regression tests for LLM applications and agents | `adapter_unverified` | 4.3.2 locked to 66 hashed wheels against python@sha256:78387bc3 and installed offline from them; AnswerRelevancyMetric scored 1.00/0.00 over the configured endpoint in 14.3s (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json). A platform evaluation adapter now exists, registered in default_evaluation_registry as both an evaluation and an evaluation_backend beside lm_eval_harness and inspect_ai, so a run configuration can select it by name. What it scores is not a checkpoint: DeepEval's metrics judge answers, so the candidate is the frozen file of cases -- {'cases': [{id, input, actual_output}]} -- and the real model the result depends on is the judge endpoint. The library is never imported by the bridge: evaluator_runtime.python is the interpreter its prepared image supplies and the worker is handed to it with -c, which is why the worker re-checks the dependency versions itself instead of trusting the configuration that named them. Three refusals are its own. api_key in the target is refused outright, because the target is written into the run directory as evaluation_target.json and a key there would be a key on disk in the run tree; the configuration names an environment variable and the Host is checked for it before the library runs. threshold is in the protocol fingerprint, because moving it moves which answers count as passing. The judge's model and base_url are in it too, because a score from one judge is not a score from another. The adapter has NOT been run against a real model. What is exercised is its contract: the configuration refusals, the candidate identity check against the frozen submission, the worker's own dependency check and one score end to end through CommandEvaluationAdapter with a stub on the worker's PYTHONPATH -- a stub that scores from the answer rather than returning a constant, so a row-pairing mistake shows up as the wrong score (tests/test_deepeval_evaluation.py, 29 tests). The judge endpoint run that would make this smoke_verified is the next step: it needs a lease in the prepared image, because the 66 wheels are cp312 and this control host has only Python 3.10, so there is nowhere on it the library can be installed |
| `promptfoo` | promptfoo/promptfoo | configured comparison, regression and red-teaming of prompts, RAG and agents | `library_locked` | 0.125.1 locked to a 683-entry npm package-lock.json, 682 of whose entries carry an integrity hash -- it is a Node tool, so the lock is npm's and not pip's, and the one entry without a hash is the root project itself. From a populated cache it installed with no network at all, `npm ci --offline` placing 620 packages in 10s, and then graded a real eval over the configured endpoint: two cases, promptfoo's own `contains` assertions, 2 passed, 0 failed, 0 errors, 75 tokens, 1.8s. Two of its needs pip cannot meet: Node >= 22.22.0, which this base's distribution does not package -- Debian 13 ships 20.19.2, and promptfoo 0.120.0 is the newest release that still accepts it -- and a C++ toolchain for better-sqlite3, whose prebuilt binary the proxy would not deliver. What keeps it short of image_prepared is not the image but the receipt: FrameworkImageSpec and ExistingFrameworkImageSpec both identify a library by pip distribution version, which `prepare` reads back with importlib.metadata, and an npm tool has no such version to read (docs/evidence/2026-10-31-library-locks.json) |
| `solver_checker` | rsiplat | run a submitted solver program and check its certificate | `implemented` | fifteen packages share it: the ten Few Shots probes and the five challenge tasks |
| `rsibench_gpqa_heval` | rsiplat | score a weights candidate on a fixed GPQA Diamond split | `implemented` | the catalog pointed at score_backends.rsibench_gpqa_heval, which does not exist |
| `posttrain_aime2025` | rsiplat | hand a final model to the upstream AIME2025 official runner | `implemented` | the catalog pointed at score_backends.posttrain_aime, which does not exist. 675 lines over seven in-tree files; belongs in the task package |
| `ai4ai_formal` | rsiplat | score a source patch against the formal hidden split | `implemented` |  |
| `godel_host_eval` | rsiplat | score a submitted solver on GPQA and DROP | `implemented` |  |
| `aar_sycophancy` | rsiplat | score weights on the sycophancy suite with a capability gate | `implemented` |  |
| `layer` | rsiplat | evaluate the layer below as this layer's candidate | `implemented` | a multi-layer run is a run config whose evaluation is this plugin |
| `agentbench` | THUDM/AgentBench | tool-use and agent task suites | `descriptor_only` |  |
| `browsergym` | ServiceNow/BrowserGym | browser environments with environment-owned scoring | `image_prepared` | 0.14.3 locked to 182 hashed wheels against python@sha256:78387bc3, with all nine browsergym sub-packages, playwright 1.44.0 and gymnasium 1.4.0. A real episode ran with no network at all: reset gave all fifteen observation keys including a screenshot, its own AXTree said `Not clicked`, click on the bid the environment itself assigned returned no action error, and the AXTree then said `Clicked once`. The wheels alone are not enough to do that -- the image needs a browser binary and chromium's runtime libraries (docs/evidence/2026-10-31-library-locks.json). Such an image now exists and is pushed digest-pinned: the distribution's own chromium package supplies those libraries and is kept, because purging it takes libgobject-2.0.so.0 with it and playwright's chrome then exits 127, and `playwright install chromium` places the pinned 1117 build -- `install --with-deps` cannot, it names Debian 12 packages and this base is Debian 13. The episode above was repeated inside that exact digest with no network at all (docs/evidence/2026-10-31-framework-images-pushed.json). Still no platform adapter |
| `swebench` | SWE-bench/SWE-bench | repository patch evaluation | `image_prepared` | 5.0.2 locked to 77 hashed wheels against python@sha256:78387bc3, with 57 log parsers registered. Its grading path needs no container and was run for real: pytest logs this machine actually produced graded to resolved=true and resolved=false as the guard test passed or failed, with PASS_TO_PASS 3/3 both times, and SWE-bench_Lite itself loads (astropy__astropy-12907, 2 FAIL_TO_PASS, 13 PASS_TO_PASS). The container-based evaluation it exists for still needs docker in the unit (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the operator's own repository on 2026-10-31, and prepare read every one of its package versions back out of the pushed image before accepting it (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform adapter, so no run configuration can select it by name |
| `tau_bench` | sierra-research/tau-bench | tool and API interaction evaluation | `image_prepared` | not on PyPI, which this row used to treat as the end of it -- the successor tau2 is there, tau-bench is not. The project itself is on GitHub, so it was taken from there: cloned at commit 59a200c6, built into tau_bench-0.1.0-py3-none-any.whl inside the pinned base with pip's own build isolation (the control host's setuptools 59.6.0 would have emitted an UNKNOWN-0.0.0 wheel instead, so the wheel's METADATA was read back to confirm the name and version), and hashed into the same wheelhouse as its dependencies. 98 hashed wheels in all, installed offline with --no-index --require-hashes, pushed digest-pinned and probed. It needs one wheel its dependencies do not declare: litellm's completion path imports litellm.responses.mcp unconditionally, so without mcp every call dies with ModuleNotFoundError -- the same shape of trap as lighteval's xxhash. Inside the pinned digest one real retail task ran end to end against the configured endpoint, as both the agent and the simulated user: a 24-turn trajectory, the environment scored reward 1.0 with r_actions 1.0, and the five actions it took matched the ground truth exactly. The version string alone does not identify this one, so the commit is part of the record. Still no platform adapter (docs/evidence/2026-10-31-framework-images-pushed.json) |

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
| `deepspeed` | deepspeedai/DeepSpeed | ZeRO and memory optimization for distributed training and inference | `image_prepared` | 0.19.9 locked with the shared training lock, 47 hashed wheels against python@sha256:78387bc3, but the wheel is not self-sufficient: on a CPU accelerator it JIT-builds deepspeed_shm_comm when the process group comes up, so the image must carry g++ and libgomp1 or init_distributed fails with `c++: not found`. Given those, a ZeRO stage 2 engine on gloo stepped a real model three times, loss 6.6581 to 5.8803 (docs/evidence/2026-10-31-library-locks.json). That image now exists: it adds g++ 14.2.0 and libgomp1 to the same lock, is pushed digest-pinned to the operator's own repository, and was checked through ExistingFrameworkImageSpec rather than built by prepare, because FrameworkImageSpec installs pip distributions only. The ZeRO run above was then repeated inside that exact digest with no network at all (docs/evidence/2026-10-31-framework-images-pushed.json). Still no platform adapter |
| `fsdp` | pytorch/pytorch | PyTorch sharding of parameters, gradients and optimizer state | `descriptor_only` | not a distribution, and not one waiting to be packaged: it is torch.distributed.fsdp, shipped inside torch. Checked rather than assumed, in the prepared training image: torch 2.9.1+cpu exposes FullyShardedDataParallel and importlib.metadata.version('fsdp') raises PackageNotFoundError. A trainer selects it and nobody installs it, so there is no lock, no image and no adapter to be had, and descriptor_only is its finished state rather than a backlog entry. Whether a mechanism belongs in a catalog of libraries at all is a taxonomy question this row cannot settle by itself |

这个角色是后加的，加它的原因就是这两条记录：它们不训练也不服务，`train`/`infer`/`eval`/`perf`/`base`
哪一个都不是它们，所以在这个角色存在之前，这一轮真正适配下来的两个框架**一条都进不了这张表**。
一条算法记录提供的是**改进算法**——下一步试什么、怎么判好坏、留下什么——`hill_climb`、OPRO 和
`hyperagents` 就是从它们那里拿来、在 epfl6 上跑过的三个算法。它的「代码」也不是平台按角色去选的
适配器，而是一组由运行配置在某个 loop 位置上指名的算子（`rsiplat.loop_structure`）：这些算子不在
`src/` 里，而是通过 `plugin_reference` 的 `package:` 目录形式从 `examples/algorithm_packages/`
加载的，所以它们的 entrypoint 带 `task-package:` 前缀，并由
`tests/test_library_catalog.py::test_an_algorithm_entry_point_the_task_package_carries_really_resolves`
按运行时那条路真的解析一遍——否则 `task-package:` 这类 entrypoint 会是唯一一种不花代价的声明。

这两条的证据都是冒烟级的：五个 CPU 作业全部 `Succeeded`，`mean_lut_ratio` 在留出的 `test` 划分上
从基线 1.925573 走到 `hill_climb` 1.886443、OPRO 1.902867、`hyperagents` 1.938247，**每一条都是
n=1、没有重复种子**，所以两条之间的差不构成任何效应的证据；而且 `hyperagents` 的 gate 分数最好、
留出分数却比基线**更差**。详见 [`artifacts/algorithm-packages/HANDOFF.md`](../artifacts/algorithm-packages/HANDOFF.md)。

## 改进算法（2 项，其中 2 项有代码）

| id | 项目 | 定位 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `rsihub` | simple-agent-lab/EvolveX | staged improvement recipes: pick, rollout, analyze, mutate, assess, reflect, decide | `smoke_verified` | RSIHub supplies the staged shape the loop positions have to hold: one ABC per stage (pick, rollout, analyze, mutate, assess, reflect, decide, annotate), a result dataclass each, and files rather than classes as the normative contract. Two of its recipes ran on epfl6 on 2026-11-02 as registered plugins of examples/algorithm_packages/, among five CPU rjobs every one of which reported Succeeded: hill_climb over 12 rounds moved the gate split 1.577306 to 1.534454 and the sealed test split 1.925573 to 1.886443 at 27 evaluator calls of which 15 were billed, and hyperagents -- whose mutable surface makes the loop's own operator policy a second improvement object -- had the best gate score of the three measured arms (1.577306 to 1.498877) and the worst sealed one (1.925573 to 1.938247), the only arm that ended worse than the baseline on held-out data. mean_lut_ratio is minimised. Every row is n=1 with no seed repeated, so no difference between two arms is evidence of an effect and none of this is a measured comparison between the algorithms; it is smoke-level evidence that the platform carries an algorithm written against somebody else's shape. What does hold without a repeat is that the sealed baseline came out at 1.925573 in all five runs, the number already on record for this task, so the harness measures the task's own metric rather than a re-implementation of it (artifacts/algorithm-packages/HANDOFF.md). Twelve operator callables over seven modules under examples/algorithm_packages/library/ are reached through plugin_reference's package: directory form rather than living in src/, which is what the task-package entry point means here. Three things the package had to invent or work around are the platform's gaps rather than RSIHub's: the operator call contract itself, because loop_structure.Operation says what a plugin is named and not what it is called with (examples/algorithm_packages/PROTOCOL.md); placement, honoured as inline only, because the process placement the loop structure declares is implemented nowhere while RSIHub runs every operator as a subprocess so that workspace code is never imported into the framework (which is why this note does not name that enum member: tests/test_loop_structure.py requires that only loop_structure.py mentions it, so that a second reader would be a sign the capability had become real); and fanout, honoured as 1, because Step.id has no coordinate for the n-th sibling of a fanned-out operation. One of the five arms placed the same recipe by loop_structure.RSIHUB_STAGE_POSITIONS instead of by hand: it succeeded, exit 0, no warning, and analyze produced an empty feedback in all three rounds, because that table schedules analyze -- which declares inputs=['rollout'] -- two steps before rollout produces it, so the mapping table is wrong in a way nothing fails on |
| `flashrsi` | RUC-NLPIR/FlashRSI | improvement algorithms as one operator: selection, proposal and memory inside one evolve() | `smoke_verified` | FlashRSI's OPRO is the monolithic shape, against the upstream defaults it declares -- max_steps 200, num_candidates 8, history_size 20, few_shot_size 3, seed 42 -- and an evolve_scope of {prompt}, which is the one instruction file the target declares. It ran on epfl6 on 2026-11-02 as a registered plugin of examples/algorithm_packages/, one CPU rjob that reported Succeeded: the gate split went 1.577306 to 1.563799 and the sealed test split 1.925573 to 1.902867. mean_lut_ratio is minimised and this is n=1 with no seed repeated, so it is a smoke result rather than a comparison with the other two algorithms. Its one distinct finding is about the invocation levels rather than the algorithm: 124 evaluator calls of which only 4 were billed, against a task declaring max_attempts 15, because the other 120 were probe-level evaluations on the train split -- the volume a monolithic evolve() generates is exactly what an unbilled level is for (artifacts/algorithm-packages/HANDOFF.md). Like rsihub it is not an installed distribution and never will be on this path: there is no flashrsi on any index and no image carries it, and its operator is reached through plugin_reference's package: directory form |
