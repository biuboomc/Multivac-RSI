# 交付状态：三个契约里有多少库，以及其余的卡在哪

更新：2026-10-31。本文只写量过的数字，每个数字都指向它的证据。
目标与验收标准见[平台总目标](PLATFORM_DELIVERY_GOAL.md)；
逐库状态见[库支持矩阵](LIBRARY_SUPPORT.md)。

## 一、三个契约里适配的库的数量

"适配"指**有平台适配器代码、运行配置可以按名字选它**——也就是状态落在
`adapter_unverified` / `smoke_verified` / `implemented` 三者之一
（`rsiplat.library_catalog.CLAIMS_CODE`，`tests/test_library_catalog.py`
强制这三种状态的 entrypoint 必须真的能解析）。

| 契约 | 有适配器 | 该契约登记的库 |
| --- | --- | --- |
| 训练 | **2** | 13 |
| 推理 | **5** | 10 |
| 评测 | **11** | 22 |
| 合计 | **18** | 45 |

训练是 `llamafactory` 和 `ms_swift`，推理是 `vllm_batch`、`sglang`、`lmdeploy`、`mlx_lm` 和 `tgi`，评测是 8 个 `implemented`
（`aar_sycophancy`、`ai4ai_formal`、`godel_host_eval`、`harbor`、`layer`、
`posttrain_aime2025`、`rsibench_gpqa_heval`、`solver_checker`）
加 2 个 `smoke_verified`（`inspect_ai`、`lm_eval_harness`）和 1 个 `adapter_unverified`（`deepeval`）。

`ms_swift`、`sglang`、`lmdeploy` 这三个是 2026-11-02 写的，当天都对真模型跑过了：
同一份 Qwen3-4B-Instruct-2507（8,060,896,487 字节，sha256 `2c2a34fc`）、一块 H200、
平台自己的 lease / 受限传输 / exec / 释放路径。两个推理适配器各 8 条用例、146 个 prompt token，
completion token 分别是 144 和 155，八个答案全对；`ms_swift` 六步、收回了
`checkpoint-6` 里一个 5,898,240 参数的 rank-8 LoRA。回执在 `artifacts/adapter-smoke/`，
所以三项现在都是 `smoke_verified`。（这段原来写的是「一次都没有对真模型跑过，因为 GPU job
没能被调度」——那是 2026-11-02 当天早些时候的实情，调度问题后来查清了：
那三次 job 是 `gpu=0` 提到了 GPU 池，而 GPU 池不收 `gpu=0`。）

`deepeval` 是同一天写的第四个，状态是 `adapter_unverified`——有代码、运行配置能按名字选它、
契约校验走通了（29 个测试），但没有对判分端点跑过，而且缺的不是代码：
那 66 个 wheel 是 cp312 的，这台控制机只有 Python 3.10，
所以判分那一跑必须在带着这个库的镜像里发生（见[库支持矩阵](LIBRARY_SUPPORT.md)）。

**适配器的数量不再受"必须是已安装发行包"限制。** 2026-10-31 起一条选择项除了名字
还可以说它的代码在哪，包括任务包自带的 `.py` 文件或目录（见[插件引用](PLUGIN_REFERENCES.md)）。
`tests/test_packaged_adapters.py` 用三个契约各自的真实校验证明了这一点：
任务包自带的 trainer 和 inferencer 能被按名字选中并通过契约校验，
缺一个契约方法会被拒绝，自带插件也可以顶替一个内置名字。
所以**三个契约接受的适配器数量没有上限**，上面的 15 是"已经写好的数量"——其中 12 个到了 implemented 或 smoke_verified，3 个还停在 adapter_unverified。

## 一之二、`perf` 和 `base` 的 7 条：空 entrypoint 就是答案

这一节是 2026-11-04 加的，因为上面那张表只数三个契约，而"为什么另外两个角色不在表里"
以前只写在 `library_catalog.ROLES` 的一句注释里，于是一次发布审计把目录里 31 条空
`entrypoint` 全部读成"缺适配器"——推送回执也是这么写的：
`docs/evidence/2026-10-31-framework-images-pushed.json` 里每一条 `not_yet` 都带着同一句
"no platform adapter: no entry point, so a run configuration cannot select it by name"，
写一次、套在全部十五条上，没有逐条问过。其中 7 条问错了，而且错得不一样，所以
`library_catalog.DRIVEN_ROLES` / `UNDRIVEN_ROLES` 现在把这件事写成代码，
`tests/test_library_catalog.py` 把它钉住，每一条记录自己也带上
`library_catalog.NO_ADAPTER_MARK` 这句话。

**`base` 的 5 条（`pytorch`、`transformers`、`peft`、`accelerate`、`deepspeed`）是依赖，
不是被驱动的部件。** 一条 `base` 记录**确实**会被运行配置点到——但是通过
`framework_images` 段：那里钉住发行包的版本，`framework_images.prepare` 再把那个版本从
推上去的镜像里读回来核对，版本不对就拒收。点一条 `base` 记录的全部含义就是这个，
再给它一个 entrypoint 不会多出任何东西：`adapters.ADAPTER_METHODS` 列了十个适配器契约，
没有 `base`；没有任何注册表持有 `base` 记录；`FrameworkImageSpec` 根本不接受 `base`
作为 role（所以 peft / accelerate / deepspeed 的回执是归在 `train` 下的）。
这条线本来就已经画在两处了：本文只数三个契约，`scripts/sync_library_docs.py` 的注释
直说 perf 和 base 不是契约。这个角色里的第六条 `fsdp` 更早就从另一个方向到了同一个结论。
会改变这件事的不是写一个适配器，而是**换角色**——deepspeed 自带 launcher、accelerate
自带 CLI，两者都可以是一条 `train` 记录——而 `base` 的成员是平台拥有者选定的封闭表
（`test_the_user_selected_libraries_are_all_present`），所以搬出去是拥有者的决定。

**`perf` 的 2 条（`guidellm`、`genai_perf`）是有东西要驱动、但这里没有位置给它。**
和 `base` 不同，它们真的有活干：都在压测一个 serving 部署，而这个平台确实会起一个
（`driver_services.contract.ManagedModelService`，已注册两个实现）。缺的是**它们的答案
能放到哪里**：`adapters.ADAPTER_METHODS` 没有 `perf` 契约；运行配置没有一个段能选它
（`run_config` 给的是 `training`、`inference`、`task_setup`、`driver_service`、`loop`、
`framework_images`）；`candidate.CandidateKind` 没有"serving 部署"这一类，所以没有哪个
候选物的分数可以是每秒请求数；`FrameworkImageSpec` 也没有 `perf` role，这就是两个镜像
都挂在 `heval` 下的原因。所以这两条缺的是**平台自己的契约**，不是打包——而且在写任何
代码之前要先有两个决定，都在平台拥有者手上：serving 部署算不算一个改进对象，如果算，
由哪个契约来量它。

## 二、另外 12 个库：有锁、有真结果、还没有适配器

`library_locked` 的含义是：有一份哈希完整的离线锁，库能用
`pip install --no-index --require-hashes` 装进钉死的基础镜像，**并且跑出了一个真数字**。
不是"能 import"。

| 契约 | `library_locked` |
| --- | --- |
| 训练 | 8（`dare`、`litgpt`、`megatron_lm`、`openrlhf`、`roll`、`slime`、`unsloth`、`verl`） |
| 推理 | 1（`ray_serve`） |
| 评测 | 3（`lmms_eval`、`promptfoo`、`vlmevalkit`） |
| 合计 | **12** |

每个库的 wheel 数、基座 digest、锁的 sha256、跑出来的数字、以及**还差什么**，
逐条记在 [`evidence/2026-10-31-library-locks.json`](evidence/2026-10-31-library-locks.json)。

## 三、平台里还有多少是单个 benchmark 的代码

`scripts/report_benchmark_code.py` 顺 import 图再顺字符串（worker 侧模块是按名字投递的），
把 `score_backends/` 的每个文件归给能到它的评测，再和"出厂配置到底选了什么"join：

| | 文件 | 行 |
| --- | --- | --- |
| 只属于一个 benchmark，可以搬进它的任务包 | 29 | **5255** |
| 多个 benchmark 共用，留在平台 | 3 | 883 |
| 没有评测能到，但配置按名字直接选它（host binding） | 1 | 7 |
| 什么都到不了，`src/` 和 `examples/` 里也没东西提到 | 2 | 373 |
| 合计（不含 1 行的 `__init__.py`） | **35** | **6518** |

共用的三个是 `solver-checker`（15 个任务包）、`layer`（11 份配置）、
`rsibench-gpqa-weights`（4 份）——它们不是写死的任务配置，而是多个任务按名字选的平台能力。
脚本自己对账：桶里的文件数和行数必须等于目录里的，因为它一度只覆盖了 35 个文件里的 34 个而没有任何提示。
量的方法和它错过的几次见[插件引用](PLUGIN_REFERENCES.md)。

## 四、其余的卡在什么上

**要一次镜像推送**（`prepare` 会 build+push+probe 一步完成）：

- 已经做完的那部分：2026-10-31 这 15 个库全部拿到了钉死镜像，到了 `image_prepared`。推进的是
  操作者自己的镜像仓库（和 worker 镜像同一个），不是共享的项目仓库。每个 digest、锁的
  sha256、以及从推上去的镜像里探回来的发行包版本，逐条记在
  [`evidence/2026-10-31-framework-images-pushed.json`](evidence/2026-10-31-framework-images-pushed.json)。
  其中 12 个是 `prepare` 一步建+推+探出来的；另外 3 个（`deepspeed`、`browsergym`、`ollama`）
  的镜像要带 pip 装不出来的东西——`g++`+`libgomp1`、chromium 运行库加浏览器本体、1.5 GB 的
  服务端二进制——所以是先各自建好、按 digest 推上去，再用
  `ExistingFrameworkImageSpec`（`kind: "prebuilt"`）核对，做法记在
  [库支持矩阵](LIBRARY_SUPPORT.md#自带非-pip-组件的镜像怎么做)。
  这三个还额外在自己的 digest 里把真活跑了一遍，所以证据比另外十二个硬一层。
  但到了 `image_prepared` 都不等于能用：这 15 个都还没有适配器，运行配置还不能按名字选它们。
- 还剩 `triton_server` 要一个本来就带 Triton 的基座：PyPI 上的 `tritonserver` 只是
  in-process API 的绑定，`import tritonserver` 就 `ImportError: libtritonserver.so`，
  真正的服务端是 NVIDIA 容器里的 C++ 库，任何 index 上都没有。它比上面三项还差一层——
  那三项都已经跑出过真结果，它连 import 都过不去。
- 同一条路也解决 3 个不在 pip 索引里的库（`promptfoo` 要 npm，
  `agentbench` 和 `tau_bench` 只在 GitHub）。

**要一块 GPU**：

- 18 个库从 `library_locked` / `descriptor_only` / `adapter_unverified` 走到 `smoke_verified`（其中 3 个已经有适配器，差的只是一次真跑）——
  装得上不等于跑得起来，训练框架要跑完一步、推理框架要真的载入权重。
- 上面那 5255 行的搬动：每一个都要那个 benchmark 自己的运行来证明没搬坏
  （各有 worker 侧部件和一份自指纹，读 diff 不够），而这六个 benchmark 全要 GPU。
  唯一纯 CPU 能跑的 `solver-checker` 恰恰是被 15 个任务包共用、不该搬的那个。
- 五项研究复现的验收（见 [REPRODUCTION_STATUS.md](REPRODUCTION_STATUS.md)）。

**要你自己跑一条命令**：

- 控制机 `/tmp` 是 7 GiB tmpfs、只有约 25.5 万 inode 且已用满，全是反复跑测试留下的
  `/tmp/pytest-of-account`。这会让 `tests/test_child_runs.py` 的控制 socket 建不起来
  （那个 fixture 用 `/tmp` 是对的，socket 路径必须短）。清理：`rm -rf /tmp/pytest-of-account`。
- `rsiplat-storage reclaim` 从未 `--apply` 过。
- 另外 5 个能 push 的 checkout 没装 pre-push 钩子，它们的 HEAD 仍带 358–612 个含站点值的文件；
  装法 `cd <checkout> && scripts/install_git_hooks.sh`（见[部署指南](DEPLOYMENT_GUIDE.md) §3.1）。
