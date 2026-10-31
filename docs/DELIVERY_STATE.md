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
| 训练 | **1** | 13 |
| 推理 | **1** | 10 |
| 评测 | **10** | 22 |
| 合计 | **12** | 45 |

训练是 `llamafactory`，推理是 `vllm_batch`，评测是 8 个 `implemented`
（`aar_sycophancy`、`ai4ai_formal`、`godel_host_eval`、`harbor`、`layer`、
`posttrain_aime2025`、`rsibench_gpqa_heval`、`solver_checker`）
加 2 个 `smoke_verified`（`inspect_ai`、`lm_eval_harness`）。

**适配器的数量不再受"必须是已安装发行包"限制。** 2026-10-31 起一条选择项除了名字
还可以说它的代码在哪，包括任务包自带的 `.py` 文件或目录（见[插件引用](PLUGIN_REFERENCES.md)）。
`tests/test_packaged_adapters.py` 用三个契约各自的真实校验证明了这一点：
任务包自带的 trainer 和 inferencer 能被按名字选中并通过契约校验，
缺一个契约方法会被拒绝，自带插件也可以顶替一个内置名字。
所以**三个契约接受的适配器数量没有上限**，上面的 12 是"已经写好并验证过的数量"。

## 二、另外 12 个库：有锁、有真结果、还没有适配器

`library_locked` 的含义是：有一份哈希完整的离线锁，库能用
`pip install --no-index --require-hashes` 装进钉死的基础镜像，**并且跑出了一个真数字**。
不是"能 import"。

| 契约 | `library_locked` |
| --- | --- |
| 训练 | 6（`litgpt`、`megatron_lm`、`ms_swift`、`openrlhf`、`unsloth`、`verl`） |
| 推理 | 4（`lmdeploy`、`ollama`、`ray_serve`、`sglang`） |
| 评测 | 1（`browsergym`） |
| 基础组件 | 1（`deepspeed`） |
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

- 已经做完的那部分：12 个库在 2026-10-31 推完了镜像，到了 `image_prepared`。推进的是
  操作者自己的镜像仓库（和 worker 镜像同一个），不是共享的项目仓库。每个 digest、锁的
  sha256、以及从推上去的镜像里探回来的发行包版本，逐条记在
  [`evidence/2026-10-31-framework-images-pushed.json`](evidence/2026-10-31-framework-images-pushed.json)。
  到了 `image_prepared` 不等于能用：这 12 个都还没有适配器，运行配置还不能按名字选它们。
- 还剩 3 个（`deepspeed`、`browsergym`、`ollama`）的镜像需要 pip 装不出来的东西——
  `g++`+`libgomp1`、浏览器二进制+chromium 运行库、1.5 GB 的服务端二进制。
  这**不是平台缺能力**：`base_image` 本来就能指任何镜像，
  `ExistingFrameworkImageSpec`（`kind: "prebuilt"`）还能直接收一个别人建好的镜像。
  缺的是一个建好推上去、按 digest 钉死的基座。
- 同一条路也解决 3 个不在 pip 索引里的库（`promptfoo` 要 npm，
  `agentbench` 和 `tau_bench` 只在 GitHub）。

**要一块 GPU**：

- 18 个库从 `library_locked` / `descriptor_only` 走到 `smoke_verified`——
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
