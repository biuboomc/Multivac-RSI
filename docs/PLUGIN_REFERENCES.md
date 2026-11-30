# 插件引用：配置可以说代码在哪

一次运行按名字选它的 backend、适配器、任务设置、Driver 服务和任务评测。
在此之前，**名字只有一个意思**：某个已安装发行包的 entry point。于是平台每支持一个库，
就得往平台的包里再加一个模块——当时的 `score_backends/` 因此长到 36 个文件，
装的是彼此毫无关系的 benchmark；而要用任何一个扩展，都得先把它打成发行包装进镜像。
（这些评测现在都已搬出平台，成为 `plugins/` 下各自的发行包，见
[评测插件组](EVALUATION_PLUGIN_GROUPS.md) §7。）

现在一条选择项除了名字，还可以说它的代码在哪：

| 写法 | 含义 |
| --- | --- |
| `harbor-weights` | 已安装的 entry point（**原样不变**，所有现有配置都是这一种） |
| `harbor = my_dist.harbor:Harbor` | 任何可 import 的模块的属性 |
| `harbor = package:adapters/harbor.py:Harbor` | 任务包自己带的一个 `.py` 文件 |
| `harbor = package:adapters/harbor:Harbor` | 任务包自己带的一个目录（需有 `__init__.py`） |

左边是**名字**，运行仍然只按名字认它：`compute.backend` 要等于某个 `plugins.compute` 的名字，
适配器名仍是 `kind/name`。右边是**代码在哪**。这个语法就是 setuptools entry point 的语法，
没有新造一套。

目录那一种是给不止一个文件的协议用的——AIME 的协议是 7 个文件。目录内部可以用相对 import
（`from .helper import ...`），因为模块在执行前就已登记。

## 这不增加任何权限

被指名的代码和指名它的配置**一样可信**：两者都是运维方的，都在运行开始前被读过，
都不是 Agent 写的东西。这件事只是去掉了"要用就得先发一个发行包"这个要求。

真正被强制的是：`package:` 引用**不能走出任务包**。

- 必须是相对路径，不能有 `..`，不能是绝对路径；
- 路径连同其中的符号链接一起 resolve 之后，必须真的在任务包根目录之下
  （所以一个指向外面的符号链接会被拒，而不是被跟过去）；
- 必须是 `.py` 文件，或者一个带 `__init__.py` 的目录。

同一个文件被两条选择项指名时只 import 一次（模块按解析后的路径命名），
所以一个包里的两个适配器共享该文件的模块级状态——就和它被装起来时一样。

## 任务设置的评测插件要等一步

`ConfiguredTaskSetup` 是用**它自己的 options** 构造的，而任务包根目录是**运行的**。
所以一条 `package:` 评测引用在构造时没法解析。运行会在任何插件 hook 之前调用一次
`bind_package_root(root)`：

- 已安装的名字、或可 import 的属性 → 在构造时就加载，坏名字仍然在启动时就失败；
- `package:` 引用 → 等到 `bind_package_root`，仍然在 Agent 启动之前；
- 在 bind 之前读 `setup.plugin` 会报错，而不是静悄悄跳过那个插件的 hook。

任务设置若要声明这个 hook，`multivac_rsi.task_setup.validate_setup` 会检查它可调用。

## 不适用的地方

Compute worker 上的评测执行（`execution.plugins`）只接受**已安装在 worker 镜像里的**
`evaluation/<name>`。worker 上没有任务包，所以那里的名字带 `=` 会被直接拒绝，
而不是去匹配一个找不到的 entry point。目标选中的那个评测适配器则不经这条路：控制器
解析出它的 `module:attr`，worker 按这个引用登记，代码随 `execution.runtime_packages`
按摘要传过去。

## 那么哪些该再搬进任务包

评测已经搬出平台：`plugins/` 下 8 个发行包、72 个文件、22077 行（不含 `__init__.py`）。
剩下的问题是其中哪些还可以再往下搬一层，搬进单个任务包。这不能一刀切：一个 `package:` 引用**只能指向它自己的任务包内部**
（这是故意的，见上面的约束），所以被多个任务共用的插件搬进任何一个包，
要么其余的包看不见它，要么每个包各存一份。

所以先量，再决定。两个脚本，都在 `scripts/` 下：

`report_plugin_selection.py` 数**出厂配置到底选了什么**。单位是**benchmark**，
不是文件——一个任务包会在自己的四个文件里都写上自己的评测，按文件数就成了"四个用户"。
一个 benchmark = 一个任务包，或一份不属于任何包的运行配置。

| 评测插件 | 任务包 | 运行配置 | 结论 |
| --- | --- | --- | --- |
| `solver-checker` | **15** | 15 | 平台能力：5 个 CPU 求解任务 + 10 个 Few Shots 探针 |
| `layer` | 1 | **11** | 平台能力：分层运行的骨架 |
| `rsibench-gpqa-weights` | 0 | **4** | 平台能力：GPQA 的四种配置 |
| `checked-plan-harness` | 0 | **4** | 平台能力：四个 AISLE 任务的 harness 自改进 |
| `checked-plan-weights` | 0 | **2** | 平台能力：color_001 与 pKa 两个 AISLE 任务的参数自改进 |
| `harbor-weights` | 1 | **3** | 平台能力：AIME26 的权重候选（4B 外层训练、两推理库对照、27B 自改 adapter） |
| `harbor-harness` | 0 | **2** | 平台能力：Harbor 上的 harness 候选（权重固定，4B 与 27B 各一份），与 `harbor-weights` 共用打分端 |
| `godel-solver` | 1 | 1 | 一个 benchmark |
| `posttrain-aime-official` | 0 | 1 | 一个 benchmark |
| `rsibench-gpqa-harness` | 0 | 1 | 一个 benchmark |
| `aar-sycophancy-native` | 0 | 1 | 一个 benchmark |
| `ai4ai-dpo-formal` | 0 | 1 | 一个 benchmark |

`report_benchmark_code.py` 顺着 import 图再顺着**字符串**（worker 侧模块是被按名字投递的，
不是 import 的），把 `plugins/` 下每个发行包的每个文件归给能到它的评测或评测适配器
（`lm-eval` 和 `lm_eval` 算同一个），再和上表 join：

| | 文件 | 行 |
| --- | --- | --- |
| 只属于一个 benchmark，可以再搬进它的任务包 | 31 | **6972** |
| 多个评测或 benchmark 共用，留在插件发行包里 | 37 | 14548 |
| 没有评测入口能到，但任务包自带的评测代码 import 它 | 5 | 1378 |
| 没有评测能到，但配置按名字直接选它（host binding） | 1 | 7 |
| 什么都到不了，`src/`、`plugins/` 和 `examples/` 里也没东西提到 | 2 | 384 |
| 合计（不含 1 行的 `__init__.py`） | **76** | **23289** |

**可以再搬的 31 个文件 6972 行，每一个都卡在同一件事上**：搬动要用那个 benchmark 自己的运行
来证明没搬坏——它们各自都有 worker 侧部件和一份自指纹，"代码一字不改、只换位置"也不能靠读代码确认。
其中 GPU 评测是 26 个文件 4426 行：`aar-sycophancy-native`（11 个文件 2177 行，要判分端点加一次
reviewed train）、`godel-solver`（6 个 1221 行）、`posttrain-aime-official`（7 个 696 行）、
`rsibench-gpqa-harness`（2 个 332 行）；其余 5 个文件 2546 行是框架适配器，分在 5 个
benchmark 名下，各自只被一个评测目标选，
它们留在 `multivac-rsi-evals-frameworks` 里更合适，"可以搬"只是计数规则的结论。
唯一能在纯 CPU 上跑出结果的 `solver_checker`，恰恰在共用那一桶里，不该搬。

**顺带量出来的两个文件**：`godel_reference_replay`（113 行）和 `rsibench_gpqa_projection`
（271 行）——`src/`、`plugins/` 和 `examples/` 里没有任何东西提到它们，只有各自的测试。记在这里，没有删。
那一桶现在是 `leased_command`（166 行，mu-Bench）以及共享 agentic/container 基座 `unit_pool`、`paired_scoring`、`agentic_eval_base`、`outer_harness_base`（共 1212 行，OSWorld 与 WildClaw 的任务包 import）——没有评测入口到得了它们，
是任务包自带的评测代码直接 import 的。`served_weights`（549 行，OSWorld 与 WildClaw 的任务包各自
import 它）原来也在这一桶；`plan_weights_backend` 起候选服务改走它的同一个解释器 helper 之后，
`checked-plan-weights` 到得了它，它就进了共用那一桶。
还有 `godel_solver`（7 行）是另一回事：没有评测 import 或投递它，但 `godel_gpqa_drop`
用 `score_backend` 直接按名字选它——只看可达性会把它当成死代码。
这一类正是为什么脚本要自己对账：它一度只覆盖了 35 个文件里的 34 个，而没有任何提示。

量这件事本身出过三次错，每次都是去核对才发现的，所以两个脚本的注释里写着错在哪：
扫描器最初只认 `plugin` 键，把三个活着的插件报成"没人选"（driver bounds 用 `bounds_plugin`，
还有一份出厂配置是用 Python 拼的）；补键时漏了 `score_backend`，整条 benchmark 绑定因此隐身；
按名字追 worker 模块时用了裸子串，而 `eval_config.py` 里恰好引号括着 `"solver_checker"`，
于是九个评测一起"拥有"了它。键的清单最后是**从出厂配置里枚举出来的**，不是猜的。

`tests/test_plugin_selection.py` 把这些钉住：没有任何注册插件是没人选的
（曾经 7 个 entry point 里 3 个指向不存在的模块而无人发现）、"共用"那一组必须正好是上面那几个、
每个评测 entry point 都要能加载、以及那三次错各自对应的那个用例。

## 代码与测试

- `src/multivac_rsi/plugin_reference.py` —— 语法、解析、包内约束、按路径 import。
- `scripts/report_plugin_selection.py`、`scripts/report_benchmark_code.py` 与
  `tests/test_plugin_selection.py` —— 11 条，量并钉住出厂配置到底选了什么、以及哪些代码只属于一个 benchmark。
- `tests/test_plugin_reference.py` —— 16 条，含逃出任务包的三种写法、
  一次完整运行配置选中任务包自带的 backend、以及任务包自带的评测插件走完 bind。
- 支持矩阵见 [库支持矩阵](LIBRARY_SUPPORT.md)。
