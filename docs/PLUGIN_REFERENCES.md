# 插件引用：配置可以说代码在哪

一次运行按名字选它的 backend、适配器、任务设置、Driver 服务和任务评测。
在此之前，**名字只有一个意思**：某个已安装发行包的 entry point。于是平台每支持一个库，
就得往平台自己的包里再加一个模块——`score_backends/` 因此长到 36 个文件，
装的是彼此毫无关系的 benchmark；而要用任何一个扩展，都得先把它打成发行包装进镜像。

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

任务设置若要声明这个 hook，`rsiplat.task_setup.validate_setup` 会检查它可调用。

## 不适用的地方

Compute worker 上的评测执行（`execution.plugins`）只接受**已安装在 worker 镜像里的**
`evaluation/<name>`。worker 上没有任务包，所以那里的名字带 `=` 会被直接拒绝，
而不是去匹配一个找不到的 entry point。

## 那么哪些该搬进任务包

`score_backends/` 里 36 个文件、6519 行，装的是彼此无关的 benchmark。
但"把 benchmark 搬出平台"不能一刀切：一个 `package:` 引用**只能指向它自己的任务包内部**
（这是故意的，见上面的约束），所以被多个任务共用的插件搬进任何一个包，
要么其余的包看不见它，要么每个包各存一份。

所以先量，再决定。`scripts/report_plugin_selection.py` 数的是
**出厂配置到底选了什么**（`plugin`、`backend`、任何 `*_plugin` 键，以及列表式的选择项；
有一份出厂配置是用 Python 拼的，所以 `.py` 也扫）：

| 评测插件 | 被几份出厂配置选中 | 结论 |
| --- | --- | --- |
| `solver-checker` | 15 | 平台能力：5 个 CPU 求解任务 + 10 个 Few Shots 探针共用 |
| `layer` | 11 | 平台能力：分层运行的骨架 |
| `rsibench-gpqa-weights` | 4 | 平台能力：GPQA 的四种配置共用 |
| `harbor-weights` | 1 | 一个 benchmark 的代码 |
| `posttrain-aime-official` | 1 | 一个 benchmark 的代码 |
| `rsibench-gpqa-harness` | 1 | 一个 benchmark 的代码 |
| `godel-solver` | 1 | 一个 benchmark 的代码 |
| `aar-sycophancy-native` | 1 | 一个 benchmark 的代码 |
| `ai4ai-dpo-formal` | 1 | 一个 benchmark 的代码 |

**九个里有三个是真正共用的，它们留在平台是对的**——它们不是"写死的任务配置"，
而是多个任务按名字选的平台能力。剩下六个才是候选。

每一个候选都卡在同一件事上：**搬动要用那个 benchmark 自己的运行来证明没搬坏**。
它们各自都有 worker 侧的部件和一份自指纹，所以"代码一字不改、只换位置"也不能靠读代码确认。
而这六个全都要 GPU：GPQA 两个、AIME 两个（official 与 harbor）、ai4ai-dpo 要训练、
AAR 要判分端点加一次 reviewed train。唯一能在纯 CPU 上跑出结果的 `solver-checker`，
恰恰是被 15 份配置共用、不该搬的那个。

`tests/test_plugin_selection.py` 把这张表钉住：没有任何注册插件是没人选的
（曾经 7 个 entry point 里 3 个指向不存在的模块而无人发现），
而"共用"那一组必须正好是上面三个——哪天多了一个用户，这个计划就得跟着改。

## 代码与测试

- `src/rsiplat/plugin_reference.py` —— 语法、解析、包内约束、按路径 import。
- `scripts/report_plugin_selection.py` 与 `tests/test_plugin_selection.py` —— 7 条，量并钉住出厂配置到底选了什么。
- `tests/test_plugin_reference.py` —— 16 条，含逃出任务包的三种写法、
  一次完整运行配置选中任务包自带的 backend、以及任务包自带的评测插件走完 bind。
- 支持矩阵见 [库支持矩阵](LIBRARY_SUPPORT.md)。
