# 三类注册，其余都是配置

使用者面对这套平台，只有**三件事叫注册**：

1. **设备注册**——接入一种算力，一个后端就是一台设备；
2. **库注册**——把一个外部库适配到平台的循环上；
3. **算法注册**——`multivac_rsi.loop_operations`。

除此之外，使用者写下的每一样东西都是**配置**：任务包、运行配置、本机的站点配置。
挑一个已经注册好的插件的名字，不是注册它。本仓库早先的文档把不少配置也称作"注册"，
这一页是更正。

本页写三类注册各自的入口和它们今天的真实状态，最后给出两个数字：代码按组名真正
读取的 entry point 组有多少个，`pyproject.toml` 声明的有多少个。两个数字不一样，
差在哪里也写在那里。

## 一、设备注册

一个算力后端就是一台设备。要接入的东西要实现的是
`src/multivac_rsi/compute/backend.py` 里那一个协议：`provision` / `lease` / `wait` /
`exec` / `logs` / `put` / `get` / `release` / `usage`，外加一个如实的
`capabilities()`。网关拿解析后的策略和这份能力声明比对，做不到就拒绝，不静默降级
（`src/multivac_rsi/compute/gateway.py`）。它之上的东西——网关、租约、服务、循环——都不
知道这台设备底下是 Docker 兄弟容器、Slurm 上的 Apptainer 作业、rjob/rlaunch pod、
k8s Pod、某个沙箱服务，还是一次根本没有容器的训练 API 调用。

接入方式有两条，两条都是设备注册：

* 进程内注册：`multivac_rsi.compute.backends.register("name", factory)`；
* entry point 组 `multivac_rsi.backends`：由 `src/multivac_rsi/compute/backends/__init__.py`
  （`ENTRY_POINT_GROUP`）动态自动发现（`available()` / `get_backend()`），运行配置可直接
  在 `compute.backend` 按名字使用已安装的扩展后端，无需再在 `plugins.compute` 重复声明；
  `plugins.compute` 仍保留用于显式指定或通过 `plugin_reference` 加载任务包自带后端。

平台自己带的后端在 `src/multivac_rsi/compute/backends/__init__.py` 的 `_BUILTINS`
（`builtin_backends()`）里，按名字是 `local`、`docker`；`rjob`、`rjob-container`、
`rjob-gpu-render`、`mock-rjob`、`mock-sandbox` 等调度器后端由独立插件发行包
（如 `plugins/multivac-rsi-runtime-rjob/`）经 entry point 提供；扩展 entry point 与
`plugins.compute` 均不能覆盖这些内置后端名。
`pyproject.toml` 在 `multivac_rsi.backends` 里什么也不声明——这个组纯粹是扩展点，
给平台不带的后端用。

单元或宿主机的命名设备能力词表（`src/multivac_rsi/compute/devices.py`）同样支持扩展：
内置设备 `kvm`、`container`、`egl` 定义在 `BUILTIN_DEVICE_SPECS`，额外设备规格（`DeviceSpec`）
可通过 `register_device_spec()` 进程内注册，或通过纯扩展 entry point 组 `multivac_rsi.devices`
动态发现（`pyproject.toml` 同样不声明它）；无本机设备节点且无自定义 `detector` 的远程设备在
`detect_host_devices()` 中默认按未检出处理（fail-closed）。

### 今天只有一个设备类

每个后端都被包成一台 SCP-Lab 设备：统一的设备描述、状态机、执行记录和错误码，
执行记录落在 `<run_dir>/compute_device.jsonl`
（`src/multivac_rsi/compute/scp_profile.py`、`device_runtime.py`，协议见
[SCP-Lab 设备 profile](SCP_LAB_COMPUTE_PROFILE.md)）。

设备类写在 `src/multivac_rsi/compute/scp_profile.py` 的 `DEVICE_CLASS`，值是
`compute_backend`。**这是平台存在的唯一一个设备类。** 设备这一层在设计上也能描述别的
东西——一台仪器、一个机械臂、一个仿真器——但那是设计允许，不是已经验证过的事实：
第二种设备从来没有被接进来过，所以这条通用性没有被任何一次运行执行过。读这一层的
人应该按"今天它承载一个算力后端"来用它。

## 二、库注册

库注册是把一个**外部库**适配到平台的循环上，让它的各个部件对得上平台的位置。
适配发生在**库**这一级，不是算法这一级：一个库被适配好之后，这个库里的算法就都
能用了，不需要为每个算法再做一次适配。

一个库落在哪个契约上，由它干什么决定（`src/multivac_rsi/library_catalog.py` 的 `ROLES`）：
`train`、`infer`、`eval`、`perf`、`base`、`algorithm`。平台自己不装任何库：
一次运行选中某个适配器，Host 侧的一步把那个适配器的依赖装进它自己的定版镜像
（[框架镜像准备](FRAMEWORK_IMAGE_PREPARATION.md)）。所以这份目录不是"哪里装了什么"
的清单，而是"一份配置可以点名要什么"的清单，每条带一个诚实的状态。

逐库状态见[库支持矩阵](LIBRARY_SUPPORT.md)，数量和各自卡在哪里见
[交付状态](DELIVERY_STATE.md)。目录和文档由 `tests/test_library_catalog.py`
对齐，凡是声明"有代码"的状态，它的 entry point 必须真的能解析。

### 模型服务是同一类注册

给一次运行的 Driver 起一个 OpenAI 兼容端点的"托管模型服务"，也是库注册。契约是
`src/multivac_rsi/driver_services/contract.py` 的 `ManagedModelService`，它与任何
serving 库无关：DEPLOY 租约、权重传输、平台运行时的落地、地址观测、就绪等待、
进程身份绑定、请求边界探针、固定的一 token 结算、经审查的回执，全在契约里。
留给实现的只有真正属于那个库自己的部分——启动它的服务器的 argv、它的模型列表
怎么确认给定的上下文长度、证明它确实执行那个边界的探针。

于是再加一个 serving 库，就是 `multivac_rsi.driver_services` 里多一行 entry point，
指向 `ManagedModelService` 的一个子类，平台不用改。今天注册了两个：
`managed-vllm` 和 `managed-sglang`。见[托管模型服务](MANAGED_DRIVER_SERVICES.md)。

## 三、算法注册

算法注册是 entry point 组 `multivac_rsi.loop_operations`
（`src/multivac_rsi/loop_runner.py` 的 `OPERATION_GROUP`）。一个算法对象是放在
[改进循环的某个位置](IMPROVEMENT_LOOP_STEPS.md)上的一个操作。

这个组本来是**故意空着**的：平台提供流水线，不提供方法。在它上面跑过的算法——
RSIHub 的 hill climb、FlashRSI 的 OPRO、RSIHub 的 hyperagents——都是从任务包里用
`plugin_reference` 的 `package:` 形式选出来的，跟任务一起发，不跟平台一起发
（见[插件引用](PLUGIN_REFERENCES.md)和 `examples/algorithm_packages/`）。

现在它有**一条**条目，只因为有一样东西本来不是平台的能力却被写成了平台的能力：
分层。`src/multivac_rsi/loop_operations/layer.py` 是那一条，注册名 `layer`。这条不是
对上面那条规则的例外，而是那条规则本身：平台恰好带着的算法，照样登记在算法登记的
地方，照样用任务包里自带的操作那一套方式被选中。会破坏这条规则的是为了平台自己
省事而塞进来的**方法**——一个变异算子、一条选择规则、一个 gate 策略。目前没有。

### 两个适配过来的竞品算法在 `loop_operations/` 里，而且**故意没有注册**

`src/multivac_rsi/loop_operations/` 下另有三个模块，它们**不在任何 entry point 组里**：

| 模块 | 是什么 |
| --- | --- |
| `rsihub.py` | RSIHub 的九个 stage。位置不由 stage 名字决定，由 `loop_structure.RSIHUB_STAGE_POSITIONS` 给定：select / rollout / analyze 在 observe 的填充，mutate 在 change 的填充，novelty / validate 在 change→experiment，reflect / gate / record 在 experiment→observe |
| `flashrsi.py` | FlashRSI 的一个粗粒度 `evolve`。它**一次执行**覆盖 observe / change / experiment 三个位置（`covers`），而不是被调用三次 |
| `part_edit.py` | 两者都需要、而两者都不该各写一遍的那件事：一个 part 常常是一个**目录**。EPFL 的 solver part 就是 `solver/`，checker 跑的是 `sh {solver}/run.sh`，所以只放一个文本文件进去等于交一个跑不起来的候选。这个模块改写 part 里由配置点名的那一个文件，交的是整个 part 的副本 |

**为什么没有注册。** `pyproject.toml` 在 `multivac_rsi.loop_operations` 上的注释说这个组
应当保持空着——平台提供流水线，不提供方法。一个适配过来的竞品算法恰恰就是"方法"，
注册它就会让上一节那条规则第一次失效。所以两份配置用
[插件引用](PLUGIN_REFERENCES.md)的**可导入属性**形式直接点名它们的代码，例如

```json
{"name": "select", "plugin": "select = multivac_rsi.loop_operations.rsihub:select"}
```

（`examples/run_configs/val_epfl6_rsihub.json`、`val_epfl6_flashrsi.json`）。
这个组到今天仍然**只有 `layer` 一条**——`pyproject.toml` 里数得出来。

**这两个算法的运行说明了什么、没说明什么**，见
[AC001 发布说明](RELEASE_NOTES.md)第 6 条。那一条的要点是：机制跑了，两个算法的
价值没有被这些运行说明，而且把收据条数当候选条数会高估搜索量。

## 其余的都是配置

一次运行的差别全在这三份东西里：

| 这一份 | 说明什么 | 在哪 |
| --- | --- | --- |
| 任务包 | 任务是什么、怎么判分、Agent 能看到什么 | `examples/task_packages/<任务>/`，格式见[任务包](TASK_PACKAGE.md) |
| 运行配置 | 这一次用哪些插件、多少预算、哪个 Agent、循环长什么样 | `examples/run_configs/`，片段在 `examples/config_fragments/` |
| 站点配置 | 这台机房的目录、网关、镜像仓库、凭据文件在哪 | `$XDG_CONFIG_HOME/multivac-rsi/site.json`，每台机器一份，不进任何 checkout |

下面这些都是**配置里的选择点**，不是第四类注册，文档里不要再把它们叫注册：

* 任务用哪个评测插件（`multivac_rsi.task_evaluations`）；
* 任务用哪个 task setup（`multivac_rsi.task_setups`）；
* Agent 用哪个 harness 引擎（`agent.harness`）；
* Driver 的边界检查用哪一条（`multivac_rsi.driver_bounds`）；
* Monitor 用哪条复核规则（`multivac_rsi.monitor_reviews`）；
* 层算法用哪个激活策略（`multivac_rsi.layer_activations`，这是**那个算法自己的**组，
  不是平台的选择点）。

## 代码读的组，和 `pyproject.toml` 声明的组

两个数字不一样，这件事本身要写清楚，否则读 `pyproject.toml` 的人会以为那就是全部。

**代码按组名读取的 entry point 组：17 个。** 怎么数的：在 `src/` 里找出每一个被
当成 entry point 组名用的 `"multivac_rsi.*"` 字面量，逐处回看它的用法。

| 组名 | 代码里读它的地方 | `pyproject.toml` 声明的条数 |
| --- | --- | --- |
| `multivac_rsi.runtimes` | `compute/backends/__init__.py`（`CANONICAL_ENTRY_POINT_GROUP`，规范运行时自动发现）、`run_config.py` | 0 |
| `multivac_rsi.backends` | `compute/backends/__init__.py`（`ENTRY_POINT_GROUP`，兼容旧版自动发现）、`run_config.py` | 0 |
| `multivac_rsi.runtime_deployments` | `compute/deployment_hooks.py`（`CANONICAL_ENTRY_POINT_GROUP`，规范部署/放置钩子） | 0 |
| `multivac_rsi.backend_deployments` | `compute/deployment_hooks.py`（`ENTRY_POINT_GROUP`，兼容旧版部署/放置钩子） | 0 |
| `multivac_rsi.devices` | `compute/devices.py`（`ENTRY_POINT_GROUP`，动态扩展设备规格） | 0 |
| `multivac_rsi.adapters` | `adapters.py`、`run_config.py`、`evaluation_execution.py` | 0 |
| `multivac_rsi.task_setups` | `run_config.py` | 2 |
| `multivac_rsi.task_evaluations` | `task_evaluation.py` 的 `ENTRY_POINT_GROUP` | 1（`layer`；评测都在 `plugins/` 下各自的发行包里） |
| `multivac_rsi.trainers` | `training_runtime.py` 的 `TRAINER_ENTRY_POINT_GROUP` | 0（3 条在 `multivac-rsi-trainers-builtin`） |
| `multivac_rsi.evaluation_adapters` | `evaluation_runtime.py` 的 `ADAPTER_GROUP` | 0（14 条在 `multivac-rsi-evals-frameworks`） |
| `multivac_rsi.driver_services` | `run_config.py` | 2 |
| `multivac_rsi.driver_bounds` | `driver_transport.py` | 2 |
| `multivac_rsi.monitor_reviews` | `monitor.py` 的 `MONITOR_REVIEW_GROUP` | 1 |
| `multivac_rsi.loop_operations` | `loop_runner.py` 的 `OPERATION_GROUP` | 1 |
| `multivac_rsi.harness_engines` | `harness_engine.py` 的 `ENTRY_POINT_GROUP` | 0 |
| `multivac_rsi.layer_activations` | `loop_operations/layer.py` 的 `ACTIVATION_GROUP` | 0 |
| `multivac_rsi.agent_profiles` | `agent_profiles.py` 的 `ENTRY_POINT_GROUP`（动态读取 `agent.profile` 预设扩展） | 0 |

**`pyproject.toml` 声明的 `multivac_rsi.*` 组：6 个**——`loop_operations`、
`task_setups`、`task_evaluations`、`monitor_reviews`、`driver_bounds`、
`driver_services`。装出来的 `src/multivac_rsi.egg-info/entry_points.txt` 里就是这 6 个
段名（外加 `console_scripts`）。

差的 11 个——`multivac_rsi.runtimes`、`multivac_rsi.backends`、`multivac_rsi.runtime_deployments`、`multivac_rsi.backend_deployments`、`multivac_rsi.devices`、`multivac_rsi.adapters`、`multivac_rsi.trainers`、
`multivac_rsi.evaluation_adapters`、`multivac_rsi.harness_engines`、`multivac_rsi.layer_activations`、`multivac_rsi.agent_profiles`——是**纯扩展点**：代码读它们，平台在里面什么都不发。

**评测插件不是平台的。** `multivac_rsi.task_evaluations` 里平台只发 `layer`（选择角色，不打分）；
GPQA、AIME、Harbor、AAR、ai4ai、求解器和框架适配器都是 `plugins/<dist>/` 下各自带
`pyproject.toml` 的发行包，平台和找第三方插件一样只经 entry point 找到它们。源码树里
`plugins/` 是一个位置（像 `site-packages`），不是一张表；快照里它们的元数据由
`multivac_rsi.snapshot_metadata` 一并生成。细节见[评测插件组](EVALUATION_PLUGIN_GROUPS.md) §7。

**上面那一列的 0 是"平台没往里发东西"，不是"没人读这个组"。** 这一点要说死，因为
它今天刚把人误导过一次：有人照着 `pyproject.toml` 的 0 得出 `multivac_rsi.adapters`
这个组不存在。它存在，而且是被读的——`multivac_rsi/adapters.py` 的
`AdapterRegistry.load_entry_points` 默认就按这个组名取，`evaluation_execution.py`
再按这个组名筛出选中的那几条。一个别的发行版往 `multivac_rsi.adapters` 里注册一个适配器，
今天就能被运行配置按名字选到，不需要改这个仓库一行代码——那正是这 4 个组的用途。
前两个是别的发行版注册自己的后端和适配器的地方；后两个各有一个具体理由。

### 为什么 harness 引擎在代码里声明，而那个组只能往上加

平台自己带的 harness 引擎声明在代码里，在 `src/multivac_rsi/harness_engine.py` 的
`BUILTIN_ENGINES`：`claude-code`、`codex`、`dsh`、`opencode`、`pi`。entry point 组
`multivac_rsi.harness_engines` 是**纯粹叠加**的——别的发行版用它装一个平台不带的引擎；
组里出现一个内置引擎已经占用的名字会被拒绝，所以把内置的也声明到
`pyproject.toml` 里，只会让 multivac_rsi 拒绝自己的元数据。

这条理由不是风格偏好，反过来做运行就起不来：**一个 entry point 组到不了 worker。**
平台要在两个地方解析 `agent.harness`，这两个地方都没有发行版元数据。

* 控制器跑的是 `git archive HEAD` 出来的快照，挂在 `PYTHONPATH` 上；
  `src/multivac_rsi.egg-info` 是 gitignore 的，所以 `git archive` 不会写它（它现在由
  `multivac_rsi.snapshot_metadata` 在 archive 之后生成进快照，见上一节；worker 那边
  的下一条不受影响，而那一条才是这个理由真正站住的地方）。
* worker 跑的是受保护的运行时包，它的成员必须全部落在 `src/multivac_rsi/` 之内
  （`src/multivac_rsi/protected_runtime.py`、`src/multivac_rsi/compute/runtime_install.py`），
  这个范围按设计就装不下 `src/multivac_rsi.egg-info/`。

只写在元数据里的表，就是永远到不了需要它的代码的表。写在模块里的表跟着模块走。
这件事错过一次，结果是**每一次运行都在第一行就停下**，报
`ValueError: unknown harness`。

`python -m multivac_rsi.harness_engine` 打印整个注册表，以及每个引擎需要什么。

### 快照里的发行版元数据是**生成的**，不是写进去的

`src/multivac_rsi.egg-info` 是构建产物，在 `.gitignore` 里，所以 `git archive` 不会写它。
控制器跑的是 `git archive HEAD` 展开出来的快照、挂在 `PYTHONPATH` 上，于是
`importlib.metadata` 在控制器正在跑的那棵树里**找不到 multivac_rsi 这个发行版**，上面
那张表里每一个"被读的组"都解析出 0 条，启动在第一道检查上就停：

```
ValueError: plugin selection requires exactly one multivac_rsi.task_setups:configured; found 0
```

这不是推演。本部署 snapshots 根下 130 个 `platform-snapshot-*` 目录里，**只有一个**
带着 `src/multivac_rsi.egg-info`，是手工写进去的；最近每一次成功的运行都是跑在那一棵树上。
（那个目录里一共 365 个条目，其余是别的东西；数快照要按 `platform-snapshot-*` 数，
`ls | wc -l` 得到的 365 不是快照数。）
`verify_snapshot` 后来学会了拒绝这种快照——拒得对，因为控制器当时跑的树不是它上报的
那个 commit——但**没有东西接替它**，结果是新归档出来的快照一个运行都启动不了。

现在由 `multivac_rsi.snapshot_metadata` 生成它：读快照自己的 `pyproject.toml`，写出
`PKG-INFO`、`entry_points.txt`、`top_level.txt` 三个文件，在 `chmod -R a-w` 之前。
本仓库上它生成的 `entry_points.txt` 与 setuptools 自己写的**逐字节相同**。

**"生成的"和"手工写的"怎么分得开。** 分界线是：生成的字节是 commit 的函数，可以
任何时候重算一遍再比；手工写的不行。所以 `verify_snapshot` 不再把这个目录当成
"多出来的文件"，而是从快照自己的 `pyproject.toml` 重算期望字节并逐一比对：

- 字节相同 → 这就是生成的那一份，通过。
- 字节不同，或这个目录下出现了别的文件 → 和任何其他改动一样被报出来、拒绝启动。
  手工掺进去的那一份正是这样被拒的（它还带着 `requires.txt` 和
  `dependency_links.txt`，`PKG-INFO` 也不是生成的那一份）。顺带，这一条还能抓住
  "元数据和它旁边的源码对不上"——以前没有任何检查能看见这件事。
- 文件**缺失**不算错：早于这个机制归档的快照一个都没有，拒绝它们只是把阻塞挪个
  位置而不是解除，所以那种快照是在原地补齐（`complete_metadata`），而且是在
  `verify_snapshot` 已经逐字节证明了每一个归档路径之后才补。

要说准的一点：这保证的是"这棵树 = 那个 commit ＋ 那个 commit 生成的元数据"，不是
"没有人碰过它"。一个与生成字节完全相同的文件**就是**生成的那一份，谁写的都一样；
对一份可以重算的产物，后者既不可得也不需要。

### 那么这些表到底该在元数据里，还是该像 harness 引擎那样写进代码？

**结论：代码表是终点，快照元数据是桥。** 现在走的是桥，因为五个验证运行卡在这上面。

下一节那条"一个 entry point 组到不了 worker"的理由有两条腿，上面这个改动只拆掉了
其中一条，而且只拆了一半：

* **控制器那条腿没了。** 快照现在带着生成的元数据，控制器能解析 entry point 了。
* **worker 那条腿还在，而且生成元数据永远治不了它。** 受保护的运行时包的成员必须
  全部落在 `src/<包>/` 之内（`multivac_rsi` 或插件自己的包），这个范围按设计装不下 `*.egg-info/`。
  所以 worker 上的评测适配器不靠 entry point：控制器解析出 `module:attr` 交给 worker，
  代码随运行时一起按摘要传过去。

所以：凡是 **worker 必须自己解析**的组，元数据无论怎么生成都到不了，只能是代码表——
`harness_engine.BUILTIN_ENGINES` 就是这么来的，它那段注释里的理由一个字都不用改。
凡是**只有控制器解析**的组（`task_setups`、`task_evaluations`、`driver_services`、
`driver_bounds`、`monitor_reviews`、`loop_operations`），生成的元数据现在够用。

但"够用"不等于"对"。把这六个组也做成 `harness_engine` 的形状——**平台自己的条目声明在
代码里，组仍然叠加读取**给别的发行版注册——能同时拿到两样东西：表跟着模块走，
扩展点还在。那之后 `pyproject.toml` 在这些组里什么都不发，快照不需要为平台自己的
插件生成任何元数据，`verify_snapshot` 可以回到"纯粹是一个 git archive"，上面那一整
节的例外和它要维护的正确性也随之消失。只写在元数据里的表，是永远到不了需要它的代码
的表；而一个例外，是一个要一直保持正确的面。

**为什么这次没有直接做。** 它不难但很宽：六个组、二十三个条目，以及每一个读它们的
地方（`task_evaluation.ENTRY_POINT_GROUP`、`monitor.MONITOR_REVIEW_GROUP`、
`loop_runner.OPERATION_GROUP`、`driver_transport`、`run_config`）。其中
`task_evaluations` 的 `[scorer]` / `[selection]` 角色现在是搭 entry point 文法的
`EntryPoint.extras` 便车的，换成代码表就得先给角色找一个代码里的等价写法。这些都
不是在一个发布阻塞上该顺手做的事——那样做出来的是第二个阻塞。要做它的时候，这一节
就是它的理由。

这个便车还留着一个洞，它要和这件事一起被收掉，所以写在那一边：角色检查最终归结为
类上的一个 `selection_free` 声明，于是一个注册成 `[scorer]`、而 `bind()` 其实什么
都没注册的插件会通过检查。今天这个洞是空的（九条里八条 `[scorer]` 都真的注册了
东西），但那是**审出来的，不是由一条常设测试守住的**——见
[已知问题](KNOWN_ISSUES.md)第 8 条。

### `multivac_rsi.layer_activations` 是层算法自己的组

它是 `multivac_rsi.loop_operations.layer` 这个算法对象在自己的两个内置策略之外再解析
激活策略用的组，平台的 `pyproject.toml` 从来没有声明过它，现在也不声明。它和
`multivac_rsi.harness_engines` 一样是叠加读取——给某个发行版提供的策略用。它不是平台的
选择点，所以它也不构成第四类注册。

### Observation Channel Extension Groups (`observation_sources`, `observation_deliveries`, `observation_transforms`)

`src/multivac_rsi/observation/` keeps its security kernel (`roles`, `sealing`, `capabilities`, `plan`, `derived`) and zero-dependency built-ins (`workspace_files`/`environment_step`/`instance_files`; `workspace_file`/`step_request`/`session_inline`; `identity` transform; PNG/JPEG/WebP, WAV/FLAC/MP3/OGG, MP4/WebM/MKV sniffers) in core so core-only installs work with zero plugins.

Three pure-extension entry-point groups (undeclared in the root `pyproject.toml`, auto-discovered dynamically via `plugin_reference.installed(...)` and `snapshot_metadata.py`) allow external or workspace distributions to extend observation sources, media sniffers/deliveries, and transforms fail-closed (refusing core shadowing, duplicate entry-point names, and non-conforming objects):

- `multivac_rsi.observation_sources` (`ObservationSourcePlugin`): registers custom source origins (`origin`, `modalities`, `requires_paths`, optional `validate_source(raw, label)` without overriding `id`/`modality`/`origin`/`visible_to`/`paths`).
- `multivac_rsi.observation_deliveries` (`ObservationMediaSnifferPlugin` / `ObservationDeliveryPlugin`): registers bounded-prefix (`<=256B`) media sniffers/media types or custom channel deliveries while core retains non-bypassable enforcement of `sealing.refuse_sealed()`, symlink refusal, single-channel claim, and budgets.
- `multivac_rsi.observation_transforms` (`Transform`): registers channel transforms validated at declaration time (`declared_transform()`) and executed during workspace indexing (`index_observations()`) with `PROVENANCE_FIELDS` (`transform`, `definition_sha256`, `input_sha256`) and mandatory output sealing checks.

The task-neutral reference plugin distribution `plugins/multivac-rsi-observation-builtin` registers `artifact_files` (`observation_sources`), `audio_opus` and `video_quicktime` (`observation_deliveries`), and `text_excerpt` and `video_keyframes` (`observation_transforms`).
