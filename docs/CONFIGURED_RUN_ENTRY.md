# 配置启动入口

> 当前版本不保留旧Host研究循环或旧实验格式兼容。只绑定显式现代评测接口；
> resume manifest和Broker状态使用v2。旧launcher、旧policy和历史collector已删除。

RunIntent和EvaluationConfig也只接受`agent_owned`，省略ownership时默认该值；
旧Host模式和agent_source_loop_host_replay在读取配置时拒绝。Task Package未显式
给出RunIntent时，编译器同样使用Agent ownership，不再先生成Host模式后等启动拒绝。

`multivac-rsi-run <config.json>` 把已有 Task Package、算力后端、配置评测器、Monitor 和真实 Harness 进程装配起来。Host 初始化一次；样本、源码、执行请求、评测请求与后续研究 prompt 由 Agent 产生。

入口支持显式 `local_process` 和 `compute_worker` transport。本地进程仅支持 `dev-open`，与 Host 共用文件系统；不能用作管理凭据隔离或私有测试集保护证据。Compute worker 的隔离、网络和挂载由所选后端与 TaskSpec 决定；选择这个 transport 本身不提供隔离保证。不会将未知 transport 降级成本地进程。

`--check` 只做配置、任务包与插件发现检查，不导入插件。可显式使用
`--check-plugins`，导入所选 TaskSetup/DriverService factory 并绑定配置关键字
参数，检查缺失和未知字段；不调用构造器、Hook、后端或模型。正常启动也在创建
算力后端之前执行这个参数检查。插件需提供可检查签名；接受`**kwargs`的插件
自行校验扩展字段。此检查不覆盖参数值语义、资产内容和实际环境能力。
安装的插件属于受信任代码，模块导入应无资源或网络操作。

`--check-plugins` 通过的意思是"这个运行能跑完"，不只是"配置能加载"（`multivac_rsi.launch_readiness`，
结果写在检查输出的 `launch_readiness` 里）。在任何租约之前，它还会拒绝：

* **控制器环境缺凭据**：插件可以声明它从控制器环境读的变量——实现
  `required_environment()`，返回变量名列表（Harbor 返回 `credential_files` 里路径为 `null`
  的项，AAR 返回 monitor 与 judge 的 key 变量——transport 只计量、key 仍从控制器环境读）；`agent.driver.api_key_env`
  也算。缺失或为空即拒绝，报错只列变量名和声明它的插件，从不打印值。
  这个钩子对运行选中的每一类插件都是同一个形状：评测插件、TaskSetup、DriverService。
  前两者在检查时已经构造出实例，DriverService 按设计在启动前不构造，所以它的声明要写成
  `classmethod`（或 `staticmethod`）——写成普通方法会被当作插件缺陷拒绝，并说明该怎么写。
* **产出与评测对不上**：运行配了 `training` 时，评测 gate 目标的 `candidate_kind`
  必须在训练库声明的产出种类里，否则 `train.evaluate` 会拒绝每一个训练出的候选。
  训练库名本身也在这里解析，写错的库名在检查时就失败。
* **没有任何环节能产出评测要的候选**（上一条的反方向）：评测插件可以声明候选从哪来——
  `required_candidate_producer()`，返回 `training_service`（只收运行自己训练服务的产出，
  Harbor 与 GPQA 的 `candidate_source`）、`agent`（Agent 在自己工作区里训）或 `evaluation`
  （插件自己训它所评的东西，AAR）。声明了 `training_service` 而运行没配 `training` 即拒绝。
  此外，gate 的 `candidate_kind` 属于只有训练才产出的种类（`weights`、`final_model`）而
  运行既没有 training、评测插件也没声明自己的租约、Agent 又没有任何可以持卡的可申请角色
  （任务包的 `agent_requestable` 与各角色 `max_gpu`）时，同样拒绝——否则运行会跑到预算用尽、
  gate 无候选可评。
* **GPU 预算装不下配置自己的租约**：整段会话常驻的租约（托管 Driver 服务）加上按需租约
  （训练、推理）同时所需的卡数超过 `max_concurrent_gpus`，或单个租约超过
  `max_gpu_per_lease`。评测插件自己要的租约也计入——`required_gpu_leases()` 返回
  `{"gpu", "role", "label"}`（Harbor 的 `serve.gpu` 是 deploy 租约，framework group 的
  `execution: compute` 与 AAR 的原生合成各是一个 heval 租约，AI4AI 返回它配置里的 replay 租约），
  因为这些卡数只在插件的选项里、`prepare` 之前看不到。网关的两个例外在这里照样成立
  （单个 1 卡 heval 可以越过上限一卡、`deploy` 交接给 `deploy` 可以同时持两卡），
  `max_concurrent_eval_gpus` 则是评测自己的一档上限，与工作租约互不相抵。
  平台上限 `PLATFORM_MAX_CONCURRENT_GPUS = 8` 来自用户 11-19 的规则「每个运行最多八张单卡」，
  是平台对单个运行的上限，不是站点值：任务包或运行声明的 `max_concurrent_gpus` 超过它，
  在读预算时就拒绝（check-only 失败）；heval 越过上限一卡的例外也到它为止。
  报错说明这个上限是任务包声明的（只能收紧，要改任务包或
  `extra.budget_ceilings`）还是可以在 `overrides.budget` 里改。
  评测插件同时跑 N 个评测（`max_parallel_evaluations`，Harbor 与 checked-plan-harness）时，
  它声明的每个租约要 N 份；网关的两个例外都只给单个租约，N > 1 时都不适用。
* **同时在用的租约数超过 `max_concurrent_leases`**：网关不分卡数，数所有在用的租约，超了就
  拒（"max concurrent leases (N) reached"），0 卡租约也算。检查数的是：整段会话常驻的
  租约（`agent.worker` 时 Agent 自己的 worker 租约、托管 Driver 服务）加上
  N × 一个评测同时持有的租约（插件 `required_gpu_leases()` 的声明，`gpu` 可以是 0，比如
  checked-plan-harness 会话用的 env 租约）；每个按需租约（训练、推理）也要能在常驻租约之外
  再起一个。按需租约不与评测相加——配置没说它们会重叠，与 GPU 那一项一致；Agent 自己申请
  的租约是它自己的选择，不计；没有 Agent 的运行（评测插件 `agentless`，比如 score_only 的 framework
  group）不起会话，也就没有这两个常驻租约。拒绝信息逐项写出各占几个，结果在 `launch_readiness.leases`。

上面两项拒绝的都是"跑不完"：常驻租约旁边每次再加一样东西。网关却是把所有在用的租约加在一起
算的，所以检查还把最坏情况全部加总（`launch_readiness.worst_case`），超过上限时**告警、不拒绝**
（`launch_readiness.warnings`）——几样东西会不会真的重叠，取决于 Agent 怎么排，到时网关拒的是
越线的那一个租约，Agent 自己的请求按可重试拒绝。加总的各项：

* 整段会话常驻的租约（Agent 的 worker 租约、托管 Driver）；
* `training.max_parallel` 个训练租约，每个按配置里最大的训练库算卡数；
* `inference.max_parallel` 个推理租约，每个按配置里最大的推理库算卡数；
* N × 一个评测声明的租约（`max_parallel_evaluations`）。

GPU 与 `max_concurrent_gpus` 比；设了 `max_concurrent_eval_gpus` 时 heval 单独与它比。网关
"单个 1 卡 heval 越过上限一卡"的例外**不算**：网关只在 heval 是最后一个请求时才放行，最坏情况下
任何一个租约都可能是最后申请的，heval 之后再来的训练租约照样在 `max_concurrent_gpus` 处被拒。
租约数与 `max_concurrent_leases` 比。托管 Driver 每代只算一份：自迭代的每一代是一次独立的运行，
上一代的 Driver 在下一代启动前就关掉了。但权重类评测（`harbor_weights`、`rsibench_gpqa_weights`）
给每个候选再申请一个 deploy 租约，与 Driver 同时在；它按评测声明的租约计入。网关的 deploy 交接
例外（上限抬到 `max(max_concurrent_gpus, 2)`）和拒绝那一项一样算：只在加总里持卡的恰好是常驻的
1 卡 deploy 加一个 1 卡 deploy、且运行有 `rsi_id`（自迭代运行）时才抬。没有 Agent 的运行不持有
托管 Driver，GPU 和租约两项检查都不算它。
**没有上限的那一维**是 Agent 自己申请的持卡租约（任务包 `agent_requestable` 里 `max_gpu` > 0 的
角色）：配置里除了这两个上限没有别的东西限制它们，所以不加总；运行自己的租约也要卡时，
单独告警说它们会互相挤占。没有 Agent 的运行只加总评测。
`launch_example.py --check-only` 的摘要把这些告警放在 `check_warnings`，`scripts/check_examples.py`
的每一行放在 `warnings`；检查通过时它们照样出现。

所有这类拒绝一次报全，在检查输出里是 `refusal`。其他失败时，平台或插件代码自己写的报错
文本放在 `error`（附 `error_raised_in`），按控制器持有的**真实密钥值**脱敏
（启动器标记的凭据变量、插件声明的变量、以及名字像 KEY/TOKEN/SECRET/PASSWORD 的变量），
运行期失败同样写进 `control/runtime_failure.json`、`run_aborted` 轨迹行和
`control/result.json` 的 `failure_error`；第三方库或来历不明的异常文本仍然不记录
（`multivac_rsi.failure_text`）。

## 本地开源库示例

安装平台后，先检查配置：

```bash
multivac-rsi-run examples/run_configs/library_arc_cpu.json --check
```

未安装 console script 时可用 `python -m multivac_rsi.run_config ...`。`--check` 检查配置、任务包与插件名称，不导入第三方插件、不申请算力、不解析密钥，也不证明模型服务或 evaluator 环境可用。

示例通过原生 EleutherAI lm-evaluation-harness CLI 评测完整 `final_model`，ARC Easy test 两题、seed23；Agent 合成数据并执行两次训练后评测。控制模型来自用户自己的 OpenAI-compatible serve，与被训练的 `sshleifer/tiny-gpt2` 分开。

实际运行前：

1. 准备 DSH Harness 及 evaluator 环境，按 `examples/task_packages/library_arc_cpu/requirements-evaluator.txt` 安装直接依赖。示例 evaluator 默认使用启动进程的 Python；独立环境可在 Task Package 的 `evaluator_runtime.python` 填入明确路径。
2. 将配置中的 `driver.base_url/model` 改为可用服务；driver 也可用 `kind=openai_compatible` 接远程 API。两类服务使用同一 Agent Runtime。设置 `RSI_DRIVER_KEY`；无认证的本地兼容服务也需为 DSH 提供其接受的占位值。
3. 指定新 `run_dir`，运行同一命令且去掉 `--check`。配置路径均相对于配置文件；backend options 支持 `{run_dir}`、`{config_dir}`。

样例 fingerprint 是 LF 规范化的直接依赖文件 SHA256，标识声明的依赖；不保证本机已安装这些版本，也不是完整传递依赖锁或镜像摘要。部署者应核查并记录实际环境。当前新样例仅通过配置检查；历史真实 ARC 库/Agent 证据是另一条运行记录，不能替代这份配置的实际模型验证。

## 用户自有算力和 evaluator

配套的可安装算力插件、任务生成器和操作步骤见
[`examples/plugins/user_process/README.md`](../examples/plugins/user_process/README.md)。
它与 json_accuracy 评测插件共同生成统一启动配置；用户指定自己的 Python、
工作目录和 driver，研究 solver 与候选留给 Agent。这个 CPU 示例只声明
dev-open 能力，不表示它能保护私有评测材料。

DSH 可以通过 `agent.env.RSI_DSH_ESCALATION_FIELDS` 选择 `native`（默认）
或 `disabled`。禁用模式在 Agent scope 中隐藏 SDK 原生工具的
`sandbox_permissions` 和配对的 `justification`，并拒绝夹带这些字段的调用。
正常调用仍交给原 SDK 执行器；不会修改权限预设、文件系统、网络或沙箱策略。
这适用于部署不提供逐次权限升级的工具接口，不提供额外隔离能力，也不会
让缺少沙箱后端的 `workspace-write` 请求变成不受限执行。

在自己的 Python 包中声明 entry point：

```toml
[project.entry-points."multivac_rsi.backends"]
my-cluster = "my_package.compute:backend_factory"

[project.entry-points."multivac_rsi.adapters"]
"evaluation_backend/my-evaluator" = "my_package.evaluation:backend_factory"
```

运行配置显式选择 `plugins.compute=["my-cluster"]`、`plugins.adapters=["evaluation_backend/my-evaluator"]`，`compute.backend` 选择 `my-cluster`，Task Package 的 target.adapter 选择 `my-evaluator`。backend factory 接收 `compute.options`；evaluator factory 接收目标配置。两者分别实现已有 ComputeBackend 和 Evaluation Backend 契约。只有列出的已安装 entry point 会导入，缺失或歧义名称在导入前失败，算力插件不能覆盖内置后台名称。`AdapterRegistry` 的 Python 接入方式仍可用于需要 Host 上下文的任务插件。

密钥只通过 `driver.api_key_env` 引用运行进程环境，不写进 `agent.env` 或配置快照。Host 在 `control/run_config.json` 保存启动选择，RunIntent 继续承载任务权威配置；此快照不等同于硬权限控制。

DSH 的文件工具组合可通过 `agent.env.RSI_DSH_FILE_TOOLS` 配置：默认 `native` 使用 SDK 原生文件工具；`shell` 通过 SDK loader 关闭 `tool-fs`，由 Agent 自行使用 shell 读写文件；`shell_with_read` 保留 `read` 与 `read_image`，对每个 agent 移除并拒绝 `write`/`edit`（写文件走 shell）。`shell`/`shell_with_read` 适用于不支持跨目录链接/重命名发布的环境，例如 Landlock ABI 1。在 ABI 1 下只有 `shell_with_read` 能把图像送到模型（`native` 的 `read_image` 也因跨目录硬链接失败）；`shell` 没有图像工具，带图像观测通道的运行会在预检时被拒绝。见 [image input](IMAGE_INPUT.md#dsh-under-the-lease-boundary)。它不改变运行时文件权限、任务目标、候选验证、评测协议或续跑要求。原生 search 工具与平台 Gate 仍可用；不要将这个配置视为修复所有原生文件工具。未知值或运行中被修改的配置补丁会拒绝执行。工具组合适配针对已核验的 `deepseek-harness-sdk==0.1.5rc1`，实际部署还应验证模型收到的工具列表及保护边界内的文件操作。

`agent.env.RSI_DSH_GATE_TOOLS=evaluation` 可选启用 DSH 原生 `rsi_eval_*` 工具，覆盖任务视图、提交、状态、等待、反馈和最终选择；默认 `none` 保留 CLI 路径。这些工具转发已有 `eval.*` 请求，不代选研究方案或直接执行评分。必须配合 worker 的 `unix_relay`；适配器只读取本地 Unix 地址，上游身份由 relay 绑定，调用者不能覆盖 `op` 或 `gate_token`。模型收到的参数仍由 Gate、Broker 和所选后端按任务权威配置验证。观察超时或取消本地连接不等于取消已经接受的评测；使用明确的评测取消操作并读取后端状态。原生插件及配置摘要随冻结平台快照保存。

公开进度投影的标准路径为候选工作区根目录的 `.rsi_iteration_status.json`，通过同目录原子替换发布。旧进度镜像已删除；只发布这个标准路径。进度文件是观察投影，次数、预算和最终选择仍以控制面及 Gate 为准；配置运行不会用 Agent 可修改的文件替代权威状态。投影不可用时 Monitor 记录可用性和错误类型，避免将一次已完成评分反复计入历史。

## 运行级 placement

一个 run 通过不止一个算力规格租单元:顶层 `compute`、评测的 `evaluator_compute`、
OSWorld 的 `container_compute`、ai4ai 的 `formal_compute`,分层时还有下层 run
(`base_config`)自己的一套。它们互不继承,所以"避开某些节点""记到某个池子"以前要在每个
规格里各写一遍,漏一处那个单元就落回坏节点或别的池子。现在在运行配置顶层写一次:

```json
"placement": {
  "charged_group": "{site:cpu_charged_group}",
  "namespace": "{site:cpu_namespace}",
  "ssh_namespace": "{site:cpu_namespace}",
  "avoid_nodes": "{site:rjob_avoid_nodes}",
  "avoid_node_tag": "node/{node}"
}
```

每个 rjob 系单元(`rjob`、`rjob-container`、`rjob-gpu-render`)继承它自己没写的字段。优先级是
**单元 > run > site 默认**:单元自己的 option 总是赢,run 的 placement 补单元没说的,
site profile 的 `rjob_*` 值(`scripts/launch_example.py` 绑定)只补两者都没说的。
`avoid_nodes`(逗号分隔或列表)变成单元的 `--negative-tags=` 提交参数,单元自己已写
`--negative-tags` 时不动。内联的下层 run 继承上层的 placement,下层自己的 `placement`
逐字段优先;以路径给出的下层 run 由层插件在启动时作为补丁传下去。`base_patch` 等合并补丁
不是单元,在它所补的 run 加载时再继承。字段:`charged_group`、`namespace`、
`ssh_namespace`、`private_machine`、`gpu_charged_group`、`gpu_namespace`、
`gpu_ssh_namespace`、`gpu_private_machine`、`avoid_node_tag`、`avoid_nodes`、`placement_timeout_s`
(见下文"放置超时");未知字段在加载时拒绝。
实现见 `src/multivac_rsi/placement.py`,`control/run_config.json` 记录实际生效的 placement。

**池子是一个整体,并按卡数分开,和 rjob 设备自己的配额一致。** rjob 设备把 0 卡租约记到
`charged_group`/`namespace`/`private_machine`(ssh 用 `ssh_namespace`),把有卡租约记到各自的
`gpu_*` 对应字段,没写对应字段时回退到 0 卡的值。由此两条规则:

- 配额目标(组、namespace、private machine)按整块继承,两侧各自一块:单元写了
  `charged_group`/`namespace`/`private_machine` 中任何一个,这三个都算它自己的,`gpu_*` 三个同理
  (自己写了 GPU 组的单元不会拿到 run 的 CPU namespace)。ssh namespace 是 namespace 的
  ssh 主体,所以单元只在跑在 run 的 `namespace`(`gpu_namespace`)里时才继承 run 的
  `ssh_namespace`(`gpu_ssh_namespace`)。
- run 的 0 卡字段只到达单元的 0 卡侧。单元从 run 拿到的每个 0 卡字段连同取到的值记在
  `placement_zero_card_only`;`scripts/launch_example.py` 绑定 site 时在
  `placement_carded_fallback` 里补上"没有 run placement 时这个字段本来的值"(site 的
  `rjob_*` 值,否则设备默认值)。rjob 设备让会回退到这些字段的有卡租约改用后者,即原来的池子;
  没有这个值(不经 site 绑定加载的配置)就拒绝该租约并点名字段,从不静默挪池。被记录的字段之后
  若被改成别的值(例如下层 run 的 `base_patch` 写了单元自己的池子),它就重新算单元自己的。

例:`rjob_cpu_shared_pool` 套到 `ai4ai_dpo_configured` 上,`formal_compute` 的 0 卡侧进
CPU 池,训练/打分的 1 卡租约仍记到 site 的池子。要让 run 的有卡租约进某个池子,显式写
`gpu_charged_group`(以及需要时 `gpu_namespace`、`gpu_ssh_namespace`、`gpu_private_machine`)。

### 放置超时(`placement_timeout_s`)

租约在调度器队列里(`BackendState.PENDING`)等待放置的时间有上限,默认 **1800 秒**;有卡角色
(`train`、`infer`、`worker`、`heval`)默认 **7200 秒**(`GPU_ROLE_PLACEMENT_TIMEOUT_S`,评测打分原来就等 7200 秒)
(`multivac_rsi.compute.gateway.DEFAULT_PLACEMENT_TIMEOUT_S`,原来是一天;11-16 一个 AIME26 run 的
Agent 租约被配额拒绝 60390 秒,控制端一直轮询)。超时后网关:先读调度器最后一条原因
(rjob 设备读 `rjob events <job>`),再停掉作业并确认释放,租约记 FAILED(不计费、不换新租约重试,
新提交会在同一个队列里等),账本记 `placement timeout` 注记;run 以 **`stop: placement_timeout`**
结束,`monitor_result.json`、`runtime_failure.json` 和轨迹里的 `placement_timeout` 条目写明
租约、角色、卡数、已等秒数、上限、调度器原因和释放是否确认(`release_confirmed`)。
Host 自己等待的评测租约超时也一样结束 run;评测分类为 `infrastructure` 且 `retryable: false`。

值是秒数,或按租约角色给秒数并用 `default` 兜底;`0` 关闭:

```json
"placement": {"placement_timeout_s": {"default": 1800, "train": 7200, "heval": 7200}}
```

优先级 **单元 > run > site > 平台默认**,和其它 placement 字段一样:单元自己的
`options.placement_timeout_s` 整块优先(写了就全部算它自己的);run 的 `placement` 段补没写的单元;
再往下是 run 的 `task_setup.options.overrides.placement_timeout_s`(旧名 `queue_timeout_s`,
单个秒数),然后是 site profile 的 `placement_timeout_s`,最后是默认值。同一层里没点名的角色用该层的
`default`,该层没有 `default` 才落到下一层。和其它字段不同,它对所有后端生效(不只 rjob 系):
`ComputeBackendResolver` 在构造后端前把它从 options 里取走交给网关。0 卡(CPU)和有卡(GPU)
租约都受它约束。

`examples/config_fragments/rjob_avoid_nodes.json`、`rjob_avoid_failed_nodes.json`、
`rjob_cpu_shared_pool.json` 现在只写这一段;原来按 run 形状分出的 `*_layer`、`*_osworld`
变体已删除,`replacements.json` 指向它们的替代。

## Compute worker 与任务准备插件

`examples/run_configs/rsibench_gpqa_configured.json` 展示相同入口如何启动远端 GPQA（其余四项任务同理，见 `examples/run_configs/README.md`）。用 `scripts/launch_example.py <example> <run_id>` 绑定站点（默认读本机的 `$XDG_CONFIG_HOME/multivac-rsi/site.json`，要指定别的才加 `--site <路径>`）：它填写新 `run_dir`、可从 worker 到达的 `gate.advertise_host` 与站点资产位置。该示例面向现有 H 集群环境；不是任意机器都可运行的默认配置。控制端启动命令仍是 `multivac-rsi-run config.json`。

`--patch startup_node` 让运行记录启动节点，`--from-node SOURCE_RUN_ID` 从已记录的节点开始新运行（`docs/RUN_NODES.md`）。站点的 `storage` 上限会写入运行配置，可用空间低于下限时拒绝启动（`docs/STORAGE.md`）。

H 集群当前目录约定为 `/mnt/shared-storage-user/account/rsi/source/` 保存源码及原始资产，`/mnt/shared-storage-user/account/rsi/runs/` 保存实验。每次运行选一个全新的 `runs/<run-id>`。样例的 `compute.options.rsi_host_root` 使用 `{run_dir}`，使 rjob worker 的共享目录也创建在本次运行内；`transfer_temp_root` 使用 `{run_dir}/transfer_temp`。rjob 适配器从配置的 Host GPFS 路径生成同一目录的 mount URI；其他 GPFS 映射可显式配置 `rsi_gpfs_prefix`。准备实验时不要复用旧 `run_dir`，也不要把运行输出写入 `source/`。

若希望启动配置和控制进程日志也直接放进本次运行目录，可先在新目录放置 `launch.json`，以及 `controller.stdout.log`、`controller.stderr.log` 两个日志文件，再以 `multivac-rsi-run <run_dir>/launch.json` 启动。平台只允许这三种预置文件；发现预算账本、权威快照、workspace 或其他先前状态时拒绝重启，避免重置旧运行。Agent worker 实际只挂载后端新建的 `run_dir/rsi-*` 子目录，看不到同级的控制日志和私有评测目录。

Agent 的 `worker.image` 显式使用 digest pin；`resources` 只接受 CPU、内存、磁盘，初始研究 Agent worker 保持零 GPU。训练资源由 Agent 通过 Gate 另外申请。`python` 是 worker 中的解释器名称或路径；不会默认复制控制端解释器。`runtime_source_root` 可选，指定包含 `src/multivac_rsi` 的已审核源码，由现有平台运行时传输机制校验并安装。没有设置时使用镜像中的平台版本，部署者须确认版本兼容。

`gate.listen` 接受端口 0，由系统分配实际端口；`advertise_host` 必须是 worker 可到达的控制端地址。TCP Gate 令牌在本次进程内生成，通过执行通道传给 worker，不写入启动快照。它属于 Agent 平台访问身份；调度器凭据留在后端。控制端不依赖 Unix socket。当前 TCP 没有 TLS，应使用受信网络或由部署环境提供加密通道。

`worker.tool_gate_transport` 选择工具怎样访问 Gate，默认 `unix_relay`。worker runner 在本机打开私有 Unix socket，转发进程在内存中持有上游的 Agent 令牌；shell 工具只继承 socket 地址，不需要令牌变量，也不需把令牌写入 wrapper 或 shell profile。所有调用仍进入同一个 Host Gate 的授权、预算与 Monitor 路径；转发不主动发起任何研究操作，并保留交互协议。显式 `direct` 沿用工具直接访问 TCP 的旧方式，要求 Harness 正确传递令牌。未知方式或缺少 Unix socket 能力时拒绝进入 Harness，不自动降级。Unix socket 的目录/节点权限分别为 0700/0600；这与 worker 内的用户身份隔离能力是两件事。

DSH 的实际 subprocess 层会删除继承变量名含 KEY/PASSWORD/SECRET/TOKEN 的值，因而只验证 SDK 进程收到令牌不足以证明 shell 接通。转发已有真实 DSH SDK 的纯基础设施测试：脚本 driver 返回一次 shell 工具调用，工具不持有 Gate/模型令牌，完成一次经认证的测试 Gate `ping`。此证据只验证工具接入，不证明真实模型自主研究或五轮复现。当前已经运行的 Gemini 会话继续使用其原配置和 Agent 自行生成的 wrapper，不在运行中替换平台代码。

已安装 DSH SDK/runtime 的 Unix 环境可运行 `python scripts/probe_dsh_gate_transport.py /tmp/my-new-gate-probe`；路径必须全新且足够短以容纳 Unix socket。该工具使用脚本 HTTP driver 和独立测试 Host，输出 `probe_receipt.json`。它用独立 HOME 和 shell 启动环境，防止既有研究 Agent 的 shell profile 污染测试。安装了 SDK 不代表此检查必然通过，配置检查也不会自动执行它。

任务准备代码通过已安装 entry point 接入：

```toml
[project.entry-points."multivac_rsi.task_setups"]
my-task = "my_package.setup:setup_factory"
```

配置选择 `task_setup.plugin="my-task"`，`task_setup.options` 传给 factory；不接受任意 Python 导入路径。插件实现 `TaskSetup`：

1. `prepare_package(package)` 返回最终任务包，发生在权威配置冻结前。
2. `prepare_agent(host, package)` 返回只含 Agent 可见资产的 staging 目录。本地 transport 必须直接准备 `host.workspace`。
3. `bind_worker(host, package, compute, lease)` 在 worker 就绪后、Agent 进程启动前绑定固定 evaluator、引用模型与候选空间。使用 `evaluation_binding="worker_ready"` 时，Host 延迟创建 Broker；插件必须完成绑定，否则拒绝启动 Agent。普通任务可声明 `"startup"`。
4. `close(host)` 回收插件自己的资源；初始化失败时 host 可能为 None。平台另负责 Host 与 worker 租约的关闭。

插件可额外实现 `finalize(host, package, report)`，在 Agent 返回会话报告后执行启动前确定的固定收尾协议，返回含布尔 `ok` 的报告。它不能替 Agent 选择候选或编排下一轮研究。初始化或 transport 抛出异常时不会执行 finalize；`close` 仍负责清理。收尾失败使总报告失败，即使 Agent 本身正常退出。未实现该方法的现有插件保持原行为。

受信任任务插件通过 `host.evaluation_session()` 读取已绑定的 Broker，未绑定时返回 `None`。`broker.selected_attempt_id` 是只读选择状态；`selected_payload_path()` 只返回 Agent 已经通过 `request_final` 选择的候选，没有选择时明确失败，不隐式选择最近一次评测。该 Host 服务不属于 Agent RPC 接口，不能把 Broker 或其私有信息投影给 Agent。

最终选择必须显式提供`attempt_id`，CLI的`--attempt-id`为必填；Broker不再默认
选择最近一次评测。`eval.status`提供安全的`selected_attempt_id`，不会因此把反馈
标为已读。尝试次数上限限制新评测提交；Agent可以按自己写出的continuation
继续比较反馈和选择最终候选，不允许新增评测。达到次数上限且已读反馈、已选择
候选后会话收尾；主动停止但没有选择时返回`selection_missing`。时间/总预算截止
仍然严格终止会话，Runner不会把没有选择的超时会话报告为成功。Host不填补缺失
的续轮指令，也不挑选候选。

这些是可信控制端插件，不是 Agent 可改脚本。插件只做固定环境准备和协议绑定，不主动评分或编排研究下一轮。GPQA 插件的公开模型复制、trainer、共享挂载和评分器绑定已从旧 launcher 迁出；旧脚本已删除。该插件当前要求 rjob 分配的共享 RSI 目录，换物理环境需替换/适配任务准备插件。其他远端任务也须确保 evaluator 使用同一冻结候选来源；默认 staging 并不会自动把远端写入同步回 Host workspace。

本示例沿用 Gemini 3.8 Flash driver，与 MiniCPM target 分开。用户本地 serve 可以通过 `driver.kind/base_url/model` 替换，且无需改 worker 生命周期；可达性和实际工具调用能力仍需实跑验证。代理通过 `agent.env` 显式配置，不从 Host 的环境自动继承。示例没有实际调用模型，配置检查不证明五轮研究闭环。

`driver.api_key_env` 指控制端的凭据来源变量。配置入口读取后，使用内部的 `RSI_AGENT_DRIVER_API_KEY` 传入 worker，再交给所选 Harness。原始自定义变量名不会被复制到 worker；网关继续过滤保留的 `OPENAI_*` 执行变量。快照只保存来源变量名，值不写入配置。该内部变量仍属于 driver，不能替代调度器或 evaluator 凭据。

配置入口同时从 Host 冻结的 RunIntent 注入 `agent_owned` 与停止规则。Runner 使用这份控制配置选择自主循环和次数/时间/自主停止模式；工作区 inventory 是提示投影，改它不能切回旧的 Host 续提示循环或改变生效停止规则。旧 Host 循环及其 inventory 回退已删除；直接 runner 调用也不支持 Host 研究控制。

## 原生会话证据

`agent.evidence` 接受 `native_trace="disabled"|"optional"|"required"` 和正整数 `max_bytes`，`max_bytes` 默认 64 MiB。**`native_trace` 不写时的默认值跟随引擎声明**（`multivac_rsi.agent_process.agent_evidence_spec`）：声明了 `native_trace_export` 的引擎默认 `required`，没声明的默认 `optional`。两头都有理由：一个以证据为产物的平台不该在引擎本可以导出的情况下安静地跑完一个没有 Agent 自身轨迹的运行；但不声明导出的引擎上 `required` 会在进入研究会话前被拒，一刀切的 `required` 会让这类引擎根本跑不起来。内置五个引擎全都声明了 `native_trace_export`，所以它们在不写时都是 `required`；弱一点的那个值留给确实无法导出轨迹的引擎（仓内或仓外）。`AgentEvidenceSpec` 这个 dataclass 自身的字段默认仍是 `optional`——那是代码里手上没有引擎时构造出来的 spec 拿到的值，不是配置运行读到的默认。只有正式复现示例和证据留存示例显式 required：前者是 `examples/task_packages/five_reproduction_registry.json` 所列五个任务的 `examples/run_configs/<task>_configured.json`，后者是把两份归档摘要写入 `docs/evidence` 的 `examples/minimal_agent_loop`；其余示例均显式写 optional，导出失败不使运行失败——但**会被记下来**：`native_trace_retained` 轨迹行带 `ok: false`、`mode`（这次会话跑的策略）和 `error_type`/`reason`，`agent_process/report.json` 的 `native_evidence` 带同一份回执（含 `error` 文本），`control/result.json` 的 `evidence.native_trace` 给出 `retained`、`sessions_missing_trace` 和每个会话一行。在这之前 `optional` 下丢掉 Agent 自身轨迹完全不算失败、也没有任何地方说，aisle-color4targets-smoke-20261118a 和 aisle-color001-gen5cont-20261118a 就是这样跑的。调用者不能用 `agent.env` 覆盖这一控制配置。required 要求 Harness 声明 `native_trace_export` 并实现 `trace_sources(session_id)`；不支持时在进入研究会话前拒绝。`native_checkpoint` 同理：Harness 类声明 `native_checkpoint_export`（与 `native_trace_export`、`prompt_delivery` 一样逐引擎声明，见 `multivac_rsi.harness_engine`；内置五个引擎中只有 DSH 声明），Worker 只对声明了它的引擎导出、Host 只对声明了它的引擎留存 checkpoint，平台不再按引擎名判断。未声明的引擎上 `native_checkpoint="required"` 在 `--check-only`/启动前拒绝（含分层的下层 run）；`optional` 时不尝试导出，留存回执与 `native_checkpoint_retained` 轨迹行记为 `status: not_applicable`（引擎不导出 native checkpoint），不是留存失败。

Harness adapter 声明当前会话的 JSONL/zstd JSONL 来源及标签。DSH 使用其 SDK 事件文件及对应原生 session 文件；exporter 不扫描整个 profile。Worker 在 Harness 结束后导出，按已知进程凭据和凭据字段脱敏，记录来源/保留字节摘要、行数、engine/session。Host 在同一 Compute lease 释放前取回并验证，再保存到 `agent_process/native_trace`（目录 0700、文件 0600）；Monitor 记录摘要与 session 的关联。上限覆盖解压源与保留数据，不能通过截断获得“完整”标记。

**控制端停止（SIGTERM）。** 会话自身的导出在会话结束时才运行，而停止会先释放 lease：`aisle-pka-smoke-20261117c` 在 Agent 第一个 DSH 轮次进行 17 分钟时被停止，`agent_process/` 里既无记录也无轨迹。现在停止时，控制端在释放 lease 前，在会话旁边运行一次有界的 `multivac_rsi.runner.main --export-native-trace`（只读取会话的追加写文件，不启动 Harness、Gate 或模型，至多 180 秒），再执行与正常结束相同的留存，结果写入 `agent_process/native_trace/stop_export.json`；`agent_process/` 写入 `report.json`（`stop: controller_stop`，`host_authored: true`）、`stdout.log`（一行同样的主机记录：runner 自身的报告和输出随 lease 一起释放，取不回）和 `agent_session_end` 轨迹行。第二次信号仍立即终止。检查点（`native_checkpoint`）在停止时不另行导出，只采用运行中已拉取的快照。

已知缺口：运行中的轨迹快照只在轮次结束时写入（`after_turn`，至多每 `stream_interval_s` 一次），所以一个很长的单一轮次在结束前没有快照；若停止时的导出也失败（例如 lease 已不可达），这样的会话仍会没有轨迹。`agent.evidence.live_stream_interval_s`（默认 20 秒，`0` 关掉，否则 5–300 的整数）管的是另一件事：dsh 和 pi 在轮次进行中按这个周期送出的流式块（pi 的会话文件在轮次中途就增长，这一点按代码注释，尚未实测），只给界面看，不是证据，补不上这个缺口（见 `docs/ACTIVITY.md` 的「turn 还没结束时：流式块」）。两个键分工：`stream_interval_s` 只管 `after_turn` 快照，含义和默认值 300 都没变。

required 导出或验证失败使运行报告失败，同时保留原始 Agent 报告；不会因日志缺失重开研究。optional 保存失败回执，disabled 不采集。原生文件的脱敏归档仍为 Host 私有证据，不是可直接交给 Agent/父层的安全重放投影。此功能不证明 Agent 无法篡改自身原生日志，跨层字段 ACL 仍需后续实现。

## 当前限制与验证

非空 `run_dir` 拒绝普通重启，避免覆盖旧证据或重置预算。入口现已提供
`--resume <manifest.json>` 的显式 DSH checkpoint 续跑：验证原失败会话、
固定启动配置、checkpoint 与保留工作区，再创建新 worker 延续同一研究会话。
它要求 `compute_worker`、支持保留工作区恢复的后端及可验证 checkpoint；
不支持 `local_process`，也不是重接仍在运行的旧 worker。恢复记录保存在
`control/resumes`，原失败记录保留；已完成回执与累计预算不清零。
`--check --resume` 验证恢复输入，不能证明后续真实运行一定成功。
多 target 装配、live reconnect、多层 RSI 和五任务最终验收仍需继续。

相关检查覆盖路径解析、未知字段/transport 拒绝、凭据引用、显式插件加载、配置留存、一次真实 command evaluator 评分/最终选择、旧目录保护、包变换/worker 绑定顺序、资源与解释器传递、TCP 身份校验、错误清理及失败报告保真。测试中的 Agent transport 是脚本替身，仅证明装配，不证明模型自主性。
