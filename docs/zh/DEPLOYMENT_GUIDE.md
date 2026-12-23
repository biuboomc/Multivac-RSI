# 部署指南：把 multivac_rsi 部署到你自己的环境

本文写给负责部署的 AI Agent（人也可以照做）。目标是在一个私有环境里，从零把平台跑起来：
写好站点配置，接上这个环境的算力接口和模型服务，必要时把其他设备注册进来，最后启动并观察
一次真实运行。每一步都给出**完成标准**；没达到就不要进入下一步。
给 AI Agent 的分步版本（带每步的成功判据与三个可执行脚本）在 [skills/multivac-deploy/SKILL.md](../../skills/multivac-deploy/SKILL.md)；面向外部使用者、按要做的事排的英文版在 [用户手册](USER_MANUAL.md)。本页的命令是安装后的形式。

## 0. 先读这些规则

部署过程中任何时候都不能违反：

1. **站点值不进仓库，也不进任何 checkout。** 存储根目录、主机地址、网关、镜像仓库、项目或
   计费组名称只写在**每台机器一份**的站点配置
   `$XDG_CONFIG_HOME/multivac-rsi/site.json`（默认 `~/.config/multivac-rsi/site.json`，与
   `credential_files` 指向的凭据文件放在一起）。提交的运行配置和配置片段只用 `{site:NAME}` 引用。
   放在 checkout 里曾经是默认做法，但 checkout 是一次性的（新 worktree、`git clean -xdf`、
   冻结快照），于是一份配置变成了每个 checkout 一份并各自漂移；`multivac_rsi.site_profile.find_profiles`
   仍会读 checkout 里遗留的 `examples/sites/*.json`，但优先用机器那一份。
2. **凭据不进仓库、不进命令行参数、不进日志。** 凭据文件的路径写在站点配置的 `credential_files` 里，
   启动器只把文件内容读进控制器进程的环境变量。不要 `echo` 凭据，不要把它们传给子命令的 argv。
3. **不写任务专用代码。** 新任务写任务包和运行配置；新的评测种类写成可复用的注册插件。
4. **后端如实声明能力。** 做不到的隔离、网络模式、挂载就不要声明；网关会拒绝，而不是降级。
5. **研究归 Agent。** 部署代码不替研究 Agent 选候选、不编排下一轮。
6. **先检查，后启动。** 每个配置先过 `--check-only`，每个新后端先过一致性测试，再接真实运行。
7. **不删除别人的东西。** 运行目录、存储里的历史数据、共享资源的回收，只列出命令交给负责人执行。

## 1. 盘点环境

开始前回答下面的问题，并记下答案写到哪里。答不上来的项先问环境负责人，不要猜。

| 问题 | 答案写到哪里 |
|---|---|
| 控制器跑在哪台机器上？worker 能否通过 TCP 回连它？用哪个地址？ | 站点 `control_host` |
| 源码快照、运行目录、启动记录放在哪个持久化目录？还剩多少空间？ | 站点 `snapshots_root`、`runs_root`、`records_root`、`storage` |
| 控制器用哪个 Python？ | 站点 `python` |
| 临时目录放哪？（Unix socket 路径要短） | 站点 `tmp_root` |
| 算力从哪里来：本机进程、本机 Docker、某个调度器（Slurm、K8s、rjob、云 API）、实验设备？ | 运行配置 `compute.backend` + 后端插件（第 4 节） |
| worker 需要哪些镜像？镜像仓库地址是什么？是否支持 digest 引用？ | 站点 `values`：agent-runner 整条引用写在 `agent_runner_image`，任务自己的镜像写 `{site:user_images}@sha256:…` |
| 有没有 GPU？什么型号？单个租约最多几张？能否保证独占？ | 后端 `capabilities()`；运行配置 `budget` |
| worker 能否完全断网？能否只开回环？是否需要经代理出网？ | 后端 `capabilities().network_modes`；站点 `egress_proxy`、`no_proxy` |
| Agent 的模型服务在哪里？协议是 Chat Completions、Responses 还是 Anthropic Messages？ | 站点 `values.llm_gateway`；运行配置 `driver` |
| 凭据文件放在控制器的哪个路径？ | 站点 `credential_files` |
| 控制器机器有多少内存？能同时跑几个控制器？ | 启动前自查（第 8 节） |
| 控制器的 shell 启动时需要额外 source 哪个环境文件吗？ | 站点 `controller_profile` |

**完成标准**：表中每一行都有答案或明确的“不需要”。

## 2. 安装与本地自检

```bash
git clone <repo> && cd <repo>
python -m venv .venv && . .venv/bin/activate
pip install -e .[dev]
PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata   # 生成 src/multivac_rsi.egg-info
python -m pytest
multivac-rsi-run examples/run_configs/library_arc_cpu.json --check
```

**那一行 `snapshot_metadata` 不能省。** 一个刚 clone 出来的工作区没有
`src/multivac_rsi.egg-info`（它是构建产物，而且在 `.gitignore` 里），缺了它平台一个
entry point 都解析不出来，整条测试套件在收集阶段就中断、一个测试都跑不了（跳过中断
那一个文件继续跑是 107 个失败），中断的样子像是代码坏了。它只读 `pyproject.toml`，
不跑 setuptools，所以这台机器上 59.6.0 的 `setuptools` 不构成问题。两件事别做错：

- 不要改用 `pip install -e .` 生成它，也不要 `pip install .`——非 editable 的那一份
  会把源码复制进 site-packages，之后在任何目录 `import multivac_rsi` 都先命中它。
- 不要再用 `pip wheel --no-deps --no-build-isolation .`：这台机器的 `setuptools`
  是 59.6.0，读不到 `pyproject.toml` 的 `[project]` 段，会**静默**构建出
  `UNKNOWN-0.0.0`、不生成 egg-info、退出码 0。带着构建隔离的 `pip wheel` 本身是能
  成功的（内网 index 提供新版 setuptools），只是它联网、要几分钟、还会落下
  `build/`；生成元数据不需要这些。

控制器跑的快照也需要这份元数据，那里是启动时自动生成的（见
[三类注册](REGISTRATIONS.md#快照里的发行版元数据是生成的不是写进去的)），
部署时不需要手工做什么。

跑 `pytest` 时不要加 `-q`：配置里的 `addopts` 已经不带它，自己再加一个会变成 `-qq`，
那样连最后那行 `N passed in Xs` 都不打印。详见[已知问题](KNOWN_ISSUES.md)第 3 条。

测试只用本地替身和 mock 后端，不访问集群、不调用模型。测试规则见 [TEST_SAFETY.md](TEST_SAFETY.md)。

**完成标准**：测试全部通过；`--check` 输出成功。

## 3. 写站点配置

```bash
mkdir -p ~/.config/multivac-rsi
cp examples/sites/example.json ~/.config/multivac-rsi/site.json
chmod 600 ~/.config/multivac-rsi/site.json
```

每台机器一份，放在所有 checkout 之外；`examples/sites/*.json` 除模板外仍被 git 忽略且仍会被读到，
但那是迁移前的位置，不要再新建。按第 1 节的答案填写：

| 字段 | 必填 | 说明 |
|---|---|---|
| `schema_version` | 是 | 固定 `multivac_rsi.site.v1`；出现未知字段会被拒绝 |
| `control_host` | 是 | worker 回连 Gate 与 Driver 代理的地址，填入配置里的 `REPLACE_WITH_CONTROL_HOST` |
| `snapshots_root` / `runs_root` / `records_root` | 是 | 只读源码快照、运行目录、启动记录 |
| `python` / `tmp_root` | 是 | 控制器解释器；控制器的临时目录 |
| `credential_files` | 按需 | `{环境变量名: 文件路径}`，例如 `RSI_DRIVER_KEY`；值只进控制器环境 |
| `controller_profile` | 按需 | 控制器启动前 source 的环境文件 |
| `no_proxy` | 按需 | 控制器访问这些地址时绕过 HTTP 代理（模型网关、worker 网段） |
| `egress_proxy` | 按需 | 配置片段允许 worker 出网时使用的 `http(s)://host:port` |
| `operator_ssh` | 推荐 | 你自己的 ssh 怎么连上控制机（别名或 `user@host`）；控制台的隧道命令用它，没有就留占位符 |
| `web_public_base` | 可选 | 已有反向代理时显式填写的 http(s) 地址：按端口路由的代理写成带 `{port}` 的模板，固定路径的代理（如一条 nginx `location`）直接写那个地址。默认使用标准 SSH 端口转发，不读取平台认证脚本或探测代理 |
| `storage` | 推荐 | `{"min_free_bytes", "warn_free_bytes"}`：低于下限拒绝启动和研究提交，低于警告线给出提示 |
| `values` | 按需 | 配置里 `{site:NAME}` 的取值，名字为 lower_snake_case，值为非空字符串 |
| `rjob_*` | 仅 rjob | rjob 后端的计费组、镜像、ssh 网关等，只在使用 rjob 时需要 |

示例配置目前引用的 `values`：`agent_runner_image`（agent-runner 的**整条** digest 引用，
平台唯一按名字认识的站点值）、`rsi_root`（存储根目录）、`llm_gateway`（模型网关 base URL）、
`registry`、`user_images`、`project_images`（镜像仓库前缀）、`brainbox_project`、
`gpu_base`（解析框架镜像与 adapter 冒烟用的 GPU 基础镜像）、`cpu_namespace` 与
`cpu_charged_group`（CPU 共享池的命名空间与计费组）、`gpu_pool_charged_group`（评测
GPU 池的计费组）、`pypi_index_url` / `pypi_extra_index_urls` / `pypi_trusted_hosts`
（运行时组装框架镜像时解析「latest」用的包索引；两个复数名字是**空格分隔的单个字符串**，
因为 `values` 只收字符串，而空格分隔正是 pip 命令行的吃法）。新配置需要新的站点值时，
在本地站点配置和 `example.json`（填假值）里同时加上这个名字，
`tests/test_site_values_stay_local.py` 会检查这两边不脱节。

**加法的站点配置一律进 `values`，不要加顶层字段。** 这两种加法的代价差一个数量级：

* `values` 是开放映射：名字不用在代码里登记，只有配置里的 `{site:NAME}` 会去取它，所以随时可以加。
  但它**不是不校验**——`load_site` 要求每个条目的名字是 lower_snake_case、**值是非空字符串**、且不与档案自己的字段同名。所以**没有「空值」这一说**：一个部署没有 extra index，就不要写那个键，而不是写成 `""`（会被整份拒绝）。被跟踪的配置片段因此只引用必需的那一个键，可选的留给需要它的部署自己加。
* 顶层字段进 `SITE_FIELDS` 白名单，能被校验、能设成必填——代价是一次 flag day。

删字段也是一次 flag day，方向相反：代码里不再认识的顶层键，留在共享档案里会让**整份档案**被拒。所以把一个值从顶层搬进 `values` 要在同一个动作里删掉旧键。

为什么是 flag day：每个运行抱着**自己启动时的那份代码**（`git archive HEAD` 快照挂在
`PYTHONPATH` 上，不是 venv），而站点档案只有一份、是共享的。往共享档案里加一个顶层字段，
所有还在跑的、代码里没有这个字段的运行，`load_site` 会因为「未知字段」拒掉**整份档案**
——不是忽略那个字段，是整份拒绝。所以顶层字段只留给**必须被校验或必须必填**的那几个，
并且要排在没有运行在跑的时候加；其他一切加法都进 `values`，一份 checkout 改代码和共享
档案加值可以各走各的，中间没有谁被拒绝的窗口。`load_site` 拒绝未知字段时会直接指这一条。

**完成标准**：

```bash
python -c "from multivac_rsi.site_profile import load_site, machine_profile; load_site(machine_profile())"
python -c "from multivac_rsi.site_profile import find_profiles; print(find_profiles('.')[1])"  # found
git status --short examples/sites/   # 应该没有输出
python3 scripts/site_leak_check.py   # 必须给出结论，不能说找不到配置
```

没有站点值的机器（比如外部用户刚 clone 下来跑测试）不需要做任何事：`~/.config/multivac-rsi`
不存在就说明这台机器不是部署机，检查会通过。已经是部署机、但配置找不到了，检查会**拒绝**
而不是放行——这两种情况的区别就是那个目录在不在，而 checkout 做什么都改不了它。
确实没有站点值却又有这个目录的机器，用 `touch ~/.config/multivac-rsi/no-site-profile` 明说。

### 3.1 装上推送前的防护

站点值只要被 push 出去一次，就不再只是本地的事。装上仓库自带的 hook，让带站点值的 push
被拒掉：

```bash
scripts/install_git_hooks.sh
```

它只写一条 `core.hooksPath`，`git config --unset core.hooksPath` 即可撤销。hook 调用
`scripts/site_leak_check.py`，这个脚本也可以单独跑，对任意一份 checkout：

```bash
python3 scripts/site_leak_check.py /path/to/checkout
```

它读那份 checkout 里（git 忽略的）站点档案，在 git 跟踪的文件里找那些档案自己的值，
所以它不需要知道任何具体的站点值。确实要推时，`git push --no-verify` 是 git 自己的出口。

**它有两半，问的是两个不同的问题。** 上面那半按**值**比对，只能找到站点档案里有的东西；
有两类泄漏它结构上看不见，而且两类都真的漏过：

* 一个不是档案值的部署地址——档案里有代理自己的地址，没有它绕过的那些网段，
  于是一份记着 `no_proxy` 的证据文件被报成干净的；
* 一个组织的主机名写在档案没有提到的地方（散文里、示例命令里）。

所以另一半按**形状**问：这一行里有没有长得像地址、像主机名，而又不是那几种
专门留给文档的写法？它不需要任何档案，所以在没有站点值的机器上、在任何分支上
都照样跑，这正是按值那半做不到的。留给文档的写法是：RFC 5737（`192.0.2.x`、
`198.51.100.x`、`203.0.113.x`）、每个 RFC 1918 范围的第一个 /24（`10.0.0.x`、
`172.16.0.x`、`192.168.0.x`，本仓库的示例约定）、`127.x`、`0.0.0.0`、
按规范前缀长度写出来的整段网段（`10.0.0.0/8` 这种，指的是网段本身而不是网段里的主机），
以及 `example.com` / `.test` / `.invalid` / `.local` 这些保留域名。别的都要报出来。

它的输出只给**形状**（`ipv4` / `ipv4-cidr` / `hostname`）、文件:行号和计数，
不打印匹配到的内容——这半的输出是会被贴进日志和报告里的。

真要留下来的东西，写进脚本里的 `ALLOWED_ADDRESSES`、`ALLOWED_HOSTS` 或
`KNOWN_UNRESOLVED`，**理由写在旁边**。`KNOWN_UNRESOLVED` 不是策略，是债：
里面每一条都是「还在这儿、需要有人决定」的东西，而且有一条测试要求它们
必须还能在树里找到，免得条目过时之后悄悄放宽了检查的范围。

一个已知的盲点：`/proc/net` 那种把地址写成小端十六进制字的格式，形状扫描不解码，
所以 `tests/test_egress_watch.py` 里那些行是手工维护在示例段里的。

一份有 worktree 的仓库要用 `--vendor`：

```bash
scripts/install_git_hooks.sh --vendor
```

`core.hooksPath` 写在所有 worktree 共用的那份 config 里，而相对值是在每个 worktree
自己的根目录下解析的——于是一个 checkout 在"钩子还不存在"的分支上时它根本没有钩子，
而那恰恰是最需要钩子的分支。`--vendor` 把钩子和它调用的检查脚本复制到 common git dir
下的 `site-hooks/`（不属于任何分支），并用绝对路径指过去，这样每个 worktree 不管签出
什么都会跑它。复制就是复制：改了钩子或检查脚本之后要重新跑一次，
`<git-common-dir>/site-hooks/SOURCE` 记着它是从哪个提交复制来的。

钩子查两样东西，因为推送发布的是提交而不是工作区：工作区里 git 跟踪的文件，以及这次
推送真正会发布的那些提交（`--history`，范围取自 git 交给钩子的 stdin，减去远端已有的）。
一个干净的 tip 底下仍然可以压着一个带值的提交。钩子跑的是**和它一起装的**那份检查脚本（钩子旁边的那份），而不是当前签出分支里的那份：
分支可以比钩子旧，而一份旧的检查脚本不认识 `--history`，会把这个参数当成路径、只看工作区、
并报告"干净"——这正是它要拦的那种放行。真遇到旧脚本时它直接拒掉并让你重装。

同一个检查也可以手动对一段历史跑：

```bash
python3 scripts/site_leak_check.py /path/to/checkout --history <rev> --not --remotes
```

**按值那半救不了没有本地站点档案的 checkout**：没有可比对的东西，它就只能放行并把这件事说出来
（按形状那半照样跑，而且照样决定退出码）。
那样的 checkout 可以指一份：

```bash
git config multivac-rsi.siteprofile /path/to/site.json
```

一个 checkout 若停在站点值清理之前的历史上，正确的做法是把它 rebase 到清理后的历史，
而不是从它推出去——它每一次 push 都会把那些值带回远端。

## 4. 接入算力：选一个后端，或写一个新的

### 4.1 内置后端

| 名字 | 适用 | 说明 |
|---|---|---|
| `local` | 单机开发、CPU 小任务 | 与控制器共用文件系统，只能 `dev-open`，**不能**保护私有评测数据 |
| `docker` | 本机 Docker | 兄弟容器 |
| `rjob` | rjob/rlaunch 集群 | 需要站点 `rjob_*` 字段 |
| `mock-rjob` / `mock-sandbox` | 测试 | 不创建真实资源 |

### 4.2 写一个新后端

当你的环境是别的调度器（Slurm、Kubernetes、云厂商 API、自建 ssh 机器池、实验设备）时，实现
`ComputeBackend` 协议（`src/multivac_rsi/compute/backend.py`）：

| 方法 | 要求 |
|---|---|
| `capabilities()` | 如实声明：`max_gpu_per_lease`、`gpu_types`、`network_modes`、只读/读写挂载、`sessions`、`exclusive`、`measures_gpu_time`、`may_queue`、`may_preempt`、`protected_runtime`、`tracked_executions`、`direct_ssh` 等 |
| `provision(ResolvedLease)` | 调度器接受请求后返回 handle，不等到 RUNNING；必须应用声明支持的全部策略字段，不得自行添加挂载、网络或环境变量 |
| `status(h)` | 返回 `pending/starting/running/exited/gone/preempted` |
| `exec(h, argv, env, timeout_s)` | 同步执行；非零退出码是正常结果，只有基础设施故障才抛 `BackendError` |
| `copy_in` / `copy_out` | `copy_out` 找不到源文件抛 `FileNotFoundError`（Agent 的错，租约保持 READY） |
| `logs(h, since)` | 日志行迭代器 |
| `usage(h)` | 没有测量的量返回 `None`，不得返回 0 |
| `destroy(h)` | 释放资源并返回 `DestroyReport` |
| `open_channel(h)`（可选） | 交互会话通道；凭据留在适配器里 |

硬性规则（详见 [ADAPTER_CONTRACT.md](ADAPTER_CONTRACT.md)）：

- ssh 私钥、调度器令牌、镜像仓库密码只留在适配器内，不出现在 `MachineEntry`、Gate 返回值、
  Agent 工作区、制品或 git 里。
- 声明不支持的网络、挂载、会话，网关直接拒绝请求，不换别的后端。
- 被抢占时 `status()` 返回 `preempted`，网关把租约转为失败且不计费。

在你自己的 Python 包里注册（不需要改 multivac_rsi）：

```toml
[project.entry-points."multivac_rsi.backends"]
my-cluster = "my_package.compute:backend_factory"
```

运行配置里显式选择：

```json
{
  "plugins": {"compute": ["my-cluster"]},
  "compute": {"backend": "my-cluster", "options": {"rsi_host_root": "{run_dir}"}}
}
```

只有 `plugins.compute` 列出的 entry point 会被导入；名字缺失或歧义在导入前失败；插件不能覆盖
内置后端名称。`compute.options` 原样传给 factory，其中可以用 `{run_dir}`、`{config_dir}` 和
`{site:NAME}`。

### 4.3 一致性测试

把新后端加进 `tests/conformance/test_backend_conformance.py` 的 `BACKENDS`（或在你自己的 CI 里
用同样的参数化），覆盖 provision → status → exec → copy 往返 → destroy。声明了 `tracked_executions`、
`retained_resources` 的后端还要过同目录下对应的一致性测试。

### 4.4 你的后端就是一台 SCP-Lab 设备

网关会把每个后端包装成一台 SCP-Lab 设备（`ComputeDeviceRuntime`），设备 id 为 `compute:<run_id>`：
能力是 `compute.provision`、`compute.exec`、`compute.copy_in/out`、`compute.release` 等，设备状态是
`idle/busy/unavailable/needs_attention`，每次调用都有执行记录，写在 `<run_dir>/compute_device.jsonl`。
你不需要为此写额外代码，但要保证异常语义正确：有副作用的调用结果无法确认时，记录为 `unknown`，
不能自动重试。见 [SCP_LAB_COMPUTE_PROFILE.md](SCP_LAB_COMPUTE_PROFILE.md)。

**完成标准**：一致性测试通过；用新后端跑一次只申请一个 CPU 租约、执行 `echo`、拷回一个文件、
释放的冒烟（`local` 或 mock 替身先通过，再上真实后端）。

## 5. 接入模型与 Agent

### 5.1 Driver（Agent 用的模型）

| `driver.kind` | 适用 |
|---|---|
| `openai_compatible` | 远程或自建的模型服务（vLLM、SGLang、LiteLLM、NewAPI、云厂商 API） |
| `local_serve` | 本机的 serve，显式声明，不从地址推断 |
| 托管模型服务（`driver_service`） | 平台在租约里部署 Agent 自己的模型（自我迭代权重时使用）。后端不钉死在 vLLM 上：`managed-vllm` 和 `managed-sglang` 都是同一个合约的实现，换一个库只换 `plugin` 这一个字符串，见[托管模型服务](MANAGED_DRIVER_SERVICES.md) |

- `driver.api_protocol` 选 `chat_completions`、`responses` 或 `messages`（Anthropic Messages），
  `output_limit_parameter` 给出对应的输出上限字段；`driver.api_key_env` 只写**变量名**，值来自站点
  `credential_files`。
- 推荐 `driver_transport.kind: budgeted_proxy`：Agent 的模型请求经控制器计量代理，token 计入运行预算，
  并受 `bounds_plugin`（如 `declared-api-limits`）声明的单次输出上限约束。
- 控制器访问模型网关若要绕过 HTTP 代理，把网关地址写进站点 `no_proxy`。

### 5.2 Harness（Agent 的运行时）

| harness id | 配置片段 | 说明 |
|---|---|---|
| `dsh` | 默认 | DeepSeek Harness SDK；Landlock ABI 1 的内核上设 `RSI_DSH_FILE_TOOLS=shell`，需要看图像时设 `shell_with_read` |
| `claude-code` | `agent_claude_code` | `{site:agent_runner_image}` 自带 Claude Code（`:full` 里就有），片段不必再钉第二个摘要；若要跑在**任务自己的** solver 镜像上，那个 base 得先过 `docker/agent-runner/Dockerfile.claude-code`。镜像装得上 ≠ 允许用，仍须 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 点名 |
| `codex` | `agent_codex` | Responses 协议；托管 web search 默认关闭 |
| `opencode` / `pi` | — | 开源 harness。**适配了、注册了、探针能起，2026-11-05 起也在主路径上跑过**，各有一次运行进了 R20 的已验收四项；运行次数和示例配置数见 [harness 可用性矩阵](HARNESS_AVAILABILITY.md)，数法见 [AC001 发布说明](RELEASE_NOTES.md)第 3 条 |

换 harness 或模型只叠加配置片段，不改任务：

```bash
python scripts/launch_example.py rsibench_aime26_configured my-run \
    --patch agent_codex --check-only
```

### 5.3 Worker 镜像

**没有预构建镜像可拉。** 镜像要你自己构建、推到你自己的仓库，再把**你自己的**整条引用
（含摘要）写进站点配置的 `values.agent_runner_image`；运行配置里写的是
`{site:agent_runner_image}`，所以示例一份都不用改。

构建输入全部公开：基础镜像在 Docker Hub，平台 wheel 已跟踪在
`docker/agent-runner/wheels/`，四个 harness 引擎与 Claude Code 都在公开 npm / PyPI 上。
逐项的"外部可得／不可得"清单、确切版本、取法，以及我们没有提供什么，见
[AGENT_RUNNER_IMAGE.md 的"外部获取路径"一节](AGENT_RUNNER_IMAGE.md#外部获取路径本仓库不发布镜像)。

你需要自备：一个算力后端能拉到的可写 registry、一次能访问公开 npm/PyPI 的机会（只有 `:full`
需要），以及你自己的模型凭据。镜像引用一律 digest pin，平台拒绝浮动 tag：agent-runner 用
`"image": "{site:agent_runner_image}"`，任务自己的镜像用
`"image": "{site:user_images}@sha256:<digest>"`。Gate 的 TCP 连接没有 TLS，
worker 与控制器之间应是受信网络，或由部署环境提供加密通道。

**完成标准**：`--check-only` 通过；一次短运行里 Agent 完成至少一个模型回合，账本里有对应的
计量记录。

## 6. 注册其他设备与交互接口

先判断这个设备在 RSI 运行里扮演什么角色，再选接入方式：

| 设备是什么 | 接入方式 | 注册位置 |
|---|---|---|
| 能执行命令、收发文件的机器或集群（GPU 服务器、云实例、边缘盒子） | `ComputeBackend`（第 4 节） | entry point `multivac_rsi.backends` |
| 有状态的环境：模拟器、浏览器、机器人、实验仪器 | `EnvironmentAdapterBridge`：实现 `reset`、`observe`、`act`、`snapshot`、`restore`、`close` | `multivac_rsi.adapters`，名字 `environment/<name>` |
| 部署和服务 target 模型的系统（vLLM、SGLang、托管端点、物理推理控制器） | `ModelServingAdapterBridge`：`deploy`、`health`、`infer`、`handover`、`stop` | `multivac_rsi.adapters`，名字 `serving/<name>` |
| 评测系统（自定义 checker、lm-eval、Inspect、外部判分服务） | 评测后端（`evaluation_backend/<name>`），或带 Host 上下文的评测插件 | `multivac_rsi.adapters` 或 `multivac_rsi.task_evaluations` |
| 旧式 Agent 运行时（只有 `start`、`stop`、`run_turn`） | `HarnessAdapterBridge` | 平台内 harness 注册（`runner/engines.py`） |
| 制品存储 | artifact 适配器：`freeze`、`fingerprint`、`store`、`restore` | `multivac_rsi.adapters`，名字 `artifact/<name>` |
| 任务准备流程（准备数据、绑定 evaluator） | `TaskSetup`：`prepare_package`、`prepare_agent`、`bind_worker`、`close`，可选 `finalize` | `multivac_rsi.task_setups` |
| 模型服务的部署管理 | Driver service | `multivac_rsi.driver_services` |
| 模型请求上限的可信声明 | Driver bounds | `multivac_rsi.driver_bounds` |

`multivac_rsi.adapters` 的 entry point 名字是 `kind/name`，例如：

```toml
[project.entry-points."multivac_rsi.adapters"]
"evaluation_backend/my-evaluator" = "my_package.evaluation:backend_factory"
"environment/my-robot" = "my_package.robot:environment_factory"
```

`AdapterRegistry.validate(kind, adapter)` 在使用前检查方法是否齐全，缺方法直接失败。注册是显式的：
任务清单里出现某个模块名，并不会导致它被导入。

### 设备与 Agent 怎样交互

- **Agent 从不直接调用设备。** Agent 进程只能通过 AgentGate（`multivac-rsi lease request/wait/exec/put/get/release`、
  评测相关的 `eval.*` 操作）提出请求；请求经过 PolicyGateway 的权限、预算、能力检查后，才变成设备上的
  一次执行，并留下执行记录和 Monitor 审计。
- **私有评测设备只对 Host 开放。** Agent 不能申请评测（HEVAL/JUDGE）角色的租约。
- **直接 ssh 是运行配置里的显式授权。** 只有声明 `direct_ssh` 的后端、在访问策略允许的角色上，
  Agent 才能用自己的每租约密钥 `multivac-rsi ssh <lease>`。见 [DIRECT_SSH.md](DIRECT_SSH.md)。
- **人和其他系统读状态用 Monitor。** Monitor 只读，只监听 127.0.0.1，用 ssh 隧道访问。
- SCP-Lab 设备协议目前只在平台内部使用，还**没有**对外暴露 MCP/HTTP 接口；需要外部系统驱动设备时，
  先在设备 profile 的扩展设计里补上，不要绕过网关直接调用后端。

**完成标准**：新适配器通过 `AdapterRegistry.validate`；在一次运行里，设备上的每次调用都能在
`compute_device.jsonl` 或 Monitor 轨迹里找到对应记录。

## 7. 配置一个任务

已有任务直接用 `examples/run_configs/` 下的配置。新增任务：

1. 写任务包 `examples/task_packages/<task>/`：`task_spec.json`（任务、角色、反馈粒度、停止规则）、
   `manifest.json`、`opening_brief.md`、`agent_protocol.md`、评测配置，以及数据准备脚本。
   格式见 [TASK_PACKAGE.md](TASK_PACKAGE.md)。任务包里的镜像只写名字和 digest，不写仓库地址。
2. 写运行配置 `examples/run_configs/<task>_configured.json`：`task_setup.plugin: "configured"`，
   选择评测插件与参数，用 `overrides.lease_images` 给出本站点镜像，站点值都写 `{site:NAME}`。
3. 能复用就复用现有评测插件：求解器类任务用 `solver-checker`，训后权重类看 `harbor-weights`、
   `rsibench-gpqa-weights`，通用命令用 `command` 评测后端。
4. 数据准备脚本只在本地读写，不在任务包里写站点路径；生成的数据用 `SHA256SUMS` 固定，运行配置只 pin
   这份摘要。

**完成标准**：`python -m pytest tests/test_launch_example.py` 通过（其中
`test_committed_examples_carry_no_site_values` 检查提交的配置里没有站点值）；`--check-only` 通过。

## 8. 启动、观察、回收

启动前自查：

```bash
free -m                     # 多层栈每层一个控制器，内存按层数估算
df -h RUNS_ROOT             # 低于站点 storage.min_free_bytes 会被拒绝
python -m multivac_rsi.storage status --runs-root RUNS_ROOT --store STORE
```

启动：

```bash
python scripts/launch_example.py <example> <run_id> --check-only
python scripts/launch_example.py <example> <run_id> [--patch FRAGMENT ...]
# 默认用本机 ~/.config/multivac-rsi/site.json；要指定别的才加 --site <路径>
```

启动器把已提交的 HEAD 归档为只读快照（未提交的改动不会生效），绑定站点值，先做插件检查，再启动控制器。
可以用 `--patch startup_node` 记录启动节点，之后用 `--from-node <run_id>` 从该节点分叉
（见 [RUN_NODES.md](RUN_NODES.md)）。

观察：

```bash
multivac-rsi-monitor --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8766
ssh -L 8766:127.0.0.1:8766 CONTROL_HOST
python scripts/attempt_curves.py RUNS_ROOT/<run_id> --csv curve.csv
```

### 8.1 网页控制台怎么暴露出来（三条路，平台本身不依赖任何一条）

`multivac_rsi.runs --web` 只用标准库的 `http.server`：`src/` 里没有任何 jupyter、
server-proxy 或 Web 框架的引用，`pyproject.toml` 里也没有。所以下面三条路决定的只是
**谁能到达这个页面**，不是平台多了什么依赖。

1. **SSH 端口转发（零服务）**。`python -m multivac_rsi.runs --web` 把页面挂在一个随机密串
   路径下，并把该写的 `LocalForward` 一行原样打印出来。没有任何额外组件，别人就算到得了
   这个端口也猜不到路径。
2. **放在本机已有的反向代理后面**。加 `--web-behind-proxy`：它**只绑 127.0.0.1**
   （非回环地址会被直接拒绝），并且**去掉路径里的密串**——因为它假定前面那层代理负责
   拦人。代理的 location 要把前缀剥掉再转发（页面里 `BASE` 取自
   `location.pathname`，所以剥掉前缀之后相对路径自己就对了）。
   **这条路把认证整个交给了那层代理**：代理不拦人，页面就是公开的。
3. **按需启动**。把同一条命令注册给一个会按需拉起它的代理（如 jupyter-server-proxy）。
   省掉一个常驻进程，代价是多一个组件，而且那个注册在服务启动时才读一次。

走第 2 条时，常驻进程交给 `systemd --user` 比交给 shell 稳：`Restart=always` 加
`loginctl enable-linger`，退出登录也不掉。

**默认只读是刻意的**。不带 `--web-allow-*` 时，页面能看不能动。要放开哪一样就加哪一样，
每一样都扩大「能到这个页面的人能对运行做什么」：`--web-allow-desk`（在页面上回答一个
外部步骤）、`--web-allow-release`（回收存储）、`--web-allow-launch`（启停、重跑）。
把站点配置里的 `web_public_base` 填上之后，控制台会直接把可点的地址打出来（按端口路由的代理填带
`{port}` 的模板，固定路径的代理直接填那条路径的地址）；不填就只会
说「挂在代理给这个端口的那个路径下」。

回收：运行结束后，`python -m multivac_rsi.storage release|gc` 默认只输出计划，加 `--apply` 才执行
（见 [STORAGE.md](STORAGE.md)）。在共享环境里，把计划交给负责人执行。

**完成标准**：参考评测完成，Agent 至少提交一次评测并收到反馈，Monitor 里能看到轨迹，运行结束后
所有租约都已释放。

## 9. 验证阶梯

按顺序推进，每一级都留下证据（命令输出、运行目录）：

1. `pytest` 全部通过。
2. `multivac-rsi-run <config> --check`，再加 `--check-plugins`。
3. 新后端的一致性测试。
4. 单租约冒烟：申请 → 执行 → 拷贝 → 释放。
5. 短运行：只做参考评测。
6. 一轮完整研究：Agent 提交一次评测并读取反馈。
7. 正式运行。

## 10. 常见问题

| 现象 | 原因与处理 |
|---|---|
| 控制器访问模型网关或 worker 返回 502 | 请求走了控制器上的 HTTP 代理；把这些地址写进站点 `no_proxy` |
| DSH 文件工具在 worker 里报权限错误 | 内核只有 Landlock ABI 1；运行配置设 `RSI_DSH_FILE_TOOLS=shell`（需要 `read_image` 时设 `shell_with_read`） |
| DSH `read_image` 报 "Unable to persist attachment" | 同上：附件存储跨目录硬链接被 ABI 1 拒绝；设 `RSI_DSH_FILE_TOOLS=shell_with_read` |
| 离线 worker 里的库需要本地 TCP | 后端声明 `offline_loopback`，并在后端选项里显式开启 |
| `unbound placeholders` 或 `needs the site profile's values.X` | 站点配置缺少某个字段或 `values` 名字 |
| 启动被拒：`runs volume has … free bytes` | 可用空间低于站点下限；先查 `python -m multivac_rsi.storage status` |
| 运行用的是旧代码 | 启动器只归档已提交的 HEAD；先提交，再启动 |
| 控制器机器内存不足 | 一次只启动一个运行或一个层栈，用 `free -m` 自查 |
| worker 镜像里的平台版本与控制器不一致 | 同步 `docker/agent-runner/wheels/` 下的 wheel，或用 `agent.worker.runtime_source_root` 下发快照源码 |
---

## 11. 单机本地容器部署与 42 套框架镜像实战手册

如果你是外部开发者，想在自己的 Linux 机器或 macOS（Apple Silicon）笔记本上**免私有镜像仓库**快速跑起单层或 L3 多层 RSI 闭环，直接按下面 4 步即可：

### 11.1 环境准备（macOS Colima / Linux Docker）
1. **Python >= 3.10**（推荐 3.12；macOS 自带 Python 3.9 不满足要求，请用 `brew install python@3.12` 或 `uv` 建虚拟环境）。
2. **安装平台与内置插件**：
   ```bash
   git clone https://github.com/biuboomc/Multivac-RSI.git && cd Multivac-RSI
   pip install -e .      -e plugins/multivac-rsi-trainers-builtin      -e plugins/multivac-rsi-inferencers-builtin      -e plugins/multivac-rsi-serving-builtin      -e plugins/multivac-rsi-evals-frameworks      -e plugins/multivac-rsi-evals-solvers
   ```
3. **macOS 使用 Colima 时的两个关键参数**：
   - Colima 默认只挂载 `$HOME` 且磁盘偏小；如果工作目录不在 `$HOME` 下或要构建多个镜像，启动时务必指定：
     ```bash
     colima start --cpu 4 --memory 8 --disk 20 --mount /path/to/your/rsi-workspace:w
     ```
   - 清理掉环境变量里可能残留的旧集群变量（如 `unset RSI_RJOB_SSH_IDENTITY`）。

### 11.2 写一份最小可用本地 `site.json`
复制到 `~/.config/multivac-rsi/site.json`（笔记本磁盘通常为 256–512 GiB，记得调低默认的 300 GiB 空间下限）：
```json
{
  "schema_version": "multivac_rsi.site.v1",
  "control_host": "127.0.0.1",
  "snapshots_root": "/abs/path/to/snapshots",
  "runs_root": "/abs/path/to/runs",
  "records_root": "/abs/path/to/records",
  "tmp_root": "/abs/path/to/tmp",
  "python": "/abs/path/to/.venv/bin/python",
  "credential_files": {
    "RSI_DRIVER_KEY": "/abs/path/to/your_api_key.txt"
  },
  "storage": {
    "min_free_bytes": 5368709120,
    "warn_free_bytes": 10737418240
  },
  "values": {
    "llm_gateway": "https://your-openai-or-anthropic-gateway/v1"
  }
}
```

### 11.3 构建 Agent 沙箱镜像（5 套内置 Harness，双架构 `amd64` / `arm64`）
按习惯挑一个目标构建（或一次构齐全部 5 个的 `full-online`）：
```bash
# 可选目标：pi | codex | opencode | claude-code | dsh | full-online
docker build -f docker/agent-runner/Dockerfile --target codex   -t multivac-rsi-agent-runner:codex .
```
- **免私有 `registry:2`**：当算力后端声明 `Capabilities.local_image_ids=True`（如内置 `docker` 后端）时，在配置里直接写本地 tag（如 `"multivac-rsi-agent-runner:codex"`）或本地不可变 Image ID（`docker image inspect --format '{{.Id}}' ...` 得到的 `sha256:<64位hex>`）即可；启动时平台会通过后端协议自动解析并钉死为不可变摘要写入 `launch.json`。
- **多机集群（如 `rjob`）**：远程后端不支持裸本地 Image ID，仍需 `docker push` 到集群仓库并填写 `<registry>/<repo>@sha256:<64位hex>`。

### 11.4 按需获取 42 套训练 / 推理 / 评测框架镜像（用哪个建哪个）
所有 42 个框架均已在 [`docker/frameworks/`](../../docker/frameworks/README.md)（索引表 [`manifest.json`](../../docker/frameworks/manifest.json)）提供**零私有仓库依赖**的公开构建配方：
- **纯 CPU 框架**（`llama_cpp`、`ollama`、`triton_server`、`lm_eval_harness`、`opencompass`、`evalscope`、`lighteval`、`inspect_ai`、`harbor`、`ragas`、`deepeval`、`promptfoo`、`guidellm`、`genai_perf`）：直接一行构建，Mac 与普通 Linux 均可运行：
  ```bash
  docker build -f docker/frameworks/Dockerfile.evaluation --target evalscope     -t multivac-rsi-framework:evalscope .
  ```
- **GPU 训练 / 推理框架**（13 个训练 + `lmdeploy`/`ray_serve`/`vlmevalkit`/`lmms_eval`）：在 NVIDIA GPU Linux 机器上先建一次共享底座，再按需构建目标框架：
  ```bash
  docker build -f docker/frameworks/Dockerfile.gpu-base --target gpu-base     -t multivac-rsi-framework:gpu-base .
  docker build -f docker/frameworks/Dockerfile.training --target verl     -t multivac-rsi-framework:verl .
  ```
- **上游已有官方大镜像的框架**（`vllm`、`sglang`、`tensorrt_llm`、`triton_server`、`tgi`、`ollama`）：可直接 `docker pull` 官方地址，或用 `docker/frameworks/Dockerfile.inference` 对应 target 构建验证。

### 11.5 本地容器运行配置要点与高频排障速查

| 场景 / 报错 | 原因与标准配法 |
| :--- | :--- |
| `evaluation workspace must be a separate direct run child` | `compute.options.workspace_root` 必须设为 `"{run_dir}"`（不能设成 `"{run_dir}/workspace"`）。 |
| 多层 L2/L3 预检报 `lower_ssh=true` 不兼容 | 本地容器无 `sshd`（后端不实现 `DirectSshBackend`），在多层配置中设 `"lower_ssh": false`。 |
| 容器内连宿主代理失败 | `DockerSiblingBackend` 已对非离线容器自动注入 `--add-host host.docker.internal:host-gateway`；配置中 `advertise_host` 填 `"host.docker.internal"` 即可。 |
| 复用内置示例作 L3 `base_config` 报缺少 `egress_proxy` | 通过 `--config <外部配置>` 启动时，既可以直接把 `base_config` 指向自己的外部 `.json` 文件，也可以在 `base_patch` 中将 `HTTP_PROXY`/`HTTPS_PROXY` 置为 `null`（平台会在占位符检查前先应用清理）。 |
| 笔记本提示剩余磁盘低于 `300 GiB` | 在 `site.json` 的 `storage` 块调低 `min_free_bytes` 与 `warn_free_bytes`。 |
| 推送代码前检查隐私与站点信息泄露 | 运行 `python scripts/site_leak_check.py .` 与 `python scripts/site_leak_check.py --history HEAD`。 |


## 12. Pure-CUDA Embodied Simulation (SpatialRT: Zero EGL / Zero Xid 109)

For embodied RSI on headless datacenter GPU pools (A100 / A800 / H100 / H200) where
OpenGL/EGL graphics contexts are forbidden or trigger NVIDIA Xid 109 errors, use the
decoupled `plugins/multivac-rsi-evals-spatialrt` plugin together with the public pure-CUDA
images in `docker/spatialrt/Dockerfile`:

- **Route 1 (`spatialrt-nav3d`)**: Pure-CUDA 3D visual navigation (`OpenFlyV2SplitSpaceAdapter` + `WorldMutator` counterfactual obstacles).
  ```bash
  docker build --target spatialrt-nav3d -t multivac-rsi/spatialrt-nav3d:0.1.0 docker/spatialrt
  ```
- **Route 2 (`spatialrt-isaaclab`)**: Headless Isaac Lab 3.0 (Newton/Warp) + SpatialRT dual-camera RGB-D tabletop manipulation.
  ```bash
  docker build --target spatialrt-isaaclab -t multivac-rsi/spatialrt-isaaclab:3.0.0 docker/spatialrt
  ```

Both tracks expose three decoupled layers:
1. **Model Control Interface (`env_api.py`)**: Vectorized GPU FP16 RGB-D + state observations and continuous actions (`SpatialRTNav3DEnv`, `SpatialRTIsaacLabEnv`, `LoadedPolicy`).
2. **Train-Split Data & Online RL Collector (`collector.py` / `multivac-spatialrt-collect`)**: Strictly restricted to `--split train` (held-out `dev`/`validation`/`test` splits raise `PermissionError`); supports offline trajectory export (`--mode offline`) and zero-copy GPU group rollouts for Flow-GRPO/PPO (`--mode grpo`).
3. **Held-out Evaluation Plugins (`spatialrt-nav3d`, `spatialrt-isaaclab`)**: Require `required_devices = []` (no `egl` device), enforce `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, and assert `/proc/self/maps` loads zero `libEGL`/`libGL`/`libVulkan` libraries on every scored run.
