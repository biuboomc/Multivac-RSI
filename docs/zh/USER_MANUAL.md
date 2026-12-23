# 用户手册

本文面向拥有**自有算力**和**自有任务**、并希望将两者接入 Multivac-RSI 的用户。全文按你的实际操作顺序组织，文中的每一条命令在写入文档前均已在干净的代码检出（clean checkout）上实际执行验证。

平台运行单一循环——观察（observe）、变更（change）、实验（experiment）——仅需一份配置文件即可完整描述一项研究工作：任务定义、所用模型、评分方式、待改进对象以及底层算力。**Agent** 决定研究方向；**Host** 掌管权限、预算、固定评测与审计轨迹。因此，将平台适配到你的工作场景几乎总是编写配置，而非编写代码。你在平台上真正需要*注册*（register）的对象只有三类：设备、库与算法（参见[三类注册对象](REGISTRATIONS.md)）。

**如果由 AI 智能体代你执行部署**，请改读 [`skills/multivac-deploy/SKILL.md`](../../skills/multivac-deploy/SKILL.md)：它将同一路径组织为每步均附带成功判据的决策流，并提供三个脚本，分别用于探测机器环境、生成可运行的任务套件（task bundle）以及校验套件。该技能面向*操作与运维*平台的人员；而平台自身位于 `src/multivac_rsi/runner/skills_data/` 下的技能，则是在运行过程中注入研究 Agent 的 harness 配置档案中的，两者虽同名但并非同一概念。

## 本文与其他文档的关系

| 页面 | 内容定位 |
|---|---|
| 本文 | 面向外部用户的接入路径（原版为英文，本文为中文版），采用免安装的模块命令形式 |
| [使用指南](USAGE.md) | 面向运维操作人员的指南（中文）：启动运行、控制台使用、分数解读与空间回收 |
| [部署指南](DEPLOYMENT_GUIDE.md) | 面向部署人员的指南（中文）：共十节，每节均附带完成度测试，专为搭建私有环境的 AI 智能体编写 |
| [配置参考](../../examples/run_configs/README_zh.md) | 仓库中所有已提交的示例运行配置及其用途说明 |

上述两份指南在给出命令时，采用的是安装后的控制台脚本形式（如 `multivac-rsi-run`、`multivac-rsi-monitor`、`pip install -e .[dev]`）。本文则采用 Python 模块调用形式，无需安装任何包即可在全新的代码检出中直接运行；[附录 A](#附录-a--安装与免安装模式下的命令对照) 给出了两者的逐一对应关系。两种形式均真实有效。如需了解超出本文范围的细节，请直接查阅对应链接而不要自行猜测：这三份文档旨在保持一致，若存在出入，以最近一次核验过的本文为准。

**在采信任何数值结果之前请务必先阅读：**[发布说明](RELEASE_NOTES.md)将*尚未证实*的事项置于首位，而[已知问题](KNOWN_ISSUES.md)则列出了真实存在的缺陷及其表现症状——其中多项症状看起来与代码损坏几乎一模一样。

## 1. 安装与首次检查

```bash
git clone <this repository> && cd <it>
pip install 'pytest>=8'
export PYTHONPATH=src
python3 -m multivac_rsi.snapshot_metadata .
python3 -m pytest
```

关于这五行命令，有四点需要说明。

**软件包直接从检出目录运行，无需安装。** 本文中的每条命令都通过 `PYTHONPATH=src` 定位代码。执行 `pip install .` 会把源码复制到 `site-packages` 中，此后在任何位置执行 `import multivac_rsi` 都会命中那份副本而非你的检出目录；而 `pip install -e .[dev]` 则是可行的，并且会额外为你安装控制台脚本。

**`snapshot_metadata` 这一行不可跳过。** `src/multivac_rsi.egg-info` 属于构建产物并已被 git 忽略，因此全新克隆的仓库或新建的 worktree 中并不包含它。缺少该目录时，`importlib.metadata` 无法发现该发行包，*所有* entry-point 分组都会解析为零个条目，测试套件也会在收集阶段直接报错——看起来就像代码坏了一样，这正是[已知问题](KNOWN_ISSUES.md)中的第 3 项。该命令仅读取 `pyproject.toml`，不会调用 setuptools，因此机器上的 setuptools 版本过旧也无妨。切勿使用 `pip install -e .` 来生成它，也不要使用 `pip wheel --no-deps --no-build-isolation .`——在 setuptools 59.6.0 下，后者会静默构建出 `UNKNOWN-0.0.0` 并以状态码 0 退出。

**不要给 pytest 额外加上 `-q`。** 现有配置已经省略了冗余输出；再加一个 `-q` 会叠加成 `-qq`，甚至连最后的 `N passed` 汇总行都会被隐藏。如果在不属于你个人的检出目录上运行测试，请加上 `-p no:cacheprovider --basetemp=<a short path of your own>`：前者避免在他人目录树中生成 `.pytest_cache`，后者避免你的临时文件落入其他测试套件可能正在使用的默认路径——并且在启动测试前请确认没有其他人正在同时运行测试套件，因为并发运行会导致双方对时序敏感的测试用例互相失败。

**测试套件不会触碰任何真实外部资源。** 它仅使用本地替身（stand-in）与模拟后端（mock backend）：不访问集群、不调用模型、不发起网络请求。具体规则详见[测试安全规范](TEST_SAFETY.md)。

本文中的每一条命令在写入前均已在干净检出上实际运行过，唯一的例外在此明确标出：上面的 `pip install` 行。执行核验的那台机器原本就已安装 pytest 9.1.1，若为了验证该命令而重新安装包，反而会改动机器环境而非单纯检验命令本身。*已经*核验的是版本要求——整个测试套件可在 pytest 9.1.1 上通过，而最低版本下限则取自 README 的快速开始章节。同理，§2 中的 `scripts/install_git_hooks.sh` 与 §7 中的 SSH 隧道命令直接引用自[部署指南](DEPLOYMENT_GUIDE.md)而未在核验机上直接执行：前者会写入该仓库所有 worktree 共享的 `core.hooksPath`，后者在本地没有需要建立隧道的目标主机。

接下来校验一份已提交的运行配置。下面这份配置完全不需要任何站点配置值（site values），非常适合在尚未完成任何环境配置的机器上作为第一条验证命令：

```bash
python3 -m multivac_rsi.run_config examples/run_configs/library_arc_cpu.json --check
```

```json
{"ok": true, "mode": "configuration_check", "task_id": "library-arc-cpu",
 "transport": "local_process", "backend": "local", "driver": {"kind": "local_serve", "...": "..."}}
```

`--check` 会校验配置文件并加载任务包，但不会导入任何插件。`--check-plugins` 则还会导入所选的任务准备（task-setup）插件与评测插件，并对照 Python 函数签名校验其参数。两者都不会实例化运行对象、调用模型、测试后端的真实能力或确认容器镜像是否存在。请参阅[配置检查究竟证明了什么](../WHAT_A_CHECK_PROVES.md)，以及本文 §9 中经*实测*确认在检查通过后仍可能遗漏的问题。

## 2. 站点配置文件（Site File）

你所在部署环境中的真实参数——主机地址、存储根目录、镜像仓库、配额组、凭据文件路径——保存在**每台机器唯一的一份文件中，且位于所有代码检出目录之外**：

```bash
mkdir -p ~/.config/multivac-rsi
cp -n examples/sites/example.json ~/.config/multivac-rsi/site.json
chmod 600 ~/.config/multivac-rsi/site.json
```

这里的 `-n` 绝非可有可无的修饰。该文件是这些环境参数的唯一副本，一旦不慎用 `cp` 覆盖就会彻底毁掉原有配置。

提交进代码仓库的配置文件绝不携带任何真实环境值；它们一律写成 `{site:NAME}` 占位符，由 `scripts/launch_example.py` 在启动时完成绑定。必填字段如下：

| 字段 | 含义 |
|---|---|
| `schema_version` | `multivac_rsi.site.v1` |
| `control_host` | worker 连接统一门控（Gate）与 Driver 代理所使用的地址 |
| `snapshots_root` | 只读源码快照的归档目录 |
| `runs_root` | 运行目录（run directory）的写入根目录 |
| `records_root` | 启动记录（launch record）的写入根目录 |
| `python` | 控制器（controller）所使用的 Python 解释器路径 |
| `tmp_root` | 控制器的临时目录——路径应尽量保持简短，因为 Unix 域套接字路径存在 108 字节的长度上限 |

此外可按需配置以下字段：`credential_files`（环境变量名到保存对应密钥文件的映射）、`controller_profile`、`no_proxy`、`egress_proxy`、`operator_ssh`、`web_public_base`、`storage`（含 `min_free_bytes` 与 `warn_free_bytes`）、使用 rjob 后端时的各个 `rjob_*` 字段，以及 `values`。

**配置文件中以 `{site:NAME}` 引用的所有参数一律放在 `values` 下。** 键名必须采用 `lower_snake_case`，值必须为**非空字符串**——此处不存在“空值”的概念，因此如果某个部署环境没有额外的包索引源，应直接省略该键，而不是写成 `""`（写成空字符串会导致整份站点配置被拒绝）。向 `values` 中新增键名无需修改任何代码。但新增*顶层*字段则是一次全局切换（flag day）：仍在运行中的任务携带的是其启动时的代码快照，而站点配置文件是全局共享的，运行中的旧代码一旦遇到无法识别的顶层键，就会拒绝**整份**站点配置，而不会仅仅忽略该未知键。

执行以下命令进行校验：

```bash
python3 -c "from multivac_rsi.site_profile import load_site, machine_profile; load_site(machine_profile()); print('site profile loads')"
python3 -I scripts/site_leak_check.py
git status --short examples/sites/
```

第一条命令会打印 `site profile loads`。第二条命令以状态码 0 退出。第三条命令没有任何输出：将站点文件放在代码检出目录内是 2026 年 11 月之前的旧位置，目前仍保留读取兼容以免旧检出失效，但不应再在该位置新建站点配置。

如果某台机器没有任何部署环境值（例如只是克隆仓库来跑测试的开发者），则无需进行任何配置：只要 `~/.config/multivac-rsi` 目录不存在，泄漏检查就会直接通过。但如果机器上*存在*该目录却没有站点配置文件，检查脚本会拒绝执行而非放行；此时可以通过 `touch ~/.config/multivac-rsi/no-site-profile` 显式声明“有意不配置站点档案”。该标记文件可以让泄漏检查通过，但它**不能**满足 `scripts/launch_example.py` 的要求——尽管启动脚本的拒绝提示文本中将该标记列为第三种解决方式，启动脚本实际只检查是否找到了有效的站点配置文件。

安装 pre-push 钩子防护，这是真正阻止站点敏感值离开本机的防线：

```bash
scripts/install_git_hooks.sh           # 在包含多个 worktree 的仓库中请加上 --vendor
```

它会配置统一的 `core.hooksPath` 并调用 `scripts/site_leak_check.py`。该检查分为互补的两半，分别回答不同的问题：一半将代码与你本机站点配置文件中的真实值进行比对；另一半则扫描所有*形态上*像 IP/网络地址或组织内部主机名、且不属于文档保留示例格式的字符串。后一半检查无需站点配置文件，因此可在任何机器、任何分支上运行。由于检查输出经常会被粘贴到日志中，它只会报告匹配到的形态类别、文件名与行号——绝不会打印匹配到的原文内容。

更详尽的说明请参阅[部署指南](DEPLOYMENT_GUIDE.md) §3。

## 3. 接入自有算力

一个算力后端（compute backend）对应一类计算设备。位于其上的所有层级——网关、租约（lease）、服务与主循环——都无需关心某个租约究竟是容器、调度器作业、Pod 还是远程 API 调用。

### 内置算力后端

| 名称 | 实现形式 | 适用场景 |
|---|---|---|
| `local` | 与控制器同机的本地子进程 | 校验配置；运行单元测试 |
| `docker` | 通过 Docker CLI 管理的同级容器 | 在单机上执行首次真实运行 |
| `rjob` | rjob/rlaunch 集群作业 | 真实的多单元集群运行；需在站点配置中填写 `rjob_*` 字段 |
| `mock-rjob`, `mock-sandbox` | 测试替身 | 仅供测试使用；不会创建任何真实资源 |

```json
{"compute": {"backend": "docker", "options": {"workspace_root": "{run_dir}/workspace"}}}
```

`options` 会原样传递给后端工厂函数，并支持使用 `{run_dir}`、`{config_dir}` 与 `{site:NAME}` 占位符。

**在规划首次运行前，务必了解 `local` 后端的两项限制。** 第一，它与控制器共享文件系统且不实施任何网络隔离，因此绝不能存放私有评测数据；在该后端上运行时，必须将评测插件的 `require_offline: false` 显式打开——正是这一行配置允许候选程序在计分期间访问网络，也正是这一行配置绝不能被带到*具备*隔离能力的正式后端上。第二，它没有实现 Host 可见的共享挂载，而 `configured` 任务准备流程需要依赖共享挂载来初始化 Agent 的提交工作区。目前只有 `docker`（配置了 `workspace_root` 时）和 `rjob` 实现了 `host_mount_path` / `agent_mount_path`。实测结果如下：

- `configured` + `agent.transport: local_process` →
  `worker_ready task setup requires compute_worker transport`
- `configured` + `compute_worker` + `local` →
  `BackendError: compute backend has no Host shared mount capability`

这两种报错都会在**所有配置检查均已通过之后**才出现。因此在没有容器运行时的机器上，`local` 所能达到的真实上限就是“验证配置本身无误”。

**而 `docker` 后端也有其自身的能力上限**（同样经过实测确认）。运行确实可以在 `docker` 上启动：Agent 会话能够执行真实的对话轮次，参考程序（reference program）也会被冻结并在独立计算单元中运行。但随后会遇到两处阻碍，根源都在于后端以 root 身份配合 `--cap-drop ALL` 运行容器单元，导致 root 失去了 `CAP_DAC_OVERRIDE` 权限：其一，当镜像中的 `/workspace` 归属于非 root 用户时，工作区准备阶段会报错 `mkdir: cannot create directory '/workspace/.rsi': Permission denied`（解决方法是将 `agent.worker.workdir` 指向 `/tmp/agent`）；其二，`solver-checker` 评测随后会因 `solver lease could not clear an instance` 而失败，因为失去了该权限的容器内 root 无法删除由宿主机 `docker cp` 拷入且保留宿主机属主的文件。第二个问题无法仅靠修改配置解决。

因此，若要**完整跑通**这一路线，需要使用 `rjob`（平台自身的 CPU 求解器任务均在此后端上运行），或者由你自行编写一个满足以下条件的后端：实现 `host_mount_path` / `agent_mount_path`，诚实声明支持 `NetworkMode.NONE` 的 `protected_runtime`，并能在不依赖 `CAP_DAC_OVERRIDE` 的前提下管理 Host 拷入的文件。尽管如此，`docker` 依然是首次观察整个改进循环运转情况的理想选择。

### 租约允许落地的目标位置

在基于调度器的后端上，每一个租约都会被提交到特定的**配额目标（quota target）**——在 `rjob` 体系中即计费组（charged group）与命名空间（namespace）——最终由调度器而非平台决定是否有节点接纳该作业。关于这一点有两个关键事实，它们直接决定了你的首次真实运行能否启动，且没有任何静态检查能提前发现它们。

**配额目标按显卡数量切分。** 实际部署环境通常会为 GPU 作业和纯 CPU 作业分别划分不同的配额，因此每个计算单元携带两组字段：不申请显卡（0 卡）的租约使用 `charged_group`、`namespace`、`ssh_namespace`、`private_machine`；申请显卡的租约使用 `gpu_charged_group`、`gpu_namespace`、`gpu_ssh_namespace`、`gpu_private_machine`。如果部署环境只声明了一套配额（在引入按卡切分机制之前所有环境皆是如此），带卡租约会自动回退使用 0 卡配额字段。

**无论执行什么任务，每次运行都至少需要一个 0 卡租约。** Agent 自身的租约不占用显卡；在 `solver-checker` 评测中，solver 与 checker 租约同样不占卡。因此，如果某个部署环境的默认配额目标只有 GPU 配额而没有 CPU 配额，那么就连纯 CPU 任务也无法启动；如果某个配额目标虽然授予了配额，但名下没有任何机器匹配其自身的节点选择器（selector），作业同样无法被调度落地。

**遇到此类问题时的实际表现。** 没有任何前置步骤会报错拒绝：`--check`、`--check-plugins` 与 `--check-only` 全部通过，启动命令执行成功，控制器正常拉起，随后租约便一直停留在调度器的排队队列中。调度器自身返回的状态文本就是完整的诊断依据，通常表现为以下两种形式之一：其一是点明拒绝资源的配额不足报错（例如 `insufficient group quota: cpu : 2/0 memory : 8.0Gi/0.0Gi`——说明目标配额组存在，但你所申请的资源配额为零）；其二是点明标签不匹配的调度失败报错（例如 `0/<N> nodes are unavailable: <N> task node selector does not match node labels`——说明该目标下没有任何机器匹配提交作业所携带的节点选择器）。这两种文本均来自集群调度器而非平台，具体措辞取决于你所在集群的实现。

**排队等待有超时上限，但耗时并不短。** `placement_timeout_s` 规定了一个租约在网关中止它、确认资源释放并以 `stop: placement_timeout` 结束整次运行之前，最多可以在队列中等待多久。该超时按租约角色解析，优先级依次为：计算单元自身配置的数值、运行级 `overrides.placement_timeout_s`、站点配置文件中的 `placement_timeout_s`，最后是平台默认值——**大多数角色默认为 1800 秒，而四个可持卡角色（`train`、`infer`、`worker`、`heval`）默认为 7200 秒**。决定默认值的是*角色*而非实际申请的卡数，因此一个永远无法落地的 0 卡 `worker` 租约也会在等待整整两小时后才结束运行。将该值设为 `0` 可禁用超时上限。当超时触发时，账本（ledger）会写入一条 `placement timeout` 记录，并在 `scheduler_reason` 字段中保存停止租约前读取到的调度器最后状态信息（必须在停止前读取，因为作业一旦停止，其事件记录就不再保留此前排队等待的原因），同时附带 `role`、`label`、`gpu`、`waited_s` 与 `bound_s`。这条记录便是解释整次运行为何寸步未进的事后凭证；而在租约仍在排队尚未超时期间，账本中还没有这条记录，此时应直接查看集群调度器自身的队列状态。

**如何声明配额目标。** 凡是对整个部署环境恒定成立的参数，都应写入站点配置文件：`rjob_charged_group`、`rjob_ssh_namespace`、`rjob_private_machine`（设为 `""` 表示不发送任何节点选择器，与手动提交作业的默认行为一致），以及带卡一侧的 `rjob_gpu_charged_group`、`rjob_gpu_namespace`、`rjob_gpu_ssh_namespace`、`rjob_gpu_private_machine`。一旦通过 `rjob_gpu_charged_group` 按卡数拆分了配额组，`rjob_charged_group` 就必须指向供 0 卡租约计费的配额组——即既能接收 0 卡作业、又拥有可用节点来放置该作业的组——因为所有未显式指定资源池的计算单元都会将它用于 worker、Agent 与评测器租约。如果某个配额组接收了 0 卡作业却永远无法将其调度到节点上，单凭站点配置文件本身无法暴露这一问题，运行只会一直等到调度超时（`stop: placement_timeout`）为止；正因如此，使用下方的运行级 `placement` 配置块才是最可靠的声明方式。此外，有一个 0 卡字段在站点配置文件中没有对应项——`namespace`——因此如果部署环境的 CPU 资源池位于独立的命名空间中，就必须在每次运行中显式声明。这应当写在**运行级 `placement` 配置块**中，所有 `rjob` 体系的计算单元对于自身未单独设置的字段都会自动继承该配置块：

```json
{"placement": {"charged_group": "{site:cpu_charged_group}",
               "namespace": "{site:cpu_namespace}",
               "ssh_namespace": "{site:cpu_namespace}",
               "private_machine": "group"}}
```

上述配置块即对应 `examples/config_fragments/rjob_cpu_shared_pool.json`，可通过 `--patch rjob_cpu_shared_pool` 叠加启用。对于同时希望将带卡租约放入指定 GPU 资源池的部署环境，`compute_zero_card_cpu_quota` 提供了同样思路的配置片段。

**将配置写在哪一层，其影响远比表面看起来更大。** 运行级的顶层 `placement` 会覆盖本次运行的每一个计算单元——包括顶层 `compute`、评测环节的 `evaluator_compute`、容器计算单元以及内联的下层运行（inlined lower layer）。而把同样的字段写在 `compute.options` 下时，它们只会作用于那一个 `compute` 小节，对其他部分毫无影响；于是对于包含独立 `evaluator_compute` 的配置，solver 和 checker 租约依然会落回站点默认配置——恰恰就是最容易卡住的那些租约。因此，请务必将配额目标写成顶层 `placement`，而不要写成 `compute.options`——上述两个配置片段如今均已采用这一写法，`tests/test_config_fragments.py` 中也维护着尚未迁移的旧片段精确清单。优先级顺序为：计算单元级 > 运行级 > 站点默认值，且 0 卡目标配置**作为一个整体块继承**——只要某个计算单元显式指定了其中任何一个字段，该单元就会保留其自身的一整套 0 卡目标配置而不再部分继承。[配置化运行入口](CONFIGURED_RUN_ENTRY.md)列出了完整字段清单与分层继承规则，具体实现代码见 `src/multivac_rsi/placement.py`。

### 编写自定义算力后端

如果你的运行环境属于其他类型——例如 Slurm、Kubernetes、云厂商 API、SSH 机器池或科研仪器——请实现 `src/multivac_rsi/compute/backend.py` 中定义的协议：`capabilities`、`provision`、`status`、`exec`、`copy_in`、`copy_out`、`logs`、`usage`、`destroy`，以及可选的 `open_channel`。必须严格遵守以下硬性准则（详见[适配器契约](ADAPTER_CONTRACT.md)与[部署指南](DEPLOYMENT_GUIDE.md) §4）：

1. **`capabilities()` 只声明你真正强制执行的能力。** 未经度量的指标应填 `None`，绝不能填 `0`。网关会将请求与能力声明逐项比对，一旦不满足即**直接拒绝**——它绝不会暗中切换后端，也绝不会静默降级运行。
2. **密钥与凭据必须严格留在适配器内部。** SSH 私钥、调度器令牌、镜像仓库密码绝不能出现在 `MachineEntry`、统一门控响应、Agent 工作区、产物文件或 git 记录中。
3. **`exec` 返回非零退出码属于正常执行结果。** 仅在底层基础设施发生故障时才抛出 `BackendError`。当拷出源路径不存在时，`copy_out` 应抛出 `FileNotFoundError`，同时租约保持 READY 状态——因为那是 Agent 自身的操作失误。
4. **资源抢占应体现为 `status() == "preempted"`**，网关据此将该租约标记为失败且不计入配额账单。
5. **资源上限由 `BudgetSpec` 与角色策略共同定义**，超限请求会被直接以 `resource_limit` 拒绝，绝不会静默截断（clamp）。最终生效的资源请求必须同时满足预算、角色策略与 `capabilities()` 三者的约束。

请在你的自有 Python 发行包中注册该后端；平台在该 entry-point 分组下未内置任何条目，因此无需改动平台源码：

```toml
[project.entry-points."multivac_rsi.backends"]
my-cluster = "my_package.compute:backend_factory"
```

```json
{"plugins": {"compute": ["my-cluster"]},
 "compute": {"backend": "my-cluster", "options": {"...": "..."}}}
```

平台只会按需导入 `plugins.compute` 中点名列出的 entry point；名称缺失或存在歧义会在导入前直接报错失败，且插件不得占用内置后端名称。对于单元测试或嵌入式宿主场景，也可以使用进程内注册（`multivac_rsi.compute.backends.register`）。

请使用一致性测试套件验证你的后端实现（覆盖 provision → status → exec → 文件拷入拷出往返 → destroy 全链路）：

```bash
python3 -m pytest tests/conformance/test_backend_conformance.py
```

将你的后端加入该文件的 `BACKENDS` 列表，或者在你自己的 CI 中对同一组测试进行参数化运行。声明支持 `tracked_executions` 或 `retained_resources` 的后端还必须通过同目录下对应的一致性测试。最后手动执行一次冒烟测试：申请一个 CPU 租约、执行一次 `echo`、拷回一个文件、释放租约。

你的算力后端会被自动包装为具备统一描述、状态机以及执行记录（写入 `<run_dir>/compute_device.jsonl`）的标准设备（参见[设备规范](SCP_LAB_COMPUTE_PROFILE.md)）。你无需为此编写额外代码，但必须保证正确的故障语义：对于具有副作用且无法确认最终结果的调用，系统会将其记录为 `unknown`，且绝不自动重试。

### 非算类设备

算力后端专门用于执行命令与传输文件的计算资源。其他一切外部系统均通过各自对应的适配器类型接入，并以 `kind/name` 的形式注册在 `multivac_rsi.adapters` 下（参见[注册机制](REGISTRATIONS.md)与[部署指南](DEPLOYMENT_GUIDE.md) §6）：

| 接入对象 | 类型标识（Kind） | 核心方法 |
|---|---|---|
| 仿真器、浏览器、机器人、实验仪器 | `environment/<name>` | `reset`, `observe`, `act`, `snapshot`, `restore`, `close` |
| 托管目标推理模型的服务系统 | `serving/<name>` | `deploy`, `health`, `infer`, `handover`, `stop` |
| 评测系统 | `evaluation_backend/<name>` | 见 §4 |
| 产物存储系统 | `artifact/<name>` | `freeze`, `fingerprint`, `store`, `restore` |

Agent 永远不会直接调用任何设备。它只能向统一门控发起请求（`multivac-rsi lease …`），请求必须依次通过权限、预算与能力校验，随后才会有实际操作被执行并留下审计记录。评测专用角色（`heval`、`judge`）则完全禁止由 Agent 发起申请。

## 4. 接入自有任务

首先回答一个核心问题：**单次尝试（attempt）产出什么，又由什么来给它打分？** 这个问题的答案决定了接入路线，而且大多数任务完全不需要编写新代码。

| 单次尝试的产出形式 | 推荐接入路线 |
|---|---|
| 读取输入并写出输出的程序，由你现有的检查器（checker）打分 | 使用 `solver-checker` 评测插件 |
| 保存在 JSON 文件中的答案，对照私有标准答案（answer key）计分 | 使用 `examples/plugins/json_accuracy`，或 `command` 适配器 |
| 任何可通过单条命令完成打分并写出 `receipt.json` 的产物 | 使用已注册的 `command` 评测适配器 |
| 模型权重，或基于 lm-evaluation-harness / Inspect AI 的评测集 | 使用现有评测插件——参见[评测适配器](EVALUATION_ADAPTERS.md) |
| 不属于以上任何一种 | 编写自定义评测后端 |

### 任务包（Task Package）

一个任务包就是一个目录，其中 `manifest.json` 是入口文件并索引其余文件（参见[任务包格式规范](TASK_PACKAGE.md)）：

```text
my_task/
  manifest.json          必需的入口清单
  task_spec.json         任务定义、角色策略、预算与反馈粒度
  opening_brief.md       Agent 首先阅读的开场简报
  agent_protocol.md      候选产物的提交契约
  targets.json           本任务包允许针对哪些 target id 运行
  evaluation.json        统一评测配置
  monitor_rules.json     提交内容必须声明的要素与禁止泄露的规则
  baseline/              每次尝试起步所基于的基线代码/产物
  checker/               评分检查器（当任务自带评分器时）
```

```bash
python3 -c "from multivac_rsi.task_package import load_task_package; print(load_task_package('examples/task_packages/demo_control').agent.to_dict()['package_id'])"
```

`task_spec.json` 中有两个部分的影响力远超其篇幅。**`roles`** 为每个角色（`agent`、`worker`、`infer`、`env`、`train`、`deploy`、`heval`、`judge`）定义一条策略：网络模式、GPU 上限、挂载项、是否允许持久会话、命令黑名单；其中 `agent_requestable` 列出了允许 Agent 申请的角色子集。**`extra.budget_ceilings`** 列出了运行期只允许收紧、不允许放宽的预算字段——如果不声明它，`overrides.budget` 会采用整块替换语义，运行配置便能自行调高预算上限。声明这些上限是任务包作者的职责，因为设定上限的权力必须归属于无法擅自抬高上限的一方。

Agent 可见的信息范围由平台固定，而非按任务自由配置：目标与预算摘要、允许的评测目标、开场简报、可读文件名列表、评分后端的**名称**，以及经过投影裁剪的 `TaskSpec`。完整的评测档案、数据存放路径、Host 持有的参考答案、密封数据集划分（sealed splits）、后端具体实现、验证器产物、角色安全策略、密钥凭据以及 Monitor 规则一律严格留在 Host 侧（参见[评测隔离机制](../HEVAL_ISOLATION.md)）。

在把这一隔离边界写进开场简报时，请注意措辞，避开直白的敏感词：任务包加载器一旦在 Agent 视图或开场简报文本的任何位置检测到 `gold`、`heldout`、`reward.json`、`profile_path` 或 `dataset_path`（仅 `golden` 例外），就会直接拒绝加载并报错 `task package agent view must not contain host-only marker 'gold'`。往往越是想把隔离边界解释清楚的那句话，越容易因为包含上述字眼而被加载器拒绝。

### 评测配置

评测配置保存在 `evaluation.json` 中，遵循模式 `multivac_rsi.evaluation_config.v1`。Host 读取完整配置；Agent 仅获取经 `agent_projection()` 投影后的公开视图。

```json
{
  "schema_version": "multivac_rsi.evaluation_config.v1",
  "config_id": "my-task",
  "benchmark": "My benchmark",
  "ownership": "agent_owned",
  "baseline": {"required": true, "comparison": "matched_reference_solver", "metric": "mean_gap"},
  "targets": [{
    "id": "main", "modality": "program", "adapter": "solver_checker",
    "suite": "My benchmark", "split": "validation",
    "candidate_kind": "solver_program", "feedback": "aggregate",
    "metrics": [{"id": "mean_gap", "direction": "minimize", "minimum_delta": 0.0}],
    "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 6},
    "resources": {"gpu": 0}
  }]
}
```

其中：`modality` 取值为 `llm` / `vlm` / `agent` / `program`；`adapter` 指定评测后端名称；`candidate_kind` 指明每次尝试提交的候选产物类型（如 `weights`、`final_model`、`source_patch`、`code`、`answers`、`solver_program` 等）；`feedback` 控制投影给 Agent 的反馈粒度；`evaluator_runtime` 保存仅对 Host 可见的评测镜像、依赖锁定文件与环境指纹。当设置 `ownership: "agent_owned"` 时，加载器还会额外要求配置 `task_spec.extra.iteration_stop`。

### 三个数据集划分，三种不同含义

`solver-checker` 插件将三个划分命名为 `dev`、`validation` 和 `test`，搞清它们各自的职责至关重要：

- **`dev`** 会被准备到 Agent 的工作区中，路径为 `dev/instances` 与 `dev/checker`——插件会自动将它们复制过去，并在 `.rsi/inventory.json` 中登记这两个路径，因此即使 `workspace.seed` 没有列出它们，开场简报也可以直接指引 Agent 访问。这是 Agent 唯一能够自行运行的样例集合，因此它必须与另外两个划分取自同一数据分布：如果 `dev` 划分更简单、规模更小或数据形态不同，就会诱导 Agent 去优化一个你最终根本不在测量的目标。三个划分的样本数量则不必相同。
- **`validation`** 用于给 Agent 的每次提交打分，也是 Agent 在迭代过程中直接针对其进行优化的反馈指标。
- **`test`** 仅在运行结束时评测一次，同时在被选中的最终候选程序*以及*同一次运行中重新测量的参考程序上执行。它是唯一能够回答“这次运行究竟有没有带来真实提升”的数字。

每个样本实例只能归属于唯一的一个划分（报错信息 `instances must belong to exactly one split` 来自评测插件而非平台核心），因为让 Agent 拿来练过手的样本绝不能再充当最终的保留测试集（held-out set）。

**样本目录内哪些文件可供候选程序读取。** 默认情况下是目录下的全部文件：求解器程序会直接拿到整个样本目录，Agent 工作区中的 `dev` 副本也是同一目录结构。如果某个任务在每个样本目录下存有标准答案（例如标签、期望输出或密钥文件），则必须在 `task_setup.options.evaluation.options.checker_only` 中用相对于样本目录的 glob 模式声明这些文件（如 `answer.json`、`**/answer.json`）。随后 Host 在为求解器租约及 Agent 的 `dev` 划分准备目录副本时会自动剔除这些文件，仅将完整目录提供给 checker，并在事后执行一次复查——**然而这次复查根本抓不住你最容易犯的那种配置错误。** 因为复查所问的是“副本中是否还有文件匹配某个 `checker_only` glob”，它使用的判定谓词与前一刻决定剔除哪些文件时完全相同，所有能被该谓词命中的文件刚刚都已经被剔除了；在一次审查中，我们对 99 种目录层级与 glob 组合进行了实测，结果该复查的拒绝报错（`a checker-only file survived the solver view of <id>`）触发了零次。文档声称它能拦截的典型场景——只写了 `checker_only: ["answer.json"]` 而同目录下还存在 `nested/answer.json`——恰恰会静默放行。因此，请务必为每个敏感文件同时写出它可能出现的每一层深度模式：既写 `answer.json` **也写** `**/answer.json`，因为 fnmatch 的 `**/` 要求路径中至少包含一个斜杠，单独写 `**/answer.json` 反而会放过顶层的 `answer.json`。此外，若将提示词文件列入 `checker_only`，系统会直接拒绝：`a prompt file is declared checker_only: a session would read what only the checker may`。

**样本目录内禁止包含符号链接（symlink）。** Host 使用 `shutil.copytree(symlinks=False)` 准备样本副本，因此符号链接的实际效果取决于它指向的目标。经实测，以下四种符号链接形态无一安全：指向目录的链接会将整棵目录树投递到源码扫描看不见的路径下（导致 glob 虽隐藏了 `real/answer.json`，拷出的副本中却依然带着 `link/answer.json`）；指向 `checker_only` 文件的链接会绕过针对原文件名编写的 glob 将文件内容带入副本；指向样本目录外部的链接会把外部文件字节偷带进样本中；而悬空损坏的链接则会导致 Host 自身的复制操作在评测中途抛出异常。第五种形态——指向同一样本目录内普通非敏感文件的链接——虽然运行行为正常，但出于严密性论证而非实测故障同样被一律禁止：它为同一份字节制造了第二条可读路径，意味着每条 glob 规则都得多覆盖一重路径，而直接使用普通文件完全可以替代它。

这一禁令真正会给你带来成本的场景，是多个样本共享同一份大型只读输入文件（人们往往习惯用符号链接避免把大文件复制上百份）。除了“硬拷 100 份”之外，有两种合规解法：要么把共享输入放在任务套件自身的数据目录中并在配置里指向它；要么配置 `checksums`，将数据源纳入平台自身的符号链接拦截体系。由于部署技能中的生成脚本默认不写入 `checksums`，按本文所述流程构建的任务套件不会触发平台层的链接拦截——正因如此，套件校验脚本选择无差别拦截所有五种链接形态，而非仅拦截已证实危险的形态。`check_task_bundle.py` 会拒绝全部符号链接并逐一指出链接路径与原因；评测插件在读取数据源时同样会拒绝链接（`source data must not contain links:`），但仅在配置了 `checksums` 时生效。

如果样本目录中放着标准答案却把 `checker_only` 留空，那么只要直接打开答案文件就能“解决”该任务——没有任何检查会报错，分数看起来也毫无异常，整次运行测量的就只是“读文件能力”。下文的 `check_task_bundle.py` 会针对同样经过过滤的目录副本运行参考程序，并扫描所有划分下的每一个样本实例，报告候选程序仍能读到的所有疑似答案文件（在前述禁止符号链接的前提下，这与直接扫描准备好的副本所得集合完全等价——正是禁止符号链接的规则保证了两者等价）——无论你是否声明了 glob 规则它都会执行扫描，因为“看似写了 glob 却漏掉某一层目录深度”恰恰是其他所有检查都不会报警的盲区。这是在正式启动运行前唯一能拦住此类泄漏的地方。

**每个划分该放多少个样本，平台不会主动追问你，但它直接决定了你的运行能否得出有效结论。** 仅有寥寥几个样本的保留测试集均值根本无法区分两个候选程序的优劣；§8 末尾给出的实测波动范围展示了它在数值上的具体表现。平台自带的求解器任务通常使用数十个样本实例，并切分为 3 到 8 个分片并行评测（`options.shards`，取值 1 到 64 的整数）。请准备足够多的样本，确保指标在样本间的自然波动远小于你据以做出决策的改进幅度。

增加样本数量后，没有任何机制会自动帮你重新核算预算。提高样本数会成倍放大每次评测的工作量，而 `task_spec.json` 中的 `wall_s`、`lease_count` 以及单样本超时 `solver.time_limit_s` 都是按初始样本规模估算的，务必同步调整。

**请逐个样本核查参考值（reference value），不要只看整体均值。** 如果某个样本的参考基线值恰好等于你提供的参考程序已经达到的水平，那么它在 Agent 的每一次尝试中都只会贡献一场平局——这会稀释整次运行赖以比较优劣的有效信号，而在其他任何检查中它看起来都与普通样本无异。只要划分的整体均值明显大于零，其中哪怕混入再多此类“无改进空间”的样本也会被掩盖。对于存在**封顶上限**的指标（如准确率 accuracy、F1、精确匹配率 exact match），这种现象属于结构性限制而非配置失误：一旦已知最优值触及理论上限，所有已被参考程序完美解决的样本就最多只能打平；此时的解决之道是换用难度更高的数据集划分，而非修改参考值。

**更高的反馈集得分不等于更高的真实任务得分。** 在平台自身的 `epfl-lut6-synthesis` 任务所做的一次成对对比实验中，在反馈划分（validation）上胜出的实验组在保留测试集（test）上反而落败——两边的排名完全反转。同一个冻结的参考求解器在 validation 上的得分为 1.5773059818086757，而在 test 上的得分为 1.9255725086499347。切勿将反馈集得分作为最终实验结论对外报告。

### 编写自定义评测插件（确有必要时）

最小化的可安装示例是 `examples/plugins/json_accuracy`：它将候选 JSON 文件与 Host 私有的标准答案进行比对并返回 `accuracy`，既不调用模型，也不执行任何候选代码。`examples/plugins/user_process` 则更进一步，同时注册了一个算力后端与一个源码程序评测器。

```toml
[project.entry-points."multivac_rsi.adapters"]
"evaluation_backend/my-evaluator" = "my_package.evaluation:backend_factory"
```

```json
{"plugins": {"adapters": ["evaluation_backend.my-evaluator"]}}
```

`ThreadedEvaluationBackend` 提供了标准的 `evaluate` / `status` / `wait` / `cancel` / `resume` / `receipt` / `usage` 接口骨架。需要用到 GPU、容器或物理环境的评测器可在其工厂函数中声明 `runtime_context` 参数，从而使用由 Host 注入的 Compute、Artifact、Environment 与 Monitor 接口；它自身绝不持有调度器凭据，且必须在 `finally` 块中释放申请的每一项资源。无论你如何编写评测插件，都必须坚守三条不变量：第一，标准答案与评分器属于受 Host 信任的输入，Agent 绝不能对其拥有写权限；第二，环境指纹必须将插件源码、输入数据与答案字节绑定在一起；第三，`execution_context.candidate_sha256` 由评测代理（broker）统一注入，绝不能由插件自行设置。更多细节请参阅[评测适配器](EVALUATION_ADAPTERS.md)。

### 运行配置（Run Configuration）

一份运行配置文件完整定义了一次运行。各字段含义、占位符规则以及完整的 `overrides` 小节说明详见[部署技能的运行配置参考](../../skills/multivac-deploy/references/run-config.md)与[运行级访问策略](RUN_ACCESS_POLICY.md)；仓库中已提交的示例配置目录见[配置参考](../../examples/run_configs/README_zh.md)。初次编写运行配置时，绝大多数失败都源于以下三条路径解析规则：

- `package` 与 `run_dir` 是相对于**该配置文件自身所在目录**解析的，而非执行命令时的当前工作目录。
- `{run_dir}` 与 `{config_dir}` 可在 `compute.options` 和 `task_setup.options` 内部展开。而 `{site:NAME}` **仅**由 `scripts/launch_example.py` 负责绑定，因此使用了 `{site:NAME}` 的配置文件无法直接用 `python3 -m multivac_rsi.run_config` 单独完成校验。
- `launch_example --config <file>` 会将该配置文件复制到源码快照内部的 `examples/run_configs/caller_config.json`，因此配置中若使用了相对路径的 `package`，就会*在快照目录内部*进行相对解析，最终导致启动被拒绝并报错 `task package path not found: …/platform-snapshot-<commit>/examples/run_configs/package`。对于存放在代码仓库之外的运行配置文件，请一律使用绝对路径。

### 生成可直接运行的任务套件（Bundle）

与其从零手写上述所有文件，不如先生成一份已经能通过全部检查的任务套件，再把其中的占位问题替换为你自己的问题：

```bash
python3 -I skills/multivac-deploy/scripts/new_cpu_task.py \
    --output ~/my-task --repo . --task-id my-task \
    --harness dsh --base-url <your model base URL> --model <your model>
python3 -I skills/multivac-deploy/scripts/check_task_bundle.py ~/my-task/run_config.json
```

第一条命令会生成一个任务包、一个源码目录以及一份运行配置，内含一个特意预留了改进空间的占位优化问题（其参考程序故意未达最优，且生成脚本会拒绝生成没有预留改进空间的套件），同时附带一份 `NEXT_STEPS.md`，明确指出承载具体问题的四个文件。第二条命令则会按照配置中的命令行参数（argv）、输出文件名与时间上限实际运行你的参考程序，向求解器一侧传入与 Host 准备阶段一致的过滤后样本副本（剔除 `checker_only` 文件），同时向 checker 传入完整样本目录，输出 Host 将会计算出的得分；该脚本不导入任何平台内部模块，每次修改后反复运行开销极低。每次调用仅执行一个数据集划分，因此请记得对 `--split validation` 与 `--split test` 也分别运行一次。如果加上 `--backend docker --worker-image <name@sha256:…> --advertise-host <address>`，生成的套件还可直接启动容器运行。

请注意，该校验脚本并不是在受控租约中运行，这一区别决定了“校验通过”究竟意味着什么。它是**以你当前用户的身份**直接执行套件内的程序——继承你的环境变量（但会自动剔除形似凭据的变量并将其列在 `dropped_env` 中）、你的网络访问权限与文件系统权限，没有任何容器隔离——因此请仅在你信任的任务套件上直接运行它，对于不受信任的套件请使用 `--no-run` 仅作静态检查而不执行代码。此外，它不会运行你的评测容器镜像，因此在本地能跑通但依赖了评测镜像中所缺软件包的程序，到了正式运行时依然会失败；它也不会校验源码校验和（checksums），那正是 `--check` 的职责。

该脚本还会主动提醒你两个极易踩中、且能绕过所有启动前检查的配置陷阱：第一个是在设置 `objective: maximize` 的同时使用 `score: objective` 指标（此时单样本得分虽然是越大越好，但插件仍会无条件将指标方向声明为 `minimize`，评测代理也会用 `min()` 挑选优胜者——结果整次运行会挑出实测表现最差的候选程序；在平台修复此问题前，请一律将任务转化为最小化问题来表述）；第二个陷阱是参考值恰好等于你自带参考程序已经达到的输出水平（无论是在全部样本还是部分样本上）。

## 5. Agent 配置：Harness、模型、预算与自由度

### Harness

平台内置支持五种 harness：`claude-code`、`codex`、`dsh`、`opencode`、`pi`。同一个统一镜像内即可同时搭载全部五种引擎。

执行以下命令：

```bash
python3 -m multivac_rsi.harness_engine
```

即可打印完整的引擎注册表：列出每种引擎在镜像中所需的依赖、读取的设置项以及默认使用的通信协议。若指定了注册表之外的 id，运行会在第一行直接中止并报错 `unknown harness 'x'; known open-source adapters: claude-code, codex, dsh, opencode, pi`。外部发行包可以通过 `multivac_rsi.harness_engines` 注册新增引擎，但不得占用内置名称。切换 harness 只需叠加一个配置片段，无需改动任务定义（参见[Agent 驱动](AGENT_DRIVERS.md)与[Harness 可用性说明](HARNESS_AVAILABILITY.md)）：

```bash
python3 scripts/launch_example.py rsibench_aime26_configured my-run --patch agent_codex --check-only
```

在五种引擎中，`opencode` 与 `pi` 的实际演练次数最少：各自仅有 1 份示例配置，历史运行次数分别为 10 次与 7 次（相比之下 `dsh` 为 60 次、`codex` 为 55 次、`claude-code` 为 40 次），且在 R20 验收通过的四次运行中各占一次。这一统计数据及其对早期“零次运行、零份示例配置”表述的勘误详见[发布说明](RELEASE_NOTES.md)中的披露事项 3。此外，使用 `claude-code` 还必须在 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 中显式列名放行：镜像里已安装并不等同于策略上允许运行。

### 模型

`agent.driver` 决定驱动 Agent 思考的模型，它与任务自身的待优化目标模型（target model）是两条彼此独立的链路——除非配置中显式指定，否则任务中部署出来的生成模型不会自动变成驱动 Agent 的模型。

`kind` 可取 `openai_compatible`（任何兼容该协议的服务：vLLM、SGLang、LiteLLM、模型网关或云厂商 API）或 `local_serve`（显式声明的本地推理服务，平台绝不会根据地址自行推断）。`api_protocol` 可取 `chat_completions`、`responses` 或 `messages`，并由 `output_limit_parameter` 指定对应的最大输出长度参数名。由平台代为部署并专供 Agent 使用的模型服务则在 `driver_service` 下单独配置（参见[托管模型服务](MANAGED_DRIVER_SERVICES.md)）。

`api_key_env` 填写的是环境变量的**名称**，绝不能直接写入密钥明文。真实密钥值来自启动命令所在的 shell 环境，或来自站点配置文件中 `credential_files` 所指向的密钥文件（启动器仅会将其读入控制器进程的环境中）。如果缺少该环境变量，系统会给出如下提示：

```text
the controller environment lacks RSI_DRIVER_KEY (required by agent.driver api_key_env)
-- the run would fail when that code first reads it. Export it before launching
(the site profile's credential_files, or the launching shell)
```

建议启用 `driver_transport.kind: "budgeted_proxy"`。启用后，Agent 发出的所有模型请求都会经过控制器上的计量代理，消耗的 token 会实时计入本次运行的预算，同时可由 `bounds_plugin`（例如 `declared-api-limits`）约束单次响应的规模上限。如果不启用预算代理传输，即便启动检查全部通过，也无法对累计模型调用消耗提供任何约束保障。

### Worker 镜像

**平台不发布任何预构建好的容器镜像。** 你需要自行构建镜像，推送到算力后端可拉取的镜像仓库中，并将完整的、按摘要固定（digest-pinned）的镜像引用填入站点配置文件的 `values.agent_runner_image`；此后各运行配置只需写 `{site:agent_runner_image}`，无需逐一修改。构建所需的全部输入均为公开资源——基础镜像、仓库 `docker/agent-runner/wheels/` 下跟踪的平台 wheel 包，以及位于公开 npm 与 PyPI 上的各款 harness 引擎和 Claude Code。需要由你自行准备的只有三样：算力后端可访问的可写镜像仓库、一次访问公网 npm/PyPI 的构建机会（仅构建 `:full` 变体时需要），以及你自己的模型访问凭据。平台拒绝浮动标签（floating tags），所有镜像引用必须使用 `@sha256:...` 摘要固定。统一门控（Gate）的 TCP 连接未启用 TLS，因此 worker 到控制主机的通信路径应当位于受信任的内网，或走你所在环境提供的加密通道。详细构建步骤（包括逐项列出哪些资源可从外部获取、哪些不可获取的清单）请参阅 [Agent 运行器镜像](AGENT_RUNNER_IMAGE.md)。

### 预算与自由度

任务包提供默认基准；运行配置决定当次运行的具体边界，全程无需修改代码或改动任务包。[运行级访问策略](RUN_ACCESS_POLICY.md)以表格形式完整列出了所有可调开关及其放开的权限范围：分角色策略、哪些角色允许 Agent 申请、哪些仅供后台服务使用、各角色使用的镜像、向 Agent 公开哪些指标、反馈粒度、预算与停止规则、PROVISIONING 超时时间，以及当运行结束时已有评测分数却未作出最终选择时的处理策略。

有两项平台硬性上限不允许用户调高：单次运行在同一时刻最多只能持有 **8 张单卡 GPU**——超出时会报错 `max_concurrent_gpus=12 exceeds the platform ceiling of 8 GPUs at once for one run`——且单个租约申请的 GPU 数不得超过后端声明的 `max_gpu_per_lease`。任何超限的租约请求都会被直接以 `resource_limit` 拒绝，绝不会静默截断降配。

## 6. 启动运行

```bash
export RSI_DRIVER_KEY=...
python3 -m multivac_rsi.run_config ~/my-task/run_config.json --check
python3 -m multivac_rsi.run_config ~/my-task/run_config.json --check-plugins
python3 scripts/launch_example.py --config ~/my-task/run_config.json my-run-001 --check-only
python3 scripts/launch_example.py --config ~/my-task/run_config.json my-run-001
```

在执行最后一行正式启动命令前，请先检查系统资源：

```bash
free -m
df -h <runs_root>
python3 -m multivac_rsi.storage status --runs-root <runs_root> --store <store>
```

多层（layered）运行中每一层都会启动一个独立的控制器进程，因此多层栈所需的内存会随层数成比例增长。当剩余磁盘空间低于站点配置文件中的 `storage.min_free_bytes` 时，启动会被直接拒绝。

`launch_example.py` 在幕后依次完成了哪些工作，以及每一步为何关键：它会用 `git archive` 将当前**已提交**的 `HEAD` 导出为只读源码快照（`chmod -R a-w`），在快照内部生成发行包元数据，绑定站点配置文件中的各项参数，将绑定结果记录到 `launch.json`，在快照内部执行 `--check-plugins`，全部通过后才从该快照拉起控制器。因此，检出目录中尚未提交的本地修改不会进入实际运行；也正因如此，一旦检测到未提交修改，启动脚本会**列出这些文件并拒绝启动**，而不会悄悄跑起已提交的旧代码树：请先提交运行所需的改动，或者显式传入 `--allow-uncommitted` 有意基于已提交代码树启动（此时脚本会将被豁免的未提交文件路径记录在启动记录旁的 `launch_inputs.json` 中）。位于代码检出目录之外的任务套件修改则会像往常一样立即生效。此外，启动脚本默认还会对**配置文件中涉及的每一个模型服务**——包括 Agent 的 driver、下层运行的 driver、循环算子模型以及评测环节的 judge 或 monitor——实际发起一次最小化的计费补全探测（minimal completion），只要其中任何一个服务无法正常完成计费调用就会拒绝启动，并在 `driver_probe_refused` 中指明失败位置；同一服务若在多处被引用只会发起一次调用，其余引用位置会列在 `also_at` 中。传入 `--no-probe-driver` 可跳过所有模型探测，使运行的第一个对话轮次成为首次检验凭据有效性的时刻。

关于源码归档过程本身，有两处细节曾让运维人员踩过坑。第一，解压归档期间它会在 **stderr** 上输出进度（stdout 仅输出供外部脚本解析的那一条 JSON 摘要），因为在共享存储卷上这一步可能耗时数分钟，过去完全静默时极易让人误以为卡死。第二，它会先解压到快照目录旁的 `.archiving-<commit>-` 临时目录中，待全部完成后再原子重命名到位；这样即使归档中途会话断开（例如 `ssh` 掉线向 python 及其管道下游的 `tar` 发送了 SIGHUP），正式快照目录名依然保持空闲，下次启动即可重新归档。如果正式快照路径上已经残留着旧版启动器留下的半截目录树，脚本会报错 `is an incomplete archive of <commit>` 并给出将其移走的两条命令；脚本绝不会自动删除它，因为存储卷是共享的，可能仍有其他运行指向该路径。只要把启动命令放在 `tmux` 或 `nohup` 下执行，上述两种情况就都不会发生。

如果站点配置文件指定了 `controller_profile` 环境脚本，如今一旦该脚本执行失败，平台会**立即中止启动**并打印脚本路径及其退出状态码，而不再忽略错误继续往下走：因为带着只生效了一半的环境变量拉起控制器，终究会在后续模型请求无法路由或找不到二进制文件时更隐蔽地失败。如果环境脚本的最后一条命令存在无害失败的可能，请务必在末尾补上一条成功退出的收尾命令。

关于本节开头那前三条检查命令，有四个经实测确认的事实并不会直接体现在它们的输出里。第一，普通的 `--check` 完全不检查 `RSI_DRIVER_KEY`，即使未设置该变量也能通过；`--check-plugins` 则要求该环境变量*已设置*，否则拒绝并报错 `the controller environment lacks RSI_DRIVER_KEY (required by agent.driver api_key_env)`；但两者都不会校验变量值的真伪，填一个占位字符串同样能通过这两步。第二，`--check-only` 是在已经加载了站点配置环境的子 shell 中执行同一检查的，因此只要站点配置通过 `credential_files` 提供了密钥，即便你当前的交互式 shell 里没有导出该变量，第三行命令依然能通过——这意味着可能出现“第二行拒绝、第三行通过”的现象，而且 `--check-only` 通过并不能证明你当前的 shell 环境已经具备直接运行裸命令的条件。第三与第四，`--check-only` 执行完毕后会在 `snapshots_root` 下留下构建好的提交快照；它打印出的 `launch` 路径只是正式启动记录*本将写入*的位置，旁边的 `"recorded": false` 表明实际上并未写入启动记录。

**还有第五件事是上述所有检查命令都看不见的：集群调度器究竟会不会接纳本次运行的租约。** 一次通过了全部检查、顺利启动并拉起了控制器的运行，只要其 0 卡租约无处落地，就会一直在队列中干等——普通角色等待 1800 秒，可持卡角色等待 7200 秒，最终以 `stop: placement_timeout` 收场。在按卡数切分配额目标的集群上，这只需加一个 `--patch` 即可解决，而仓库中已提交的 CPU 示例配置本身并未自带该补丁片段；完整背景与写法请参阅前文[租约允许落地的目标位置](#租约允许落地的目标位置)。

常用启动参数：`--site`（切换另一份站点配置）、`--check-only`、`--patch <fragment>`（可重复指定，按出现顺序依次叠加）、`--allow-uncommitted`、`--parent-run`、`--from-node`。若要启动仓库内置的已提交示例而非你自己的配置文件，命令完全相同，只需将 `--config <file>` 替换为示例名称即可。

不带任何标志直接运行 `python3 -m multivac_rsi.run_config <file>` 同样可以直接从配置文件拉起运行——此时不生成源码快照、不写启动记录、也不做站点参数绑定。这种方式固然方便，但也放弃了源码快照所提供的可追溯性（provenance）。

## 7. 观察运行状态

```bash
python3 -m multivac_rsi.runs --list      # 打印一张汇总表后立即退出
python3 -m multivac_rsi.runs             # 启动终端交互控制台
python3 -m multivac_rsi.runs --web       # 以网页形式展示相同信息，仅绑定本地回环地址（loopback）
```

在不传 `--runs-root` 时，上述命令会自动读取站点配置文件中的 `runs_root`；如果指向的目录不存在，命令会直接报错拒绝（`runs root not found: <path>`），而不会显示一张容易产生误导的空表。

**运行控制台上显示的是平台执行的命令，而非 Agent 执行的命令。** 运行控制台展示的是平台通过其租约会话（lease session）下发的命令文本。而 Agent 通过 `lease.exec` 请求执行的命令，是由 `ComputeGateway.exec` 直接交给底层算力后端执行的，根本不会经过负责写入 `session_cmd` 账本行的会话层，因此永远不会出现在运行控制台上：试图在运行控制台上查看 Agent 跑了什么命令，无异于缘木求鱼。若要查看 Agent 的具体操作，请读取活动时间线（见 §8，`python3 -m multivac_rsi.activity <run directory>`），其中还完整记录了 Agent 传给各个工具的参数。

**在单个对话轮次进行中途，其中两款引擎支持实时流式传输——但这目前仍属于设计目标，尚未经过真实租约实测验证。** 在一轮对话结束之前，Agent 的所作所为默认不会传回控制主机：中间快照在轮次间隙写入，完整会话归档则在运行结束时统一回传。不过，运行 `dsh` 或 `pi` 的 worker 可以每隔 `agent.evidence.live_stream_interval_s` 秒（默认 20 秒，设为 `0` 关闭，开启时取 5 到 300 之间的整数，且仅在原生轨迹导出开启时生效），将新写入的轨迹增量经过与最终归档相同的脱敏流程推送回控制端，从而让控制台能够展示正在进行中的对话轮次。`codex`、`claude-code` 与 `opencode` 没有实时数据源：使用这些引擎的运行本来就没有实时流，系统也不会将其误记为“已中断的流”。当触及大小上限、校验失败，或推送严重滞后以致 worker 已经丢弃数据块时，实时流会自动停止；一旦发生停止，终端与网页控制台都会明确提示，以免已停止的流看起来只是“暂时安静”。配置片段 `examples/config_fragments/agent_live_stream_off.json` 可显式关闭实时流。**上述实时流机制目前尚未在真实租约上实际运行过**——代码已完成编写与评审，但在真实运行负载下的表现尚未确立。[活动记录说明](ACTIVITY.md)详细介绍了其内部机制、数据块格式以及主机事后如何将实时流与最终归档进行比对。

**请将任一控制台屏幕上显示的所有内容都视为可能携带敏感信息。** 屏幕文本虽会先经过一道脱敏处理，但该脱敏**仅为尽力而为（best-effort），绝非万无一失的保证**：它只会抹除当前渲染进程自身恰好持有的密钥值，以及字段*名称*读起来像凭据的槽位值。如果某个密钥存放在名称看不出凭据特征的字段里，或者作为没有任何字段名伴随的裸字符串出现，它就会原封不动地显示在屏幕上——而且某一行出现了 `[REDACTED]` 绝不代表该行其余部分就是干净安全的。Monitor 控制台的原始记录页（平台事件、原生会话归档）则完全不经过这层脱敏。具体的脱敏规则以及经实测确认会漏网的数据形态详见[已知问题](KNOWN_ISSUES.md)第 14 项与 [Monitor 控制台文档](MONITOR_CONSOLE.md)。在向任何人发送控制台截图前请务必先阅读这两处说明，切勿想当然地认为截图可以安全外发。

网页控制台包含四个视图——`runs`、`tasks`、`compare`、`storage`——且**除非你显式放开权限，否则默认为纯只读模式**。每一类写操作都对应一个独立的权限开关，因为每放开一项都会扩大任何能访问该页面之人的操作边界：`--web-allow-release`（回收存储空间）、`--web-allow-launch`（启动、停止或重跑任务——这会直接消耗你的算力配额，因此与空间回收权限严格分离）、`--web-allow-desk`（响应运行正在等待的外部人工步骤）。`--web-behind-proxy` 会去掉 URL 路径中的随机密钥段并仅绑定本地回环地址，其前提假设是前端反向代理已经完成了身份认证——如果前置代理没有做认证，该页面就会变成完全公开访问。不加该参数时，页面会挂载在一段随机生成的秘密路径下，并在终端打印出可直接使用的 SSH `LocalForward` 转发配置行。

只读的 Monitor 是另一个独立的监控控制台，用于展示运行总览、近期动作、评测曲线与回执（receipt）、改进阶梯（improvement ladder）以及预算与租约观测数据：

```bash
python3 -m multivac_rsi.monitoring.server --config examples/monitor_config.json \
    --runs-root <runs_root> --port 8766
ssh -L 8766:127.0.0.1:8766 <control host>
```

它仅监听本地回环地址，请通过 SSH 隧道访问。详情参阅 [Monitor 控制台文档](MONITOR_CONSOLE.md)。暴露任一控制台的几种部署方式及其各自让渡的安全边界，详见[部署指南](DEPLOYMENT_GUIDE.md) §8.1。

## 8. 获取与解读运行结果

| 路径 | 保存内容 |
|---|---|
| `control/monitor_result.json` | `ok` 状态标志，以及停止原因 |
| `control/run_config.json` | 完成站点参数绑定后，本次运行实际生效的最终配置 |
| `final_evaluation/selected/receipt.json` | 保留测试集（held-out）得分——**即本次运行的最终结果** |
| `final_evaluation/<reference id>/receipt.json` | 在同一次运行中重新测量的参考基线得分；唯一公平的对比基准 |
| `monitor_trajectory.jsonl` | 运行事件轨迹流 |
| `ledger.jsonl` | 资源消耗与成本账本 |
| `compute_device.jsonl` | 每一次底层算力后端调用及其结果记录 |
| `agent_process/report.json` | Agent 会话的结束状态报告 |
| `control/layer/` | 多层运行（layered run）专属的层级控制记录 |

### 离线读取运行活动记录

```bash
python3 -m multivac_rsi.activity <run directory>                  # 输出单个汇总 JSON 对象
python3 -m multivac_rsi.activity --survey <runs_root>              # 普查指定根目录下的所有运行
python3 -m multivac_rsi.activity --rows --kind tool <run directory>   # 按行输出，每行一个 JSON 对象
python3 -m multivac_rsi.activity --rows --show-output <run directory>  # 同时输出工具调用的返回文本
python3 -m multivac_rsi.activity --inferred <run directory>   # 输出推断出的动作分块，每行一个 JSON 对象
```

该工具无需站点配置文件、无需密钥、也无需运行中的控制器：它直接离线读取已结束运行留下的本地记录。汇总对象不仅会统计构建出的事件行数，更有价值的是会明确交代数据来源以及哪些内容未能读取——按文件列出的 `sources`、`unread`、`how_known`，以及在 `--survey` 模式下同时给出的 `runs_that_could_not_be_read` 与 `engines_with_a_reader_no_trace_reached`（即平台具备对应解析器、但在实际目录中未找到任何轨迹文件的引擎）。`--kind` 可筛选 `tool`、`gate`、`platform_cmd`、`model_turn`、`loop_step` 或 `agent_text`。`masked` 按字段名与类别统计脱敏流程抹除了多少处内容（绝不输出原值）；它能帮你发现是否脱敏过度隐藏了太多信息，但无法证明是否存在漏脱敏。

**`--rows` 默认打印什么，又默认折叠了什么。** 工具调用行的 `output` 字段默认呈现为 `{chars, cut, folded: true, text: null}`：仅告知原有字符数、是否被截断，而不包含具体文本。加上 `--show-output` 才会打印工具返回文本，加上 `--show-thinking` 则会打印 Agent 的纯文本思考过程——在针对某次运行的实测中，同样的 37 条工具调用行在展开后文本量从 0 字符激增至 30816 字符。Agent 自身的发言无论是否折叠都会显示，且其中往往会引用它刚刚读到的内容。还有一项内容即使在折叠状态下也会照常打印：*失败*调用返回结果的开头部分（保存在 `error` 字段中）——跨 60 次运行的实测显示，共有 40 条折叠行携带了该字段，最长的一条为 314 字符。这是凭据可能登上屏幕的一个渠道（例如外部服务在 401 响应体中回显了密钥，或 shell 把裸令牌当作未知命令报错打印出来），而这是平台有意保留的权衡而非疏忽：在屏幕上直接看清调用为何失败，其诊断价值高于隐藏这一行所规避的成本。因此，默认视图只是一份折叠摘要，而非可随意公开的安全脱敏视图。关于脱敏流程在这些文本中能拦截什么、不能拦截什么，以及它会原样放行的四类数据形态，详见[活动记录说明](ACTIVITY.md)中的 *What remains visible in screen output and text* 一节。

**推断动作块（Inferred blocks）。** `inferred` 部分依据一套规则表（action-block v3），判断每次工具调用属于三个循环阶段中的哪一个——观察（observe）、变更（change）还是实验（experiment）——当规则无法判定时则标记为 `unknown`。汇总输出仅携带统计计数而非逐条结论：推断了多少次调用、有多少次留作 unknown，以及哪些产生了调用的引擎未启用推断。汇总中的引擎表会裁剪为仅保留本次运行中实际发起过调用的引擎，以免只用了一种引擎的运行读起来像五种引擎都在工作；而 `--inferred` 与 Python 库接口的返回值则保留完整的实测引擎表。`--inferred` 会逐行打印推断出的调用本身，每条记录通过同一次读取的 `seq` 指向对应的事件行。该参数只能单独输出：若与 `--rows`、`--survey` 或 `--no-inferred` 同时传入，命令会报错 `python -m multivac_rsi.activity: error: --inferred prints the inferred calls alone; not with --rows, --survey or --no-inferred` 并以状态码 2 退出。`--no-inferred` 则完全跳过推断步骤。请注意，这些分类结果是事后推断出来的，而非运行当场记录的事实：原始事件行不会被修改，任何前端视图在呈现时都必须将推断分类与真实记录的步骤明确区分开。这套规则在正式启用前已在抽样样本上做过核验；凡是无法确切判定的情况一律标记为 unknown 而绝不强行猜测。推断功能仅对经过核验的五种引擎（claude-code、codex、dsh、opencode、pi）开启（各引擎的核验样本量并不完全相同），且仅当该项测量所绑定的三个文件与核验时逐字节完全一致时才保持开启：规则文件、定义规则读取字段的文件，以及固定上游链路不变的金丝雀文件（canary）。一旦其中任一文件发生变动，汇总信息就会说明推断为何关闭，并点明发生变更的文件名。关于这套规则在 750 次工具调用抽样（其中 150 次无法人工标注）上的具体核验方法、实测指标以及规则无法判定的边界情况，详见[活动记录说明](ACTIVITY.md)中的 *What was verified before inference went live* 一节。

在轻信一条“空结果”之前，还有两项实测行为值得牢记。第一，传入不存在的路径会直接报错拒绝——`python -m multivac_rsi.activity: error: not a directory: <path>`，退出码为 2——但**传入一个并非运行目录的普通已存在目录却不会报错**：它会以状态码 0 正常退出，并返回 `rows: 0` 与空的 `unread`，从输出上根本无法与“启动了但什么也没做的空闲运行”区分开；因此在下结论说某次运行毫无动作之前，请先核对路径是否指向了正确的运行目录。第二，活动时间线会原样携带 Agent 传给各个工具的参数（加上 `--show-output` 后还会携带工具返回结果），且仅经过与运行控制台（§7）相同的尽力而为式脱敏，因此它与控制台屏幕属于同一安全级别：切勿不加甄别地直接复制粘贴到外部场合。完整说明见[活动记录说明](ACTIVITY.md)。

解读分数时务必严格区分以下三个概念，混淆它们正是运行结果被夸大误报的常见根源：

1. **反馈（门控）得分（feedback / gate score）**——在供 Agent 迭代优化的反馈划分上反复提交测得的分数。在 `monitor_trajectory.jsonl` 中，它对应 `event=="submit"` 行上的 `aggregate` 字段，是一个裸浮点数而非字典映射。
2. **保留测试集得分（held-out score）**——每次运行仅在收尾时生成一次，保存在 `final_evaluation/selected/receipt.json` 中。需要注意有一个特例任务 `ai4ai` 将该结果放在了 `formal_evaluation/selected/` 下，因此在该任务目录中用 `find` 搜索 `final_evaluation` 会返回空结果，让人误以为没有产出最终得分。
3. 这两个分数绝不可混为一谈或互相替代，§4 已用实测数据展示了两者排名完全反转的案例。

**报告得分时请同时报告其波动尺度。** 实测波动数据如下：在 `epfl6` 任务上，保留测试集指标在不同随机种子间的标准差（spread）为 0.0775，因此在每组使用 3 个种子的对比实验中，两组均值之差的标准误约为 0.065，小于该幅度的差异在统计上根本无法区分；`ai4ai` 的保留测试集包含 413 个样本，单次准确率测量的标准误约为 0.024。

**多层运行（layered run）包含上下两级结果。** 顶层的 `control/monitor_result.json` 记录的是*父级*外环会话的结果；真正的内层研究运行位于 `children/l001-*/run/` 下，并拥有其自身独立的结果文件。父级为 `ok: false` 而子级为 `ok: true` 的情况在机制上是可能出现的，并且在历史运行中也确实发生过。

空间回收被刻意设计为需要双重权限与手动输入确认的审慎操作：在终端控制台中按 `d`，或在网页控制台中显式开启 `--web-allow-release`；命令行工具 `python3 -m multivac_rsi.storage release|gc` 默认只打印回收计划而不执行任何删除，必须显式加上 `--apply` 才会真正落地。在多人共享的机器上，请将生成的回收计划交给数据归属人审阅确认，不要越俎代庖直接执行（参见[存储管理](STORAGE.md)）。

## 9. 当平台拒绝执行时

平台的设计原则是“宁可明确拒绝，绝不静默降级”，且拒绝报错文本会直接点明出问题的字段、文件路径或环境变量名。动手修改任何配置前，请先完整读完报错原文。[部署技能的拒绝错误参考](../../skills/multivac-deploy/references/refusals.md)整理了一份你在实际操作中最常遇到的拒绝报错对照表（附带原因与修复方法，所有报错文本均捕获自真实代码检出）。所有已知软件缺陷及其症状的完整清单则见[已知问题](KNOWN_ISSUES.md)。

**经实测确认，`--check-plugins` 通过后仍会遗漏的问题。** 在一次测试中，我们拿一份已知完好的任务套件每次人为制造一处故障，结果以下情形全部顺利通过了 `--check-plugins`：

| 人为引入的错误 | 实际暴露故障的时刻 |
|---|---|
| 某个样本实例在 `references.json` 中缺失参考值 | 插件准备数据源时，或最终算出错误的聚合分数时 |
| 使用浮动镜像标签而非 `name@sha256:…` 摘要引用 | 插件执行准备阶段、尚未申请任何租约之前 |
| `compute.options` 中拼错了未知键名 | 实际调用后端工厂函数并传入该参数字典时 |
| Agent 实际运行环境中缺少所选 harness 的二进制可执行文件 | 运行的第一个对话轮次；静态检查不会导入或探测引擎二进制 |
| 任务毫无改进空间——自带参考程序在所有样本上均已达到参考最优值 | 永远不会报错。运行会正常结束，且所有改进得分均为 0 |

以上正是[已知问题](KNOWN_ISSUES.md)第 9 项——“`--check-only` 通过并不意味着运行一定能成功启动”——的具体实证拆解。其中第一项和最后一项（以及另外几项所有静态检查都不会触及的问题：checker 未打印合法 JSON、参考程序未写出输出文件或非零退出、样本目录根本不存在）均可通过运行 `check_task_bundle.py` 提前拦截。

还有一个输出字段与进程退出码表面不一致的场景需要注意：不带 `--check-only` 执行 `scripts/launch_example.py` 时，如果模型驱动计费探测（driver probe）失败，脚本在打印的 JSON 中会包含 `"check_ok": true`，但同时以状态码 **1** 退出。这是因为静态配置检查确实通过了，只是启动流程在随后的在线探测阶段被拒绝，没有任何控制器被拉起。自动化脚本判断启动是否成功时，请一律以进程退出状态码为准，切勿单看 `check_ok`。

最后区分两种截然不同的异常结束状态。**`missing_session_report`**：Agent 会话从头到尾没有写回任何内容，甚至连一次心跳都没有发出。**`transport_lost`**：会话此前一直在正常发送心跳，但传输通道从远端被突然切断——其确切根因目前仍未查明，已排除配置超时与通道空闲断开的可能（详见[已知问题](KNOWN_ISSUES.md)第 12 项）。

## 10. 尚未证实的事项

以下边界请务必坦诚面对，因为它们直接决定了你能从一次运行结果中得出多强的结论：

- **多层嵌套机制可以跑通，但是否能带来实际收益尚未得到证实。** 外环可以在轮次边界处改写内环的算法配置，这套工程机制本身已经跑通，但目前尚无实证收益（参见[多层 RSI](MULTILAYER_RSI.md)）。
- **权重自我改进（self-improving weights）全链路可端到端运行，但目前同样尚未观察到由此带来的净收益。**
- **本文所述的外部接入路径尚未在平台自有站点之外的机器上完整走通。** 迄今为止的每一次真实运行均使用同一台控制主机、同一份站点配置、同一个镜像仓库与同一个集群调度器。涉及跨内核环境、异构调度器或外部镜像仓库的环节目前仍处于规划阶段，尚无实测证据（参见[外部用户路径规划](../EXTERNAL_USER_PATH_PLAN.md)）。
- **目前还没有任何一个单机算力后端完整跑完过一次 `solver-checker` 运行。** 出于 §3 所述的原因，`local` 无法启动该路线，而 `docker` 则会在第一个样本清理阶段卡住。该路线目前仅在 `rjob` 集群后端上得到完整验证。因此，就现状而言，“接入自有算力”在集群环境下是完整闭环的，而在单机环境下仍只完成了部分闭环。
- 各个任务上*已经*记录在案的真实提升与未提升实测结果，请查阅[已支持任务清单](SUPPORTED_TASKS.md)以及将“尚未证实事项”置于首位的[发布说明](RELEASE_NOTES.md)。

### 本地容器部署与公开框架 Dockerfile

- **零镜像仓库的本地容器运行**：任何声明了 `Capabilities.local_image_ids=True` 的算力后端（例如内置的 `docker` 后端）均支持直接使用本地构建的镜像标签或不可变的本地镜像 ID（`sha256:<64hex>`）。在启动阶段，`scripts/launch_example.py` 会调用后端的 `resolve_image()` 方法，在写入 `launch.json` 之前将本地标签自动锁定为其不可变的摘要/镜像 ID；而远程集群后端（如 `rjob` 等）则继续强制要求带镜像仓库前缀的 `<registry>/<repo>@sha256:<64hex>` 引用格式。
- **多架构 Agent 运行器构建目标**：`docker/agent-runner/Dockerfile` 为全部 5 种内置 harness（`pi`、`codex`、`opencode`、`claude-code`、`dsh` 以及 `full-online`）提供了 `linux/amd64` + `linux/arm64` 双架构构建目标，并预置了兼容 `--cap-drop ALL` 的 `/workspace` 目录权限。
- **覆盖全部 42 个框架的公开 Dockerfile**：请参阅 [`docker/frameworks/README.md`](../../docker/frameworks/README.md) 与 [`docker/frameworks/manifest.json`](../../docker/frameworks/manifest.json)，其中提供了完全自包含、无需私有镜像仓库的 `Dockerfile.gpu-base`、`Dockerfile.training`、`Dockerfile.inference` 与 `Dockerfile.evaluation` 构建配方。
- **本地 Docker 配置核对清单**：将 `compute.options.workspace_root` 设为 `"{run_dir}"`；在不具备 `DirectSshBackend` 的后端上执行多层运行时设置 `lower_ssh: false`；在 256–512 GiB 磁盘容量的笔记本电脑上适当调低 `site.json` 中的 `storage.min_free_bytes`；在 macOS Colima 环境下，当工作区位于 `$HOME` 之外时请为 Colima 传入 `--disk 20 --mount <workspace>:w`。完整操作演练请参阅[`docs/DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md) §11。


## 附录 A — 安装与免安装模式下的命令对照

以下两种命令形式调用的是完全相同的程序入口。模块形式只需设置 `PYTHONPATH=src`，无需安装任何软件包；控制台脚本形式则需要先执行 `pip install -e .`。

| 模块调用形式（本文采用） | 控制台脚本 | 功能说明 |
|---|---|---|
| `python3 -m multivac_rsi.run_config` | `multivac-rsi-run` | 校验或直接启动一份运行配置 |
| `python3 -m multivac_rsi.monitoring.server` | `multivac-rsi-monitor` | 启动只读的 Monitor 监控控制台 |
| `python3 -m multivac_rsi.agent_cli` | `multivac-rsi` | Agent 侧 CLI，仅与 Host 的统一门控通信 |
| `python3 -m multivac_rsi.framework_images` | `multivac-rsi-images` | 离线准备已配置的框架镜像 |
| `python3 -m multivac_rsi.runs` | — | 运行管理控制台（支持终端交互或 Web 页面） |
| `python3 -m multivac_rsi.storage` | — | 查看与回收运行存储空间 |
| `python3 -m multivac_rsi.snapshot_metadata` | — | 生成全新代码检出所缺少的发行包元数据 |
| `python3 -m multivac_rsi.harness_engine` | — | 打印已注册的 harness 引擎列表 |
| `python3 -m multivac_rsi.inbound` | — | submit / status / fetch，用于从你自有的外部 harness 调用本平台 |
| `python3 -m multivac_rsi.human_step` | — | 响应并处理改进循环中平台无法自动完成的人工介入步骤 |

Agent 侧 CLI（`multivac-rsi` / `python3 -m multivac_rsi.agent_cli`）与运维操作侧的各条命令面向的是两类完全不同的使用者：前者仅通过 `RSI_AGENT_GATE` 与 Host 的 Agent Gate（统一门控）通信，绝不直接接触底层调度器。将这两套命令混为一谈是最常见的一类误用。

## 附录 B — 延伸阅读

**运维操作** — [使用指南](USAGE.md) · [部署指南](DEPLOYMENT_GUIDE.md) ·
[Monitor 控制台](MONITOR_CONSOLE.md) · [运行节点](RUN_NODES.md) ·
[存储管理](STORAGE.md)

**适配扩展** — [三类注册对象](REGISTRATIONS.md) ·
[算力适配器契约](ADAPTER_CONTRACT.md) ·
[任务包格式规范](TASK_PACKAGE.md) ·
[评测适配器](EVALUATION_ADAPTERS.md) ·
[Agent 驱动](AGENT_DRIVERS.md) · [Agent 运行器镜像](AGENT_RUNNER_IMAGE.md) ·
[运行级访问策略](RUN_ACCESS_POLICY.md) ·
[从自有 Harness 调用平台](INBOUND_ENTRY.md)

**原理理解** — [技术概览](TECHNICAL_OVERVIEW.md) ·
[改进循环的六个位置](IMPROVEMENT_LOOP_STEPS.md) ·
[多层 RSI](MULTILAYER_RSI.md) · [观测机制](OBSERVATION.md)

**现状说明** — [发布说明](RELEASE_NOTES.md) ·
[已知问题](KNOWN_ISSUES.md) · [已支持任务清单](SUPPORTED_TASKS.md) ·
[配置检查究竟证明了什么](../WHAT_A_CHECK_PROVES.md) ·
[外部用户路径规划](../EXTERNAL_USER_PATH_PLAN.md)

其他全部文档请参阅：[完整文档索引](README.md)。
