# 运行时组装框架镜像：本地构建、不推送

**状态**：已实现。阶段一设计 → 阶段二实现 → 阶段三加了可选的推送。
**分支**：`v02/local-image-assembly`，自 trunk `28a420a1`。
**范围**：运行时组装一个框架镜像。组装完有两种结局：
* **留在本地**（默认）：只有构建它的那台 docker daemon 上的作业能用；
* **推到本部署自己的私有仓库**（`push`，默认关）：集群租约也能用，因为作业是按摘要从仓库拉的。
不做共享盘环境包。

---

## 〇 现在有什么，缺什么

今天一个运行要用某个框架版本，只有两条路（`framework_images.py`）：

| 路 | 配置 | 谁来做 | 镜像身份 |
| --- | --- | --- | --- |
| A「现成镜像」 | `kind: "prebuilt"` + `image: "repo@sha256:…"` | 人事先准备好，平台只 `verify_existing`（探版本 + 冒烟） | registry 摘要 |
| B「手工构建」 | `FrameworkImageSpec`（base + 已解析好的 wheelhouse + `requirements.lock`） | 人手跑 `python -m multivac_rsi.framework_images resolve` 再 `prepare`，`prepare` 里有 `docker push` | push 后的 RepoDigest |

| C「运行时组装，不推送」 | `lease.image` 是一个组装说明，没有 `push` | 平台在开跑前自己做 | 本地 image ID（`sha256:<64hex>`） |
| D「运行时组装，推送」 | 组装说明里有 `push: {repository: "{site:…}"}` | 平台在开跑前自己做，构建 → 探版本 → 冒烟 → 推 → 读回摘要再探 | 仓库给回来的摘要 `repo@sha256:…` |

A 和 B 两条路的共同约束：**版本必须写死**。`packages` 要求 `name -> 具体版本`，`resolve` 的入参也要写死版本。要跟一个库的新版本，必须人去改配置、重跑 resolve、重跑 prepare、再把新摘要填回运行配置。

缺的是第三条路：**运行配置说「我要这个库的最新版」，平台在开跑前自己解析一次、在本地构建一个镜像、用它跑完这次运行**。因为不推送，这个镜像只能给「在构建它的那台 docker daemon 上运行」的作业用。

A 和 B 两条路一行不改。新增的是 C 和 D，它们只差一个 `push` 块。

---

## 一 配置形状

### 1.1 `lease.image` 收两种值

今天 `training.adapter_config.lease.image` 是一个字符串（摘要，通常写成 `{site:user_images}@sha256:…`）。新增：它也可以是一个对象。

```json
"adapter_config": {
  "adapter": "trl",
  "python": "/usr/local/bin/python",
  "lease": {
    "gpu": 1, "cpu": 8, "mem_gb": 64, "timeout_s": 7200,
    "image": {
      "assemble": {
        "base_image": "{site:user_images}@sha256:3745539f…",
        "python": "/usr/local/bin/python",
        "version_package": "trl",
        "packages": {
          "trl": "latest",
          "transformers": "latest",
          "torch": "keep"
        },
        "remove_packages": ["apex"],
        "constraints": "constraints_trl.txt",
        "smoke": { "...": "见第六节" },
        "disk": { "min_free_gb": 40 }
      }
    }
  }
}
```

要点：

* **`image` 是字符串时，行为与今天完全一样**（摘要，由 `framework_images` 收据核对）。判别只看类型，不加 `kind` 字段，不动已有配置。
* `base_image` 仍然必须是摘要钉死的（沿用 `_DIGEST_IMAGE`）。「最新」只作用在 pip 包上，不作用在基础镜像上——基础镜像换不换由人决定。
* `packages` 的值有三种：
  * 具体版本 `"1.17.1"`：跟今天一样钉死（所以路 C 是路 B 的超集，只是不用人先跑 resolve）；
  * `"latest"`：让站点 index 的解析器挑最新（见第二节）；
  * `"keep"`：**不动基础镜像里已经有的那一版**。实现成一条约束 `name==<从基础镜像里读出来的版本>`。这一条是为了能说出「trl 要最新，但 torch 用基础镜像里那一版」——也就是第六节里 fla/torch 那类不兼容的主要来源。
* `constraints` 仍是配置目录内的相对路径，格式和校验沿用 `WheelResolutionSpec`。
* **包源（index）和代理不在这里**：来自站点档案（第二节）。配置里出现 index URL 是站点值泄漏，路 C 不给这个口子。
* `adapter_config.version` 和 `adapter_config.dependencies` 在 `image` 是组装说明时**必须不出现**。它们由解析结果填入（第二节），否则就有两个版本真相。配置里同时给了就拒绝。

### 1.2 每一项都能用

判别发生在「一个 `adapter_config` 的 `lease.image`」这一层，所以下面每一处都各自可以是摘要或组装说明，互不影响：

* `training.adapter_config`
* `training.alternative_adapters[i].adapter_config`（一个 role 允许多个库，每个库各自组装）
* `inference.adapter_config`、`inference.alternative_adapters[i].adapter_config`
* 评测目标的 `evaluator_runtime.execution.lease.image`（`verify_run_images` 已经在核对它）

### 1.3 和 `framework_images` 收据的关系

`framework_images` 字段（收据）保持原样，继续是「这次运行允许的镜像都被探过版本」的凭据。路 C 的差别只是：**这份收据由平台在开跑前生成，不是人事先交进来的**。生成之后，`verify_run_images` 走的是同一条校验路径。

---

## 二 「最新」是什么意思，什么时候定下来

### 2.1 定义

`"latest"` = **站点 index 在解析那一刻能给出的、满足 `constraints` 的最高版本**，由 pip 自己的解析器决定（沿用 `DockerWheelResolver.resolve`：在钉住的基础镜像里 `pip install --dry-run --report`）。解析完就落成一个具体版本 + wheel 的 sha256。此后平台再也不提「最新」两个字。

### 2.2 时机：一次，在任何租约之前

解析 + 构建发生在一个新增步骤 `assemble_run_images(config)`，调用点在 `_run_from_config` 里 **`claim_ownership` + `start_heartbeat` 之后、`resolver.create(...)` 之前**（`run_config.py:1624`；claim 在 `:1602`，第一拍在 `:1610`，后端在 `:1650`）。那时候后端对象还没造出来，更没有任何租约。

**为什么在 claim 和第一拍里面，而不是它们之前。** 解析要往运行目录里写 wheelhouse 和收据（实测：一个 1.8 GB 的镜像写进去 70 MB 的 wheel），而且是分钟级的事。放在 claim 之前，就是往一个本控制器还没占住的目录里写——两个控制器抢同一个运行目录时，输掉的那个也已经写过了。放在第一拍之外，这几分钟里目录是「被占住、没有人打拍」的状态，而这是后来的控制器和运维都解不开的一种状态。

有三步读的正是解析填进去的值，所以挪到了组装之后（其中一步是在组装之后**再**做一次）：

* `research_recovery.preflight_research` 读 `config.training` 和 `config.inference`（`research_recovery.py:29`）；
* 任务装配自己的 `validate_research_bindings`——`configured` 这个装配会把 `configuration.training` 和 `configuration.framework_images` 留在自己身上，留一整个运行（`task_setups/configured.py:727-730`），所以它必须看到解析之后的那份配置。但这一步**两边都做**：claim 之前那一次负责拒绝——装配声明了一个没给它的研究服务时，要在运行目录还不存在的时候就拒掉（`tests/test_required_research_bindings.py` 钉的就是这条：拒完目录不能在）；组装之后那一次负责让装配手里拿的是解析后的镜像，而不是运维写的占位符。它本身是一次读——必填的名字在不在、装配自己的校验器看一眼配置——所以做两次只多一次读；
* `run_nodes.open_fork` 拿 `config.to_dict()` 算哈希，跟源运行记下的身份比（`run_nodes.py:320-324`），而那份身份是从解析之后的配置写出去的。

没挪的：启动工厂、适配器与后端注册表的加载、后端工厂、`validate_setup`、观测预检——逐行核过，它们只读 package、插件选择和插件选项。所以这些地方的配置错误**仍然**在目录被动过之前就拒掉。

**组装失败怎么收场。** 走 `try` 里的失败路径：心跳停掉、归属释放，下一个控制器可以正常认领这个目录——「被占住、没有人打拍」不会出现。但这一步**不会**留下 `control/runtime_failure.json`：那份报告的条件里有 `host is not None`，而 Host 在后面才造出来，所以 claim 到 Host 之间的任何失败（含后端创建）都不写报告。这是 trunk 既有的条件，不在这条线上改；`tests/test_image_assembly.py` 里有一条测试连理由一起钉住，以免以后把这个「没有」读成回归。

产物写进运行目录：

```
<run_dir>/framework_assembly/<role>.<adapter>/
    request.json        # 规范化后的组装说明 + 它的 sha256（= request key）
    report.json         # pip --dry-run 的原始 report
    pins.txt            # 解析出的完整安装集
    requirements.lock   # 带 sha256 的锁（lock_wheelhouse 产）
    wheels/             # 下载下来的 wheel
    receipt.json        # 这一项的收据
<run_dir>/framework_images.json   # 全部收据，schema 与今天一致
```

### 2.3 链、续跑、子运行：不重新解析

* 这些运行**不调用解析**。它们读父运行目录里的 `framework_images.json` 和 `requirements.lock`。
* 读之前比对 **request key**：配置里的组装说明规范化后的 sha256 必须等于 `request.json` 里记的那个。不等就拒绝启动，并说出哪一项变了。配置改了就要开新运行，不能在链中间悄悄换版本。
* 一次运行里的每一代、每一个孩子，拿到的都是同一个镜像 Id。

### 2.4 「latest」从哪儿问：组装块自己说，没有默认

组装块里有一个**必填**字段 `pypi_source`，两种形状：

```json
"pypi_source": {"index_url": "{site:pypi_index_url}"}
"pypi_source": "host"
```

不写就被拒绝，而拒绝信息本身是说明书：它把两条路、以及地址该放哪儿都说出来。为什么不给默认值——「latest 是哪个版本」是这条路的全部产出，而它取决于问了哪个索引；有默认值就意味着「在哪台机器上启动」会悄悄改变答案。

#### 对象形（可复现的那个）

| 键 | 必需 | pip 对应 |
| --- | --- | --- |
| `index_url` | 是 | `PIP_INDEX_URL` |
| `extra_index_urls` | 否 | `PIP_EXTRA_INDEX_URL` |
| `trusted_hosts` | 否 | `PIP_TRUSTED_HOST` |

地址本身是部署值，所以 git 跟踪的配置里只写 `{site:NAME}`，由**既有的** `site_profile.bind_values` 填上——和 `{site:gpu_base}`、`{site:user_images}` 完全同一条路：没有新的读取函数，站点档案也没有新的顶层字段（为什么不能有，见 §2.4.1）。两个复数键是空格分隔的**单个字符串**，因为 `values` 只收字符串，而空格分隔恰好就是 pip 命令行的吃法，不必再发明一种格式。

站点值缺失时的拒绝来自 `bind_values` 自己，它会说出缺的名字：`{site:pypi_index_url} needs the site profile's values.pypi_index_url`。代理仍然来自站点档案的 `egress_proxy` + `no_proxy`——而且是**这次启动用的那一份**：`scripts/launch_example.py` 现在把自己的 `--site` 通过 `MULTIVAC_RSI_SITE_PROFILE` 传给控制器（`find_profiles` 第一个就读它）。以前控制器会自己重新去找本机默认档案，于是一个用 `--site` 指定了别的部署档案启动的运行，解析时可能走**另一个部署**的出口代理。另外：档案在那里却读不出来（比如带着已经被删掉的顶层字段）时现在**拒绝**，不再跳过——跳过的结果是代理悄悄变成「无」、直连出网，正是这条设计里不该有的那种回退。

**两个可选键只在需要时才写。** `values` 的条目必须是非空字符串（见 §2.4.1），所以一个没有 extra index 的部署**不能**写 `"extra_index_urls": ""`——那会让整份档案被拒。被跟踪的示例片段（`examples/config_fragments/training_trl_assembled.json`）因此只引用 `{site:pypi_index_url}` 一个值，这样一份只填了必需值的部署就能直接跑它；要用 extra index 或 trusted host 的部署，自己在片段里加上那两行。

#### `host`（上手用的那个）

平台去问**这台机器自己的 pip**：`pip config list` 给合并后的实际取值，`pip config debug` 给是谁说的，机器自己的 `no_proxy` 给代理例外。都记进收据：`pypi_source.index_url` / `index_from` / `config_files` / `env_vars` / `no_proxy`。

为什么是「问 pip」而不是自己读 `/etc/pip.conf`：pip 会合并好几个文件**和环境变量**，要知道的是**它实际会用哪个**。而这件事实测过一次反例：这台机器上 `export PIP_INDEX_URL=…` 之后，`pip config list` 会同时报出 `:env:.index-url` 和 `global.index-url`，**环境变量优先**。只读 `global.` 那一行的话，收据会记下一个 pip 根本没用的索引——所以现在按 pip 自己的优先级取值，并用 `index_from` 记下它是来自文件还是环境变量，`env_vars` 记下是哪几个变量的名字（**只记名字**：`PIP_INDEX_URL` 的值就是索引本身，已经在 `index_url` 里了，它们的其他值不该进收据）。

**来源记不下来就拒绝。** 一个索引既不出自任何配置文件、也不出自任何 `PIP_*` 变量时，收据没法兑现「哪台机器的哪个文件（或哪个变量）」这句话——那正是这个模式要取代的那种「这个 shell 恰好 export 了什么」，所以**拒绝启动**，而不是记一个来自虚无的索引。

为什么 `no_proxy` 也从机器取：实测过一次失败——这个部署的内网镜像被当成外网、走了出口代理，60 秒超时（`docs/evidence/2026-11-19-assembled-trl-latest.json` 的 `first_attempt_failed`）。索引和「哪些地址绕过代理」是同一台机器的同一个答案，所以一起读。而从 `trusted-host` 去猜是错的：一个真的需要走代理的索引也会被列成 trusted-host。

收据里记的是**每个选项各自的出处**（`sources.index_url` / `sources.extra_index_urls` / `sources.trusted_hosts`，取值 `environment` 或 `file`），因为环境变量可以只赢其中一个：机器上 `PIP_EXTRA_INDEX_URL` 来自环境、索引本身来自 `/etc/pip.conf` 是很普通的组合，而一个笼统的 `index_from` 对此什么也没说。另外记 `config_file_sha256`：只记路径的话，事后没法把收据和那台机器对上——路径还在，内容可能已经变了。

**两条已知边界，写在这里而不是留给人去撞：**

* 只认 `:env:.` 和 `global.` 两种前缀。pip 的 `[install]` 段里写的 `index-url` **不会被读到**；如果机器上只有 `[install]` 那一处，这条路会**拒绝**（「名不出任何索引」），这是安全的失败方向——不会悄悄用错一个索引。
* `[global]` 和 `[install]` 都配了索引时，收据记的是 `global` 那个，而真正 `pip install` 用的是 `[install]` 那个。这种机器上**不要用 `host` 模式**，用对象形把索引写明。

这条路的代价写在收据里而不是藏起来：`mode: host` 的收据能看出这次用的是哪台机器的哪个文件、还是哪个环境变量。要可复现就用对象形，要先跑起来就写一行 `"pypi_source": "host"`。

#### 一次运行只有一个来源

两个组装块写了不同的 `pypi_source`（包括两个不同的 `index_url`）会被拒绝：一次运行造一个 assembler，两个答案就是对同一个问题给了两个回答。

续跑比较的是对象形里的索引，不是 `host` 模式下那台机器的 pip 配置——一次运行只解析一次，所以 `/etc/pip.conf` 后来变了是**第一次解析的事实**，记在收据里，不是拒绝第二次启动的理由。

解析容器里 `PIP_CONFIG_FILE` 被指向 `/dev/null`：基础镜像可能自带 `/etc/pip.conf`（里面还有 extra index），pip 会把它合进来，于是解析会部分地来自一个 `pypi_source` 从没声明过的索引。`pypi_source` 是「latest 从哪儿问」的唯一答案，所以其他来源是**关掉**，不是合并。

构建本身仍然 `--network=none`：解析是这条路上唯一的网络动作。

> 手工路 B 的 `WheelResolutionSpec.from_config` 仍然从**配置**读 `index_url`，不改。路 C/D 不走 `from_config`。

### 2.4.1 加法的站点配置一律进 `values`，不是新的顶层字段

站点档案有两种加法，区别是硬的：

| 加法 | `load_site` 怎么看 | 代价 |
| --- | --- | --- |
| `values` 里加一个名字 | 开放映射，名字本身不用登记，只在配置里以 `{site:NAME}` 出现。但**每个条目都被校验**：名字要 lower_snake_case，值要**非空字符串**，而且不能和档案自己的字段同名 | 随时可以加 |
| 加一个顶层字段 | 进 `SITE_FIELDS` 白名单，可校验、可必填 | 一次 flag day |

为什么顶层字段是 flag day：每个运行抱着**自己启动时的那份代码**（`git archive HEAD` 快照挂在 `PYTHONPATH` 上，不是 venv），而站点档案只有一份、是共享的。往共享档案里加一个顶层字段，所有还在跑的、代码里没有这个字段的运行，`load_site` 会因为「未知字段」拒掉**整份档案**——不是忽略那个字段，是整份拒绝。要加就得等到没有运行在跑，或者先让所有运行都换代码。

**反过来同样是一次 flag day：删掉一个顶层字段。** 这条分支把 `pypi_index_url` 等三个键从 `SITE_FIELDS` 里去掉了，于是一份**还带着那三个顶层键**的档案（也就是这条分支早先发出去、并且写进当时这一节的那个形状）在新代码下会被**整份拒绝**——同一个窗口，只是方向相反。所以换到 `values` 的部署要在同一个动作里把旧的顶层键**删掉**，而不是两边都留着；留着旧键的机器上，所有用新代码启动的运行都起不来。

所以规则是：**只有必须被校验或必须必填的那几个，才配做顶层字段；其他一切加法都进 `values`。** pypi 这三个键最初就是做成顶层字段的，正是踩在这个坑上；现在它们在 `values` 里，一份 checkout 改读取路径和共享档案加值可以各走各的，中间没有谁被拒绝的窗口。`load_site` 的拒绝信息里直接指这一条。

---

## 三 不推送时的镜像身份与缓存

### 3.1 身份：image Id（已实测）

在控制机上实测（`docker 26.1.3`，API 1.45）：

* 本地构建、没推过的镜像：`RepoDigests` 是 `[]`（例：`multivac-rsi-promptfoo:0.125.1` → `[]`），只有 `Id`；
* `Id` 形如 `sha256:a78a33049bf2…`（64 位 hex，镜像 config 的摘要）；
* **`docker run <那个 sha256:…>` 可以直接跑**（实测 rc=0）。所以它能当 `lease.image` 用，不需要 tag。

所以：

* 组装出来的收据项，`image` 字段写 **`sha256:<64hex>`**（image Id），不是 `repo@sha256:…`；
* 收据项新增字段：

```json
{
  "role": "train", "adapter": "trl",
  "image": "sha256:a78a33049bf2…",
  "source": "local_build_unpushed",
  "daemon_id": "6ec57297-9d4b-4e94-9ff4-5cfc80471498",
  "docker_endpoint": "unix:///var/run/docker.sock",
  "assembly_key": "…", "lock_sha256": "…", "base_image": "…@sha256:…",
  "packages": {"trl": "1.17.1", "…": "…"},
  "requested_packages": {"trl": "latest", "torch": "keep"}
}
```

* `daemon_id` 来自 `docker info --format '{{.ID}}'`（实测是一个 UUID）。`docker_endpoint` 只记端点字符串，不记凭据。
* `verify_run_images` 的校验：`source == "local_build_unpushed"` 时 `image` 按 `^sha256:[0-9a-f]{64}$` 校验；其它情况（含没有 `source` 的老收据）仍按 `repo@sha256:…`。
* 已有的 `prepare`（路 B）补一个 `"source": "built_and_pushed"`，`verify_existing` 已经写 `"prebuilt_verified"`。老收据没有这个字段 → 当作已推送。

### 3.2 缓存：基础镜像摘要 + 锁哈希

**assembly key** = 对下面这些做规范 JSON 再取 sha256：

* `base_image`（摘要）
* `python`
* `requirements.lock` 的 sha256
* `remove_packages`（排序后）
* Dockerfile 模板版本号（模板一改，旧镜像不能复用）
* 冒烟命令

落地方式（实测本地构建的镜像现在都没有 labels，这个命名空间是空的）：

* 本地 tag：`multivac-rsi-assembled:<role>-<adapter>-<key 前 12 位>`
* labels：`multivac-rsi.assembly.key` / `multivac-rsi.assembly.lock` / `multivac-rsi.assembly.base` / `multivac-rsi.assembly.run`（第一次构建它的 run id，仅供人看）

**复用规则**：目标 daemon 上存在带同一个 `multivac-rsi.assembly.key` label 的镜像 → 跳过构建，直接拿它的 Id。但：

* `_probe`（读回每个版本）**每次都跑**，只要几秒；
* `_smoke` 按 `smoke.on_cache_hit` 决定（默认 `always`；配置可以写 `once`，收据里记下这次是哪种）。

**缓存键是锁，不是「最新」**：隔一小时开的两次运行可能合法地产生两个镜像。这是「每次运行解析一次」的代价，必须在清单里看得见（第七节）。缓存只省构建，不省解析——key 里有锁，锁要解析才有。

---

## 四 平台检查：启动前就拒绝

不推送的镜像只在构建它的那台 daemon 上存在。所以要在**任何租约之前**挡住「镜像在 A，作业跑在 B」。两层，都在租约之前：

### 第一层：`launch_readiness`，纯配置

新增一个检查项，findings 里的键 `framework_images`。它不碰 daemon，只看配置，所以在构建之前就能跑：

1. 这次运行里只要有一项是「本地构建、未推送」（配置里写了组装说明，或者收据项的 `source == "local_build_unpushed"`），那么：
   * 运行的 `compute.backend` 必须是**在一台 docker daemon 上跑容器**的后端。内置里只有 `docker` 是。`rjob`、`local`、`mock-*` 直接拒绝。运行自己选进来的工厂（`plugins.compute`）要显式声明 `runs_images_on_docker_endpoint()` 才算。
   * 端点必须一致：组装的目标端点默认就取后端 `compute.options.docker_bin` / `DOCKER_HOST`，两边字面相同。**不给「在别处构建」这个配置口**——构建就发生在这次运行跑容器的那台 daemon 上，没有第二个地方可配。
   * 端点不是本机 unix socket 时（`-H tcp://…` / `ssh://…` / 非默认 socket），带未推送镜像的运行**默认拒绝**，理由是第 5.3 节实测的静默挂载失败。只有配置显式写了 `remote_endpoint_paths_identical: true` 才放过，并在收据里记下这个声明。
2. 拒绝信息只说 role / adapter / backend / 端点，不多说站点值。

一次运行只有一个顶层 compute 后端（代码核实：`run_config.py:1514` 造一个，评测走 `context.compute`），所以这条规则基本就够。两个例外要说清楚：

* 任务 setup 可以通过 `configure_compute(resolver)` 注册自己的工厂，评测插件可以在自己的 options 里选一个设备（例如 `container_compute: {"backend": "rjob-container", …}`）。平台枚举不了插件的 options。
* 所以要给插件一个声明钩子 `declared_image_endpoints()`，和现在的 `required_environment()` 并列；声明了就一起检查，没声明就只能检查顶层。**这是一个已知的洞**，写在文档里，不假装补上了。

### 第二层：收据加载处，仍在租约之前

`verify_run_images` 现在的调用点（`run_config.py:1562`）已经在 `Host` 构造和任何 `lease()` 之前。在那里补一步：

* 用后端的 docker argv 读一次 `docker info --format '{{.ID}}'`，和收据里的 `daemon_id` 比。不等就拒绝。
* 这一步挡住两种第一层挡不住的情况：续跑换了机器（端点字符串一样但 daemon 不是同一个），以及 daemon 被重装过。

---

## 五 远端 daemon（DOCKER_HOST）：实测结论

实测记录：`docs/evidence/2026-11-19-remote-docker-daemon.json`（M1–M12）。

### 5.1 怎么测的

想测的是「`docker.py` 后端指向另一台机器的 daemon，在那边构建、在那边跑」。本来要用一个 0 卡 privileged rjob worker 当那台机器，但**三次提交都没排上**（0 卡配额组 privileged、CPU 配额组 privileged、CPU 配额组非 privileged），都停在 `0/0 tasks in gang unschedulable: pod group is not ready, 1 minAvailable ()`，已全部 stop。非 privileged 的对照组一样排不上，所以 privileged 不是原因（M11）。

改用**本机容器里再起一个 dockerd**当「另一台 daemon」：独立的 daemon id、独立的镜像库、**独立的文件系统命名空间**（它的 data-root 是 `/dind/data`，这个路径在客户端这边根本不存在）。要测的性质它全都有。

### 5.2 能的部分

| | 实测 |
| --- | --- |
| 后端接受显式端点 | **能，而且不用改代码**。`docker_bin` 本来就是运行配置里的 compute option（`compute.options.docker_bin`），`DockerSiblingBackend(docker_bin=[... "-H", ...])` 的 provision / status / exec / copy_in / destroy 全通（M1、M7、M8） |
| 远端构建 | **能**。`docker -H <B> build --network=none` 把 context 流给对端（没有 buildx，是经典 builder）。`FROM scratch` 的构建全程无网络、无拉取（M3） |
| 镜像身份 | 构建出来 `RepoDigests=[]`、`Id=sha256:<64hex>`，**在 daemon A 上 `No such image`**（M3、M4）。这正是第三、第四节的前提 |
| 不推送搬镜像 | `docker save | docker -H <B> load` 能用，但每台 daemon、每次运行都要搬一整个镜像（M5） |
| 文件进出 | `copy_in` / `docker cp` 走 API 流，**跨端点没问题**（M8） |
| GPU 缺运行时 | 报错很响：`could not select device driver "" with capabilities: [[gpu]]`，不会悄悄降成 CPU（M9） |

### 5.3 不能的部分（这才是结论）

**挂载是 daemon 侧解析的，而且失败是静默的。**（M6、M7）

把客户端的一个**文件**路径 `-v` 进对端 daemon 的容器：客户端那边是 18 字节的普通文件，容器里 `stat` 出来是 **`directory 6`**——docker 发现那个路径在对端命名空间里不存在，就**建了一个空目录**，不报错。`cat` 之后才拿到 `Is a directory`。

用后端跑一遍就更清楚（M7）：

* `provision` 成功，`status` 是 `RUNNING`，`exec` 退出码 0；
* Host 往 `host_mount_path(h)` 写了 `seeded-by-host.txt`；
* 单元里 `/workspace/mount_space` 是**空目录**，读那个文件 `No such file or directory`，退出码 1。

也就是说：**租约看起来是健康的，而 Host 和单元并没有共享那个工作区**。提交工作区、HEVAL 挂载、模型路径，全都会变成空目录。这不是一个会被拒绝的错误，是一个会被当成结果的错误。

**后端报的是客户端那台机器的事实。** `compute/devices.py` 的模块说明写得很直白：「Backends running on this machine (`local`, `docker`) detect `/dev/kvm`; a remote scheduler's backend declares it from its configuration」。`capabilities().devices` 对着 daemon B 问出来的是控制机的设备（M12）。`docker` 后端按设计就是「本机后端」。

### 5.4 对 GPU 训练有没有用：没有

三条独立的原因：

1. **没有可指的那台机器**。这个站点上 GPU 机器只能以 rjob 租约的形式拿到，没有常驻的、能被 `DOCKER_HOST` 指过去的 GPU dockerd。站点档案里也没有 `container_device_*` 的值——`rjob-container` 这个设备在本站点根本没有部署（M11）。
2. **嵌套 daemon 过不了 `--gpus`**。本站点唯一带 `dockerd` 的镜像里没有 nvidia container toolkit（没有 `nvidia-container-cli`、`nvidia-container-runtime`、`nvidia-smi`）（M10），所以它起的 daemon 必然撞 M9 那个报错。
3. **顺序反了**。privileged worker 里的 daemon 跟着作业生死，而那个 worker 本身就是一个租约。要在它上面构建，就得先申请租约再解析构建——和第二节「任何租约之前解析一次」正相反；而且镜像随作业消失，每次运行都要在 vfs 存储上重建一个 34 GB 的训练镜像（第七节说了，这个量级在哪儿都放不下）。

**结论：路 C 的适用范围是「控制器自己那台 daemon 跑容器」的情形——也就是 `docker` 后端在一台机器上做 CPU 侧的事。它不是 GPU 训练的路。** GPU 训练要么推送（用户已经排除），要么给 `rjob-container` 加一个 `compute.container.build` 能力、并换一个带 nvidia toolkit 的 worker 镜像——那是另一件事，不在本设计里。

### 5.5 因此设计上的取舍

* 不给「在别处构建」这个配置口。构建就在这次运行跑容器的那台 daemon 上（第四节）。
* 后端的 docker 端点不是本机 unix socket 时，带未推送镜像的运行**默认拒绝**，信息里点明 M6/M7 这个静默失败。只有配置显式写了 `remote_endpoint_paths_identical: true`（声明两边路径完全一致，例如同一个 GPFS 挂在同一路径）才放过，并在收据里记下这个声明。这是给「两边路径真的一样」的部署留的窄口，不是推荐做法。

---

## 六 功能冒烟：目标架构训 1 步

### 6.1 为什么只核对版本不够

`_probe` 读的是 `importlib.metadata.version(...)`，也就是包的元数据。`fla 0.4.1` 装在 `torch 2.10` 上，元数据两个都对，`import fla` 可能都过，真跑一步反向传播才炸（kernel 对不上 torch 的 ABI）。今天的 `smoke_command` 是 `docker run --rm --network=none` 跑一条 argv，没有 GPU、没有挂载、300 秒上限——够做 `import trl`，不够训一步。

### 6.2 `smoke` 变成一个对象

```json
"smoke": {
  "command": ["/usr/local/bin/python", "/opt/multivac-rsi/smoke/one_step.py"],
  "files": { "/opt/multivac-rsi/smoke/one_step.py": "smoke/trl_one_step.py" },
  "mounts": [ { "source": "{site:…}/tiny-model", "target": "/models/tiny", "read_only": true } ],
  "env": { "HF_HUB_OFFLINE": "1" },
  "gpu": 1,
  "network": "none",
  "timeout_s": 900,
  "on_cache_hit": "always"
}
```

* `command`：沿用今天的校验（必须走配置的解释器，或者绝对程序路径）。
* `files`：`{文件名: 配置目录内的相对路径}`。平台把它们拷进运行目录下的暂存目录，只读挂到容器的 `/opt/multivac-rsi/smoke/<文件名>`，**不进镜像**：镜像里装的是库，冒烟脚本是任务的东西，不该留在镜像层里。挂载点 `/opt/multivac-rsi/smoke` 不许被别的 `mounts` 盖住。
* `mounts`：只读、绝对路径；给一个极小的模型/数据。
* `gpu`：`> 0` 时构建后的冒烟加 `--gpus <n>`。
* `network`：默认 `none`。要 `none` 以外的值必须显式写，并且只能是后端 capabilities 里有的模式。
* `timeout_s`：默认 300（和今天一致），训一步的典型值 600–1800。
* `on_cache_hit`：`always`（默认）/ `once`。

**冒烟脚本是任务的，不是平台的。** 平台不内置「怎么训一步」——那是 adapter / 任务包的事（和 `docs/` 里「nothing is built-in」一致）。平台只负责：把脚本放进去、按配置跑、看退出码。

### 6.3 没过就拒绝启动

* `_probe` 或 `_smoke` 失败 → `assemble_run_images` 抛错，运行在任何租约之前就停。信息里给退出码和 stderr 尾部。
* **没有静默回退。** 只有配置里显式写了 `fallback_image`（一个摘要字符串）才会回退，而且回退时：
  * 收据里记 `"assembly_outcome": "fallback"` 和失败原因；
  * 运行报告里有这一条，所以结果不会被当成「最新版跑出来的」。
* `gpu > 0` 的冒烟，在一台没有卡的 daemon 上（比如现在的控制机）**不能跑**。那种情况下平台拒绝组装，而不是悄悄降成 CPU 冒烟。

---

## 七 磁盘与缓存清单

### 7.1 实测的出发点（控制机，2026-11-19）

| 事实 | 值 |
| --- | --- |
| docker 数据目录 | 数据卷上的一个目录（overlay2） |
| `/data` | 400 GB，**剩约 30 GB**（93%） |
| 根盘 `/` | 100 GB，97% |
| 镜像 | **164 个，289.9 GB，其中 289.7 GB（99%）没有容器引用** |
| dangling 镜像 | 63 个 |
| 单个 GPU 训练镜像 | **约 34 GB**（llamafactory / openrlhf / unsloth / verl / trl-peft-gpubase 都是这个量级） |

也就是说：**今天这台机器上根本放不下再一个 34 GB 的 GPU 训练镜像**。手工路 B 已经把 /data 填到 93%，99% 是没人用的。给组装加自动化之前先要有闸门，否则第一次 GPU 组装就把控制机写满。

### 7.2 构建前的磁盘闸门

构建（和拉基础镜像）之前：

1. `docker info --format '{{.DockerRootDir}}'` 拿到数据目录；
2. 用 `os.statvfs(那个目录)` 读剩余字节——**不用 `docker system df`**：在这台机器上它要跑 2 分钟以上（164 个镜像），不适合放在启动路径里；
3. 需要的空间 `required = wheelhouse_bytes × expansion_factor + min_free_gb`
   * `expansion_factor` 默认 3.0（wheel 解包 + pip 自己的拷贝）；
   * `min_free_gb` 默认 20，意思是**构建完还要剩这么多**；最小 1，写 0 会被拒绝——wheelhouse 很小时 `required` 会变成 0，而「剩余 ≥ 0」是一个永远不可能不成立的比较，一个拒不了的闸门比没有闸门更坏，因为收据上写着 `checked`；
   * 基础镜像不计入：它必须本地已经有（下一条），所以它的空间已经占掉了。
4. `free < required` → **拒绝**，信息里给目录、剩余、需要、换算过程，以及是哪一项要构建。不删任何东西，不自己腾地方。
5. 端点不是本机 socket 时，数据目录在别的机器上，这里读不到：收据里记 `disk.checked = false` 和原因，而不是瞎猜一个数。

可配置（组装说明里的 `disk` 块）：`expansion_factor`、`min_free_gb`。两个就够，三个会互相重复计。

收据里除了 `free_bytes` / `required_bytes` 还记 `headroom`（两者之比）。为什么要这一项：一次通过的构建不说明紧盘会被拒绝——`docs/evidence/2026-11-19-assembled-trl-latest.json` 那次 `headroom` 是 3.57，是宽裕条件下过的。闸门的紧端没有专门造一次紧盘去测，这个数让读收据的人自己看出来，而不是把「checked: true」当成「测过了」。

**基础镜像永远不拉。** 它必须已经在那台 daemon 上，否则组装直接拒绝并点名是哪个镜像。这样一台机器上多出来的每一个镜像字节，都来自某个人自己跑过的命令；pip 解析是这条路上唯一的网络动作。

### 7.3 清单：只列，不删

新增 CLI：

```
python -m multivac_rsi.framework_images cache --list [--json]
```

对每个带 `multivac-rsi.assembly.key` label 的镜像列出：

* tag、image Id、大小、创建时间
* `assembly_key`、`lock_sha256`、`base_image`
* 有没有容器在引用它
* `runs_root` 下还有没有运行目录的 `framework_images.json` 提到这个 Id ——**这一列才是人判断「能不能删」的依据**

以及一行汇总：数据目录、剩余空间、组装镜像总大小。

规矩：**平台不执行删除**。`--list` 可以把对应的 `docker image rm …` 行写进一个文件，由人自己去跑。平台不跑，也不在运行里跑。

---

## 七点五 推送（可选，默认关）：给 GPU 租约用

### 7.5.1 为什么需要

实测（第五节 M4）：**在一台 daemon 上构建的镜像，在另一台 daemon 上是 `No such image`**。集群作业（rjob）是按摘要从仓库拉镜像的，看不到任何 daemon 的本地镜像。所以「本地构建、不推送」这条路对 GPU 训练没用——这是第 5.4 节的结论，三条原因里最根本的一条。

推一下就解决了这一条：镜像进了本部署自己的私有仓库，租约按摘要拉，和路 A 的现成镜像没有区别。所以路 D = 路 C + 一步推送。

### 7.5.2 配置

```json
"assemble": {
  "base_image": "{site:gpu_base}",
  "python": "/usr/local/bin/python",
  "version_package": "trl",
  "packages": { "trl": "latest", "torch": "keep" },
  "push": { "repository": "{site:user_images}" }
}
```

* **默认关**。没有 `push` 块就是路 C，一行行为都不变。
* `repository` 只能是 `{site:NAME}`：仓库地址是部署事实，**不进被跟踪的文件**（`scripts/site_leak_check.py` 是守这条的东西）。校验上它必须是一个干净的仓库引用（`host[:port]/path`），**不许带 tag、不许带摘要**——tag 由组装键推出来，摘要由仓库给回来。
* 例子：`examples/config_fragments/training_trl_assembled_pushed.json`。

### 7.5.3 顺序，以及为什么是这个顺序

```
解析（唯一的网络动作）
  → 磁盘闸门
  → 离线构建（--network=none --pull=false）
  → probe：把每个版本从构建好的镜像里读回来
  → smoke：按配置在镜像里训一步
  → push
  → 读回仓库给的摘要
  → 再 probe 一次那个摘要
  → 租约用 repo@sha256:<摘要>
```

* **推是最后一步。** 到仓库里的，是这次运行已经探过版本、已经过了冒烟的那个镜像，不是一个候选。冒烟没过就根本不推（有测试）。
* **租约用摘要，永不用 tag。** tag 是一个别人可以搬的指针；一个记了 tag 的运行是没法从自己的记录里复现的。
* **推完要再探一次。** 到这一步为止被验证过的是本地镜像，而工作节点将来拉的是「仓库现在在那个摘要下放着的东西」。读回的 `RepoDigests` 里必须正好有一条属于这个仓库，否则拒绝（不肯按 tag 命名）。

### 7.5.4 tag：一个组装键一天一个，绝不覆盖

**同一个组装键、同一天的第二次推送会复用那个 tag，而不是被拒。** 原来是直接拒绝，于是一个分层运行、或者同一分钟内起的几个子运行，从第二个起全部起不来——而这个平台是按「运行能不能跑完」被评判的，这比它避免的那次重复推送更糟。现在的做法是：tag 已存在就把它 `pull` 下来，从镜像上读回 `multivac-rsi.assembly.key` 标签，和本次的组装键比对，再像新推送一样 probe 一遍；一致就复用那个摘要并在收据里记 `reused_existing_tag: true`，不一致就拒绝（组装键只取前 12 位进 tag，会碰撞，而仓库是共享的）。**任何情况下都不移动已有的 tag。**

一次推送**只算一次日期**：原来每次调用都重算 UTC 当天，于是 23:59:50 UTC 开始推、过了午夜才记录，收据会写第二天的 tag，而仓库里是前一天的那个——摘要仍然正确所以租约能用，但收据的 `tag` / `reference` 指向一个不存在的名字。现在检查、打标、推送、记录用的是同一个字符串。

tag = `multivac-rsi-<role>-<adapter>-<UTC 日期>-<组装键前 12 位>`。

* 组装键是内容（基础镜像 + 解释器 + 解析出来的锁 + Dockerfile 模板版本 + 冒烟），所以解析出同一个锁的两次运行想要同一个 tag；日期在那里是为了翻仓库的人能看出它什么时候来的。
* **推之前先查仓库里有没有这个 tag**（`docker manifest inspect`，只读，不拉）。有就**拒绝**，并说出那是同一个组装键已经推过了：要么在配置里直接写那个摘要（走路 A），要么明天的日期会给这次构建一个自己的 tag。
* 这条拒绝平时不会碰到：收据是每做完一个库就写的，所以重开会走「已记录」那条分支，连解析都不做。它挡的是「收据丢了、同一天同一个锁又推一次」。

### 7.5.5 收据里记什么

```json
{
  "role": "train", "adapter": "trl",
  "image": "{仓库}@sha256:…",            // 租约用这个
  "source": "assembled_and_pushed",
  "local_image_id": "sha256:…",          // 构建出来的那个
  "pushed": { "repository": "…", "tag": "…", "reference": "…",
              "digest": "…@sha256:…", "readback_probe": "ok",
              "reused_existing_tag": false },
  "requested_packages": { "trl": "latest", "torch": "keep" },   // 问的是什么
  "packages": { "trl": "1.18.0", "torch": "2.9.1+cpu" },        // 问到了什么
  "install_set": { "trl": "1.18.0", "datasets": "5.2.0", "…": "…" },  // 整个解析结果
  "kept_from_base": { "torch": "2.9.1+cpu" },
  "constraints_sha256": "…", "proxied_egress": true,
  "pypi_source": { "mode": "host", "index_url": "…", "index_from": "file",
                   "config_files": ["/etc/pip.conf"], "env_vars": [], "no_proxy": ["…"] },
  "disk": { "checked": true, "free_bytes": …, "required_bytes": …, "headroom": 3.57 },
  "assembly_key": "…", "lock_sha256": "…", "resolution_dir": "train.trl.2"
}
```

**「latest 解析成了什么」要完整记下来，不只是版本号。** 被点名要求的包只是答案的一部分：`install_set` 是这次解析定下来的**全部**钉子（那次实测是 9 个，只有 `trl` 被点名过），`kept_from_base` 是从基础镜像里读出来、变成约束的那些，`constraints_sha256` 是约束文件的哈希，`pypi_source` 是问了哪个索引（`host` 模式还包括**是哪台机器的哪个文件说的**）。带哈希的锁文件本身留在 `resolution_dir` 里，收据记它的名字和 `lock_sha256`；收据自己看得懂「装了什么」，不必再去翻运行目录。

`verify_run_images` 对 `source == "assembled_and_pushed"` 的条目走的是**和路 A/B 一样**的摘要校验（`repo@sha256:…`），只有 `local_build_unpushed` 才按裸 `sha256:<64hex>` 校。

### 7.5.6 平台检查的变化

第四节那条「未推送的镜像绑定后端」的规则，现在只对**不推的**组装块生效：

* 组装块有 `push` → 对后端没有要求。`compute.backend` 可以是 `rjob`，这就是 GPU 那条路。
* 组装块没有 `push` → 还是原来的规则（后端必须是在本机 daemon 上跑容器的那种，端点必须是本机 socket）。
* 一次运行里混着两种：**不推的那个仍然把整个运行绑死在它的 daemon 上**（有测试）。拒绝信息里现在多一条出路：「给那些组装块一个 push repository」。
* `verify_unpushed_daemon` 只管 `local_build_unpushed` 的条目——推过的镜像在仓库里，daemon 身份对它没有意义。

**构建还是在控制器自己那台 daemon 上。** `rjob` 后端没有 `docker_bin`，所以用控制机探出来的那条 argv。也就是说：控制机负责构建和推送，集群负责拉和跑。控制机仍然需要基础镜像在本地（第 7.2 节：永远不拉）。

### 7.5.7 推完之后，本地那份只上清单

推成功之后，本地那个镜像的字节在仓库里有一份、按摘要可寻，所以它是**最容易判断「删了不丢东西」的那一类**。`cache --list` 的行里多一列 `pushed_as`（从运行目录的收据里对出来的），`--removal-script` 会把它也列进去（条件：没有容器在用）。**平台仍然不执行删除**，脚本是写给人读的。

---

## 八 明确不做

* 不做共享盘环境包。
* 不推到任何不是本部署自己的仓库。`repository` 只从站点档案来。
* 不自动覆盖 tag，不自动删除本地副本。
* 不自动回退：冒烟没过就拒绝启动（第 10.6 节）。
* 基础镜像不自动跟新：永远是人选的摘要。
* 「最新」不在链的每一代重算。
* 平台不删除任何镜像。

---

## 九 实现落在哪些文件

| 文件 | 是什么 |
| --- | --- |
| `src/multivac_rsi/image_assembly.py`（**新**） | `SmokeSpec` / `PushSpec` / `PypiSource` / `AssembleImageSpec`（配置形状 + 校验）、`extract_image_assembly` / `pending_section`、`check_image_endpoints` + `declared_image_endpoints` 钩子、`verify_unpushed_daemon`、`LocalImageAssembler`（解析 → 锁 → 磁盘闸门 → 离线构建 → probe → smoke → 可选 push → 读回摘要再 probe）、`assemble_run_images`、`cache_inventory` |
| `src/multivac_rsi/framework_images.py` | 公开 `DIGEST_IMAGE` / `PACKAGE_NAME` / `CONSTRAINT_LINE` / `sha256_file` / `smoke_argv` 给组装路复用；`SOURCE_*` 常量；`prepare` 补 `source: built_and_pushed`；`verify_run_images` 对 `source == local_build_unpushed` 的条目按 `sha256:<64hex>` 校验 `image`，其余仍按 `repo@sha256:…`；`cache` 子命令（`--list` / `--removal-script`） |
| `scripts/launch_example.py` | 把自己的 `--site` 通过 `MULTIVAC_RSI_SITE_PROFILE` 传给控制器（`controller_env`） |
| `src/multivac_rsi/run_config.py` | `_training_adapters` 用 `pending_section` 读未解析的段；`launch_readiness` 新增 `framework_images` 检查项；`_run_from_config` 在 `_launch_factories` 之前调 `assemble_run_images`；`verify_run_images` 调用点之后补 daemon id 比对 |
| `src/multivac_rsi/site_profile.py` | 只改了一处：`load_site` 拒绝未知顶层字段时，说出未知的是哪几个，并指向 `values`（加法配置的去处）。索引不从这里读，见 §2.4.1 |
| `examples/sites/example.json` | 三个假值 `pypi_index_url` / `pypi_extra_index_urls` / `pypi_trusted_hosts`，让跟踪的配置片段能被模板绑定（`tests/test_site_values_stay_local.py`） |
| `examples/config_fragments/` | `training_trl_assembled.json`（不推）、`training_trl_assembled_pushed.json`（推） |
| `examples/run_configs/` | `assemble_trl_one_step.py`（训一步的冒烟例子）、`assemble_trl_constraints.txt` |
| `tests/test_image_assembly.py` | 88 个。`pypi_source` 两种形状与缺字段的拒绝、空格分隔的复数键、`{site:NAME}` 经 `bind_values` 走完整条配置路径、发出去的片段经启动器自己的路径（`derive_launch` + staging）能加载、启动用的那份站点档案被传下来且读不出来就拒绝、同键同日的 tag 复用与冒名拒绝、环境变量优先于配置文件且来源记不下来就拒绝、发出去的片段能用模板绑定并解析通过、推送只算一次 UTC 日期、拒不了的磁盘闸门被拒；组装发生在 claim 与第一拍之后（用假 claim 记顺序）、输掉 claim 的那个控制器不留 `framework_assembly/`、组装抛错之后目录能被别人正常认领且这一步不写 `runtime_failure.json`、研究绑定校验在 claim 之前和组装之后各做一次且后一次看到的是解析后的镜像；配置校验、request key 跟文件内容、未解析段的 pending 视图、端点与后端拒绝、插件钩子、keep 变约束、基础镜像不拉、离线构建与 label、缓存命中仍 probe、冒烟失败拒绝启动、冒烟挂载不存在就报错、同目录二次启动不重新解析、请求变了就拒绝、第二个库失败后重开只解析它、链共享目录、磁盘闸门、daemon 身份、清单只列不删；推送那一组见第 7.5 节 |
| wheel | 改了 `src/multivac_rsi` → 从干净的 `git archive HEAD` 导出重建 agent-runner wheel，单独一个提交 |

为什么新开一个模块而不是堆进 `framework_images.py`：那个文件已经 657 行，而且它的两条路（prebuilt / resolve+prepare+push）是一个闭合的东西。组装路要复用它的校验和探针，但它自己的 `FrameworkImageSpec` 要求 tag 带 registry（因为它要 push），`prepare` 的最后三步也是围着 push 写的。把第三、第四条路放在旁边，复用公开出来的那几件，比在里面加 `if not push` 分支要诚实。

---

## 十 阶段二实现说明（已落地的取舍）

### 10.1 `lease.image` 是对象时，配置本身不被改写

解析结果不写回运行配置文件，也不在解析前替换成占位符：`extract_image_assembly` 就地读那个对象，配置快照里留下的仍然是**当初要求的东西**（`{"demo": "latest", "torch": "keep"}`），收据里才是拿到的东西。`assemble_run_images` 返回的是一个**新的** `RunConfig`（`dataclasses.replace`），里面每个被组装的 `lease.image` 是一个具体镜像、`version` / `dependencies` / `python` 是解析出来的值——从那一步往后，运行看到的和一个 prebuilt 运行看到的完全一样，`verify_run_images` 走的也是同一条校验。

### 10.2 静态检查怎么处理还没解析的配置

`launch_readiness` 要把配置声明的租约加起来，而训练适配器要 `version`、租约要 `image` 字符串。它读的是 `pending_section()` 给的一份副本：`lease.image` = `multivac-rsi-pending-assembly`，`version` = `pending-assembly`。两个值都**不是任何地方的合法值**——镜像名在任何 daemon 上都不存在，版本号对不上任何发布——所以一条绕过了组装的路会响亮地失败，而不是悄悄跑基础镜像。副本不落盘。

### 10.3 范围：训练和推理，不含评测器自己的镜像

`training` / `inference`（含每一项 `alternative_adapters`）的 `lease.image` 支持组装。评测目标的 `evaluator_runtime.execution.lease.image` **这一阶段没做**：那个值来自任务包，不是运行配置，改写它要在 `setup.prepare_package` 之后、也就是把组装拆成两处。要用就还是走摘要（路 A/B）。这是一个明确的缺口，不是一个假装补上的东西。

### 10.4 配置点名的文件：在配置旁边，或者在这次运行的快照里

`constraints` 和 `smoke.files` 的源路径有两种写法，都不许 `..`、不许符号链接：

* **相对路径**——相对运行配置所在目录（原样不变）。一份自己手写、文件就放在旁边的配置用这个。
* **`{config_dir}/NAME`**——`{config_dir}` 是既有机制：直接启动时 `RunConfig.load` 把它展开成配置自己的目录，经 `scripts/launch_example.py` 启动时由启动器展开成**快照里**那个示例的目录（`derive_launch`）。

为什么必须允许第二种（实测结论）：启动器把绑定好的配置写进 records 旁边的一个 staging 目录、并在那里启动控制器，所以「相对运行配置目录」指的是那个 staging 目录——于是**任何带 `constraints` 或 `smoke.files` 的组装块，经启动器启动都起不来**。快照是这次运行自己的、在运行期间不变的那棵树，所以它里面的文件和配置旁边的文件一样可信：允许的只有这两处，其它绝对路径照旧拒绝（信息里会说它越过了这两个边界）。

发出去的那两个片段因此写成 `{config_dir}/assemble_trl_constraints.txt`，而 `tests/test_image_assembly.py` 里有一条测试走的是启动器自己的那条路（`derive_launch` + staging 目录 + `RunConfig.load`），把这两件事钉住。

### 10.5 插件自己选设备这件事，是钩子而不是猜

平台能读运行自己的 `compute` 段。插件可以给自己选一个设备（评测插件 options 里的 `container_compute`、任务 setup 的 `configure_compute`），平台枚举不了插件的 options，所以插件用 `declared_image_endpoints()` 自己说——和现在 `required_environment()` 一样的声明方式。声明了就一起查，没声明就只查顶层。**没声明的那部分是个洞，写在这里，不假装补上了。**

### 10.6 冒烟失败就是拒绝

`_probe` 或 `_smoke` 失败 → 抛错，运行在任何租约之前停。`fallback_image` 这一阶段只做了校验（必须是摘要），自动回退的那条路**还没接**：宁可拒绝，也不要一个"回退了但看起来正常"的运行。要回退就人改配置重开。

### 10.7 缓存命中也要 probe

命中缓存（同一个 assembly key 的 label）只省构建，`_probe` 每次都跑——收据说的是"当初构建出什么"，不是"这台 daemon 现在有什么"。冒烟按 `on_cache_hit`：默认 `always`，写 `once` 则命中时跳过，并在收据里记 `smoke: skipped_on_cache_hit`。
