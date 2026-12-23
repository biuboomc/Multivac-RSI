# 改名迁移说明：`rsiplat` → `multivac_rsi` / `multivac-rsi`

产品叫 **Multivac-RSI**。AC002 之后，Python 包从 `rsiplat` 改名为 `multivac_rsi`。
这是**一刀切**：没有转发旧名的兼容包，没有旧命令别名，旧的 entry-point 组不再读。
本页是仓库里除历史记录外唯一一份写着旧名的文档，告诉你自己的配置、插件、脚本和机器要改什么。

## 一、对照表

| 是什么 | 旧 | 新 |
|---|---|---|
| import / 模块路径 | `rsiplat.x.y` | `multivac_rsi.x.y` |
| 发行包（`pip`、`dependencies`） | `rsiplat` | `multivac-rsi` |
| wheel 文件名 | `rsiplat-0.1.0-py3-none-any.whl` | `multivac_rsi-0.1.0-py3-none-any.whl` |
| Agent 的命令 | `rsiplat lease …`、`rsiplat eval …` | `multivac-rsi lease …`、`multivac-rsi eval …` |
| 运维命令 | `rsiplat-run`、`rsiplat-images`、`rsiplat-monitor` | `multivac-rsi-run`、`multivac-rsi-images`、`multivac-rsi-monitor` |
| `python -m` | `python -m rsiplat.run_config` 等 | `python -m multivac_rsi.run_config` 等 |
| entry-point 组 | `rsiplat.task_evaluations`、`rsiplat.backends` 等 12 个 | `multivac_rsi.task_evaluations`、`multivac_rsi.backends` 等 |
| 仓库自带的评测插件 | 发行包 `rsiplat-evals-<名>`，模块 `rsiplat_evals_<名>` | `multivac-rsi-evals-<名>`，`multivac_rsi_evals_<名>` |
| schema 标识 | `rsiplat.<名>.vN` | `multivac_rsi.<名>.vN` |
| 站点配置目录 | `~/.config/rsiplat/` | `~/.config/multivac-rsi/` |
| 环境变量 | `RSIPLAT_*` | `MULTIVAC_RSI_*`（`RSI_*` 不变） |
| git 配置键 | `rsiplat.siteprofile` | `multivac-rsi.siteprofile` |
| skill 文件 | `rsiplat-compute.md` 等 5 个 | `multivac-rsi-compute.md` 等 |
| 镜像 label | `rsiplat.assembly.{key,lock,base,run}` | `multivac-rsi.assembly.{key,lock,base,run}` |
| 本地默认镜像名 | `rsiplat-agent-runner:full` 等 | `multivac-rsi-agent-runner:full` 等 |
| HTTP 头（runs 控制台） | `X-Rsiplat-Console` | `X-Multivac-Rsi-Console` |

## 二、每台机器要做的事

1. **移动站点配置目录**：`mv ~/.config/rsiplat ~/.config/multivac-rsi`。移完检查 `site.json` 里
   `credential_files` 若写的是绝对路径，路径里的目录名要跟着改。`site.json` 自己的
   `schema_version` 可以不改（旧写法仍然读得了）。
   不移的后果：平台和 `scripts/site_leak_check.py` **拒绝**并打印这条 `mv` 命令——不会悄悄当作
   “本机没有站点值”。
2. **改环境变量名**（shell 配置、CI、git 钩子里）。由人或站点设置、改名后旧名会被**拒绝**的 8 个：

   | 旧 | 新 | 谁读 |
   |---|---|---|
   | `RSIPLAT_SITE_PROFILE` | `MULTIVAC_RSI_SITE_PROFILE` | 站点配置查找、泄漏检查 |
   | `RSIPLAT_RJOB_SSH_IDENTITY` | `MULTIVAC_RSI_RJOB_SSH_IDENTITY` | rjob 后端的 ssh 身份 |
   | `RSIPLAT_RJOB_SSH_USER` | `MULTIVAC_RSI_RJOB_SSH_USER` | 同上 |
   | `RSIPLAT_SSH_DIR` | `MULTIVAC_RSI_SSH_DIR` | Agent 侧命令的密钥目录 |
   | `RSIPLAT_SOCKET_DIR` | `MULTIVAC_RSI_SOCKET_DIR` | 子运行的套接字目录 |
   | `RSIPLAT_DETACHED_SESSIONS` | `MULTIVAC_RSI_DETACHED_SESSIONS` | 分离会话开关 |
   | `RSIPLAT_DETACHED_POLL_S` | `MULTIVAC_RSI_DETACHED_POLL_S` | 分离会话轮询间隔 |
   | `RSIPLAT_DETACHED_INACTIVITY_S` | `MULTIVAC_RSI_DETACHED_INACTIVITY_S` | 分离执行的不活动上限 |

   平台设给租约里进程的两个也改了名：`RSIPLAT_LEASE_ID` → `MULTIVAC_RSI_LEASE_ID`、
   `RSIPLAT_ROLE` → `MULTIVAC_RSI_ROLE`。这两个不会被拒绝（两端同一份代码），但你自己的训练
   / 推理脚本若读它们，要改名。策略里保留的前缀也从 `RSIPLAT_` 换成了 `MULTIVAC_RSI_`。
3. **改 git 配置键**（设过的检出才需要）：
   `git config multivac-rsi.siteprofile "$(git config rsiplat.siteprofile)" && git config --unset-all rsiplat.siteprofile`
4. **重建镜像**。Agent 敲的命令来自镜像里装的 wheel，所以**每一个会跑 Agent 会话的镜像都要用
   新 wheel 重建**：agent-runner 本身，以及以它为底构建的任务镜像（`docker/aisle_tasks/`、
   `docker/cpu_tasks/`）。没重建的镜像起会话时会被**拒绝**，报错写着“this agent-runner image
   predates the rename”。只装了评测 / 训练框架、不装平台 wheel 的镜像（框架镜像、vLLM、
   评测器镜像）不受影响：平台代码是运行时送进去的。
5. 本机若曾 `pip install` 过旧包，卸掉它（`pip uninstall rsiplat`）；本来就不该装（见
   `docs/KNOWN_ISSUES.md`）。

## 三、自己的配置、插件、脚本要改什么

* **运行配置**：`schema_version` 写新名；配置里引用的模块路径
  （`rsiplat.loop_operations.…:fn`、`rsiplat_evals_…`）改成新名。用旧 `schema_version` 的配置
  会被拒绝，报错里写着该写成什么。仓库自带的示例已经全部改好。
* **自己的插件**：`pyproject.toml` 里 `dependencies` 写 `multivac-rsi`；entry-point 组写
  `multivac_rsi.<组>`（旧组名下注册的插件**不会被发现**，也不会报错——这是唯一一处“悄悄不认”，
  因为平台无从知道一个陌生组名是冲着它来的）；代码里 `import multivac_rsi`；插件类声明的
  `api_version` / `backend_api_version` 写新名。仓库自带的 8 个 `rsiplat-evals-*` 插件已改名为
  `multivac-rsi-evals-*`，没有转发。
* **读 `RSIPLAT_LEASE_ID` / `RSIPLAT_ROLE` 的训练或推理脚本**：改名。
* **按名字找东西的外部脚本**：进程名、命令名、镜像 label、`/opt/rsiplat-runtime-*` 之类的路径
  都改了，见第一节。

## 四、改名之前的运行

* **读得了**：AC002 及更早的运行目录在 Monitor、runs 控制台、结果与审计里照常显示。
  旧的 schema 标识由 `src/multivac_rsi/legacy_identifiers.py` 这一张表认出来，别处不写旧名。
* **不能续跑、接管、分叉，也不能用新工具去控制**：它冻结的配置指向已经不存在的模块。
  新代码遇到这类请求会**先拒绝并说明原因**，不会做到一半才失败。要对它做操作，用它启动时
  的那份平台快照（它的 `control/run_config.json` 里 `agent.worker.runtime_source_root`）；
  要继续那项工作，起一个新运行。
* **改名前启动、现在还活着的控制器**：存储回收照常认得它（不会回收它正在用的目录）。
  停它用它自己的快照，或者直接给控制器进程发 SIGTERM。
* 改名前组装的本地镜像（`rsiplat.assembly.*` label）不再被认作可复用，会重新组装；
  旧的可以用 `docker images --filter label=rsiplat.assembly.key` 找出来清掉。

## 五、旧名还留在哪里

仓库里只有四类地方还写着 `rsiplat`，`tests/test_one_cut_rename.py` 把这一条钉成了测试：

1. **历史记录，不改**：`docs/development_records/`、`docs/evidence/`、`docs/progress/`、
   `docs/superpowers/`、`artifacts/`、各 `examples/**/development_records/`、
   `docs/REPOSITORY_AUDIT_20261011.md`，以及 `docs/RELEASE_NOTES.md` 里 AC002、AC001 两节的原文。
2. **认旧名的那张表**：`src/multivac_rsi/legacy_identifiers.py` 及其测试；外加
   `scripts/site_leak_check.py` 里标了 `legacy-name` 的三行（它要在什么都导入不了的地方运行，
   所以带一份副本，测试钉住副本与表一致）。
3. **本页**。
4. **已经存在的镜像的名字**：示例配置里的 `{site:user_images}:rsiplat-…` 和
   `{site:registry}/rsiplat-agent-runner@sha256:…`。它们是私有仓库里已有镜像的名字，改字符串
   镜像不会跟着改名；**下次重建该镜像时改用新标签**。
