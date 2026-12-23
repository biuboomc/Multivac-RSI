# Agent CLI（设计方案 A）

**架构决议（2026-09-17）：** 主执行路径**不是** `work.exec(runner --prompt)`。相反，**模型驻留在 Harness 内部**，通过**统一的平台 CLI**（`multivac-rsi …`）驱动算力。宿主（Host）仅负责门控（预算 / 策略）并将请求映射到具体后端（`mock-rjob` / `mock-sandbox` / `local` / 以及后续真实后端）。模型始终不会接触到 `rjob` 或 `sandboxctl`。

**面向连接的租约（2026-09-17）：** `request`（配合 `wait`）返回一个**不透明租约 ID（opaque lease ID）**，随后返回统一门控（`Agent Gate`）连接入口。模型接着使用**单次执行**命令 `multivac-rsi connect <lease_id> -- <cmd…>`（或 `rsiconnect …`）发起**连接**，而**宿主门控（Host gate）**负责持有 SSH / 会话密钥并执行代理转发。**私钥绝不会交给模型。** 交互式 `multivac-rsi connect <id>` 在租约隔离边界（拒绝列表 denylist + 账本 ledger）内使用 **Session / `open_channel`** REPL，而**绝不是**宿主进程 `bash -i`。单次命令 `connect <id> -- cmd` 作为快捷方式保留（不替代交互式会话）。`release` 用于归还机器资源。`lease exec` 仅作为轻量级兼容辅助命令保留。

```
  harness / model                 Host                         backend
 ┌──────────────────┐  Unix JSON ┌────────────────────┐       ┌──────────────┐
 │ multivac-rsi lease …  │ ─────────► │ AgentGateServer    │ ────► │ PolicyGateway│
 │ multivac-rsi connect  │ RSI_AGENT_ │  (run_dir/          │       │ → ComputeBackend
 │ (agent_cli)      │  GATE sock │   agent.gate.sock) │       │   (mock/local/…)
 └──────────────────┘            └────────────────────┘       └──────────────┘
                                      │
                                      │ 密钥 / 令牌仅保留于此
                                      ▼
                                 会话代理（CLI 输出中不含任何密钥）
```

## 主流程

```bash
export RSI_AGENT_GATE=/path/to/run/agent.gate.sock

ID=$(multivac-rsi lease request --role env --image local:agent --timeout 60)
multivac-rsi lease wait "$ID" --until READY
# wait 输出的 JSON 包含 "entry": {lease_id, protocol: "gate"}

multivac-rsi connect "$ID"                 # 交互式 Session REPL（需要 allow_session）
multivac-rsi connect "$ID" -- echo ok      # 经由宿主门控（Host gate）的单次执行快捷方式
rsiconnect "$ID" -- echo ok           # console_scripts 别名

multivac-rsi lease release "$ID"
```

`lease entry <id>` 用于重新打印机器连接入口。`lease exec` 仍可作为旧版单次执行辅助命令使用；对于类 SSH 执行路径，请优先使用 **connect -- cmd**。


## 内核执行路径（方案 A：Harness 会话）

`KernelCycleImprover` / `build_executor` **默认**采用 `HarnessExecutor`（在 `.rsi/` + `harness/<id>/` 上维持持久化会话）。当 Harness 启动时，系统会自动注入 `RSI_AGENT_GATE`，从而使**会话内智能体**自行运行 `multivac-rsi lease|wait|connect|release`。平台已为 dsh / codex / opencode / pi 预置技能 `multivac-rsi-compute`。

未设置 `RSI_EXECUTE_MODE` 时默认走 Harness 模式。`RSI_EXECUTE_MODE=connect-cli` 会选择宿主的 `ConnectCliExecutor`（**仅用于脚手架 / 冒烟测试**）。设置 `legacy-prompt` 会**直接抛出异常**——严禁静默复活宿主侧喂入提示词的旧路径。

可选脚手架配置项：`RSI_CONNECT_ROLE`（默认 `env`）、`RSI_CONNECT_IMAGE`（默认 `local:connect-cli`）。

## 已否决 / 非主推路径

* **已否决：** 将 SSH 私钥交给智能体，或让其直接运行裸 `ssh`。
* **已否决：** 仅通过设置 `cwd=unit` 启动宿主进程 `bash -i`（会逃逸隔离边界并绕过命令拒绝列表）。交互式连接必须使用 Session / `open_channel`。
* **仅供脚手架：** 宿主 `ConnectCliExecutor`（非产品主路径）。
* **旧版辅助命令：** `multivac-rsi lease exec <id> -- <argv…>`（仍经由门控代理，同样不暴露密钥）。请优先使用 **connect**。

## 代码接入方式

```python
from multivac_rsi.host import Host

host = Host.create(task, backend, run_dir)
sock = host.start_agent_gate()   # → <run_dir>/agent.gate.sock
# 自动设置 os.environ["RSI_AGENT_GATE"]；同一路径也会按策略注入后续租约环境中，
# 以便执行单元内部的进程找到该套接字。
```

环境变量说明：

| 变量名              | 含义                                         |
|---------------------|----------------------------------------------|
| `RSI_AGENT_GATE`    | Unix 域套接字的绝对路径                      |
| `RSI_EXECUTE_MODE`  | 未设置 / `harness` = 产品主路径；`connect-cli` = 脚手架；旧版模式直接抛错 |
| `RSI_HARNESS`       | `HarnessExecutor` 使用的引擎 ID。必填——无默认引擎。已注册引擎：`claude-code`/`codex`/`dsh`/`opencode`/`pi`（以 `python -m multivac_rsi.harness_engine` 输出为准）。`claude-code` **并非开源引擎**：除非 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 精确列出该名称，否则 `require_open_source` 会拒绝启动 |
| `RSI_CONNECT_ROLE`  | 脚手架 ConnectCli 租约使用的角色（默认 `env`） |
| `RSI_CONNECT_IMAGE` | 脚手架 ConnectCli 租约使用的镜像             |

统一门控响应中不会出现任何机密信息。租约策略仍然完全源自 Task Spec 角色表（不存在调度器静默降级）。暴露给智能体的连接入口仅包含 `lease_id` 与 `protocol=gate`；后端 SSH 拓扑完全封装在适配器内部。

### 租约申请协议

CLI 选项会映射为如下协议字段：`--mem` → `mem_gb`，`--disk` → `disk_gb`，`--timeout` → `timeout_s`，`--gpu-mem` → `gpu_mem_gb`。直接发起 JSON 调用的客户端必须使用协议字段名。`lease.request` 仅接受 `op`、`role`、`image`、`timeout_s`、`gpu`、`gpu_mem_gb`、`cpu`、`mem_gb`、`disk_gb`、`exclusive` 和 `label`。包含未知字段的请求会在分配前直接失败；调用方无法自行指定请求者身份（requester identity）。未显式填写的资源字段保持既有默认值（CPU 2 核、内存 8 GiB、磁盘 20 GiB、GPU 0 卡、超时 300 秒）。

请求成功后会返回 `result.id` 与 `result.resources`，其中包含已获接受的公开资源规格（角色、镜像、GPU 数量与显存约束、CPU、内存、磁盘、独占标志以及超时时间）。这代表所申请的规格定义，而非实测硬件用量或调度器落点回执。策略挂载项、环境变量值、后端句柄、SSH 地址及凭证均被排除在外。CLI 默认仅输出裸租约 ID；指定 `--json` 可查看 `result` 对象，指定 `--raw` 可查看完整响应信封。

## CLI 命令参考

```bash
pip install -e .[dev]
export RSI_AGENT_GATE=/path/to/run/agent.gate.sock

multivac-rsi lease request --role env --image local:agent --timeout 60
multivac-rsi lease wait <id> --until READY          # 打印状态与入口信息
multivac-rsi lease entry <id>                       # 仅打印入口信息
multivac-rsi connect <id>                           # 交互式 Session（需要 allow_session）
multivac-rsi connect <id> -- python -c 'print("hi")'   # 单次执行快捷方式
rsiconnect <id> -- echo hi                     # 别名命令
multivac-rsi lease exec <id> -- python -c 'print("hi")'   # 旧版辅助命令
multivac-rsi lease put <id> ./local.txt /job/in.txt
multivac-rsi lease get <id> /job/out.txt --out ./out.txt
multivac-rsi lease logs <id>
multivac-rsi lease release <id>
multivac-rsi describe
```

### 退出码

| 退出码 | 含义                                    |
|--------|-----------------------------------------|
| 0      | 成功（connect/exec：远端返回码为 0）    |
| 1      | 通用错误 / 远端非零退出码 / I/O 错误    |
| 2      | `LeaseRejected`（策略拒绝等）           |
| 3      | `BackendError`（基础设施错误）          |
| 64     | CLI 参数用法错误                        |

错误信息会以“错误类型 + 消息”的形式输出到 stderr；传入 `--raw` 时会打印完整的 `{ok, result|error}` JSON 响应信封。

## 安全说明（鉴权 + 连接 + 路径边界）

* **租约归属权（Lease ownership）：** 每个租约在 `request` 阶段都会记录 `(requester, role)`。统一门控（`Agent Gate`）始终以 `Requester.AGENT` 身份行事。后续所有操作（`wait` / `exec` / `connect` / `put` / `get` / `release` / …）均会拒绝所有者非 `AGENT` 的租约——因此即便宿主的 **HEVAL/JUDGE** 租约 ID 意外泄露，智能体也无法通过门控触碰它。宿主侧自身的 `host_compute()` 调用不受该门控限制。
* **交互式连接（Connect interactive）：** `connect <id>` 通过 `backend.open_channel` 打开 Session（遵循单元/会话隔离边界；mock 后端被限制在单元目录内；真实适配器由宿主保管 SSH 密钥）。每一行输入都经由 `Session.run` 执行（经过命令拒绝列表检查与账本记录），**绝不**启动宿主 `bash -i`。该操作要求角色开启 `allow_session`（例如 `WORKER`）。
* **单次连接执行（Connect one-shot）：** `connect <id> -- <cmd…>` 是经由 `connect_exec` 执行的快捷方式（当后端声明支持会话时走 Session 拒绝列表，否则走 `exec`）。它**不**替代交互式会话，也不要求角色具备 `allow_session`。
* **put/get 宿主路径校验：** 智能体执行 `put` 的本地源路径以及 `get --out` 的输出目标路径，解析后必须位于当前运行沙箱（workspace / artifacts / scratch / unit staging）之内。类似 `/etc/hosts` 的越界路径会触发 `LeaseRejected[authz]`。
* **门控并发处理：** Unix 套接字门控为每个连接分配独立线程处理请求，确保单次调用不会出现队头阻塞（head-of-line blocking）。

## 真实 SSH 交互（适配器托管密钥）

在控制主机（control-host）控制平面上（当前智能体节点无法解析 `cluster.example`），将 `backend.open_channel` 对接至 `SshSessionChannel`（`multivac_rsi.compute.ssh_channel`），私钥仅保存在宿主上。门控调用链路保持不变：

`multivac-rsi connect <id>` → Session（拒绝列表）→ `SshSessionChannel.run` → `ssh -i <host-key> user@host -- argv`。

保留驻留工作节点（未经 PM/Dean 确认**切勿删除**）：

* META=`rsi-connect-hold-20260917-153609-70634649`
* REPL=`rsi-connect-hold-20260917-153609-70634649-vtjd7`
* SSH=`rsi-connect-hold-20260917-153609-70634649-vtjd7.account+root.ailab-project.pod@cluster.example`
* Specs: project_gpu, gpu=0, zero mounts, ROLL_0722

Mock 与本地交互模式同样严格限制在执行单元内部（`LocalProcessBackend` / `MockRjobBackend` 的 `open_channel`），绝不退回宿主 `bash -i`。

## Mock 机器入口

`MockRjobBackend` 为每个执行单元分配一个环回**端口标识（port identity）**，并返回 `protocol=local`、`host=127.0.0.1`、`user=job`。系统**不会**生成私钥文件，也**没有**任何可供智能体直接 SSH 连接的监听端口：`multivac-rsi connect <id> -- cmd` 始终穿过宿主门控（在目标单元内单次执行）。密钥与令牌仅驻留在适配器与门控进程内存中。

## 冒烟与单元测试

```bash
pytest tests/test_agent_cli.py tests/test_connect_cli_executor.py \
       tests/test_harness_gate_skills.py tests/test_harness_consciousness.py
bash scripts/agent-cli-smoke.sh
```

产品主路径是由运行配置（`python -m multivac_rsi.run_config`）启动的真实 Harness 会话，由智能体自行通过统一门控驱动 `lease → wait → connect → release` 闭环。单元测试则通过 `tests/harness_double.py` 中的测试专用适配器驱动执行器。

另请参阅 `docs/RSI_CORE.md`（核心索引）与 `docs/MOCK_PJLAB.md`（同一 CLI 背后的模拟后端说明）。

## 自由探索模式（产品默认行为）

产品主路径：在预算、租约与隐藏评测（HEVAL）约束下，由 Harness 会话自主开展自由探索。技能 `multivac-rsi-compute` 与 `multivac-rsi-eval`（及可选的 observe/iterate 技能）构成面向智能体的交互界面。宿主**不再**分阶段编排 `InnerLoop` 轮次。

已弃用 / 非产品路径（切勿作为主路径讲授）：`--own-loop`、`KeepGoalImprover`、`legacy_improve.TemplatePlanImprover`、宿主侧 `InnerLoop` + `KernelCycleImprover`。详见 `docs/RSI_CORE.md` 与 `docs/MIGRATION_NEUTRAL_DEFAULTS.md`。


开场简报硬性注入步骤：当 Harness 启动时，运行器会将 `.rsi/opening_brief.md` 作为首条用户消息注入会话（其中指明了 `.rsi/inventory.json` 与相关技能路径）。详见 `docs/MIGRATION_NEUTRAL_DEFAULTS.md`。
