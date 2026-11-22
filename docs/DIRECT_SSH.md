# Agent 直连 ssh（`direct_ssh`）

默认的交互方式是 Host 中介的 `Session`：每条命令单独执行，经过 `command_denylist`
与逐条审计，没有持久 shell、PTY 和 scp。`direct_ssh` 是按角色打开的另一种方式：
Agent 用普通的 `ssh`/`scp`/`sftp`/`rsync` 登录单元自己的 sshd，会话内不再逐条拦截。

## 开启条件

- 任务规格的角色策略：`direct_ssh: true`（要求同一角色 `allow_session: true`）。
  默认关闭；关闭时 `TaskSpec.to_dict()` 不写这个字段，旧规格及其摘要不变。
  单次运行可在运行配置 `task_setup.options.overrides.roles.<role>` 中打开，
  见 [RUN_ACCESS_POLICY.md](RUN_ACCESS_POLICY.md)。
- 后端声明 `Capabilities.direct_ssh` 并实现 `DirectSshBackend`
  （`ssh_grant`、`ssh_revoke`、`open_ssh_tunnel`）。
  - `rjob`：站点配置 `rjob_direct_ssh_port`（单元内 sshd 的端口，经 `--enable-sshd`
    启动），未配置则不声明，网关拒绝（`capability`）。站点没有默认值；
    在本机站点配置（`$XDG_CONFIG_HOME/multivac-rsi/site.json`，不提交，也不在任何 checkout 里）里设置，H集群一般为 `22`。
  - `local`、`docker`、mock：不声明。

- Agent 所在的工作镜像要有 `ssh`、`ssh-keygen`（`rsync` 可选）。`python:3.12-slim` 底的
  agent-runner 镜像没有，`multivac-rsi ssh` 会报 `No such file or directory`；用
  `docker/agent-runner/Dockerfile.tools` 在已钉死的镜像上加 openssh-client 和 rsync
  （示例配置经站点配置的 `values.agent_runner_image` 指向这样派生出的
  `multivac-rsi-agent-runner@sha256:14705c4c…`：`:full` 已经自带五个引擎的二进制，`claude` 在内，
  这一层只补 openssh-client 和 rsync，所以 `ssh` / `ssh-keygen` / `rsync` 都在）。

## 使用

```bash
multivac-rsi ssh <lease_id>                 # 交互登录
multivac-rsi ssh <lease_id> -- nvidia-smi   # 单条命令
multivac-rsi ssh <lease_id> --setup-only    # 打印 ssh 配置路径，供 scp / rsync -e "ssh -F <配置>"
multivac-rsi ssh <lease_id> --regrant       # Host 重启后重新申请
```

`multivac-rsi ssh` 在 `$MULTIVAC_RSI_SSH_DIR`（默认 `~/.multivac-rsi/ssh`）`/<lease_id>/` 下生成
ed25519 密钥对，只把公钥经 `lease.ssh_grant` 交给 Host，再写一个 `Host rsi-<lease_id>`
配置，其 `ProxyCommand` 是 `multivac-rsi ssh-proxy`。

## 链路与凭据

```
Agent ssh ──ProxyCommand── AgentGate(lease.ssh_tunnel) ──Host── 适配器自己的 ssh ──relay── 单元 sshd
```

- 私钥只在 Agent 侧；Host 只见公钥，并规范化为 `<type> <base64>`（丢弃选项和注释）。
- Host 到单元仍用适配器自己的凭据（rjob 为集群网关密钥），它可以登录该用户的所有 pod，
  所以绝不交给 Agent。中继在单元内用 Python 连接 `127.0.0.1:<port>`：优先用为该镜像配置的
  `worker_python_by_image` / `worker_python`，否则用单元登录 shell 找到的 `python3`
  （非登录 ssh 命令的 PATH 很短，agent-runner 镜像的 python 在 `/usr/local/bin`）。
  中继命令整体经 `shlex` 引用后作为一条远端命令交给 ssh。
- 真实集群冒烟：`scripts/e2e_real_rjob_direct_ssh_smoke.py --site <站点> --out <新目录> [--image <镜像>]`
  （gpu=0、无挂载）：生成租约密钥、`ssh` 执行命令、`scp` 1MB 往返校验 sha256、释放后检查
  ledger 中 `ssh_revoke` 的命令记录、释放后 ssh 不可用。
- 单元内 `authorized_keys` 行：
  `command="/bin/sh $HOME/.ssh/multivac-rsi/record <grant>",pty,no-agent-forwarding,no-X11-forwarding <key> multivac-rsi:<grant>`。
  允许端口转发（单元自身的网络策略仍然生效）。
- 只有 Host 当前持有的 grant 才能开隧道，Agent 没有其它网络路径到达单元 sshd，
  因此 Host 重启后遗留在单元里的公钥不可用；单元销毁时随之消失。
- 每个 lease 最多 4 个 grant、16 条并发连接。

## 记录

- Host 侧账本（`session_cmd`）：`ssh_grant`（公钥 sha256）、每条连接的
  `ssh_connection`（字节数、时长）、`ssh_revoke`（单元侧记录全文的 sha256 与最后 1 MiB）。
  这些 Agent 无法改动。
- 单元侧记录：强制命令把每条命令写入 `~/.ssh/multivac-rsi/<grant>.log`，交互会话用 `script`
  录制到 `<grant>.tty`；revoke 时取回并删除。Agent 在单元内是 root，这份记录可被改写，
  只作参考。
- 空闲 GPU 回收：后端不测量 GPU 空闲时，按 Session 与隧道字节活动中较近的一次计算。

## 生命周期

`release`、`kill`、超时：先关闭 Session 与所有隧道，再逐个 revoke（取回记录），最后销毁
单元。设备记录中 `compute.ssh_grant`/`compute.ssh_revoke` 各一条，字节流不进记录。
