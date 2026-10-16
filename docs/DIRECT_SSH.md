# Agent 直连 ssh（`direct_ssh`）

默认的交互方式是 Host 中介的 `Session`：每条命令单独执行，经过 `command_denylist`
与逐条审计，没有持久 shell、PTY 和 scp。`direct_ssh` 是按角色打开的另一种方式：
Agent 用普通的 `ssh`/`scp`/`sftp`/`rsync` 登录单元自己的 sshd，会话内不再逐条拦截。

## 开启条件

- 任务规格的角色策略：`direct_ssh: true`（要求同一角色 `allow_session: true`）。
  默认关闭；关闭时 `TaskSpec.to_dict()` 不写这个字段，旧规格及其摘要不变。
- 后端声明 `Capabilities.direct_ssh` 并实现 `DirectSshBackend`
  （`ssh_grant`、`ssh_revoke`、`open_ssh_tunnel`）。
  - `rjob`：站点配置 `rjob_direct_ssh_port`（单元内 sshd 的端口，经 `--enable-sshd`
    启动），未配置则不声明，网关拒绝（`capability`）。站点没有默认值。
  - `local`、`docker`、mock：不声明。

## 使用

```bash
rsiplat ssh <lease_id>                 # 交互登录
rsiplat ssh <lease_id> -- nvidia-smi   # 单条命令
rsiplat ssh <lease_id> --setup-only    # 打印 ssh 配置路径，供 scp / rsync -e "ssh -F <配置>"
rsiplat ssh <lease_id> --regrant       # Host 重启后重新申请
```

`rsiplat ssh` 在 `$RSIPLAT_SSH_DIR`（默认 `~/.rsiplat/ssh`）`/<lease_id>/` 下生成
ed25519 密钥对，只把公钥经 `lease.ssh_grant` 交给 Host，再写一个 `Host rsi-<lease_id>`
配置，其 `ProxyCommand` 是 `rsiplat ssh-proxy`。

## 链路与凭据

```
Agent ssh ──ProxyCommand── AgentGate(lease.ssh_tunnel) ──Host── 适配器自己的 ssh ──relay── 单元 sshd
```

- 私钥只在 Agent 侧；Host 只见公钥，并规范化为 `<type> <base64>`（丢弃选项和注释）。
- Host 到单元仍用适配器自己的凭据（rjob 为集群网关密钥），它可以登录该用户的所有 pod，
  所以绝不交给 Agent。中继在单元内用 `python3` 连接 `127.0.0.1:<port>`。
- 单元内 `authorized_keys` 行：
  `command="/bin/sh $HOME/.ssh/rsiplat/record <grant>",pty,no-agent-forwarding,no-X11-forwarding <key> rsiplat:<grant>`。
  允许端口转发（单元自身的网络策略仍然生效）。
- 只有 Host 当前持有的 grant 才能开隧道，Agent 没有其它网络路径到达单元 sshd，
  因此 Host 重启后遗留在单元里的公钥不可用；单元销毁时随之消失。
- 每个 lease 最多 4 个 grant、16 条并发连接。

## 记录

- Host 侧账本（`session_cmd`）：`ssh_grant`（公钥 sha256）、每条连接的
  `ssh_connection`（字节数、时长）、`ssh_revoke`（单元侧记录全文的 sha256 与最后 1 MiB）。
  这些 Agent 无法改动。
- 单元侧记录：强制命令把每条命令写入 `~/.ssh/rsiplat/<grant>.log`，交互会话用 `script`
  录制到 `<grant>.tty`；revoke 时取回并删除。Agent 在单元内是 root，这份记录可被改写，
  只作参考。
- 空闲 GPU 回收：后端不测量 GPU 空闲时，按 Session 与隧道字节活动中较近的一次计算。

## 生命周期

`release`、`kill`、超时：先关闭 Session 与所有隧道，再逐个 revoke（取回记录），最后销毁
单元。设备记录中 `compute.ssh_grant`/`compute.ssh_revoke` 各一条，字节流不进记录。
